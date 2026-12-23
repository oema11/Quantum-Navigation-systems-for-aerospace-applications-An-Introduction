"""magsim.sensors: a fast Mx-OPM model on the satellite and the measurement stream (Lesson 8).

TRUTH (Earth's field + the satellite's own field at each head) -> SENSORS (dead zones, heading
error, loop lag, noise, drift) -> one combined |B| reading per time step, saved for the estimator.
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import disturbances as dist, frames, igrf, opm, orbit as ob

P_MAX = opm.R_PUMP / opm.GAMMA_TOT          # pumped polarisation along B when the beam is parallel to B
F_REF = 50e-6                                # field of the heading-error table [T]
BOOM_TIP = np.array([0.0, 0.0, -1.0])        # default head position: 1 m boom, zenith side [m, body]


@dataclass
class SensorHead:
    """One Mx sensor head: where it sits, where its beam points, and its sensor properties."""
    beam: np.ndarray                         # beam direction in the body frame (normalised automatically)
    position: np.ndarray = field(default_factory=lambda: BOOM_TIP.copy())   # [m, body frame]
    handedness: int = 1                      # +1 / -1: circular polarisation of the pump (sign of P)
    atom: str = "Rb-87"
    lam: float = 100.0                       # tracking-loop rate [1/s]
    noise_density: float = 2.5e-12           # white noise at full signal (45 deg) [T/sqrt(Hz)]
    drift: float = 0.0                       # random-walk drift [T/sqrt(s)]
    dead_threshold: float = 0.1              # Mx amplitude below which the loop loses lock

    def __post_init__(self):
        self.beam = np.asarray(self.beam, float) / np.linalg.norm(self.beam)
        self.position = np.asarray(self.position, float)


# --- the truth at the sensor --------------------------------------------------------------
def environment(t, states, dst=-10e-9, auroral=300e-9, crust_seed=0, year=igrf.SIM_YEAR):
    """Earth's field along the orbit: dict with lat, lon, alt, body axes C and the NED parts
    main, crust, ring, auroral [T]. dst: scalar or array over t; crust_seed None = no crust."""
    lat, lon, alt = ob.ground_track(t, states)
    main = igrf.igrf_ned(lat, lon, alt, year)
    crust = 0.0 * main if crust_seed is None else dist.crust_ned(lat, lon, alt, *dist.crust_coefficients(crust_seed))
    ring = dist.ring_current_ned(lat, lon, np.broadcast_to(dst, np.shape(t)))
    aur = dist.auroral_ned(lat, lon, main, auroral)
    return dict(lat=lat, lon=lon, alt=alt, C=frames.lvlh_axes(states[:, :3], states[:, 3:]),
                main=main, crust=crust, ring=ring, auroral=aur)


def env_to_body(b_ned, env, t):
    """NED vectors along the orbit -> body frame, using env's lat, lon and C."""
    return frames.eci_to_body(frames.ned_to_eci(b_ned, env["lat"], env["lon"], t), env["C"])


def satellite_sources(t, rng, residual=dist.M_RESIDUAL, duty=0.3):
    """Residual dipole + magnetorquers at the body origin: positions (2, 3),
    moments (len(t), 2, 3) [A m^2] and the torquer on-mask."""
    m_tq, on = dist.magnetorquer_moments(t, rng, duty=duty)
    moments = np.stack([np.broadcast_to(residual, m_tq.shape), m_tq], axis=1)
    return np.zeros((2, 3)), moments, on


# --- the fast sensor model ----------------------------------------------------------------
@lru_cache(maxsize=None)
def heading_table(atom="Rb-87", n=41):
    """Heading error [T] at F_REF on a grid of polarisations P in [-P_MAX, P_MAX] (computed once)."""
    P = np.linspace(-P_MAX, P_MAX, n)
    return P, np.array([opm.heading_error(atom, F_REF, p) for p in P])


def heading_error_fast(atom, F, P):
    """Heading error [T] by table lookup: interpolate in P, scale with (F / F_REF)^2."""
    P_grid, table = heading_table(atom)
    return np.interp(P, P_grid, table) * (np.asarray(F) / F_REF) ** 2


def mx_geometry(beam, B_body):
    """cos(theta) between beam and B, and the Mx amplitude |sin 2 theta| = 2 |cos| sin."""
    c = np.clip((B_body @ beam) / np.linalg.norm(B_body, axis=-1), -1.0, 1.0)
    return c, 2 * np.abs(c) * np.sqrt(1 - c**2)


def white_noise(n, dt, density, rng):
    """n samples of white noise, each averaged over dt [s], for a density [T/sqrt(Hz)]."""
    return rng.normal(0.0, density / np.sqrt(2 * dt), n)


def random_walk(n, dt, q, rng):
    """Random-walk drift sampled every dt, coefficient q [T/sqrt(s)]."""
    return np.cumsum(rng.normal(0.0, q * np.sqrt(dt), n))


def measure(head, t, B_body, rng):
    """Fast Mx model. B_body (len(t), 3) = true field at the head. Returns the reading [T]
    (NaN while the loop has no lock) and a dict of the parts."""
    dt = t[1] - t[0]
    F = np.linalg.norm(B_body, axis=-1)
    c, amp = mx_geometry(head.beam, B_body)
    heading = heading_error_fast(head.atom, F, head.handedness * P_MAX * c)
    lag = -np.gradient(F, t) / head.lam
    alive = amp >= head.dead_threshold
    noise = white_noise(len(t), dt, head.noise_density, rng) / np.where(alive, amp, 1.0)
    noise = noise + (random_walk(len(t), dt, head.drift, rng) if head.drift else 0.0)
    reading = np.where(alive, F + heading + lag + noise, np.nan)
    return reading, dict(F_true=F, amplitude=amp, heading=heading, lag=lag, noise=noise, alive=alive)


def combine(readings, amplitudes):
    """Weighted average of the heads with lock; weights = amplitude^2 (= 1 / noise variance)."""
    r, a = np.asarray(readings), np.asarray(amplitudes)
    w = np.where(np.isnan(r), 0.0, a**2)
    total = w.sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.where(total > 0, np.nansum(w * np.nan_to_num(r), axis=0) / total, np.nan)


def allan_deviation(y, dt, taus):
    """Overlapping Allan deviation of samples y taken every dt, at averaging times taus (multiples of dt)."""
    S = np.concatenate([[0.0], np.cumsum(y)])
    out = []
    for tau in taus:
        m = int(round(tau / dt))
        avg = (S[m:] - S[:-m]) / m
        d = avg[m:] - avg[:-m]
        out.append(np.sqrt(0.5 * np.mean(d**2)))
    return np.asarray(out)


# --- the measurement stream ------------------------------------------------------------------
def make_stream(heads, days=1.0, dt=10.0, dst=-10e-9, auroral=300e-9, crust_seed=0, seed=0,
                blank_torquers=True, orb=None):
    """Simulate `days` of flight, measure with all heads, combine. Returns a dict with t, states
    (truth), F (combined reading, NaN = no data), valid, F_main (main field at the true position)
    and the environment and per-head parts for budgets."""
    orb = orb or ob.CircularOrbit()
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, days * 86400.0, dt)
    states = ob.propagate(orb.state0(), t)
    env = environment(t, states, dst, auroral, crust_seed)
    B_env = env_to_body(env["main"] + env["crust"] + env["ring"] + env["auroral"], env, t)
    positions, moments, torquer_on = satellite_sources(t, rng)
    readings, amps, parts = [], [], []
    for head in heads:
        B_head = B_env + dist.satellite_field_body(head.position, positions, moments)
        r, p = measure(head, t, B_head, rng)
        readings.append(r); amps.append(p["amplitude"]); parts.append(p)
    F = combine(readings, amps)
    valid = ~np.isnan(F) & ~(torquer_on & blank_torquers)
    F_main = np.linalg.norm(env["main"], axis=-1)
    return dict(t=t, states=states, F=np.where(valid, F, np.nan), valid=valid, F_main=F_main,
                env=env, B_env=B_env, torquer_on=torquer_on, heads=parts)


def save_stream(path, s):
    """Save what the estimator may use (t, F, valid) plus the truth for scoring only (states, F_main)."""
    np.savez(path, t=s["t"], F=s["F"], valid=s["valid"], states=s["states"], F_main=s["F_main"])


def load_stream(path):
    """Read a saved stream back into a dict of arrays."""
    with np.load(path) as d:
        return {k: d[k] for k in d.files}
