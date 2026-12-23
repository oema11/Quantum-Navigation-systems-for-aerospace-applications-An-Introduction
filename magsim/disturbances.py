"""magsim.disturbances: everything besides the core field (Lesson 5).

All fields in tesla. Scalar effect of a disturbance dB on |B|: first order dB . B_hat,
second order |dB_perp|^2 / 2|B|  (scalar_change gives the exact value).
"""
import numpy as np

from . import igrf
from .field import A_EARTH, dipole_field
from .frames import ecef_to_ned

CRUST_POWER = 12.0                  # surface Lowes power per degree [nT^2] (~3.8 nT RMS at 400 km)
CRUST_NMIN, CRUST_NMAX = 14, 50
M_RESIDUAL = np.array([0.02, -0.01, 0.025])    # example residual dipole of the satellite [A m^2], body frame


def scalar_change(B, dB):
    """Exact change of the field strength: |B + dB| - |B|."""
    return np.linalg.norm(B + dB, axis=-1) - np.linalg.norm(B, axis=-1)


# --- crust -----------------------------------------------------------------
def crust_coefficients(seed=0, nmin=CRUST_NMIN, nmax=CRUST_NMAX, power=CRUST_POWER):
    """Random Gauss coefficients g, h [T] of a synthetic crust with a flat surface spectrum."""
    rng = np.random.default_rng(seed)
    g = np.zeros((nmax + 1, nmax + 1))
    h = np.zeros_like(g)
    for n in range(nmin, nmax + 1):
        sigma = np.sqrt(power / ((n + 1) * (2 * n + 1)))
        g[n, :n + 1] = rng.normal(0, sigma, n + 1)
        h[n, 1:n + 1] = rng.normal(0, sigma, n)
    return g * 1e-9, h * 1e-9


def crust_ned(lat_deg, lon_deg, alt_m, g, h, chunk=2000):
    """Crustal field in NED [T] from Gauss coefficients g, h; processed in chunks to limit memory."""
    lat_deg, lon_deg, alt_m = (np.asarray(x, float) for x in np.broadcast_arrays(lat_deg, lon_deg, alt_m))
    shape = lat_deg.shape
    lat_f, lon_f, alt_f = lat_deg.ravel(), lon_deg.ravel(), alt_m.ravel()
    out = np.empty((lat_f.size, 3))
    nmax = g.shape[0] - 1
    for start in range(0, lat_f.size, chunk):
        s = slice(start, start + chunk)
        B_r, B_t, B_p = igrf.field_spherical(A_EARTH + alt_f[s], np.radians(90 - lat_f[s]),
                                             np.radians(lon_f[s]), g, h, nmax)
        out[s] = np.stack([-B_t, B_p, -B_r], axis=-1)
    return out.reshape(shape + (3,))


# --- magnetosphere ----------------------------------------------------------
def geomagnetic_pole(year=igrf.SIM_YEAR):
    """Unit vector (ECEF) to the geomagnetic north pole, from the degree-1 IGRF coefficients."""
    g, h = igrf.coefficients(year)
    p = -np.array([g[1, 1], h[1, 1], g[1, 0]])
    return p / np.linalg.norm(p)


P_HAT = geomagnetic_pole()


def magnetic_latitude(lat_deg, lon_deg, p_hat=P_HAT):
    """Dipole (geomagnetic) latitude [deg]."""
    return np.degrees(np.arcsin(-ecef_to_ned(p_hat, lat_deg, lon_deg)[..., 2]))


def dst_storm(t, t_onset=6 * 3600, dst_min=-150e-9, quiet=-10e-9, sc=20e-9, t_main=6 * 3600, tau=10 * 3600):
    """Dst [T]: quiet level, 1 h sudden commencement (+sc), linear main phase to dst_min, exponential recovery."""
    t = np.asarray(t, dtype=float)
    dst = np.full(t.shape, quiet)
    rel = t - t_onset
    commencement = (rel >= 0) & (rel < 3600)
    main = (rel >= 3600) & (rel < 3600 + t_main)
    recovery = rel >= 3600 + t_main
    dst[commencement] = quiet + sc
    dst[main] = quiet + sc + (dst_min - quiet - sc) * (rel[main] - 3600) / t_main
    dst[recovery] = quiet + (dst_min - quiet) * np.exp(-(rel[recovery] - 3600 - t_main) / tau)
    return dst


def ring_current_ned(lat_deg, lon_deg, dst, p_hat=P_HAT):
    """Uniform ring-current field Dst * p_hat, in NED at (lat, lon) [T]."""
    return np.asarray(dst)[..., None] * ecef_to_ned(p_hat, lat_deg, lon_deg)


# --- ionosphere -------------------------------------------------------------
def auroral_ned(lat_deg, lon_deg, B_main_ned, amplitude, center_mlat=70.0, width=3.0):
    """Field-aligned-current disturbance [T]: horizontal, perpendicular to B, in a band of |magnetic latitude|."""
    up = np.array([0.0, 0.0, -1.0])
    direction = np.cross(B_main_ned, up)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    mlat = magnetic_latitude(lat_deg, lon_deg)
    size = amplitude * np.exp(-((np.abs(mlat) - center_mlat) / width) ** 2)
    return size[..., None] * direction


# --- the satellite ----------------------------------------------------------
def satellite_field_body(sensor_pos, positions, moments):
    """Field [T] at sensor_pos (body frame, m) from point dipoles at positions (k, 3) with moments (..., k, 3)."""
    b = 0.0
    for k in range(len(positions)):
        b = b + dipole_field(sensor_pos - positions[k], moments[..., k, :])
    return b


def magnetorquer_moments(t, rng, duty=0.3, block=10.0, m_max=0.2):
    """Random on/off magnetorquer dipole in the body frame [A m^2], shape (len(t), 3), plus the on/off mask."""
    n_blocks = int(np.ceil((t[-1] - t[0]) / block)) + 1
    on = rng.random(n_blocks) < duty
    m = on[:, None] * rng.choice([-1.0, 1.0], size=(n_blocks, 3)) * rng.uniform(0.3, 1.0, (n_blocks, 3)) * m_max
    idx = ((np.asarray(t) - t[0]) // block).astype(int)
    return m[idx], on[idx]
