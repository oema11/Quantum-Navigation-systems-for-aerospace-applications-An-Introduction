"""magsim.orbit: satellite orbit propagation (Lesson 3).

Frames: ECI (inertial, z = rotation axis, coincides with ECEF at t = 0) and ECEF
(rotating with Earth). Altitudes are above the spherical Earth of radius A_EARTH.
State vector y = (x, y, z, vx, vy, vz) in ECI [m, m/s].
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .field import A_EARTH

MU_EARTH = 3.986004418e14       # gravitational parameter [m^3/s^2]
J2 = 1.08262668e-3              # Earth's flattening coefficient
R_EQ = 6378.137e3               # reference radius for J2 [m]
OMEGA_EARTH = 7.292115e-5       # Earth's rotation rate [rad/s]


def accel(r, j2=True):
    """Gravity [m/s^2] at ECI position(s) r (..., 3): point mass (+ J2 if j2=True)."""
    r = np.asarray(r, dtype=float)
    r_len = np.linalg.norm(r, axis=-1, keepdims=True)
    a = -MU_EARTH * r / r_len**3
    if j2:
        z2 = (r[..., 2:3] / r_len) ** 2
        a = a + 1.5 * J2 * MU_EARTH * R_EQ**2 / r_len**5 * r * (5 * z2 - np.array([1.0, 1.0, 3.0]))
    return a


def deriv(t, y, j2=True):
    """dy/dt for the orbit state y = (r, v)."""
    return np.concatenate([y[3:], accel(y[:3], j2)])


def rk4_step(f, t, y, h, *args):
    """One classical Runge-Kutta step of size h for dy/dt = f(t, y, *args)."""
    k1 = f(t, y, *args)
    k2 = f(t + h / 2, y + h / 2 * k1, *args)
    k3 = f(t + h / 2, y + h / 2 * k2, *args)
    k4 = f(t + h, y + h * k3, *args)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4(f, y0, t, *args):
    """Integrate dy/dt = f(t, y, *args) with RK4 steps; returns y at all times t."""
    y = np.empty((len(t), len(y0)))
    y[0] = y0
    for k in range(len(t) - 1):
        y[k + 1] = rk4_step(f, t[k], y[k], t[k + 1] - t[k], *args)
    return y


def sso_inclination(alt):
    """Inclination [deg] that makes a circular orbit at altitude alt [m] sun-synchronous."""
    a = A_EARTH + alt
    n = np.sqrt(MU_EARTH / a**3)
    raan_rate_needed = 2 * np.pi / (365.2422 * 86400)
    return np.degrees(np.arccos(-raan_rate_needed / (1.5 * n * J2 * (R_EQ / a) ** 2)))


@dataclass
class CircularOrbit:
    """A circular orbit: altitude and orientation (default: 500 km sun-synchronous)."""
    alt: float = 500e3          # altitude above the sphere [m]
    inc_deg: float = 97.38      # inclination [deg]
    raan_deg: float = 0.0       # right ascension of the ascending node [deg]
    u0_deg: float = 0.0         # argument of latitude at t = 0 [deg] (0 = going north over the equator)

    @property
    def a(self):
        """Orbit radius [m]."""
        return A_EARTH + self.alt

    @property
    def period(self):
        """Two-body orbital period [s]."""
        return 2 * np.pi * np.sqrt(self.a**3 / MU_EARTH)

    def state0(self):
        """ECI state (r, v) at t = 0."""
        i, O, u = np.radians([self.inc_deg, self.raan_deg, self.u0_deg])
        v_c = np.sqrt(MU_EARTH / self.a)
        r = self.a * np.array([np.cos(O) * np.cos(u) - np.sin(O) * np.sin(u) * np.cos(i),
                               np.sin(O) * np.cos(u) + np.cos(O) * np.sin(u) * np.cos(i),
                               np.sin(u) * np.sin(i)])
        v = v_c * np.array([-np.cos(O) * np.sin(u) - np.sin(O) * np.cos(u) * np.cos(i),
                            -np.sin(O) * np.sin(u) + np.cos(O) * np.cos(u) * np.cos(i),
                            np.cos(u) * np.sin(i)])
        return np.concatenate([r, v])


def propagate(y0, t, j2=True, rtol=1e-10, atol=1e-3):
    """Propagate the ECI state y0 to all times t [s] (t[0] = start). Returns states (len(t), 6)."""
    sol = solve_ivp(deriv, (t[0], t[-1]), y0, t_eval=t, args=(j2,),
                    method="DOP853", rtol=rtol, atol=atol)
    return sol.y.T


def eci_to_ecef(r, t):
    """Rotate ECI position(s) r (..., 3) at time(s) t [s] into the Earth-fixed frame."""
    th = OMEGA_EARTH * np.asarray(t)
    c, s = np.cos(th), np.sin(th)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=-1)


def ecef_to_spherical(r):
    """ECEF position(s) -> latitude, longitude [deg], altitude [m] above the sphere."""
    r_len = np.linalg.norm(r, axis=-1)
    return (np.degrees(np.arcsin(r[..., 2] / r_len)),
            np.degrees(np.arctan2(r[..., 1], r[..., 0])),
            r_len - A_EARTH)


def ground_track(t, states):
    """Latitude, longitude [deg] and altitude [m] for ECI states (len(t), 6) at times t."""
    return ecef_to_spherical(eci_to_ecef(states[:, :3], t))
