"""magsim.frames: coordinate conversions (Lessons 2 and 5).

local (n, e) around the pad; NED <-> ECEF <-> ECI (ECI = ECEF rotated by OMEGA_EARTH * t);
LVLH body axes of a nadir-pointing satellite.
"""
import numpy as np

from .field import A_EARTH, LAUNCH_LAT, LAUNCH_LON, ned_basis
from .orbit import OMEGA_EARTH


def local_to_latlon(n, e, lat0=LAUNCH_LAT, lon0=LAUNCH_LON):
    """Distances n (north), e (east) [m] from (lat0, lon0) along the surface -> (lat, lon) [deg]."""
    lat = lat0 + np.degrees(np.asarray(n) / A_EARTH)
    lon = lon0 + np.degrees(np.asarray(e) / (A_EARTH * np.cos(np.radians(lat0))))
    return lat, lon


def ned_to_ecef(v_ned, lat_deg, lon_deg):
    """NED components (..., 3) at (lat, lon) -> ECEF vector (..., 3)."""
    north, east, down = ned_basis(lat_deg, lon_deg)
    return v_ned[..., 0:1] * north + v_ned[..., 1:2] * east + v_ned[..., 2:3] * down


def ecef_to_ned(v, lat_deg, lon_deg):
    """ECEF vector(s) -> NED components at (lat, lon)."""
    north, east, down = ned_basis(lat_deg, lon_deg)
    return np.stack([np.sum(v * north, axis=-1), np.sum(v * east, axis=-1), np.sum(v * down, axis=-1)], axis=-1)


def ecef_to_eci(v, t):
    """Rotate ECEF vector(s) at time(s) t [s] into ECI (inverse of orbit.eci_to_ecef)."""
    th = OMEGA_EARTH * np.asarray(t)
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], axis=-1)


def ned_to_eci(v_ned, lat_deg, lon_deg, t):
    """NED components at (lat, lon) and time t -> ECI vector."""
    return ecef_to_eci(ned_to_ecef(v_ned, lat_deg, lon_deg), t)


def lvlh_axes(r, v):
    """Body axes of a nadir-pointing satellite: matrix (..., 3, 3) whose columns are x, y, z in ECI.
    z = nadir, y = negative orbit normal, x = y cross z (about along the velocity)."""
    z = -r / np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)
    y = -h / np.linalg.norm(h, axis=-1, keepdims=True)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=-1)


def eci_to_body(v_eci, C):
    """ECI vector(s) -> body frame, with C from lvlh_axes (v_body = C^T v_eci)."""
    return np.einsum("...ji,...j->...i", C, v_eci)
