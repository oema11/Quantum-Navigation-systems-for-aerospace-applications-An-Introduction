"""magsim.field: Earth's main magnetic field (Lesson 1).

Conventions: SI units; spherical Earth with radius A_EARTH;
field components in local NED (X north, Y east, Z down).
"""
import numpy as np

MU0 = 4e-7 * np.pi                                     # vacuum permeability [T·m/A]
A_EARTH = 6371.2e3                                     # IGRF reference radius [m]
G10, G11, H11 = -29350.0e-9, -1410.3e-9, 4545.5e-9     # IGRF-14 degree-1 Gauss coefficients, 2025.0 [T]
M_EARTH = 4 * np.pi * A_EARTH**3 / MU0 * np.array([G11, H11, G10])   # Earth's dipole in ECEF [A·m²]

LAUNCH_LAT, LAUNCH_LON = 67.89, 21.10                  # Esrange-like launch site [deg]


def dipole_field(r, m):
    """Field of a point dipole, vectorised.

    r : array (..., 3)  position(s) relative to the dipole [m]
    m : array (3,)      dipole moment [A·m²]
    returns array (..., 3), the magnetic field [T]
    """
    r = np.asarray(r, dtype=float)
    r_len = np.linalg.norm(r, axis=-1, keepdims=True)
    r_hat = r / r_len
    m_dot_rhat = np.sum(r_hat * m, axis=-1, keepdims=True)
    return MU0 / (4 * np.pi) * (3 * m_dot_rhat * r_hat - m) / r_len**3


def sph_to_ecef(lat_deg, lon_deg, alt_m):
    """Position on a spherical Earth -> ECEF vector [m], shape (..., 3)."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    r = A_EARTH + np.asarray(alt_m, dtype=float)
    return np.stack([r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)], axis=-1)


def ned_basis(lat_deg, lon_deg):
    """Unit vectors (north, east, down) at (lat, lon), each in ECEF, shape (..., 3)."""
    lat, lon = np.broadcast_arrays(np.radians(lat_deg), np.radians(lon_deg))
    sla, cla, slo, clo = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    north = np.stack([-sla * clo, -sla * slo, cla], axis=-1)
    east = np.stack([-slo, clo, np.zeros_like(slo)], axis=-1)
    down = np.stack([-cla * clo, -cla * slo, -sla], axis=-1)
    return north, east, down


def main_field_ned(lat_deg, lon_deg, alt_m):
    """Earth's main field (dipole part of IGRF-2025) in local NED components.

    lat_deg, lon_deg : latitude, longitude [deg] on a spherical Earth
    alt_m            : altitude above the sphere [m]
    The inputs broadcast against each other.
    returns array (..., 3) = (X north, Y east, Z down) [T]
    """
    lat_deg, lon_deg, alt_m = np.broadcast_arrays(lat_deg, lon_deg, alt_m)
    B_ecef = dipole_field(sph_to_ecef(lat_deg, lon_deg, alt_m), M_EARTH)
    north, east, down = ned_basis(lat_deg, lon_deg)
    return np.stack([np.sum(B_ecef * north, axis=-1),
                     np.sum(B_ecef * east, axis=-1),
                     np.sum(B_ecef * down, axis=-1)], axis=-1)


def field_elements(B_ned):
    """Total intensity F and horizontal intensity H [T], inclination I and declination D [deg]."""
    X, Y, Z = B_ned[..., 0], B_ned[..., 1], B_ned[..., 2]
    H = np.hypot(X, Y)
    return dict(F=np.sqrt(X**2 + Y**2 + Z**2), H=H,
                I=np.degrees(np.arctan2(Z, H)), D=np.degrees(np.arctan2(Y, X)))
