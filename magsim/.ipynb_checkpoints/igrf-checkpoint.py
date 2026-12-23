"""magsim.igrf: International Geomagnetic Reference Field, IGRF-14 (Lesson 4).

Spherical-harmonic main-field model to degree 13: coefficients for epoch 2025.0 plus
linear secular variation (valid 2025-2030). Evaluated on our spherical Earth
(geocentric latitude, radius A_EARTH); components NED [T].
"""
import datetime as _dt
from pathlib import Path

import numpy as np

from .field import A_EARTH

NMAX = 13
EPOCH = 2025.0
SIM_YEAR = 2027.0                    # simulation epoch of the course
COEFF_FILE = Path(__file__).with_name("igrf14_2025.csv")


def load_coefficients(path=COEFF_FILE, nmax=NMAX):
    """g, h [nT] and g_sv, h_sv [nT/yr] as (nmax+1, nmax+1) arrays indexed [n, m]."""
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    n, m = table[:, 0].astype(int), table[:, 1].astype(int)
    arrays = [np.zeros((nmax + 1, nmax + 1)) for _ in range(4)]
    for arr, col in zip(arrays, range(2, 6)):
        arr[n, m] = table[:, col]
    return arrays


G0, H0, G_SV, H_SV = load_coefficients()


def coefficients(year=SIM_YEAR):
    """Gauss coefficients g, h [T] at a decimal year (linear secular variation from 2025.0)."""
    dt = year - EPOCH
    return (G0 + G_SV * dt) * 1e-9, (H0 + H_SV * dt) * 1e-9


def decimal_year(date):
    """A datetime -> decimal year (fraction of the calendar year elapsed)."""
    start = _dt.datetime(date.year, 1, 1)
    return date.year + (date - start).total_seconds() / (_dt.datetime(date.year + 1, 1, 1) - start).total_seconds()


def legendre_schmidt(theta, nmax=NMAX):
    """Schmidt semi-normalised P_n^m(cos theta) and dP_n^m/dtheta, shape (nmax+1, nmax+1, *theta.shape)."""
    theta = np.asarray(theta, dtype=float)
    s, c = np.sin(theta), np.cos(theta)
    P = np.zeros((nmax + 1, nmax + 1) + theta.shape)
    dP = np.zeros_like(P)
    P[0, 0] = 1.0
    for n in range(1, nmax + 1):
        if n == 1:
            P[1, 1], dP[1, 1] = s, c
        else:
            k = np.sqrt((2 * n - 1) / (2 * n))
            P[n, n] = k * s * P[n - 1, n - 1]
            dP[n, n] = k * (c * P[n - 1, n - 1] + s * dP[n - 1, n - 1])
        for m in range(n):
            a_nm = np.sqrt(n * n - m * m)
            b_nm = np.sqrt((n - 1) ** 2 - m * m) if n >= 2 else 0.0
            P_nm2 = P[n - 2, m] if n >= 2 else 0.0
            dP_nm2 = dP[n - 2, m] if n >= 2 else 0.0
            P[n, m] = ((2 * n - 1) * c * P[n - 1, m] - b_nm * P_nm2) / a_nm
            dP[n, m] = ((2 * n - 1) * (c * dP[n - 1, m] - s * P[n - 1, m]) - b_nm * dP_nm2) / a_nm
    return P, dP


def field_spherical(r, theta, phi, g, h, nmax=NMAX):
    """(B_r, B_theta, B_phi) [T] at radius r [m], colatitude theta, longitude phi [rad]."""
    r, theta, phi = np.broadcast_arrays(np.asarray(r, float), np.asarray(theta, float), np.asarray(phi, float))
    P, dP = legendre_schmidt(theta, nmax)
    s, c = np.sin(theta), np.cos(theta)
    near_pole = s < 1e-8
    P_over_s = np.where(near_pole, dP / c, P / np.where(near_pole, 1.0, s))
    B_r, B_t, B_p = np.zeros(r.shape), np.zeros(r.shape), np.zeros(r.shape)
    for n in range(1, nmax + 1):
        radial = (A_EARTH / r) ** (n + 2)
        for m in range(n + 1):
            cos_m, sin_m = np.cos(m * phi), np.sin(m * phi)
            gh = g[n, m] * cos_m + h[n, m] * sin_m
            B_r += (n + 1) * radial * gh * P[n, m]
            B_t -= radial * gh * dP[n, m]
            B_p += radial * m * (g[n, m] * sin_m - h[n, m] * cos_m) * P_over_s[n, m]
    return B_r, B_t, B_p


def igrf_ned(lat_deg, lon_deg, alt_m, year=SIM_YEAR, nmax=NMAX):
    """IGRF-14 main field in NED components [T]; inputs broadcast, output shape (..., 3)."""
    g, h = coefficients(year)
    B_r, B_t, B_p = field_spherical(A_EARTH + np.asarray(alt_m, float),
                                    np.radians(90.0 - np.asarray(lat_deg, float)),
                                    np.radians(lon_deg), g, h, nmax)
    return np.stack([-B_t, B_p, -B_r], axis=-1)
