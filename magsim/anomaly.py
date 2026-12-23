"""magsim.anomaly: crustal magnetic anomaly maps (Lesson 2).

Map convention: 2-D arrays indexed [i_north, i_east] on a regular grid of local
coordinates n, e [m] around the pad (spacing DX). Values are total-field anomalies
dF [T] = component of the crustal field along the main-field direction F_HAT.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .field import dipole_field, main_field_ned, LAUNCH_LAT, LAUNCH_LON

DX = 500.0                                   # grid spacing [m]
N_RANGE = (-50e3, 150e3)                     # north extent of the map [m]
E_RANGE = (-100e3, 100e3)                    # east extent of the map [m]
ALTITUDES = np.concatenate([[0.0], np.geomspace(100.0, 150e3, 39)])   # lookup levels [m]

_B_pad = main_field_ned(LAUNCH_LAT, LAUNCH_LON, 0.0)
F_HAT = _B_pad / np.linalg.norm(_B_pad)      # main-field direction (NED), constant over the map

CRUST = dict(depth=1.5e3, beta=1.0, rms=200e-9)                            # default random crust
ORE_BODY = dict(src_n=-4.4e3, src_e=-36.8e3, src_depth=2.0e3, moment=6e10)  # Kiruna-like ore body


def local_grid(n_range=N_RANGE, e_range=E_RANGE, dx=DX):
    """1-D coordinate vectors (n, e) [m] of the map rows and columns."""
    return np.arange(*n_range, dx), np.arange(*e_range, dx)


def wavenumber_grid(shape, dx):
    """|k| [rad/m] for every Fourier coefficient of a map with this shape and spacing."""
    kn = 2 * np.pi * np.fft.fftfreq(shape[0], d=dx)
    ke = 2 * np.pi * np.fft.fftfreq(shape[1], d=dx)
    KN, KE = np.meshgrid(kn, ke, indexing="ij")
    return np.hypot(KN, KE)


def upward_continue(grid, dx, dh):
    """The map `grid` (spacing dx [m]) as it looks dh [m] higher up (FFT method, periodic)."""
    spectrum = np.fft.fft2(grid)
    spectrum *= np.exp(-wavenumber_grid(grid.shape, dx) * dh)
    return np.real(np.fft.ifft2(spectrum))


def dipole_anomaly(n, e, h, src_n, src_e, src_depth, moment):
    """Total-field anomaly dF [T] of an induced dipole (moment [A m^2] along F_HAT).

    n, e, h : observation point(s) [m], broadcast against each other.
    """
    r = np.stack(np.broadcast_arrays(n - src_n, e - src_e, -h - src_depth), axis=-1)
    b = dipole_field(r, moment * F_HAT)
    return np.sum(b * F_HAT, axis=-1)


def random_crust(shape, dx, depth, beta, rms, rng):
    """Random crustal anomaly map [T]: white noise, spectrum tilted by k^(-beta/2),
    sources buried at `depth` [m], scaled to `rms` [T]. `rng` is a numpy Generator."""
    white = rng.standard_normal(shape)
    k = wavenumber_grid(shape, dx)
    tilt = np.zeros_like(k)
    tilt[k > 0] = k[k > 0] ** (-beta / 2)
    crust = np.real(np.fft.ifft2(np.fft.fft2(white) * tilt))
    crust = upward_continue(crust, dx, depth)
    return crust * rms / np.std(crust)


def make_anomaly_map(seed=42, crust=CRUST, ore_body=ORE_BODY, dx=DX):
    """The standard world: random crust (+ optional ore body) at ground level.

    returns n, e (1-D coordinates [m]) and dF0 (2-D map [T], indexed [i_n, i_e]).
    Pass ore_body=None for crust only.
    """
    n, e = local_grid(dx=dx)
    N, E = np.meshgrid(n, e, indexing="ij")
    dF0 = random_crust(N.shape, dx, rng=np.random.default_rng(seed), **crust)
    if ore_body is not None:
        dF0 = dF0 + dipole_anomaly(N, E, 0.0, **ore_body)
    return n, e, dF0


def make_anomaly_function(n, e, dF0, dx=DX, altitudes=ALTITUDES):
    """Precompute dF0 at all altitude levels; return a fast lookup anomaly(n, e, h) -> dF [T].

    Outside the map horizontally the anomaly is 0; altitudes are clipped to the level range.
    """
    cube = np.stack([upward_continue(dF0, dx, h) for h in altitudes])
    interp = RegularGridInterpolator((altitudes, n, e), cube, bounds_error=False, fill_value=0.0)

    def anomaly(n_q, e_q, h_q):
        h_q = np.clip(h_q, altitudes[0], altitudes[-1])
        pts = np.stack(np.broadcast_arrays(h_q, n_q, e_q), axis=-1)
        return interp(pts.reshape(-1, 3)).reshape(pts.shape[:-1])

    return anomaly
