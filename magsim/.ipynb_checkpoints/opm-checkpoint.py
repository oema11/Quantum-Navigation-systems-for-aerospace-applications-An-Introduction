"""magsim.opm: optically pumped magnetometer physics (Lesson 6; extended in Lesson 7).

Spin polarisation vector P (|P| <= 1) obeys the Bloch equation
    dP/dt = gamma B x P + R (s_hat - P) - Gamma P
with gamma in rad s^-1 T^-1. Larmor frequency f_L = gyromagnetic_ratio(atom) * |B| [Hz].
"""
import numpy as np
from scipy.optimize import curve_fit

MU_B_H = 1.39962449361e10       # Bohr magneton / Planck constant [Hz/T]

ATOMS = {   # I, J, g_J, g_I, hyperfine level F used, hyperfine splitting [Hz]
    "Rb-87":  dict(I=1.5, J=0.5, gJ=2.00233113, gI=-0.0009951414,  F=2, f_hfs=6.834682610904e9),
    "Cs-133": dict(I=3.5, J=0.5, gJ=2.00254032, gI=-0.00039885395, F=4, f_hfs=9.192631770e9),
    "K-39":   dict(I=1.5, J=0.5, gJ=2.00229421, gI=-0.00014193489, F=2, f_hfs=461.7197202e6),
    "He-4*":  dict(I=0.0, J=1.0, gJ=2.002237,   gI=0.0,            F=1, f_hfs=0.0),
}


def g_factor(atom="Rb-87"):
    """Lande g_F of the hyperfine level used by the magnetometer."""
    a = ATOMS[atom]
    f, j, i = a["F"] * (a["F"] + 1), a["J"] * (a["J"] + 1), a["I"] * (a["I"] + 1)
    return a["gJ"] * (f + j - i) / (2 * f) + a["gI"] * (f + i - j) / (2 * f)


def gyromagnetic_ratio(atom="Rb-87"):
    """gamma in Hz per tesla (linear Zeeman effect): f_L = gamma |B|."""
    return g_factor(atom) * MU_B_H


def larmor_frequency(F, atom="Rb-87"):
    """Larmor frequency [Hz] for field strength F [T]."""
    return gyromagnetic_ratio(atom) * np.asarray(F)


def field_from_frequency(f, atom="Rb-87"):
    """Field strength [T] from a measured Larmor frequency [Hz]."""
    return np.asarray(f) / gyromagnetic_ratio(atom)


GAMMA_RB87 = 2 * np.pi * gyromagnetic_ratio("Rb-87")     # [rad s^-1 T^-1]


def bloch_rhs(t, P, B, gamma, R=0.0, s_hat=np.zeros(3), Gamma=0.0):
    """dP/dt = gamma B x P + R (s_hat - P) - Gamma P."""
    return gamma * np.cross(B, P) + R * (s_hat - P) - Gamma * P


def precess_exact(P0, B, gamma, t):
    """Exact free precession of P0 about B (no pumping/relaxation); shape (len(t), 3)."""
    b = B / np.linalg.norm(B)
    w = gamma * np.linalg.norm(B)
    t = np.asarray(t)[:, None]
    P_par = np.dot(P0, b) * b
    P_perp = P0 - P_par
    return P_par + np.cos(w * t) * P_perp + np.sin(w * t) * np.cross(b, P_perp)


def cross_matrix(v):
    """Matrix W with W @ P = v x P."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def steady_state(B, gamma, R, s_hat, Gamma):
    """Steady-state polarisation of the pumped vapour (dP/dt = 0), by linear algebra."""
    A = gamma * cross_matrix(B) - (R + Gamma) * np.eye(3)
    return np.linalg.solve(A, -R * np.asarray(s_hat))


def fid_signal(t, B, gamma, Gamma, k_hat=np.array([1.0, 0.0, 0.0])):
    """Free-induction decay P(t).k_hat after preparing P = k_hat at t = 0 (pump off, probe along k_hat)."""
    P = precess_exact(k_hat, B, gamma, t) * np.exp(-Gamma * np.asarray(t))[:, None]
    return P @ k_hat


def damped_cosine(t, A, f, phi, decay, offset):
    return A * np.exp(-decay * t) * np.cos(2 * np.pi * f * t + phi) + offset


def fit_fid(t, y, f_guess=None, decay_guess=300.0):
    """Fit a damped cosine to a free-precession signal; returns (f [Hz], sigma_f [Hz]).
    Without f_guess, the FFT peak is used as the starting value."""
    if f_guess is None:
        spec = np.abs(np.fft.rfft(y - np.mean(y)))
        f_guess = np.fft.rfftfreq(len(y), t[1] - t[0])[np.argmax(spec)]
    amp = 0.5 * (np.max(y) - np.min(y))
    p, cov = curve_fit(damped_cosine, t, y, p0=[amp, f_guess, 0.0, decay_guess, np.mean(y)])
    return p[1], np.sqrt(cov[1, 1])
