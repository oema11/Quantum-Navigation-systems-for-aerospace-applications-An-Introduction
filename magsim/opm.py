"""magsim.opm: optically pumped magnetometer physics (Lessons 6 and 7).

Spin polarisation vector P (|P| <= 1) obeys the Bloch equation
    dP/dt = gamma B x P + R (s_hat - P) - Gamma P
with gamma in rad s^-1 T^-1. Larmor frequency f_L = gyromagnetic_ratio(atom) * |B| [Hz] (linear Zeeman).
Lesson 7: rotating frame, Mx resonance, tracking loop, Breit-Rabi and the heading error.
"""
import numpy as np
from scipy.optimize import brentq, curve_fit

MU_B_H = 1.39962449361e10       # Bohr magneton / Planck constant [Hz/T]

ATOMS = {   # I, J, g_J, g_I, hyperfine level F used, hyperfine splitting [Hz]
    "Rb-87":  dict(I=1.5, J=0.5, gJ=2.00233113, gI=-0.0009951414,  F=2, f_hfs=6.834682610904e9),
    "Cs-133": dict(I=3.5, J=0.5, gJ=2.00254032, gI=-0.00039885395, F=4, f_hfs=9.192631770e9),
    "K-39":   dict(I=1.5, J=0.5, gJ=2.00229421, gI=-0.00014193489, F=2, f_hfs=461.7197202e6),
    "He-4*":  dict(I=0.0, J=1.0, gJ=2.002237,   gI=0.0,            F=1, f_hfs=0.0),
}

R_PUMP, GAMMA_REL = 500.0, 300.0            # default pumping and relaxation rates [1/s]
GAMMA_TOT = R_PUMP + GAMMA_REL


# --- Lesson 6 -----------------------------------------------------------------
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
    """Field strength [T] from a measured Larmor frequency [Hz] (linear Zeeman)."""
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
    """Fit a damped cosine to a free-precession signal; returns (f [Hz], sigma_f [Hz])."""
    if f_guess is None:
        spec = np.abs(np.fft.rfft(y - np.mean(y)))
        f_guess = np.fft.rfftfreq(len(y), t[1] - t[0])[np.argmax(spec)]
    amp = 0.5 * (np.max(y) - np.min(y))
    p, cov = curve_fit(damped_cosine, t, y, p0=[amp, f_guess, 0.0, decay_guess, np.mean(y)])
    return p[1], np.sqrt(cov[1, 1])


# --- Lesson 7: the Mx magnetometer ---------------------------------------------
def mx_steady_state(delta, Omega, theta, gamma=GAMMA_RB87, R=R_PUMP, Gamma=GAMMA_REL):
    """Rotating-frame steady state for detuning delta = w_rf - w0 and Rabi rate Omega = gamma B1 [rad/s]."""
    B_eff = np.array([Omega / gamma, 0.0, -delta / gamma])
    return steady_state(B_eff, gamma, R, np.cos(theta) * np.array([0.0, 0.0, 1.0]), Gamma)


def mx_signal(delta, Omega=GAMMA_TOT, Gamma_tot=GAMMA_TOT, M0=R_PUMP / GAMMA_TOT * np.cos(np.pi / 4)):
    """Closed-form rotating-frame steady state: (dispersive P'_x, absorptive P'_y)."""
    D = Gamma_tot**2 + np.asarray(delta)**2 + Omega**2
    return -M0 * Omega * np.asarray(delta) / D, -M0 * Omega * Gamma_tot / D


def mx_amplitude(theta):
    """Normalised Mx lock-in amplitude |sin 2 theta| (1 at 45 deg; dead zones at 0 and 90 deg)."""
    return np.abs(np.sin(2 * np.asarray(theta)))


def track_field(t, F_true, lam, noise=0.0, rng=None, ki=0.0, Omega=GAMMA_TOT, Gamma_tot=GAMMA_TOT,
                M0=R_PUMP / GAMMA_TOT * np.cos(np.pi / 4), gamma=GAMMA_RB87):
    """Mx tracking loop (adiabatic): integral controller with loop rate lam [1/s] (+ ki for PI).
    Returns the field reading omega_rf/gamma [T] at every time t."""
    slope = M0 * Omega / (Gamma_tot**2 + Omega**2)
    K = lam / slope
    w0_true = gamma * np.asarray(F_true)
    w = np.empty(len(t))
    w[0] = w0_true[0]
    integral = 0.0
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        X, _ = mx_signal(w[i - 1] - w0_true[i - 1], Omega, Gamma_tot, M0)
        if noise:
            X += rng.normal(0, noise)
        integral += X * dt
        w[i] = w[i - 1] + K * X * dt + K * ki * integral * dt
    return w / gamma


def breit_rabi(atom, B):
    """Energies E/h [Hz] of all ground-state sublevels (F, m) at field B [T] (J = 1/2 atoms)."""
    a = ATOMS[atom]
    I, gJ, gI, f_hfs = a["I"], a["gJ"], a["gI"], a["f_hfs"]
    x = (gJ - gI) * MU_B_H * B / f_hfs
    levels = {}
    for F, sign in [(I + 0.5, +1), (I - 0.5, -1)]:
        for m in np.arange(-F, F + 1):
            if abs(m) == I + 0.5:
                root = 1 + np.sign(m) * x
            else:
                root = np.sqrt(1 + 4 * m * x / (2 * I + 1) + x**2)
            levels[(F, m)] = -f_hfs / (2 * (2 * I + 1)) + gI * MU_B_H * m * B + sign * f_hfs / 2 * root
    return levels


def zeeman_lines(atom, B):
    """Transitions m-1 <-> m inside the magnetometer's hyperfine level F: (m, f [Hz])."""
    F = ATOMS[atom]["F"]
    E = breit_rabi(atom, B)
    m = np.arange(-F + 1, F + 1)
    return m, np.array([E[(F, k)] - E[(F, k - 1)] for k in m])


def spin_temperature_populations(F, P):
    """Populations rho_m ~ exp(beta m) of the 2F+1 sublevels with <m>/F = P."""
    m = np.arange(-F, F + 1)
    if abs(P) < 1e-12:
        return m, np.full(m.size, 1 / m.size)
    mismatch = lambda beta: np.sum(m * np.exp(beta * m)) / np.sum(np.exp(beta * m)) / F - P
    beta = brentq(mismatch, -50, 50)
    rho = np.exp(beta * m)
    return m, rho / rho.sum()


def blended_frequency(atom, B, P):
    """Centre [Hz] of the overlapping Zeeman lines, weighted by population difference x line strength."""
    F = ATOMS[atom]["F"]
    m_lines, f_lines = zeeman_lines(atom, B)
    if abs(P) < 1e-9:                                   # unpolarised limit: population differences ∝ P,
        w = F * (F + 1) - m_lines * (m_lines - 1.0)     # so only the line strengths matter
    else:
        m_lev, rho = spin_temperature_populations(F, P)
        pop = dict(zip(m_lev, rho))
        w = np.array([(pop[k] - pop[k - 1]) * (F * (F + 1) - k * (k - 1)) for k in m_lines])
    return np.sum(w * f_lines) / np.sum(w)


def heading_error(atom, B, P):
    """Reading error [T] of a sensor reporting blended frequency / gamma, polarisation P along B."""
    g = gyromagnetic_ratio(atom)
    return (blended_frequency(atom, B, P) - g * B) / g
