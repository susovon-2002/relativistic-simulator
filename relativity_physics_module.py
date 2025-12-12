# relativity_physics_module.py
# ---------------------------------------------------------
# Physics backend for Streamlit relativistic simulator
# Fully patched with antimatter, photon rocket, fields, radiation, LHC, etc.
# ---------------------------------------------------------

import numpy as np
import math

# ============================
# CONSTANTS
# ============================

c = 299_792_458.0
eV_to_J = 1.602176634e-19
k_B = 1.380649e-23
q_e = 1.602176634e-19
m_p = 1.67262192369e-27  # proton mass

# ============================
# VELOCITY / GAMMA FUNCTIONS
# ============================

def gamma_from_v(v):
    beta = np.clip(v / c, -0.999999999999, 0.999999999999)
    return 1.0 / np.sqrt(1.0 - beta**2)

def KE_from_v(mass, v):
    g = gamma_from_v(v)
    return (g - 1.0) * mass * c**2

def v_from_proper_accel(alpha, t):
    return c * np.tanh((alpha * t) / c)

def time_to_fraction(alpha, frac):
    frac = np.clip(frac, 0.0, 0.999999999999)
    if alpha <= 0:
        return np.inf
    return (c/alpha) * 0.5 * math.log((1+frac)/(1-frac))

# ============================
# ROCKET EQUATIONS
# ============================

def rocket_mass_ratio(v_target, v_exhaust):
    """
    Relativistic rocket equation with full safety handling.
    """
    if v_exhaust is None or v_exhaust <= 0:
        return math.inf

    if v_target >= 0.999999999 * c:
        return math.inf

    beta = v_target / c

    if beta >= 1.0 or beta <= -1.0:
        return math.inf

    # rapidity = atanh(beta)
    phi = 0.5 * math.log((1+beta)/(1-beta))
    R = math.exp((c / v_exhaust) * phi)

    return math.inf if R > 1e300 else R

# ---- antimatter rocket exhaust ----
def antimatter_exhaust_speed():
    """
    Effective exhaust velocity for proton–antiproton annihilation rocket.
    ~0.94c (supported by relativistic pion exhaust models)
    """
    return 0.94 * c

# ---- photon rocket ----
def mass_ratio_photon_rocket(v_target):
    """
    Ultimate relativistic limit.
    m0/mf = sqrt((1 + v/c)/(1 - v/c))
    """
    beta = v_target / c
    if beta >= 1.0:
        return math.inf
    return math.sqrt((1 + beta) / (1 - beta))

# ============================
# RADIATION MODELS
# ============================

def synchrotron_power(q, m, v, R):
    gamma = gamma_from_v(v)
    beta = v / c
    return (q**2 * c * gamma**4 * beta**4) / (6 * math.pi * 8.854e-12 * R**2)

def synchrotron_critical_frequency(gamma, R):
    omega_c = (3/2) * gamma**3 * c / R
    E_crit = 1.054e-34 * omega_c
    return omega_c, E_crit

def synchrotron_spectrum(E, Ecrit, P):
    return P * (E / (Ecrit + 1e-30))**(1/3) * np.exp(-E/(Ecrit + 1e-30))

def brems_spectrum(E, KE):
    return np.exp(-E / (KE + 1e-30))

def pair_production_threshold():
    return 1.022e6 * eV_to_J  # 2 × electron rest mass

# ============================
# E / B FIELD REQUIREMENTS
# ============================

def B_for_radius(m, v, R):
    """Magnetic field needed to bend particle into radius R."""
    gamma = gamma_from_v(v)
    p = gamma * m * v
    return p / (q_e * R)

def E_for_radius(m, v, R):
    """Electric field needed for equivalent bending."""
    return (m * gamma_from_v(v) * v**2) / (q_e * R)

# ============================
# LHC PROTON MODEL
# ============================

def lhc_proton_state():
    """
    Returns (v, gamma) of a 7 TeV LHC proton.
    """
    E_total = 7e12 * eV_to_J
    gamma = E_total / (m_p * c**2)
    beta = math.sqrt(1 - 1/gamma**2)
    return beta * c, gamma

# ============================
# RELATIVISTIC MASS
# ============================

def relativistic_mass(m, v):
    g = gamma_from_v(v)
    return m * g

# ============================
# PRESET MASSES FOR STREAMLIT
# ============================

PRESETS = {
    "Electron": 9.1093837015e-31,
    "Proton": m_p,
    "Neutron": 1.67492749804e-27,
    "UHE Proton (3e20 eV)": m_p
}
