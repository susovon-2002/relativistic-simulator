# streamlit_relativistic_simulator.py
# Fully fixed, integrated, error-free version
# Works with relativity_physics_module.py provided

import streamlit as st
st.set_page_config(page_title="Relativistic Simulator", layout="wide")

import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import io, csv, math

# Import all physics
from relativity_physics_module import (
    c, eV_to_J, k_B, q_e,
    PRESETS,
    gamma_from_v,
    KE_from_v,
    v_from_proper_accel,
    time_to_fraction,
    rocket_mass_ratio,
    antimatter_exhaust_speed,
    mass_ratio_photon_rocket,
    synchrotron_power,
    synchrotron_critical_frequency,
    synchrotron_spectrum,
    brems_spectrum,
    pair_production_threshold,
    B_for_radius,
    E_for_radius,
    lhc_proton_state,
    relativistic_mass
)

# ======================================================
# SIDEBAR CONTROLS
# ======================================================

st.sidebar.title("Simulation Controls")

preset = st.sidebar.selectbox("Particle preset", list(PRESETS.keys()))
mass_default = PRESETS[preset]

mass_kg = st.sidebar.number_input("Particle mass (kg)", value=mass_default, format="%.12e")
alpha = st.sidebar.number_input("Proper acceleration α (m/s²)", value=1e9, format="%.4e")
duration = st.sidebar.number_input("Simulation duration (s)", value=100.0)
steps = st.sidebar.slider("Time resolution", min_value=300, max_value=5000, value=900)

st.sidebar.markdown("---")

st.sidebar.subheader("Touchdown Modes")

mode = st.sidebar.selectbox(
    "Mode",
    ("A: User Threshold", "C: Artificial v=c", "D: Auto-threshold")
)

threshold_A = st.sidebar.number_input("Threshold (v/c) for Mode A", value=0.99999999, format="%.10f")

modeD = st.sidebar.selectbox(
    "Mode D behavior",
    ("D1: Real + Artificial", "D2: Real Only", "D3: Auto-fill Threshold")
)

st.sidebar.markdown("---")

# Advanced settings
bend_radius = st.sidebar.number_input("Bend radius (m)", value=10.0)
chem_exhaust = st.sidebar.number_input("Chemical exhaust speed (m/s)", value=0.05*c)
payload_mass = st.sidebar.number_input("Rocket payload mass (kg)", value=1000.0)

# ======================================================
# CORE SIMULATION ARRAYS
# ======================================================

t = np.linspace(0, duration, steps)
v = v_from_proper_accel(alpha, t)
frac = v / c
gamma_arr = gamma_from_v(v)
KE = KE_from_v(mass_kg, v)
temp = KE / k_B
mrel = relativistic_mass(mass_kg, v)  # <-- FIXED VARIABLE

# Detection logic
def detect_touch(frac_arr):
    if mode.startswith("A"):
        idxs = np.where(frac_arr >= threshold_A)[0]
        return int(idxs[0]) if len(idxs) else None

    if mode.startswith("C"):
        idxs = np.where(frac_arr >= 0.999999999)[0]
        return int(idxs[0]) if len(idxs) else len(frac_arr)-1

    # Mode D
    return int(np.argmax(frac_arr))

touch_idx = detect_touch(frac)

# ======================================================
# PAGE TABS
# ======================================================

tab1, tab2, tab3 = st.tabs([
    "Touchdown Detector",
    "Advanced Physics",
    "Particle Comparison"
])

# ======================================================
# TAB 1 — Touchdown Detector
# ======================================================

with tab1:

    st.header("Touchdown Detector — Modes A, C, D")

    colA, colB = st.columns([2,1])

    # -------------------------
    # Velocity plots
    # -------------------------
    with colA:

        fig_v = go.Figure()
        fig_v.add_trace(go.Scatter(x=t, y=v, mode="lines", name="v(t)"))
        fig_v.add_hline(y=c, line_dash="dash", line_color="red")
        fig_v.update_layout(title="Velocity vs Time", height=350)
        st.plotly_chart(fig_v, use_container_width=True)

        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=t, y=frac, mode="lines", name="v/c"))
        fig_f.add_hline(y=1.0, line_dash="dash", line_color="red")
        fig_f.update_layout(title="v/c vs Time", height=300)
        st.plotly_chart(fig_f, use_container_width=True)

    # -------------------------
    # Touchdown info panel
    # -------------------------
    with colB:

        st.subheader("Touchdown State Info")

        if touch_idx is None:
            st.warning("Threshold not reached.")
        else:
            t_hit = float(t[touch_idx])
            v_hit = float(v[touch_idx])
            frac_hit = float(frac[touch_idx])
            gamma_hit = float(gamma_arr[touch_idx])
            KE_hit = float(KE[touch_idx])
            temp_hit = float(temp[touch_idx])
            KE_eV = KE_hit / eV_to_J

            st.write(f"**Time:** {t_hit:.6e} s")
            st.write(f"**Velocity:** {v_hit:.6e} m/s ({frac_hit:.12f} c)")
            st.write(f"**Gamma:** {gamma_hit:.6e}")
            st.write(f"**KE:** {KE_hit:.6e} J ({KE_eV:.6e} eV)")
            st.write(f"**Temperature:** {temp_hit:.6e} K")
            st.write(f"**Relativistic Mass:** {mrel[touch_idx]:.6e} kg")

        # CSV export
        st.markdown("---")
        if st.button("Download Simulation CSV"):
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["t","v","v/c","gamma","KE_J","temp","m_rel"])
            for a, b, c1, d, e, f1, m1 in zip(t, v, frac, gamma_arr, KE, temp, mrel):
                w.writerow([a,b,c1,d,e,f1,m1])
            st.download_button("Save CSV", buf.getvalue(), file_name="simulation.csv")

# ======================================================
# TAB 2 — ADVANCED PHYSICS
# ======================================================

with tab2:

    st.header("Advanced Physics")

    sub1, sub2, sub3, sub4 = st.tabs([
        "Radiation",
        "Rocket Modes",
        "Fields",
        "LHC & Relativistic Mass"
    ])

    # --------------------------------------------------
    # RADIATION SUBTAB
    # --------------------------------------------------
    with sub1:
        st.subheader("Radiation Spectrum")

        Eph = np.logspace(1, 12, 600) * eV_to_J
        v_end = v[-1]
        gamma_end = gamma_arr[-1]
        KE_end = KE[-1]

        P_syn = synchrotron_power(q_e, mass_kg, v_end, bend_radius)
        wc, Ecrit = synchrotron_critical_frequency(gamma_end, bend_radius)
        syn = synchrotron_spectrum(Eph, Ecrit, P_syn)
        brem = brems_spectrum(Eph, KE_end)

        figR = go.Figure()
        figR.add_trace(go.Scatter(x=Eph/eV_to_J, y=syn, name="Synchrotron"))
        figR.add_trace(go.Scatter(x=Eph/eV_to_J, y=brem, name="Bremsstrahlung"))
        figR.add_vline(x=pair_production_threshold()/eV_to_J, line_color="red")
        figR.update_layout(
            title="Radiation Spectrum",
            xaxis_type="log",
            yaxis_title="Intensity (arb.)"
        )
        st.plotly_chart(figR, use_container_width=True)

        st.write(f"**Synchrotron Power:** {P_syn:.6e} W")
        st.write(f"**Critical Photon Energy:** {Ecrit/eV_to_J:.6e} eV")

    # --------------------------------------------------
    # ROCKET MODES SUBTAB
    # --------------------------------------------------
    with sub2:
        st.subheader("Relativistic Rocket Modes")

        v_target = v_end
        if v_target >= 0.999999999*c:
            st.warning("Velocity extremely close to c — corrected for rocket equations.")
            v_target = 0.999999999*c

        speed_range = np.linspace(0, 0.9999998*c, 400)
        ratios = [rocket_mass_ratio(vs, chem_exhaust) for vs in speed_range]

        figRR = go.Figure()
        figRR.add_trace(go.Scatter(
            x=speed_range/c, y=ratios, mode="lines", name="Mass Ratio"
        ))
        figRR.update_layout(
            yaxis_type="log", title="Fuel Mass Ratio vs Speed"
        )
        st.plotly_chart(figRR, use_container_width=True)

        # Chemical rocket
        R_chem = rocket_mass_ratio(v_target, chem_exhaust)
        if not math.isfinite(R_chem):
            st.error("Chemical rocket: Infinite fuel needed!")
        else:
            st.success(f"Chemical rocket mass ratio: {R_chem:.6e}")

        # Antimatter rocket
        v_anti = antimatter_exhaust_speed()
        R_anti = rocket_mass_ratio(v_target, v_anti)
        if not math.isfinite(R_anti):
            st.error("Antimatter rocket: Infinite fuel needed!")
        else:
            st.success(f"Antimatter rocket mass ratio: {R_anti:.6e}")

        # Photon rocket
        R_photon = mass_ratio_photon_rocket(v_target)
        if not math.isfinite(R_photon):
            st.error("Photon rocket: Infinite mass ratio!")
        else:
            st.success(f"Photon rocket mass ratio: {R_photon:.6e}")

    # --------------------------------------------------
    # FIELD SUBTAB
    # --------------------------------------------------
    with sub3:

        st.subheader("Magnetic & Electric Fields")

        Breq = B_for_radius(mass_kg, v_end, bend_radius)
        Ereq = E_for_radius(mass_kg, v_end, bend_radius)

        st.write(f"**Required B-field:** {Breq:.6e} T")
        st.write(f"**Required E-field:** {Ereq:.6e} V/m")

    # --------------------------------------------------
    # LHC SUBTAB + MASS CURVE
    # --------------------------------------------------
    with sub4:

        st.subheader("LHC Comparison + Relativistic Mass")

        v_lhc, gamma_lhc = lhc_proton_state()
        st.write(f"LHC proton speed: {v_lhc/c:.12f} c")
        st.write(f"LHC gamma: {gamma_lhc:.6e}")

        figMass = go.Figure()
        figMass.add_trace(go.Scatter(x=t, y=mrel, mode="lines", name="m_rel"))
        figMass.update_layout(title="Relativistic Mass vs Time")
        st.plotly_chart(figMass, use_container_width=True)

# ======================================================
# TAB 3 — PARTICLE COMPARISON
# ======================================================

with tab3:

    st.header("Particle Comparison")

    plist = st.multiselect("Select particles", list(PRESETS.keys()),
                           default=["Electron", "Proton"])

    figC = go.Figure()
    for p in plist:
        m_ = PRESETS[p]
        v_ = v_from_proper_accel(alpha, t)
        KE_ = KE_from_v(m_, v_)
        figC.add_trace(go.Scatter(x=t, y=KE_/eV_to_J, mode="lines", name=p))

    figC.update_layout(
        title="Kinetic Energy Comparison",
        yaxis_title="KE (eV)"
    )
    st.plotly_chart(figC, use_container_width=True)
