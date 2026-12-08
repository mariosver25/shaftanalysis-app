import io
import math
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

st.set_page_config(page_title="Έλεγχος Ατράκτου & Ρουλεμάν", layout="wide")
st.title("⚙️ Διαδραστικό Εργαλείο Ανάλυσης Ατράκτου & Ρουλεμάν")

# Αρχικοποίηση μνήμης για αποθηκευμένα σενάρια (Tab 5)
if "saved_scenarios" not in st.session_state:
    st.session_state["saved_scenarios"] = []

# ==============================================================================
# ΕΝΣΩΜΑΤΩΜΕΝΕΣ ΒΑΣΕΙΣ ΔΕΔΟΜΕΝΩΝ (ΥΛΙΚΑ & ΡΟΥΛΕΜΑΝ)
# ==============================================================================
MATERIALS = {
    "42CrMo4 (+QT, d≤16mm)":       {"Re": 900.0, "Rm": 1100.0, "E": 210000.0, "G": 80000.0},
    "42CrMo4 (Στεργίου Πίν. 8-1)": {"Re": 650.0, "Rm": 900.0,  "E": 210000.0, "G": 80000.0},
    "C45 / Ck45":                  {"Re": 370.0, "Rm": 630.0,  "E": 210000.0, "G": 80000.0},
    "St 50-2 (E295)":              {"Re": 295.0, "Rm": 470.0,  "E": 210000.0, "G": 80000.0},
    "Custom (Δικές μου τιμές)":    {"Re": 500.0, "Rm": 700.0,  "E": 210000.0, "G": 80000.0},
}

BEARINGS_DB = {
    "SKF 6000-2RSH (10×26×8)":  {"d": 10, "D": 26, "B": 8,  "C": 4550.0,  "C0": 1960.0, "n_lim": 19000.0, "da_min": 12.0},
    "SKF 6200-2RSH (10×30×9)":  {"d": 10, "D": 30, "B": 9,  "C": 5400.0,  "C0": 2360.0, "n_lim": 17000.0, "da_min": 14.0},
    "SKF 6300-2RSH (10×35×11)": {"d": 10, "D": 35, "B": 11, "C": 8520.0,  "C0": 3400.0, "n_lim": 15000.0, "da_min": 14.0},
    "SKF 6001-2RSH (12×28×8)":  {"d": 12, "D": 28, "B": 8,  "C": 5400.0,  "C0": 2360.0, "n_lim": 17000.0, "da_min": 14.0},
    "SKF 6201-2RSH (12×32×10)": {"d": 12, "D": 32, "B": 10, "C": 7280.0,  "C0": 3100.0, "n_lim": 15000.0, "da_min": 16.0},
    "SKF 6301-2RSH (12×37×12)": {"d": 12, "D": 37, "B": 12, "C": 10100.0, "C0": 4150.0, "n_lim": 14000.0, "da_min": 16.0},
    "SKF 608-2RSH (8×22×7)":    {"d": 8,  "D": 22, "B": 7,  "C": 3450.0,  "C0": 1370.0, "n_lim": 22000.0, "da_min": 10.0},
    "SKF 607-2RSH (7×19×6)":    {"d": 7,  "D": 19, "B": 6,  "C": 2340.0,  "C0": 950.0,  "n_lim": 24000.0, "da_min": 9.0},
    "Custom (Δικές μου τιμές)": {"d": 10, "D": 26, "B": 8,  "C": 5000.0,  "C0": 2500.0, "n_lim": 15000.0, "da_min": 12.0},
}

# ==============================================================================
# 1. SIDEBAR: ΓΕΝΙΚΑ ΣΤΟΙΧΕΙΑ, ΥΛΙΚΟ, ΛΕΙΤΟΥΡΓΙΑ & ΣΤΟΧΟΙ
# ==============================================================================
st.sidebar.header("1. Προεπιλογή & Γεωμετρία")
preset = st.sidebar.selectbox(
    "Φόρτωση Προεπιλογής:",
    ["Πρωτέας (Αρχική Ø10/Ø14)", "Κενό / Νέα Άτρακτος"]
)

if preset == "Πρωτέας (Αρχική Ø10/Ø14)":
    def_L, def_xA, def_xB = 101.0, 26.0, 64.0
    def_ns, def_scale = 1651.03, round(9.87 / (30.0 * 1.5), 4)
    def_loads = pd.DataFrame([
        {"Στοιχείο": "Αλυσοτροχός 29T", "x (mm)": 34.70, "Fy (N)": 349.60, "Fz (N)": 0.0, "ΔT (Nm)":  9.70},
        {"Στοιχείο": "Πινιόν 12T",      "x (mm)": 97.63, "Fy (N)": 836.89, "Fz (N)": 0.0, "ΔT (Nm)": -9.70},
    ])
    def_segments = pd.DataFrame([
        {"Από x (mm)": 0.0,  "Έως x (mm)": 30.0,  "d (mm)": 10.0},
        {"Από x (mm)": 30.0, "Έως x (mm)": 60.0,  "d (mm)": 14.0},
        {"Από x (mm)": 60.0, "Έως x (mm)": 101.0, "d (mm)": 10.0},
    ])
    def_sections = pd.DataFrame([
        {"Διατομή": "Ώμος Α",       "x (mm)": 30.00, "d (mm)": 10.0, "α_kb": 2.51, "α_kt": 1.92},
        {"Διατομή": "Αλυσοτρ. 29T", "x (mm)": 34.70, "d (mm)": 14.0, "α_kb": 1.00, "α_kt": 1.00},
        {"Διατομή": "Ώμος Β",       "x (mm)": 60.00, "d (mm)": 10.0, "α_kb": 2.51, "α_kt": 1.92},
        {"Διατομή": "Ρουλεμάν Β",   "x (mm)": 64.00, "d (mm)": 10.0, "α_kb": 1.00, "α_kt": 1.00},
        {"Διατομή": "Πινιόν 12T",   "x (mm)": 97.63, "d (mm)": 10.0, "α_kb": 1.00, "α_kt": 1.00},
    ])
else:
    def_L, def_xA, def_xB = 200.0, 30.0, 170.0
    def_ns, def_scale = 1500.0, 1.0
    def_loads = pd.DataFrame([
        {"Στοιχείο": "Γρανάζι 1", "x (mm)": 100.0, "Fy (N)": 500.0, "Fz (N)": 200.0, "ΔT (Nm)":  20.0},
        {"Στοιχείο": "Γρανάζι 2", "x (mm)": 140.0, "Fy (N)": 0.0,   "Fz (N)": 0.0,   "ΔT (Nm)": -20.0},
    ])
    def_segments = pd.DataFrame([
        {"Από x (mm)": 0.0, "Έως x (mm)": 200.0, "d (mm)": 20.0},
    ])
    def_sections = pd.DataFrame([
        {"Διατομή": "Διατομή 1", "x (mm)": 100.0, "d (mm)": 20.0, "α_kb": 1.00, "α_kt": 1.00},
    ])

L  = st.sidebar.number_input("Μήκος ατράκτου L (mm)", min_value=10.0, value=def_L, step=1.0)
xA = st.sidebar.number_input("Θέση Ρουλεμάν A, x_A (mm)", min_value=0.0, max_value=L, value=def_xA, step=1.0)
xB = st.sidebar.number_input("Θέση Ρουλεμάν B, x_B (mm)", min_value=0.0, max_value=L, value=def_xB, step=1.0)

if xB <= xA:
    st.error("Η θέση του Ρουλεμάν B (x_B) πρέπει να είναι μεγαλύτερη από του Ρουλεμάν A (x_A).")
    st.stop()

st.sidebar.header("2. Υλικό Ατράκτου")
mat_choice = st.sidebar.selectbox("Επιλογή Υλικού:", list(MATERIALS.keys()))
Re = st.sidebar.number_input("Όριο διαρροής Re (MPa)", min_value=50.0, value=MATERIALS[mat_choice]["Re"], step=10.0)
Rm = st.sidebar.number_input("Αντοχή θραύσης Rm (MPa)", min_value=100.0, value=MATERIALS[mat_choice]["Rm"], step=10.0)
E_mod = st.sidebar.number_input("Μέτρο ελαστικότητας E (MPa)", min_value=10000.0, value=MATERIALS[mat_choice]["E"], step=5000.0)
G_mod = st.sidebar.number_input("Μέτρο διάτμησης G (MPa)", min_value=5000.0, value=MATERIALS[mat_choice]["G"], step=5000.0)
a0 = st.sidebar.number_input("Λόγος καταπόνησης α0 (Στεργίου Σχ. 8.6)", min_value=0.1, max_value=1.5, value=0.7, step=0.1)

st.sidebar.header("3. Λειτουργία & Στόχοι")
n_s = st.sidebar.number_input("Στροφές ατράκτου n_s (rpm)", min_value=1.0, value=def_ns, step=50.0)
scale_nom = st.sidebar.number_input(
    "Λόγος Ονομ./Μέγιστου Φορτίου",
    min_value=0.05, max_value=1.0, value=def_scale, step=0.01, format="%.4f",
    help="Για τον Πρωτέα: I_nom / (I_max * K_s) = 9.87 / (30 * 1.5) = 0.2193. Αν τα φορτία είναι ήδη ονομαστικά, βάλε 1.0."
)
n_st_target = st.sidebar.number_input("Στόχος n_st (Στατικός)", min_value=1.0, value=2.0, step=0.1)
n_f_target  = st.sidebar.number_input("Στόχος n_f (Κόπωση)", min_value=1.0, value=2.0, step=0.1)
s0_target   = st.sidebar.number_input("Στόχος s0 (Ρουλεμάν)", min_value=1.0, value=2.0, step=0.1)
L10h_target = st.sidebar.number_input("Στόχος L10h (ώρες)", min_value=100.0, value=1000.0, step=100.0)

# ==============================================================================
# ΜΗΧΑΝΗ ΥΠΟΛΟΓΙΣΜΟΥ (ΜΗΧΑΝΙΚΗ + ΠΑΡΑΜΟΡΦΩΣΕΙΣ)
# ==============================================================================
def cumtrapz_np(y, x):
    dx = np.diff(x)
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * dx)
    return out

def get_diameter_profile(x, seg_df):
    clean = seg_df.dropna(subset=["Από x (mm)", "Έως x (mm)", "d (mm)"])
    if clean.empty:
        return np.full_like(x, 10.0)
    fallback_d = max(1.0, float(clean["d (mm)"].min()))
    d_x = np.full_like(x, fallback_d)
    for _, row in clean.iterrows():
        x0, x1, d_val = float(row["Από x (mm)"]), float(row["Έως x (mm)"]), max(1.0, float(row["d (mm)"]))
        mask = (x >= x0) & (x <= x1)
        d_x[mask] = d_val
    return d_x

def solve_beam(L, xA, xB, loads_df, seg_df, E_val, G_val):
    df_clean = loads_df.dropna(subset=["x (mm)", "Fy (N)", "Fz (N)", "ΔT (Nm)"])
    xs  = df_clean["x (mm)"].to_numpy(dtype=float)
    Fys = df_clean["Fy (N)"].to_numpy(dtype=float)
    Fzs = df_clean["Fz (N)"].to_numpy(dtype=float)
    dTs = df_clean["ΔT (Nm)"].to_numpy(dtype=float)

    R_By = np.sum(Fys * (xs - xA)) / (xB - xA)
    R_Ay = np.sum(Fys) - R_By
    R_Bz = np.sum(Fzs * (xs - xA)) / (xB - xA)
    R_Az = np.sum(Fzs) - R_Bz

    x = np.linspace(0, L, 1000)
    Vy = R_Ay * (x >= xA) + R_By * (x >= xB)
    Vz = R_Az * (x >= xA) + R_Bz * (x >= xB)
    My_Nmm = R_Ay * np.maximum(0.0, x - xA) + R_By * np.maximum(0.0, x - xB)
    Mz_Nmm = R_Az * np.maximum(0.0, x - xA) + R_Bz * np.maximum(0.0, x - xB)
    T_Nm   = np.zeros_like(x)

    for xi, Fyi, Fzi, dTi in zip(xs, Fys, Fzs, dTs):
        Vy     -= Fyi * (x >= xi)
        Vz     -= Fzi * (x >= xi)
        My_Nmm -= Fyi * np.maximum(0.0, x - xi)
        Mz_Nmm -= Fzi * np.maximum(0.0, x - xi)
        T_Nm   += dTi * (x >= xi)

    # Προφίλ διαμέτρου & ροπές αδράνειας
    d_x = get_diameter_profile(x, seg_df)
    I_b = (np.pi / 64.0) * (d_x ** 4)   # mm^4
    I_t = (np.pi / 32.0) * (d_x ** 4)   # mm^4

    # Αριθμητική διπλή ολοκλήρωση για βέλος κάμψης y(x), z(x) με y(xA)=y(xB)=0
    ky = My_Nmm / (E_val * I_b)
    kz = Mz_Nmm / (E_val * I_b)

    th_y0 = cumtrapz_np(ky, x)
    v_y0  = cumtrapz_np(th_y0, x)
    C1_y  = -(np.interp(xB, x, v_y0) - np.interp(xA, x, v_y0)) / (xB - xA)
    C2_y  = -np.interp(xA, x, v_y0) - C1_y * xA
    v_y   = v_y0 + C1_y * x + C2_y
    th_y  = th_y0 + C1_y

    th_z0 = cumtrapz_np(kz, x)
    v_z0  = cumtrapz_np(th_z0, x)
    C1_z  = -(np.interp(xB, x, v_z0) - np.interp(xA, x, v_z0)) / (xB - xA)
    C2_z  = -np.interp(xA, x, v_z0) - C1_z * xA
    v_z   = v_z0 + C1_z * x + C2_z
    th_z  = th_z0 + C1_z

    f_res  = np.sqrt(v_y**2 + v_z**2)
    beta_A = float(np.hypot(np.interp(xA, x, th_y), np.interp(xA, x, th_z)))
    beta_B = float(np.hypot(np.interp(xB, x, th_y), np.interp(xB, x, th_z)))

    # Γωνία στρέψης φ(x) σε μοίρες (Στεργίου Σχ. 8.15 & 8.17)
    dphi_dx_deg = (180.0 / np.pi) * (np.abs(T_Nm) * 1000.0) / (G_val * I_t)
    phi_deg = cumtrapz_np(dphi_dx_deg, x)
    phi_total = float(phi_deg[-1])
    t_active = np.abs(T_Nm) > 1e-6
    L_twisted = float(x[t_active][-1] - x[t_active][0]) if np.any(t_active) else L
    phi_per_m = (phi_total / (L_twisted / 1000.0)) if L_twisted > 0 else 0.0

    return {
        "R_Ay": R_Ay, "R_Az": R_Az, "Fr_A": float(np.hypot(R_Ay, R_Az)),
        "R_By": R_By, "R_Bz": R_Bz, "Fr_B": float(np.hypot(R_By, R_Bz)),
        "x": x, "Vy": Vy, "Vz": Vz, "V_res": np.sqrt(Vy**2 + Vz**2),
        "My": My_Nmm / 1000.0, "Mz": Mz_Nmm / 1000.0,
        "M_res": np.sqrt(My_Nmm**2 + Mz_Nmm**2) / 1000.0,
        "T": T_Nm, "d_x": d_x,
        "f_res": f_res, "f_max": float(np.max(f_res)), "x_f_max": float(x[np.argmax(f_res)]),
        "beta_A": beta_A, "beta_B": beta_B,
        "phi_deg": phi_deg, "phi_total": phi_total, "phi_per_m": phi_per_m, "L_twisted": L_twisted,
        "xs": xs, "Fys": Fys, "Fzs": Fzs, "dTs": dTs,
        "load_names": df_clean["Στοιχείο"].astype(str).tolist()
    }

def eval_internal_at_x(x_val, xA, xB, res):
    eps = 1e-5
    vals = []
    for xv in (x_val - eps, x_val + eps):
        Vy = res["R_Ay"] * (xv >= xA) + res["R_By"] * (xv >= xB)
        Vz = res["R_Az"] * (xv >= xA) + res["R_Bz"] * (xv >= xB)
        My = res["R_Ay"] * max(0.0, xv - xA) + res["R_By"] * max(0.0, xv - xB)
        Mz = res["R_Az"] * max(0.0, xv - xA) + res["R_Bz"] * max(0.0, xv - xB)
        T  = 0.0
        for xi, Fyi, Fzi, dTi in zip(res["xs"], res["Fys"], res["Fzs"], res["dTs"]):
            Vy -= Fyi * (xv >= xi)
            Vz -= Fzi * (xv >= xi)
            My -= Fyi * max(0.0, xv - xi)
            Mz -= Fzi * max(0.0, xv - xi)
            T  += dTi * (xv >= xi)
        vals.append((np.hypot(Vy, Vz), np.hypot(My, Mz), abs(T) * 1000.0))
    return max(vals[0][0], vals[1][0]), max(vals[0][1], vals[1][1]), max(vals[0][2], vals[1][2])

def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    return buf.getvalue()

# ==============================================================================
# TABS ΕΦΑΡΜΟΓΗΣ (5 ΚΑΡΤΕΛΕΣ)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Γεωμετρία, Φορτία & Διαγράμματα",
    "🔩 2. Έλεγχος Αντοχής",
    "📐 3. Παραμορφώσεις",
    "⭕ 4. Έλεγχος Ρουλεμάν",
    "📋 5. Σύγκριση Σεναρίων"
])

# --- TAB 1: ΓΕΩΜΕΤΡΙΑ, ΦΟΡΤΙΑ & ΔΙΑΓΡΑΜΜΑΤΑ ---
with tab1:
    # Ενσωματωμένος Υπολογιστής Φορτίων (Αλυσίδες & Γρανάζια)
    with st.expander("🧮 Υπολογιστής Φορτίων (Αλυσίδες & Οδοντωτοί Τροχοί)"):
        calc_type = st.radio("Τύπος Μετάδοσης:", ["Αλυσοτροχός (Chain/Sprocket)", "Κανονικό Γρανάζι (Spur Gear, α=20°)"], horizontal=True)
        if calc_type.startswith("Αλυσοτροχός"):
            cc1, cc2, cc3, cc4 = st.columns(4)
            T_in = cc1.number_input("Ροπή ατράκτου Ts (Nm)", min_value=0.01, value=6.467, step=0.5, format="%.3f")
            z_ch = cc2.number_input("Αριθμός δοντιών z", min_value=5, value=29, step=1)
            p_ch = cc3.number_input("Βήμα αλυσίδας p (mm)", min_value=1.0, value=6.0, step=0.5)
            Ks_c = cc4.number_input("Service factor Ks", min_value=1.0, value=1.5, step=0.1)

            r_pitch = p_ch / (2.0 * math.sin(math.radians(180.0 / z_ch)))
            Td_calc = T_in * Ks_c
            Fd_calc = (Td_calc * 1000.0) / r_pitch

            r1, r2, r3 = st.columns(3)
            r1.metric("Αρχική Ακτίνα r", f"{r_pitch:.2f} mm")
            r2.metric("Σχεδιαστική Ροπή Td", f"{Td_calc:.2f} Nm")
            r3.metric("Σχεδιαστική Δύναμη Fd", f"{Fd_calc:.2f} N")
        else:
            gc1, gc2, gc3, gc4 = st.columns(4)
            T_g  = gc1.number_input("Ροπή T (Nm)", min_value=0.1, value=50.0, step=5.0)
            m_g  = gc2.number_input("Module m (mm)", min_value=0.5, value=2.0, step=0.5)
            z_g  = gc3.number_input("Δόντια z", min_value=8, value=30, step=1)
            Ks_g = gc4.number_input("Service factor Ks ", min_value=1.0, value=1.25, step=0.05)

            d0_g = m_g * z_g
            Td_g = T_g * Ks_g
            Fu_g = (2.0 * Td_g * 1000.0) / d0_g
            Fr_g = Fu_g * math.tan(math.radians(20.0))

            r1, r2, r3 = st.columns(3)
            r1.metric("Βήματος Διάμετρος d0", f"{d0_g:.2f} mm")
            r2.metric("Περιφερειακή Fu", f"{Fu_g:.2f} N")
            r3.metric("Ακτινική Fr (α=20°)", f"{Fr_g:.2f} N")

    # Δύο πίνακες δίπλα-δίπλα: Φορτία + Βαθμίδες Ατράκτου
    col_t1, col_t2 = st.columns([1.35, 0.95])
    with col_t1:
        st.subheader("Εξωτερικά Φορτία & Ροπές")
        loads_df = st.data_editor(def_loads, num_rows="dynamic", use_container_width=True, key=f"loads_{preset}")
    with col_t2:
        st.subheader("Βαθμίδες Ατράκτου (Σκαρίφημα & Κάμψη)")
        seg_df = st.data_editor(def_segments, num_rows="dynamic", use_container_width=True, key=f"segs_{preset}")

    res = solve_beam(L, xA, xB, loads_df, seg_df, E_mod, G_mod)

    V_max_val = float(np.max(res["V_res"]))
    M_max_val = float(np.max(res["M_res"]))
    T_max_val = float(np.max(np.abs(res["T"])))
    x_M_max   = float(res["x"][np.argmax(res["M_res"])])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ρουλεμάν A (Fr_A)", f"{res['Fr_A']:.2f} N", f"Ry={res['R_Ay']:.1f} | Rz={res['R_Az']:.1f}")
    c2.metric("Ρουλεμάν B (Fr_B)", f"{res['Fr_B']:.2f} N", f"Ry={res['R_By']:.1f} | Rz={res['R_Bz']:.1f}")
    c3.metric("Μέγιστη Κάμψη M_max", f"{M_max_val:.2f} Nm", f"x = {x_M_max:.2f} mm")
    c4.metric("Μέγιστη Στρέψη T_max", f"{T_max_val:.2f} Nm")

    # 2D Σκαρίφημα + V, M, T (compact μέγεθος) & Πίνακας Μέγιστων δεξιά
    col_plot, col_info = st.columns([1.1, 0.9])

    with col_plot:
        fig, (ax0, ax1, ax2, ax3) = plt.subplots(
            4, 1, figsize=(6.2, 5.6), sharex=True,
            gridspec_kw={"height_ratios": [1.1, 1, 1, 1]}
        )

        # --- ax0: 2D Σκαρίφημα Ατράκτου ---
        seg_clean = seg_df.dropna(subset=["Από x (mm)", "Έως x (mm)", "d (mm)"])
        max_d_plot = max(10.0, float(seg_clean["d (mm)"].max())) if not seg_clean.empty else 14.0
        for _, srow in seg_clean.iterrows():
            sx0, sx1, sd = float(srow["Από x (mm)"]), float(srow["Έως x (mm)"]), float(srow["d (mm)"])
            rect = patches.Rectangle((sx0, -sd / 2.0), sx1 - sx0, sd, facecolor="#b0bec5", edgecolor="#263238", lw=1.2)
            ax0.add_patch(rect)

        ax0.axhline(0, color="#455a64", ls="-.", lw=0.7)
        # Ρουλεμάν A & B (τρίγωνα στήριξης)
        for xb_pos, lbl in [(xA, "A"), (xB, "B")]:
            d_at_b = float(np.interp(xb_pos, res["x"], res["d_x"]))
            ax0.plot(xb_pos, -d_at_b / 2.0 - max_d_plot * 0.12, marker="^", markersize=7, color="#1565c0")
            ax0.text(xb_pos, -d_at_b / 2.0 - max_d_plot * 0.48, lbl, ha="center", va="top", fontsize=8, fontweight="bold", color="#1565c0")

        # Βέλη εξωτερικών δυνάμεων
        for xi, Fyi, Fzi, lname in zip(res["xs"], res["Fys"], res["Fzs"], res["load_names"]):
            F_mag = np.hypot(Fyi, Fzi)
            if F_mag > 0:
                d_at_f = float(np.interp(xi, res["x"], res["d_x"]))
                y_start = d_at_f / 2.0 + max_d_plot * 0.65
                y_end   = d_at_f / 2.0 + max_d_plot * 0.05
                ax0.annotate("", xy=(xi, y_end), xytext=(xi, y_start),
                             arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.6))
                ax0.text(xi, y_start + max_d_plot * 0.08, f"{F_mag:.0f}N", ha="center", va="bottom", fontsize=7, color="#c62828")

        ax0.set_ylim(-max_d_plot * 1.15, max_d_plot * 1.45)
        ax0.set_xlim(-L * 0.04, L * 1.04)
        ax0.set_ylabel("Ø [mm]", fontsize=8)
        ax0.set_title("2D Σκαρίφημα Ατράκτου & Φορτίων", fontsize=9)
        ax0.tick_params(labelsize=7)
        ax0.grid(True, axis="x", alpha=0.3)

        # --- ax1: V(x) ---
        ax1.plot(res["x"], res["Vy"], label="Vy(x)", color="#1f77b4", lw=1.4)
        if np.any(res["Vz"] != 0):
            ax1.plot(res["x"], res["Vz"], label="Vz(x)", linestyle="--", color="#ff7f0e", lw=1.4)
        ax1.axhline(0, color="black", lw=0.7)
        ax1.set_ylabel("V [N]", fontsize=8); ax1.set_title("Τέμνουσες Δυνάμεις V(x)", fontsize=9)
        ax1.legend(fontsize=7); ax1.grid(True, alpha=0.4); ax1.tick_params(labelsize=7)

        # --- ax2: M(x) ---
        ax2.plot(res["x"], res["M_res"], label="M_res(x)", color="#d62728", lw=1.5)
        ax2.axhline(0, color="black", lw=0.7)
        ax2.set_ylabel("M [Nm]", fontsize=8); ax2.set_title("Συνισταμένη Καμπτική Ροπή M(x)", fontsize=9)
        ax2.legend(fontsize=7); ax2.grid(True, alpha=0.4); ax2.tick_params(labelsize=7)

        # --- ax3: T(x) ---
        ax3.plot(res["x"], res["T"], label="T(x)", color="#2ca02c", lw=1.5)
        ax3.axhline(0, color="black", lw=0.7)
        ax3.set_ylabel("T [Nm]", fontsize=8); ax3.set_xlabel("Θέση x [mm]", fontsize=8)
        ax3.set_title("Στρεπτική Ροπή T(x)", fontsize=9)
        ax3.legend(fontsize=7); ax3.grid(True, alpha=0.4); ax3.tick_params(labelsize=7)

        plt.tight_layout()
        st.pyplot(fig)
        png_vmt = fig_to_png_bytes(fig)
        plt.close(fig)

    with col_info:
        st.markdown("#### Πίνακας Μέγιστων Εντατικών Μεγεθών")
        v_mask = np.isclose(res["V_res"], V_max_val, rtol=1e-3)
        t_mask = np.isclose(np.abs(res["T"]), T_max_val, rtol=1e-3)
        v_range = f"{res['x'][v_mask][0]:.1f} – {res['x'][v_mask][-1]:.1f} mm" if np.any(v_mask) else "-"
        t_range = f"{res['x'][t_mask][0]:.1f} – {res['x'][t_mask][-1]:.1f} mm" if (np.any(t_mask) and T_max_val > 0) else "-"

        max_df = pd.DataFrame([
            {"Μέγεθος": "Μέγιστη Τέμνουσα V_max", "Τιμή": f"{V_max_val:.2f} N",  "Θέση / Διάστημα": v_range},
            {"Μέγεθος": "Μέγιστη Καμπτική M_max", "Τιμή": f"{M_max_val:.2f} Nm", "Θέση / Διάστημα": f"x = {x_M_max:.2f} mm"},
            {"Μέγεθος": "Μέγιστη Στρεπτική T_max", "Τιμή": f"{T_max_val:.2f} Nm", "Θέση / Διάστημα": t_range},
        ])
        st.dataframe(max_df, use_container_width=True, hide_index=True)

        st.download_button(
            label="📥 Κατέβασμα Διαγραμμάτων (PNG 300 DPI)",
            data=png_vmt,
            file_name="shaft_vmt_diagrams.png",
            mime="image/png",
            use_container_width=True
        )

# --- TAB 2: ΕΛΕΓΧΟΣ ΑΝΤΟΧΗΣ ΑΤΡΑΚΤΟΥ ---
with tab2:
    st.subheader("Κρίσιμες Διατομές Ατράκτου (Στατικός & Κόπωση)")
    sec_df = st.data_editor(def_sections, num_rows="dynamic", use_container_width=True, key=f"sec_{preset}")
    sec_clean = sec_df.dropna(subset=["x (mm)", "d (mm)", "α_kb", "α_kt"])

    sigma_bW = 0.5 * Rm
    rows = []
    shaft_diags = []

    for _, row in sec_clean.iterrows():
        name = str(row["Διατομή"])
        xv   = float(row["x (mm)"])
        d    = float(row["d (mm)"])
        akb  = float(row["α_kb"])
        akt  = float(row["α_kt"])

        V_v, M_v, T_v = eval_internal_at_x(xv, xA, xB, res)

        sb = (32.0 * M_v) / (np.pi * d**3)
        tt = (16.0 * T_v) / (np.pi * d**3)
        tv = (16.0 * V_v) / (3.0 * np.pi * d**2)

        sb_max = sb * akb
        tt_max = tt * akt

        seq_A = np.sqrt(sb_max**2 + 3.0 * tt_max**2)
        seq_B = np.sqrt(3.0) * (tt_max + tv)
        seq   = max(seq_A, seq_B)
        n_st  = Re / seq if seq > 0 else np.inf

        sv_nom = np.sqrt((sb_max * scale_nom)**2 + 3.0 * (a0 * tt_max * scale_nom)**2)
        n_f    = sigma_bW / sv_nom if sv_nom > 0 else np.inf

        ok_st = n_st >= n_st_target
        ok_nf = n_f >= n_f_target
        status = "✅ PASS" if (ok_st and ok_nf) else "❌ FAIL"

        rows.append({
            "Διατομή": name, "x (mm)": round(xv, 2), "d (mm)": d,
            "M (Nm)": round(M_v / 1000.0, 2), "T (Nm)": round(T_v / 1000.0, 2),
            "σ_eq (MPa)": round(seq, 2), "n_st": round(n_st, 2),
            "σ_v,nom (MPa)": round(sv_nom, 2), "n_f": round(n_f, 2),
            "Έλεγχος": status
        })

        if not (ok_st and ok_nf):
            d_min_st = d * np.cbrt(n_st_target / n_st) if not ok_st else d
            d_min_nf = d * np.cbrt(n_f_target / n_f) if not ok_nf else d
            shaft_diags.append((name, xv, d, max(d_min_st, d_min_nf), n_st, n_f))

    res_sec_df = pd.DataFrame(rows)
    st.dataframe(res_sec_df, use_container_width=True, hide_index=True)

    min_n_st = float(res_sec_df["n_st"].min()) if not res_sec_df.empty else 0.0
    min_n_f  = float(res_sec_df["n_f"].min())  if not res_sec_df.empty else 0.0
    max_d_shaft = float(sec_clean["d (mm)"].max()) if not sec_clean.empty else 0.0
    shaft_ok = len(shaft_diags) == 0 and not res_sec_df.empty

    if shaft_ok:
        st.success(f"🎉 ΣΥΝΟΛΙΚΟΣ ΕΛΕΓΧΟΣ ΑΤΡΑΚΤΟΥ: PASS (min n_st = {min_n_st:.2f}, min n_f = {min_n_f:.2f})")
    else:
        st.error("⚠️ ΣΥΝΟΛΙΚΟΣ ΕΛΕΓΧΟΣ ΑΤΡΑΚΤΟΥ: FAIL — Διαγνωστικό Αστοχίας:")
        for name, xv, d, d_min, nst, nf in shaft_diags:
            st.warning(
                f"**{name} (x = {xv:.2f} mm):** n_st = {nst:.2f}, n_f = {nf:.2f} → "
                f"Απαιτείται ελάχιστη διάμετρος **d ≥ {d_min:.2f} mm** (τρέχουσα: {d:.1f} mm).\n\n"
                f"📌 *Πού να ανατρέξεις:* Στεργίου Πίν. 11-5 / SKF Catalogue (επόμενη οπή ρουλεμάν), "
                f"ISO 683-2 Table 8 (αντοχή υλικού), Shigley Fig. A-15-9 (νέα α_kb, α_kt)."
            )

# --- TAB 3: ΠΑΡΑΜΟΡΦΩΣΕΙΣ (ΣΤΕΡΓΙΟΥ ΚΕΦ. 8.3) ---
with tab3:
    st.subheader("Έλεγχος Παραμορφώσεων: Βέλος Κάμψης & Γωνία Στρέψης (Στεργίου Κεφ. 8.3)")

    l_span = xB - xA
    f_all_strict = 0.0003 * l_span   # Στεργίου σελ. 205 (n > 1500 rpm)
    f_all_loose  = 0.0005 * l_span
    phi_nom_per_m = res["phi_per_m"] * scale_nom

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Μέγιστο Βέλος f_max (Peak)", f"{res['f_max']:.4f} mm", f"x = {res['x_f_max']:.1f} mm")
    d2.metric("Μέγιστο Βέλος (Ονομ.)", f"{res['f_max'] * scale_nom:.4f} mm", f"Όριο: {f_all_strict:.3f}–{f_all_loose:.3f} mm")
    d3.metric("Κλίσεις Ρουλεμάν (Peak)", f"βB = {res['beta_B']*1000:.2f} mrad", f"βA = {res['beta_A']*1000:.2f} mrad")
    d4.metric("Γωνία Στρέψης φ (Peak)", f"{res['phi_total']:.3f}°", f"{res['phi_per_m']:.2f}°/m (Ονομ: {phi_nom_per_m:.2f}°/m)")

    col_def_plot, col_def_info = st.columns([1.1, 0.9])
    with col_def_plot:
        fig_d, (axd1, axd2) = plt.subplots(2, 1, figsize=(6.2, 3.8), sharex=True)
        axd1.plot(res["x"], res["f_res"], color="#6a1b9a", lw=1.6, label="f(x) — Peak")
        axd1.plot(res["x"], res["f_res"] * scale_nom, color="#ab47bc", ls="--", lw=1.2, label="f(x) — Ονομαστικό")
        axd1.axvline(xA, color="#1565c0", ls=":", lw=1, label="Ρουλεμάν A, B")
        axd1.axvline(xB, color="#1565c0", ls=":", lw=1)
        axd1.set_ylabel("f(x) [mm]", fontsize=8)
        axd1.set_title("Ελαστική Γραμμή (Βέλος Κάμψης)", fontsize=9)
        axd1.legend(fontsize=7); axd1.grid(True, alpha=0.4); axd1.tick_params(labelsize=7)

        axd2.plot(res["x"], res["phi_deg"], color="#00838f", lw=1.6, label="φ(x) — Peak")
        axd2.plot(res["x"], res["phi_deg"] * scale_nom, color="#26c6da", ls="--", lw=1.2, label="φ(x) — Ονομαστικό")
        axd2.set_ylabel("φ(x) [°]", fontsize=8); axd2.set_xlabel("Θέση x [mm]", fontsize=8)
        axd2.set_title("Αθροιστική Γωνία Στρέψης φ(x)", fontsize=9)
        axd2.legend(fontsize=7); axd2.grid(True, alpha=0.4); axd2.tick_params(labelsize=7)

        plt.tight_layout()
        st.pyplot(fig_d)
        png_def = fig_to_png_bytes(fig_d)
        plt.close(fig_d)

    with col_def_info:
        st.markdown("#### Ενδεικτικά Όρια (Στεργίου σελ. 205 & 208)")
        st.info(
            f"• **Βέλος κάμψης $f$:** Εμπειρικό όριο $(0.3 \\dots 0.5)\\cdot 10^{{-3}} \\cdot l_{{AB}} = {f_all_strict:.4f} \\dots {f_all_loose:.4f}\\text{{ mm}}$.\n\n"
            f"• **Κλίση σε ρουλεμάν $\\beta$:** Για ένσφαιρα βαθιάς αύλακας τυπικό όριο $2 \\dots 10\\text{{ mrad}}$ ($1\\text{{ mrad}} = 0.001\\text{{ rad}}$).\n\n"
            f"• **Γωνία στρέψης $\\varphi$:** Εμπειρικό όριο $0.25^\\circ \\dots 0.50^\\circ / \\text{{m}}$ σε μακριές ατράκτους μετάδοσης (εδώ μήκος στρέψης $L_T = {res['L_twisted']:.1f}\\text{{ mm}}$)."
        )
        st.download_button(
            label="📥 Κατέβασμα Διαγράμματος Παραμορφώσεων (PNG)",
            data=png_def,
            file_name="shaft_deformations.png",
            mime="image/png",
            use_container_width=True
        )

# --- TAB 4: ΕΛΕΓΧΟΣ ΡΟΥΛΕΜΑΝ ---
with tab4:
    st.subheader("Ανεξάρτητος Έλεγχος Ρουλεμάν A & B")
    colA, colB = st.columns(2)

    def bearing_panel(col, label, Fr_max, key_prefix):
        with col:
            st.markdown(f"### {label}")
            b_choice = st.selectbox(f"Κατάλογος ({label}):", list(BEARINGS_DB.keys()), key=f"{key_prefix}_sel")
            b = BEARINGS_DB[b_choice]

            c_1, c_2 = st.columns(2)
            C_val   = c_1.number_input("Δυναμικό C (N)", min_value=100.0, value=b["C"], step=100.0, key=f"{key_prefix}_C")
            C0_val  = c_2.number_input("Στατικό C0 (N)", min_value=100.0, value=b["C0"], step=100.0, key=f"{key_prefix}_C0")
            nlim_v  = c_1.number_input("Όριο στροφών (rpm)", min_value=100.0, value=b["n_lim"], step=1000.0, key=f"{key_prefix}_nlim")
            da_min  = c_2.number_input("Ελάχ. ώμος da_min (mm)", min_value=1.0, value=b["da_min"], step=1.0, key=f"{key_prefix}_da")

            P0 = Fr_max
            P_nom = P0 * scale_nom
            s0 = C0_val / P0 if P0 > 0 else np.inf
            L10 = (C_val / P_nom) ** 3 if P_nom > 0 else np.inf
            L10h = (1e6 / (60.0 * n_s)) * L10 if P_nom > 0 else np.inf

            ok_s0  = s0 >= s0_target
            ok_L10 = L10h >= L10h_target
            ok_spd = n_s < nlim_v
            ok_sh  = max_d_shaft >= da_min
            ok_all = ok_s0 and ok_L10 and ok_spd and ok_sh

            m1, m2, m3 = st.columns(3)
            m1.metric("s0 (Στατικός)", f"{s0:.2f}", "PASS" if ok_s0 else "FAIL")
            m2.metric("L10h (ώρες)", f"{L10h:,.0f}", "PASS" if ok_L10 else "FAIL")
            m3.metric("Ώμος D_max", f"{max_d_shaft:.1f} mm", "PASS" if ok_sh else f"< {da_min:.1f}")

            if ok_all:
                st.success(f"✅ {label}: PASS (P0 = {P0:.1f} N, P_nom = {P_nom:.1f} N, n_s < {nlim_v:.0f} rpm)")
            else:
                st.error(f"❌ {label}: FAIL")
                if not ok_s0:
                    st.warning(f"Απαιτείται **C0 ≥ {s0_target * P0:.0f} N** ({s0_target * P0 / 1000:.2f} kN) → Δες Στεργίου Πίν. 11-5 ή SKF Catalogue (σειρά 62/63).")
                if not ok_L10:
                    C_req = P_nom * ((L10h_target * 60.0 * n_s / 1e6) ** (1.0 / 3.0))
                    st.warning(f"Απαιτείται **C ≥ {C_req:.0f} N** ({C_req / 1000:.2f} kN).")
                if not ok_spd:
                    st.warning("Οι στροφές ξεπερνούν το όριο! Δοκίμασε ρουλεμάν `-2Z` ή ανοιχτό.")
                if not ok_sh:
                    st.warning(f"Μικρή διάμετρος ώμου (D_max = {max_d_shaft:.1f} mm < da_min = {da_min:.1f} mm). Αύξησε τη διάμετρο του μεσαίου τμήματος.")

            return {"name": b_choice.split(" (")[0], "s0": s0, "L10h": L10h, "ok": ok_all}

    bA_res = bearing_panel(colA, "Ρουλεμάν A", res["Fr_A"], "bA")
    bB_res = bearing_panel(colB, "Ρουλεμάν B", res["Fr_B"], "bB")

# --- TAB 5: ΣΥΓΚΡΙΣΗ ΣΕΝΑΡΙΩΝ ---
with tab5:
    st.subheader("Αποθήκευση & Σύγκριση Σεναρίων (Multi-Scenario)")

    bearings_ok = bA_res["ok"] and bB_res["ok"]
    overall_ok  = shaft_ok and bearings_ok

    col_name, col_btn, col_clr = st.columns([2.5, 1.2, 1.0])
    scen_name = col_name.text_input(
        "Όνομα Σεναρίου:",
        value=f"{bB_res['name']} | D_max={max_d_shaft:.0f}mm",
        label_visibility="collapsed"
    )

    if col_btn.button("💾 Αποθήκευση Σεναρίου", use_container_width=True):
        st.session_state["saved_scenarios"].append({
            "Σενάριο": scen_name,
            "Υλικό": mat_choice.split(" (")[0],
            "min n_st": round(min_n_st, 2),
            "min n_f": round(min_n_f, 2),
            "f_max (mm)": round(res["f_max"], 4),
            "φ (°)": round(res["phi_total"], 3),
            "Ρουλεμάν A": bA_res["name"],
            "s0_A": round(bA_res["s0"], 2),
            "L10h_A (h)": round(bA_res["L10h"], 1),
            "Ρουλεμάν B": bB_res["name"],
            "s0_B": round(bB_res["s0"], 2),
            "L10h_B (h)": round(bB_res["L10h"], 1),
            "Άτρακτος": "PASS" if shaft_ok else "FAIL",
            "Ρουλεμάν": "PASS" if bearings_ok else "FAIL",
            "ΤΕΛΙΚΟ": "✅ PASS" if overall_ok else "❌ FAIL"
        })
        st.toast(f"Αποθηκεύτηκε το σενάριο: {scen_name}")

    if col_clr.button("🗑️ Καθαρισμός", use_container_width=True):
        st.session_state["saved_scenarios"] = []
        st.rerun()

    if st.session_state["saved_scenarios"]:
        comp_df = pd.DataFrame(st.session_state["saved_scenarios"])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        csv_data = comp_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 Κατέβασμα Πίνακα σε CSV (Excel)",
            data=csv_data,
            file_name="shaft_scenarios_comparison.csv",
            mime="text/csv"
        )
    else:
        st.info("Ρύθμισε παραμέτρους στα Tabs 1–4 και πάτα **«💾 Αποθήκευση Σεναρίου»** για να χτίσεις τον συγκριτικό πίνακα.")