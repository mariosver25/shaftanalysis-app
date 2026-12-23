import base64
import datetime
import html as html_lib
import io
import json
import math
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from data.materials import MATERIALS_DB, get_material_props
from data.bearings import get_all_bearings
from core.beam_solver import solve_beam, eval_internal_at_x, detect_shoulders
from core.stress_concentration import (
    GEOM_TYPES,
    calc_stress_concentration,
    effective_fatigue_factors,
)
from core.bearing_selector import (
    evaluate_bearing,
    pick_best_bearing,
)

# ==============================================================================
# PAGE CONFIG & CARBON AMBER THEME (HIGH-CONTRAST CSS)
# ==============================================================================
st.set_page_config(
    page_title="Shaft & Bearing Studio",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

CARBON_AMBER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --bg: #0E0E10;
    --surface: #19191D;
    --surface-2: #222228;
    --border: #2E2E36;
    --border-strong: #454552;
    --text: #F4F4F5;
    --text-sec: #D4D4D8;
    --accent: #F59E0B;
    --accent-soft: #FBBF24;
    --pass: #22C55E;
    --warn: #F59E0B;
    --fail: #EF4444;
}

/* Base typography & high contrast */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text) !important;
}
.stApp {
    background-color: var(--bg);
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(14, 14, 16, 0.90);
    backdrop-filter: blur(8px);
}
.block-container {
    padding-top: 2.0rem;
    padding-bottom: 2.5rem;
    max-width: 1340px;
}

/* Prominent readable labels everywhere */
label,
div[data-testid="stWidgetLabel"] p,
div[data-testid="stMarkdownContainer"] p,
.stRadio label span,
.stCheckbox label span {
    color: #F4F4F5 !important;
    font-size: 0.90rem !important;
    font-weight: 600 !important;
}
div[data-testid="stCaptionContainer"] p,
small {
    color: #D4D4D8 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--surface);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.4rem;
}
section[data-testid="stSidebar"] h5 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Inputs & Selects (Carbon dark with crisp text) */
input[type="number"],
input[type="text"],
div[data-baseweb="select"] > div {
    background-color: #121215 !important;
    color: #FFFFFF !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 7px !important;
    font-weight: 600 !important;
}
input[type="number"]:focus,
input[type="text"]:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}
input[type="number"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.95rem !important;
}
input:disabled {
    color: #D4D4D8 !important;
    -webkit-text-fill-color: #D4D4D8 !important;
    opacity: 0.85 !important;
}
div[data-testid="stMetricValue"],
div[data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Primary Buttons: Dark text on Amber for maximum contrast */
button[kind="primary"] {
    background-color: #F59E0B !important;
    color: #0E0E10 !important;
    border: 1px solid #FBBF24 !important;
    font-weight: 700 !important;
}
button[kind="primary"] p {
    color: #0E0E10 !important;
    font-weight: 700 !important;
}
button[kind="primary"]:hover {
    background-color: #FBBF24 !important;
}
button[kind="secondary"] {
    background-color: #1F1F24 !important;
    color: #F4F4F5 !important;
    border: 1px solid #3F3F46 !important;
    font-weight: 600 !important;
}
button[kind="secondary"]:hover {
    border-color: #F59E0B !important;
    color: #FBBF24 !important;
}

/* Brand Header */
.app-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 0.75rem;
    margin-bottom: 1.15rem;
    border-bottom: 1px solid var(--border-strong);
}
.app-title {
    font-size: 1.62rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    margin: 0;
}
.app-sub {
    font-size: 0.82rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.05em;
}

/* FULL-ILLUMINATED TOP STATUS CARDS */
.status-card {
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.45rem;
    transition: all 0.2s ease;
}
.status-card.pass {
    background: linear-gradient(135deg, #0D3A22 0%, #072214 100%);
    border: 1.5px solid #22C55E;
    box-shadow: 0 0 18px rgba(34, 197, 94, 0.22);
}
.status-card.warn {
    background: linear-gradient(135deg, #472805 0%, #2B1703 100%);
    border: 1.5px solid #F59E0B;
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.24);
}
.status-card.fail {
    background: linear-gradient(135deg, #4C0D0D 0%, #2C0707 100%);
    border: 1.5px solid #EF4444;
    box-shadow: 0 0 20px rgba(239, 68, 68, 0.30);
}
.status-card.amber {
    background: linear-gradient(135deg, #2B2111 0%, #1B1610 100%);
    border: 1.5px solid #D97706;
    box-shadow: 0 0 14px rgba(245, 158, 11, 0.16);
}
.status-card.idle {
    background: var(--surface);
    border: 1px solid var(--border);
}

.sc-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.30rem;
}
.sc-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #E4E4E7;
}
.sc-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.20rem;
    font-weight: 700;
    color: #FFFFFF;
}
.sc-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.79rem;
    font-weight: 600;
    color: #E4E4E7;
    margin-top: 0.16rem;
}

/* Pill Badges */
.pill {
    display: inline-block;
    padding: 0.14rem 0.58rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.pill.pass  { background: #14532D; color: #86EFAC; border: 1px solid #22C55E; }
.pill.warn  { background: #78350F; color: #FDE68A; border: 1px solid #F59E0B; }
.pill.fail  { background: #7F1D1D; color: #FECACA; border: 1px solid #EF4444; }
.pill.amber { background: #451A03; color: #FCD34D; border: 1px solid #F59E0B; }
.pill.neutral { background: #27272A; color: #F4F4F5; border: 1px solid #52525B; }

.meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
    margin: 0.25rem 0 0.85rem 0;
}

/* Tabs */
div[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.94rem;
    font-weight: 600;
    color: #D4D4D8;
    padding: 0.6rem 1.0rem;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #F59E0B !important;
    font-weight: 700;
}
div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
    background-color: #F59E0B !important;
}

/* Containers / Borders */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border-color: var(--border) !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.30);
}

/* Metrics */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.6rem 0.8rem;
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    color: #D4D4D8 !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.18rem !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
}

/* Section Headers */
.sec-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.01em;
    border-left: 3px solid var(--accent);
    padding-left: 0.58rem;
    margin: 0.25rem 0 0.7rem 0;
}

/* Undo Bar */
.undo-bar {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 0.62rem 0.95rem;
    font-size: 0.88rem;
    font-weight: 500;
    color: #F4F4F5;
}
.undo-bar code {
    background: #27272A;
    color: #FBBF24;
    padding: 0.1rem 0.35rem;
    border-radius: 4px;
    font-weight: 700;
}

/* CUSTOM CARBON-AMBER HTML TABLES */
.eng-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 9px;
    background: var(--surface);
    margin: 0.25rem 0 0.85rem 0;
}
.eng-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    color: #F4F4F5;
}
.eng-table thead th {
    background: #232329;
    color: #FBBF24;
    font-weight: 700;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.62rem 0.72rem;
    border-bottom: 1.5px solid #3F3F46;
    text-align: center;
    white-space: nowrap;
}
.eng-table thead th:first-child {
    text-align: left;
}
.eng-table tbody td {
    padding: 0.56rem 0.72rem;
    border-bottom: 1px solid #27272E;
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
    font-weight: 500;
    color: #F4F4F5;
    white-space: nowrap;
}
.eng-table tbody td:first-child {
    text-align: left;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    color: #FFFFFF;
}
.eng-table tbody tr:last-child td {
    border-bottom: none;
}
.eng-table tbody tr:hover td {
    background-color: #222229;
}
.eng-table td.cell-pass {
    background-color: #0D3A22 !important;
    color: #86EFAC !important;
    font-weight: 700 !important;
}
.eng-table td.cell-warn {
    background-color: #472805 !important;
    color: #FDE68A !important;
    font-weight: 700 !important;
}
.eng-table td.cell-fail {
    background-color: #4C0D0D !important;
    color: #FECACA !important;
    font-weight: 700 !important;
}
</style>
"""
st.markdown(CARBON_AMBER_CSS, unsafe_allow_html=True)

# ==============================================================================
# ΣΤΑΘΕΡΕΣ MARIN (SHIGLEY TABLE 6-2), ΠΥΚΝΟΤΗΤΑ & ΟΡΙΑ SKF
# ==============================================================================
SURFACE_FINISH_DB = {
    "Λειασμένος (Ground)":                    (1.58, -0.085),
    "Τορνευμένος / Ψυχρής έλασης (Machined)": (4.51, -0.265),
    "Θερμής έλασης (Hot-rolled)":             (57.7, -0.718),
}
SKF_MISALIGN_MAX_MRAD = 2.909  # 10' (SKF single-row deep groove ball bearings)
STEEL_DENSITY_KG_MM3  = 7.85e-6
_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

PRESETS = {
    "— Κενό Project —": None,
    "Εργασία 1 · Αλυσοκίνηση BLDC (Ø10/14/10)": {
        "drive_mode": "Ηλεκτροκινητήρας (k_T, I)",
        "proj_kT": 89.2, "proj_Inom": 9.87, "proj_Imax": 30.0,
        "proj_nmot": 3990.0, "proj_zmot": 12.0, "proj_Ks": 1.5,
        "proj_L": 101.0, "proj_xA": 26.0, "proj_xB": 64.0,
        "n_segs": 3,
        "seg_ends": [30.0, 60.0, None, None, None, None],
        "seg_ds":   [10.0, 14.0, 10.0, None, None, None],
        "in_name": "Αλυσοτροχός 29T", "in_type": "Αλυσοτροχός",
        "in_x": 34.7, "in_z": 29.0, "in_dim_mode": "Βήμα p / Module m (mm)",
        "in_dim_val": 6.0, "in_theta": 0.0,
        "out_name": "Πινιόν 12T", "out_type": "Αλυσοτροχός",
        "out_x": 97.63, "out_z": 12.0, "out_dim_mode": "Βήμα p / Module m (mm)",
        "out_dim_val": 6.0, "out_theta": 0.0,
        "extra_notches": [], "selected_bA": None, "selected_bB": None,
    },
    "Μειωτήρας Γραναζιών 5.5 kW (Ø20/28/20)": {
        "drive_mode": "Γενική Μετάδοση (P, n ή T)",
        "gen_input_type": "Ισχύς P (kW)", "gen_P_kW": 5.5,
        "gen_T_nom": None, "gen_ns": 1450.0, "gen_Kpeak": 1.2, "proj_Ks": 1.25,
        "proj_L": 220.0, "proj_xA": 30.0, "proj_xB": 190.0,
        "n_segs": 3,
        "seg_ends": [55.0, 165.0, None, None, None, None],
        "seg_ds":   [20.0, 28.0, 20.0, None, None, None],
        "in_name": "Οδοντωτός Εισόδου", "in_type": "Γρανάζι (α=20°)",
        "in_x": 85.0, "in_z": 40.0, "in_dim_mode": "Βήμα p / Module m (mm)",
        "in_dim_val": 2.5, "in_theta": 0.0,
        "out_name": "Οδοντωτός Εξόδου", "out_type": "Γρανάζι (α=20°)",
        "out_x": 140.0, "out_z": 24.0, "out_dim_mode": "Βήμα p / Module m (mm)",
        "out_dim_val": 2.5, "out_theta": 180.0,
        "extra_notches": [], "selected_bA": None, "selected_bB": None,
    },
}


# ==============================================================================
# ΥΠΟΛΟΓΙΣΤΙΚΕΣ & ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ
# ==============================================================================
def calc_marin_factors(Rm_mpa: float, d_mm: float, finish_name: str, enabled: bool) -> tuple:
    base_se = 700.0 if float(Rm_mpa) > 1400.0 else 0.5 * float(Rm_mpa)
    if not enabled:
        return 1.0, 1.0, 0.5 * float(Rm_mpa)

    a, b = SURFACE_FINISH_DB.get(finish_name, (4.51, -0.265))
    ka = min(1.0, max(0.2, a * (float(Rm_mpa) ** b)))

    d_eff = max(2.79, float(d_mm))
    if d_eff <= 51.0:
        kb = min(1.0, 1.24 * (d_eff ** -0.107))
    else:
        kb = min(1.0, max(0.5, 1.51 * (d_eff ** -0.157)))

    return round(ka, 3), round(kb, 3), round(ka * kb * base_se, 2)


def rad_to_arcmin(rad_val: float) -> float:
    return float(rad_val) * (180.0 / math.pi) * 60.0


def fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    return buf.getvalue()


def calc_shaft_mass_kg(seg_df: pd.DataFrame, di_mm: float = 0.0) -> float:
    if seg_df is None or seg_df.empty:
        return 0.0
    vol_mm3 = 0.0
    for _, row in seg_df.iterrows():
        length = max(0.0, float(row["Έως x (mm)"]) - float(row["Από x (mm)"]))
        d_out = float(row["d (mm)"])
        d_in = min(float(di_mm), d_out - 0.5) if di_mm > 0 else 0.0
        vol_mm3 += (math.pi / 4.0) * (d_out**2 - d_in**2) * length
    return vol_mm3 * STEEL_DENSITY_KG_MM3


def calc_critical_speed_rpm(L: float, xA: float, xB: float, x_grid, d_x, E_mpa: float, di_mm: float = 0.0) -> float:
    """
    1η κρίσιμη ταχύτητα περιστροφής n_cr [rpm] (Μέθοδος Rayleigh — ιδία μάζα ατράκτου).
    Για δοκό με προβόλους αντιστρέφει τη φορά βαρύτητας στους προβόλους ώστε να διεγείρεται
    η 1η ιδιομορφή κάμψης.
    """
    if xB <= xA or E_mpa <= 0:
        return float("inf")
    x = np.asarray(x_grid, dtype=float)
    d_out = np.asarray(d_x, dtype=float)
    d_in = np.where(di_mm > 0, np.minimum(di_mm, d_out - 0.5), 0.0)

    A_x = (np.pi / 4.0) * (d_out**2 - d_in**2)
    I_x = (np.pi / 64.0) * (d_out**4 - d_in**4)
    m_x = STEEL_DENSITY_KG_MM3 * A_x  # kg/mm

    mode_sign = np.where((x >= xA) & (x <= xB), 1.0, -1.0)
    q_x = m_x * 9.81 * mode_sign  # N/mm

    W_tot = float(_TRAPZ(q_x, x))
    M_about_A = float(_TRAPZ(q_x * (x - xA), x))
    R_B = M_about_A / (xB - xA)
    R_A = W_tot - R_B

    dx = x[1] - x[0]
    int_q = np.concatenate([[0.0], np.cumsum(0.5 * (q_x[:-1] + q_x[1:]) * dx)])
    V_x = -int_q + R_A * (x >= xA) + R_B * (x >= xB)
    M_x = np.concatenate([[0.0], np.cumsum(0.5 * (V_x[:-1] + V_x[1:]) * dx)])

    kappa = M_x / (E_mpa * I_x)
    theta0 = np.concatenate([[0.0], np.cumsum(0.5 * (kappa[:-1] + kappa[1:]) * dx)])
    y0 = np.concatenate([[0.0], np.cumsum(0.5 * (theta0[:-1] + theta0[1:]) * dx)])

    y0_A = float(np.interp(xA, x, y0))
    y0_B = float(np.interp(xB, x, y0))
    C1 = -(y0_B - y0_A) / (xB - xA)
    C2 = -y0_A - C1 * xA
    y_x = y0 + C1 * x + C2

    U_exact = 0.5 * float(_TRAPZ((M_x**2) / (E_mpa * I_x), x)) * 1000.0
    T_unit  = 0.5 * float(_TRAPZ(m_x * (y_x**2), x))
    if T_unit <= 1e-18 or U_exact <= 0:
        return float("inf")
    omega_cr = math.sqrt(U_exact / T_unit)
    return omega_cr * 60.0 / (2.0 * math.pi)


def suggest_skf_fits(d_mm: float, P_nom: float, C_val: float) -> dict:
    """
    Προτεινόμενες ανοχές έδρασης ISO 286 κατά κατάλογο SKF
    (περιστρεφόμενο φορτίο εσωτερικού δακτυλίου, ακίνητο κέλυφος).
    """
    ratio = (float(P_nom) / float(C_val)) if float(C_val) > 0 else 0.05
    d = float(d_mm)
    if ratio <= 0.05:
        load_cls = "Ελαφρύ φορτίο (P/C ≤ 0.05)"
        shaft_fit = "j5" if d <= 18.0 else ("j6" if d <= 100.0 else "k6")
    elif ratio <= 0.10:
        load_cls = "Κανονικό φορτίο (0.05 < P/C ≤ 0.10)"
        shaft_fit = "j5" if d <= 18.0 else ("k5" if d <= 100.0 else "m5")
    else:
        load_cls = "Βαρύ φορτίο (P/C > 0.10)"
        shaft_fit = "k5" if d <= 18.0 else ("m5" if d <= 100.0 else "m6")

    return {
        "shaft": shaft_fit,
        "housing": "H7",
        "ra_shaft": "Ra ≤ 0.8 μm",
        "ra_housing": "Ra ≤ 1.6 μm",
        "load_cls": load_cls,
        "ratio": ratio,
    }


def check_bearing_width_fit(x_pos: float, B_mm: float, L: float, seg_df: pd.DataFrame, lbl: str) -> list[str]:
    warns = []
    x_l = x_pos - B_mm / 2.0
    x_r = x_pos + B_mm / 2.0
    if x_l < -1e-3 or x_r > L + 1e-3:
        warns.append(f"{lbl}: Πλάτος B={B_mm:.0f} mm ({x_l:.1f}–{x_r:.1f}) εκτός ορίων άξονα [0, {L:.0f}].")
    if seg_df is not None and not seg_df.empty:
        for _, srow in seg_df.iterrows():
            s0, s1 = float(srow["Από x (mm)"]), float(srow["Έως x (mm)"])
            if s0 <= x_pos <= s1:
                if x_l < s0 - 0.15 or x_r > s1 + 0.15:
                    warns.append(
                        f"{lbl}: Πλάτος B={B_mm:.0f} mm ({x_l:.1f}–{x_r:.1f}) υπερβαίνει τη βαθμίδα [{s0:.1f}–{s1:.1f}]."
                    )
                break
    return warns


def calc_system_bearing_limits(
    Fr_peak: float,
    Fa_peak: float,
    n_s: float,
    scale_nom: float,
    s0_target: float,
    L10h_target: float,
) -> dict:
    Fr = abs(float(Fr_peak))
    Fa = abs(float(Fa_peak))
    P0 = max(Fr, 0.6 * Fr + 0.5 * Fa)
    C0_req = float(s0_target) * P0
    P_nom_rad = Fr * float(scale_nom)
    L10_req = (float(L10h_target) * 60.0 * float(n_s)) / 1e6
    C_req = P_nom_rad * (L10_req ** (1.0 / 3.0)) if (P_nom_rad > 1e-9 and L10_req > 0) else 0.0
    return {
        "P0": P0,
        "P_nom_rad": P_nom_rad,
        "C0_req": C0_req,
        "C_req": C_req,
        "L10_req": L10_req,
        "n_lim_req": float(n_s),
    }


def calc_element_load(name, gtype, role, xv, z_val, dim_mode, dim_val, theta_deg, T_nom_Nm, Td_Nm):
    if xv is None or dim_val is None or dim_val <= 0 or Td_Nm <= 0:
        return None
    if dim_mode == "Διάμετρος τροχού d0 (mm)":
        r_pitch = float(dim_val) / 2.0
    else:
        if z_val is None or z_val < 3:
            return None
        if gtype == "Αλυσοτροχός":
            r_pitch = float(dim_val) / (2.0 * math.sin(math.radians(180.0 / float(z_val))))
        else:
            r_pitch = (float(dim_val) * float(z_val)) / 2.0

    theta = math.radians(float(theta_deg or 0.0))
    if gtype == "Αλυσοτροχός":
        F_nom = (T_nom_Nm * 1000.0) / r_pitch
        F_d   = (Td_Nm * 1000.0) / r_pitch
        Fy = F_d * math.cos(theta)
        Fz = F_d * math.sin(theta)
    else:
        Fu_nom = (T_nom_Nm * 1000.0) / r_pitch
        Fr_nom = Fu_nom * math.tan(math.radians(20.0))
        F_nom  = math.hypot(Fu_nom, Fr_nom)

        Fu = (Td_Nm * 1000.0) / r_pitch
        Fr = Fu * math.tan(math.radians(20.0))
        F_d = math.hypot(Fu, Fr)
        Fy = Fu * math.cos(theta) + Fr * math.sin(theta)
        Fz = Fu * math.sin(theta) - Fr * math.cos(theta)

    dT = Td_Nm if role == "Είσοδος (+T)" else -Td_Nm
    return {
        "Στοιχείο": name,
        "Ρόλος": role,
        "x (mm)": round(float(xv), 2),
        "Ακτίνα r (mm)": round(r_pitch, 2),
        "T_nom (Nm)": round(T_nom_Nm, 3),
        "T_d (Nm)": round(Td_Nm, 3),
        "F_nom (N)": round(F_nom, 2),
        "F_d (N)": round(F_d, 2),
        "Fy (N)": round(Fy, 2),
        "Fz (N)": round(Fz, 2),
        "ΔT (Nm)": round(dT, 3),
    }


def _fmt_da_range(ev: dict) -> str:
    da_min = ev["da_min"]
    da_max = ev.get("da_max")
    if da_max is not None and pd.notna(da_max):
        return f"{da_min:.1f}–{float(da_max):.1f}"
    return f"≥ {da_min:.1f}"


def render_status_card(label: str, state: str, badge_txt: str, value: str, sub: str) -> str:
    return (
        f'<div class="status-card {state}">'
        f'  <div class="sc-top"><span class="sc-label">{label}</span><span class="pill {state}">{badge_txt}</span></div>'
        f'  <div class="sc-val">{value}</div>'
        f'  <div class="sc-sub">{sub}</div>'
        f'</div>'
    )


# ==============================================================================
# CUSTOM CARBON-AMBER HTML ΠΙΝΑΚΕΣ
# ==============================================================================
def render_html_table(df: pd.DataFrame, cell_class_fn=None, fmt_map: dict | None = None):
    if df is None or df.empty:
        return
    fmt_map = fmt_map or {}
    headers = "".join(f"<th>{html_lib.escape(str(c))}</th>" for c in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if col in fmt_map:
                fspec = fmt_map[col]
                if callable(fspec):
                    txt = str(fspec(val))
                elif pd.notna(val) and np.isfinite(val):
                    txt = fspec.format(val)
                else:
                    txt = "∞" if (pd.notna(val) and np.isinf(val)) else "—"
            else:
                if pd.isna(val):
                    txt = "—"
                elif isinstance(val, (float, np.floating)):
                    txt = "∞" if np.isinf(val) else f"{val:g}"
                else:
                    txt = str(val)

            cls = cell_class_fn(col, val, row) if cell_class_fn else ""
            cls_attr = f' class="{cls}"' if cls else ""
            cells.append(f"<td{cls_attr}>{html_lib.escape(txt)}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    tbl_html = (
        '<div class="eng-table-wrap">'
        f'<table class="eng-table"><thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table>'
        '</div>'
    )
    st.markdown(tbl_html, unsafe_allow_html=True)


def style_skf_catalog_df(df: pd.DataFrame, s0_t: float, L10h_t: float):
    def _highlight_row(row):
        styles = [""] * len(row)
        cols = list(row.index)
        i_st = cols.index("Έλεγχος")
        i_s0 = cols.index("s0")
        i_lh = cols.index("L10h (h)")

        st_val = str(row["Έλεγχος"])
        if st_val == "PASS":
            styles[i_st] = "background-color: #0D3A22; color: #86EFAC; font-weight: 700;"
        elif "Νέος ώμος" in st_val:
            styles[i_st] = "background-color: #472805; color: #FDE68A; font-weight: 700;"
        else:
            styles[i_st] = "background-color: #4C0D0D; color: #FECACA; font-weight: 700;"

        if pd.notna(row["s0"]) and row["s0"] < s0_t:
            styles[i_s0] = "background-color: #4C0D0D; color: #FECACA; font-weight: 700;"
        if pd.notna(row["L10h (h)"]) and row["L10h (h)"] < L10h_t:
            styles[i_lh] = "background-color: #4C0D0D; color: #FECACA; font-weight: 700;"
        return styles

    return (
        df.style.apply(_highlight_row, axis=1)
        .format({
            "d (mm)": "{:.0f}",
            "D (mm)": "{:.0f}",
            "B (mm)": "{:.0f}",
            "C (N)": "{:.0f}",
            "C0 (N)": "{:.0f}",
            "n_lim (rpm)": "{:,.0f}",
            "da_min": "{:.1f}",
            "da_max": lambda v: f"{v:.1f}" if pd.notna(v) else "—",
            "ra_max": "{:.1f}",
            "Μάζα (kg)": "{:.4f}",
            "s0": "{:.2f}",
            "L10h (h)": lambda v: f"{v:,.0f}" if np.isfinite(v) else "∞",
        })
    )


# ==============================================================================
# ΔΙΑΓΡΑΜΜΑΤΑ: 2D CAD ΣΚΑΡΙΦΗΜΑ + ΔΙΑΔΡΑΣΤΙΚΑ PLOTLY (ΜΕ FALLBACK MATPLOTLIB)
# ==============================================================================
def _draw_schematic_on_ax(
    ax0, L, xA, xB, seg_df, di_mm, res,
    bA_obj, bB_obj, bA_ok, bB_ok, bA_warn_w, bB_warn_w,
    failed_sections: list, in_x, out_x, bg_hex="#19191D"
):
    ax0.set_facecolor(bg_hex)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.spines["left"].set_color("#3F3F46")
    ax0.spines["bottom"].set_color("#3F3F46")
    ax0.tick_params(colors="#E4E4E7", labelsize=8.0)
    ax0.grid(True, color="#2A2A32", lw=0.75, alpha=0.95)

    max_d_shaft = max(10.0, float(seg_df["d (mm)"].max()))
    max_D_brg = max(
        max_d_shaft,
        float(bA_obj["D"]) if bA_obj else max_d_shaft,
        float(bB_obj["D"]) if bB_obj else max_d_shaft,
    )

    for _, srow in seg_df.iterrows():
        sx0, sx1, sd = float(srow["Από x (mm)"]), float(srow["Έως x (mm)"]), float(srow["d (mm)"])
        ax0.add_patch(patches.Rectangle(
            (sx0, -sd / 2.0), sx1 - sx0, sd,
            facecolor="#3F3F46", edgecolor="#F4F4F5", lw=1.25, zorder=2
        ))
        if di_mm > 0 and di_mm < sd:
            ax0.add_patch(patches.Rectangle(
                (sx0, -di_mm / 2.0), sx1 - sx0, di_mm,
                facecolor=bg_hex, edgecolor="#A1A1AA", ls="--", lw=0.9, zorder=3
            ))
    ax0.axhline(0, color="#71717A", ls="-.", lw=0.8, zorder=4)

    wheel_h = max_D_brg * 0.62
    for wx, wcol, wfill in [(in_x, "#F59E0B", "#3B2608"), (out_x, "#A1A1AA", "#27272A")]:
        if wx is not None:
            d_loc = float(np.interp(wx, res["x"], res["d_x"]))
            w_thick = max(2.0, L * 0.022)
            for sign in (1, -1):
                y0 = (d_loc / 2.0) if sign > 0 else -(d_loc / 2.0 + wheel_h * 0.42)
                ax0.add_patch(patches.Rectangle(
                    (wx - w_thick / 2.0, y0), w_thick, wheel_h * 0.42,
                    facecolor=wfill, edgecolor=wcol, lw=1.0, alpha=0.92, zorder=1
                ))

    for xb, b_obj, b_ok, b_w_warn, tag in [
        (xA, bA_obj, bA_ok, bA_warn_w, "A"),
        (xB, bB_obj, bB_ok, bB_warn_w, "B"),
    ]:
        if b_obj is not None:
            bd, bD, bB = float(b_obj["d"]), float(b_obj["D"]), float(b_obj["B"])
            ring_h = max(1.5, (bD - bd) / 2.0)
            if not b_ok:
                ec, fc, tc = "#EF4444", "#4C0D0D", "#FCA5A5"
            elif b_w_warn:
                ec, fc, tc = "#F59E0B", "#472805", "#FDE68A"
            else:
                ec, fc, tc = "#22C55E", "#0D3A22", "#86EFAC"

            for sign in (1, -1):
                y_bot = (bd / 2.0) if sign > 0 else -(bd / 2.0 + ring_h)
                ax0.add_patch(patches.Rectangle(
                    (xb - bB / 2.0, y_bot), bB, ring_h,
                    facecolor=fc, edgecolor=ec, lw=1.2, zorder=5
                ))
                ax0.plot([xb - bB / 2.0, xb + bB / 2.0], [y_bot, y_bot + ring_h], color=ec, lw=0.75, alpha=0.9, zorder=6)
                ax0.plot([xb - bB / 2.0, xb + bB / 2.0], [y_bot + ring_h, y_bot], color=ec, lw=0.75, alpha=0.9, zorder=6)

            ax0.text(
                xb, -bD / 2.0 - max_D_brg * 0.12,
                f"{tag} · {b_obj['code']}",
                ha="center", va="top", fontsize=7.6, fontweight="bold", color=tc, zorder=7
            )

    for xi, Fyi, Fzi in zip(res["xs"], res["Fys"], res["Fzs"]):
        F_mag = float(np.hypot(Fyi, Fzi))
        if F_mag > 0:
            d_at_f = float(np.interp(xi, res["x"], res["d_x"]))
            y_e = max(d_at_f / 2.0, max_D_brg * 0.42) + max_D_brg * 0.06
            y_s = y_e + max_D_brg * 0.42
            ax0.annotate(
                "", xy=(xi, y_e), xytext=(xi, y_s),
                arrowprops=dict(arrowstyle="-|>", color="#F59E0B", lw=1.6), zorder=8
            )
            ax0.text(xi, y_s + max_D_brg * 0.04, f"{F_mag:.0f} N", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#FDE68A", zorder=8)

    for idx_f, (fname, fx, fd, fd_min, fnst, fnf) in enumerate(failed_sections):
        ax0.plot([fx, fx], [-fd / 2.0 - 1.5, fd / 2.0 + 1.5], color="#F87171", lw=2.5, zorder=9)
        ax0.scatter([fx, fx], [fd / 2.0, -fd / 2.0], color="#EF4444", edgecolor="#FFFFFF", lw=0.6, s=30, zorder=10)
        y_tag = -max_D_brg * 0.56 - (idx_f % 2) * max_D_brg * 0.22
        ax0.annotate(
            f"FAIL x={fx:.0f} (d≥{fd_min:.1f})",
            xy=(fx, -fd / 2.0), xytext=(fx, y_tag),
            ha="center", va="top", fontsize=7.4, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#7F1D1D", edgecolor="#F87171", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#F87171", lw=1.0),
            zorder=11,
        )

    ax0.set_ylim(-max_D_brg * 1.08, max_D_brg * 1.18)
    ax0.set_xlim(-L * 0.05, L * 1.05)
    ax0.set_ylabel("Ø [mm]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax0.set_title("2D Σκαρίφημα Άξονα, Ρουλεμάν SKF & Κρίσιμων Σημείων", fontsize=9.2, fontweight="bold", color="#FFFFFF", loc="left", pad=6)


def build_schematic_only_figure(
    L, xA, xB, seg_df, di_mm, res,
    bA_obj, bB_obj, bA_ok, bB_ok, bA_warn_w, bB_warn_w,
    failed_sections: list, in_x, out_x,
):
    fig, ax0 = plt.subplots(1, 1, figsize=(7.2, 2.35))
    fig.patch.set_facecolor("#19191D")
    _draw_schematic_on_ax(
        ax0, L, xA, xB, seg_df, di_mm, res,
        bA_obj, bB_obj, bA_ok, bB_ok, bA_warn_w, bB_warn_w,
        failed_sections, in_x, out_x,
    )
    ax0.set_xlabel("x [mm]", fontsize=8.0, fontweight="bold", color="#F4F4F5")
    plt.tight_layout()
    return fig


def build_vmt_figure(
    L, xA, xB, seg_df, di_mm, res,
    bA_obj, bB_obj, bA_ok, bB_ok, bA_warn_w, bB_warn_w,
    failed_sections: list, in_x, out_x,
):
    """Στατική εικόνα 4 διαγραμμάτων (για PNG export, PDF αναφορά & fallback αν δεν υπάρχει Plotly)."""
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(
        4, 1, figsize=(6.8, 6.3), sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0, 1.0, 1.0]},
    )
    bg_hex = "#19191D"
    fig.patch.set_facecolor(bg_hex)
    _draw_schematic_on_ax(
        ax0, L, xA, xB, seg_df, di_mm, res,
        bA_obj, bB_obj, bA_ok, bB_ok, bA_warn_w, bB_warn_w,
        failed_sections, in_x, out_x, bg_hex=bg_hex,
    )
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor(bg_hex)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#3F3F46")
        ax.spines["bottom"].set_color("#3F3F46")
        ax.tick_params(colors="#E4E4E7", labelsize=8.0)
        ax.grid(True, color="#2A2A32", lw=0.75, alpha=0.95)

    ax1.plot(res["x"], res["Vy"], label="Vy(x)", color="#F59E0B", lw=1.7)
    ax1.fill_between(res["x"], res["Vy"], 0, color="#F59E0B", alpha=0.14)
    if np.any(np.abs(res["Vz"]) > 1e-6):
        ax1.plot(res["x"], res["Vz"], label="Vz(x)", ls="--", color="#E4E4E7", lw=1.5)
    ax1.axhline(0, color="#71717A", lw=0.8)
    ax1.set_ylabel("V [N]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax1.set_title("Τέμνουσες Δυνάμεις V(x)", fontsize=8.8, fontweight="bold", color="#FFFFFF", loc="left", pad=4)
    leg1 = ax1.legend(frameon=False, fontsize=7.8, loc="upper right")
    for txt in leg1.get_texts():
        txt.set_color("#F4F4F5")

    ax2.plot(res["x"], res["M_res"], label="M_res(x)", color="#FB7185", lw=1.8)
    ax2.fill_between(res["x"], res["M_res"], 0, color="#FB7185", alpha=0.15)
    ax2.axhline(0, color="#71717A", lw=0.8)
    ax2.set_ylabel("M [Nm]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax2.set_title("Συνισταμένη Καμπτική Ροπή M(x)", fontsize=8.8, fontweight="bold", color="#FFFFFF", loc="left", pad=4)

    ax3.plot(res["x"], res["T"], label="T(x)", color="#34D399", lw=1.8)
    ax3.fill_between(res["x"], res["T"], 0, color="#34D399", alpha=0.15)
    ax3.axhline(0, color="#71717A", lw=0.8)
    ax3.set_ylabel("T [Nm]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax3.set_xlabel("x [mm]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax3.set_title("Στρεπτική Ροπή T(x)", fontsize=8.8, fontweight="bold", color="#FFFFFF", loc="left", pad=4)

    plt.tight_layout(h_pad=0.85)
    return fig


def build_deflection_figure(res, xA, xB, scale_nom):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 3.9), sharex=True)
    bg_hex = "#19191D"
    fig.patch.set_facecolor(bg_hex)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_hex)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#3F3F46")
        ax.spines["bottom"].set_color("#3F3F46")
        ax.tick_params(colors="#E4E4E7", labelsize=8.0)
        ax.grid(True, color="#2A2A32", lw=0.75)

    ax1.plot(res["x"], res["f_res"], color="#F59E0B", lw=1.7, label="f(x) Peak")
    ax1.plot(res["x"], res["f_res"] * scale_nom, color="#FDE68A", ls="--", lw=1.4, label="f(x) Ονομ.")
    ax1.fill_between(res["x"], res["f_res"] * scale_nom, 0, color="#F59E0B", alpha=0.14)
    ax1.axvline(xA, color="#71717A", ls=":", lw=1.0)
    ax1.axvline(xB, color="#71717A", ls=":", lw=1.0)
    ax1.set_ylabel("f [mm]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax1.set_title("Βέλος Κάμψης f(x)", fontsize=8.8, fontweight="bold", color="#FFFFFF", loc="left", pad=4)
    leg = ax1.legend(frameon=False, fontsize=7.8)
    for txt in leg.get_texts():
        txt.set_color("#F4F4F5")

    ax2.plot(res["x"], res["phi_deg"], color="#34D399", lw=1.7, label="φ(x) Peak")
    ax2.fill_between(res["x"], res["phi_deg"], 0, color="#34D399", alpha=0.15)
    ax2.set_ylabel("φ [°]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax2.set_xlabel("x [mm]", fontsize=8.3, fontweight="bold", color="#F4F4F5")
    ax2.set_title("Γωνία Στρέψης φ(x)", fontsize=8.8, fontweight="bold", color="#FFFFFF", loc="left", pad=4)

    plt.tight_layout(h_pad=0.85)
    return fig


def build_plotly_vmt(res, xA, xB):
    """Διαδραστικά διαγράμματα V(x), M(x), T(x) με unified hover tooltips (Carbon & Amber)."""
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.075,
        subplot_titles=("Τέμνουσες Δυνάμεις V(x) [N]", "Συνισταμένη Καμπτική Ροπή M(x) [Nm]", "Στρεπτική Ροπή T(x) [Nm]"),
    )
    x_v = res["x"]
    fig.add_trace(go.Scatter(
        x=x_v, y=res["Vy"], name="Vy(x)", mode="lines",
        line=dict(color="#F59E0B", width=2.2), fill="tozeroy", fillcolor="rgba(245,158,11,0.13)",
        hovertemplate="Vy = %{y:.1f} N<extra></extra>",
    ), row=1, col=1)

    if np.any(np.abs(res["Vz"]) > 1e-6):
        fig.add_trace(go.Scatter(
            x=x_v, y=res["Vz"], name="Vz(x)", mode="lines",
            line=dict(color="#E4E4E7", width=1.8, dash="dash"),
            hovertemplate="Vz = %{y:.1f} N<extra></extra>",
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=x_v, y=res["M_res"], name="M_res(x)", mode="lines",
        line=dict(color="#FB7185", width=2.3), fill="tozeroy", fillcolor="rgba(251,113,133,0.14)",
        hovertemplate="M = %{y:.2f} Nm<extra></extra>",
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=x_v, y=res["T"], name="T(x)", mode="lines",
        line=dict(color="#34D399", width=2.3), fill="tozeroy", fillcolor="rgba(52,211,153,0.14)",
        hovertemplate="T = %{y:.2f} Nm<extra></extra>",
    ), row=3, col=1)

    for r_i in (1, 2, 3):
        fig.add_vline(x=xA, line_dash="dot", line_color="#52525B", line_width=1.0, row=r_i, col=1)
        fig.add_vline(x=xB, line_dash="dot", line_color="#52525B", line_width=1.0, row=r_i, col=1)
        fig.add_hline(y=0, line_color="#52525B", line_width=0.9, row=r_i, col=1)

    fig.update_layout(
        height=540,
        margin=dict(l=52, r=18, t=34, b=38),
        paper_bgcolor="#19191D",
        plot_bgcolor="#19191D",
        font=dict(family="Inter, sans-serif", color="#F4F4F5", size=12),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#27272A", bordercolor="#F59E0B", font=dict(family="JetBrains Mono, monospace", color="#FFFFFF", size=12)),
        showlegend=False,
    )
    fig.update_annotations(font=dict(color="#FFFFFF", size=12.5))
    fig.update_xaxes(showgrid=True, gridcolor="#2A2A32", zeroline=False, tickfont=dict(color="#D4D4D8"))
    fig.update_xaxes(title_text="x [mm]", row=3, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="#2A2A32", zeroline=False, tickfont=dict(color="#D4D4D8"))
    return fig


def build_plotly_deflection(res, xA, xB, scale_nom):
    """Διαδραστικά διαγράμματα f(x) & φ(x) με unified hover tooltips (Carbon & Amber)."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=("Βέλος Κάμψης f(x) [mm]", "Γωνία Στρέψης φ(x) [°]"),
    )
    x_v = res["x"]
    fig.add_trace(go.Scatter(
        x=x_v, y=res["f_res"], name="f(x) Peak", mode="lines",
        line=dict(color="#F59E0B", width=2.2),
        hovertemplate="f Peak = %{y:.4f} mm<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=x_v, y=res["f_res"] * scale_nom, name="f(x) Ονομ.", mode="lines",
        line=dict(color="#FDE68A", width=1.8, dash="dash"), fill="tozeroy", fillcolor="rgba(245,158,11,0.13)",
        hovertemplate="f Ονομ. = %{y:.4f} mm<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=x_v, y=res["phi_deg"], name="φ(x) Peak", mode="lines",
        line=dict(color="#34D399", width=2.2), fill="tozeroy", fillcolor="rgba(52,211,153,0.14)",
        hovertemplate="φ = %{y:.3f}°<extra></extra>",
    ), row=2, col=1)

    for r_i in (1, 2):
        fig.add_vline(x=xA, line_dash="dot", line_color="#52525B", line_width=1.0, row=r_i, col=1)
        fig.add_vline(x=xB, line_dash="dot", line_color="#52525B", line_width=1.0, row=r_i, col=1)

    fig.update_layout(
        height=400,
        margin=dict(l=52, r=18, t=34, b=38),
        paper_bgcolor="#19191D",
        plot_bgcolor="#19191D",
        font=dict(family="Inter, sans-serif", color="#F4F4F5", size=12),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#27272A", bordercolor="#F59E0B", font=dict(family="JetBrains Mono, monospace", color="#FFFFFF", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(color="#E4E4E7", size=11)),
    )
    fig.update_annotations(font=dict(color="#FFFFFF", size=12.5))
    fig.update_xaxes(showgrid=True, gridcolor="#2A2A32", zeroline=False, tickfont=dict(color="#D4D4D8"))
    fig.update_xaxes(title_text="x [mm]", row=2, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="#2A2A32", zeroline=False, tickfont=dict(color="#D4D4D8"))
    return fig


# ==============================================================================
# ΞΕΧΩΡΙΣΤΟ ΠΑΡΑΘΥΡΟ (MODAL DIALOG) — ΠΛΗΡΗΣ ΚΑΤΑΛΟΓΟΣ SKF + CUSTOM BEARING
# ==============================================================================
@st.dialog("Κατάλογος Ρουλεμάν SKF — Επιλογή", width="large")
def open_skf_catalog_dialog(
    slot_key: str,
    slot_label: str,
    bearings_list: list,
    Fr_peak: float,
    Fa_peak: float,
    n_s: float,
    scale_nom: float,
    s0_target: float,
    L10h_target: float,
    d_shoulder: float,
    d_seat_cur: float,
    current_code: str,
):
    req = calc_system_bearing_limits(Fr_peak, Fa_peak, n_s, scale_nom, s0_target, L10h_target)
    st.markdown(
        f'<div class="meta-strip">'
        f'<span class="pill amber">{slot_label}</span>'
        f'<span class="pill neutral">C0 ≥ {req["C0_req"]:.0f} N</span>'
        f'<span class="pill neutral">C ≥ {req["C_req"]:.0f} N</span>'
        f'<span class="pill neutral">n ≥ {n_s:.0f} rpm</span>'
        f'<span class="pill neutral">Έδρα Ø{d_seat_cur:.1f} · Ώμος Ø{d_shoulder:.1f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fc1, fc2, fc3 = st.columns([1.2, 1.1, 1.1])
    search_txt = fc1.text_input("Αναζήτηση κωδικού", placeholder="π.χ. 607, 6001, 6300...")
    all_series = sorted({str(b.get("series", "-")) for b in bearings_list})
    all_seals  = sorted({str(b.get("seal", "-")) for b in bearings_list})
    series_sel = fc2.multiselect("Σειρά", all_series, default=all_series)
    seal_sel   = fc3.multiselect("Στεγανοποίηση", all_seals, default=all_seals)

    tg1, tg2 = st.columns(2)
    only_pass = tg1.toggle("Μόνο PASS (φορτία & στροφές)", value=False)
    strict_shoulder = tg2.toggle(
        f"Αυστηρός έλεγχος ώμου (Ø{d_shoulder:.1f} mm)",
        value=False,
        help="Ενεργό: απορρίπτει όσα απαιτούν διαφορετικό ώμο. Ανενεργό: τα σημειώνει ως «PASS (Νέος ώμος)».",
    )

    eval_rows = []
    for b in bearings_list:
        ev = evaluate_bearing(
            bearing=b,
            Fr_peak=Fr_peak,
            n_s=n_s,
            scale_nom=scale_nom,
            s0_target=s0_target,
            L10h_target=L10h_target,
            Fa_peak=Fa_peak,
            d_shoulder=d_shoulder,
            r_fillet=None,
        )
        ok_loads = ev["ok_s0"] and ev["ok_L10h"] and ev["ok_speed"]
        if ev["ok_all"]:
            status_lbl, rank_ok = "PASS", 2
        elif ok_loads and not strict_shoulder:
            status_lbl, rank_ok = "PASS (Νέος ώμος)", 1
        else:
            status_lbl, rank_ok = "FAIL", 0

        passes_filter = ev["ok_all"] if strict_shoulder else ok_loads
        eval_rows.append({
            "Κωδικός": ev["code"],
            "Έλεγχος": status_lbl,
            "Σειρά": ev["series"],
            "Στεγ.": ev["seal"],
            "d (mm)": ev["d"],
            "D (mm)": ev["D"],
            "B (mm)": ev["B"],
            "C (N)": round(ev["C"], 0),
            "C0 (N)": round(ev["C0"], 0),
            "n_lim (rpm)": int(ev["n_lim"]),
            "da_min": ev["da_min"],
            "da_max": ev["da_max"] if ev.get("da_max") is not None else np.nan,
            "ra_max": ev["ra_max"],
            "Μάζα (kg)": ev["mass"],
            "s0": round(ev["s0"], 2),
            "L10h (h)": round(ev["L10h"], 0) if np.isfinite(ev["L10h"]) else np.inf,
            "Σχόλιο": ev["reasons"],
            "_rank": rank_ok,
            "_passes": passes_filter,
        })

    full_df = pd.DataFrame(eval_rows).sort_values(
        by=["_rank", "d (mm)", "D (mm)", "Μάζα (kg)"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    d_min_cat = float(full_df["d (mm)"].min())
    d_max_cat = float(full_df["d (mm)"].max())
    if d_max_cat > d_min_cat:
        d_rng = st.slider(
            "Εύρος οπής d (mm)",
            min_value=d_min_cat, max_value=d_max_cat,
            value=(d_min_cat, d_max_cat), step=1.0,
        )
    else:
        d_rng = (d_min_cat, d_max_cat)

    filt = full_df[
        (full_df["Σειρά"].isin(series_sel)) &
        (full_df["Στεγ."].isin(seal_sel)) &
        (full_df["d (mm)"] >= d_rng[0] - 1e-6) &
        (full_df["d (mm)"] <= d_rng[1] + 1e-6)
    ]
    if only_pass:
        filt = filt[filt["_passes"]]
    if search_txt.strip():
        filt = filt[filt["Κωδικός"].str.contains(search_txt.strip(), case=False, na=False)]

    filt = filt.reset_index(drop=True)
    disp_df = filt.drop(columns=["_rank", "_passes"])

    n_pass_cnt = int(filt["_passes"].sum()) if not filt.empty else 0
    st.caption(f"{len(disp_df)} ρουλεμάν ({n_pass_cnt} PASS) · κλικ σε γραμμή για επιλογή")

    event = st.dataframe(
        style_skf_catalog_df(disp_df, s0_target, L10h_target) if not disp_df.empty else disp_df,
        use_container_width=True,
        hide_index=True,
        height=340,
        on_select="rerun",
        selection_mode="single-row",
    )

    sel_rows = event.selection.rows if (event and hasattr(event, "selection")) else []
    if sel_rows:
        picked_code = str(disp_df.iloc[sel_rows[0]]["Κωδικός"])
    elif not disp_df.empty:
        picked_code = current_code if current_code in disp_df["Κωδικός"].values else str(disp_df.iloc[0]["Κωδικός"])
    else:
        picked_code = current_code

    with st.expander("+ Προσθήκη Custom ρουλεμάν στον κατάλογο", expanded=False):
        with st.form("add_custom_brg_form", clear_on_submit=True):
            cb1, cb2, cb3, cb4, cb5 = st.columns(5)
            c_code = cb1.text_input("Κωδικός", placeholder="π.χ. 6201-2RSH")
            c_d    = cb2.number_input("d (mm)", min_value=3.0, value=12.0, step=1.0)
            c_D    = cb3.number_input("D (mm)", min_value=10.0, value=32.0, step=1.0)
            c_B    = cb4.number_input("B (mm)", min_value=2.0, value=10.0, step=1.0)
            c_seal = cb5.selectbox("Στεγ.", ["2RSH", "2RS1", "2Z", "Open"])

            cb6, cb7, cb8, cb9, cb10 = st.columns(5)
            c_C     = cb6.number_input("C (N)", min_value=100.0, value=7280.0, step=100.0)
            c_C0    = cb7.number_input("C0 (N)", min_value=100.0, value=3100.0, step=100.0)
            c_nlim  = cb8.number_input("n_lim (rpm)", min_value=500.0, value=15000.0, step=500.0)
            c_damin = cb9.number_input("da_min (mm)", min_value=4.0, value=15.0, step=0.5)
            c_ramax = cb10.number_input("ra_max (mm)", min_value=0.1, value=0.6, step=0.1)

            cb11, cb12 = st.columns(2)
            c_damax = cb11.number_input("da_max (mm, 0=χωρίς όριο)", min_value=0.0, value=0.0, step=0.5)
            c_mass  = cb12.number_input("Μάζα (kg)", min_value=0.001, value=0.037, step=0.005, format="%.4f")

            if st.form_submit_button("Αποθήκευση & Επιλογή"):
                if c_code.strip():
                    new_b = {
                        "code": c_code.strip(), "series": "Custom", "seal": c_seal,
                        "d": float(c_d), "D": float(c_D), "B": float(c_B),
                        "C": float(c_C), "C0": float(c_C0), "n_lim": float(c_nlim),
                        "da_min": float(c_damin), "da_max": float(c_damax) if c_damax > 0 else None,
                        "ra_max": float(c_ramax), "mass": float(c_mass), "f0": 13.0,
                    }
                    st.session_state["custom_bearings"].append(new_b)
                    st.session_state[slot_key] = c_code.strip()
                    st.rerun()

    st.divider()
    ac1, ac2, ac3 = st.columns([1.6, 1.1, 0.7])
    all_visible_codes = disp_df["Κωδικός"].tolist() if not disp_df.empty else [current_code]
    def_idx = all_visible_codes.index(picked_code) if picked_code in all_visible_codes else 0
    final_code = ac1.selectbox(
        "Επιλεγμένο ρουλεμάν",
        all_visible_codes,
        index=def_idx,
        label_visibility="collapsed",
    )
    if ac2.button(f"Επιλογή {final_code}", type="primary", use_container_width=True):
        st.session_state[slot_key] = final_code
        st.rerun()
    if ac3.button("Κλείσιμο", use_container_width=True):
        st.rerun()


def generate_html_report(
    mat_choice, mat_props, Re, Rm, E_mod, G_mod,
    use_marin, surface_finish, use_kf,
    drive_summary, L, xA, xB, shaft_type, di_mm,
    seg_df, loads_df, strength_df, details_df,
    res, scale_nom, n_s, n_cr_rpm, ok_crit,
    bA_eval, bB_eval, fitA, fitB,
    ok_mis_A, ok_mis_B, shaft_ok, defl_ok, bearings_ok,
    mass_shaft_g, mass_total_g, png_vmt, png_def,
) -> str:
    now_str = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
    b64_vmt = base64.b64encode(png_vmt).decode("ascii") if png_vmt else ""
    b64_def = base64.b64encode(png_def).decode("ascii") if png_def else ""

    def badge(ok):
        if ok is None:
            return '<span class="badge warn">N/A</span>'
        return '<span class="badge pass">PASS</span>' if ok else '<span class="badge fail">FAIL</span>'

    b_rows = pd.DataFrame([
        {
            "Έδρα": "Ρουλεμάν A", "Κωδικός SKF": bA_eval["code"],
            "d×D×B (mm)": f"{bA_eval['d']:.0f}×{bA_eval['D']:.0f}×{bA_eval['B']:.0f}",
            "Fr (N)": round(res["Fr_A"], 1), "s0": round(bA_eval["s0"], 2),
            "L10h (h)": f"{bA_eval['L10h']:,.0f}",
            "Κλίση β (mrad / ')": f"{res['beta_A']*scale_nom*1000:.2f} / {rad_to_arcmin(res['beta_A']*scale_nom):.1f}'",
            "Όριο da / ra_max (mm)": f"{_fmt_da_range(bA_eval)} / {bA_eval['ra_max']:.1f}",
            "Ανοχές ISO (Άξ./Κέλ.)": f"{fitA['shaft']} / {fitA['housing']}",
            "Έλεγχος": "PASS" if (bA_eval["ok_all"] and ok_mis_A) else "FAIL",
        },
        {
            "Έδρα": "Ρουλεμάν B", "Κωδικός SKF": bB_eval["code"],
            "d×D×B (mm)": f"{bB_eval['d']:.0f}×{bB_eval['D']:.0f}×{bB_eval['B']:.0f}",
            "Fr (N)": round(res["Fr_B"], 1), "s0": round(bB_eval["s0"], 2),
            "L10h (h)": f"{bB_eval['L10h']:,.0f}",
            "Κλίση β (mrad / ')": f"{res['beta_B']*scale_nom*1000:.2f} / {rad_to_arcmin(res['beta_B']*scale_nom):.1f}'",
            "Όριο da / ra_max (mm)": f"{_fmt_da_range(bB_eval)} / {bB_eval['ra_max']:.1f}",
            "Ανοχές ISO (Άξ./Κέλ.)": f"{fitB['shaft']} / {fitB['housing']}",
            "Έλεγχος": "PASS" if (bB_eval["ok_all"] and ok_mis_B) else "FAIL",
        },
    ])

    ncr_str = f"{n_cr_rpm:,.0f} rpm ({n_s/n_cr_rpm*100:.1f}% · {'OK' if ok_crit else 'ΚΟΝΤΑ ΣΕ ΣΥΝΤΟΝΙΣΜΟ'})" if np.isfinite(n_cr_rpm) else "∞"

    return f"""<!DOCTYPE html>
<html lang="el">
<head>
<meta charset="utf-8">
<title>Τεχνική Αναφορά Ανάλυσης Ατράκτου & Ρουλεμάν</title>
<style>
  body {{ font-family: 'Inter', 'Segoe UI', Arial, sans-serif; color: #18181B; max-width: 960px; margin: 24px auto; padding: 0 20px; line-height: 1.45; }}
  h1 {{ border-bottom: 2px solid #18181B; padding-bottom: 8px; margin-bottom: 4px; font-size: 20px; }}
  h2 {{ color: #18181B; border-left: 3px solid #D97706; padding-left: 10px; margin-top: 24px; font-size: 15px; }}
  .meta {{ color: #52525B; font-size: 12px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0; }}
  .card {{ border: 1px solid #E4E4E7; border-radius: 6px; padding: 10px 12px; background: #FAFAFA; }}
  .card b {{ display: block; font-size: 11px; color: #52525B; text-transform: uppercase; margin-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 18px; font-size: 12px; }}
  th, td {{ border: 1px solid #D4D4D8; padding: 6px 8px; text-align: center; }}
  th {{ background: #F4F4F5; color: #18181B; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
  .pass {{ background: #DCFCE7; color: #166534; }}
  .fail {{ background: #FEE2E2; color: #991B1B; }}
  .warn {{ background: #FEF3C7; color: #92400E; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #D4D4D8; margin: 8px 0; border-radius: 6px; }}
  .page-break {{ page-break-before: always; }}
  @media print {{ body {{ margin: 0; padding: 10px; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <div class="no-print" style="background:#FFFBEB;border:1px solid #F59E0B;padding:8px 12px;border-radius:6px;margin-bottom:14px;font-size:12px;">
    Ctrl + P → Save as PDF για εξαγωγή σε A4.
  </div>
  <h1>Τεχνική Αναφορά Ανάλυσης Ατράκτου & Ρουλεμάν</h1>
  <div class="meta">{now_str} · Shaft & Bearing Studio</div>

  <div class="grid">
    <div class="card"><b>Αντοχή Ατράκτου</b> {badge(shaft_ok)}</div>
    <div class="card"><b>Παραμορφώσεις &amp; n_cr</b> {badge(defl_ok)}</div>
    <div class="card"><b>Ρουλεμάν SKF</b> {badge(bearings_ok)}</div>
    <div class="card"><b>Συνολική Μάζα</b> <b>{mass_total_g:.1f} g</b> (Άξ.: {mass_shaft_g:.1f} g)</div>
  </div>

  <h2>1. Υλικό, Κίνηση & Γεωμετρία</h2>
  <table>
    <tr><th>Υλικό</th><th>Re / Rm (MPa)</th><th>E / G (MPa)</th><th>Κόπωση</th><th>Άτρακτος</th></tr>
    <tr>
      <td>{mat_choice}<br><small>{mat_props['standard']} ({mat_props['range_label']})</small></td>
      <td>{Re:.0f} / {Rm:.0f}</td>
      <td>{E_mod:.0f} / {G_mod:.0f}</td>
      <td>{"Marin (" + surface_finish + ")" if use_marin else "0.5·Rm"} · {"Kf (Peterson q)" if use_kf else "Kt"}</td>
      <td>{shaft_type} (L={L:.1f} mm, xA={xA:.1f}, xB={xB:.1f}{f", di={di_mm:.1f}" if di_mm > 0 else ""})</td>
    </tr>
  </table>
  <p style="font-size:12.5px;"><b>Μετάδοση:</b> {drive_summary}</p>

  <h2>2. Βαθμίδες & Φορτία</h2>
  {seg_df.to_html(index=False, border=0)}
  {loads_df.to_html(index=False, border=0)}

  <h2>3. Σκαρίφημα & Εντατικά Μεγέθη (V, M, T)</h2>
  {f'<img src="data:image/png;base64,{b64_vmt}" alt="VMT">' if b64_vmt else ''}

  <div class="page-break"></div>
  <h2>4. Έλεγχος Αντοχής Κρίσιμων Σημείων</h2>
  {strength_df.to_html(index=False, border=0)}
  <p style="font-size:11.5px;color:#52525B;"><b>Συντελεστές Peterson/Shigley & Marin:</b></p>
  {details_df.to_html(index=False, border=0)}

  <h2>5. Παραμορφώσεις &amp; 1η Κρίσιμη Ταχύτητα</h2>
  <table>
    <tr><th>f_max Peak (mm)</th><th>f_max Ονομ. (mm)</th><th>Κλίση β_A / β_B Ονομ.</th><th>Στρέψη φ Peak</th><th>1η Κρίσιμη n_cr (Rayleigh)</th></tr>
    <tr>
      <td>{res['f_max']:.4f} (x={res['x_f_max']:.1f})</td>
      <td>{res['f_max']*scale_nom:.4f}</td>
      <td>{rad_to_arcmin(res['beta_A']*scale_nom):.1f}' / {rad_to_arcmin(res['beta_B']*scale_nom):.1f}'</td>
      <td>{res['phi_total']:.3f}° ({res['phi_per_m']:.2f}°/m)</td>
      <td>{ncr_str}</td>
    </tr>
  </table>
  {f'<img src="data:image/png;base64,{b64_def}" alt="Deformations">' if b64_def else ''}

  <h2>6. Επιλογή, Έλεγχος &amp; Ανοχές Έδρασης Ρουλεμάν SKF</h2>
  {b_rows.to_html(index=False, border=0)}
  <p style="font-size:11.5px;color:#52525B;">Τραχύτητα εδράνων κατά SKF: Άξονας <b>Ra ≤ 0.8 μm</b> · Κέλυφος <b>Ra ≤ 1.6 μm</b>.</p>
</body>
</html>"""


# ==============================================================================
# SESSION STATE (CLEAN SLATE)
# ==============================================================================
defaults = {
    "saved_scenarios": [],
    "extra_notches": [],
    "custom_bearings": [],
    "before_snapshot": None,
    "editor_ver": 0,
    "selected_bA": None,
    "selected_bB": None,
    "Fa_A_in": 0.0,
    "Fa_B_in": 0.0,
    "drive_mode": "Ηλεκτροκινητήρας (k_T, I)",
    "proj_kT": None, "proj_Inom": None, "proj_Imax": None,
    "proj_nmot": None, "proj_zmot": None, "proj_Ks": 1.5,
    "gen_input_type": "Ισχύς P (kW)", "gen_P_kW": None,
    "gen_T_nom": None, "gen_ns": None, "gen_Kpeak": 1.0,
    "proj_L": None, "proj_xA": None, "proj_xB": None,
    "n_segs": 3,
    "seg_ends": [None, None, None, None, None, None],
    "seg_ds":   [None, None, None, None, None, None],
    "in_name": "Αλυσοτροχός Εισόδου", "in_type": "Αλυσοτροχός",
    "in_x": None, "in_z": None, "in_dim_mode": "Βήμα p / Module m (mm)",
    "in_dim_val": None, "in_theta": 0.0,
    "out_name": "Πινιόν Εξόδου", "out_type": "Αλυσοτροχός",
    "out_x": None, "out_z": None, "out_dim_mode": "Βήμα p / Module m (mm)",
    "out_dim_val": None, "out_theta": 0.0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = list(v) if isinstance(v, list) else v

ALL_BEARINGS = get_all_bearings(st.session_state["custom_bearings"])
ALL_CODES = [b["code"] for b in ALL_BEARINGS]
ver = st.session_state["editor_ver"]

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown(
    '<div class="app-header">'
    '  <h1 class="app-title">Shaft &amp; Bearing Studio</h1>'
    '  <span class="app-sub">ISO 683-2 · PETERSON / SHIGLEY · SKF</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ==============================================================================
# SIDEBAR (ΥΛΙΚΟ ΜΠΡΟΣΤΑ, ΡΥΘΜΙΣΕΙΣ ΣΕ ΚΑΘΑΡΑ EXPANDERS)
# ==============================================================================
st.sidebar.markdown("##### Υλικό Ατράκτου")

cur_ds = []
for i in range(int(st.session_state.get(f"n_segs_{ver}", st.session_state["n_segs"]))):
    dv = st.session_state.get(f"seg_d_{i}_{ver}", st.session_state["seg_ds"][i])
    if dv is not None and dv > 0:
        cur_ds.append(float(dv))
ruling_d = max(cur_ds) if cur_ds else 16.0

mat_choice = st.sidebar.selectbox("Πρότυπο (ISO 683-2)", list(MATERIALS_DB.keys()), label_visibility="collapsed")
mat_props = get_material_props(mat_choice, d_mm=ruling_d)
st.sidebar.caption(f"{mat_props['standard']} · {mat_props['range_label']} (d_max = {ruling_d:.1f} mm)")

mat_key_suffix = f"{mat_choice}_{mat_props['range_label']}"
mc_s1, mc_s2 = st.sidebar.columns(2)
Re = mc_s1.number_input("Re (MPa)", min_value=50.0, value=mat_props["Re"], step=10.0, key=f"Re_{mat_key_suffix}")
Rm = mc_s2.number_input("Rm (MPa)", min_value=100.0, value=mat_props["Rm"], step=10.0, key=f"Rm_{mat_key_suffix}")
mc_s3, mc_s4 = st.sidebar.columns(2)
E_mod = mc_s3.number_input("E (MPa)", min_value=10000.0, value=mat_props["E"], step=5000.0, key=f"E_{mat_key_suffix}")
G_mod = mc_s4.number_input("G (MPa)", min_value=5000.0, value=mat_props["G"], step=5000.0, key=f"G_{mat_key_suffix}")

if mat_props["out_of_range"] and mat_choice != "Custom (Manual)":
    st.sidebar.warning("Διάμετρος εκτός ορίου ISO 683-2.")

with st.sidebar.expander("Κόπωση & Στόχοι Ασφαλείας", expanded=False):
    use_marin = st.toggle(
        "Όριο κόπωσης Marin (ka, kb)",
        value=True,
        help="Ενεργό: σ'_bW = ka·kb·(0.5·Rm). Ανενεργό: 0.5·Rm.",
    )
    surface_finish = st.selectbox("Κατεργασία επιφάνειας", list(SURFACE_FINISH_DB.keys()), index=1, disabled=not use_marin)
    use_kf = st.toggle("Ευαισθησία εγκοπής Kf (Peterson q)", value=False)
    a0 = st.number_input("Λόγος καταπόνησης α0", min_value=0.1, max_value=1.5, value=0.7, step=0.1)
    st.divider()
    t1, t2 = st.columns(2)
    n_st_target = t1.number_input("n_st στόχος", min_value=1.0, value=2.0, step=0.1)
    n_f_target  = t2.number_input("n_f στόχος", min_value=1.0, value=2.0, step=0.1)
    t3, t4 = st.columns(2)
    s0_target   = t3.number_input("s0 στόχος", min_value=1.0, value=2.0, step=0.1)
    L10h_target = t4.number_input("L10h (h)", min_value=100.0, value=1000.0, step=100.0)

with st.sidebar.expander("Παραδείγματα (Presets)", expanded=False):
    preset_choice = st.selectbox("Επιλογή παραδείγματος", list(PRESETS.keys()), label_visibility="collapsed")
    if st.button("Φόρτωση", use_container_width=True):
        pdata = PRESETS[preset_choice]
        for tk, tv in defaults.items():
            if tk not in ("saved_scenarios", "custom_bearings"):
                st.session_state[tk] = list(tv) if isinstance(tv, list) else tv
        if pdata is not None:
            for tk, tv in pdata.items():
                st.session_state[tk] = list(tv) if isinstance(tv, list) else tv
        st.session_state["before_snapshot"] = None
        st.session_state["editor_ver"] = ver + 1
        st.rerun()

with st.sidebar.expander("Save / Load Project (.json)", expanded=False):
    save_btn_slot = st.container()
    uploaded_proj = st.file_uploader("Φόρτωση .json", type=["json"], label_visibility="collapsed")
    if uploaded_proj is not None and st.button("Εφαρμογή αρχείου", use_container_width=True):
        try:
            pdata = json.load(uploaded_proj)
            for fld in defaults.keys():
                if fld in pdata and fld not in ("editor_ver", "before_snapshot"):
                    st.session_state[fld] = pdata[fld]
            for dm_k in ("in_dim_mode", "out_dim_mode"):
                if st.session_state.get(dm_k) == "Διάμετρος d0 (mm)":
                    st.session_state[dm_k] = "Διάμετρος τροχού d0 (mm)"
            for arr_k in ("seg_ends", "seg_ds"):
                arr = list(st.session_state.get(arr_k, []))
                st.session_state[arr_k] = (arr + [None] * 6)[:6]
            st.session_state["editor_ver"] += 1
            st.session_state["before_snapshot"] = None
            st.rerun()
        except Exception as e:
            st.error(f"Σφάλμα: {e}")

# Κορυφαία Status Strip (Πλήρως Φωτισμένα Συννεφάκια) + Undo Banner
summary_bar = st.container()
recheck_banner = st.container()

# ==============================================================================
# 3 ΚΑΘΑΡΕΣ ΚΑΡΤΕΛΕΣ
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "01 · Δεδομένα & Διαγράμματα",
    "02 · Έλεγχος Αντοχής & Παραμορφώσεις",
    "03 · Ρουλεμάν SKF & Αναφορά",
])

# ------------------------------------------------------------------------------
# TAB 1: ΕΙΣΑΓΩΓΗ ΔΕΔΟΜΕΝΩΝ
# ------------------------------------------------------------------------------
with tab1:
    th1, th2 = st.columns([4.0, 0.8])
    th1.markdown('<div class="sec-title">1. Κίνηση & Μετάδοση</div>', unsafe_allow_html=True)
    with th2.popover("Τύποι", use_container_width=True):
        st.markdown("**Μετάδοση & Δυνάμεις**")
        st.latex(r"T_{s,\max} = k_T \cdot I_{\max} \cdot i_1,\quad T_d = T_{s,\max}\cdot K_s")
        st.latex(r"T_{\text{nom}} = \frac{9549.3\,P\,[\text{kW}]}{n_s\,[\text{rpm}]},\quad r_{\text{chain}} = \frac{p}{2\sin(180^\circ/z)}")
        st.latex(r"F_d = \frac{T_d}{r},\quad F_r = F_u \tan(20^\circ)\;\text{(γρανάζια)}")

    drive_opts = ["Ηλεκτροκινητήρας (k_T, I)", "Γενική Μετάδοση (P, n ή T)"]
    drive_mode = st.radio(
        "Τρόπος εισαγωγής",
        drive_opts,
        index=drive_opts.index(st.session_state["drive_mode"]),
        horizontal=True,
        label_visibility="collapsed",
        key=f"drive_mode_{ver}",
    )

    kT_mNm = I_nom = I_max = n_mot = z_mot = None
    gen_input_type = st.session_state["gen_input_type"]
    gen_P_kW = gen_T_nom = gen_ns = None
    gen_Kpeak = float(st.session_state["gen_Kpeak"])

    if drive_mode == "Ηλεκτροκινητήρας (k_T, I)":
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        kT_mNm = m1.number_input("k_T (mNm/A)", min_value=0.1, value=st.session_state["proj_kT"], step=1.0, key=f"kT_{ver}")
        I_nom  = m2.number_input("I_nom (A)", min_value=0.1, value=st.session_state["proj_Inom"],  step=0.5, key=f"Inom_{ver}")
        I_max  = m3.number_input("I_max (A)", min_value=0.1, value=st.session_state["proj_Imax"],  step=1.0, key=f"Imax_{ver}")
        n_mot  = m4.number_input("n_mot (rpm)", min_value=1.0, value=st.session_state["proj_nmot"],  step=100.0, key=f"nmot_{ver}")
        z_mot  = m5.number_input("z_mot", min_value=1.0, value=st.session_state["proj_zmot"],  step=1.0, key=f"zmot_{ver}")
        K_s    = m6.number_input("K_s", min_value=1.0, value=float(st.session_state["proj_Ks"]), step=0.1, key=f"Ks_{ver}")
    else:
        gmode_opts = ["Ισχύς P (kW)", "Ροπή άξονα T_nom (Nm)"]
        g1, g2, g3, g4, g5 = st.columns([1.2, 1.0, 1.0, 0.9, 0.9])
        gen_input_type = g1.selectbox("Δίνεται", gmode_opts, index=gmode_opts.index(st.session_state["gen_input_type"]), key=f"gen_it_{ver}")
        if gen_input_type == "Ισχύς P (kW)":
            gen_P_kW = g2.number_input("P (kW)", min_value=0.01, value=st.session_state["gen_P_kW"],  step=0.5, key=f"gen_P_{ver}")
        else:
            gen_T_nom = g2.number_input("T_nom (Nm)", min_value=0.01, value=st.session_state["gen_T_nom"],  step=5.0, key=f"gen_T_{ver}")
        gen_ns    = g3.number_input("n_s (rpm)", min_value=1.0, value=st.session_state["gen_ns"],  step=50.0, key=f"gen_ns_{ver}")
        gen_Kpeak = g4.number_input("T_peak/T_nom", min_value=1.0, value=float(st.session_state["gen_Kpeak"]), step=0.1, key=f"gen_Kp_{ver}")
        K_s       = g5.number_input("K_s", min_value=1.0, value=float(st.session_state["proj_Ks"]), step=0.1, key=f"Ks_gen_{ver}")

    motor_metrics_box = st.container()

    st.markdown('<div class="sec-title" style="margin-top:1.1rem;">2. Γεωμετρία Άξονα &amp; Βαθμίδες</div>', unsafe_allow_html=True)
    g1, g2, g3, g4, g5 = st.columns([1.0, 1.0, 1.0, 0.9, 0.8])
    L  = g1.number_input("Μήκος L (mm)", min_value=1.0, value=st.session_state["proj_L"],  step=1.0, key=f"L_{ver}")
    xA = g2.number_input("Ρουλεμάν A, x_A (mm)", min_value=0.0, value=st.session_state["proj_xA"],  step=1.0, key=f"xA_{ver}")
    xB = g3.number_input("Ρουλεμάν B, x_B (mm)", min_value=0.0, value=st.session_state["proj_xB"],  step=1.0, key=f"xB_{ver}")
    shaft_type = g4.selectbox("Διατομή", ["Συμπαγής", "Κοίλη"])
    n_segs = int(g5.number_input("Βαθμίδες", min_value=1, max_value=6, value=int(st.session_state["n_segs"]), step=1, key=f"n_segs_{ver}"))
    di_mm = st.number_input("Εσωτερική διάμετρος d_i (mm)", min_value=0.0, value=5.0, step=1.0) if shaft_type == "Κοίλη" else 0.0

    # Αυτόματη αλυσίδα βαθμίδων
    seg_rows, seg_errors = [], []
    seg_ends_cur = list(st.session_state["seg_ends"])
    seg_ds_cur   = list(st.session_state["seg_ds"])
    prev_x = 0.0
    for i in range(n_segs):
        sc1, sc2, sc3 = st.columns([1.0, 1.1, 1.1])
        sc1.text_input(f"Βαθμίδα {i+1} · Από x", value=f"{prev_x:.1f}", disabled=True, key=f"seg_start_disp_{i}_{ver}")
        if i == n_segs - 1:
            end_x = float(L) if L is not None else None
            sc2.text_input("Έως x (L)", value=f"{end_x:.1f}" if end_x is not None else "—", disabled=True, key=f"seg_end_last_{i}_{ver}")
        else:
            end_x = sc2.number_input(
                "Έως x (mm)", min_value=0.1,
                value=st.session_state["seg_ends"][i],
                 step=1.0, key=f"seg_end_{i}_{ver}"
            )
            seg_ends_cur[i] = end_x

        d_val = sc3.number_input(
            f"d{i+1} (mm)", min_value=1.0,
            value=st.session_state["seg_ds"][i],
             step=1.0, key=f"seg_d_{i}_{ver}"
        )
        seg_ds_cur[i] = d_val

        if end_x is not None and d_val is not None:
            if end_x <= prev_x:
                seg_errors.append(f"Βαθμίδα {i+1}: Έως x ({end_x:.1f}) ≤ Από x ({prev_x:.1f}).")
            elif L is not None and end_x > L + 1e-6:
                seg_errors.append(f"Βαθμίδα {i+1}: Έως x ({end_x:.1f}) > L ({L:.1f}).")
            else:
                seg_rows.append({"Από x (mm)": round(prev_x, 2), "Έως x (mm)": round(float(end_x), 2), "d (mm)": float(d_val)})
            prev_x = float(end_x)

    for se in seg_errors:
        st.error(se)
    seg_df = pd.DataFrame(seg_rows, columns=["Από x (mm)", "Έως x (mm)", "d (mm)"])

    st.markdown('<div class="sec-title" style="margin-top:1.1rem;">3. Στοιχεία Μετάδοσης</div>', unsafe_allow_html=True)
    col_in, col_out = st.columns(2)
    type_opts = ["Αλυσοτροχός", "Γρανάζι (α=20°)"]
    dim_opts  = ["Βήμα p / Module m (mm)", "Διάμετρος τροχού d0 (mm)"]

    with col_in:
        with st.container(border=True):
            st.markdown('<span class="pill amber">ΕΙΣΟΔΟΣ +T</span>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            in_name = c1.text_input("Όνομα", value=st.session_state["in_name"], key=f"in_name_{ver}")
            in_type = c2.selectbox("Τύπος", type_opts, index=type_opts.index(st.session_state["in_type"]), key=f"in_type_{ver}")
            c3, c4 = st.columns(2)
            in_x = c3.number_input("Θέση x (mm)", min_value=0.0, value=st.session_state["in_x"],  step=1.0, key=f"in_x_{ver}")
            in_z = c4.number_input("Δόντια z_in", min_value=3.0, value=st.session_state["in_z"],  step=1.0, key=f"in_z_{ver}")
            c5, c6, c7 = st.columns([1.25, 1.0, 0.75])
            in_dm_cur = st.session_state["in_dim_mode"] if st.session_state["in_dim_mode"] in dim_opts else dim_opts[0]
            in_dim_mode = c5.selectbox("Διάσταση από", dim_opts, index=dim_opts.index(in_dm_cur), key=f"in_dm_{ver}")
            in_dim_lbl  = "Αρχική Ø d0 (mm)" if in_dim_mode == "Διάμετρος τροχού d0 (mm)" else ("Βήμα p (mm)" if in_type == "Αλυσοτροχός" else "Module m (mm)")
            in_dim_val  = c6.number_input(in_dim_lbl, min_value=0.1, value=st.session_state["in_dim_val"],  step=0.5, key=f"in_dv_{ver}")
            in_theta    = c7.number_input("θ (°)", value=float(st.session_state["in_theta"]), step=15.0, help="Διεύθυνση δύναμης στο επίπεδο yz (0° = +Y).", key=f"in_th_{ver}")

    with col_out:
        with st.container(border=True):
            st.markdown('<span class="pill neutral">ΕΞΟΔΟΣ -T</span>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            out_name = c1.text_input("Όνομα ", value=st.session_state["out_name"], key=f"out_name_{ver}")
            out_type = c2.selectbox("Τύπος ", type_opts, index=type_opts.index(st.session_state["out_type"]), key=f"out_type_{ver}")
            c3, c4 = st.columns(2)
            out_x = c3.number_input("Θέση x (mm) ", min_value=0.0, value=st.session_state["out_x"],  step=1.0, key=f"out_x_{ver}")
            out_z = c4.number_input("Δόντια z_out", min_value=3.0, value=st.session_state["out_z"],  step=1.0, key=f"out_z_{ver}")
            c5, c6, c7 = st.columns([1.25, 1.0, 0.75])
            out_dm_cur = st.session_state["out_dim_mode"] if st.session_state["out_dim_mode"] in dim_opts else dim_opts[0]
            out_dim_mode = c5.selectbox("Διάσταση από ", dim_opts, index=dim_opts.index(out_dm_cur), key=f"out_dm_{ver}")
            out_dim_lbl  = "Αρχική Ø d0 (mm) " if out_dim_mode == "Διάμετρος τροχού d0 (mm)" else ("Βήμα p (mm) " if out_type == "Αλυσοτροχός" else "Module m (mm) ")
            out_dim_val  = c6.number_input(out_dim_lbl, min_value=0.1, value=st.session_state["out_dim_val"],  step=0.5, key=f"out_dv_{ver}")
            out_theta    = c7.number_input("θ (°) ", value=float(st.session_state["out_theta"]), step=15.0, help="Διεύθυνση δύναμης στο επίπεδο yz (0° = +Y).", key=f"out_th_{ver}")

    tab1_results_slot = st.container()

# ==============================================================================
# ΚΕΝΤΡΙΚΟΣ ΥΠΟΛΟΓΙΣΜΟΣ
# ==============================================================================
proj_payload = {
    "drive_mode": drive_mode,
    "proj_L": L, "proj_xA": xA, "proj_xB": xB,
    "proj_kT": kT_mNm, "proj_Inom": I_nom, "proj_Imax": I_max,
    "proj_nmot": n_mot, "proj_zmot": z_mot, "proj_Ks": K_s,
    "gen_input_type": gen_input_type, "gen_P_kW": gen_P_kW,
    "gen_T_nom": gen_T_nom, "gen_ns": gen_ns, "gen_Kpeak": gen_Kpeak,
    "n_segs": n_segs, "seg_ends": seg_ends_cur, "seg_ds": seg_ds_cur,
    "in_name": in_name, "in_type": in_type, "in_x": in_x, "in_z": in_z,
    "in_dim_mode": in_dim_mode, "in_dim_val": in_dim_val, "in_theta": in_theta,
    "out_name": out_name, "out_type": out_type, "out_x": out_x, "out_z": out_z,
    "out_dim_mode": out_dim_mode, "out_dim_val": out_dim_val, "out_theta": out_theta,
    "extra_notches": st.session_state["extra_notches"],
    "custom_bearings": st.session_state["custom_bearings"],
    "selected_bA": st.session_state["selected_bA"],
    "selected_bB": st.session_state["selected_bB"],
}
with save_btn_slot:
    st.download_button(
        "Αποθήκευση Project (.json)",
        data=json.dumps(proj_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="shaft_project.json",
        mime="application/json",
        use_container_width=True,
    )

drive_summary = ""
if drive_mode == "Ηλεκτροκινητήρας (k_T, I)":
    motor_ready = all(v is not None for v in (kT_mNm, I_nom, I_max, n_mot, z_mot, in_z))
    if motor_ready:
        i1 = in_z / z_mot
        n_s = n_mot / i1
        T_m_nom = (kT_mNm / 1000.0) * I_nom
        T_m_max = (kT_mNm / 1000.0) * I_max
        T_s_nom = T_m_nom * i1
        T_s_max = T_m_max * i1
        Td_Nm   = T_s_max * K_s
        scale_nom = min(1.0, I_nom / (I_max * K_s))
        drive_summary = f"BLDC (k_T={kT_mNm} mNm/A, I_nom={I_nom} A, I_max={I_max} A, i1={i1:.3f}, n_s={n_s:.1f} rpm, T_nom={T_s_nom:.2f} Nm, T_d={Td_Nm:.2f} Nm)"
        with motor_metrics_box:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("i₁ · n_s", f"{i1:.3f}", f"{n_s:.1f} rpm")
            mc2.metric("T_nom Ατράκτου", f"{T_s_nom:.2f} Nm", f"Μοτέρ {T_m_nom:.2f} Nm")
            mc3.metric("T_peak Ατράκτου", f"{T_s_max:.2f} Nm", f"I_max = {I_max:.1f} A")
            mc4.metric("Σχεδιαστική T_d", f"{Td_Nm:.2f} Nm", f"K_s = {K_s:.2f}")
    else:
        n_s, T_s_nom, Td_Nm, scale_nom = 1500.0, 0.0, 0.0, 1.0
else:
    val_ok = (gen_P_kW is not None) if gen_input_type == "Ισχύς P (kW)" else (gen_T_nom is not None)
    motor_ready = val_ok and (gen_ns is not None)
    if motor_ready:
        n_s = float(gen_ns)
        T_s_nom = (9549.3 * float(gen_P_kW) / n_s) if gen_input_type == "Ισχύς P (kW)" else float(gen_T_nom)
        T_s_max = T_s_nom * gen_Kpeak
        Td_Nm   = T_s_max * K_s
        scale_nom = min(1.0, T_s_nom / Td_Nm) if Td_Nm > 0 else 1.0
        P_eq = (T_s_nom * n_s) / 9549.3
        drive_summary = f"Γενική Μετάδοση (P={P_eq:.2f} kW, n_s={n_s:.0f} rpm, T_nom={T_s_nom:.2f} Nm, T_d={Td_Nm:.2f} Nm)"
        with motor_metrics_box:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Ισχύς · Στροφές", f"{P_eq:.2f} kW", f"{n_s:.0f} rpm")
            mc2.metric("T_nom", f"{T_s_nom:.2f} Nm")
            mc3.metric("T_peak", f"{T_s_max:.2f} Nm", f"×{gen_Kpeak:.2f}")
            mc4.metric("Σχεδιαστική T_d", f"{Td_Nm:.2f} Nm", f"K_s = {K_s:.2f}")
    else:
        n_s, T_s_nom, Td_Nm, scale_nom = 1500.0, 0.0, 0.0, 1.0

gear_errors = []
if in_x is not None and L is not None and (in_x < 0 or in_x > L):
    gear_errors.append(f"{in_name}: x = {in_x:.1f} mm εκτός άξονα [0, {L}].")
if out_x is not None and L is not None and (out_x < 0 or out_x > L):
    gear_errors.append(f"{out_name}: x = {out_x:.1f} mm εκτός άξονα [0, {L}].")
if in_x is not None and out_x is not None and abs(in_x - out_x) < 1e-3:
    gear_errors.append("Η Είσοδος και η Έξοδος δεν μπορούν να έχουν την ίδια θέση x.")

load_rows = []
if motor_ready and not gear_errors:
    row_in  = calc_element_load(in_name, in_type, "Είσοδος (+T)", in_x, in_z, in_dim_mode, in_dim_val, in_theta, T_s_nom, Td_Nm)
    row_out = calc_element_load(out_name, out_type, "Έξοδος (-T)", out_x, out_z, out_dim_mode, out_dim_val, out_theta, T_s_nom, Td_Nm)
    if row_in:
        load_rows.append(row_in)
    if row_out:
        load_rows.append(row_out)

loads_df = pd.DataFrame(load_rows)
both_gears_ok = (len(load_rows) == 2)
geom_ready = (L is not None) and (xA is not None) and (xB is not None) and (xB > xA) and (xB <= L) and (not seg_errors) and (not seg_df.empty)
res = solve_beam(L, xA, xB, loads_df, seg_df, E_mod, G_mod, di_mm=di_mm) if (geom_ready and both_gears_ok and not gear_errors) else None

shaft_ok = defl_ok = bearings_ok = None
min_n_st = min_n_f = d_min_global = 0.0
bA_obj = bB_obj = auto_bA = auto_bB = bA_eval = bB_eval = None
fitA = fitB = None
ok_mis_A = ok_mis_B = ok_crit = True
n_cr_rpm = float("inf")
width_warns_A, width_warns_B = [], []
shaft_diags = []
strength_df = pd.DataFrame()
details_df  = pd.DataFrame()
mass_shaft_g = mass_total_g = 0.0
png_vmt = png_def = None

Fa_A_val = float(st.session_state.get("Fa_A_in", 0.0))
Fa_B_val = float(st.session_state.get("Fa_B_in", 0.0))

if res is not None:
    auto_bA = pick_best_bearing(ALL_BEARINGS, res["d_at_A"], res["Fr_A"], n_s, scale_nom, s0_target, L10h_target, Fa_A_val, ["2RSH", "2RS1", "2Z", "Open"], ["60", "62", "63"])
    auto_bB = pick_best_bearing(ALL_BEARINGS, res["d_at_B"], res["Fr_B"], n_s, scale_nom, s0_target, L10h_target, Fa_B_val, ["2RSH", "2RS1", "2Z", "Open"], ["60", "62", "63"])
    code_A_cur = st.session_state["selected_bA"] if st.session_state["selected_bA"] in ALL_CODES else (auto_bA["code"] if auto_bA else ALL_CODES[0])
    code_B_cur = st.session_state["selected_bB"] if st.session_state["selected_bB"] in ALL_CODES else (auto_bB["code"] if auto_bB else ALL_CODES[0])
    bA_obj = next((b for b in ALL_BEARINGS if b["code"] == code_A_cur), ALL_BEARINGS[0])
    bB_obj = next((b for b in ALL_BEARINGS if b["code"] == code_B_cur), ALL_BEARINGS[0])

    ra_A, ra_B = bA_obj["ra_max"], bB_obj["ra_max"]
    crit_points = []
    for sh in detect_shoulders(seg_df):
        xv = float(sh["x (mm)"])
        near_A = abs(xv - xA) <= abs(xv - xB)
        crit_points.append({
            "Διατομή": f"{sh['Διατομή']} (προς {'A' if near_A else 'B'})",
            "x (mm)": xv, "Τύπος": "Ώμος με λαιμό",
            "d (mm)": float(sh["d (mm)"]), "D (mm)": float(sh["D (mm)"]),
            "r (mm)": float(ra_A if near_A else ra_B),
            "Manual α_kb": np.nan, "Manual α_kt": np.nan,
        })

    x_mmax = float(res["x"][np.argmax(res["M_res"])])
    for cname, cx in [
        ("Ρουλεμάν A", float(xA)),
        ("Ρουλεμάν B", float(xB)),
        (in_name, float(in_x)),
        (out_name, float(out_x)),
        ("Μέγιστη Κάμψη (M_max)", x_mmax),
    ]:
        if not any(abs(p["x (mm)"] - cx) < 0.8 for p in crit_points):
            crit_points.append({
                "Διατομή": cname, "x (mm)": round(cx, 2),
                "Τύπος": "Λεία άτρακτος",
                "d (mm)": round(float(np.interp(cx, res["x"], res["d_x"])), 2),
                "D (mm)": np.nan, "r (mm)": np.nan,
                "Manual α_kb": np.nan, "Manual α_kt": np.nan,
            })

    for en in st.session_state["extra_notches"]:
        crit_points.append(en)
    crit_points.sort(key=lambda p: p["x (mm)"])

    clean_rows, detail_rows = [], []
    for row in crit_points:
        name  = str(row["Διατομή"])
        xv    = float(row["x (mm)"])
        d     = float(row["d (mm)"])
        gtype = str(row["Τύπος"])
        D_val = row.get("D (mm)", np.nan)
        r_val = row.get("r (mm)", np.nan)

        akb, akt, src_note, _ = calc_stress_concentration(
            gtype, d, D_val, r_val, row.get("Manual α_kb", np.nan), row.get("Manual α_kt", np.nan)
        )
        kf_b, kf_t, _ = effective_fatigue_factors(akb, akt, Rm, r_val, use_kf)
        ka, kb, sigma_bW_eff = calc_marin_factors(Rm, d, surface_finish, use_marin)

        V_v, M_v, T_v = eval_internal_at_x(xv, xA, xB, res)
        di_loc = min(di_mm, d - 0.5) if di_mm > 0 else 0.0
        ratio4 = (di_loc / d) ** 4 if d > 0 else 0.0
        Wb = (np.pi * (d**3) / 32.0) * (1.0 - ratio4)
        Wt = (np.pi * (d**3) / 16.0) * (1.0 - ratio4)
        A_sec = (np.pi / 4.0) * (d**2 - di_loc**2)

        sb = M_v / Wb if Wb > 0 else 0.0
        tt = T_v / Wt if Wt > 0 else 0.0
        tv = (4.0 / 3.0) * (V_v / A_sec) if A_sec > 0 else 0.0

        seq = max(np.sqrt((sb * akb)**2 + 3.0 * (tt * akt)**2), np.sqrt(3.0) * (tt + tv))
        n_st = Re / seq if seq > 0 else np.inf

        sv_nom = np.sqrt((sb * kf_b * scale_nom)**2 + 3.0 * (a0 * tt * kf_t * scale_nom)**2)
        n_f = sigma_bW_eff / sv_nom if sv_nom > 0 else np.inf

        ok_st, ok_nf = n_st >= n_st_target, n_f >= n_f_target
        d_min_st = d * np.cbrt(n_st_target / n_st) if (n_st < n_st_target and n_st > 0) else d
        d_min_nf = d * np.cbrt(n_f_target / n_f) if (n_f < n_f_target and n_f > 0) else d
        d_min_loc = max(d_min_st, d_min_nf)
        d_min_global = max(d_min_global, d_min_loc)

        clean_rows.append({
            "Κρίσιμο Σημείο": name,
            "x (mm)": round(xv, 2),
            "σ_b (MPa)": round(sb, 1),
            "τ_t (MPa)": round(tt, 1),
            "τ_v (MPa)": round(tv, 1),
            "σ_eq (MPa)": round(seq, 1),
            "n_st": round(n_st, 2),
            "n_f": round(n_f, 2),
            "Έλεγχος Αντοχής": "PASS" if (ok_st and ok_nf) else "FAIL",
        })
        detail_rows.append({
            "Κρίσιμο Σημείο": name, "Τύπος": gtype, "d (mm)": d,
            "D (mm)": round(float(D_val), 1) if pd.notna(D_val) else "-",
            "r (mm)": round(float(r_val), 2) if pd.notna(r_val) else "-",
            "α_kb": akb, "α_kt": akt, "ka": ka, "kb": kb,
            "σ'_bW (MPa)": round(sigma_bW_eff, 1),
            "d_min (mm)": round(d_min_loc, 2),
            "Πηγή α_k": src_note,
        })
        if not (ok_st and ok_nf):
            shaft_diags.append((name, xv, d, d_min_loc, n_st, n_f))

    strength_df = pd.DataFrame(clean_rows)
    details_df  = pd.DataFrame(detail_rows)
    min_n_st = float(strength_df["n_st"].min())
    min_n_f  = float(strength_df["n_f"].min())
    shaft_ok = len(shaft_diags) == 0

    # Παραμορφώσεις, Κλίσεις SKF & 1η Κρίσιμη Ταχύτητα n_cr (Rayleigh)
    l_span = xB - xA
    f_all_loose = 0.0005 * l_span
    beta_A_nom_mrad = res["beta_A"] * scale_nom * 1000.0
    beta_B_nom_mrad = res["beta_B"] * scale_nom * 1000.0
    ok_mis_A = beta_A_nom_mrad <= SKF_MISALIGN_MAX_MRAD
    ok_mis_B = beta_B_nom_mrad <= SKF_MISALIGN_MAX_MRAD
    ok_f_defl = (res["f_max"] * scale_nom) <= f_all_loose

    n_cr_rpm = calc_critical_speed_rpm(L, xA, xB, res["x"], res["d_x"], E_mod, di_mm=di_mm)
    ok_crit = (n_s < 0.7 * n_cr_rpm)
    defl_ok = ok_f_defl and ok_mis_A and ok_mis_B and ok_crit

    # Ρουλεμάν SKF, Ανοχές ISO 286 & Έλεγχος πλάτους B
    bA_eval = evaluate_bearing(bA_obj, res["Fr_A"], n_s, scale_nom, s0_target, L10h_target, Fa_peak=Fa_A_val, d_shoulder=res["d_max"])
    bB_eval = evaluate_bearing(bB_obj, res["Fr_B"], n_s, scale_nom, s0_target, L10h_target, Fa_peak=Fa_B_val, d_shoulder=res["d_max"])
    fitA = suggest_skf_fits(bA_eval["d"], bA_eval["P_nom"], bA_eval["C"])
    fitB = suggest_skf_fits(bB_eval["d"], bB_eval["P_nom"], bB_eval["C"])
    bearings_ok = bA_eval["ok_all"] and bB_eval["ok_all"] and ok_mis_A and ok_mis_B

    width_warns_A = check_bearing_width_fit(xA, bA_obj["B"], L, seg_df, f"Έδρα A ({bA_obj['code']})")
    width_warns_B = check_bearing_width_fit(xB, bB_obj["B"], L, seg_df, f"Έδρα B ({bB_obj['code']})")

    mass_shaft_g = calc_shaft_mass_kg(seg_df, di_mm=di_mm) * 1000.0
    mass_total_g = mass_shaft_g + (bA_eval["mass"] + bB_eval["mass"]) * 1000.0

    # Δημιουργία PNG στο background για λήψη & HTML→PDF αναφορά
    fig_vmt_static = build_vmt_figure(
        L, xA, xB, seg_df, di_mm, res,
        bA_obj, bB_obj,
        bool(bA_eval["ok_all"] and ok_mis_A),
        bool(bB_eval["ok_all"] and ok_mis_B),
        len(width_warns_A) > 0,
        len(width_warns_B) > 0,
        shaft_diags, in_x, out_x,
    )
    png_vmt = fig_to_png_bytes(fig_vmt_static)
    plt.close(fig_vmt_static)

    fig_def_static = build_deflection_figure(res, xA, xB, scale_nom)
    png_def = fig_to_png_bytes(fig_def_static)
    plt.close(fig_def_static)

# ------------------------------------------------------------------------------
# TAB 1 ΑΠΟΤΕΛΕΣΜΑΤΑ (2D ΣΚΑΡΙΦΗΜΑ + ΔΙΑΔΡΑΣΤΙΚΑ PLOTLY V, M, T)
# ------------------------------------------------------------------------------
with tab1_results_slot:
    for err in gear_errors:
        st.error(err)

    if not loads_df.empty:
        st.markdown('<div class="sec-title" style="margin-top:0.9rem;">Φορτία Μετάδοσης</div>', unsafe_allow_html=True)
        render_html_table(
            loads_df,
            fmt_map={
                "x (mm)": "{:.2f}", "Ακτίνα r (mm)": "{:.2f}",
                "T_nom (Nm)": "{:.3f}", "T_d (Nm)": "{:.3f}",
                "F_nom (N)": "{:.1f}", "F_d (N)": "{:.1f}",
                "Fy (N)": "{:.1f}", "Fz (N)": "{:.1f}", "ΔT (Nm)": "{:+.3f}",
            },
        )

    if res is not None:
        V_max_val = float(np.max(res["V_res"]))
        M_max_val = float(np.max(res["M_res"]))
        T_max_val = float(np.max(np.abs(res["T"])))
        x_M_max   = float(res["x"][np.argmax(res["M_res"])])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Αντίδραση A (Fr_A)", f"{res['Fr_A']:.1f} N", f"Ry {res['R_Ay']:.0f} · Rz {res['R_Az']:.0f}")
        c2.metric("Αντίδραση B (Fr_B)", f"{res['Fr_B']:.1f} N", f"Ry {res['R_By']:.0f} · Rz {res['R_Bz']:.0f}")
        c3.metric("Μέγιστη Κάμψη M_max", f"{M_max_val:.2f} Nm", f"x = {x_M_max:.1f} mm")
        c4.metric("Μέγιστη Στρέψη T_max", f"{T_max_val:.2f} Nm", f"V_max = {V_max_val:.0f} N")

        col_plot, col_info = st.columns([1.38, 0.62])
        with col_plot:
            if HAS_PLOTLY:
                fig_sch = build_schematic_only_figure(
                    L, xA, xB, seg_df, di_mm, res,
                    bA_obj, bB_obj,
                    bool(bA_eval["ok_all"] and ok_mis_A),
                    bool(bB_eval["ok_all"] and ok_mis_B),
                    len(width_warns_A) > 0,
                    len(width_warns_B) > 0,
                    shaft_diags, in_x, out_x,
                )
                st.pyplot(fig_sch)
                plt.close(fig_sch)
                st.plotly_chart(build_plotly_vmt(res, xA, xB), use_container_width=True, config={"displayModeBar": "hover", "displaylogo": False})
            else:
                st.image(png_vmt, use_container_width=True)

        with col_info:
            st.markdown('<div class="sec-title">Σύνοψη Άξονα</div>', unsafe_allow_html=True)
            max_df = pd.DataFrame([
                {"Μέγεθος": "V_max", "Τιμή": f"{V_max_val:.1f} N"},
                {"Μέγεθος": "M_max", "Τιμή": f"{M_max_val:.2f} Nm (x={x_M_max:.1f})"},
                {"Μέγεθος": "T_max", "Τιμή": f"{T_max_val:.2f} Nm"},
                {"Μέγεθος": "Έδρα A / B", "Τιμή": f"Ø{res['d_at_A']:.1f} / Ø{res['d_at_B']:.1f} mm"},
                {"Μέγεθος": "1η Κρίσιμη n_cr", "Τιμή": f"{n_cr_rpm:,.0f} rpm" if np.isfinite(n_cr_rpm) else "∞"},
                {"Μέγεθος": "Μάζα άξονα", "Τιμή": f"{mass_shaft_g:.1f} g"},
                {"Μέγεθος": "Συνολική μάζα", "Τιμή": f"{mass_total_g:.1f} g"},
            ])
            render_html_table(max_df)

            for wmsg in width_warns_A + width_warns_B:
                st.warning(wmsg)

            st.download_button(
                "Λήψη Διαγραμμάτων (PNG)",
                data=png_vmt,
                file_name="shaft_vmt.png",
                mime="image/png",
                use_container_width=True,
            )

# ------------------------------------------------------------------------------
# TAB 2: ΕΛΕΓΧΟΣ ΑΝΤΟΧΗΣ, ΠΑΡΑΜΟΡΦΩΣΕΙΣ & ΚΡΙΣΙΜΗ ΤΑΧΥΤΗΤΑ
# ------------------------------------------------------------------------------
with tab2:
    if res is None:
        st.caption("Συμπλήρωσε τα δεδομένα στο Tab 01.")
    else:
        hdr2_1, hdr2_2 = st.columns([4.2, 0.8])
        hdr2_1.markdown('<div class="sec-title">Έλεγχος Αντοχής Κρίσιμων Σημείων</div>', unsafe_allow_html=True)
        with hdr2_2.popover("Τύποι", use_container_width=True):
            st.markdown("**Von Mises, Κόπωση & Κρίσιμη Ταχύτητα**")
            st.latex(r"\sigma_{eq} = \max\!\left(\sqrt{(\alpha_{kb}\sigma_b)^2 + 3(\alpha_{kt}\tau_t)^2},\;\sqrt{3}(\tau_t+\tau_v)\right)")
            st.latex(r"n_{st} = \frac{R_e}{\sigma_{eq}},\quad n_f = \frac{k_a k_b \cdot 0.5 R_m}{\sqrt{(K_{fb}\sigma_{b,\text{nom}})^2 + 3(\alpha_0 K_{ft}\tau_{t,\text{nom}})^2}}")
            st.latex(r"n_{cr} = \frac{30}{\pi}\sqrt{\frac{\int \frac{M_g^2}{EI}\,dx}{\int m'(x)\,y_g^2\,dx}}\quad (\text{Rayleigh, ασφαλές } n_s < 0.7\,n_{cr})")

        st.markdown(
            f'<div class="meta-strip">'
            f'<span class="pill amber">r_A ({bA_obj["code"]}): {bA_obj["ra_max"]:.1f} mm</span>'
            f'<span class="pill amber">r_B ({bB_obj["code"]}): {bB_obj["ra_max"]:.1f} mm</span>'
            f'<span class="pill neutral">Κόπωση: {"Marin · " + surface_finish.split(" (")[0] if use_marin else "0.5·Rm"}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        def _strength_cell_cls(col, val, row):
            if col == "n_st" and pd.notna(val):
                if val < n_st_target:
                    return "cell-fail"
                if val < n_st_target * 1.15:
                    return "cell-warn"
            if col == "n_f" and pd.notna(val):
                if val < n_f_target:
                    return "cell-fail"
                if val < n_f_target * 1.15:
                    return "cell-warn"
            if col == "Έλεγχος Αντοχής":
                return "cell-pass" if str(val) == "PASS" else "cell-fail"
            return ""

        render_html_table(
            strength_df,
            cell_class_fn=_strength_cell_cls,
            fmt_map={
                "x (mm)": "{:.2f}", "σ_b (MPa)": "{:.1f}", "τ_t (MPa)": "{:.1f}",
                "τ_v (MPa)": "{:.1f}", "σ_eq (MPa)": "{:.1f}", "n_st": "{:.2f}", "n_f": "{:.2f}",
            },
        )

        if not shaft_ok:
            for name, xv, d, d_min_l, nst, nf in shaft_diags:
                st.error(f"**{name} (x = {xv:.1f} mm):** n_st = {nst:.2f}, n_f = {nf:.2f} → απαιτείται **d ≥ {d_min_l:.2f} mm** (τρέχουσα {d:.1f} mm).")

        with st.expander("Συντελεστές Peterson/Shigley, Marin & Προσθήκη Εγκοπής", expanded=False):
            render_html_table(details_df)

            with st.form("add_notch_form", clear_on_submit=True):
                nf1, nf2, nf3, nf4, nf5 = st.columns([1.2, 1.2, 0.8, 0.8, 0.8])
                n_lbl  = nf1.text_input("Εγκοπή", value="Σφηνόδρομος")
                n_type = nf2.selectbox("Τύπος", [t for t in GEOM_TYPES if t != "Λεία άτρακτος"])
                n_x    = nf3.number_input("x (mm)", min_value=0.0, max_value=float(L), value=float(in_x), step=1.0)
                n_r    = nf4.number_input("r / d_h (mm)", min_value=0.05, value=0.3, step=0.1)
                n_D    = nf5.number_input("D (mm)", min_value=0.0, value=0.0, step=1.0)
                if st.form_submit_button("+ Προσθήκη στον έλεγχο"):
                    d_at_n = round(float(np.interp(n_x, res["x"], res["d_x"])), 2)
                    st.session_state["extra_notches"].append({
                        "Διατομή": n_lbl, "x (mm)": round(float(n_x), 2), "Τύπος": n_type,
                        "d (mm)": d_at_n, "D (mm)": float(n_D) if n_D > d_at_n else np.nan,
                        "r (mm)": float(n_r), "Manual α_kb": np.nan, "Manual α_kt": np.nan,
                    })
                    st.rerun()

            if st.session_state["extra_notches"] and st.button("Καθαρισμός έξτρα εγκοπών"):
                st.session_state["extra_notches"] = []
                st.rerun()

        st.divider()
        st.markdown('<div class="sec-title">Παραμορφώσεις, Κλίσεις &amp; 1η Κρίσιμη Ταχύτητα</div>', unsafe_allow_html=True)

        beta_A_mrad = res["beta_A"] * scale_nom * 1000.0
        beta_B_mrad = res["beta_B"] * scale_nom * 1000.0
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("f_max (Ονομ.)", f"{res['f_max']*scale_nom:.4f} mm", f"Όριο {f_all_loose:.3f}")
        d2.metric("Κλίση A (Ονομ.)", f"{rad_to_arcmin(res['beta_A']*scale_nom):.1f}'", f"{beta_A_mrad:.2f} mrad · {'OK' if ok_mis_A else 'FAIL'}")
        d3.metric("Κλίση B (Ονομ.)", f"{rad_to_arcmin(res['beta_B']*scale_nom):.1f}'", f"{beta_B_mrad:.2f} mrad · {'OK' if ok_mis_B else 'FAIL'}")
        d4.metric("Στρέψη φ (Peak)", f"{res['phi_total']:.3f}°", f"{res['phi_per_m']:.2f}°/m")
        ncr_disp = f"{n_cr_rpm:,.0f} rpm" if np.isfinite(n_cr_rpm) else "∞"
        ncr_sub  = f"n_s/n_cr = {n_s/n_cr_rpm*100:.1f}% · {'OK' if ok_crit else 'ΚΙΝΔΥΝΟΣ'}" if np.isfinite(n_cr_rpm) else "OK"
        d5.metric("1η Κρίσιμη n_cr", ncr_disp, ncr_sub)

        if not ok_crit:
            st.error(f"Κίνδυνος συντονισμού: n_s = {n_s:,.0f} rpm ≥ 0.7·n_cr ({0.7*n_cr_rpm:,.0f} rpm). Αύξησε διαμέτρους ή μείωσε το άνοιγμα/πρόβολο.")

        if HAS_PLOTLY:
            st.plotly_chart(build_plotly_deflection(res, xA, xB, scale_nom), use_container_width=True, config={"displayModeBar": "hover", "displaylogo": False})
        else:
            st.image(png_def, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: ΟΡΙΑ ΣΥΣΤΗΜΑΤΟΣ -> ΚΑΤΑΛΟΓΟΣ SKF (MODAL) -> ΕΦΑΡΜΟΓΗ & ΑΝΑΦΟΡΑ
# ------------------------------------------------------------------------------
with tab3:
    if res is None:
        st.caption("Συμπλήρωσε τα δεδομένα στο Tab 01.")
    else:
        hdr3_1, hdr3_2 = st.columns([4.2, 0.8])
        hdr3_1.markdown('<div class="sec-title">1. Όρια &amp; Απαιτήσεις Συστήματος</div>', unsafe_allow_html=True)
        with hdr3_2.popover("Τύποι", use_container_width=True):
            st.markdown("**Έλεγχοι & Ανοχές SKF**")
            st.latex(r"s_0 = \frac{C_0}{P_0} \ge s_{0,\text{target}},\quad L_{10h} = \frac{10^6}{60\,n_s}\left(\frac{C}{P_{\text{nom}}}\right)^3")
            st.caption("Όριο κλίσης: β ≤ 10' (2.91 mrad) · Ώμος: da_min ≤ D ≤ da_max · Ανοχές ISO 286 κατά SKF (περιστρ. άξονας / ακίνητο κέλυφος).")

        ax_c1, ax_c2 = st.columns(2)
        ax_c1.number_input("Αξονικό Fa_A (N)", min_value=0.0, step=10.0, key="Fa_A_in")
        ax_c2.number_input("Αξονικό Fa_B (N)", min_value=0.0, step=10.0, key="Fa_B_in")

        req_A = calc_system_bearing_limits(res["Fr_A"], Fa_A_val, n_s, scale_nom, s0_target, L10h_target)
        req_B = calc_system_bearing_limits(res["Fr_B"], Fa_B_val, n_s, scale_nom, s0_target, L10h_target)

        req_table = pd.DataFrame([
            {
                "Έδρα": "Ρουλεμάν A",
                "Fr Peak (N)": round(res["Fr_A"], 1),
                "P_nom (N)": round(req_A["P_nom_rad"], 1),
                "C0_req ≥ (N)": int(round(req_A["C0_req"])),
                "C_req ≥ (N)": int(round(req_A["C_req"])),
                "n_lim ≥ (rpm)": int(round(n_s)),
                "Έδρα / Ώμος (mm)": f"Ø{res['d_at_A']:.1f} / Ø{res['d_max']:.1f}",
                "Κλίση β": f"{rad_to_arcmin(res['beta_A']*scale_nom):.1f}' (≤10')",
            },
            {
                "Έδρα": "Ρουλεμάν B",
                "Fr Peak (N)": round(res["Fr_B"], 1),
                "P_nom (N)": round(req_B["P_nom_rad"], 1),
                "C0_req ≥ (N)": int(round(req_B["C0_req"])),
                "C_req ≥ (N)": int(round(req_B["C_req"])),
                "n_lim ≥ (rpm)": int(round(n_s)),
                "Έδρα / Ώμος (mm)": f"Ø{res['d_at_B']:.1f} / Ø{res['d_max']:.1f}",
                "Κλίση β": f"{rad_to_arcmin(res['beta_B']*scale_nom):.1f}' (≤10')",
            },
        ])
        render_html_table(req_table)

        st.markdown('<div class="sec-title" style="margin-top:1.1rem;">2. Επιλογή από Κατάλογο SKF</div>', unsafe_allow_html=True)

        colA, colB = st.columns(2)
        for col, slot_key, lbl, b_obj, ev, fit_info, Fr_v, Fa_v, d_seat_v, beta_rad, ok_mis, w_warns, auto_b in [
            (colA, "selected_bA", "Ρουλεμάν A", bA_obj, bA_eval, fitA, res["Fr_A"], Fa_A_val, res["d_at_A"], res["beta_A"] * scale_nom, ok_mis_A, width_warns_A, auto_bA),
            (colB, "selected_bB", "Ρουλεμάν B", bB_obj, bB_eval, fitB, res["Fr_B"], Fa_B_val, res["d_at_B"], res["beta_B"] * scale_nom, ok_mis_B, width_warns_B, auto_bB),
        ]:
            with col:
                with st.container(border=True):
                    status_ok = ev["ok_all"] and ok_mis
                    pill_cls = "pass" if (status_ok and not w_warns) else ("warn" if status_ok else "fail")
                    pill_lbl = "PASS" if (status_ok and not w_warns) else ("PASS · Πλάτος B" if status_ok else "FAIL")
                    st.markdown(
                        f'<div class="sc-top" style="margin-bottom:0.35rem;">'
                        f'  <span style="font-size:1.08rem;font-weight:700;color:#FFFFFF;">{lbl} · {b_obj["code"]}</span>'
                        f'  <span class="pill {pill_cls}">{pill_lbl}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"{b_obj['d']:.0f}×{b_obj['D']:.0f}×{b_obj['B']:.0f} mm · "
                        f"C={ev['C']:.0f} N · C0={ev['C0']:.0f} N · r_a={ev['ra_max']:.1f} mm · {ev['mass']*1000:.1f} g"
                    )
                    st.markdown(
                        f'<div class="meta-strip" style="margin:0.15rem 0 0.55rem 0;">'
                        f'<span class="pill amber">Άξονας ISO: {fit_info["shaft"]} ({fit_info["ra_shaft"]})</span>'
                        f'<span class="pill neutral">Κέλυφος ISO: {fit_info["housing"]} ({fit_info["ra_housing"]})</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("s0", f"{ev['s0']:.2f}", "OK" if ev["ok_s0"] else "FAIL")
                    m2.metric("L10h", f"{ev['L10h']:,.0f}", "OK" if ev["ok_L10h"] else "FAIL")
                    m3.metric("Όριο da", _fmt_da_range(ev), "OK" if ev["ok_shoulder"] else f"D={res['d_max']:.1f}")
                    m4.metric("Κλίση β", f"{rad_to_arcmin(beta_rad):.1f}'", "OK" if ok_mis else "FAIL")

                    if not ev["ok_all"]:
                        st.error(ev["reasons"])
                    if not ok_mis:
                        st.error(f"Κλίση {rad_to_arcmin(beta_rad):.1f}' > 10' (όριο SKF).")
                    for ww in w_warns:
                        st.warning(ww)

                    bc1, bc2 = st.columns([1.6, 1.0])
                    if bc1.button(f"Κατάλογος SKF ({lbl})", key=f"open_cat_{slot_key}", type="primary", use_container_width=True):
                        open_skf_catalog_dialog(
                            slot_key=slot_key,
                            slot_label=lbl,
                            bearings_list=ALL_BEARINGS,
                            Fr_peak=Fr_v,
                            Fa_peak=Fa_v,
                            n_s=n_s,
                            scale_nom=scale_nom,
                            s0_target=s0_target,
                            L10h_target=L10h_target,
                            d_shoulder=res["d_max"],
                            d_seat_cur=d_seat_v,
                            current_code=b_obj["code"],
                        )
                    if auto_b and bc2.button(f"#1 · {auto_b['code']}", key=f"auto_pick_{slot_key}", use_container_width=True):
                        st.session_state[slot_key] = auto_b["code"]
                        st.rerun()

        st.markdown("")
        if st.button("Εφαρμογή Επιλεγμένων Ρουλεμάν στην Άτρακτο & Επαναϋπολογισμός", use_container_width=True):
            st.session_state["before_snapshot"] = {
                "n_st": min_n_st, "n_f": min_n_f, "f_max": res["f_max"],
                "mass_g": mass_total_g,
                "bA": bA_obj["code"], "bB": bB_obj["code"],
                "prev_seg_ds": list(seg_ds_cur),
                "prev_bA": st.session_state["selected_bA"],
                "prev_bB": st.session_state["selected_bB"],
            }
            max_da_min = max(bA_obj["da_min"], bB_obj["da_min"])
            da_max_caps = [x for x in (bA_obj.get("da_max"), bB_obj.get("da_max")) if x is not None and pd.notna(x)]
            min_da_max = min(da_max_caps) if da_max_caps else float("inf")
            req_shoulder = float(math.ceil(max_da_min))
            if req_shoulder > min_da_max:
                req_shoulder = round(min(max_da_min + 0.3, min_da_max), 1)

            new_ds = list(seg_ds_cur)
            for idx_r, srow in seg_df.iterrows():
                x0, x1, sd = float(srow["Από x (mm)"]), float(srow["Έως x (mm)"]), float(srow["d (mm)"])
                has_A, has_B = (x0 <= xA <= x1), (x0 <= xB <= x1)
                if has_A and not has_B:
                    new_ds[idx_r] = float(bA_obj["d"])
                elif has_B and not has_A:
                    new_ds[idx_r] = float(bB_obj["d"])
                elif has_A and has_B:
                    new_ds[idx_r] = float(max(bA_obj["d"], bB_obj["d"]))
                else:
                    new_ds[idx_r] = float(max(sd, req_shoulder))

            for k_sv, v_sv in {
                "drive_mode": drive_mode,
                "proj_L": L, "proj_xA": xA, "proj_xB": xB,
                "proj_kT": kT_mNm, "proj_Inom": I_nom, "proj_Imax": I_max,
                "proj_nmot": n_mot, "proj_zmot": z_mot, "proj_Ks": K_s,
                "gen_input_type": gen_input_type, "gen_P_kW": gen_P_kW,
                "gen_T_nom": gen_T_nom, "gen_ns": gen_ns, "gen_Kpeak": gen_Kpeak,
                "n_segs": n_segs, "seg_ends": seg_ends_cur, "seg_ds": new_ds,
                "in_name": in_name, "in_type": in_type, "in_x": in_x, "in_z": in_z,
                "in_dim_mode": in_dim_mode, "in_dim_val": in_dim_val, "in_theta": in_theta,
                "out_name": out_name, "out_type": out_type, "out_x": out_x, "out_z": out_z,
                "out_dim_mode": out_dim_mode, "out_dim_val": out_dim_val, "out_theta": out_theta,
            }.items():
                st.session_state[k_sv] = v_sv

            st.session_state["editor_ver"] += 1
            st.rerun()

        st.divider()
        st.markdown('<div class="sec-title">3. Αναφορά &amp; Σύγκριση Σεναρίων</div>', unsafe_allow_html=True)

        report_html = generate_html_report(
            mat_choice, mat_props, Re, Rm, E_mod, G_mod,
            use_marin, surface_finish, use_kf,
            drive_summary, L, xA, xB, shaft_type, di_mm,
            seg_df, loads_df, strength_df, details_df,
            res, scale_nom, n_s, n_cr_rpm, ok_crit,
            bA_eval, bB_eval, fitA, fitB,
            ok_mis_A, ok_mis_B, shaft_ok, defl_ok, bearings_ok,
            mass_shaft_g, mass_total_g, png_vmt, png_def,
        )
        rep_c1, rep_c2, rep_c3 = st.columns([1.6, 1.4, 0.8])
        rep_c1.download_button(
            "Εξαγωγή Αναφοράς (HTML → PDF)",
            data=report_html.encode("utf-8"),
            file_name="shaft_technical_report.html",
            mime="text/html",
            use_container_width=True,
        )
        scen_name = rep_c2.text_input("Σενάριο", value=f"{bA_eval['code']} / {bB_eval['code']} · {mat_choice.split(' (')[0]}", label_visibility="collapsed")
        if rep_c3.button("Αποθήκευση", use_container_width=True):
            overall_ok = bool(shaft_ok) and bool(bearings_ok) and bool(defl_ok)
            st.session_state["saved_scenarios"].append({
                "Σενάριο": scen_name, "Υλικό": mat_choice.split(" (")[0],
                "min n_st": round(min_n_st, 2), "min n_f": round(min_n_f, 2),
                "f_max (mm)": round(res["f_max"], 4),
                "Ρουλεμάν A": bA_eval["code"], "s0_A": round(bA_eval["s0"], 2),
                "Ρουλεμάν B": bB_eval["code"], "s0_B": round(bB_eval["s0"], 2),
                "Μάζα (g)": round(mass_total_g, 1),
                "Αποτέλεσμα": "PASS" if overall_ok else "FAIL",
            })
            st.toast(f"Αποθηκεύτηκε: {scen_name}")

        if st.session_state["saved_scenarios"]:
            comp_df = pd.DataFrame(st.session_state["saved_scenarios"])
            render_html_table(
                comp_df,
                cell_class_fn=lambda col, val, r: ("cell-pass" if str(val) == "PASS" else "cell-fail") if col == "Αποτέλεσμα" else "",
            )
            cc1, cc2 = st.columns([1.5, 0.5])
            cc1.download_button(
                "Εξαγωγή Σεναρίων (CSV)",
                data=comp_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="shaft_scenarios.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if cc2.button("Καθαρισμός", use_container_width=True):
                st.session_state["saved_scenarios"] = []
                st.rerun()

# ==============================================================================
# ΚΟΡΥΦΑΙΑ STATUS STRIP (ΠΛΗΡΩΣ ΦΩΤΙΣΜΕΝΑ ΣΥΝΝΕΦΑΚΙΑ) & UNDO BANNER
# ==============================================================================
with summary_bar:
    s1, s2, s3, s4 = st.columns(4)
    if shaft_ok is None:
        s1.markdown(render_status_card("Αντοχή Ατράκτου", "idle", "ΑΝΑΜΟΝΗ", "—", "Συμπλήρωσε Tab 01"), unsafe_allow_html=True)
    elif shaft_ok:
        s1.markdown(render_status_card("Αντοχή Ατράκτου", "pass", "PASS", f"n_st {min_n_st:.2f}", f"n_f {min_n_f:.2f} · Στόχος ≥ {n_st_target:.1f}"), unsafe_allow_html=True)
    else:
        worst = shaft_diags[0]
        s1.markdown(render_status_card("Αντοχή Ατράκτου", "fail", "FAIL", f"n_st {min_n_st:.2f}", f"x={worst[1]:.0f} mm · d ≥ {worst[3]:.1f} mm"), unsafe_allow_html=True)

    if defl_ok is None:
        s2.markdown(render_status_card("Παραμορφώσεις & n_cr", "idle", "ΑΝΑΜΟΝΗ", "—", "Βέλος, κλίσεις & συντονισμός"), unsafe_allow_html=True)
    else:
        bmax_arc = max(rad_to_arcmin(res["beta_A"] * scale_nom), rad_to_arcmin(res["beta_B"] * scale_nom))
        st_d = "pass" if defl_ok else ("fail" if not ok_crit else "warn")
        lbl_d = "OK" if defl_ok else ("ΣΥΝΤΟΝΙΣΜΟΣ" if not ok_crit else "ΟΡΙΟ")
        s2.markdown(render_status_card("Παραμορφώσεις & n_cr", st_d, lbl_d, f"f {res['f_max']*scale_nom:.3f} mm", f"β {bmax_arc:.1f}' · n_cr {n_cr_rpm/1000:.0f}k rpm"), unsafe_allow_html=True)

    if bearings_ok is None:
        s3.markdown(render_status_card("Ρουλεμάν SKF", "idle", "ΑΝΑΜΟΝΗ", "—", "Επιλογή A & B"), unsafe_allow_html=True)
    else:
        has_w_warn = bool(width_warns_A or width_warns_B)
        if bearings_ok and not has_w_warn:
            b_st, b_lbl = "pass", "PASS"
        elif bearings_ok:
            b_st, b_lbl = "warn", "ΠΛΑΤΟΣ B"
        else:
            b_st, b_lbl = "fail", "FAIL"
        s3.markdown(render_status_card("Ρουλεμάν SKF", b_st, b_lbl, f"{bA_eval['code']} · {bB_eval['code']}", f"s0 {bA_eval['s0']:.2f} / {bB_eval['s0']:.2f}"), unsafe_allow_html=True)

    if res is None:
        s4.markdown(render_status_card("Συνολική Μάζα", "idle", "—", "—", "Άτρακτος + ρουλεμάν"), unsafe_allow_html=True)
    else:
        s4.markdown(render_status_card("Συνολική Μάζα", "amber", "ΜΑΖΑ", f"{mass_total_g:.1f} g", f"Άξονας {mass_shaft_g:.1f} g + SKF {(mass_total_g - mass_shaft_g):.1f} g"), unsafe_allow_html=True)

with recheck_banner:
    snap = st.session_state.get("before_snapshot")
    if snap and res is not None:
        ub1, ub2 = st.columns([4.4, 0.8])
        ub1.markdown(
            f'<div class="undo-bar">'
            f'<b>Εφαρμογή {snap["bA"]} &amp; {snap["bB"]}:</b> '
            f'n_st <code>{snap["n_st"]:.2f}</code> → <b><code>{min_n_st:.2f}</code></b> · '
            f'n_f <code>{snap["n_f"]:.2f}</code> → <b><code>{min_n_f:.2f}</code></b> · '
            f'f_max <code>{snap["f_max"]:.4f}</code> → <b><code>{res["f_max"]:.4f} mm</code></b> · '
            f'Μάζα <code>{snap["mass_g"]:.1f}</code> → <b><code>{mass_total_g:.1f} g</code></b>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if ub2.button("↩ Αναίρεση", use_container_width=True):
            st.session_state["seg_ds"] = list(snap["prev_seg_ds"])
            st.session_state["selected_bA"] = snap["prev_bA"]
            st.session_state["selected_bB"] = snap["prev_bB"]
            st.session_state["before_snapshot"] = None
            st.session_state["editor_ver"] += 1
            st.rerun()