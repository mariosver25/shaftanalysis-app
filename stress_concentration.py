import math
import numpy as np
import pandas as pd

GEOM_TYPES = [
    "Λεία άτρακτος",
    "Ώμος με λαιμό",
    "Αυλάκωση (Groove)",
    "Σφηνόδρομος",
    "Εγκάρσια οπή",
    "Manual",
]

# Shigley Fig. A-15-8 (Στρέψη σε ώμο με λαιμό): K_ts = A * (r/d)^b
_SHIGLEY_TORSION_TABLE = [
    (1.09, 0.90337, -0.12692),
    (1.20, 0.83425, -0.21649),
    (1.33, 0.84897, -0.23161),
    (2.00, 0.86331, -0.23865),
]


def _calc_akt_shigley_a15_8(D: float, d: float, r: float) -> float:
    """Υπολογίζει το α_kt στρέψης σε ώμο από Shigley Fig. A-15-8 με παρεμβολή στο D/d."""
    Dd = D / d
    rd_c = max(0.002, min(0.5, r / d))
    dd_vals = [row[0] for row in _SHIGLEY_TORSION_TABLE]
    kt_vals = [row[1] * (rd_c ** row[2]) for row in _SHIGLEY_TORSION_TABLE]

    if Dd <= dd_vals[0]:
        frac = max(0.0, (Dd - 1.0) / (dd_vals[0] - 1.0))
        akt = 1.0 + frac * (kt_vals[0] - 1.0)
    elif Dd >= dd_vals[-1]:
        akt = kt_vals[-1]
    else:
        akt = float(np.interp(Dd, dd_vals, kt_vals))
    return max(1.0, akt)


def calc_stress_concentration(
    geom_type: str,
    d: float,
    D: float = np.nan,
    r: float = np.nan,
    man_kb: float = np.nan,
    man_kt: float = np.nan,
) -> tuple:
    """
    Υπολογίζει τους θεωρητικούς συντελεστές συγκέντρωσης τάσεων:
      - α_kb (K_t κάμψης)
      - α_kt (K_ts στρέψης)
    Επιστρέφει: (akb, akt, source_note, warning_msg)
    """
    if geom_type == "Λεία άτρακτος":
        return 1.0, 1.0, "Λεία διατομή", None

    if geom_type == "Manual":
        kb = float(man_kb) if pd.notna(man_kb) and float(man_kb) >= 1.0 else 1.0
        kt = float(man_kt) if pd.notna(man_kt) and float(man_kt) >= 1.0 else 1.0
        return round(kb, 3), round(kt, 3), "Manual Override", None

    if d is None or pd.isna(d) or d <= 0:
        return 1.0, 1.0, "Μη έγκυρο d", "Η διάμετρος d πρέπει να είναι > 0."

    # 1. ΣΦΗΝΟΔΡΟΜΟΣ (Peterson Ch. 5, Charts 5.1 & 5.2)
    if geom_type == "Σφηνόδρομος":
        if pd.notna(r) and float(r) > 0:
            rd = float(r) / float(d)
            rd_clamped = max(0.005, min(0.07, rd))
            akb = 1.48 + 0.145 * (rd_clamped ** -0.45)
            akt = 1.75 + 0.220 * (rd_clamped ** -0.42)
            warn = None if 0.005 <= rd <= 0.07 else f"r/d = {rd:.4f} εκτός εύρους Chart 5.1–5.2 (0.005–0.07)."
            return round(max(1.0, akb), 3), round(max(1.0, akt), 3), "Peterson Ch. 5 (r/d)", warn
        return 2.14, 3.00, "Peterson Ch. 5 (τυπικό r/d≈0.02)", None

    # 2. ΕΓΚΑΡΣΙΑ ΟΠΗ (Peterson Ch. 4, Charts 4.87 & 4.99)
    if geom_type == "Εγκάρσια οπή":
        if pd.isna(r) or float(r) <= 0 or float(r) >= float(d):
            return 1.0, 1.0, "Ελλιπής d_οπής", "Βάλε τη διάμετρο της εγκάρσιας οπής (0 < d_h < d) στη στήλη r (mm)."
        a_d = float(r) / float(d)
        akb = max(1.6, min(3.0, 2.98 - 3.65 * a_d + 3.20 * (a_d**2)))
        akt = max(1.3, min(2.2, 2.00 - 1.55 * a_d + 1.10 * (a_d**2)))
        warn = None if a_d <= 0.30 else f"d_h/d = {a_d:.2f} > 0.30 (εκτός τυπικού εύρους Charts 4.87/4.99)."
        return round(akb, 3), round(akt, 3), "Peterson Ch. 4.87 & 4.99", warn

    # 3. ΩΜΟΣ ΜΕ ΛΑΙΜΟ & ΑΥΛΑΚΩΣΗ (απαιτούν D > d και r > 0)
    if pd.isna(D) or pd.isna(r) or float(D) <= float(d) or float(r) <= 0:
        return 1.0, 1.0, "Ελλιπή D ή r", "Συμπλήρωσε D > d και r > 0 για αυτόματο υπολογισμό."

    D = float(D)
    d = float(d)
    r = float(r)
    t = (D - d) / 2.0
    x = t / r
    s = math.sqrt(x)
    u = 2.0 * t / D
    warn = None

    if geom_type == "Ώμος με λαιμό":
        # Κάμψη: Peterson Chart 3.10 / Shigley Fig. A-15-9 (0.1 <= t/r <= 20)
        if x <= 2.0:
            C1 = 0.947 + 1.206 * s - 0.131 * x
            C2 = 0.022 - 3.405 * s + 0.915 * x
            C3 = 0.869 + 1.777 * s - 0.555 * x
            C4 = -0.810 + 0.422 * s - 0.260 * x
        else:
            C1 = 1.232 + 0.832 * s - 0.008 * x
            C2 = -3.813 + 0.968 * s - 0.260 * x
            C3 = 7.423 - 4.868 * s + 0.869 * x
            C4 = -3.839 + 3.070 * s - 0.600 * x
        akb = max(1.0, C1 + C2 * u + C3 * (u**2) + C4 * (u**3))

        # Στρέψη: Shigley Fig. A-15-8 (σταθερό και για t/r > 4)
        akt = _calc_akt_shigley_a15_8(D, d, r)

        if x > 20.0:
            warn = f"t/r = {x:.2f} > 20 (εκτός εύρους Chart 3.10)."
        return round(akb, 3), round(akt, 3), "Peterson 3.10 / Shigley A-15-8", warn

    if geom_type == "Αυλάκωση (Groove)":
        ar = (d / 2.0) / r
        Kte_b = 1.0 + 2.0 * s
        Kth_b = 1.0 + 0.75 * (math.sqrt(ar) / (1.0 + 0.35 * math.sqrt(ar))) * 1.4
        akb = 1.0 + ((Kte_b - 1.0) * (Kth_b - 1.0)) / math.hypot(Kte_b - 1.0, Kth_b - 1.0)

        Kte_t = 1.0 + 1.0 * s
        Kth_t = 1.0 + (3.0 * (1.0 + math.sqrt(ar + 1.0)) ** 2) / (4.0 * (1.0 + 2.0 * math.sqrt(ar + 1.0))) * 0.5
        akt = 1.0 + ((Kte_t - 1.0) * (Kth_t - 1.0)) / math.hypot(Kte_t - 1.0, Kth_t - 1.0)

        return round(max(1.0, akb), 3), round(max(1.0, akt), 3), "Peterson Ch. 2 (Neuber)", None

    return 1.0, 1.0, "-", None


def peterson_notch_sensitivity(Rm_mpa: float, r_mm: float) -> float:
    """Ευαισθησία εγκοπής q (Peterson Eq. 1.55, σελ. 40): q = 1 / (1 + a / r)."""
    if r_mm is None or pd.isna(r_mm) or float(r_mm) <= 0:
        return 1.0
    rm_ksi = float(Rm_mpa) / 6.89476
    ksi_pts = np.array([50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 250.0])
    a_in_pts = np.array([0.015, 0.010, 0.007, 0.005, 0.0035, 0.0020, 0.0013])
    a_mm = float(np.interp(rm_ksi, ksi_pts, a_in_pts)) * 25.4
    return 1.0 / (1.0 + a_mm / float(r_mm))


def effective_fatigue_factors(akb: float, akt: float, Rm_mpa: float, r_mm: float, use_kf: bool) -> tuple:
    """Επιστρέφει (kf_b, kf_t, q). Αν use_kf=False επιστρέφει τους συντηρητικούς (akb, akt, 1.0)."""
    if not use_kf or r_mm is None or pd.isna(r_mm) or float(r_mm) <= 0:
        return akb, akt, 1.0
    q = peterson_notch_sensitivity(Rm_mpa, float(r_mm))
    kf_b = 1.0 + q * (akb - 1.0)
    kf_t = 1.0 + q * (akt - 1.0)
    return round(kf_b, 3), round(kf_t, 3), round(q, 3)