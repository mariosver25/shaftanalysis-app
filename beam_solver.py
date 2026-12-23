import numpy as np
import pandas as pd


def cumtrapz_np(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Αριθμητική ολοκλήρωση με τον κανόνα του τραπεζίου."""
    dx = np.diff(x)
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * dx)
    return out


def get_diameter_profile(x: np.ndarray, seg_df: pd.DataFrame) -> np.ndarray:
    """Επιστρέφει το προφίλ εξωτερικής διαμέτρου d(x) σε [mm] κατά μήκος της ατράκτου."""
    if seg_df is None or seg_df.empty:
        return np.full_like(x, 10.0)
    clean = seg_df.dropna(subset=["Από x (mm)", "Έως x (mm)", "d (mm)"])
    if clean.empty:
        return np.full_like(x, 10.0)

    fallback_d = max(1.0, float(clean["d (mm)"].min()))
    d_x = np.full_like(x, fallback_d)
    for _, row in clean.iterrows():
        x0 = float(row["Από x (mm)"])
        x1 = float(row["Έως x (mm)"])
        d_val = max(1.0, float(row["d (mm)"]))
        d_x[(x >= x0) & (x <= x1)] = d_val
    return d_x


def detect_shoulders(seg_df: pd.DataFrame) -> list:
    """
    Εντοπίζει αυτόματα όλους τους ώμους (αλλαγές διαμέτρου) από τον πίνακα βαθμίδων.
    Επιστρέφει λίστα με λεξικά έτοιμα για τον πίνακα κρίσιμων διατομών.
    """
    if seg_df is None or seg_df.empty:
        return []
    clean = seg_df.dropna(subset=["Από x (mm)", "Έως x (mm)", "d (mm)"]).copy()
    if len(clean) < 2:
        return []

    clean = clean.sort_values("Από x (mm)").reset_index(drop=True)
    shoulders = []
    idx_count = 1
    for i in range(len(clean) - 1):
        d1 = float(clean.loc[i, "d (mm)"])
        d2 = float(clean.loc[i + 1, "d (mm)"])
        x_trans = float(clean.loc[i, "Έως x (mm)"])
        if not np.isclose(d1, d2, atol=1e-3):
            shoulders.append({
                "Διατομή": f"Ώμος {idx_count}",
                "x (mm)": round(x_trans, 2),
                "Τύπος": "Ώμος με λαιμό",
                "d (mm)": min(d1, d2),
                "D (mm)": max(d1, d2),
                "r (mm)": 0.5,
                "Manual α_kb": np.nan,
                "Manual α_kt": np.nan,
            })
            idx_count += 1
    return shoulders


def solve_beam(
    L: float,
    xA: float,
    xB: float,
    loads_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    E_val: float,
    G_val: float,
    di_mm: float = 0.0,
) -> dict | None:
    """
    Επιλύει την άτρακτο (αντιδράσεις, V, M, T, βέλος κάμψης, κλίσεις, γωνία στρέψης).
    Υποστηρίζει συμπαγή (di_mm = 0) και κοίλη (di_mm > 0) άτρακτο.
    """
    if loads_df is None or loads_df.empty:
        return None
    df_clean = loads_df.dropna(subset=["x (mm)", "Fy (N)", "Fz (N)", "ΔT (Nm)"])
    if df_clean.empty:
        return None

    xs = df_clean["x (mm)"].to_numpy(dtype=float)
    Fys = df_clean["Fy (N)"].to_numpy(dtype=float)
    Fzs = df_clean["Fz (N)"].to_numpy(dtype=float)
    dTs = df_clean["ΔT (Nm)"].to_numpy(dtype=float)

    # Αντιδράσεις εδράνων A και B
    R_By = float(np.sum(Fys * (xs - xA)) / (xB - xA))
    R_Ay = float(np.sum(Fys) - R_By)
    R_Bz = float(np.sum(Fzs * (xs - xA)) / (xB - xA))
    R_Az = float(np.sum(Fzs) - R_Bz)

    # Διαγράμματα κατά μήκος της ατράκτου
    x = np.linspace(0.0, L, 1000)
    Vy = R_Ay * (x >= xA) + R_By * (x >= xB)
    Vz = R_Az * (x >= xA) + R_Bz * (x >= xB)
    My_Nmm = R_Ay * np.maximum(0.0, x - xA) + R_By * np.maximum(0.0, x - xB)
    Mz_Nmm = R_Az * np.maximum(0.0, x - xA) + R_Bz * np.maximum(0.0, x - xB)
    T_Nm = np.zeros_like(x)

    for xi, Fyi, Fzi, dTi in zip(xs, Fys, Fzs, dTs):
        Vy -= Fyi * (x >= xi)
        Vz -= Fzi * (x >= xi)
        My_Nmm -= Fyi * np.maximum(0.0, x - xi)
        Mz_Nmm -= Fzi * np.maximum(0.0, x - xi)
        T_Nm += dTi * (x >= xi)

    # Προφίλ διαμέτρου & ροπές αδράνειας (συμπαγής ή κοίλη)
    d_x = get_diameter_profile(x, seg_df)
    di_eff = np.minimum(np.full_like(d_x, max(0.0, di_mm)), d_x - 0.5)
    I_b = (np.pi / 64.0) * (d_x**4 - di_eff**4)  # mm^4
    I_t = (np.pi / 32.0) * (d_x**4 - di_eff**4)  # mm^4

    # Αριθμητική διπλή ολοκλήρωση για βέλος κάμψης με y(xA) = y(xB) = 0
    ky = My_Nmm / (E_val * I_b)
    kz = Mz_Nmm / (E_val * I_b)

    th_y0 = cumtrapz_np(ky, x)
    v_y0 = cumtrapz_np(th_y0, x)
    C1_y = -(np.interp(xB, x, v_y0) - np.interp(xA, x, v_y0)) / (xB - xA)
    C2_y = -np.interp(xA, x, v_y0) - C1_y * xA
    v_y = v_y0 + C1_y * x + C2_y
    th_y = th_y0 + C1_y

    th_z0 = cumtrapz_np(kz, x)
    v_z0 = cumtrapz_np(th_z0, x)
    C1_z = -(np.interp(xB, x, v_z0) - np.interp(xA, x, v_z0)) / (xB - xA)
    C2_z = -np.interp(xA, x, v_z0) - C1_z * xA
    v_z = v_z0 + C1_z * x + C2_z
    th_z = th_z0 + C1_z

    f_res = np.sqrt(v_y**2 + v_z**2)
    beta_A = float(np.hypot(np.interp(xA, x, th_y), np.interp(xA, x, th_z)))
    beta_B = float(np.hypot(np.interp(xB, x, th_y), np.interp(xB, x, th_z)))

    # Γωνία στρέψης φ(x) σε μοίρες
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
        "d_at_A": float(np.interp(xA, x, d_x)),
        "d_at_B": float(np.interp(xB, x, d_x)),
        "d_max": float(np.max(d_x)),
        "f_res": f_res,
        "f_max": float(np.max(f_res)),
        "x_f_max": float(x[np.argmax(f_res)]),
        "beta_A": beta_A, "beta_B": beta_B,
        "phi_deg": phi_deg, "phi_total": phi_total,
        "phi_per_m": phi_per_m, "L_twisted": L_twisted,
        "xs": xs, "Fys": Fys, "Fzs": Fzs, "dTs": dTs,
        "load_names": df_clean["Στοιχείο"].fillna("Φορτίο").astype(str).tolist(),
    }


def eval_internal_at_x(x_val: float, xA: float, xB: float, res: dict) -> tuple:
    """
    Επιστρέφει (V_res [N], M_res [Nmm], T [Nmm]) στη θέση x_val,
    ελέγχοντας και αριστερά/δεξιά (x ± ε) για τυχόν άλματα.
    """
    eps = 1e-5
    vals = []
    for xv in (x_val - eps, x_val + eps):
        Vy = res["R_Ay"] * (xv >= xA) + res["R_By"] * (xv >= xB)
        Vz = res["R_Az"] * (xv >= xA) + res["R_Bz"] * (xv >= xB)
        My = res["R_Ay"] * max(0.0, xv - xA) + res["R_By"] * max(0.0, xv - xB)
        Mz = res["R_Az"] * max(0.0, xv - xA) + res["R_Bz"] * max(0.0, xv - xB)
        T = 0.0
        for xi, Fyi, Fzi, dTi in zip(res["xs"], res["Fys"], res["Fzs"], res["dTs"]):
            Vy -= Fyi * (xv >= xi)
            Vz -= Fzi * (xv >= xi)
            My -= Fyi * max(0.0, xv - xi)
            Mz -= Fzi * max(0.0, xv - xi)
            T += dTi * (xv >= xi)
        vals.append((float(np.hypot(Vy, Vz)), float(np.hypot(My, Mz)), float(abs(T) * 1000.0)))

    return (
        max(vals[0][0], vals[1][0]),
        max(vals[0][1], vals[1][1]),
        max(vals[0][2], vals[1][2]),
    )