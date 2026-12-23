import numpy as np
import pandas as pd

# SKF Table 9 (p. 257) — Calculation factors for single row deep groove ball bearings (Normal clearance)
_SKF_F0_FA_C0 = np.array([0.172, 0.345, 0.689, 1.03, 1.38, 2.07, 3.45, 5.17, 6.89])
_SKF_E_VALS   = np.array([0.19,  0.22,  0.26,  0.28, 0.30, 0.34, 0.38, 0.42, 0.44])
_SKF_Y_VALS   = np.array([2.30,  1.99,  1.71,  1.55, 1.45, 1.31, 1.15, 1.04, 1.00])
_SKF_X_VAL    = 0.56


def calc_equivalent_loads(Fr: float, Fa: float, C0: float, f0: float = 13.0) -> tuple:
    """Υπολογίζει τα ισοδύναμα φορτία (P [N], P0 [N]) κατά SKF (σελ. 254 & Πίνακας 9 σελ. 257)."""
    Fr = abs(float(Fr))
    Fa = abs(float(Fa))

    P0 = max(Fr, 0.6 * Fr + 0.5 * Fa)

    if Fa <= 1e-9 or C0 <= 0:
        P = Fr
    elif Fr <= 1e-9:
        ratio = (f0 * Fa) / C0
        Y = float(np.interp(ratio, _SKF_F0_FA_C0, _SKF_Y_VALS))
        P = Y * Fa
    else:
        ratio = (f0 * Fa) / C0
        e = float(np.interp(ratio, _SKF_F0_FA_C0, _SKF_E_VALS))
        if (Fa / Fr) <= e:
            P = Fr
        else:
            Y = float(np.interp(ratio, _SKF_F0_FA_C0, _SKF_Y_VALS))
            P = _SKF_X_VAL * Fr + Y * Fa

    return float(P), float(P0)


def evaluate_bearing(
    bearing: dict,
    Fr_peak: float,
    n_s: float,
    scale_nom: float,
    s0_target: float,
    L10h_target: float,
    Fa_peak: float = 0.0,
    d_shoulder: float | None = None,
    r_fillet: float | None = None,
) -> dict:
    """
    Ελέγχει ένα συγκεκριμένο ρουλεμάν ως προς:
      - Στατική ασφάλεια s0 >= s0_target (στο μέγιστο/peak φορτίο)
      - Διάρκεια ζωής L10h >= L10h_target (στο ονομαστικό φορτίο)
      - Όριο στροφών n_s <= n_lim
      - Διάμετρο ώμου: da_min <= d_shoulder <= da_max (όπου da_max υπάρχει για στεγανά/κλειστά)
      - Μέγιστη ακτίνα λαιμού r_fillet <= ra_max (αν δοθεί)
    """
    C = float(bearing["C"])
    C0 = float(bearing["C0"])
    n_lim = float(bearing["n_lim"])
    da_min = float(bearing["da_min"])
    raw_da_max = bearing.get("da_max")
    da_max = float(raw_da_max) if (raw_da_max is not None and pd.notna(raw_da_max)) else None
    ra_max = float(bearing.get("ra_max", 0.6))
    f0 = float(bearing.get("f0", 13.0))

    P_peak, P0 = calc_equivalent_loads(Fr_peak, Fa_peak, C0, f0)
    P_nom = P_peak * float(scale_nom)

    s0 = (C0 / P0) if P0 > 1e-9 else float("inf")
    if P_nom > 1e-9 and n_s > 0:
        L10 = (C / P_nom) ** 3
        L10h = (1e6 / (60.0 * n_s)) * L10
    else:
        L10 = float("inf")
        L10h = float("inf")

    C0_req = s0_target * P0
    C_req = P_nom * ((L10h_target * 60.0 * n_s / 1e6) ** (1.0 / 3.0)) if P_nom > 1e-9 else 0.0

    ok_s0 = s0 >= s0_target
    ok_L10h = L10h >= L10h_target
    ok_speed = n_s <= n_lim
    ok_shoulder_min = True if (d_shoulder is None or d_shoulder <= 0) else (d_shoulder >= da_min)
    ok_shoulder_max = True if (d_shoulder is None or d_shoulder <= 0 or da_max is None) else (d_shoulder <= da_max)
    ok_shoulder = ok_shoulder_min and ok_shoulder_max
    ok_fillet = True if (r_fillet is None or r_fillet <= 0) else (r_fillet <= ra_max)

    reasons = []
    if not ok_s0:
        reasons.append(f"s0={s0:.2f}<{s0_target:.1f} (απαιτείται C0≥{C0_req:.0f} N)")
    if not ok_L10h:
        reasons.append(f"L10h={L10h:,.0f}h<{L10h_target:,.0f}h (απαιτείται C≥{C_req:.0f} N)")
    if not ok_speed:
        reasons.append(f"n_s={n_s:.0f}>{n_lim:.0f} rpm")
    if not ok_shoulder_min:
        reasons.append(f"Ώμος {d_shoulder:.1f}<da_min={da_min:.1f} mm")
    if not ok_shoulder_max:
        reasons.append(f"Ώμος {d_shoulder:.1f}>da_max={da_max:.1f} mm (βρίσκει στη στεγανοποίηση/καπάκι)")
    if not ok_fillet:
        reasons.append(f"Λαιμός r={r_fillet:.2f}>ra_max={ra_max:.2f} mm")

    ok_all = ok_s0 and ok_L10h and ok_speed and ok_shoulder and ok_fillet

    return {
        "code": bearing["code"],
        "series": bearing.get("series", "-"),
        "seal": bearing.get("seal", "-"),
        "d": float(bearing["d"]),
        "D": float(bearing["D"]),
        "B": float(bearing["B"]),
        "C": C,
        "C0": C0,
        "n_lim": n_lim,
        "mass": float(bearing.get("mass", 0.0)),
        "da_min": da_min,
        "da_max": da_max,
        "Da_max": float(bearing.get("Da_max", bearing["D"])),
        "ra_max": ra_max,
        "P0": P0,
        "P_nom": P_nom,
        "s0": s0,
        "L10": L10,
        "L10h": L10h,
        "C0_req": C0_req,
        "C_req": C_req,
        "ok_s0": ok_s0,
        "ok_L10h": ok_L10h,
        "ok_speed": ok_speed,
        "ok_shoulder_min": ok_shoulder_min,
        "ok_shoulder_max": ok_shoulder_max,
        "ok_shoulder": ok_shoulder,
        "ok_fillet": ok_fillet,
        "ok_all": ok_all,
        "status": "✅ PASS" if ok_all else "❌ FAIL",
        "reasons": "; ".join(reasons) if reasons else "OK",
    }


def recommend_bearings(
    bearings_list: list,
    d_min_shaft: float,
    Fr_peak: float,
    n_s: float,
    scale_nom: float,
    s0_target: float,
    L10h_target: float,
    Fa_peak: float = 0.0,
    seal_filter: list | None = None,
    series_filter: list | None = None,
    exact_d: float | None = None,
    d_max_limit: float | None = None,
    only_passing: bool = False,
) -> pd.DataFrame:
    """Φιλτράρει και αξιολογεί τον κατάλογο ρουλεμάν (πρώτα PASS, μικρότερο d → D → μάζα)."""
    results = []
    for b in bearings_list:
        bd = float(b["d"])
        if exact_d is not None:
            if not np.isclose(bd, float(exact_d), atol=1e-3):
                continue
        else:
            if bd < float(d_min_shaft) - 1e-6:
                continue
            if d_max_limit is not None and bd > float(d_max_limit) + 1e-6:
                continue

        if seal_filter and b.get("seal") not in seal_filter:
            continue
        if series_filter and b.get("series") not in series_filter:
            continue

        ev = evaluate_bearing(
            bearing=b,
            Fr_peak=Fr_peak,
            n_s=n_s,
            scale_nom=scale_nom,
            s0_target=s0_target,
            L10h_target=L10h_target,
            Fa_peak=Fa_peak,
            d_shoulder=None,
            r_fillet=None,
        )
        if only_passing and not ev["ok_all"]:
            continue
        results.append(ev)

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df.sort_values(
        by=["ok_all", "d", "D", "mass"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    return df


def pick_best_bearing(
    bearings_list: list,
    d_min_shaft: float,
    Fr_peak: float,
    n_s: float,
    scale_nom: float,
    s0_target: float,
    L10h_target: float,
    Fa_peak: float = 0.0,
    seal_filter: list | None = None,
    series_filter: list | None = None,
) -> dict | None:
    """Επιστρέφει το #1 προτεινόμενο ρουλεμάν (πιο κόμπακτ που περνάει PASS) ή None."""
    df = recommend_bearings(
        bearings_list=bearings_list,
        d_min_shaft=d_min_shaft,
        Fr_peak=Fr_peak,
        n_s=n_s,
        scale_nom=scale_nom,
        s0_target=s0_target,
        L10h_target=L10h_target,
        Fa_peak=Fa_peak,
        seal_filter=seal_filter,
        series_filter=series_filter,
        only_passing=True,
    )
    if df.empty:
        return None
    best_code = df.iloc[0]["code"]
    return next((b for b in bearings_list if b["code"] == best_code), None)