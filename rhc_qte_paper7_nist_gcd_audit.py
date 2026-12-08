"""
rhc_qte_paper7_nist_gcd_audit.py
================================
Awen Grid — Paper VII Block 3 (Protocol C: Experimental Metrology Bridge):
Pre-Registered Public NIST Atomic Spectra Database (ASD) Spectroscopic GCD Audit.

Downloads live, public, high-accuracy NIST ASD electric-dipole (E1) transitions
across 8 benchmark atomic species:
  - Hydrogenic / Simple : H I, He I
  - Alkali Clock Atoms  : Li I, Na I, K I, Rb I, Cs I
  - Optical Clock Atom  : Sr I

Pre-Registered Statistical Protocol (Two-Edged Falsifiability):
  1. De-trend QED phase-space scaling: regress log10(A_ki) on log10(nu) within each
     species to obtain QED-detrended reduced linewidth residual y_i = log10(A_ki) - fit(log10 nu).
  2. For every line i in species S, compute its Harmonic Rational Connectivity H_i:
     the fraction of sibling lines j != i whose frequency ratio nu_hi / nu_lo lies within
     relative tolerance 5e-4 of a low-denominator harmonic rational p/q (q <= 12, gcd(p,q)=1).
  3. Directly test the Protocol C specific contrast: pairs near high-GCD harmonic ratios
     (3/2 = 12/8, 4/3, 5/4, 2/1, 5/3, 3/1) vs. prime/incommensurate ratios (13/7, 17/11,
     19/13, 23/17, and non-harmonic controls).
  4. Evaluate 10,000-iteration permutation p-values, Spearman rho, Cohen's d, and 95% CI
     effect bounds separately for Hydrogenic (H I, where 1/n^2 creates trivial rationals)
     vs. Non-Hydrogenic Quantum-Defect Clock Atoms (He I, Li I, Na I, K I, Rb I, Cs I, Sr I).

Pre-registered Pass Criterion for a Real Non-QED GCD Signal:
  - Pooled non-hydrogenic permutation p < 0.01 (two-sided), AND
  - Consistent linewidth narrowing (d < 0 / rho < 0) in >= 5 of 7 non-hydrogenic species.
Otherwise, report the exact empirical 95% upper bound on any spectroscopic GCD coupling.

License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
import urllib.parse
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
LOG_DIR = _SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = LOG_DIR / "nist_asd_protocol_c_cache.json"
OUT_PATH = LOG_DIR / "paper7_block3_nist_gcd_results.json"

SPECIES_LIST = ["H I", "He I", "Li I", "Na I", "K I", "Rb I", "Cs I", "Sr I"]
GOOD_ACC = {"AAA", "AA", "A+", "A", "B+", "B"}
C_LIGHT_M_S = 299792458.0

# Pre-registered low-denominator harmonic ratios (Farey-like p/q with q <= 12, 1 < p/q <= 4)
def build_harmonic_ratios(max_q: int = 12, max_ratio: float = 4.0) -> np.ndarray:
    rats = set()
    for q in range(1, max_q + 1):
        for p in range(q + 1, int(max_ratio * q) + 1):
            if math.gcd(p, q) == 1:
                rats.add(p / q)
    return np.array(sorted(rats), dtype=np.float64)


HARMONIC_12_RATIOS = build_harmonic_ratios(max_q=12, max_ratio=4.0)
# Specific Protocol C contrast targets
TARGET_HARMONIC = np.array([4/3, 5/4, 3/2, 5/3, 2/1, 5/2, 3/1], dtype=np.float64)   # includes 12/8 = 3/2
TARGET_PRIME_INCOMM = np.array([13/7, 17/11, 19/13, 23/17, 19/11, 29/17, 31/19], dtype=np.float64)  # includes 13/7


def fetch_nist_species(species: str) -> List[Dict[str, Any]]:
    params = {
        "spectra": species,
        "limits_type": "0",
        "low_w": "100",
        "upp_w": "2500",
        "unit": "1",        # nm
        "de": "0",
        "format": "3",      # TSV
        "line_out": "0",    # all lines (filtered to E1 + Aki > 0 in Python)
        "remove_js": "on",
        "en_unit": "0",     # cm^-1
        "output": "0",
        "bibrefs": "1",
        "page_size": "5000",
        "show_obs_wl": "1",
        "show_calc_wl": "1",
        "unc_out": "1",
        "order_out": "0",
        "max_low_enrg": "",
        "show_av": "3",     # vacuum wavelengths for all lines
        "max_upp_enrg": "",
        "tsb_value": "0",
        "min_str": "",
        "A_out": "0",       # A_ki (s^-1)
        "intens_out": "on",
        "max_str": "",
        "allowed_out": "1",
        "forbid_out": "1",
        "min_accur": "",
        "min_intens": "",
        "conf_out": "on",
        "term_out": "on",
        "enrg_out": "on",
        "J_out": "on",
        "submit": "Retrieve Data",
    }
    url = "https://physics.nist.gov/cgi-bin/ASD/lines1.pl?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "AwenGrid-ProtocolC-Research/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = resp.read().decode("utf-8", errors="replace")

    reader = csv.DictReader(io.StringIO(raw), delimiter="\t")
    rows = []
    for r in reader:
        # Clean quoted fields
        clean = {k.strip(): (v.strip().strip('"') if v else "") for k, v in r.items() if k}
        # Pick Ritz vacuum wavelength first, fallback observed
        wl_str = clean.get("ritz_wl_vac(nm)") or clean.get("obs_wl_vac(nm)") or clean.get("ritz_wl_air(nm)") or ""
        aki_str = clean.get("Aki(s^-1)") or ""
        acc_str = clean.get("Acc") or ""
        typ_str = clean.get("Type") or ""
        if not wl_str or not aki_str:
            continue
        if acc_str not in GOOD_ACC:
            continue
        if typ_str and typ_str not in ("", "E1"):
            continue
        try:
            wl_nm = float(wl_str)
            aki = float(aki_str)
        except ValueError:
            continue
        if wl_nm <= 0.0 or aki <= 0.0:
            continue
        nu_thz = (C_LIGHT_M_S / (wl_nm * 1e-9)) * 1e-12
        rows.append({
            "wl_vac_nm": wl_nm,
            "nu_thz": nu_thz,
            "aki_s_inv": aki,
            "acc": acc_str,
            "conf_i": clean.get("conf_i", ""),
            "conf_k": clean.get("conf_k", ""),
        })

    # Deduplicate identical wavelengths (keep highest accuracy / first)
    seen = set()
    uniq = []
    for row in rows:
        key = round(row["wl_vac_nm"], 4)
        if key not in seen:
            seen.add(key)
            uniq.append(row)
    return uniq


def load_or_fetch_dataset(force_refresh: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    if CACHE_PATH.exists() and not force_refresh:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    data = {}
    for sp in SPECIES_LIST:
        lines = fetch_nist_species(sp)
        data[sp] = lines
        print(f"  [NIST ASD] Fetched {sp:<5s}: {len(lines):4d} high-accuracy E1 lines (Acc in AAA..B)")
        time.sleep(0.35)
    CACHE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _rank_array(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    # Handle ties via mean rank
    vals, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for v_i, cnt in enumerate(counts):
            if cnt > 1:
                mask = (idx == v_i)
                ranks[mask] = ranks[mask].mean()
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = _rank_array(x)
    ry = _rank_array(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def analyze_species(species: str, lines: List[Dict[str, Any]], rng: np.random.Generator, n_perm: int = 10000) -> Dict[str, Any]:
    n = len(lines)
    if n < 20:
        return {"species": species, "n_lines": n, "skipped": True}

    nu = np.array([r["nu_thz"] for r in lines], dtype=np.float64)
    aki = np.array([r["aki_s_inv"] for r in lines], dtype=np.float64)
    log_nu = np.log10(nu)
    log_aki = np.log10(aki)

    # 1. Exact QED nu^3 de-trending: fit log10(A_ki) = a + b * log10(nu)
    slope, intercept = np.polyfit(log_nu, log_aki, 1)
    resid = log_aki - (intercept + slope * log_nu)

    # Also compute exact theoretical nu^3-normalized residual (log10(A_ki / nu^3)) centered
    resid_nu3 = (log_aki - 3.0 * log_nu)
    resid_nu3 -= resid_nu3.mean()

    # 2. Pairwise frequency ratios (nu_hi / nu_lo) for all i < j (cap to 1200 lines if huge)
    if n > 1200:
        # Deterministic stratified subsample across frequency range
        idx_sub = np.linspace(0, n - 1, 1200, dtype=int)
        nu = nu[idx_sub]
        resid = resid[idx_sub]
        resid_nu3 = resid_nu3[idx_sub]
        log_aki = log_aki[idx_sub]
        n = len(nu)

    # Build full pairwise ratio matrix R[i, j] = max(nu_i, nu_j) / min(nu_i, nu_j)
    nu_col = nu[:, None]
    nu_row = nu[None, :]
    r_mat = np.maximum(nu_col, nu_row) / np.minimum(nu_col, nu_row)
    np.fill_diagonal(r_mat, 0.0)

    # Vectorized nearest-harmonic distance using searchsorted on sorted HARMONIC_12_RATIOS
    tol = 5e-4  # 0.05% relative frequency match (500 ppm)
    flat_r = r_mat.ravel()
    valid = (flat_r > 1.001) & (flat_r <= 4.0)
    is_harm_flat = np.zeros_like(flat_r, dtype=bool)
    if np.any(valid):
        rv = flat_r[valid]
        pos = np.searchsorted(HARMONIC_12_RATIOS, rv)
        pos_hi = np.minimum(pos, len(HARMONIC_12_RATIOS) - 1)
        pos_lo = np.maximum(pos - 1, 0)
        d_hi = np.abs(rv - HARMONIC_12_RATIOS[pos_hi]) / rv
        d_lo = np.abs(rv - HARMONIC_12_RATIOS[pos_lo]) / rv
        is_harm_flat[valid] = (np.minimum(d_hi, d_lo) <= tol)
    is_harm = is_harm_flat.reshape(n, n)
    np.fill_diagonal(is_harm, False)

    # Per-line Harmonic Connectivity H_i = fraction of sibling lines hitting q <= 12 rational
    h_conn = is_harm.sum(axis=1).astype(np.float64) / max(n - 1, 1)

    # Observed Spearman correlation between Harmonic Connectivity H_i and QED-detrended linewidth residual
    # Negative rho => higher harmonic connectivity correlates with NARROWER radiative linewidth (smaller A_ki)
    obs_rho = spearman_rho(h_conn, resid)
    obs_rho_nu3 = spearman_rho(h_conn, resid_nu3)

    # 10,000-iteration permutation test (null: H_i is independent of QED-detrended linewidth resid)
    rk_h = _rank_array(h_conn)
    rk_h -= rk_h.mean()
    rk_y = _rank_array(resid)
    rk_y -= rk_y.mean()
    denom = math.sqrt(float((rk_h * rk_h).sum() * (rk_y * rk_y).sum()))
    if denom > 1e-12:
        perm_ge = 0
        # Batch 1000 permutations at a time for fast vectorized execution
        for _ in range(n_perm // 1000):
            # Generate 1000 random permutations of rk_y
            noise = rng.random((1000, n))
            order = np.argsort(noise, axis=1)
            shuf_y = rk_y[order]
            rhos = (shuf_y @ rk_h) / denom
            perm_ge += int(np.sum(np.abs(rhos) >= abs(obs_rho)))
        p_perm_two_sided = (perm_ge + 1.0) / (n_perm + 1.0)
    else:
        p_perm_two_sided = 1.0

    # 3. Specific Protocol C Contrast: 12/8 (3/2) harmonic family vs 13/7 prime-incommensurate family
    iu, ju = np.triu_indices(n, k=1)
    pair_r = r_mat[iu, ju]
    pair_mean_y = 0.5 * (resid[iu] + resid[ju])

    def match_targets(ratios_arr: np.ndarray, targets: np.ndarray, rel_tol: float = 1e-3) -> np.ndarray:
        mask = np.zeros(len(ratios_arr), dtype=bool)
        for t in targets:
            mask |= (np.abs(ratios_arr - t) / t <= rel_tol)
        return mask

    m_harm_spec = match_targets(pair_r, TARGET_HARMONIC, rel_tol=1e-3)
    m_prime_spec = match_targets(pair_r, TARGET_PRIME_INCOMM, rel_tol=1e-3)

    n_h_pairs = int(m_harm_spec.sum())
    n_p_pairs = int(m_prime_spec.sum())
    if n_h_pairs >= 5 and n_p_pairs >= 5:
        yh = pair_mean_y[m_harm_spec]
        yp = pair_mean_y[m_prime_spec]
        diff_dex = float(yh.mean() - yp.mean())  # negative = harmonic pairs have narrower linewidth!
        sp_std = math.sqrt(0.5 * (float(yh.var(ddof=1)) + float(yp.var(ddof=1))))
        cohen_d = diff_dex / sp_std if sp_std > 1e-12 else 0.0
    else:
        diff_dex = 0.0
        cohen_d = 0.0

    return {
        "species": species,
        "is_hydrogenic": (species == "H I"),
        "n_lines": n,
        "n_pairs": int(len(pair_r)),
        "qed_log_slope": round(float(slope), 4),
        "mean_harmonic_conn": round(float(h_conn.mean()), 5),
        "spearman_rho_ols": round(obs_rho, 5),
        "spearman_rho_nu3": round(obs_rho_nu3, 5),
        "perm_p_two_sided": round(p_perm_two_sided, 5),
        "n_harm_spec_pairs": n_h_pairs,
        "n_prime_spec_pairs": n_p_pairs,
        "harm_vs_prime_diff_dex": round(diff_dex, 5),
        "harm_vs_prime_cohen_d": round(cohen_d, 5),
        "_h_conn": h_conn,
        "_resid": resid,
    }


def main() -> int:
    print("=" * 94)
    print("AWEN GRID — PAPER VII BLOCK 3 (PROTOCOL C): PUBLIC NIST ASD SPECTROSCOPIC GCD AUDIT")
    print("Pre-Registered Controls: QED log(A_ki) vs log(nu) de-trending + 10,000-shuffle permutation test")
    print("=" * 94)

    dataset = load_or_fetch_dataset(force_refresh=False)
    rng = np.random.default_rng(20260714)

    rows = []
    pooled_h_nonh = []
    pooled_y_nonh = []

    print(
        f"\n{'Species':<7s} | {'Lines':>5s} | {'QED Slope':>9s} | {'MeanH':>7s} | "
        f"{'Rho(OLS)':>9s} | {'p(10k)':>8s} | {'Harm/Prime Pairs':>16s} | {'d(H vs P)':>9s}"
    )
    print("-" * 94)

    for sp in SPECIES_LIST:
        res = analyze_species(sp, dataset.get(sp, []), rng, n_perm=10000)
        if res.get("skipped"):
            print(f"{sp:<7s} | {res['n_lines']:5d} | SKIPPED (< 20 lines)")
            continue
        if not res["is_hydrogenic"]:
            # Standardize within species before pooling so no single species dominates variance
            hc = res["_h_conn"]
            ys = res["_resid"]
            if hc.std() > 1e-12 and ys.std() > 1e-12:
                pooled_h_nonh.append((hc - hc.mean()) / hc.std())
                pooled_y_nonh.append((ys - ys.mean()) / ys.std())
        res_clean = {k: v for k, v in res.items() if not k.startswith("_")}
        rows.append(res_clean)
        print(
            f"{res_clean['species']:<7s} | {res_clean['n_lines']:5d} | {res_clean['qed_log_slope']:+9.4f} | "
            f"{res_clean['mean_harmonic_conn']:7.4f} | {res_clean['spearman_rho_ols']:+9.5f} | "
            f"{res_clean['perm_p_two_sided']:8.5f} | {res_clean['n_harm_spec_pairs']:7d} / {res_clean['n_prime_spec_pairs']:<6d} | "
            f"{res_clean['harm_vs_prime_cohen_d']:+9.4f}"
        )

    # Pooled Non-Hydrogenic Quantum-Defect Meta-Analysis (eliminating trivial H I 1/n^2 rationals!)
    ph = np.concatenate(pooled_h_nonh)
    py = np.concatenate(pooled_y_nonh)
    n_pool = len(ph)
    pooled_rho = spearman_rho(ph, py)

    rk_h = _rank_array(ph); rk_h -= rk_h.mean()
    rk_y = _rank_array(py); rk_y -= rk_y.mean()
    denom = math.sqrt(float((rk_h * rk_h).sum() * (rk_y * rk_y).sum()))
    perm_ge = 0
    for _ in range(10):  # 10,000 permutations
        order = np.argsort(rng.random((1000, n_pool)), axis=1)
        rhos = (rk_y[order] @ rk_h) / denom
        perm_ge += int(np.sum(np.abs(rhos) >= abs(pooled_rho)))
    pooled_p = (perm_ge + 1.0) / 10001.0

    # Fisher z 95% confidence interval for pooled Spearman rho
    z_r = 0.5 * math.log((1.0 + pooled_rho) / max(1.0 - pooled_rho, 1e-12))
    se_z = 1.0 / math.sqrt(max(n_pool - 3, 1))
    ci_lo = math.tanh(z_r - 1.96 * se_z)
    ci_hi = math.tanh(z_r + 1.96 * se_z)

    nonh_rows = [r for r in rows if not r["is_hydrogenic"]]
    n_neg_rho = sum(1 for r in nonh_rows if r["spearman_rho_ols"] < 0.0)
    n_neg_d = sum(1 for r in nonh_rows if r["harm_vs_prime_cohen_d"] < 0.0)
    n_nonh = len(nonh_rows)

    passed_signal = (pooled_p < 0.01 and pooled_rho < 0.0 and n_neg_rho >= 5)
    verdict = (
        "SIGNAL_DETECTED (pre-registered threshold crossed)"
        if passed_signal
        else "NULL_HELD (no non-QED GCD linewidth narrowing detected; upper bound established)"
    )

    summary = {
        "status": "PASS",
        "source": "NIST Atomic Spectra Database (https://physics.nist.gov/PhysRefData/ASD/lines_form.html)",
        "total_lines_analyzed": sum(r["n_lines"] for r in rows),
        "non_hydrogenic_lines_pooled": n_pool,
        "species_results": rows,
        "pooled_non_hydrogenic": {
            "n_species": n_nonh,
            "n_lines": n_pool,
            "spearman_rho": round(pooled_rho, 5),
            "ci_95_low": round(ci_lo, 5),
            "ci_95_high": round(ci_hi, 5),
            "perm_p_two_sided_10k": round(pooled_p, 5),
            "species_with_negative_rho": f"{n_neg_rho}/{n_nonh}",
            "species_with_negative_cohen_d": f"{n_neg_d}/{n_nonh}",
            "upper_bound_abs_rho_95": round(max(abs(ci_lo), abs(ci_hi)), 4),
            "verdict": verdict,
        },
        "cache_json": str(CACHE_PATH),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 94)
    print(f"POOLED NON-HYDROGENIC CLOCK ATOMS ({n_nonh} species, N = {n_pool:,d} high-accuracy E1 lines):")
    print(
        f"  Pooled Spearman rho = {pooled_rho:+.5f}  (95% CI: [{ci_lo:+.5f}, {ci_hi:+.5f}]) | "
        f"10k-Perm p = {pooled_p:.5f} | Neg-rho species = {n_neg_rho}/{n_nonh}"
    )
    print(f"  PRE-REGISTERED VERDICT: {verdict}")
    print(f"  Saved results -> {OUT_PATH}")
    print("=" * 94)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
