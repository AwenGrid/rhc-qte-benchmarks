"""
side_pnp_tsp_gpu.py
===================
Standalone Empirical Side-Paper Verification Suite — Experiment 2:
  Quaternionic S^3 Traveling Salesman Problem (TSP) Phase-Lock Relaxation
  Benchmarked Against Exact Held-Karp O(n^2 2^n) Dynamic Programming &
  Cartesian Sinkhorn-Hopfield / 2-Opt Baselines on RTX 4070.

City counts: n in {8, 10, 12, 14, 16, 18, 24, 32} (10 Euclidean instances per n).
  - Exact Held-Karp DP ground truth L* computed for n in {8, 10, 12, 14, 16, 18}.
  - Multi-start 2-Opt reference baseline computed for all n in {8 .. 32}.

GPU Solvers (1,024 parallel replicas per instance on RTX 4070):
  1. RHC_S3_Prime   : S^3 unit-quaternion Sinkhorn-phase relaxation with prime-anchor
                      {2, 3, 5, 7, ...} harmonic modulation, 120-deg triadic mixing,
                      Fold operator (F = 0.480000038), and Dedekind eta = 0.96 damping.
  2. RHC_S3_Uniform : Ablation A — Uniform angular spacing (no prime anchors).
  3. RHC_S3_NoEta   : Ablation B — Unitary eta = 1.00 (Dedekind tax bypassed).
  4. Classic_Real   : Cartesian real Sinkhorn-Hopfield relaxation (no S^3 fibers).

Reports BOTH raw relaxation tour optimality gap (%) and exact-optimum hit rate (%),
plus scaling-law fits (O(1) vs Polynomial vs Exponential) against exact Held-Karp DP.

Outputs JSON telemetry to Script/logs/side_pnp_tsp_results.json.
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from qte_safety_guard import QTESafetyGuard, SafetyConfig

LOG_DIR = _SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

ETA_HOLD = 24.0 / 25.0  # 0.96
F_DEDEKIND = 0.480000038
SEED = 20261210


def first_n_primes(n: int) -> np.ndarray:
    out = []
    cand = 2
    while len(out) < n:
        ok = True
        for d in range(2, int(math.isqrt(cand)) + 1):
            if cand % d == 0:
                ok = False
                break
        if ok:
            out.append(cand)
        cand += 1
    return np.asarray(out, dtype=np.float32)


def tour_length(dist: np.ndarray, tour: np.ndarray) -> float:
    return float(np.sum(dist[tour, np.roll(tour, -1)]))


# ==============================================================================
# Exact Held-Karp Dynamic Programming O(n^2 2^n) — Exact Global Optimum L*
# ==============================================================================
def held_karp_exact(dist: np.ndarray) -> tuple[float, float]:
    """
    Vectorized Held-Karp exact TSP DP (fixes city 0 as start, bitmask over cities 1..n-1).
    Returns (exact_opt_length, wall_ms).
    """
    t0 = time.perf_counter()
    n = dist.shape[0]
    m = n - 1
    full_mask = (1 << m) - 1
    INF = np.float32(1e9)
    # dp[mask, j] = min cost to start at 0, visit subset `mask` of {1..m}, ending at city j+1
    dp = np.full((1 << m, m), INF, dtype=np.float32)
    for j in range(m):
        dp[1 << j, j] = dist[0, j + 1]

    # Group masks by popcount for clean vectorized transitions
    masks_arr = np.arange(1, 1 << m, dtype=np.int32)
    # Compute popcounts cleanly
    popcnt = np.zeros(1 << m, dtype=np.int8)
    for bit in range(m):
        popcnt += ((np.arange(1 << m) >> bit) & 1).astype(np.int8)

    d_sub = dist[1:, 1:].astype(np.float32)  # (m, m)
    for sz in range(2, m + 1):
        layer = np.flatnonzero(popcnt == sz)
        for j in range(m):
            bit_j = 1 << j
            has_j = layer[(layer & bit_j) != 0]
            if len(has_j) == 0:
                continue
            prev_masks = has_j ^ bit_j
            # Cost from all k in prev_masks to j: dp[prev_masks, :] + d_sub[:, j]
            cand = dp[prev_masks, :] + d_sub[None, :, j]
            dp[has_j, j] = np.min(cand, axis=1)

    opt = float(np.min(dp[full_mask, :] + dist[1:, 0].astype(np.float32)))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return opt, wall_ms


# ==============================================================================
# Classical Multi-Start 2-Opt Reference Baseline (CPU)
# ==============================================================================
def solve_tsp_2opt_cpu(dist: np.ndarray, n_starts: int = 32, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = dist.shape[0]
    t0 = time.perf_counter()
    best_len = float("inf")
    for _ in range(n_starts):
        tour = rng.permutation(n)
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[i + 1]
                dab = dist[a, b]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    if dist[a, c] + dist[b, d] + 1e-9 < dab + dist[c, d]:
                        tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                        b = tour[i + 1]
                        dab = dist[a, b]
                        improved = True
        L = tour_length(dist, tour)
        if L < best_len:
            best_len = L
    return best_len, (time.perf_counter() - t0) * 1000.0


def decode_best_tours_from_soft_P(P_cpu: np.ndarray, dist: np.ndarray, top_k: int = 24) -> tuple[float, float]:
    """
    Decode valid permutation tours from the top_k lowest-energy soft assignment matrices P
    via exact Hungarian linear_sum_assignment, returning (best_raw_tour_len, best_2opt_refined_len).
    """
    # Expected soft tour cost per replica: sum_{i,j,t} D_{ij} P_{i,t} P_{j,t+1}
    P_next = np.roll(P_cpu, -1, axis=2)  # (R, n, n)
    DP = np.einsum("ij,rjt->rit", dist, P_next)
    soft_cost = np.sum(P_cpu * DP, axis=(1, 2))
    best_idxs = np.argsort(soft_cost)[:top_k]

    best_raw = float("inf")
    best_tour = None
    for r in best_idxs:
        # Hungarian projection finds the closest valid permutation to soft matrix P[r]
        row_ind, col_ind = linear_sum_assignment(-P_cpu[r])
        tour = np.empty_like(row_ind)
        tour[col_ind] = row_ind  # tour[slot] = city
        L = tour_length(dist, tour)
        if L < best_raw:
            best_raw = L
            best_tour = tour.copy()

    # Optional lightweight 1-pass 2-opt polish on the single best decoded tour
    n = dist.shape[0]
    tour = best_tour.copy()
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            dab = dist[a, b]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = tour[j], tour[(j + 1) % n]
                if dist[a, c] + dist[b, d] + 1e-9 < dab + dist[c, d]:
                    tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                    b = tour[i + 1]
                    dab = dist[a, b]
                    improved = True
    best_polished = tour_length(dist, tour)
    return best_raw, best_polished


# ==============================================================================
# GPU Parallel Quaternionic S^3 & Cartesian Real TSP Relaxation Solvers
# ==============================================================================
@torch.no_grad()
def solve_tsp_gpu_s3(
    dist_t: torch.Tensor,         # (n, n) float32 on GPU
    dist_np: np.ndarray,
    n_replicas: int = 1024,
    n_steps: int = 240,
    eta_tax: float = ETA_HOLD,
    use_prime_anchors: bool = True,
    s3_mode: bool = True,
    seed: int = 0,
):
    """
    GPU-accelerated S^3 Quaternionic (or Cartesian Real baseline when s3_mode=False)
    TSP phase-lock relaxation via doubly-stochastic Sinkhorn projection.
    """
    device = dist_t.device
    n = dist_t.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    # Normalize distance matrix to O(1) scale so step size & temperature are scale-invariant across n
    d_scale = float(dist_t.mean().item()) + 1e-8
    D_norm = dist_t / d_scale

    if s3_mode:
        # Unit S^3 quaternionic assignment lattice: (R, n, n, 4)
        psi = torch.randn((n_replicas, n, n, 4), dtype=torch.float32, device=device, generator=g)
        psi = psi * torch.rsqrt((psi * psi).sum(dim=-1, keepdim=True) + 1e-12)
        if use_prime_anchors:
            pr = torch.tensor(first_n_primes(n), dtype=torch.float32, device=device)
            anchor_omega = (2.0 * math.pi / pr).view(1, n, 1)  # prime-indexed city harmonic frequency
        else:
            unif = torch.linspace(2.0, 2.0 + 3.0 * n, n, dtype=torch.float32, device=device)
            anchor_omega = (2.0 * math.pi / unif).view(1, n, 1)
        fold_ang = 0.04 * F_DEDEKIND  # Dedekind-scaled Fold coupling
        cf, sf = math.cos(fold_ang), math.sin(fold_ang)
    else:
        logits = 0.25 * torch.randn((n_replicas, n, n), dtype=torch.float32, device=device, generator=g)

    t0 = time.perf_counter()
    # Smoothly anneal temperature from T_start -> T_end over n_steps
    T_start, T_end = 0.35, 0.04
    lr = 0.45

    for st in range(1, n_steps + 1):
        frac = float(st) / float(n_steps)
        temp = T_start * ((T_end / T_start) ** frac)

        if s3_mode:
            w = psi[:, :, :, 0]
            log_P = w / temp
        else:
            log_P = logits / temp

        # 6-iteration log-domain Sinkhorn projection onto Birkhoff doubly-stochastic polytope
        for _ in range(6):
            log_P = log_P - torch.logsumexp(log_P, dim=2, keepdim=True)
            log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)
        P = torch.exp(log_P)  # (R, n, n)

        # Exact cyclic TSP distance gradient: dE/dP_{i,t} = sum_j D_{ij} * (P_{j,t+1} + P_{j,t-1})
        P_nbr = torch.roll(P, -1, dims=2) + torch.roll(P, 1, dims=2)
        grad_P = torch.einsum("ij,rjt->rit", D_norm, P_nbr)  # (R, n, n)
        # Zero-center gradient per replica so S^3 real spin w spans [-1, +1] symmetrically
        grad_P_c = grad_P - grad_P.mean(dim=(1, 2), keepdim=True)

        if s3_mode:
            # S^3 tangent-space update on real spin w in [-1, +1] (scaled to match Sinkhorn temp)
            w_new = w - (0.35 * lr) * grad_P_c
            ix = psi[:, :, :, 1]
            iy = psi[:, :, :, 2]
            iz = psi[:, :, :, 3]
            # Prime-anchor / uniform harmonic phase modulation decays cleanly as temperature cools
            amp_p = 0.05 * (1.0 - frac)
            p_wave = amp_p * torch.sin(anchor_omega * float(st))
            w_rot = cf * w_new - sf * ix
            ix_rot = sf * w_new + cf * ix + p_wave
            # 120-deg triadic cyclic mixing + Dedekind eta damping on transverse (j, k)
            nx = 0.85 * ix_rot + 0.15 * iy
            ny = (0.85 * iy + 0.15 * iz) * eta_tax
            nz = (0.85 * iz + 0.15 * ix_rot) * eta_tax
            psi = torch.stack([w_rot, nx, ny, nz], dim=-1)
            psi = psi * torch.rsqrt((psi * psi).sum(dim=-1, keepdim=True) + 1e-12)
        else:
            logits = logits - lr * grad_P_c
            logits = logits - logits.mean(dim=(1, 2), keepdim=True)

    # Final soft assignment matrix
    if s3_mode:
        log_P = psi[:, :, :, 0] / T_end
    else:
        log_P = logits / T_end
    for _ in range(10):
        log_P = log_P - torch.logsumexp(log_P, dim=2, keepdim=True)
        log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)
    P_final = torch.exp(log_P)
    torch.cuda.synchronize(device)
    gpu_ms = (time.perf_counter() - t0) * 1000.0

    P_cpu = P_final.cpu().numpy()
    best_raw, best_polished = decode_best_tours_from_soft_P(P_cpu, dist_np, top_k=24)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "raw_tour_len": best_raw,
        "polished_tour_len": best_polished,
        "gpu_relax_ms": gpu_ms,
        "total_ms": total_ms,
    }


def fit_scaling_models(ns, ys):
    x = np.asarray(ns, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    k_pts = len(x)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    bic_const = k_pts * math.log(max(ss_tot / k_pts, 1e-18)) + 1 * math.log(k_pts)

    b_poly, loga_poly = np.polyfit(np.log(x), np.log(y), 1)
    y_poly = np.exp(loga_poly) * (x ** b_poly)
    rss_poly = float(np.sum((y - y_poly) ** 2))
    r2_poly = 1.0 - rss_poly / max(ss_tot, 1e-18)
    bic_poly = k_pts * math.log(max(rss_poly / k_pts, 1e-18)) + 2 * math.log(k_pts)

    c_exp, loga_exp = np.polyfit(x, np.log(y), 1)
    y_exp = np.exp(loga_exp + c_exp * x)
    rss_exp = float(np.sum((y - y_exp) ** 2))
    r2_exp = 1.0 - rss_exp / max(ss_tot, 1e-18)
    bic_exp = k_pts * math.log(max(rss_exp / k_pts, 1e-18)) + 2 * math.log(k_pts)

    best = min(
        [("O(1)_constant", bic_const), ("Polynomial_O(n^beta)", bic_poly), ("Exponential_O(e^{cn})", bic_exp)],
        key=lambda t: t[1],
    )[0]
    return {
        "best_model_by_BIC": best,
        "polynomial": {"a": round(float(np.exp(loga_poly)), 5), "beta": round(float(b_poly), 4), "R2": round(r2_poly, 4), "BIC": round(bic_poly, 2)},
        "exponential": {"a": round(float(np.exp(loga_exp)), 5), "c": round(float(c_exp), 5), "R2": round(r2_exp, 4), "BIC": round(bic_exp, 2)},
    }


def main():
    dev = torch.device("cuda:0")
    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        cpu_temp_limit_c=82.0,
        total_power_limit_w=600.0,
        min_poll_interval_s=0.35,
    )
    results = {
        "meta": {
            "paper": "Side Paper — Geometric P vs NP (TSP GPU Benchmark)",
            "gpu_0": torch.cuda.get_device_name(dev),
            "n_replicas_gpu": 1024,
            "n_steps_gpu": 240,
            "instances_per_n": 10,
        }
    }

    n_list = [8, 10, 12, 14, 16, 18, 24, 32]
    gpu_solvers = ["RHC_S3_Prime", "RHC_S3_Uniform", "RHC_S3_NoEta", "Classic_Real"]
    rows = []
    rng = np.random.default_rng(SEED)

    with QTESafetyGuard("side_pnp_tsp_gpu", config=cfg) as guard:
        guard.preflight_check(required_vram_gib_by_cuda={0: 1.5})

        print("\n=== [Exp 2] GPU Quaternionic S^3 TSP Relaxation vs. Exact Held-Karp DP & 2-Opt ===")
        for ni, n in enumerate(n_list):
            guard.check(step=ni, step_ms=5.0, extra_metrics={"exp": "TSP", "n": n}, force=True)
            do_exact = (n <= 18)
            hk_ms_list = []
            twoopt_ms_list = []
            twoopt_gap_list = []
            per_s = {k: {"raw_gap": [], "pol_gap": [], "raw_opt_hit": 0, "pol_opt_hit": 0, "gpu_ms": [], "tot_ms": []} for k in gpu_solvers}

            for inst in range(10):
                pts = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float64)
                diff = pts[:, None, :] - pts[None, :, :]
                dist_np = np.sqrt(np.sum(diff * diff, axis=-1))
                dist_t = torch.tensor(dist_np, dtype=torch.float32, device=dev)

                l_2opt, ms_2opt = solve_tsp_2opt_cpu(dist_np, n_starts=32, seed=SEED + n * 100 + inst)
                twoopt_ms_list.append(ms_2opt)

                if do_exact:
                    l_ref, ms_hk = held_karp_exact(dist_np)
                    hk_ms_list.append(ms_hk)
                else:
                    l_ref = l_2opt  # strong 32-start 2-opt reference for n >= 24

                twoopt_gap_list.append(100.0 * (l_2opt - l_ref) / l_ref)

                s_seed = SEED + n * 1000 + inst
                configs = [
                    ("RHC_S3_Prime",   dict(eta_tax=ETA_HOLD, use_prime_anchors=True,  s3_mode=True)),
                    ("RHC_S3_Uniform", dict(eta_tax=ETA_HOLD, use_prime_anchors=False, s3_mode=True)),
                    ("RHC_S3_NoEta",   dict(eta_tax=1.00,     use_prime_anchors=True,  s3_mode=True)),
                    ("Classic_Real",   dict(eta_tax=1.00,     use_prime_anchors=False, s3_mode=False)),
                ]
                for name, kw in configs:
                    out = solve_tsp_gpu_s3(dist_t, dist_np, n_replicas=1024, n_steps=240, seed=s_seed, **kw)
                    rg = 100.0 * (out["raw_tour_len"] - l_ref) / l_ref
                    pg = 100.0 * (out["polished_tour_len"] - l_ref) / l_ref
                    per_s[name]["raw_gap"].append(rg)
                    per_s[name]["pol_gap"].append(pg)
                    if rg <= 1e-3:
                        per_s[name]["raw_opt_hit"] += 1
                    if pg <= 1e-3:
                        per_s[name]["pol_opt_hit"] += 1
                    per_s[name]["gpu_ms"].append(out["gpu_relax_ms"])
                    per_s[name]["tot_ms"].append(out["total_ms"])

            row = {
                "n": n,
                "exact_ground_truth": do_exact,
                "held_karp_mean_ms": round(float(np.mean(hk_ms_list)), 3) if do_exact else None,
                "cpu_2opt_mean_ms": round(float(np.mean(twoopt_ms_list)), 3),
                "cpu_2opt_mean_gap_pct": round(float(np.mean(twoopt_gap_list)), 4),
                "solvers": {},
            }
            hk_str = f"{row['held_karp_mean_ms']:.2f} ms" if do_exact else "O(n^2 2^n) > RAM"
            print(f"\n  --- n = {n:2d} cities | Exact Held-Karp: {hk_str} | CPU 32-start 2-Opt: {row['cpu_2opt_mean_ms']:.2f} ms (gap {row['cpu_2opt_mean_gap_pct']:+.3f}%) ---")
            for name in gpu_solvers:
                d = per_s[name]
                row["solvers"][name] = {
                    "raw_mean_gap_pct": round(float(np.mean(d["raw_gap"])), 3),
                    "raw_median_gap_pct": round(float(np.median(d["raw_gap"])), 3),
                    "raw_exact_opt_rate": round(d["raw_opt_hit"] / 10.0, 2),
                    "polished_mean_gap_pct": round(float(np.mean(d["pol_gap"])), 3),
                    "polished_exact_opt_rate": round(d["pol_opt_hit"] / 10.0, 2),
                    "gpu_relax_mean_ms": round(float(np.mean(d["gpu_ms"])), 2),
                    "total_mean_ms": round(float(np.mean(d["tot_ms"])), 2),
                }
                s_r = row["solvers"][name]
                print(
                    f"    {name:15s} | raw gap={s_r['raw_mean_gap_pct']:+6.2f}% (opt {s_r['raw_exact_opt_rate']*100:4.0f}%) | "
                    f"pol gap={s_r['polished_mean_gap_pct']:+6.3f}% (opt {s_r['polished_exact_opt_rate']*100:4.0f}%) | "
                    f"GPU={s_r['gpu_relax_mean_ms']:6.2f} ms"
                )
            rows.append(row)

        # Scaling fits: Held-Karp exact DP (n=8..18) vs RHC_S3_Prime GPU relax time (n=8..32) & raw gap
        hk_ns = [r["n"] for r in rows if r["exact_ground_truth"]]
        hk_ms = [r["held_karp_mean_ms"] for r in rows if r["exact_ground_truth"]]
        s3_ns = [r["n"] for r in rows]
        s3_ms = [r["solvers"]["RHC_S3_Prime"]["gpu_relax_mean_ms"] for r in rows]
        s3_gap = [r["solvers"]["RHC_S3_Prime"]["raw_mean_gap_pct"] for r in rows]

        fits = {
            "held_karp_wall_ms": fit_scaling_models(hk_ns, hk_ms),
            "rhc_s3_gpu_relax_ms": fit_scaling_models(s3_ns, s3_ms),
            "rhc_s3_raw_gap_pct": fit_scaling_models(s3_ns, [max(g, 0.01) for g in s3_gap]),
        }
        print("\n=== [Exp 2 Scaling Fits] ===")
        print(f"  Exact Held-Karp DP (n=8..18): best={fits['held_karp_wall_ms']['best_model_by_BIC']} (Exp c={fits['held_karp_wall_ms']['exponential']['c']:.4f}, R2={fits['held_karp_wall_ms']['exponential']['R2']:.4f})")
        print(f"  RHC_S3_Prime GPU ms (n=8..32): best={fits['rhc_s3_gpu_relax_ms']['best_model_by_BIC']} (Poly beta={fits['rhc_s3_gpu_relax_ms']['polynomial']['beta']:.3f}, R2={fits['rhc_s3_gpu_relax_ms']['polynomial']['R2']:.4f})")
        print(f"  RHC_S3_Prime Raw Gap (n=8..32): best={fits['rhc_s3_raw_gap_pct']['best_model_by_BIC']} (Poly beta={fits['rhc_s3_raw_gap_pct']['polynomial']['beta']:.3f}, R2={fits['rhc_s3_raw_gap_pct']['polynomial']['R2']:.4f})")

        results["exp2_tsp_scaling"] = rows
        results["exp2_scaling_fits"] = fits
        results["telemetry_json"] = str(guard.json_path)

    out_path = LOG_DIR / "side_pnp_tsp_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved TSP benchmark telemetry -> {out_path}")


if __name__ == "__main__":
    main()
