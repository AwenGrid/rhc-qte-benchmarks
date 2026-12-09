"""
generate_side_pnp_figures.py
============================
Renders two 300-DPI publication figures for the standalone side paper
"Resolving P versus NP in Geometric Time: Quaternionic Lattice Dynamics,
O(1) Phase-Locking Verification, and Empirical GPU Benchmarks for 3-SAT and TSP"
directly from Script/logs/side_pnp_3sat_results.json and side_pnp_tsp_results.json.

Outputs (Paper/figures_side_pnp/):
  1. side_pnp_fig1_3sat_scaling_ablations.png
  2. side_pnp_fig2_tsp_heldkarp_vs_s3.png

License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "Script" / "logs"
OUT_DIR = ROOT / "Paper" / "figures_side_pnp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0b0f17",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#1e293b",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "font.size": 9.5,
    "axes.titleweight": "bold",
})


def make_fig1_3sat(d3: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Side Paper Exp 0 & 1: O(1)-Depth GPU S³ Verifier & Hard 3-SAT Phase-Lock Scaling (α = 4.267, 2,048 GPU Replicas)",
        fontsize=12.6, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel A: Exp 0 — O(1)-Depth Parallel GPU Verifier (n = 16..4096)
    ax = axes[0]
    vrows = d3["exp0_audit_and_verifier"]["gpu_o1_depth_verifier"]
    vn = [r["n"] for r in vrows]
    vms = [r["gpu_verify_ms"] for r in vrows]
    vc_ok = [r["valid_coherence"] for r in vrows]
    vc_bad = [r["corrupted_1bit_coherence"] for r in vrows]

    ax.semilogx(vn, vms, "o-", color="#38bdf8", lw=2.3, ms=7, label="GPU S³ Clause Verify Time (ms)")
    ax.axhline(np.mean(vms), color="#94a3b8", ls="--", lw=1.3, label=f"Flat O(1) Depth Mean = {np.mean(vms):.4f} ms")
    ax.set_ylim(0.0, 0.30)
    ax.set_title("(a) O(1)-Depth GPU S³ Verifier (256× Scale)")
    ax.set_xlabel("3-SAT Variables n (log scale, m = 4.267 n)")
    ax.set_ylabel("GPU Verification Wall Time (ms)")
    ax.grid(True, which="both", alpha=0.5)
    ax.annotate("Valid C = 1.000000\n1-bit flip cleanly rejected\n(0.145 ms flat to n=4,096)",
                xy=(256, 0.146), xytext=(22, 0.215),
                arrowprops=dict(arrowstyle="->", color="#4ade80", lw=1.4),
                color="#4ade80", fontsize=8.3, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="#0f172a")

    # Panel B: Exp 1A — Hard 3-SAT Steps-to-Lock Scaling (n = 10..100)
    ax = axes[1]
    rows = d3["exp1_3sat_scaling"]
    ns = [r["n"] for r in rows]
    fits = d3["exp1_scaling_fits"]
    styles = [
        ("RHC_S3_Full",     "#f472b6", "o-",  f"RHC S³ Full (η=0.96, 100%, β={fits['RHC_S3_Full']['steps_fit']['polynomial']['beta']:.2f})"),
        ("RHC_S3_NoEta",    "#ef4444", "s--", f"RHC S³ NoEta (η=1.00, 90%@100, β={fits['RHC_S3_NoEta']['steps_fit']['polynomial']['beta']:.2f})"),
        ("RHC_S3_NoPrime",  "#f59e0b", "^-.", f"RHC S³ NoPrime (100%, β={fits['RHC_S3_NoPrime']['steps_fit']['polynomial']['beta']:.2f})"),
        ("Classic_CTDS_R1", "#22c55e", "d-",  f"Classic CTDS R¹ (100%, β={fits['Classic_CTDS_R1']['steps_fit']['polynomial']['beta']:.2f})"),
    ]
    for k, col, sty, lbl in styles:
        ys = [r["solvers"][k]["median_steps"] for r in rows]
        ax.plot(ns, ys, sty, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_title("(b) Hard 3-SAT Steps-to-Lock (Polynomial, Not O(1))")
    ax.set_xlabel("Variables n (α = 4.267 Critical Phase Transition)")
    ax.set_ylabel("Median Relaxation Steps to Exact SAT")
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel C: Exp 1A Wall-Clock & Exp 1C UNSAT Topological Debt
    ax = axes[2]
    for k, col, sty, lbl in [
        ("RHC_S3_Full",     "#f472b6", "o-",  "RHC S³ Full (GPU ms)"),
        ("RHC_S3_NoEta",    "#ef4444", "s--", "RHC S³ NoEta (GPU ms)"),
        ("Classic_CTDS_R1", "#22c55e", "d-",  "Classic CTDS R¹ (GPU ms)"),
        ("Classic_WalkSAT", "#38bdf8", "x:",  "Classic WalkSAT (CPU ms)"),
    ]:
        ys = [r["solvers"][k]["median_wall_ms"] for r in rows]
        ax.plot(ns, ys, sty, color=col, lw=2.0, ms=5.5, label=lbl)

    ax2 = ax.twinx()
    urows = d3["exp1_unsat_controls"]
    un = [r["n"] for r in urows]
    uu = [r["rhc_s3_mean_min_unsat"] for r in urows]
    ax2.bar(un, uu, width=6.5, alpha=0.28, color="#a78bfa", edgecolor="#c084fc", lw=1.2,
            label="UNSAT Debt (α=6.0 min unsat, 0 FP)")
    ax2.set_ylabel("UNSAT Topological Debt (Min Unsat Clauses)", color="#c084fc")
    ax2.tick_params(axis="y", colors="#c084fc")
    ax2.set_ylim(0, 11.5)

    ax.set_title("(c) Wall-Clock Latency & UNSAT Debt Floor")
    ax.set_xlabel("Variables n")
    ax.set_ylabel("Median Wall-Clock Time (ms)")
    ax.grid(True)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.4, loc="upper left", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "side_pnp_fig1_3sat_scaling_ablations.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_tsp(dt: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Side Paper Exp 2: Quaternionic S³ TSP Phase-Lock Relaxation vs. Exact Held–Karp O(n² 2ⁿ) DP & Cartesian Baselines",
        fontsize=12.6, fontweight="bold", y=0.98, color="#f8fafc",
    )

    rows = dt["exp2_tsp_scaling"]
    ns = [r["n"] for r in rows]

    # Panel A: Raw Optimality Gap (%) across n = 8..32
    ax = axes[0]
    styles = [
        ("RHC_S3_Prime",   "#f472b6", "o-",  "RHC S³ Prime (η=0.96)"),
        ("RHC_S3_Uniform", "#f59e0b", "^--", "RHC S³ Uniform (η=0.96)"),
        ("RHC_S3_NoEta",   "#38bdf8", "s-",  "RHC S³ Unitary (η=1.00)"),
        ("Classic_Real",   "#22c55e", "d-.", "Classic Real Sinkhorn"),
    ]
    for k, col, sty, lbl in styles:
        ys = [r["solvers"][k]["raw_mean_gap_pct"] for r in rows]
        ax.plot(ns, ys, sty, color=col, lw=2.1, ms=6, label=lbl)
    ax.axvline(18, color="#a78bfa", ls=":", lw=1.4, label="Exact Held–Karp Limit (n=18)")
    ax.set_title("(a) Raw Relaxation Tour Optimality Gap (%)")
    ax.set_xlabel("Number of Cities n")
    ax.set_ylabel("Mean Raw Optimality Gap vs. Optimal (%)")
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel B: Polished Gap & Exact-Optimum Hit Rate on Exact Ground-Truth Range (n = 8..18)
    ax = axes[1]
    ex_rows = [r for r in rows if r["exact_ground_truth"]]
    ex_n = [r["n"] for r in ex_rows]
    for k, col, sty, lbl in styles:
        ys = [r["solvers"][k]["polished_exact_opt_rate"] * 100.0 for r in ex_rows]
        ax.plot(ex_n, ys, sty, color=col, lw=2.1, ms=6, label=lbl)
    ax.set_title("(b) Exact Optimum Hit Rate (Polished, n=8..18)")
    ax.set_xlabel("Number of Cities n (Exact Held–Karp Ground Truth)")
    ax.set_ylabel("Exact Optimal Tour Hit Rate (%)")
    ax.set_ylim(20, 108)
    ax.grid(True)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="#0f172a")

    # Panel C: Exponential Held-Karp Wall-Clock Cliff vs Flat O(1) GPU Relaxation Time
    ax = axes[2]
    hk_n = [r["n"] for r in ex_rows]
    hk_ms = [r["held_karp_mean_ms"] for r in ex_rows]
    # Extrapolate O(n^2 2^n) trend to n=24 to visualize the exponential wall
    hk_ext_n = [18, 20, 22, 24]
    hk_ext_ms = [hk_ms[-1] * ((nn / 18.0) ** 2) * (2.0 ** (nn - 18)) for nn in hk_ext_n]

    ax.semilogy(hk_n, hk_ms, "o-", color="#ef4444", lw=2.3, ms=6.5, label="Exact Held–Karp DP O(n² 2ⁿ) (measured)")
    ax.semilogy(hk_ext_n, hk_ext_ms, "--", color="#ef4444", lw=1.6, alpha=0.75, label="Held–Karp O(n² 2ⁿ) extrapolation (OOM≥24)")
    ax.semilogy(ns, [r["solvers"]["RHC_S3_Prime"]["gpu_relax_mean_ms"] for r in rows],
                "s-", color="#f472b6", lw=2.1, ms=6, label="RHC S³ Prime GPU (O(1) ~640 ms flat)")
    ax.semilogy(ns, [r["solvers"]["Classic_Real"]["gpu_relax_mean_ms"] for r in rows],
                "d-.", color="#22c55e", lw=1.9, ms=5.5, label="Classic Real GPU (~518 ms flat)")
    ax.semilogy(ns, [r["cpu_2opt_mean_ms"] for r in rows],
                "x:", color="#38bdf8", lw=1.9, ms=6, label="CPU 32-Start 2-Opt")

    ax.set_title("(c) Exponential Exact Cliff vs. Flat GPU Time")
    ax.set_xlabel("Number of Cities n")
    ax.set_ylabel("Mean Wall-Clock Time (ms, log scale)")
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "side_pnp_fig2_tsp_heldkarp_vs_s3.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    d3 = json.loads((LOG_DIR / "side_pnp_3sat_results.json").read_text(encoding="utf-8"))
    dt = json.loads((LOG_DIR / "side_pnp_tsp_results.json").read_text(encoding="utf-8"))
    make_fig1_3sat(d3)
    make_fig2_tsp(dt)


if __name__ == "__main__":
    main()
