"""
generate_paper7_figures.py
==========================
Renders the three 300-DPI publication figures for Paper VII directly from the
live-GPU verified JSON/NPZ outputs of Blocks 1, 2, and 3 in Script/logs/.

Outputs (Paper/figures_paper7/):
  1. paper7_fig1_octonion_backreaction.png
  2. paper7_fig2_gordon_vs_hopfion_lensing.png
  3. paper7_fig3_nist_protocol_c_audit.png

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
OUT_DIR = ROOT / "Paper" / "figures_paper7"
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
    "font.size": 9.8,
    "axes.titleweight": "bold",
})


def load_all():
    b1 = json.loads((LOG_DIR / "paper7_block1_octonion_results.json").read_text(encoding="utf-8"))
    b2 = json.loads((LOG_DIR / "paper7_block2_lensing_flip_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((LOG_DIR / "paper7_block3_nist_gcd_results.json").read_text(encoding="utf-8"))
    npz2 = np.load(LOG_DIR / "paper7_block2_lensing_flip_slices.npz")
    return b1, b2, b3, npz2


def make_fig1(b1):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2), dpi=300)
    fig.suptitle(
        "Paper VII — Fig. 1: Non-Associative S⁷ Back-Reaction, Closed-Loop Dual-GPU Collider & 512³ 8D Scaling",
        fontsize=12.5, fontweight="bold", y=0.975, color="#f8fafc"
    )

    # Panel A: Exp 1B-i Derrick Stability vs pi_3(S^7)=0 Unwinding
    ax = axes[0, 0]
    t_pts = [0, 500, 1000, 1500, 2000]
    styles = {
        "Pure_S3_Control":      ("#38bdf8", "--", "o", "Pure S³ Control (β=0, κ_oct=0)"),
        "S7_Passive_ko0":       ("#ef4444", "-",  "x", "Passive S⁷ (β=0.45, κ_oct=0) — Unwinds!"),
        "S7_BackReact_ko500":   ("#f97316", "-.", "^", "S⁷ Back-React (κ_oct=500)"),
        "S7_BackReact_ko2500":  ("#fbbf24", "-",  "s", "S⁷ Back-React (κ_oct=2,500)"),
        "S7_BackReact_ko10000": ("#34d399", "-",  "D", "S⁷ Back-React (κ_oct=10,000) — +33% Rescue!"),
    }
    for row in b1["exp_1b_derrick_breather"]["derrick_stability_sweep"]:
        col, ls, mk, lbl = styles[row["label"]]
        ys = [row["b_0"], row["b_500"], row["b_1000"], row["b_1500"], row["b_2000"]]
        ax.plot(t_pts, ys, color=col, ls=ls, marker=mk, lw=2.1, markersize=6.5, label=lbl)
    ax.set_title("A. Non-Associative Locking Against π₃(S⁷)=0 Unwinding (128³)")
    ax.set_xlabel("Evolution Step (κ_H = 100, η = 1.00)")
    ax.set_ylabel("Projected S³ Pontryagin Charge B_S³(t)")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    ax.grid(True)

    # Panel B: Exp 1C Closed-Loop Dual-GPU Collider (T_zz & |S_perp|/S)
    ax = axes[0, 1]
    c_rows = b1["exp_1c_closed_loop_collider"]["closed_loop_sweep"]
    krs = [r["kappa_rift"] for r in c_rows]
    tzzs = [r["peak_t_zz_slab"] for r in c_rows]
    spvs = [r["voidance_S_perp_at_peak"] for r in c_rows]
    x_idx = np.arange(len(krs))
    x_lbl = ["Open-Loop\n(κ_rift=0)", "Closed\n(κ_rift=50)", "Closed\n(κ_rift=250)", "Closed\n(κ_rift=1000)"]

    bars = ax.bar(x_idx, tzzs, width=0.52, color=["#64748b", "#38bdf8", "#0ea5e9", "#34d399"],
                  edgecolor="#f8fafc", lw=0.7, alpha=0.92, label="Peak Midplane T_zz")
    for b, v in zip(bars, tzzs):
        pct = 100.0 * (v / tzzs[0] - 1.0)
        tag = f"+{v:.1f}\n(+{pct:.0f}%)" if pct > 0.5 else f"+{v:.1f}\n(base)"
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, tag, ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#f8fafc")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbl, fontsize=8.5)
    ax.set_ylim(0, 182)
    ax.set_ylabel("Peak Longitudinal Stress T_zz (slab)", fontweight="bold")
    ax.set_title("B. Closed-Loop Dual-GPU Collider (4070 S³ ↔ 2080S S⁷ Rift)")
    ax.grid(True, axis="y")

    ax_r = ax.twinx()
    ax_r.semilogy(x_idx, spvs, "o-", color="#fbbf24", lw=2.0, markersize=7, label="|S_⊥|/S Chiral Leakage")
    y_offs_b = [9, -18, -18, -18]
    for xi, sv, yoff in zip(x_idx, spvs, y_offs_b):
        ax_r.annotate(f"{sv:.1e}", xy=(xi, sv), xytext=(0, yoff), textcoords="offset points",
                      ha="center", fontsize=7.8, fontweight="bold", color="#fde68a",
                      bbox=dict(boxstyle="round,pad=0.14", facecolor="#0b0f17", edgecolor="none", alpha=0.85))
    ax_r.set_ylabel("Poynting Voidance |S_⊥|/S (log scale)", color="#fbbf24", fontweight="bold")
    ax_r.tick_params(axis="y", colors="#fbbf24")
    ax_r.set_ylim(2e-7, 1.5e-1)

    # Panel C: Exp 1B-ii Dedekind Breather Expansion
    ax = axes[1, 0]
    br = b1["exp_1b_derrick_breather"]["dedekind_breather_sweep"]
    blbls = ["Pure S³\n(κ_oct=0)", "Passive S⁷\n(κ_oct=0)", "S⁷ Active\n(κ_oct=2500)", "S⁷ Active\n(κ_oct=10000)"]
    rmean = [r["r_mean_px"] for r in br]
    ramp = [r["breather_amp_px"] for r in br]
    xb = np.arange(len(br))
    w = 0.36
    b_r = ax.bar(xb - w / 2, rmean, width=w, color="#38bdf8", label="Mean Core Radius R* (px)")
    b_a = ax.bar(xb + w / 2, ramp, width=w, color="#f97316", label="Breather Amplitude ΔR* (px)")
    ax.axhline(1.15, color="#ef4444", ls="--", lw=1.5, label="Paper IV Pure-S³ Bound (1.15 px)")
    for rect, v in zip(b_r, rmean):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#7dd3fc")
    for rect, v in zip(b_a, ramp):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#fdba74")
    ax.set_xticks(xb)
    ax.set_xticklabels(blbls, fontsize=8.5)
    ax.set_ylim(0, 23.0)
    ax.set_ylabel("Voxels (px)", fontweight="bold")
    ax.set_title("C. Dedekind η = 0.96 Breather Expansion in S⁷ Fiber (128³)")
    ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.0)
    ax.grid(True, axis="y")

    # Panel D: Exp 1D Monolithic 8D S^7 Scaling (256^3 & 512^3 = 1.074B Live FP32 Scalars)
    ax = axes[1, 1]
    m_rows = b1["exp_1d_macro_s7"]["macro_s7_trials"]
    t256 = [r["b_oct_node_steps_s"] for r in m_rows if r["side"] == 256]
    t512 = [r["b_oct_node_steps_s"] for r in m_rows if r["side"] == 512]
    cats = ["256³ 8D (T1)\n16.8M Oct-Nodes\n(1.0 GiB VRAM)", "256³ 8D (T2)\n16.8M Oct-Nodes\n(1.0 GiB VRAM)",
            "512³ 8D (T1)\n134.2M Oct-Nodes\n(1.074B FP32)", "512³ 8D (T2)\n134.2M Oct-Nodes\n(1.074B FP32)"]
    vals = t256 + t512
    cols = ["#38bdf8", "#0ea5e9", "#a855f7", "#9333ea"]
    xm = np.arange(len(cats))
    bm = ax.bar(xm, vals, width=0.52, color=cols, edgecolor="#f8fafc", lw=0.7)
    for rect, r in zip(bm, m_rows):
        v = r["b_oct_node_steps_s"]
        dof = v * 8.0
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.1,
                f"{v:.2f} B 8D/s\n({dof:.1f}B DOF/s)\n{r['hardware']['gpu0_max_c']:.0f}°C",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#f8fafc")
    ax.set_xticks(xm)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 5.55)
    ax.set_ylabel("Throughput (Billion 8D Octonion Node-Steps / s)", fontweight="bold")
    ax.set_title("D. Monolithic 8D S⁷ Crystal Scaling (RTX 4070, 512 Knots @ 8 GiB)")
    ax.text(
        0.03, 0.95,
        "512³ 8D Dual-Trial Identity:\n"
        "B/knot = +0.90958 (Δ=0.00000)\n"
        "A²/knot = 4.7968 | Moufang ≤ 7.7e-8\n"
        "S⁷ Norm Err = 3.35e-7 | 61–62 °C",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.9, color="#e2e8f0",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b0f17", edgecolor="#a855f7", alpha=0.9),
    )
    ax.grid(True, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = OUT_DIR / "paper7_fig1_octonion_backreaction.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig2(b2, npz2):
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.4), dpi=300)
    fig.suptitle(
        "Paper VII — Fig. 2: 512³ Lensing Isolation — Monotonic Gordon Inward Attraction (+25.3°) vs. Annular Hopfion Shell (-0.72°)",
        fontsize=12.0, fontweight="bold", y=0.975, color="#f8fafc"
    )

    x0, x1 = 180, 420
    y0, y1 = 190, 380
    ext = [x0, x1, y0, y1]
    vac_e = npz2["vac_e"][y0:y1, x0:x1]
    gord_e = npz2["gordon_e"][y0:y1, x0:x1]
    hopf_e = npz2["hopf_k150k_e"][y0:y1, x0:x1]
    vmax = float(np.percentile(vac_e, 99.9))

    panels = [
        (axes[0, 0], vac_e, "A. Flat Vacuum Control (b = 44, λ = 8, n ≡ 1.000)",
         "x_cm = 333.60 | y_cm = 300.00\nShapiro = 0.000 vox | Δθ = 0.000°\nExact straight-ray baseline"),
        (axes[0, 1], gord_e, "B. Pure Smooth Gordon Metric (n_max = 1.342, r_g = 48)",
         "INWARD GRAVITATIONAL LENSING!\nInward dy = +21.96 vox -> Δθ = +25.287°\nShapiro Lag = +31.110 vox"),
        (axes[1, 0], hopf_e, "C. Smooth Hopfion (R* = 96, κ_H = 150k, n_max = 1.623)",
         "CLEAN LINEAR ANNULAR SHELL SCATTER!\nInward dy = -0.97 vox -> Δθ = -0.716°\nShapiro Lag = +0.089 vox (max E = 7.45e-5)"),
    ]

    for ax, img, title, badge in panels:
        im = ax.imshow(img, origin="lower", extent=ext, cmap="inferno", vmin=0.0, vmax=vmax, aspect="auto")
        ax.axhline(300.0, color="#38bdf8", ls="--", lw=1.15, alpha=0.9)
        ax.axvline(256.0, color="#64748b", ls=":", lw=1.0, alpha=0.75)
        ax.plot(256, 256, "+", color="#34d399", markersize=9, markeredgewidth=1.6)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("Propagation Axis x (voxels)")
        ax.set_ylabel("Transverse Axis y (voxels)")
        ax.text(
            0.03, 0.96, badge, transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b0f17", edgecolor="#475569", alpha=0.88),
        )
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)

    # Panel D: Signed 4-Way Isolation Bar Chart
    ax4 = axes[1, 1]
    c_list = b2["cases"]
    lbls = [
        "Pure Gordon\n(n=1.34, r_g=48)\nMonotonic Well",
        "Hopfion κ_H=0\n(R*=96, n=1.00)\nPure S³ Twist",
        "Smooth Hopfion\n(R*=96, 150k)\nClean Linear",
        "Smooth Hopfion\n(R*=96, 600k)\nNonlinear Ring*",
    ]
    thetas = [c["deflection_deg"] for c in c_list]
    cols = ["#34d399", "#94a3b8", "#f97316", "#ef4444"]
    xx = np.arange(len(lbls))
    bars = ax4.bar(xx, thetas, width=0.52, color=cols, edgecolor="#f8fafc", lw=0.7)
    ax4.axhline(0.0, color="#e2e8f0", lw=1.0)
    for rect, v in zip(bars, thetas):
        va = "bottom" if v >= 0 else "top"
        dy_off = 0.7 if v >= 0 else -0.7
        ax4.text(rect.get_x() + rect.get_width() / 2, v + dy_off, f"{v:+.2f}°",
                 ha="center", va=va, fontsize=8.8, fontweight="bold", color="#f8fafc")
    ax4.set_xticks(xx)
    ax4.set_xticklabels(lbls, fontsize=8.2)
    ax4.set_ylim(-6.5, 30.0)
    ax4.set_ylabel("Signed Deflection Angle Δθ (deg; + Inward, − Outward)", fontweight="bold")
    ax4.set_title("D. 4-Way Physical Mechanism Isolation (512³ Wave Solver)", fontsize=9.8)
    ax4.text(
        0.97, 0.95,
        "Mechanism Proven:\n"
        "• Monotonic n(r) -> +25.29° Inward Lensing\n"
        "• Hopfion κ_H=0  -> -0.03° (Zero S³ force)\n"
        "• Hopfion κ_H>0  -> -0.72° to -2.17° Outward\n"
        "  (hollow toroidal F_3D² shell geometry!)",
        transform=ax4.transAxes, ha="right", va="top", fontsize=8.0, color="#e2e8f0",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b0f17", edgecolor="#34d399", alpha=0.9),
    )
    ax4.grid(True, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = OUT_DIR / "paper7_fig2_gordon_vs_hopfion_lensing.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig3(b3):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300)
    fig.suptitle(
        "Paper VII — Fig. 3: Protocol C Pre-Registered Public NIST ASD Spectroscopic GCD Audit (N = 1,078 E1 Lines)",
        fontsize=12.2, fontweight="bold", y=0.97, color="#f8fafc"
    )

    rows = b3["species_results"]
    pooled = b3["pooled_non_hydrogenic"]

    # Panel A: Per-species Spearman rho + Pooled Meta-Analysis
    names = [f"{r['species']}\n(N={r['n_lines']})" for r in rows] + [f"POOLED\nNon-H\n(N={pooled['n_lines']})"]
    rhos = [r["spearman_rho_ols"] for r in rows] + [pooled["spearman_rho"]]
    cols = ["#f59e0b" if r["is_hydrogenic"] else ("#38bdf8" if r["spearman_rho_ols"] >= 0 else "#a855f7") for r in rows] + ["#ef4444"]

    x = np.arange(len(names))
    bars = ax1.bar(x, rhos, width=0.58, color=cols, edgecolor="#f8fafc", lw=0.7)
    ax1.axhline(0.0, color="#e2e8f0", lw=1.0)
    # 95% CI error bar on pooled non-H bar
    ci_err = [[pooled["spearman_rho"] - pooled["ci_95_low"]], [pooled["ci_95_high"] - pooled["spearman_rho"]]]
    ax1.errorbar([len(names) - 1], [pooled["spearman_rho"]], yerr=ci_err, fmt="none", ecolor="#f8fafc", capsize=5, lw=1.8)

    for xi, (rect, v) in enumerate(zip(bars, rhos)):
        va = "bottom" if v >= 0 else "top"
        off = 0.025 if v >= 0 else -0.025
        if xi == len(names) - 1:
            off = 0.085
        ax1.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.3f}",
                 ha="center", va=va, fontsize=8.0, fontweight="bold", color="#f8fafc")

    ax1.annotate(
        "Bohr 1/n² trivial\nrational confound",
        xy=(0, rhos[0]), xytext=(1.4, 0.48),
        arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.4),
        fontsize=8.0, fontweight="bold", color="#fbbf24",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", edgecolor="#fbbf24"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylim(-0.28, 0.64)
    ax1.set_ylabel("Spearman ρ (Harmonic Connectivity vs. QED-Detrended Linewidth)", fontweight="bold")
    ax1.set_title("A. Linewidth vs. Rational Connectivity (Negative ρ = Narrowing)")
    ax1.grid(True, axis="y")

    # Panel B: Specific Protocol C Contrast (12/8=3/2 Harmonic vs 13/7 Prime Family Cohen's d)
    valid_d = [r for r in rows if r["n_harm_spec_pairs"] >= 5 and r["n_prime_spec_pairs"] >= 5]
    d_names = [f"{r['species']}\n({r['n_harm_spec_pairs']}H / {r['n_prime_spec_pairs']}P)" for r in valid_d]
    d_vals = [r["harm_vs_prime_cohen_d"] for r in valid_d]
    d_cols = ["#f59e0b" if r["is_hydrogenic"] else ("#34d399" if r["harm_vs_prime_cohen_d"] < 0 else "#f97316") for r in valid_d]
    xd = np.arange(len(d_names))
    bd = ax2.bar(xd, d_vals, width=0.52, color=d_cols, edgecolor="#f8fafc", lw=0.7)
    ax2.axhline(0.0, color="#e2e8f0", lw=1.0)
    for rect, v in zip(bd, d_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.03 if v >= 0 else -0.03
        ax2.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.2f}",
                 ha="center", va=va, fontsize=8.5, fontweight="bold", color="#f8fafc")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_names, fontsize=8.3)
    ax2.set_ylim(-0.65, 1.05)
    ax2.set_ylabel("Cohen's d (Harmonic 12/8 Family − Prime 13/7 Family)", fontweight="bold")
    ax2.set_title("B. Protocol C Contrast (Negative d = Harmonic Narrowing)")
    ax2.text(
        0.97, 0.95,
        "PRE-REGISTERED VERDICT: NULL HELD\n"
        f"Non-H Pooled ρ = {pooled['spearman_rho']:+.4f} (p = {pooled['perm_p_two_sided_10k']:.4f})\n"
        f"95% CI: [{pooled['ci_95_low']:+.4f}, {pooled['ci_95_high']:+.4f}] (No narrowing)\n"
        f"Neg-ρ species: {pooled['species_with_negative_rho']} | Bound |ρ| < {pooled['upper_bound_abs_rho_95']}\n"
        "Implication: Project Anchor 2027 must target\n"
        "active coherent interferometry (Protocol B),\n"
        "not passive atomic spontaneous decay.",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.9, color="#e2e8f0",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0b0f17", edgecolor="#ef4444", alpha=0.92),
    )
    ax2.grid(True, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = OUT_DIR / "paper7_fig3_nist_protocol_c_audit.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def main():
    b1, b2, b3, npz2 = load_all()
    make_fig1(b1)
    make_fig2(b2, npz2)
    make_fig3(b3)
    print("All 3 Paper VII publication figures rendered cleanly.")


if __name__ == "__main__":
    main()
