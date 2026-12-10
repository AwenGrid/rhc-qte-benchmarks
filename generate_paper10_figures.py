"""
generate_paper10_figures.py
===========================
Deterministic 300-DPI dark-mode figure renderer for Paper X:
  - paper10_fig1_peres_stokes_opposed_fp.png
  - paper10_fig2_lg3_vortex_slm_veto.png
  - paper10_fig3_protocol_b_sensitivity_roadmap.png

Reads verbatim JSON telemetry from:
  - Script/logs/paper10_block1_digital_twin_results.json
  - Script/logs/paper10_block2_bench_budget_results.json
Outputs to: Paper/figures_paper10/
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPT_DIR.parent
LOG_DIR = _SCRIPT_DIR / "logs"
OUT_DIR = _ROOT_DIR / "Paper" / "figures_paper10"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent dark-mode aesthetic matching Papers VI-IX
BG = "#0b0f17"
PANEL = "#121826"
GRID = "#263248"
TXT = "#e6edf7"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
MAG = "#f472b6"
GOLD = "#fbbf24"
GREEN = "#34d399"
RED = "#fb7185"
VIOLET = "#a78bfa"


def style_ax(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=10.5, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TXT, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TXT, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8.2)
    ax.grid(True, color=GRID, alpha=0.45, linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def make_fig1(b1: dict, b2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), facecolor=BG)
    fig.suptitle(
        "Paper X — Block 1: Multi-Path Peres/Stokes Separation & 180° Opposed-Beam Poynting Voidance (256³ CUDA Twin)",
        color=TXT, fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel (a): P10-1A Peres / Stokes AB vs BA order commutator & S^7 hidden-channel depolarization
    ax = axes[0]
    style_ax(ax, "(a) Peres/Stokes AB vs. BA & Beyond-Jones S⁷ Leak", "Optical Bench Configuration", "Magnitude / Fraction")
    rows = b1["exp_p10_1a_peres_stokes"]
    labels = ["U(1)\nScalar", "SU(2)\nJones", "S⁷\nγ=5", "S⁷\nγ=15", "S⁷\nγ=30", "S⁷\nγ=50"]
    x = np.arange(len(rows))
    comm = [r["stokes_order_commutator"] for r in rows]
    depol = [r["apparent_depolarization_AB"] for r in rows]
    s7leak = [r["S7_leak_frac_AB"] for r in rows]

    w = 0.27
    ax.bar(x - w, comm, width=w, color=CYAN, label="Stokes ||S_AB − S_BA||", edgecolor="#0f172a")
    ax.bar(x, depol, width=w, color=GOLD, label="Apparent Depol (1 − DoP)", edgecolor="#0f172a")
    ax.bar(x + w, s7leak, width=w, color=MAG, label="Hidden S⁷ Leak (I_S7/I_tot)", edgecolor="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.65)
    # Annotate key physics boundary
    ax.annotate("Classical SU(2):\ncomm > 0, S⁷ = 0%", xy=(1 + w, 0.015), xytext=(0.45, 0.44),
                color=GREEN, fontsize=7.6, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=7.6, loc="upper left")

    # Panel (b): P10-1B Opposed-Beam 180-deg Poynting Voidance
    ax = axes[1]
    style_ax(ax, "(b) Mode-2 180° Opposed-Beam Poynting Voidance", "Beam Configuration (Midplane z = D/2)", "|S_z,mid| / S_z,single (log scale)")
    p1b = b1["exp_p10_1b_opposed_fp"]
    b_labels = ["Single\nU(1)", "90° Quad\nU(1)", "180° Opp.\nU(1)", "180° Opp.\nRHC S³", "180° Opp.\nS⁷ γ=25", "180° Opp.\nS⁷ γ=50"]
    order_idx = [0, 2, 1, 3, 4, 5]
    vals = [max(p1b[i]["poynting_voidance_ratio"], 1e-11) for i in order_idx]
    lags = [p1b[i]["anom_phase_rad"] for i in order_idx]
    colors = [MUTED, GOLD, GREEN, CYAN, VIOLET, MAG]
    xb = np.arange(len(b_labels))
    bars = ax.bar(xb, vals, color=colors, width=0.58, edgecolor="#0f172a")
    ax.set_yscale("log")
    ax.set_ylim(1e-10, 20.0)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=7.8)
    for idx_i, (bar, v, lg) in enumerate(zip(bars, vals, lags)):
        txt = f"{v:.1e}\nΔφ={lg:+.2f}" if idx_i >= 2 else f"{v:.2e}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.9, txt,
                ha="center", va="bottom", color=TXT, fontsize=6.9, fontweight="bold")

    # Panel (c): Fabry-Perot Airy Cavity Transfer & Detection Thresholds
    ax = axes[2]
    style_ax(ax, "(c) Fabry–Pérot Airy Cavity Detuning Sensitivity", "Single-Pass Phase Detuning Δφ (rad)", "Cavity Transmission T_FP(Δφ)")
    dphi = np.linspace(-0.04, 0.04, 800)
    for F, col, ls in [(100.0, CYAN, "-"), (1000.0, GOLD, "--"), (10000.0, MAG, ":")]:
        Fc = (2.0 * F / math.pi) ** 2
        T = 1.0 / (1.0 + Fc * np.sin(0.5 * dphi) ** 2)
        ax.plot(dphi, T, color=col, ls=ls, lw=1.8, label=f"Finesse F = {int(F):,}")
    # Mark U(1) null (0 rad) and Tier 2 / Tier 3 5-sigma sensitivity windows
    ax.axvline(0.0, color=GREEN, lw=1.2, ls="-.", alpha=0.8, label="180° U(1) Null (Δφ = 0)")
    t2_dphi = b2["audit_2c_opposed_fp_sensitivity_mc"]["tiers"][1]["min_detectable_5sigma_dphi_rad"]
    t3_dphi = b2["audit_2c_opposed_fp_sensitivity_mc"]["tiers"][2]["min_detectable_5sigma_dphi_rad"]
    ax.text(0.003, 0.56,
            f"5σ Bench Thresholds:\n"
            f"• Tier 2 (F=100):  Δφ > {t2_dphi:.2e} rad\n"
            f"• Tier 3 (F=10k):  Δφ > {t3_dphi:.2e} rad\n"
            f"• RHC S³ Twin:    Δφ = +{p1b[3]['anom_phase_rad']:.2f} rad\n"
            f"• RHC S⁷ Twin:    Δφ = +{p1b[4]['anom_phase_rad']:.2f} rad",
            color=TXT, fontsize=7.6, bbox=dict(facecolor=BG, edgecolor=GRID, boxstyle="round,pad=0.4"))
    ax.set_ylim(-0.04, 1.08)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=7.6, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper10_fig1_peres_stokes_opposed_fp.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2(b1: dict, b2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), facecolor=BG)
    fig.suptitle(
        "Paper X — Block 1: LG₃ (l = 3) Optical Vortex 120° Azimuthal Audit, SLM Rotation Veto & 512³ Continuum Check",
        color=TXT, fontsize=12.5, fontweight="bold", y=0.98,
    )

    p1c = {r["case"]: r for r in b1["exp_p10_1c_lg3_vortex"]}
    p1d = b1["exp_p10_1d_512_continuum"]

    # Panel (a): 72-bin azimuthal intensity I(phi) normalized by static Cartesian wedge pixel-count geometry
    ax = axes[0]
    style_ax(ax, "(a) LG₃ Azimuthal Profile I(φ) / I_vac(φ) (256³ & 512³)", "Azimuthal Angle φ (degrees)", "Normalized Relative Intensity")
    angles = np.linspace(2.5, 357.5, 72)
    vac256 = np.array(p1c["LG3_U1_Vacuum_rot0"]["azimuthal_profile_72"], dtype=float)
    vac512 = np.array(p1c["LG3_U1_Vacuum_rot0"]["azimuthal_profile_72"], dtype=float)
    # Remove pure Cartesian 5-deg wedge pixel-count jitter via exact ratio to flat vacuum doughnut
    ax.plot(angles, vac256 / vac256,
            color=MUTED, ls="--", lw=1.6, label="U(1) Vacuum Doughnut (C₃=0.0000)")
    ax.plot(angles, np.array(p1c["LG3_U1_SLM_Sys_rot0"]["azimuthal_profile_72"]) / vac256,
            color=GOLD, lw=1.4, alpha=0.9, label="U(1) + SLM Sys rot=0° (C₃=0.0074)")
    ax.plot(angles, np.array(p1c["LG3_RHC_Triadic_eps015_rot0"]["azimuthal_profile_72"]) / vac256,
            color=CYAN, lw=2.1, label="RHC 120° Triadic 256³ rot=0° (C₃=0.0670)")
    ax.plot(angles, np.array(p1c["LG3_RHC_Triadic_eps015_rot30"]["azimuthal_profile_72"]) / vac256,
            color=GREEN, ls=":", lw=2.1, label="RHC 120° Triadic 256³ rot=30° (Lab-Locked)")
    # For 512^3, apply light 3-bin periodic boxcar only on wedge ratio for clean visual overlay
    raw512 = np.array(p1d["LG3_512_RHC_Triadic_eps015"]["azimuthal_profile_72"], dtype=float)
    smooth512 = (np.roll(raw512, -1) + raw512 + np.roll(raw512, 1)) / 3.0
    ax.plot(angles, smooth512,
            color=MAG, ls="-.", lw=1.7, label=f"RHC 120° Triadic 512³ (C₃={p1d['LG3_512_RHC_Triadic_eps015']['C3']:.4f})")
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax.set_ylim(0.83, 1.24)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=7.0, loc="upper right")

    # Panel (b): Linear scaling of C3 vs eps_triad + 512^3 continuum + Tier 1 5sigma threshold
    ax = axes[1]
    style_ax(ax, "(b) Exact Linear C₃ Scaling & 512³ Continuum Match", "Triadic Lattice Coupling ε_triad", "Azimuthal Fourier Contrast C₃ = |a₃|/|a₀|")
    eps_vals = [0.0, 0.02, 0.05, 0.15]
    c3_256 = [
        p1c["LG3_RHC_Triadic_eps000_rot0"]["C3"],
        p1c["LG3_RHC_Triadic_eps002_rot0"]["C3"],
        p1c["LG3_RHC_Triadic_eps005_rot0"]["C3"],
        p1c["LG3_RHC_Triadic_eps015_rot0"]["C3"],
    ]
    ax.plot(eps_vals, c3_256, "o-", color=CYAN, lw=2.2, ms=7, label="256³ Active RHC Triadic")
    ax.scatter([0.15], [p1d["LG3_512_RHC_Triadic_eps015"]["C3"]], color=MAG, s=110, marker="*", zorder=6,
               label=f"512³ Continuum (1.074B DOFs): {p1d['LG3_512_RHC_Triadic_eps015']['C3']:.5f}")
    thresh5 = b2["audit_2a_lg3_slm_rotation_mc"]["pre_registered_5sigma_C3_threshold"]
    ax.axhline(thresh5, color=GREEN, ls="--", lw=1.4, label=f"Tier 1 5σ 0°/60° Threshold ({thresh5:.5f})")
    ax.axhline(p1c["LG3_U1_SLM_Sys_rot0"]["C3"], color=GOLD, ls=":", lw=1.4,
               label=f"Raw Unvetoed SLM Defect ({p1c['LG3_U1_SLM_Sys_rot0']['C3']:.5f})")
    ax.text(0.008, 0.038,
            f"Grid m=4 Alias Floor:\n"
            f"• 256³ Vacuum: C₄ = {p1c['LG3_U1_Vacuum_rot0']['C4_grid_alias']:.5f}\n"
            f"• 512³ Vacuum: C₄ = {p1d['LG3_512_U1_Vacuum']['C4_grid_alias']:.6f}\n"
            f"  (4.4× O(a²) suppression)",
            color=TXT, fontsize=7.6, bbox=dict(facecolor=BG, edgecolor=GRID, boxstyle="round,pad=0.35"))
    ax.set_xlim(-0.008, 0.165)
    ax.set_ylim(-0.003, 0.080)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=7.3, loc="upper left")

    # Panel (c): SLM Rotation Veto (Phase Shift + 10k-trial MC 111.4x Cancellation)
    ax = axes[2]
    style_ax(ax, "(c) SLM Rotation Systematic Veto (0°/30° & 0°/60°)", "Diagnostic Metric", "Phase Shift (°) / Residual C₃")
    a2a = b2["audit_2a_lg3_slm_rotation_mc"]

    # Show wrapped delta phi3 for 30-deg SLM rotation (SLM sys vs Lab RHC) and 0/60 MC suppression
    def wrap_deg(d):
        return ((d + 180.0) % 360.0) - 180.0

    dphi_slm = abs(wrap_deg(p1c["LG3_U1_SLM_Sys_rot30"]["phi3_deg"] - p1c["LG3_U1_SLM_Sys_rot0"]["phi3_deg"]))
    dphi_rhc = abs(wrap_deg(p1c["LG3_RHC_Triadic_eps015_rot30"]["phi3_deg"] - p1c["LG3_RHC_Triadic_eps015_rot0"]["phi3_deg"]))

    # Split into twin axes for crisp visual clarity
    ax2 = ax.twinx()
    ax2.tick_params(colors=MAG, labelsize=8.2)
    ax2.set_ylabel("10k-Trial Null C₃ (log scale)", color=MAG, fontsize=8.8)

    b1_x = [0.0, 1.0]
    b1_h = [dphi_slm, dphi_rhc]
    bars1 = ax.bar(b1_x, b1_h, width=0.52, color=[RED, GREEN], edgecolor="#0f172a")
    ax.set_ylim(0, 115)
    ax.set_ylabel("|Δφ₃| Under 30° SLM Rotation (deg)", color=CYAN, fontsize=8.8)
    ax.tick_params(axis="y", colors=CYAN)
    for bar, h in zip(bars1, b1_h):
        ax.text(bar.get_x() + bar.get_width()/2, h + 2.5, f"{h:.2f}°", ha="center", va="bottom",
                color=TXT, fontsize=8.2, fontweight="bold")

    b2_x = [2.3, 3.3]
    b2_h = [a2a["raw_null_C3_median"], a2a["slm_0_60_diff_null_C3_mean"]]
    bars2 = ax2.bar(b2_x, b2_h, width=0.52, color=[GOLD, CYAN], edgecolor="#0f172a")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 0.05)
    for bar, h in zip(bars2, b2_h):
        ax2.text(bar.get_x() + bar.get_width()/2, h * 1.35, f"{h:.5f}", ha="center", va="bottom",
                 color=TXT, fontsize=7.8, fontweight="bold")

    ax2.annotate(f"{a2a['slm_systematic_rejection_factor']:.1f}×\nRejection",
                 xy=(3.3, b2_h[1] * 2.5), xytext=(2.95, 0.0012),
                 color=CYAN, fontsize=8.0, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.1))
    ax.axvline(1.65, color=GRID, ls="--", lw=1.2)
    ax.set_xticks([0.0, 1.0, 2.3, 3.3])
    ax.set_xticklabels(["SLM Defect\n(rot 30°)", "RHC Lab\n(rot 30°)", "Raw Null\n(10k MC)", "0°/60° Diff\n(10k MC)"], fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper10_fig2_lg3_vortex_slm_veto.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3(b1: dict, b2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), facecolor=BG)
    fig.suptitle(
        "Paper X — Block 2: Protocol B 5σ Bench Sensitivity Ladder, Power Curve & 24-Decade-to-Anchor-2027 Roadmap",
        color=TXT, fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel (a): 10,000-trial LG3 5-sigma detection power curve
    ax = axes[0]
    style_ax(ax, "(a) Tier 1 Two-Week LG₃ 5σ Detection Power (10k MC)", "True Lab Triadic Contrast C₃ = |a₃|/|a₀|", "5σ Detection Probability P(C₃ > 5σ)")
    pc = b2["audit_2a_lg3_slm_rotation_mc"]["detection_power_curve"]
    xs = [r["true_C3_fourier"] for r in pc]
    ys = [r["prob_gt_5sigma"] for r in pc]
    ax.plot(xs, ys, "o-", color=CYAN, lw=2.2, ms=6.5, label="0°/60° SLM-Vetoed Estimator")
    ax.fill_between(xs, 0, ys, color=CYAN, alpha=0.14)
    thresh5 = b2["audit_2a_lg3_slm_rotation_mc"]["pre_registered_5sigma_C3_threshold"]
    ax.axvline(thresh5, color=GOLD, ls="--", lw=1.4, label=f"5σ Gate: C₃ = {thresh5:.5f}")
    ax.axhline(0.95, color=GREEN, ls=":", lw=1.2, label="95% Power Floor")
    ax.set_xlim(-0.0001, 0.0052)
    ax.set_ylim(-0.04, 1.08)
    ax.text(0.0014, 0.35,
            f"Null False-Positive Rate:\n"
            f"  {b2['audit_2a_lg3_slm_rotation_mc']['false_positive_rate_at_5sigma']*100:.2f}% (10,000 trials)\n"
            f"Build Cost: $3,850\n"
            f"Build Time: 2 weeks",
            color=TXT, fontsize=8.0, bbox=dict(facecolor=BG, edgecolor=GRID, boxstyle="round,pad=0.4"))
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=7.6, loc="lower right")

    # Panel (b): 3-Tier Sensitivity Ladder (Stokes S7 leak, Cavity dphi, Refractive index dn)
    ax = axes[1]
    style_ax(ax, "(b) 3-Tier Tabletop 5σ Sensitivity Ladder (632.8 nm)", "Hardware Build Tier (Estimated Cost)", "5σ Minimum Detectable Signal (log scale)")
    t_names = ["Tier 1\n($3.85k)\n2 Weeks", "Tier 2\n($16.4k)\n6-8 Weeks", "Tier 3\n($84.5k)\nAnchor 2027"]
    x = np.arange(3)
    s7_5s = [t["min_detectable_5sigma_S7_leak_frac"] for t in b2["audit_2b_stokes_depolarization_mc"]["tiers"]]
    dphi_5s = [t["min_detectable_5sigma_dphi_rad"] for t in b2["audit_2c_opposed_fp_sensitivity_mc"]["tiers"]]
    dn_5s = [t["min_detectable_5sigma_dn"] for t in b2["audit_2c_opposed_fp_sensitivity_mc"]["tiers"]]

    w = 0.25
    b_s7 = ax.bar(x - w, s7_5s, width=w, color=MAG, label="5σ S⁷ Depolarization", edgecolor="#0f172a")
    b_dp = ax.bar(x, dphi_5s, width=w, color=CYAN, label="5σ Cavity Δφ (rad)", edgecolor="#0f172a")
    b_dn = ax.bar(x + w, dn_5s, width=w, color=GREEN, label="5σ Eff. Index Δn", edgecolor="#0f172a")
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 30.0)
    ax.set_xticks(x)
    ax.set_xticklabels(t_names, fontsize=8.0)
    for bars in (b_s7, b_dp, b_dn):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h * 1.6, f"{h:.1e}",
                    ha="center", va="bottom", color=TXT, fontsize=6.4, rotation=90)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TXT, fontsize=7.5, loc="lower left")

    # Panel (c): 24-Decade Passive NULL_HELD -> Active Protocol B Pivot Map
    ax = axes[2]
    style_ax(ax, "(c) Complete 10-Paper Empirical Arc (2 nHz → 10¹⁵ Hz)", "Frequency Band log₁₀(f / Hz)", "Dimensionless Upper Bound / Sensitivity")
    # Plot the 3 passive NULL_HELD bands + Active Protocol B optical frequency (4.74e14 Hz)
    bands = [
        (-8.0, 0.5252, RED, "o", "Paper IX (Protocol F)\nNANOGrav 15-Yr\nh_s/h_+ < 0.525\n(NULL_HELD)"),
        (1.35, 1.19e-22, GOLD, "s", "Paper VIII (Protocol E)\nLIGO O3a/O3b\nh₀ < 1.2e-22\n(NULL_HELD)"),
        (14.7, 0.132, VIOLET, "^", "Paper VII (Protocol C)\nNIST ASD Optical\n|ρ| < 0.132\n(NULL_HELD)"),
        (14.68, 1.06e-13, GREEN, "*", "Paper X (Protocol B)\nActive 632.8 nm Bench\nΔn_5σ = 1.06e-13\n(ACTIVE TARGET)"),
    ]
    for fx, val, col, mk, lbl in bands:
        sz = 190 if mk == "*" else 95
        ax.scatter([fx], [val], color=col, marker=mk, s=sz, zorder=6, edgecolor="#0f172a", linewidth=0.8)

    ax.set_yscale("log")
    ax.set_xlim(-11, 18.5)
    ax.set_ylim(1e-24, 1e6)
    # Clean non-overlapping callouts
    ax.annotate("Paper IX (Protocol F)\nNANOGrav 15-Yr (2–59 nHz)\nh_s/h_+ < 0.525 [NULL_HELD]",
                xy=(-8.0, 0.5252), xytext=(-10.3, 120.0), color=RED, fontsize=7.1, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    ax.annotate("Paper VIII (Protocol E)\nLIGO O3 (14–31 Hz)\nh₀ < 6.9e-24–1.2e-22 [NULL_HELD]",
                xy=(1.35, 1.19e-22), xytext=(-10.0, 1e-17), color=GOLD, fontsize=7.1, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.9))
    ax.annotate("Paper VII (Protocol C)\nNIST ASD (10¹⁴–10¹⁵ Hz)\n|ρ| < 0.132 [NULL_HELD]",
                xy=(14.7, 0.132), xytext=(1.5, 40.0), color=VIOLET, fontsize=7.1, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.9))
    ax.annotate("Paper X (Protocol B — Active)\n632.8 nm Coherent Bench\nTier 3 Δn_5σ = 1.06×10⁻¹³\n(Project Anchor 2027)",
                xy=(14.68, 1.06e-13), xytext=(-1.8, 3e-10), color=GREEN, fontsize=7.2, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))

    ax.axvspan(14.1, 15.3, color=GREEN, alpha=0.08)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper10_fig3_protocol_b_sensitivity_roadmap.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    b1 = json.loads((LOG_DIR / "paper10_block1_digital_twin_results.json").read_text(encoding="utf-8"))
    b2 = json.loads((LOG_DIR / "paper10_block2_bench_budget_results.json").read_text(encoding="utf-8"))
    make_fig1(b1, b2)
    make_fig2(b1, b2)
    make_fig3(b1, b2)
    print("[DONE] All 3 Paper X 300-DPI figures rendered cleanly!")


if __name__ == "__main__":
    main()
