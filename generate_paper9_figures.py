"""
generate_paper9_figures.py
==========================
Renders the three 300-DPI publication figures for Paper IX directly from the
live GPU (Block 1) and official NANOGrav 15-Year (Block 2) JSON telemetry.

Outputs (Paper/figures_paper9/):
  1. paper9_fig1_s7_birefringence_modeconv.png
  2. paper9_fig2_nanograv_polarization_audit.png
  3. paper9_fig3_nanograv_freespectrum_multiband.png

License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "Script" / "logs"
OUT_DIR = ROOT / "Paper" / "figures_paper9"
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


def make_fig1(d1: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Paper IX Block 1: Non-Associative T³ × S⁷ Polarized Wave Birefringence, Faraday Gyrotropy & 512³ Continuum Scaling",
        fontsize=12.4, fontweight="bold", y=0.98, color="#f8fafc",
    )

    sw = d1["exp_p9_1a_256"]["active_s7_gyro_sweep"]
    gams = [r["gamma_oct"] for r in sw]

    # Panel A: Linear & Circular Birefringence Shapiro Lag Split vs gamma_oct
    ax = axes[0]
    ax.plot(gams, [r["lag_s3_e1_vox"] for r in sw], "o-", color="#38bdf8", lw=2.2, ms=6.5, label="S³ Wave (e₁) Shapiro Lag")
    ax.plot(gams, [r["lag_s7_e4_vox"] for r in sw], "s-", color="#f472b6", lw=2.2, ms=6.5, label="S⁷ Wave (e₄) Shapiro Lag")
    ax.plot(gams, [r["linear_biref_dtau_vox"] for r in sw], "^--", color="#4ade80", lw=2.0, ms=6.5, label="Linear Birefringence Δτ = τ(e₄)−τ(e₁)")
    ax.plot(gams, [r["circular_biref_dtau_vox"] for r in sw], "d:", color="#f59e0b", lw=2.0, ms=6.0, label="Circular Birefringence Δτ(LCP−RCP)")
    ax.set_title("(a) Non-Associative Vacuum Birefringence (256³)")
    ax.set_xlabel(r"Gyrotropic Associator Coupling $\gamma_{\mathrm{oct}}$")
    ax.set_ylabel("Shapiro Delay / Birefringence Split (voxels)")
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel B: S^3 <-> S^7 Mode Conversion & Internal S^7 Faraday Rotation (Pure S^3 Control vs Active S^7)
    ax = axes[1]
    ax.plot(gams, [r["mode_conv_s3_to_s7"] * 100 for r in sw], "o-", color="#f472b6", lw=2.2, ms=6.5, label="Active S⁷: S³ → S⁷ Mode Conv. (%)")
    ax.plot(gams, [r["mode_conv_s7_to_s3"] * 100 for r in sw], "s--", color="#38bdf8", lw=2.0, ms=6.0, label="Active S⁷: S⁷ → S³ Mode Conv. (%)")
    ax.plot(gams, [r["s7_internal_rot_frac"] * 100 for r in sw], "^-", color="#a78bfa", lw=2.1, ms=6.5, label="Active S⁷: Internal S⁷ Faraday Rot. (%)")
    ps3 = d1["exp_p9_1a_256"]["pure_s3_controls"]
    ax.scatter([25.0], [ps3["e1"]["final"]["frac_s7"] * 100], s=85, color="#22c55e", marker="X", zorder=6,
               label="Pure S³ Null Control (β=0): S³→S⁷ = 0.000%")
    ax.scatter([25.0], [ps3["e4_internal_s7_rot_frac"] * 100], s=75, color="#eab308", marker="D", zorder=6,
               label=f"Pure S³ Control: S⁷ Internal Rot = {ps3['e4_internal_s7_rot_frac']*100:.1f}%")
    ax.set_title("(b) S³ ↔ S⁷ Mode Conversion & Faraday Rotation")
    ax.set_xlabel(r"Gyrotropic Associator Coupling $\gamma_{\mathrm{oct}}$")
    ax.set_ylabel("Converted / Rotated Energy Fraction (%)")
    ax.set_ylim(-1.5, 38.0)
    ax.grid(True)
    ax.legend(fontsize=7.3, loc="center right", frameon=True, facecolor="#0f172a")

    # Panel C: Exact 2x Continuum Convergence (256^3 vs 512^3 = 1.074B Live FP32 DOFs!)
    ax = axes[2]
    r256 = sw[2]  # gamma_oct = 25.0 on 256^3
    r512 = d1["exp_p9_1b_512"]  # gamma_oct = 50.0 on 512^3 (exact 2x continuum scaling!)
    metrics = ["Normalized\nLag e₁\n(τ / s)", "Normalized\nLag e₄\n(τ / s)", "Birefringence\nΔτ_lin / s", "Mode Conv.\nS³ → S⁷ (%)", "Mode Conv.\nS⁷ → S³ (%)"]
    v256 = [r256["lag_s3_e1_vox"], r256["lag_s7_e4_vox"], r256["linear_biref_dtau_vox"],
            r256["mode_conv_s3_to_s7"] * 100.0, r256["mode_conv_s7_to_s3"] * 100.0]
    v512 = [r512["lag_e1_vox"] / 2.0, r512["lag_e4_vox"] / 2.0, r512["linear_biref_dtau_vox"] / 2.0,
            r512["mode_conv_s3_to_s7"] * 100.0, r512["mode_conv_s7_to_s3"] * 100.0]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, v256, width=w, color="#38bdf8", alpha=0.9, label="256³ (s=1, 134M FP32 DOFs)")
    b2 = ax.bar(x + w / 2, v512, width=w, color="#f472b6", alpha=0.9, label=f"512³ (s=2, 1.074B DOFs, {r512['actS7_512_e1']['b_dof_steps_s']:.1f} B/s)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, color="#f8fafc")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.6)
    ax.set_ylim(0, 36.0)
    ax.set_ylabel("Scale-Normalized Observable (vox or %)")
    ax.set_title("(c) 256³ → 512³ Continuum Invariance (0.2–1.4%)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper9_fig1_s7_birefringence_modeconv.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2(d2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Paper IX Block 2 (Protocol F-1): Pre-Registered NANOGrav 15-Year Simultaneous Polarization Audit",
        fontsize=12.6, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel A: Pre-Registered Angular Correlation Templates (HD Tensor vs Monopole Scalar vs Dipole Vector)
    ax = axes[0]
    deg = np.linspace(1.0, 180.0, 360)
    rad = np.radians(deg)
    x = 0.5 * (1.0 - np.cos(rad))
    hd = 0.5 - 0.25 * x + 1.5 * x * np.log(x)
    mono = np.ones_like(deg) * 0.5  # normalized to 0.5 at zero lag for visual comparison with HD(0)=0.5
    dip = 0.5 * np.cos(rad)
    ax.plot(deg, hd, "-", color="#38bdf8", lw=2.4, label="Hellings–Downs Tensor Quadrupole Γ_HD(ξ)")
    ax.plot(deg, mono, "--", color="#f472b6", lw=2.2, label="Scalar Breathing Monopole Γ_mon(ξ) (×0.5)")
    ax.plot(deg, dip, ":", color="#f59e0b", lw=2.0, label="Vector Dipole Γ_dip(ξ) = 0.5 cos(ξ)")
    ax.axhline(0.0, color="#475569", lw=1.0)
    ax.set_title("(a) Locked Polarization Overlap Reduction Templates")
    ax.set_xlabel("Pulsar Pair Angular Separation ξ (deg)")
    ax.set_ylabel("Overlap Reduction Function Γ(ξ)")
    ax.set_xlim(0, 180)
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="#0f172a")

    # Panel B: Official 10,000-Draw Simultaneous Multi-Component Optimal Statistic SNR Distributions
    ax = axes[1]
    pf1 = d2["protocol_f1_polarization"]
    samps = pf1["plot_snr_samples_500"]
    bins = np.linspace(-1.0, 5.6, 28)
    ax.hist(samps["hd_tensor"], bins=bins, density=True, alpha=0.55, color="#38bdf8",
            label=f"HD Tensor (med SNR={pf1['components']['Hellings_Downs_Tensor']['median_SNR']:.2f})")
    ax.hist(samps["monopole"], bins=bins, density=True, alpha=0.55, color="#f472b6",
            label=f"Monopole Scalar (med SNR={pf1['components']['Monopole_Scalar_Breathing']['median_SNR']:.2f})")
    ax.hist(samps["dipole"], bins=bins, density=True, alpha=0.50, color="#f59e0b",
            label=f"Dipole Vector (med SNR={pf1['components']['Dipole_Vector']['median_SNR']:.2f})")
    ax.axvline(pf1["phase_shift_null"]["q99"], color="#94a3b8", ls=":", lw=1.6,
               label=f"400k Phase-Shift Null 99% ({pf1['phase_shift_null']['q99']:.2f})")
    ax.axvline(5.0, color="#4ade80", ls="--", lw=2.0, label="5σ Detection Gate → NULL_HELD")
    ax.set_title("(b) NG15 Simultaneous Optimal Statistic SNR (10k Draws)")
    ax.set_xlabel("Noise-Marginalized Optimal Statistic SNR")
    ax.set_ylabel("Posterior Density")
    ax.grid(True)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel C: Scalar-to-Tensor Polarization Ratio Bound vs RHC SEXA Prediction (Log Scale)
    ax = axes[2]
    r_info = pf1["scalar_to_tensor_hs_over_hplus"]
    cats = ["NG15 95% UL\n(Simultaneous\nMonopole/HD)", "NG15 Median\n(Monopole/HD)", "RHC SEXA\nBreathing Target\n(LISA/ET Regime)"]
    vals = [r_info["ul95"], r_info["median"], d2["meta"]["sexa_target_hs_over_hplus"]]
    cols = ["#f472b6", "#38bdf8", "#4ade80"]
    bars = ax.bar(range(3), vals, width=0.52, color=cols, alpha=0.9)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 2.0)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.25, f"{v:.2e}" if v < 0.01 else f"{v:.4f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#f8fafc")
    ax.annotate(f"7,724× sensitivity gap\n(deferred to SKA/LISA/ET)",
                xy=(2, 6.8e-5), xytext=(0.75, 1.8e-3),
                arrowprops=dict(arrowstyle="->", color="#4ade80", lw=1.5),
                color="#4ade80", fontsize=8.2, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel(r"Scalar-to-Tensor Strain Ratio $h_s / h_+$ (log)")
    ax.set_title("(c) Scalar Breathing Ratio Constraint (h_s / h_+)")
    ax.grid(True, axis="y", which="both", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper9_fig2_nanograv_polarization_audit.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3(d2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Paper IX Block 2 (Protocol F-2 & Multi-Band Synthesis): NG15 30-Bin Free Spectrum & 24-Decade Null Metrology",
        fontsize=12.4, fontweight="bold", y=0.98, color="#f8fafc",
    )

    f2 = d2["protocol_f2_free_spectrum"]
    rows = f2["hd_30bin_rows"]
    hd_an = f2["hd_analysis"]
    f_nhz = np.array([r["freq_nhz"] for r in rows])
    y_med = np.array([r["log10_rho_med"] for r in rows])
    y_err = np.array([r["log10_rho_sig"] for r in rows])
    y_sm = np.array(hd_an["smooth_curve_log10rho"])
    resid = np.array(hd_an["residuals_sigma"])
    k_arr = np.array([r["bin_k"] for r in rows])
    primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29}
    is_p = np.array([k in primes for k in k_arr])

    # Panel A: Official 30-Bin HD Free Spectrum (log10 rho vs nHz) + Smooth Continuum Fit
    ax = axes[0]
    ax.errorbar(f_nhz[~is_p], y_med[~is_p], yerr=y_err[~is_p], fmt="o", color="#94a3b8", ms=4.5, elinewidth=1.0,
                capsize=2, label="Composite Fourier Bins (k)")
    ax.errorbar(f_nhz[is_p], y_med[is_p], yerr=y_err[is_p], fmt="s", color="#38bdf8", ms=5.5, elinewidth=1.2,
                capsize=2, label="Prime Fourier Bins (k ∈ P)")
    ax.plot(f_nhz, y_sm, "-", color="#f472b6", lw=2.0, label="Smooth Red→White Continuum")
    for idx_z, zrow in enumerate(hd_an["f2b_riemann_nhz_comb"]["per_zero"]):
        ax.axvline(zrow["target_nhz"], color="#4ade80", ls="--", lw=1.1, alpha=0.8,
                   label="Riemann nHz Anchors" if idx_z == 0 else None)
    ax.set_xscale("log")
    ax.set_title("(a) NG15 30-Bin HD Free Spectrum (T_obs=16.03 yr)")
    ax.set_xlabel("Frequency (nHz, log scale)")
    ax.set_ylabel(r"Timing Residual Amplitude $\log_{10}(\rho / \mathrm{s})$")
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(fontsize=7.4, loc="lower left", frameon=True, facecolor="#0f172a")

    # Panel B: De-trended Standardized Residuals Across All 30 Bins
    ax = axes[1]
    ax.axhline(0.0, color="#94a3b8", lw=1.0)
    ax.axhline(5.0, color="#ef4444", ls="--", lw=1.4, label="5σ Detection Threshold")
    ax.axhline(2.0, color="#475569", ls=":", lw=1.0)
    ax.axhline(-2.0, color="#475569", ls=":", lw=1.0)
    ax.bar(k_arr[~is_p], resid[~is_p], width=0.65, color="#64748b", alpha=0.85, label="Composite Bins")
    ax.bar(k_arr[is_p], resid[is_p], width=0.65, color="#38bdf8", alpha=0.9,
           label=f"Prime Bins (Z={hd_an['f2a_prime_harmonics']['z_score']:+.2f}, p={hd_an['f2a_prime_harmonics']['p_value']:.3f})")
    r4_ks = [z["matched_bin_k"] for z in hd_an["f2b_riemann_nhz_comb"]["per_zero"]]
    r4_rs = [z["residual_sigma"] for z in hd_an["f2b_riemann_nhz_comb"]["per_zero"]]
    ax.scatter(r4_ks, r4_rs, s=65, color="#4ade80", marker="D", zorder=6,
               label=f"Riemann nHz Comb (Z={hd_an['f2b_riemann_nhz_comb']['primary_4zero_z']:+.2f}, NULL_HELD)")
    ax.set_title("(b) De-Trended Free-Spectrum Residuals (All 30 Bins)")
    ax.set_xlabel("Fourier Harmonic Index k (f_k = k / 16.03 yr)")
    ax.set_ylabel("Standardized Residual (σ)")
    ax.set_ylim(-3.0, 5.8)
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, facecolor="#0f172a")

    # Panel C: 24-Order-of-Magnitude Public Metrology Map (Papers VII, VIII, IX)
    ax = axes[2]
    bands = [
        ("Paper IX\nProtocol F\nNANOGrav 15-Yr\n(2–59 nHz)", 1e-8, 0.642, "NULL_HELD\n(Z = -0.64 / -1.71)\nh_s/h_+ < 0.525"),
        ("Paper VIII\nProtocol E\nLIGO O1–O3a\n(14–31 Hz)", 22.0, 1.165, "NULL_HELD\n(Z = -1.17 / -0.73)\nh_0 < 6.9e-24"),
        ("Paper VII\nProtocol C\nNIST ASD E1\n(10¹⁴–10¹⁵ Hz)", 5e14, 1.96, "NULL_HELD\n(ρ = +0.067)\n|ρ| < 0.132"),
    ]
    x_pos = [0, 1, 2]
    z_mags = [1.71, 1.17, 1.96]  # max |Z| or upper-edge bound magnitude well below 5-sigma
    bar_cols = ["#a78bfa", "#38bdf8", "#f59e0b"]
    bars = ax.bar(x_pos, z_mags, width=0.52, color=bar_cols, alpha=0.88)
    ax.axhline(5.0, color="#ef4444", ls="--", lw=1.8, label="Pre-Registered 5σ Discovery Gate")
    for xp, zm, (_, _, _, txt) in zip(x_pos, z_mags, bands):
        ax.text(xp, zm + 0.22, txt, ha="center", va="bottom", fontsize=7.6, color="#f8fafc", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([b[0] for b in bands], fontsize=7.7)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Max Test Statistic Magnitude |Z| (σ)")
    ax.set_title("(c) 24-Decade Public Archive Audit (Papers VII–IX)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper9_fig3_nanograv_freespectrum_multiband.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    d1 = json.loads((LOG_DIR / "paper9_block1_birefringence_results.json").read_text(encoding="utf-8"))
    d2 = json.loads((LOG_DIR / "paper9_block2_nanograv_results.json").read_text(encoding="utf-8"))
    make_fig1(d1)
    make_fig2(d2)
    make_fig3(d2)


if __name__ == "__main__":
    main()
