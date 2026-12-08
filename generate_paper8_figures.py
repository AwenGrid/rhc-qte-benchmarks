"""
generate_paper8_figures.py
==========================
Renders the three 300-DPI publication figures for Paper VIII directly from the
live-GPU and live-GWOSC verified JSON telemetry in Script/logs/.

Outputs (Paper/figures_paper8/):
  1. paper8_fig1_dynamic_inertia_dispersion.png
  2. paper8_fig2_3d_battery_s7_coupling.png
  3. paper8_fig3_ligo_protocol_e_audit.png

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
OUT_DIR = ROOT / "Paper" / "figures_paper8"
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


def make_fig1(d1a: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Paper VIII Block 1A: Dynamic Inertial Mass Sweeps & Relativistic Mass-Shell Dispersion on T³ × S³",
        fontsize=13, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel A: Impedance-coupled dynamic mass vs (1-eta)*0.25
    ax = axes[0]
    c128 = d1a["exp_1a_i_coupled_128"]["runs"]
    c256 = d1a["exp_1a_i_coupled_256"]["runs"]
    x128 = [r["m_eff_rhc"] * 1000 for r in c128]  # in 10^-3 units
    mth128 = [r["m_wave_theory"] for r in c128]
    mtau128 = [r["m_tau_integral"] for r in c128]
    x256 = [r["m_eff_rhc"] * 1000 for r in c256]
    mtau256 = [r["m_tau_integral"] for r in c256]

    ax.plot(x128, mth128, "--", color="#94a3b8", lw=1.6, label=r"Theory $m_{\mathrm{wave}}=\alpha_I(1-\eta)\cdot 0.25$")
    ax.plot(x128, mtau128, "o-", color="#38bdf8", lw=2.2, ms=7, label=f"128³ Measured (r = {d1a['exp_1a_i_coupled_128']['pearson_r_tau']:.3f})")
    ax.plot(x256, mtau256, "s-", color="#f472b6", lw=2.0, ms=7, label="256³ Measured (η=0.96,0.98,1.00)")
    ax.annotate("Unitary Closure\nη=1.00 → m≈0\nB_S3=0.9904", xy=(0.0, 0.01), xytext=(2.4, 1.3),
                arrowprops=dict(arrowstyle="->", color="#4ade80", lw=1.4),
                color="#4ade80", fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Impedance-Coupled Inertial Mass m_τ")
    ax.set_xlabel(r"RHC Dedekind Deficit $m_{\mathrm{eff}}(\eta)=(1-\eta)\cdot 0.25$ ($\times 10^{-3}$)")
    ax.set_ylabel(r"Measured Inertial Relaxation Mass $m_\tau$")
    ax.grid(True)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel B: Relativistic Mass-Shell Residual vs beta (128_R14, 128_R18, 256_R28)
    ax = axes[1]
    disp = d1a["exp_1a_ii_dispersion"]
    pea = math.sin(math.pi / 8.0)
    styles = [
        ("128_R14", "#f97316", "^--", "128³ R=14 Relativistic err"),
        ("128_R18", "#eab308", "d--", "128³ R=18 Relativistic err"),
        ("256_R28", "#22c55e", "o-",  "256³ R=28 Relativistic err (0.76% @ Pea)"),
    ]
    for key, col, sty, lbl in styles:
        rows = disp[key]["rows"]
        betas = [r["beta_init"] for r in rows]
        errs = [r["mass_shell_err_pct"] for r in rows]
        ax.plot(betas, errs, sty, color=col, lw=2.0, ms=5, label=lbl)
    # Non-relativistic parabolic error on 256_R28
    rows256 = disp["256_R28"]["rows"]
    ax.plot([r["beta_init"] for r in rows256], [r["E_nr_err_pct"] for r in rows256],
            "x:", color="#ef4444", lw=2.0, ms=6, label="256³ R=28 Parabolic NR err (2.31% @ 0.65c)")

    ax.axvline(pea, color="#a78bfa", ls="-.", lw=1.5, label=f"Pea Threshold sin(π/8)={pea:.4f}")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.3, label="1.0% Pass Gate")
    ax.set_title("(b) Mass-Shell Convergence E² − (p c)² = M₀² c⁴")
    ax.set_xlabel(r"Boost Velocity $\beta = v_z / c_{\mathrm{lat}}$")
    ax.set_ylabel("Mass-Shell / Dispersion Error (%)")
    ax.set_ylim(-0.3, 16.5)
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel C: Time-resolved R/I(t) & v_z(t) onset transient (Lumos M3-3 guardrail)
    ax = axes[2]
    t_steps = np.arange(1, 31)
    r096 = c128[0]
    r098 = c128[2]
    r100 = c128[4]
    ax.plot(t_steps, r096["v_z_trace"], "-", color="#f43f5e", lw=2.1, label="v_z(t): η=0.96 (γ=0.20, m_th=4)")
    ax.plot(t_steps, r098["v_z_trace"], "-", color="#f59e0b", lw=2.1, label="v_z(t): η=0.98 (γ=0.33, m_th=2)")
    ax.plot(t_steps, r100["v_z_trace"], "-", color="#38bdf8", lw=2.2, label="v_z(t): η=1.00 (γ=1.00, m_th=0)")
    ax.axhline(r100["v_cmd"], color="#94a3b8", ls="--", lw=1.2, label=f"v_cmd = {r100['v_cmd']:.4f} vox/step")
    ax2 = ax.twinx()
    ax2.plot(t_steps, r096["R_over_I_trace"], ":", color="#c084fc", lw=1.8, label="R/I(t) @ η=0.96")
    ax2.plot(t_steps, r100["R_over_I_trace"], "-.", color="#4ade80", lw=1.6, label="R/I(t) @ η=1.00")
    ax2.set_ylabel("Core R/I Ratio (Lumos M3-3 Guardrail)", color="#c084fc")
    ax2.tick_params(axis="y", colors="#c084fc")
    ax2.set_ylim(0.42, 0.65)
    ax.set_title("(c) Acceleration Onset v_z(t) & Core R/I(t)")
    ax.set_xlabel("Drive Step t")
    ax.set_ylabel("Centroid Velocity v_z (voxels/step)")
    ax.grid(True)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.2, loc="lower right", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper8_fig1_dynamic_inertia_dispersion.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2(d1b: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Paper VIII Block 1B: 0D Audit, 100,000-Tick 3D Mode 2 Quadrature Battery & Dual-GPU T³ × S⁷ Coupling",
        fontsize=12.8, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel A: Tesla 90-deg Kinetic vs Twist Quadrature Lissajous (100k ticks!) vs Undriven Control
    ax = axes[0]
    m100 = d1b["part1_p8_1b_i_s3_cavities"]["mode2_unitary_100k_128"]
    ctrlA = d1b["part1_p8_1b_i_s3_cavities"]["control_a_undriven_128"]

    ek = np.array(m100["late_ekin_trace_256"])
    et = np.array(m100["late_etwist_trace_256"])
    ek_n = (ek - ek.mean()) / max(ek.std(), 1e-12)
    et_n = (et - et.mean()) / max(et.std(), 1e-12)

    ek_c = np.array(ctrlA["late_ekin_trace_256"])
    et_c = np.array(ctrlA["late_etwist_trace_256"])
    ek_cn = (ek_c - ek_c.mean()) / max(ek_c.std(), 1e-12)
    et_cn = (et_c - et_c.mean()) / max(et_c.std(), 1e-12)

    ax.plot(et_n, ek_n, "-", color="#38bdf8", lw=1.6, alpha=0.85,
            label=f"Mode 2 Battery @ 100k ticks\nΔφ = {m100['late_spectral_quadrature']['quadrature_phase_deg']:+.1f}°, coh = {m100['late_spectral_quadrature']['quadrature_coherence']:.3f}")
    ax.plot(et_cn, ek_cn, "--", color="#f97316", lw=1.6, alpha=0.85,
            label=f"Control A (Undriven)\nΔφ = {ctrlA['late_spectral_quadrature']['quadrature_phase_deg']:+.1f}°, coh = {ctrlA['late_spectral_quadrature']['quadrature_coherence']:.3f}")
    ax.set_title("(a) Tesla 90° Quadrature Audit (E_kin vs E_twist)")
    ax.set_xlabel("Normalized Spatial Twist Energy (E_twist − μ)/σ")
    ax.set_ylabel("Normalized Temporal Kinetic Energy (E_kin − μ)/σ")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="#0f172a")

    # Panel B: 3D Mode 2 Control Matrix (B_S3 survival & Transverse Poynting Leakage)
    ax = axes[1]
    cavs = d1b["part1_p8_1b_i_s3_cavities"]
    keys = [
        ("mode2_unitary_100k_128", "Mode 2\n100k (128³)"),
        ("mode2_unitary_5k_256",   "Mode 2\n5k (256³)"),
        ("control_a_undriven_128", "Ctrl A\nUndriven"),
        ("control_b_cwcw_128",     "Ctrl B\nCW-CW"),
        ("mode2_eta096_10k_128",   "η=0.96\nRayleigh"),
        ("mode2_addfold_10k_128",  "0D->3D\nAddFold"),
    ]
    x = np.arange(len(keys))
    b_vals = [abs(cavs[k]["final"]["B_S3_pos"]) for k, _ in keys]
    sp_vals = [max(cavs[k]["final"]["S_perp_over_S"], 1e-12) for k, _ in keys]
    colors_b = ["#22c55e", "#10b981", "#38bdf8", "#eab308", "#ef4444", "#f97316"]
    bars = ax.bar(x, b_vals, width=0.55, color=colors_b, alpha=0.88, label="|B_S3^(+)| Topological Charge")
    for bar, bv in zip(bars, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bv + 0.02, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.8, color="#f8fafc")
    ax.axhline(0.95, color="#4ade80", ls="--", lw=1.2, label="B_S3 = 0.95 Threshold")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.8)
    ax.set_ylabel("Half-Space Topological Charge |B_S3^(+)|")
    ax.set_title("(b) 3D Cavity Survival & Control Matrix")
    ax2 = ax.twinx()
    ax2.semilogy(x, sp_vals, "D-", color="#e879f9", lw=1.8, ms=6, label="|S_⊥|/S Leakage")
    ax2.set_ylabel("Transverse Poynting Leakage |S_⊥|/S", color="#e879f9")
    ax2.tick_params(axis="y", colors="#e879f9")
    ax2.set_ylim(1e-8, 0.5)
    ax.grid(True, axis="y")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.4, loc="lower left", frameon=True, facecolor="#0f172a")

    # Panel C: Dual-GPU T^3 x S^7 Associator Coupling (kappa_oct = 0, 1000, 10000)
    ax = axes[2]
    s7 = d1b["part2_p8_1b_ii_dual_gpu_s7"]
    s7_cols = {"kappa_oct_0": "#94a3b8", "kappa_oct_1000": "#38bdf8", "kappa_oct_10000": "#f472b6"}
    s7_lbls = {"kappa_oct_0": "κ_oct = 0 (Open Loop)", "kappa_oct_1000": "κ_oct = 1,000", "kappa_oct_10000": "κ_oct = 10,000 (28.4× T_zz)"}
    for key in ["kappa_oct_0", "kappa_oct_1000", "kappa_oct_10000"]:
        cks = s7[key]["checkpoints"]
        steps = [c["step"] for c in cks]
        tzz = [c["T_zz_mid"] for c in cks]
        ax.plot(steps, tzz, "o-", color=s7_cols[key], lw=2.1, ms=4.5, label=s7_lbls[key])
    ax2 = ax.twinx()
    cks10k = s7["kappa_oct_10000"]["checkpoints"]
    ax2.plot([c["step"] for c in cks10k], [c["B_S3_pos"] for c in cks10k], "s--", color="#4ade80", lw=1.8, ms=4.5,
             label="B_S3^(+) @ κ_oct=10,000 (Rebound→0.905)")
    ax2.set_ylabel("Topological Charge B_S3^(+)", color="#4ade80")
    ax2.tick_params(axis="y", colors="#4ade80")
    ax2.set_ylim(0.70, 1.02)
    ax.set_title("(c) Dual-GPU S³ ↔ S⁷ Lens Amplification (4070↔2080S)")
    ax.set_xlabel("Live Coupled Dual-GPU Ticks")
    ax.set_ylabel("Midplane Longitudinal Stress T_zz")
    ax.grid(True)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper left", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper8_fig2_3d_battery_s7_coupling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3(d2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.suptitle(
        "Paper VIII Block 2 (Protocol E): Pre-Registered LIGO GWOSC H1–L1 Audit for the Riemann Zeta-Zero Comb",
        fontsize=12.8, fontweight="bold", y=0.98, color="#f8fafc",
    )

    pb = d2["plot_band_13_33hz"]
    freqs = np.array(pb["freqs_hz"])
    h1_asd = np.array(pb["o3a_h1_asd"])
    l1_asd = np.array(pb["o3a_l1_asd"])
    coh3 = np.array(pb["coh_mean_3ep"])
    zeros = d2["meta"]["pre_registered_primary_comb_hz"]

    # Panel A: O3a H1 & L1 Strain ASD across 13-33 Hz seismic wall
    ax = axes[0]
    ax.semilogy(freqs, h1_asd, color="#38bdf8", lw=1.0, alpha=0.9, label="LIGO Hanford (H1) O3a")
    ax.semilogy(freqs, l1_asd, color="#f472b6", lw=1.0, alpha=0.85, label="LIGO Livingston (L1) O3a")
    for i, f0 in enumerate(zeros):
        ax.axvline(f0, color="#4ade80", ls="--", lw=1.2, alpha=0.85,
                   label="Riemann Zeros Im(ρ₁..ρ₄)" if i == 0 else None)
    ax.set_title("(a) Quiescent O3a Strain ASD (13–33 Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"Amplitude Spectral Density ($\mathrm{strain}/\sqrt{\mathrm{Hz}}$)")
    ax.set_xlim(13.0, 33.0)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="#0f172a")

    # Panel B: 3-Epoch Mean H1-L1 Cross-Spectral Coherence (O1 + O2 + O3a = 3.41 hr)
    ax = axes[1]
    ax.plot(freqs, coh3, color="#cbd5e1", lw=0.9, alpha=0.85, label="3-Epoch Mean H1–L1 Coherence C²_HL(f)")
    ax.axhline(np.mean(coh3), color="#94a3b8", ls=":", lw=1.3, label=f"Band Mean ({np.mean(coh3):.5f})")
    for i, f0 in enumerate(zeros):
        bi = int(np.argmin(np.abs(freqs - f0)))
        ax.axvline(f0, color="#4ade80", ls="--", lw=1.0, alpha=0.6)
        ax.plot(freqs[bi], coh3[bi], "o", color="#4ade80", ms=7, zorder=5,
                label="Target Comb Bins" if i == 0 else None)
    ax.set_title("(b) 3-Epoch (O1+O2+O3a) H1–L1 Coherence")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"Magnitude-Squared Coherence $C_{HL}^2(f)$")
    ax.set_xlim(13.0, 33.0)
    ax.set_ylim(0, max(0.035, float(np.percentile(coh3, 99.5)) * 1.4))
    ax.grid(True)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="#0f172a")

    # Panel C: Observed 4-Zero Comb vs Off-Comb & Phase-Surrogate Null Distributions
    ax = axes[2]
    st = d2["primary_comb_statistics"]
    off_d = np.array(pb["off_comb_dist"])
    surr_d = np.array(pb["surrogate_dist_200"])
    obs = st["obs_stacked_K_coh_4zero"]

    bins = np.linspace(2.0, 26.0, 28)
    ax.hist(off_d, bins=bins, density=True, alpha=0.55, color="#f59e0b",
            label=f"Off-Comb Shifted Null (N={st['off_comb_n_templates']})\nZ = {st['z_score_vs_off_comb']:+.2f}, p = {st['p_value_vs_off_comb']:.3f}")
    ax.hist(surr_d, bins=bins, density=True, alpha=0.50, color="#38bdf8",
            label=f"Phase-Randomized Null (N={st['phase_surrogate_n']})\nZ = {st['z_score_vs_phase_surrogate']:+.2f}, p = {st['p_value_vs_phase_surrogate']:.3f}")
    ax.axvline(obs, color="#ef4444", lw=2.6, ls="-", label=f"Observed 4-Zero Comb = {obs:.2f}\nVERDICT: {st['verdict']}")
    ax.axvline(st["phase_surrogate_mean"] + 5.0 * st["phase_surrogate_std"], color="#4ade80", lw=1.6, ls="--",
               label="5σ Detection Threshold")
    ax.set_title("(c) Pre-Registered Null Gate → NULL_HELD")
    ax.set_xlabel(r"Stacked 4-Zero H1–L1 Statistic $\sum K_e C_{HL}^2(f_n)$")
    ax.set_ylabel("Probability Density")
    ax.grid(True)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "paper8_fig3_ligo_protocol_e_audit.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    d1a = json.loads((LOG_DIR / "paper8_block1a_results.json").read_text(encoding="utf-8"))
    d1b = json.loads((LOG_DIR / "paper8_block1b_results.json").read_text(encoding="utf-8"))
    d2 = json.loads((LOG_DIR / "paper8_block2_ligo_results.json").read_text(encoding="utf-8"))
    make_fig1(d1a)
    make_fig2(d1b)
    make_fig3(d2)


if __name__ == "__main__":
    main()
