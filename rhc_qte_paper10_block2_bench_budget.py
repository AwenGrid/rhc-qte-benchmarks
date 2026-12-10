"""
rhc_qte_paper10_block2_bench_budget.py
======================================
Paper X — Block 2: Pre-Registered Protocol B Laboratory Sensitivity,
10,000-Trial Monte Carlo Systematic Rejection Audit, Shot-Noise Budget,
and 3-Tier Tabletop Hardware BOM (Project Anchor 2027).

Audits:
  2A — LG3 (l = 3) SLM 0-deg / 60-deg Differential Cancellation & 30-deg
       Quadrature Veto (10,000 Monte Carlo bench trials with 8-bit SLM defect,
       3% astigmatism, 0.5-deg mount jitter, and 12-bit CMOS noise).
  2B — Multi-Path Peres / Stokes AB vs. BA Beyond-Jones Depolarization Budget
       (10,000 trials with waveplate retardance error, 1e-4 extinction ratio,
       and balanced photodiode shot noise).
  2C — Counter-Propagating 180-deg Opposed-Beam + 3 dB Coupler Hysteresis Veto
       & Fabry-Perot / Frequency-Comb Phase & Refractive Index Sensitivity
       across Tier 1 ($3.85k), Tier 2 ($16.4k), and Tier 3 ($84.5k).

Outputs: Script/logs/paper10_block2_bench_budget_results.json
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
LOG_DIR = _SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Physical constants (SI)
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
LAMBDA_NM = 632.8
LAMBDA_M = LAMBDA_NM * 1e-9
E_PHOTON = H_PLANCK * C_LIGHT / LAMBDA_M  # 3.139135e-19 J


def run_audit_2a_lg3_slm_mc(rng: np.random.Generator, n_trials: int = 10000) -> dict:
    """
    10,000-trial Monte Carlo simulation of the two-week LG3 tabletop bench.
    Compares raw C3 measurement (contaminated by 1.5% SLM m=3 defect) against
    the pre-registered 0-deg / 60-deg SLM differential estimator:
        a3_lab = 0.5 * (a3(rot=0) + a3(rot=60 deg))
    Since exp(i * 3 * 60 deg) = exp(i * pi) = -1, SLM-fixed m=3 defects cancel
    up to mount-angle jitter (sigma_theta = 0.25 deg), while lab-fixed 120-deg
    vacuum/medium symmetry adds constructively!
    """
    n_bins = 72
    phi = np.linspace(0.0, 2.0 * math.pi, n_bins, endpoint=False)
    e_m3 = np.exp(-3j * phi)

    # Classical systematics (per trial):
    # SLM m=3 amplitude defect ~ 1.5% +/- 0.1%, random fixed SLM phase
    slm_m3_amp = rng.normal(0.015, 0.001, size=n_trials)
    slm_m3_phi = rng.uniform(0.0, 2.0 * math.pi, size=n_trials)
    astig_m2_amp = rng.normal(0.030, 0.002, size=n_trials)
    astig_m2_phi = rng.uniform(0.0, 2.0 * math.pi, size=n_trials)
    # Rotary stage repeatability jitter when rotating SLM by 60 deg: +/- 0.25 deg
    rot_jitter_rad = np.radians(rng.normal(0.0, 0.25, size=n_trials))
    # Per-bin CMOS + shot noise across 100 averaged frames (~0.08% per 5-deg sector)
    noise_0 = rng.normal(0.0, 0.0008, size=(n_trials, n_bins))
    noise_60 = rng.normal(0.0, 0.0008, size=(n_trials, n_bins))

    def measure_a3(lab_c3_true: float) -> tuple[np.ndarray, np.ndarray]:
        # Frame A: SLM at 0 deg
        I0 = (
            1.0
            + lab_c3_true * np.cos(3.0 * phi)[None, :]
            + slm_m3_amp[:, None] * np.cos(3.0 * phi[None, :] - slm_m3_phi[:, None])
            + astig_m2_amp[:, None] * np.cos(2.0 * phi[None, :] - astig_m2_phi[:, None])
            + noise_0
        )
        # Frame B: SLM rotated by 60 deg + mount jitter -> SLM defects shift by 3*(60 deg + jitter)
        dtheta = math.radians(60.0) + rot_jitter_rad
        I60 = (
            1.0
            + lab_c3_true * np.cos(3.0 * phi)[None, :]
            + slm_m3_amp[:, None] * np.cos(3.0 * (phi[None, :] - dtheta[:, None]) - slm_m3_phi[:, None])
            + astig_m2_amp[:, None] * np.cos(2.0 * (phi[None, :] - dtheta[:, None]) - astig_m2_phi[:, None])
            + noise_60
        )
        # Fourier coefficient a3 = (2 / N) * sum(I * exp(-3i*phi)) -> amplitude = C3 (factor 2 for cos(3phi))
        # Using normalized convention |sum(I*e^-3iphi)| / sum(I) = 0.5 * amp (matching CUDA kernel!)
        a3_0 = (I0 @ e_m3) / np.sum(I0, axis=1)
        a3_60 = (I60 @ e_m3) / np.sum(I60, axis=1)
        raw_c3 = np.abs(a3_0)
        lab_c3 = np.abs(0.5 * (a3_0 + a3_60))
        return raw_c3, lab_c3

    raw_null, lab_null = measure_a3(0.0)
    raw_med = float(np.median(raw_null))
    raw_99 = float(np.percentile(raw_null, 99.0))
    lab_mean = float(np.mean(lab_null))
    lab_std = float(np.std(lab_null))
    lab_99 = float(np.percentile(lab_null, 99.0))
    lab_9999 = float(np.percentile(lab_null, 99.99))
    # 5-sigma discovery threshold in C3 units (mean + 5*std under Rayleigh/Rician null -> conservative)
    c3_5sigma_thresh = float(lab_mean + 5.0 * lab_std)
    rejection_factor = raw_med / max(float(np.median(lab_null)), 1e-12)

    # Power curve: detection probability (> 5sigma) vs true lab C3 contrast
    power_curve = []
    for true_amp in (0.0, 0.0005, 0.0010, 0.0015, 0.0020, 0.0030, 0.0050, 0.0100):
        _, det_c3 = measure_a3(true_amp)
        p_det = float(np.mean(det_c3 > c3_5sigma_thresh))
        power_curve.append({
            "true_mod_amp": true_amp,
            "true_C3_fourier": round(0.5 * true_amp, 6),
            "median_est_C3": round(float(np.median(det_c3)), 6),
            "prob_gt_5sigma": round(p_det, 5),
        })

    return {
        "n_trials": n_trials,
        "slm_m3_defect_input": 0.015,
        "astigmatism_m2_input": 0.030,
        "rot_stage_jitter_deg": 0.25,
        "raw_null_C3_median": round(raw_med, 6),
        "raw_null_C3_q99": round(raw_99, 6),
        "slm_0_60_diff_null_C3_mean": round(lab_mean, 6),
        "slm_0_60_diff_null_C3_std": round(lab_std, 6),
        "slm_0_60_diff_null_C3_q99": round(lab_99, 6),
        "slm_0_60_diff_null_C3_q9999": round(lab_9999, 6),
        "slm_systematic_rejection_factor": round(rejection_factor, 2),
        "pre_registered_5sigma_C3_threshold": round(c3_5sigma_thresh, 6),
        "false_positive_rate_at_5sigma": float(np.mean(lab_null > c3_5sigma_thresh)),
        "detection_power_curve": power_curve,
    }


def run_audit_2b_stokes_depol_mc(rng: np.random.Generator, n_trials: int = 10000) -> dict:
    """
    10,000-trial Monte Carlo budget for Multi-Path Peres / Stokes (Q/I, U/I, V/I)
    apparent depolarization (1 - DoP_tot) & AB/BA order commutator sensitivity
    across Tier 1 (manual/motorized waveplates), Tier 2 (balanced lock-in),
    and Tier 3 (temperature-stabilized vacuum cell + balanced lock-in).
    """
    tiers = [
        ("Tier_1_LowCost_Stokes", 2e-3, 10.0, 1.0e-3, 1.5e-3),    # P=2mW, tau=10s, drift=1e-3, ext_floor=1.5e-3
        ("Tier_2_Balanced_LockIn", 5e-3, 100.0, 1.5e-4, 2.0e-4),  # P=5mW, tau=100s, drift=1.5e-4, ext_floor=2e-4
        ("Tier_3_Anchor2027_Vac", 10e-3, 1000.0, 2.0e-5, 2.5e-5), # P=10mW, tau=1000s, drift=2e-5, ext_floor=2.5e-5
    ]
    out = []
    for name, power_w, tau_s, sys_drift, ext_err in tiers:
        n_phot = 0.85 * power_w * tau_s / E_PHOTON
        shot_sigma = 1.0 / math.sqrt(n_phot)
        # Differential ON/OFF (medium-in vs bypass reference) cancels static polarizer extinction by ~10x
        eff_sys = math.sqrt(sys_drift**2 + (0.1 * ext_err)**2 + shot_sigma**2)
        # Simulate 10,000 null (classical SU(2), DoP_true = 1.0) differential depolarization trials
        # Noise in Q, U, V shifts measured DoP_diff = DoP_on - DoP_off
        dq = rng.normal(0.0, eff_sys, size=n_trials)
        du = rng.normal(0.0, eff_sys, size=n_trials)
        dv = rng.normal(0.0, eff_sys, size=n_trials)
        # True state at U = 1, Q = 0, V = 0 -> linear error in DoP is ~du + 0.5*(dq^2 + dv^2)
        depol_null = -du - 0.5 * (dq**2 + dv**2)
        sigma_depol = float(np.std(depol_null))
        thresh_5sigma = 5.0 * sigma_depol
        out.append({
            "tier": name,
            "power_mw": power_w * 1e3,
            "tau_s": tau_s,
            "n_photons": float(f"{n_phot:.3e}"),
            "shot_noise_stokes": float(f"{shot_sigma:.3e}"),
            "total_1sigma_depol": float(f"{sigma_depol:.3e}"),
            "min_detectable_5sigma_S7_leak_frac": float(f"{thresh_5sigma:.3e}"),
            "null_q999_abs_depol": float(f"{np.percentile(np.abs(depol_null), 99.9):.3e}"),
        })
    return {"n_trials": n_trials, "tiers": out}


def run_audit_2c_opposed_fp_mc(rng: np.random.Generator, n_trials: int = 10000) -> dict:
    """
    10,000-trial Monte Carlo budget for Counter-Propagating 180-deg Opposed-Beam
    Poynting Voidance + 3 dB Coupler Hysteresis Veto + Fabry-Perot / Frequency-Comb
    phase & effective refractive-index sensitivity across Tiers 1, 2, 3.
    """
    # L_int = interaction zone length = 0.15 m
    L_int = 0.15
    tiers = [
        # (name, P_W, tau_s, finesse, coupler_imbal_pct, phase_drift_rad, comb_stab)
        ("Tier_1_Bulk_MachZehnder", 2e-3, 10.0, 1.0, 1.0, 2.0e-3, 1.0e-8),
        ("Tier_2_3dB_LockIn_FP100", 5e-3, 100.0, 100.0, 0.3, 5.0e-5, 1.0e-11),
        ("Tier_3_Anchor2027_FP10k_Comb", 10e-3, 1000.0, 10000.0, 0.05, 5.0e-7, 1.0e-14),
    ]
    out = []
    for name, power_w, tau_s, finesse, c_imbal_pct, drift_rad, comb_stab in tiers:
        n_phot = 0.85 * power_w * tau_s / E_PHOTON
        # Shot-noise phase sensitivity enhanced by Fabry-Perot finesse (2*F/pi)
        fp_gain = max(1.0, 2.0 * finesse / math.pi)
        dphi_shot = 1.0 / (fp_gain * math.sqrt(2.0 * n_phot))

        # Classical 3 dB coupler imbalance (50:50 +/- c_imbal_pct) causes finite standing-wave
        # residual Poynting flux: |Sz_resid| / S0 = |(1+eps)^2 - (1-eps)^2| / 2 ~ 2 * eps
        eps = c_imbal_pct / 100.0
        max_classical_voidance_resid = 2.0 * eps  # e.g. 0.05% imbalance -> 1e-3 residual

        # Synchronous 180-deg vs 90-deg chop rejects slow thermal drift by 50x
        chop_drift = drift_rad / 50.0
        # Frequency-comb / laser frequency noise contributes dphi_laser = (4*pi*L/lambda) * comb_stab
        dphi_laser = (4.0 * math.pi * L_int / LAMBDA_M) * comb_stab

        # Monte Carlo null differential phase draws
        null_dphi = (
            rng.normal(0.0, dphi_shot, size=n_trials)
            + rng.normal(0.0, chop_drift, size=n_trials)
            + rng.normal(0.0, dphi_laser, size=n_trials)
        )
        sig_dphi = float(np.std(null_dphi))
        dphi_5sigma = 5.0 * sig_dphi
        # Convert single-pass phase shift dphi = (2*pi / lambda) * L_int * dn -> dn_min
        dn_5sigma = dphi_5sigma * LAMBDA_M / (2.0 * math.pi * L_int)
        # Equivalent optical path length dL = dn * L_int (meters)
        dl_5sigma = dn_5sigma * L_int

        out.append({
            "tier": name,
            "power_mw": power_w * 1e3,
            "tau_s": tau_s,
            "finesse": finesse,
            "fp_phase_gain": round(fp_gain, 2),
            "coupler_imbalance_pct": c_imbal_pct,
            "classical_poynting_voidance_floor": float(f"{max_classical_voidance_resid:.3e}"),
            "dphi_shot_rad": float(f"{dphi_shot:.3e}"),
            "dphi_chop_drift_rad": float(f"{chop_drift:.3e}"),
            "dphi_laser_comb_rad": float(f"{dphi_laser:.3e}"),
            "total_1sigma_dphi_rad": float(f"{sig_dphi:.3e}"),
            "min_detectable_5sigma_dphi_rad": float(f"{dphi_5sigma:.3e}"),
            "min_detectable_5sigma_dn": float(f"{dn_5sigma:.3e}"),
            "min_detectable_5sigma_dL_m": float(f"{dl_5sigma:.3e}"),
        })
    return {"n_trials": n_trials, "L_interaction_m": L_int, "tiers": out}


def build_hardware_bom() -> dict:
    """Minimal-cost realistic tabletop BOM separated into 3 incremental build tiers."""
    return {
        "Tier_1_TwoWeek_LG3_Stokes_Bench": {
            "estimated_cost_usd": 3850,
            "timeline": "2 weeks",
            "primary_falsification_target": "LG3 120-deg azimuthal lattice test + Peres/Stokes Q/U/V null",
            "items": [
                {"item": "632.8 nm stabilized HeNe or single-mode fiber-coupled diode laser (2-5 mW)", "qty": 1, "est_usd": 950},
                {"item": "Phase-only LC-SLM (or custom fused-silica l=3 spiral phase plate + precision rotary mount)", "qty": 1, "est_usd": 1200},
                {"item": "Achromatic QWP + HWP waveplates (633 nm) in precision motorized/indexed mounts", "qty": 2, "est_usd": 650},
                {"item": "Calcite Wollaston polarizing beam splitter + 50:50 non-polarizing cube BS", "qty": 2, "est_usd": 450},
                {"item": "12-bit monochrome scientific CMOS beam-profiling camera + ND filter set", "qty": 1, "est_usd": 420},
                {"item": "Breadboard (300x450 mm), posts, kinematic mirror mounts & stray-light baffle tube", "qty": 1, "est_usd": 180},
            ],
        },
        "Tier_2_Balanced_Heterodyne_OpposedBeam_Bench": {
            "estimated_cost_usd": 16400,
            "timeline": "6-8 weeks",
            "primary_falsification_target": "Mode-2 180-deg opposed-beam Poynting voidance + 3 dB coupler hysteresis veto",
            "items": [
                {"item": "Tier 1 optical core + polarization-maintaining 2x2 3 dB fiber/bulk couplers", "qty": 2, "est_usd": 4600},
                {"item": "Piezoelectric phase modulator (PZT) + 1 kHz synchronous 180-deg/90-deg chopper driver", "qty": 1, "est_usd": 1800},
                {"item": "Matched balanced differential Si photodiode receiver (CMR > 40 dB)", "qty": 2, "est_usd": 1600},
                {"item": "Dual-phase digital lock-in amplifier (1 Hz-100 kHz, 24-bit ADC)", "qty": 1, "est_usd": 4800},
                {"item": "Low-finesse (F ~ 100) invar Fabry-Perot etalon + damped optical breadboard + acrylic enclosure", "qty": 1, "est_usd": 3600},
            ],
        },
        "Tier_3_Project_Anchor_2027_FabryPerot_Comb_Bench": {
            "estimated_cost_usd": 84500,
            "timeline": "Target: July 14, 2027 (Project Anchor)",
            "primary_falsification_target": "Sub-10^-13 dn still-point cavity detuning & 10^-4-level S^7 depolarization",
            "items": [
                {"item": "Tier 2 heterodyne & polarization bench + vibration-isolated pneumatic optical table", "qty": 1, "est_usd": 22500},
                {"item": "High-finesse (F = 10,000) ULE-spacer Fabry-Perot cavity + Pound-Drever-Hall (PDH) EOM lock", "qty": 1, "est_usd": 24000},
                {"item": "Compact mode-locked fiber optical frequency comb reference (10^-14 stability)", "qty": 1, "est_usd": 32000},
                {"item": "High-vacuum optical interaction cell (< 10^-5 Torr) w/ AR-coated fused-silica windows", "qty": 1, "est_usd": 6000},
            ],
        },
    }


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed=20270714)  # Deterministic Project Anchor 2027 seed

    print("[Paper X Block 2] Running 10,000-trial Protocol B Monte Carlo Sensitivity & Error Budget...")
    a2a = run_audit_2a_lg3_slm_mc(rng, n_trials=10000)
    print(f"  2A (LG3 SLM 0/60 Veto): raw null C3={a2a['raw_null_C3_median']:.5f} -> "
          f"diff null C3={a2a['slm_0_60_diff_null_C3_mean']:.6f} +/- {a2a['slm_0_60_diff_null_C3_std']:.6f} "
          f"(rejection={a2a['slm_systematic_rejection_factor']:.1f}x, 5sigma thresh={a2a['pre_registered_5sigma_C3_threshold']:.5f})")

    a2b = run_audit_2b_stokes_depol_mc(rng, n_trials=10000)
    for t in a2b["tiers"]:
        print(f"  2B (Stokes {t['tier']:22s}): shot={t['shot_noise_stokes']:.2e} | "
              f"1sig={t['total_1sigma_depol']:.2e} | 5sig S7 leak={t['min_detectable_5sigma_S7_leak_frac']:.2e}")

    a2c = run_audit_2c_opposed_fp_mc(rng, n_trials=10000)
    for t in a2c["tiers"]:
        print(f"  2C (Opposed/FP {t['tier']:28s}): 5sig dphi={t['min_detectable_5sigma_dphi_rad']:.2e} rad | "
              f"5sig dn={t['min_detectable_5sigma_dn']:.2e} | dL={t['min_detectable_5sigma_dL_m']:.2e} m")

    results = {
        "meta": {
            "paper": "Paper X Block 2 — Protocol B Pre-Registered Sensitivity Budget & Tabletop BOM",
            "lambda_nm": LAMBDA_NM,
            "photon_energy_J": E_PHOTON,
            "rng_seed": 20270714,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
        "audit_2a_lg3_slm_rotation_mc": a2a,
        "audit_2b_stokes_depolarization_mc": a2b,
        "audit_2c_opposed_fp_sensitivity_mc": a2c,
        "hardware_bom": build_hardware_bom(),
        "pre_registered_null_gates": {
            "gate_B1_LG3_120deg": "PASS requires C3_diff > 5*sigma_null AND lab-frame phase |phi3(rot=30) - phi3(rot=0)| < 15 deg (SLM-defect co-rotation of 90 deg triggers immediate NULL_HELD).",
            "gate_B2_Peres_Stokes": "PASS requires differential depolarization (1 - DoP_tot) > 5*sigma_depol AND non-zero beyond-Jones AB/BA residual after calibrating classical SU(2) waveplate retardance.",
            "gate_B3_Opposed_FP": "PASS requires synchronous 180-deg vs 90-deg cavity detuning |Delta_phi| > 5*sigma_dphi surviving 3 dB coupler swap and vacuum-pressure sweep (0 -> 10^-5 Torr); otherwise NULL_HELD.",
        },
    }

    out_path = LOG_DIR / "paper10_block2_bench_budget_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Block 2 results -> {out_path}")


if __name__ == "__main__":
    main()
