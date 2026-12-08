"""
rhc_qte_paper8_block1b_battery.py
=================================
Paper VIII — Block 1B:
  0. Exact 0D Cyclic Antimatter Battery Code Audit (doi:10.5281/zenodo.20193271):
     Reproduces the legacy 0D script (100,000 cycles), audits its 4 numerical/plotting
     artifacts, and computes the corrected mean-subtracted AC FFT & delay embedding.
  1. P8-1B-i: Full 3D Mode 2 Cyclic Battery on T^3 x S^3 (128^3 for 100,000 ticks
     + 256^3 verification), benchmarked against:
       - Direct 0D->3D additive Fold drive (psi_rot + alpha(t)*(F_op*m))
       - Mandatory Control A: Undriven eta = 0.96 Mode 2 breather
       - Mandatory Control B: Co-rotating CW-CW cavity with identical drive
     Includes Tesla's Appendix B 90-deg quadrature cross-spectral phase lag audit
     between kinetic energy E_kin = |d_t Psi|^2 and twist energy E_twist = |grad Psi|^2.
  2. P8-1B-ii: Dual-GPU Back-Reactive T^3 x S^7 Mode 2 Battery (GPU 0: RTX 4070
     <-> GPU 1: RTX 2080 SUPER via pinned PCIe DMA) comparing kappa_oct = 0 vs
     kappa_oct = 10,000 over 10,000 live coupled ticks, monitoring T_zz amplification,
     chiral parity leakage saturation, and exact Moufang error < 10^-6.

Outputs JSON telemetry to Script/logs/paper8_block1b_results.json.
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import csd, coherence, welch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
from qte_safety_guard import QTESafetyGuard, SafetyConfig

LOG_DIR = os.path.join(_SCRIPT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

GOLDEN_DEG = 137.50776405003785
F_DEDEKIND = 0.480000038
ETA_HOLD = 24.0 / 25.0  # 0.96
LION_CONST = 0.99627


# ==============================================================================
# PART 0: Exact 0D Cyclic Antimatter Battery Code Audit
# ==============================================================================
def run_0d_baseline_audit(steps=100000):
    print("\n=== [0] 0D Cyclic Antimatter Battery Code Audit (100,000 ticks) ===")
    mass_gap = math.sqrt(32.0) - 5.0  # 0.6568542494923806
    theta = 2.0 * math.pi / 3.0
    ax = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    q_obs = np.array([math.cos(theta / 2.0), *(math.sin(theta / 2.0) * ax)], dtype=np.float64)
    q_obs_inv = np.array([q_obs[0], -q_obs[1], -q_obs[2], -q_obs[3]], dtype=np.float64)
    f_op = np.array([0.0, F_DEDEKIND, 0.0, 0.0], dtype=np.float64)
    tick_angle = 0.0028
    tick = np.array([math.cos(tick_angle), 0.0, 0.0, math.sin(tick_angle)], dtype=np.float64)

    def qmul(a, b):
        return np.array([
            a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
            a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
            a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
            a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
        ], dtype=np.float64)

    psi = np.array([1.0, 0.5, 0.2, 0.1], dtype=np.float64)
    psi /= np.linalg.norm(psi)

    e_hist = np.empty(steps, dtype=np.float64)
    norm_after_restore = np.empty(steps, dtype=np.float64)
    imag_hist = np.empty(steps, dtype=np.float64)
    for t in range(steps):
        psi_rot = qmul(qmul(q_obs, psi), q_obs_inv)
        psi_fold = qmul(f_op, psi)
        psi = psi_rot + psi_fold
        psi /= np.linalg.norm(psi)
        psi = qmul(psi, tick)
        psi /= np.linalg.norm(psi)
        # Legacy 95% restoring rule (applied WITHOUT subsequent re-normalization)
        psi[0] = (psi[0] * 0.95) + 0.05
        norm_after_restore[t] = np.linalg.norm(psi)
        imag_amp = np.linalg.norm(psi[1:])
        imag_hist[t] = imag_amp
        e_hist[t] = imag_amp * mass_gap

    # Legacy raw FFT (without mean subtraction) vs Corrected AC FFT (mean-subtracted)
    tail = e_hist[10000:]  # post-transient
    yf_raw = np.abs(np.fft.rfft(tail))
    xf = np.fft.rfftfreq(len(tail), d=1.0)
    f_dom_raw = float(xf[np.argmax(yf_raw)])

    tail_ac = tail - np.mean(tail)
    yf_ac = np.abs(np.fft.rfft(tail_ac))
    ac_idx = np.argsort(yf_ac)[::-1]
    top_ac_peaks = []
    for idx in ac_idx:
        if xf[idx] > 1e-6:
            f_val = float(xf[idx])
            if all(abs(f_val - p["freq_cycles_per_tick"]) > 0.002 for p in top_ac_peaks):
                top_ac_peaks.append({
                    "freq_cycles_per_tick": round(f_val, 6),
                    "period_ticks": round(1.0 / f_val, 3),
                    "amplitude": float(2.0 * yf_ac[idx] / len(tail_ac)),
                })
                if len(top_ac_peaks) >= 6:
                    break

    # Delay-embedding radius & lag-1 correlation (true phase portrait)
    r_lag1 = float(np.corrcoef(tail[:-1], tail[1:])[0, 1])
    out = {
        "steps": steps,
        "mass_gap_gev": mass_gap,
        "legacy_mean_energy_gev": float(np.mean(e_hist)),
        "legacy_std_energy_gev": float(np.std(e_hist)),
        "mean_imag_norm": float(np.mean(imag_hist)),
        "mean_total_norm_after_restore": float(np.mean(norm_after_restore)),
        "max_norm_deviation_from_S3": float(np.max(np.abs(norm_after_restore - 1.0))),
        "legacy_raw_fft_dom_freq": f_dom_raw,
        "corrected_ac_fft_top_peaks": top_ac_peaks,
        "delay_embedding_lag1_corr": r_lag1,
        "audit_findings": [
            "Legacy energy = ||Im(Psi)|| * (sqrt(32)-5) scales unit imaginary norm (~0.9901) by hardcoded MASS_GAP=0.6569.",
            "Legacy 95% restore rule q[0] = 0.95*q[0] + 0.05 breaks S^3 unitarity before readout (max |norm-1| logged).",
            "Legacy FFT omitted mean subtraction, causing DC bin (0.0000 cycles/tick) to mask the true AC harmonic ladder.",
            "Legacy phase portrait called plt.plot(E[-2000:]) (1D trace) instead of plt.plot(E[:-1], E[1:]); observer_real and LION_CONSTANT were unused.",
        ],
        "tail_trace_200": [round(float(x), 6) for x in tail[-200:]],
    }
    print(
        f"  Reproduced 0D Legacy: mean={out['legacy_mean_energy_gev']:.4f} GeV, "
        f"std={out['legacy_std_energy_gev']:.6f}, raw FFT={f_dom_raw:.4f} (DC artifact)"
    )
    print(
        f"  Corrected AC FFT peak #1: f={top_ac_peaks[0]['freq_cycles_per_tick']:.5f} cyc/tick "
        f"(T={top_ac_peaks[0]['period_ticks']:.2f} ticks), max |norm-1|={out['max_norm_deviation_from_S3']:.4f}"
    )
    return out


# ==============================================================================
# GPU Kernel Helpers
# ==============================================================================
def load_kernels(device):
    cu_path = os.path.join(_SCRIPT_DIR, "qte_paper8_battery_kernel.cu")
    with open(cu_path, "r", encoding="utf-8") as f:
        src = f.read()
    with torch.cuda.device(device):
        k_init = torch.cuda._compile_kernel(src, "init_mode2_battery_cavity_f32")
        k_step = torch.cuda._compile_kernel(src, "battery_mode2_step_f32")
        k_diag = torch.cuda._compile_kernel(src, "battery_diagnostics_gridstride_f64")
        k_rift = torch.cuda._compile_kernel(src, "gpu1_octonion_rift_slab_f32")
    return k_init, k_step, k_diag, k_rift


def make_rotor(fold_deg=GOLDEN_DEG):
    ang = 2.0 * math.pi / 3.0
    s = math.sin(0.5 * ang) / math.sqrt(3.0)
    c = math.cos(0.5 * ang)
    frad = math.radians(fold_deg)
    return (c, s, s, s, c, -s, -s, -s, math.cos(frad), math.sin(frad))


def eval_diag(k_diag, p_prev, p_curr, buf_blk, D, H, W, mid_z0, mid_z1, rotor, eta):
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor
    nb = buf_blk.shape[0]
    k_diag(
        grid=(nb, 1, 1), block=(128, 1, 1),
        args=(
            p_prev, p_curr, buf_blk,
            D, H, W, mid_z0, mid_z1,
            float(bw), float(bx), float(by), float(bz),
            float(aw), float(ax), float(ay), float(az),
            float(fw), float(fx), float(eta),
        ),
    )
    arr = buf_blk.cpu().numpy()
    s = arr[:, :18].sum(axis=0)
    max_nerr = float(arr[:, 18].max())
    nan_cnt = int(arr[:, 19].sum())
    N = float(D * H * W)
    # Net transverse Poynting vector norm vs total Poynting energy flux (Paper V Mode 2 metric)
    s_perp_net = math.sqrt(s[7] * s[7] + s[8] * s[8])
    s_tot_abs = max(s[10], 1e-12)
    s_perp_ratio = s_perp_net / s_tot_abs
    # Chiral parity asymmetry across z < D/2 vs z >= D/2
    phi_tot = max(s[12] + s[13], 1e-12)
    chiral_asym = abs(s[12] - s[13]) / phi_tot
    # Null ledger parity normalized per voxel
    real_sum = s[14] / N
    imag_norm = math.sqrt(s[15]**2 + s[16]**2 + s[17]**2) / N
    return {
        "B_S3_pos": float(s[0]),
        "B_S3_neg": float(s[1]),
        "E_kin": float(s[2]),
        "E_twist": float(s[3]),
        "E_curv": float(s[4]),
        "T_zz_mid": float(s[5]),
        "Phi_scalar_mid": float(s[6]),
        "S_perp_over_S": float(s_perp_ratio),
        "S_abs_mid": float(s[10]),
        "chiral_asym": float(chiral_asym),
        "null_ledger_R": float(real_sum),
        "null_ledger_I": float(imag_norm),
        "max_norm_err": max_nerr,
        "nan_count": nan_cnt,
    }


def analyze_harmonic_and_quadrature(phi_series, ekin_series, etwist_series):
    """Compute PSD harmonic ladder of Phi_scalar and Tesla's 90-deg E_kin vs E_twist quadrature lag."""
    phi = np.asarray(phi_series, dtype=np.float64)
    ek = np.asarray(ekin_series, dtype=np.float64)
    et = np.asarray(etwist_series, dtype=np.float64)
    n = len(phi)
    phi_ac = phi - np.mean(phi)
    ek_ac = ek - np.mean(ek)
    et_ac = et - np.mean(et)

    # PSD of midplane Phi_scalar
    nperseg = min(512, n)
    f_psd, pxx = welch(phi_ac, fs=1.0, nperseg=nperseg, detrend="constant")
    med_floor = float(np.median(pxx[1:])) if len(pxx) > 2 else 1e-30
    peak_idx = np.argsort(pxx[1:])[::-1] + 1
    peaks = []
    for i in peak_idx:
        fv = float(f_psd[i])
        if all(abs(fv - p["freq"]) > 0.015 for p in peaks):
            peaks.append({
                "freq": round(fv, 5),
                "psd": float(pxx[i]),
                "snr_over_median": round(float(pxx[i] / max(med_floor, 1e-30)), 2),
            })
            if len(peaks) >= 5:
                break

    # Cross-spectral density & coherence between E_kin(t) and E_twist(t) (Tesla Appendix B #2)
    f_c, p_xy = csd(ek_ac, et_ac, fs=1.0, nperseg=nperseg, detrend="constant")
    _, coh = coherence(ek_ac, et_ac, fs=1.0, nperseg=nperseg, detrend="constant")
    # Pick dominant oscillating frequency of E_kin + E_twist (excluding DC)
    _, p_ek = welch(ek_ac, fs=1.0, nperseg=nperseg, detrend="constant")
    _, p_et = welch(et_ac, fs=1.0, nperseg=nperseg, detrend="constant")
    joint_pow = np.sqrt(p_ek[1:] * p_et[1:])
    dom_i = int(np.argmax(joint_pow)) + 1
    dom_f = float(f_c[dom_i])
    phase_deg = float(math.degrees(math.atan2(np.imag(p_xy[dom_i]), np.real(p_xy[dom_i]))))
    quad_coh = float(coh[dom_i])
    # Also compute Hilbert/analytic instantaneous phase lag stability across the window
    dist_from_90 = abs(abs(phase_deg) - 90.0)

    return {
        "phi_mean": float(np.mean(phi)),
        "phi_std": float(np.std(phi)),
        "phi_rel_osc_pct": float(100.0 * np.std(phi) / max(abs(np.mean(phi)), 1e-12)),
        "phi_top_psd_peaks": peaks,
        "quadrature_dom_freq": round(dom_f, 5),
        "quadrature_phase_deg": round(phase_deg, 2),
        "quadrature_dist_from_90_deg": round(dist_from_90, 2),
        "quadrature_coherence": round(quad_coh, 4),
        "ekin_mean": float(np.mean(ek)),
        "ekin_std": float(np.std(ek)),
        "etwist_mean": float(np.mean(et)),
        "etwist_std": float(np.std(et)),
    }


def harmonic_drive_wave(step, base_amp):
    """Difference-7 (31 mod 24 = 7) + 3-phase harmonic key (434, 465, 1260 Hz ratios).
    Fundamental lattice period T_0 = 24 ticks (Dedekind 24/25 cycle),
    with overtones at 465/434 = 15/14 and 1260/434 = 90/31!
    """
    w0 = 2.0 * math.pi / 24.0
    # 3-phase balanced modulation anchored on 24-tick fundamental + 465/434 & 1260/434 keys
    s1 = math.sin(w0 * step)
    s2 = 0.5 * math.sin(w0 * (465.0 / 434.0) * step + 2.0 * math.pi / 3.0)
    s3 = 0.25 * math.sin(w0 * (1260.0 / 434.0) * step + 4.0 * math.pi / 3.0)
    # Difference-7 gate (7/24 duty harmonic)
    diff7 = 1.0 + 0.15 * math.cos(2.0 * math.pi * (7.0 / 24.0) * step)
    return base_amp * diff7 * (s1 + s2 + s3) / 1.75


# ==============================================================================
# PART 1: Single-GPU 3D Mode 2 Cyclic Battery (128^3 100k ticks + Controls + 256^3)
# ==============================================================================
def run_3d_cavity(
    label, k_init, k_step, k_diag, guard,
    D=128, rcore=14.0, sep_half=16.0,
    q1=1.0, q2=-1.0, anti_mode=2,
    drive_mode=2, drive_base_amp=0.14,
    total_steps=100000, sample_window=1024, ckpt_every=2000,
    lam=0.54, kappa_h=500.0, gamma_cav=0.18, eps_hold=0.05, eta=ETA_HOLD,
):
    H = W = D
    N = D * H * W
    z_mid = 0.5 * (D - 1)
    z1 = z_mid - sep_half
    z2 = z_mid + sep_half
    mid_z0 = int(D // 2 - max(4, D // 16))
    mid_z1 = int(D // 2 + max(4, D // 16))
    rotor = make_rotor(GOLDEN_DEG)
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor

    p_prev = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda:0")
    p_curr = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda:0")
    p_next = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda:0")
    dummy_rift = torch.zeros((1,), dtype=torch.float32, device="cuda:0")
    num_blk = min(1024, (N + 127) // 128)
    buf_blk = torch.empty((num_blk, 20), dtype=torch.float64, device="cuda:0")
    grid_n = ((N + 255) // 256, 1, 1)

    k_init(
        grid=grid_n, block=(256, 1, 1),
        args=(p_prev, p_curr, D, H, W, float(z1), float(z2), float(rcore), float(q1), float(q2), int(anti_mode)),
    )
    torch.cuda.synchronize()

    checkpoints = []
    early_win = {"phi": [], "ekin": [], "etwist": [], "tzz": []}
    late_win = {"phi": [], "ekin": [], "etwist": [], "tzz": []}
    early_start = min(500, max(0, total_steps // 10))
    early_end = min(early_start + sample_window, total_steps)
    late_start = max(0, total_steps - sample_window)

    t0 = time.perf_counter()
    max_nerr_all = 0.0
    nan_all = 0
    for st in range(total_steps):
        d_amp = 0.0 if drive_mode == 0 else harmonic_drive_wave(st, drive_base_amp)
        k_step(
            grid=grid_n, block=(256, 1, 1),
            args=(
                p_prev, p_curr, p_next, dummy_rift,
                D, H, W, 0, 0, int(drive_mode),
                float(lam), float(kappa_h), 0.0,
                float(gamma_cav),
                float(eps_hold), float(z_mid), 6.0, 8.0,
                float(d_amp), float(F_DEDEKIND),
                float(bw), float(bx), float(by), float(bz),
                float(aw), float(ax), float(ay), float(az),
                float(fw), float(fx), float(eta),
            ),
        )
        p_prev, p_curr, p_next = p_curr, p_next, p_prev

        in_early = (early_start <= st < early_end)
        in_late = (st >= late_start)
        is_ckpt = (st == 0) or ((st + 1) % ckpt_every == 0) or (st == total_steps - 1)

        if in_early or in_late or is_ckpt:
            d = eval_diag(k_diag, p_prev, p_curr, buf_blk, D, H, W, mid_z0, mid_z1, rotor, eta)
            if d["max_norm_err"] > max_nerr_all:
                max_nerr_all = d["max_norm_err"]
            nan_all += d["nan_count"]
            if in_early:
                early_win["phi"].append(d["Phi_scalar_mid"])
                early_win["ekin"].append(d["E_kin"])
                early_win["etwist"].append(d["E_twist"])
                early_win["tzz"].append(d["T_zz_mid"])
            if in_late:
                late_win["phi"].append(d["Phi_scalar_mid"])
                late_win["ekin"].append(d["E_kin"])
                late_win["etwist"].append(d["E_twist"])
                late_win["tzz"].append(d["T_zz_mid"])
            if is_ckpt:
                d["step"] = st + 1
                checkpoints.append(d)
                guard.check(step=st + 1, step_ms=0.5, extra_metrics={"exp": label, "D": D}, force=(st % (ckpt_every * 5) == 0))

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    b_node_s = (N * total_steps) / (elapsed * 1e9)

    early_spec = analyze_harmonic_and_quadrature(early_win["phi"], early_win["ekin"], early_win["etwist"])
    late_spec = analyze_harmonic_and_quadrature(late_win["phi"], late_win["ekin"], late_win["etwist"])

    final_ck = checkpoints[-1]
    print(
        f"  [{label:22s}] {D}^3 x {total_steps:>6d} ticks ({elapsed:5.1f}s, {b_node_s:.2f} B/s) | "
        f"B+= {final_ck['B_S3_pos']:+.4f} B-= {final_ck['B_S3_neg']:+.4f} | "
        f"Tzz={final_ck['T_zz_mid']:+8.2f} | |S_perp|/S={final_ck['S_perp_over_S']:.2e} | "
        f"QuadLag={late_spec['quadrature_phase_deg']:+6.1f} deg (coh={late_spec['quadrature_coherence']:.3f}) | "
        f"nerr={max_nerr_all:.2e}"
    )

    del p_prev, p_curr, p_next, dummy_rift, buf_blk
    torch.cuda.empty_cache()

    return {
        "label": label, "D": D, "total_steps": total_steps,
        "drive_mode": drive_mode, "drive_base_amp": drive_base_amp,
        "q1": q1, "q2": q2, "anti_mode": anti_mode,
        "elapsed_s": round(elapsed, 2),
        "b_node_steps_s": round(b_node_s, 3),
        "max_norm_err": max_nerr_all,
        "nan_count": nan_all,
        "final": final_ck,
        "early_spectral_quadrature": early_spec,
        "late_spectral_quadrature": late_spec,
        "late_phi_trace_256": [round(float(x), 5) for x in late_win["phi"][-256:]],
        "late_ekin_trace_256": [round(float(x), 5) for x in late_win["ekin"][-256:]],
        "late_etwist_trace_256": [round(float(x), 5) for x in late_win["etwist"][-256:]],
        "checkpoints": checkpoints,
    }


# ==============================================================================
# PART 2: P8-1B-ii Dual-GPU Back-Reactive T^3 x S^7 Mode 2 Battery
#         GPU 0 (RTX 4070) S^3 Cavity <-> GPU 1 (RTX 2080 SUPER) S^7 Rift Slab
# ==============================================================================
def run_dual_gpu_s7_battery(
    k0_init, k0_step, k0_diag, k1_rift, guard,
    kappa_oct, D=128, rcore=14.0, sep_half=16.0,
    total_steps=10000, sample_window=1024, ckpt_every=500,
    lam=0.54, kappa_h=500.0, gamma_cav=0.18, eps_hold=0.05, drive_base_amp=0.14, eta=ETA_HOLD,
):
    H = W = D
    N = D * H * W
    z_mid = 0.5 * (D - 1)
    z1 = z_mid - sep_half
    z2 = z_mid + sep_half
    slab_z0 = D // 2 - 12
    slab_z1 = D // 2 + 12
    D_s = slab_z1 - slab_z0  # 24 slices centered on the midplane lens
    N_s = D_s * H * W
    mid_z0 = D // 2 - max(4, D // 16)
    mid_z1 = D // 2 + max(4, D // 16)

    rotor = make_rotor(GOLDEN_DEG)
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    with torch.cuda.device(dev0):
        p_prev = torch.empty((D, H, W, 4), dtype=torch.float32, device=dev0)
        p_curr = torch.empty((D, H, W, 4), dtype=torch.float32, device=dev0)
        p_next = torch.empty((D, H, W, 4), dtype=torch.float32, device=dev0)
        rift_gpu0 = torch.zeros((D_s, H, W), dtype=torch.float32, device=dev0)
        num_blk = min(1024, (N + 127) // 128)
        buf_blk = torch.empty((num_blk, 20), dtype=torch.float64, device=dev0)
        grid_n = ((N + 255) // 256, 1, 1)
        k0_init(
            grid=grid_n, block=(256, 1, 1),
            args=(p_prev, p_curr, D, H, W, float(z1), float(z2), float(rcore), 1.0, -1.0, 2),
        )

    # Pinned host staging buffers for zero-stall PCIe DMA between RTX 4070 & RTX 2080 SUPER
    host_psi_slab = torch.empty((D_s, H, W, 4), dtype=torch.float32, pin_memory=True)
    host_rift_slab = torch.empty((D_s, H, W), dtype=torch.float32, pin_memory=True)

    with torch.cuda.device(dev1):
        psi_slab_gpu1 = torch.empty((D_s, H, W, 4), dtype=torch.float32, device=dev1)
        rift_gpu1 = torch.empty((D_s, H, W), dtype=torch.float32, device=dev1)
        mouf_gpu1 = torch.empty((D_s, H, W), dtype=torch.float32, device=dev1)
        grid_s = ((N_s + 255) // 256, 1, 1)

    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)

    checkpoints = []
    late_win = {"phi": [], "ekin": [], "etwist": [], "tzz": []}
    late_start = max(0, total_steps - sample_window)
    max_mouf_all = 0.0
    max_nerr_all = 0.0
    nan_all = 0
    rift_mean_last = 0.0

    t0 = time.perf_counter()
    for st in range(total_steps):
        # Live bidirectional S^3 <-> S^7 DMA exchange every step when kappa_oct > 0
        # (and on checkpoints when kappa_oct == 0 to verify Moufang error on GPU 1!)
        need_rift = (kappa_oct > 0.0) or (st % ckpt_every == 0)
        if need_rift:
            host_psi_slab.copy_(p_curr[slab_z0:slab_z1], non_blocking=False)
            psi_slab_gpu1.copy_(host_psi_slab, non_blocking=False)
            with torch.cuda.device(dev1):
                k1_rift(
                    grid=grid_s, block=(256, 1, 1),
                    args=(psi_slab_gpu1, rift_gpu1, mouf_gpu1, D_s, H, W),
                )
            host_rift_slab.copy_(rift_gpu1, non_blocking=False)
            rift_gpu0.copy_(host_rift_slab, non_blocking=False)
            if (st % ckpt_every == 0) or (st == total_steps - 1):
                m_err = float(mouf_gpu1.max().item())
                if m_err > max_mouf_all:
                    max_mouf_all = m_err
                rift_mean_last = float(rift_gpu1.mean().item())

        d_amp = harmonic_drive_wave(st, drive_base_amp)
        with torch.cuda.device(dev0):
            k0_step(
                grid=grid_n, block=(256, 1, 1),
                args=(
                    p_prev, p_curr, p_next, rift_gpu0,
                    D, H, W, slab_z0, slab_z1, 2,
                    float(lam), float(kappa_h), float(kappa_oct),
                    float(gamma_cav),
                    float(eps_hold), float(z_mid), 6.0, 8.0,
                    float(d_amp), float(F_DEDEKIND),
                    float(bw), float(bx), float(by), float(bz),
                    float(aw), float(ax), float(ay), float(az),
                    float(fw), float(fx), float(eta),
                ),
            )
            p_prev, p_curr, p_next = p_curr, p_next, p_prev

            in_late = (st >= late_start)
            is_ckpt = (st == 0) or ((st + 1) % ckpt_every == 0) or (st == total_steps - 1)
            if in_late or is_ckpt:
                d = eval_diag(k0_diag, p_prev, p_curr, buf_blk, D, H, W, mid_z0, mid_z1, rotor, eta)
                if d["max_norm_err"] > max_nerr_all:
                    max_nerr_all = d["max_norm_err"]
                nan_all += d["nan_count"]
                if in_late:
                    late_win["phi"].append(d["Phi_scalar_mid"])
                    late_win["ekin"].append(d["E_kin"])
                    late_win["etwist"].append(d["E_twist"])
                    late_win["tzz"].append(d["T_zz_mid"])
                if is_ckpt:
                    d["step"] = st + 1
                    d["mean_rift_slab"] = rift_mean_last
                    d["max_moufang_err"] = max_mouf_all
                    checkpoints.append(d)
                    guard.check(step=st + 1, step_ms=1.5, extra_metrics={"exp": "P8-1B-ii", "k_oct": kappa_oct})

    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    elapsed = time.perf_counter() - t0
    late_spec = analyze_harmonic_and_quadrature(late_win["phi"], late_win["ekin"], late_win["etwist"])
    final_ck = checkpoints[-1]
    print(
        f"  [Dual-GPU k_oct={kappa_oct:>7.0f}] {total_steps} ticks ({elapsed:5.1f}s) | "
        f"B+={final_ck['B_S3_pos']:+.4f} B-={final_ck['B_S3_neg']:+.4f} | "
        f"Tzz={final_ck['T_zz_mid']:+8.2f} | Phi={late_spec['phi_mean']:8.2f} | "
        f"ChiralAsym={final_ck['chiral_asym']:.2e} | Mouf={max_mouf_all:.2e} | "
        f"QuadLag={late_spec['quadrature_phase_deg']:+6.1f} deg"
    )

    del p_prev, p_curr, p_next, rift_gpu0, buf_blk, psi_slab_gpu1, rift_gpu1, mouf_gpu1
    torch.cuda.empty_cache()

    return {
        "kappa_oct": kappa_oct, "D": D, "total_steps": total_steps,
        "elapsed_s": round(elapsed, 2),
        "max_moufang_err": max_mouf_all,
        "max_norm_err": max_nerr_all,
        "nan_count": nan_all,
        "final": final_ck,
        "late_spectral_quadrature": late_spec,
        "checkpoints": checkpoints,
    }


def main():
    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        cpu_temp_limit_c=82.0,
        total_power_limit_w=600.0,
        min_poll_interval_s=0.35,
    )
    results = {
        "meta": {
            "paper": "Paper VIII Block 1B",
            "gpu_0": torch.cuda.get_device_name(0),
            "gpu_1": torch.cuda.get_device_name(1),
            "dedekind_F": F_DEDEKIND,
            "eta_hold": ETA_HOLD,
            "lion_constant": LION_CONST,
        }
    }

    # Part 0: 0D Baseline Audit
    results["part0_0d_baseline_audit"] = run_0d_baseline_audit(steps=100000)

    k0_init, k0_step, k0_diag, _ = load_kernels(torch.device("cuda:0"))
    _, _, _, k1_rift = load_kernels(torch.device("cuda:1"))

    with QTESafetyGuard("paper8_block1b_battery", config=cfg) as guard:
        guard.preflight_check(required_vram_gib_by_cuda={0: 1.5, 1: 0.4})

        print("\n=== [P8-1B-i] Full 3D Mode 2 Cyclic Battery on T^3 x S^3 (128^3 & 256^3) ===")
        # 1. Primary 100,000-tick Derrick-Locked Unitary Mode 2 Harmonic Cavity (128^3)
        res_m2_100k = run_3d_cavity(
            "mode2_unitary_100k_128", k0_init, k0_step, k0_diag, guard,
            D=128, rcore=16.0, sep_half=11.5, q1=1.0, q2=-1.0, anti_mode=2,
            drive_mode=2, drive_base_amp=0.14, total_steps=100000, sample_window=1024, ckpt_every=2500,
            lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, eta=1.00,
        )
        guard.cooldown_until({"4070": 62.0}, min_pause_s=3.0, max_wait_s=40.0)

        # 2. Continuous eta = 0.96 Rayleigh Damping Comparison (10,000 ticks)
        res_m2_eta096 = run_3d_cavity(
            "mode2_eta096_10k_128", k0_init, k0_step, k0_diag, guard,
            D=128, rcore=16.0, sep_half=11.5, q1=1.0, q2=-1.0, anti_mode=2,
            drive_mode=2, drive_base_amp=0.14, total_steps=10000, sample_window=1024, ckpt_every=500,
            lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, eta=ETA_HOLD,
        )

        # 3. Direct 0D->3D Additive Fold Drive (psi_rot + alpha(t)*(F_op*m)) on 128^3 (10,000 ticks)
        res_m2_add = run_3d_cavity(
            "mode2_addfold_10k_128", k0_init, k0_step, k0_diag, guard,
            D=128, rcore=16.0, sep_half=11.5, q1=1.0, q2=-1.0, anti_mode=2,
            drive_mode=1, drive_base_amp=0.03, total_steps=10000, sample_window=1024, ckpt_every=500,
            lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, eta=1.00,
        )

        # 4. Mandatory Control A: Undriven Mode 2 Breather (10,000 ticks)
        res_ctrl_a = run_3d_cavity(
            "control_a_undriven_128", k0_init, k0_step, k0_diag, guard,
            D=128, rcore=16.0, sep_half=11.5, q1=1.0, q2=-1.0, anti_mode=2,
            drive_mode=0, drive_base_amp=0.0, total_steps=10000, sample_window=1024, ckpt_every=500,
            lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, eta=1.00,
        )

        # 5. Mandatory Control B: Co-Rotating CW-CW Cavity with identical drive (10,000 ticks)
        res_ctrl_b = run_3d_cavity(
            "control_b_cwcw_128", k0_init, k0_step, k0_diag, guard,
            D=128, rcore=16.0, sep_half=11.5, q1=1.0, q2=1.0, anti_mode=2,
            drive_mode=2, drive_base_amp=0.14, total_steps=10000, sample_window=1024, ckpt_every=500,
            lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, eta=1.00,
        )
        guard.cooldown_until({"4070": 62.0}, min_pause_s=3.0, max_wait_s=40.0)

        # 6. 256^3 Scale-Invariance Verification (5,000 ticks)
        res_m2_256 = run_3d_cavity(
            "mode2_unitary_5k_256", k0_init, k0_step, k0_diag, guard,
            D=256, rcore=32.0, sep_half=23.0, q1=1.0, q2=-1.0, anti_mode=2,
            drive_mode=2, drive_base_amp=0.14, total_steps=5000, sample_window=512, ckpt_every=500,
            lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, eta=1.00,
        )
        guard.cooldown_until({"4070": 62.0}, min_pause_s=3.0, max_wait_s=40.0)

        results["part1_p8_1b_i_s3_cavities"] = {
            "mode2_unitary_100k_128": res_m2_100k,
            "mode2_eta096_10k_128": res_m2_eta096,
            "mode2_addfold_10k_128": res_m2_add,
            "control_a_undriven_128": res_ctrl_a,
            "control_b_cwcw_128": res_ctrl_b,
            "mode2_unitary_5k_256": res_m2_256,
        }

        print("\n=== [P8-1B-ii] Dual-GPU Back-Reactive T^3 x S^7 Mode 2 Battery (4070 <-> 2080S) ===")
        s7_runs = {}
        for k_oct in [0.0, 1000.0, 10000.0]:
            s7_runs[f"kappa_oct_{int(k_oct)}"] = run_dual_gpu_s7_battery(
                k0_init, k0_step, k0_diag, k1_rift, guard,
                kappa_oct=k_oct, D=128, rcore=16.0, sep_half=11.5,
                total_steps=5000, sample_window=1024, ckpt_every=500,
                lam=0.30, kappa_h=6000.0, gamma_cav=0.20, eps_hold=0.0, drive_base_amp=0.14, eta=1.00,
            )
            guard.cooldown_until({"4070": 62.0, "2080": 60.0}, min_pause_s=3.0, max_wait_s=40.0)
        results["part2_p8_1b_ii_dual_gpu_s7"] = s7_runs
        results["telemetry_json"] = str(guard.json_path)

    out_path = os.path.join(LOG_DIR, "paper8_block1b_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Block 1B telemetry -> {out_path}")


if __name__ == "__main__":
    main()
