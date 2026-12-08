"""
rhc_qte_paper8_block1a_inertia.py
=================================
Paper VIII — Block 1A: Dynamic Inertial Mass (m = i, E = ic^2) and Relativistic
Mass-Shell Dispersion Verification on T^3 x S^3 (128^3 and 256^3).

Experiments:
  0. NVRTC CUDA vs. PyTorch FP32 reference bit-parity check (32^3, 10 steps).
  1. P8-1A-i (Uncoupled / Fixed-gamma Sweep):
     Measures emergent soliton inertial mass m_measured and relaxation tau_inert
     under fixed gamma = 0.20 (m_wave = 4.0) across Dedekind eta in {0.96..1.00}
     and Fold angle theta_fold in {0, 22.5, 45, 90, 137.5078} deg, logging
     time-resolved R/I(t) and Mass Index (Lumos M3-3 guardrail).
  2. P8-1A-i (Impedance-Coupled Sweep on 128^3 and 256^3):
     Couples wave inertia directly to m_eff(eta) = (1 - eta) * 0.25 via
     gamma(eta) = 1 / (1 + alpha_I * m_eff(eta)), alpha_I = 400 (m_wave in [0, 4]),
     verifying linear m_measured tracking and zero-inertia collapse at eta = 1.00.
  3. P8-1A-ii (Relativistic Mass-Shell Dispersion on 128^3 and 256^3):
     Measures canonical lattice energy E = E_kin + E_grad and canonical field
     momentum p_z = -<d_t Psi, d_z Psi> across velocity sweep beta = v/c_lat in
     [0.00 .. 0.65], strictly isolating Tesla's sub-dispersive Pea Threshold window
     (v_g < c_lat * sin(pi/8) = 0.382683 c_lat) vs high-beta dispersive roll-off,
     comparing hyperbolic E^2 - (p_z c_lat)^2 = M_0^2 c_lat^4 against parabolic E ~ p^2.

Outputs JSON telemetry to Script/logs/paper8_block1a_results.json.
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
from qte_safety_guard import QTESafetyGuard, SafetyConfig, SafetyTripError

LOG_DIR = os.path.join(_SCRIPT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

PEA_SIN = math.sin(math.pi / 8.0)  # 0.3826834323650898
GOLDEN_DEG = 137.50776405003785
LOST2_EPS = 2.0 / 7.0
LION_CONST = 0.99627


def load_kernels():
    cu_path = os.path.join(_SCRIPT_DIR, "qte_paper8_inertia_kernel.cu")
    with open(cu_path, "r", encoding="utf-8") as f:
        src = f.read()
    k_init = torch.cuda._compile_kernel(src, "init_hopfion_boosted_p8_f32")
    k_step = torch.cuda._compile_kernel(src, "stormer_verlet_inertia_step_f32")
    k_diag = torch.cuda._compile_kernel(src, "inertia_diagnostics_gridstride_f64")
    return k_init, k_step, k_diag


def make_rotor_params(theta_fold_deg=GOLDEN_DEG, active_adjoint=True):
    """Build exact 120-deg cyclic adjoint + configurable Fold angle rotor params."""
    if active_adjoint:
        ang = 2.0 * math.pi / 3.0
        s = math.sin(0.5 * ang) / math.sqrt(3.0)
        c = math.cos(0.5 * ang)
        bw, bx, by, bz = c, s, s, s
        aw, ax, ay, az = c, -s, -s, -s
    else:
        bw, bx, by, bz = 1.0, 0.0, 0.0, 0.0
        aw, ax, ay, az = 1.0, 0.0, 0.0, 0.0
    frad = math.radians(theta_fold_deg)
    fw, fx = math.cos(frad), math.sin(frad)
    return bw, bx, by, bz, aw, ax, ay, az, fw, fx


def compute_diagnostics(k_diag, psi_prev, psi_curr, buf_blk, D, H, W, lam, kappa_h, rotor, eta):
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor
    num_blocks = buf_blk.shape[0]
    k_diag(
        grid=(num_blocks, 1, 1),
        block=(128, 1, 1),
        args=(
            psi_prev, psi_curr, buf_blk,
            D, H, W,
            float(lam), float(kappa_h),
            float(bw), float(bx), float(by), float(bz),
            float(aw), float(ax), float(ay), float(az),
            float(fw), float(fx), float(eta),
        ),
    )
    blk_cpu = buf_blk.cpu().numpy()
    s = blk_cpu[:, :13].sum(axis=0)
    max_nerr = float(blk_cpu[:, 13].max())
    nan_cnt = int(blk_cpu[:, 14].sum())
    lam_eff_core = float(blk_cpu[:, 15].sum()) / max(s[3], 1e-12)

    z_cent = (math.atan2(s[1], s[2]) / (2.0 * math.pi)) * D
    if z_cent < 0.0:
        z_cent += D
    r_over_i = float(s[8] / max(s[9], 1e-12))
    mass_idx = float(s[9] / max(s[8] + s[9], 1e-12))
    # Exact RMS imaginary fraction inside core: |Im| / sqrt(|Re|^2 + |Im|^2)
    r_perp = float(s[10] / max(s[3], 1e-12))
    return {
        "B_S3": float(s[0]),
        "z_cent": float(z_cent),
        "E_kin": float(s[4]),
        "E_kin_tang": float(s[12]),
        "E_grad": float(s[5]),
        "E_curv": float(s[6]),
        "p_z": float(s[7]),
        "R_over_I": r_over_i,
        "mass_index": mass_idx,
        "r_perp": r_perp,
        "core_voxels": float(s[11]),
        "lam_eff_core": lam_eff_core,
        "max_norm_err": max_nerr,
        "nan_count": nan_cnt,
    }


def unwrap_z(z_list, D):
    z_arr = np.array(z_list, dtype=np.float64)
    dz = np.diff(z_arr)
    dz = (dz + 0.5 * D) % D - 0.5 * D
    out = np.empty_like(z_arr)
    out[0] = z_arr[0]
    out[1:] = z_arr[0] + np.cumsum(dz)
    return out


# ==============================================================================
# 0. NVRTC CUDA vs. Independent PyTorch Reference Parity Check (32^3, 10 steps)
# ==============================================================================
def run_parity_check(k_init, k_step):
    print("\n=== [0] NVRTC CUDA vs. PyTorch Reference Parity Check (32^3, 10 steps) ===")
    D = H = W = 32
    N = D * H * W
    lam, kappa_h, gam, gdrv, ez, eta = 0.54, 500.0, 0.20, 0.20, LOST2_EPS, 0.96
    rotor = make_rotor_params(GOLDEN_DEG, active_adjoint=True)
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor

    p_prev = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    p_curr = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    p_next = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")

    grid_n = ((N + 255) // 256, 1, 1)
    k_init(
        grid=grid_n, block=(256, 1, 1),
        args=(p_prev, p_curr, D, H, W, 8.0, 0.0, float(math.sqrt(lam / 6.0))),
    )
    ref_prev = p_prev.clone()
    ref_curr = p_curr.clone()

    def pt_rotor(m):
        mw, mx, my, mz = m[..., 0], m[..., 1], m[..., 2], m[..., 3]
        lw = bw * mw - bx * mx - by * my - bz * mz
        lx = bw * mx + bx * mw + by * mz - bz * my
        ly = bw * my - bx * mz + by * mw + bz * mx
        lz = bw * mz + bx * my - by * mx + bz * mw
        sw = lw * aw - lx * ax - ly * ay - lz * az
        sx = lw * ax + lx * aw + ly * az - lz * ay
        sy = lw * ay - lx * az + ly * aw + lz * ax
        sz = lw * az + lx * ay - ly * ax + lz * aw
        nw = sw * fw - sx * fx
        nx = sw * fx + sx * fw
        ny = (sy * fw + sz * fx) * eta
        nz = (sz * fw - sy * fx) * eta
        return torch.stack([nw, nx, ny, nz], dim=-1)

    for _ in range(10):
        # NVRTC step
        k_step(
            grid=grid_n, block=(256, 1, 1),
            args=(
                p_prev, p_curr, p_next,
                D, H, W, float(lam), float(kappa_h), float(gam), float(gdrv), float(ez),
                float(bw), float(bx), float(by), float(bz),
                float(aw), float(ax), float(ay), float(az),
                float(fw), float(fx), float(eta),
            ),
        )
        p_prev, p_curr, p_next = p_curr, p_next, p_prev

        # Pure PyTorch step
        c = ref_curr
        xf = torch.roll(c, -1, dims=2)
        xn = torch.roll(c,  1, dims=2)
        yf = torch.roll(c, -1, dims=1)
        yn = torch.roll(c,  1, dims=1)
        zf = torch.roll(c, -1, dims=0)
        zn = torch.roll(c,  1, dims=0)

        dx = 0.5 * (xf - xn)
        dy = 0.5 * (yf - yn)
        dz = 0.5 * (zf - zn)

        def mc_L(d):
            cw, cx, cy, cz = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
            dw, di, dj, dk = d[..., 0], d[..., 1], d[..., 2], d[..., 3]
            return torch.stack([
                cw * di - cx * dw - cy * dk + cz * dj,
                cw * dj + cx * dk - cy * dw - cz * di,
                cw * dk - cx * dj + cy * di - cz * dw,
            ], dim=-1)

        Lx, Ly, Lz = mc_L(dx), mc_L(dy), mc_L(dz)
        cxy = 2.0 * torch.cross(Lx, Ly, dim=-1)
        cyz = 2.0 * torch.cross(Ly, Lz, dim=-1)
        czx = 2.0 * torch.cross(Lz, Lx, dim=-1)
        f2 = (cxy ** 2).sum(-1) + (cyz ** 2).sum(-1) + (czx ** 2).sum(-1)
        lam_eff = (lam / (1.0 + kappa_h * f2)).unsqueeze(-1)
        lap = (lam_eff / 6.0) * (xn + xf + yn + yf + zn + zf - 6.0 * c)

        pr = pt_rotor(ref_prev)
        pr = pr * torch.rsqrt((pr ** 2).sum(-1, keepdim=True) + 1e-12)
        m = c + (1.0 - gam) * (c - pr) + lap

        vz = (lam / 3.0) * ez
        d2z = zf - 2.0 * c + zn
        m = m + gdrv * (-vz * dz + 0.5 * vz * vz * d2z)
        rot = pt_rotor(m)
        ref_next = rot * torch.rsqrt((rot ** 2).sum(-1, keepdim=True) + 1e-12)
        ref_prev, ref_curr = ref_curr, ref_next

    torch.cuda.synchronize()
    max_diff = float((p_curr - ref_curr).abs().max().item())
    mean_diff = float((p_curr - ref_curr).abs().mean().item())
    print(f"  NVRTC vs PyTorch max |dPsi| = {max_diff:.3e}, mean = {mean_diff:.3e}  [{'PASS' if max_diff < 1e-5 else 'FAIL'}]")
    return {"max_abs_diff": max_diff, "mean_abs_diff": mean_diff, "pass": bool(max_diff < 1e-5)}


# ==============================================================================
# Helper: Single driven acceleration run
# ==============================================================================
def run_driven_acceleration(
    k_init, k_step, k_diag,
    D, rcore, lam, kappa_h,
    gamma_damp, gamma_drive, eps_z,
    eta, theta_fold_deg,
    n_warmup=20, n_drive=80, active_adjoint=True,
):
    H = W = D
    N = D * H * W
    c_lat = math.sqrt(lam / 6.0)
    rotor = make_rotor_params(theta_fold_deg, active_adjoint=active_adjoint)
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor

    p_prev = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    p_curr = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    p_next = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    num_blk = min(1024, (N + 127) // 128)
    buf_blk = torch.empty((num_blk, 16), dtype=torch.float64, device="cuda")

    grid_n = ((N + 255) // 256, 1, 1)
    k_init(
        grid=grid_n, block=(256, 1, 1),
        args=(p_prev, p_curr, D, H, W, float(rcore), 0.0, float(c_lat)),
    )

    # Warmup with zero thrust so static core settles before impulse onset
    for _ in range(n_warmup):
        k_step(
            grid=grid_n, block=(256, 1, 1),
            args=(
                p_prev, p_curr, p_next,
                D, H, W, float(lam), float(kappa_h), float(gamma_damp), float(gamma_drive), 0.0,
                float(bw), float(bx), float(by), float(bz),
                float(aw), float(ax), float(ay), float(az),
                float(fw), float(fx), float(eta),
            ),
        )
        p_prev, p_curr, p_next = p_curr, p_next, p_prev

    # Capture t=0 baseline right before thrust engagement
    hist = [compute_diagnostics(k_diag, p_prev, p_curr, buf_blk, D, H, W, lam, kappa_h, rotor, eta)]
    t0 = time.perf_counter()
    for _ in range(n_drive):
        k_step(
            grid=grid_n, block=(256, 1, 1),
            args=(
                p_prev, p_curr, p_next,
                D, H, W, float(lam), float(kappa_h), float(gamma_damp), float(gamma_drive), float(eps_z),
                float(bw), float(bx), float(by), float(bz),
                float(aw), float(ax), float(ay), float(az),
                float(fw), float(fx), float(eta),
            ),
        )
        p_prev, p_curr, p_next = p_curr, p_next, p_prev
        hist.append(compute_diagnostics(k_diag, p_prev, p_curr, buf_blk, D, H, W, lam, kappa_h, rotor, eta))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    z_unw = unwrap_z([h["z_cent"] for h in hist], D)
    v_z = np.diff(z_unw)                 # velocity at t = 1..n_drive
    a_z = np.diff(v_z)                   # acceleration at t = 1..n_drive-1

    v_cmd = (lam / 3.0) * eps_z          # theoretical steady-state velocity
    v_ss = float(np.mean(v_z[-20:]))     # empirical steady-state velocity
    a_onset = float(v_z[0])              # step-1 velocity jump from rest = a_z(0+)
    # Effective inertial mass from initial acceleration: m_imp = v_cmd / a_onset - 1
    # Recall for exact discrete ODE: v_n = (1-g)*v_{n-1} + g*v_cmd -> v_1 = g*v_cmd
    # So (v_cmd / v_1) - 1 = (1 - g) / g = m_wave!
    m_imp = float(v_ss / max(a_onset, 1e-9) - 1.0) if a_onset > 1e-9 else float("nan")
    # Also compute integral relaxation time: sum_{t=1}^{T} (1 - v_z(t)/v_ss) = (1-g)/g = m_wave
    frac_deficit = np.clip(1.0 - v_z[:min(40, len(v_z))] / max(v_ss, 1e-9), -0.5, 1.5)
    m_tau_int = float(np.sum(frac_deficit))

    # Direct F_drive / a_z_mean during ramp-up (first 3 steps where v < 0.7 v_ss)
    a_early = float(np.mean(a_z[:3])) if len(a_z) >= 3 else a_onset
    m_F_over_a = float(eps_z / max(a_onset, 1e-9))

    r_over_i_series = [h["R_over_I"] for h in hist]
    mass_idx_series = [h["mass_index"] for h in hist]
    b_s3_series = [h["B_S3"] for h in hist]

    return {
        "D": D, "rcore": rcore, "lam": lam, "kappa_h": kappa_h,
        "gamma_damp": gamma_damp, "gamma_drive": gamma_drive,
        "m_wave_theory": float((1.0 - gamma_damp) / max(gamma_damp, 1e-9)),
        "eps_z": eps_z, "eta": eta, "theta_fold_deg": theta_fold_deg,
        "v_cmd": v_cmd, "v_ss": v_ss, "v_step1": a_onset,
        "a_early_3step": a_early,
        "m_imp_ratio": m_imp,
        "m_tau_integral": m_tau_int,
        "m_F_over_a_onset": m_F_over_a,
        "B_S3_init": float(b_s3_series[0]),
        "B_S3_final": float(b_s3_series[-1]),
        "R_over_I_t0": float(r_over_i_series[0]),
        "R_over_I_peak_dev": float(max(r_over_i_series, key=lambda x: abs(x - r_over_i_series[0]))),
        "R_over_I_ss": float(np.mean(r_over_i_series[-20:])),
        "mass_index_t0": float(mass_idx_series[0]),
        "mass_index_ss": float(np.mean(mass_idx_series[-20:])),
        "E_curv_t0": float(hist[0]["E_curv"]),
        "E_curv_ss": float(np.mean([h["E_curv"] for h in hist[-20:]])),
        "E_grad_ss": float(np.mean([h["E_grad"] for h in hist[-20:]])),
        "E_kin_ss": float(np.mean([h["E_kin_tang"] for h in hist[-20:]])),
        "p_z_ss": float(np.mean([h["p_z"] for h in hist[-20:]])),
        "r_perp_t0": float(hist[0]["r_perp"]),
        "r_perp_ss": float(np.mean([h["r_perp"] for h in hist[-20:]])),
        "max_norm_err": float(max(h["max_norm_err"] for h in hist)),
        "nan_count": int(sum(h["nan_count"] for h in hist)),
        "elapsed_s": float(elapsed),
        "v_z_trace": [round(float(x), 6) for x in v_z[:30]],
        "R_over_I_trace": [round(float(x), 5) for x in r_over_i_series[:30]],
    }


# ==============================================================================
# 3. Experiment P8-1A-ii: Relativistic Mass-Shell Dispersion Sweep
# ==============================================================================
def run_dispersion_sweep(k_init, k_step, k_diag, D, rcore, lam=0.54, kappa_h=500.0, n_steps=25):
    H = W = D
    N = D * H * W
    c_lat = math.sqrt(lam / 6.0)
    # Conservative S^3 relativistic wave evolution: gamma=0, eta=1.0, identity rotor
    rotor = make_rotor_params(0.0, active_adjoint=False)
    bw, bx, by, bz, aw, ax, ay, az, fw, fx = rotor

    p_prev = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    p_curr = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    p_next = torch.empty((D, H, W, 4), dtype=torch.float32, device="cuda")
    num_blk = min(1024, (N + 127) // 128)
    buf_blk = torch.empty((num_blk, 16), dtype=torch.float64, device="cuda")
    grid_n = ((N + 255) // 256, 1, 1)

    betas = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, PEA_SIN, 0.45, 0.55, 0.65]
    rows = []
    E0_ref = None
    for beta in betas:
        vz_init = beta * c_lat
        k_init(
            grid=grid_n, block=(256, 1, 1),
            args=(p_prev, p_curr, D, H, W, float(rcore), float(vz_init), float(c_lat)),
        )
        # Measure initial + post-relaxation trajectory over n_steps
        z_hist = []
        d_list = []
        for s in range(n_steps):
            d = compute_diagnostics(k_diag, p_prev, p_curr, buf_blk, D, H, W, lam, kappa_h, rotor, 1.0)
            z_hist.append(d["z_cent"])
            if s >= n_steps - 10:
                d_list.append(d)
            k_step(
                grid=grid_n, block=(256, 1, 1),
                args=(
                    p_prev, p_curr, p_next,
                    D, H, W, float(lam), float(kappa_h), 0.0, 0.0, 0.0,
                    float(bw), float(bx), float(by), float(bz),
                    float(aw), float(ax), float(ay), float(az),
                    float(fw), float(fx), 1.0,
                ),
            )
            p_prev, p_curr, p_next = p_curr, p_next, p_prev
        torch.cuda.synchronize()

        z_unw = unwrap_z(z_hist, D)
        v_meas = float(np.mean(np.diff(z_unw[-10:])))
        # Hamiltonian E = E_kin_tang + E_grad (in wave units where dt=1, c=c_lat)
        E_kin = float(np.mean([d["E_kin_tang"] for d in d_list]))
        E_grad = float(np.mean([d["E_grad"] for d in d_list]))
        E_tot = E_kin + E_grad
        p_z = float(np.mean([d["p_z"] for d in d_list]))
        # Relativistic invariant mass-shell: M_inv * c^2 = sqrt(E^2 - (p_z * c_lat)^2)
        pc = p_z * c_lat
        ms_sq = E_tot * E_tot - pc * pc
        M_inv_c2 = math.sqrt(max(ms_sq, 0.0))
        if E0_ref is None:
            E0_ref = E_tot
        # Parabolic non-relativistic prediction: E_nr = E0 + (p_z * c_lat)^2 / (2 * E0)
        E_nr = E0_ref + (pc * pc) / (2.0 * E0_ref)
        # Exact relativistic prediction: E_rel = sqrt(E0^2 + (p_z * c_lat)^2)
        E_rel = math.sqrt(E0_ref * E0_ref + pc * pc)

        rel_ms_err_pct = 100.0 * abs(M_inv_c2 - E0_ref) / E0_ref
        rel_E_err_pct = 100.0 * abs(E_tot - E_rel) / E_rel
        nr_E_err_pct = 100.0 * abs(E_tot - E_nr) / E_nr

        rows.append({
            "beta_init": float(beta),
            "in_pea_window": bool(beta <= PEA_SIN + 1e-6),
            "v_meas": v_meas,
            "beta_meas": float(v_meas / c_lat),
            "E_kin": E_kin,
            "E_grad": E_grad,
            "E_tot": E_tot,
            "p_z": p_z,
            "p_z_c": pc,
            "M_inv_c2": M_inv_c2,
            "E0_ref": E0_ref,
            "mass_shell_err_pct": rel_ms_err_pct,
            "E_rel_pred": E_rel,
            "E_rel_err_pct": rel_E_err_pct,
            "E_nr_pred": E_nr,
            "E_nr_err_pct": nr_E_err_pct,
            "B_S3": float(np.mean([d["B_S3"] for d in d_list])),
            "R_over_I": float(np.mean([d["R_over_I"] for d in d_list])),
            "max_norm_err": float(max(d["max_norm_err"] for d in d_list)),
            "nan_count": int(sum(d["nan_count"] for d in d_list)),
        })
    return {
        "D": D, "rcore": rcore, "lam": lam, "c_lat": c_lat, "kappa_h": kappa_h,
        "E0_rest": E0_ref,
        "M0_soliton": float(E0_ref / (c_lat * c_lat)),
        "max_ms_err_pea_window_pct": float(max(r["mass_shell_err_pct"] for r in rows if r["in_pea_window"])),
        "max_nr_err_pea_window_pct": float(max(r["E_nr_err_pct"] for r in rows if r["in_pea_window"])),
        "max_ms_err_full_pct": float(max(r["mass_shell_err_pct"] for r in rows)),
        "max_nr_err_full_pct": float(max(r["E_nr_err_pct"] for r in rows)),
        "rows": rows,
    }


def main():
    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        cpu_temp_limit_c=82.0,
        total_power_limit_w=600.0,
        min_poll_interval_s=0.35,
    )
    k_init, k_step, k_diag = load_kernels()
    results = {
        "meta": {
            "paper": "Paper VIII Block 1A",
            "gpu_0": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "pea_threshold_sin_pi_8": PEA_SIN,
            "lost2_eps": LOST2_EPS,
            "lion_constant": LION_CONST,
        }
    }

    with QTESafetyGuard("paper8_block1a_inertia", config=cfg) as guard:
        guard.preflight_check(required_vram_gib_by_cuda={0: 1.5})

        # 0. Parity
        results["parity_check"] = run_parity_check(k_init, k_step)

        # 1A-i (A): Uncoupled Fixed-gamma=0.20 Sweep (eta + theta_fold) on 128^3
        print("\n=== [1A-i-A] Uncoupled Fixed-gamma=0.20 Sweep on 128^3 (eta & theta_fold) ===")
        uncoupled_eta = []
        for idx_i, eta in enumerate([0.96, 0.97, 0.98, 0.99, 1.00]):
            guard.check(step=idx_i, step_ms=1.0, extra_metrics={"exp": "1A-i-A", "eta": eta}, force=True)
            r = run_driven_acceleration(
                k_init, k_step, k_diag,
                D=128, rcore=14.0, lam=0.54, kappa_h=500.0,
                gamma_damp=0.20, gamma_drive=0.20, eps_z=LOST2_EPS,
                eta=eta, theta_fold_deg=GOLDEN_DEG, n_warmup=20, n_drive=80,
            )
            uncoupled_eta.append(r)
            print(
                f"  eta={eta:.2f} | v_ss={r['v_ss']:.5f} (cmd {r['v_cmd']:.5f}) | "
                f"m_tau={r['m_tau_integral']:.3f} | m_imp={r['m_imp_ratio']:.3f} | "
                f"R/I(0->ss)={r['R_over_I_t0']:.3f}->{r['R_over_I_ss']:.3f} | B_S3={r['B_S3_final']:.4f}"
            )

        uncoupled_fold = []
        for idx_i, deg in enumerate([0.0, 22.5, 45.0, 90.0, GOLDEN_DEG]):
            guard.check(step=idx_i, step_ms=1.0, extra_metrics={"exp": "1A-i-A-fold", "deg": deg}, force=True)
            r = run_driven_acceleration(
                k_init, k_step, k_diag,
                D=128, rcore=14.0, lam=0.54, kappa_h=500.0,
                gamma_damp=0.20, gamma_drive=0.20, eps_z=LOST2_EPS,
                eta=0.96, theta_fold_deg=deg, n_warmup=20, n_drive=80,
            )
            uncoupled_fold.append(r)
            print(
                f"  fold={deg:7.3f} deg | v_ss={r['v_ss']:.5f} | m_tau={r['m_tau_integral']:.3f} | "
                f"R/I_ss={r['R_over_I_ss']:.4f} | MassIdx={r['mass_index_ss']:.4f} | B_S3={r['B_S3_final']:.4f}"
            )
        results["exp_1a_i_uncoupled_eta"] = uncoupled_eta
        results["exp_1a_i_uncoupled_fold"] = uncoupled_fold

        # 1A-i (B): Impedance-Coupled Sweep m_eff(eta) = (1 - eta) * 0.25 on 128^3 and 256^3
        print("\n=== [1A-i-B] Impedance-Coupled Dynamic Mass Sweep on 128^3 and 256^3 ===")
        alpha_I = 400.0  # m_wave(eta) = alpha_I * (1 - eta) * 0.25 -> 4.0 at eta=0.96, 0.0 at eta=1.00
        coupled_128 = []
        for idx_i, eta in enumerate([0.96, 0.97, 0.98, 0.99, 1.00]):
            m_eff = (1.0 - eta) * 0.25
            m_target = alpha_I * m_eff
            gamma = 1.0 / (1.0 + m_target)
            guard.check(step=idx_i, step_ms=1.0, extra_metrics={"exp": "1A-i-B-128", "eta": eta}, force=True)
            r = run_driven_acceleration(
                k_init, k_step, k_diag,
                D=128, rcore=14.0, lam=0.54, kappa_h=500.0,
                gamma_damp=gamma, gamma_drive=gamma, eps_z=LOST2_EPS,
                eta=eta, theta_fold_deg=GOLDEN_DEG, n_warmup=20, n_drive=80,
            )
            r["m_eff_rhc"] = m_eff
            r["alpha_I"] = alpha_I
            coupled_128.append(r)
            print(
                f"  [128^3] eta={eta:.2f} m_eff={m_eff:.4f} gam={gamma:.4f} | "
                f"m_th={r['m_wave_theory']:.3f} m_tau={r['m_tau_integral']:.3f} m_imp={r['m_imp_ratio']:.3f} | "
                f"B_S3={r['B_S3_final']:.4f} | nerr={r['max_norm_err']:.2e}"
            )

        xs = np.array([r["m_eff_rhc"] for r in coupled_128])
        ys_tau = np.array([r["m_tau_integral"] for r in coupled_128])
        ys_imp = np.array([r["m_imp_ratio"] for r in coupled_128])
        r_tau = float(np.corrcoef(xs, ys_tau)[0, 1])
        r_imp = float(np.corrcoef(xs, ys_imp)[0, 1])
        print(f"  [128^3] Pearson r(m_eff, m_tau) = {r_tau:.6f}, r(m_eff, m_imp) = {r_imp:.6f}")

        # Verify on 256^3 (eta = 0.96, 0.98, 1.00)
        coupled_256 = []
        for idx_i, eta in enumerate([0.96, 0.98, 1.00]):
            m_eff = (1.0 - eta) * 0.25
            m_target = alpha_I * m_eff
            gamma = 1.0 / (1.0 + m_target)
            guard.check(step=idx_i, step_ms=5.0, extra_metrics={"exp": "1A-i-B-256", "eta": eta}, force=True)
            r = run_driven_acceleration(
                k_init, k_step, k_diag,
                D=256, rcore=28.0, lam=0.54, kappa_h=500.0,
                gamma_damp=gamma, gamma_drive=gamma, eps_z=LOST2_EPS,
                eta=eta, theta_fold_deg=GOLDEN_DEG, n_warmup=15, n_drive=60,
            )
            r["m_eff_rhc"] = m_eff
            r["alpha_I"] = alpha_I
            coupled_256.append(r)
            print(
                f"  [256^3] eta={eta:.2f} m_eff={m_eff:.4f} gam={gamma:.4f} | "
                f"m_th={r['m_wave_theory']:.3f} m_tau={r['m_tau_integral']:.3f} m_imp={r['m_imp_ratio']:.3f} | "
                f"B_S3={r['B_S3_final']:.4f} | nerr={r['max_norm_err']:.2e}"
            )

        results["exp_1a_i_coupled_128"] = {
            "alpha_I": alpha_I,
            "pearson_r_tau": r_tau,
            "pearson_r_imp": r_imp,
            "runs": coupled_128,
        }
        results["exp_1a_i_coupled_256"] = {
            "alpha_I": alpha_I,
            "runs": coupled_256,
        }

        # 1A-ii: Relativistic Mass-Shell Dispersion on 128^3 (R=14, R=18) and 256^3 (R=28)
        print("\n=== [1A-ii] Relativistic Mass-Shell Dispersion E^2 - (p c)^2 = M_0^2 c^4 ===")
        disp_runs = {}
        for idx_i, (label, D, rc) in enumerate([("128_R14", 128, 14.0), ("128_R18", 128, 18.0), ("256_R28", 256, 28.0)]):
            guard.check(step=idx_i, step_ms=5.0, extra_metrics={"exp": "1A-ii", "label": label}, force=True)
            dres = run_dispersion_sweep(k_init, k_step, k_diag, D=D, rcore=rc, lam=0.54, kappa_h=500.0, n_steps=25)
            disp_runs[label] = dres
            print(
                f"  [{label}] E0={dres['E0_rest']:.2f}, M0={dres['M0_soliton']:.1f} | "
                f"Pea-window max mass-shell err = {dres['max_ms_err_pea_window_pct']:.3f}% "
                f"(vs non-rel parabolic err = {dres['max_nr_err_pea_window_pct']:.3f}%) | "
                f"Full-sweep (to 0.65c) rel={dres['max_ms_err_full_pct']:.3f}% vs NR={dres['max_nr_err_full_pct']:.3f}%"
            )
            for row in dres["rows"]:
                tag = " [PEA]" if abs(row["beta_init"] - PEA_SIN) < 1e-4 else ""
                print(
                    f"    beta={row['beta_init']:.4f}{tag:6s} -> beta_m={row['beta_meas']:.4f} | "
                    f"E={row['E_tot']:8.3f} pc={row['p_z_c']:7.3f} | "
                    f"M_inv*c^2={row['M_inv_c2']:8.3f} (err {row['mass_shell_err_pct']:.3f}%) | "
                    f"NR_err={row['E_nr_err_pct']:.3f}% | B_S3={row['B_S3']:.4f}"
                )
        results["exp_1a_ii_dispersion"] = disp_runs
        results["telemetry_json"] = str(guard.json_path)

    out_path = os.path.join(LOG_DIR, "paper8_block1a_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Block 1A telemetry -> {out_path}")


if __name__ == "__main__":
    main()
