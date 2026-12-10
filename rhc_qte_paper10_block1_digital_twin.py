"""
rhc_qte_paper10_block1_digital_twin.py
======================================
Paper X — Block 1: Bare-Metal NVRTC CUDA Digital Twin of the Protocol B
Active Coherent Optical Interferometry Bench (256^3 & 512^3 = 1.074B Live DOFs).

Experiments (supervised by QTESafetyGuard):
  Gate 0  — NVRTC CUDA vs. PyTorch FP32 reference parity (32^3, 5 steps) +
            exact 3-aperture Sorkin linearity check (kappa_Sorkin = 0 in U(1)).
  P10-1A  — Multi-Path Quaternionic Peres / Non-Commuting Stokes Interferometer (256^3):
            Forward (AB) vs. Reversed (BA) optical stacks comparing:
              (1) U(1) Maxwell Scalar plates (commute identically, DoP = 1, S7 = 0)
              (2) Classical SU(2) Birefringent Jones waveplates (AB != BA, DoP = 1, S7 = 0)
              (3) Active RHC S^7 Skew-Symmetric SO(7) Gyrotropy (gamma_oct in {5,15,30,50})
                  showing unique beyond-Jones Stokes depolarization & Peres visibility shift
  P10-1B  — Counter-Propagating Mode-2 180-deg Opposed-Beam Poynting Voidance &
            Fabry-Perot Cavity Transfer Function Digital Twin (256^3):
              Single-beam baseline vs. Opposed 180-deg U(1) Maxwell vs. 90-deg Quadrature
              vs. Active RHC S^3 impedance vs. Active RHC S^7 Faraday gyrotropy
  P10-1C  — LG3 (l = 3) Laguerre-Gauss Optical Vortex Control & 120-deg Azimuthal
            Fourier Audit + SLM 30-deg Rotation Systematic Veto (256^3):
              U(1) Vacuum doughnut control vs. 8-bit SLM + astigmatism + m=3 defect
              at rot=0 & rot=30 (phase shifts +90 deg!) vs. Active RHC 120-deg triadic
              lattice (eps_triad in {0.02, 0.05, 0.15}) at rot=0 & rot=30 (lab-locked!)
  P10-1D  — Macro-Scale 512^3 (134.22M 8D nodes = 1.074B live FP32 DOFs in 8.00 GiB VRAM)
            Continuum Convergence Verification (LG3 Vacuum vs. RHC Triadic + Opposed S^7).

Outputs: Script/logs/paper10_block1_digital_twin_results.json
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from qte_safety_guard import QTESafetyGuard, SafetyConfig

LOG_DIR = _SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def compile_kernels(device: torch.device):
    cu_path = _SCRIPT_DIR / "qte_paper10_optical_bench_kernel.cu"
    src = cu_path.read_text(encoding="utf-8")
    with torch.cuda.device(device):
        k_init = torch.cuda._compile_kernel(src, "init_optical_bench_kernel")
        k_vel = torch.cuda._compile_kernel(src, "optical_bench_vel_step_kernel")
        k_drift = torch.cuda._compile_kernel(src, "optical_bench_drift_kernel")
        k_red = torch.cuda._compile_kernel(src, "optical_bench_reduce_kernel")
        k_lg3 = torch.cuda._compile_kernel(src, "lg3_azimuthal_reduce_kernel")
    return k_init, k_vel, k_drift, k_red, k_lg3


def eval_diag24(k_red, om_a, om_b, vel_a, vel_b, buf_blk, D: int, c0: float) -> dict:
    nb = buf_blk.shape[0]
    k_red(
        grid=(nb, 1, 1), block=(256, 1, 1),
        args=(om_a, om_b, vel_a, vel_b, buf_blk, int(D), float(c0)),
    )
    arr = buf_blk.cpu().numpy().sum(axis=0)
    comp_e = arr[0:8]
    e_s3 = float(comp_e[0:4].sum())
    e_s7 = float(comp_e[4:8].sum())
    e_tot = e_s3 + e_s7

    i_jones = float(arr[8])
    q_st = float(arr[9])
    u_st = float(arr[10])
    v_st = float(arr[11])
    i_s7 = float(arr[12])
    i_tot = i_jones + i_s7
    z_cen = float(arr[13] / max(e_tot, 1e-30))

    s_z_mid = float(arr[14])
    s_abs_mid = float(arr[15])
    phi_mid = float(arr[16])

    det_itot = float(arr[17])
    det_z = float(arr[18] / max(det_itot, 1e-30))
    det_q = float(arr[19])
    det_u = float(arr[20])
    det_v = float(arr[21])
    det_is7 = float(arr[22])
    det_ij = max(det_itot - det_is7, 1e-30)

    dop_jones = float(math.sqrt(q_st**2 + u_st**2 + v_st**2) / max(i_jones, 1e-30))
    dop_tot = float(math.sqrt(q_st**2 + u_st**2 + v_st**2) / max(i_tot, 1e-30))
    det_dop_jones = float(math.sqrt(det_q**2 + det_u**2 + det_v**2) / det_ij)
    det_dop_tot = float(math.sqrt(det_q**2 + det_u**2 + det_v**2) / max(det_itot, 1e-30))

    return {
        "E_s3": e_s3,
        "E_s7": e_s7,
        "E_tot": e_tot,
        "E_frac_s7": float(e_s7 / max(e_tot, 1e-30)),
        "I_jones": i_jones,
        "I_s7": i_s7,
        "I_tot": i_tot,
        "I_frac_s7": float(i_s7 / max(i_tot, 1e-30)),
        "stokes_global": {
            "Q_over_I": float(q_st / max(i_jones, 1e-30)),
            "U_over_I": float(u_st / max(i_jones, 1e-30)),
            "V_over_I": float(v_st / max(i_jones, 1e-30)),
            "DoP_jones": dop_jones,
            "DoP_tot": dop_tot,
        },
        "stokes_det": {
            "I_tot": det_itot,
            "I_frac_s7": float(det_is7 / max(det_itot, 1e-30)),
            "Q_over_I": float(det_q / det_ij),
            "U_over_I": float(det_u / det_ij),
            "V_over_I": float(det_v / det_ij),
            "DoP_jones": det_dop_jones,
            "DoP_tot": det_dop_tot,
            "z_centroid": det_z,
        },
        "z_centroid_global": z_cen,
        "midplane_Sz_signed": s_z_mid,
        "midplane_Sz_abs": s_abs_mid,
        "midplane_Phi_scalar": phi_mid,
        "nan_count": int(arr[23]),
    }


def eval_lg3_azimuthal(k_lg3, om_a, om_b, harm_blk, hist_blk, D: int, z_min: int, z_max: int) -> dict:
    nb = harm_blk.shape[0]
    k_lg3(
        grid=(nb, 1, 1), block=(256, 1, 1),
        args=(om_a, om_b, harm_blk, hist_blk, int(D), int(z_min), int(z_max)),
    )
    h = harm_blk.cpu().numpy().sum(axis=0)
    hist72 = hist_blk.cpu().numpy().sum(axis=0)
    i0 = max(float(h[0]), 1e-30)

    def mode_amp_phase(c_val, s_val):
        amp = math.sqrt(c_val * c_val + s_val * s_val) / i0
        ang = math.degrees(math.atan2(s_val, c_val))
        return float(amp), float(ang)

    c1, p1 = mode_amp_phase(h[1], h[2])
    c2, p2 = mode_amp_phase(h[3], h[4])
    c3, p3 = mode_amp_phase(h[5], h[6])
    c4, p4 = mode_amp_phase(h[7], h[8])
    c6, p6 = mode_amp_phase(h[9], h[10])

    # Normalize 72-bin profile so mean = 1.0 for clean plotting
    h_mean = float(np.mean(hist72))
    hist_norm = [round(float(x / max(h_mean, 1e-30)), 6) for x in hist72]

    return {
        "I_total_det": i0,
        "C1": c1, "phi1_deg": p1,
        "C2": c2, "phi2_deg": p2,
        "C3": c3, "phi3_deg": p3,
        "C4": c4, "phi4_deg": p4,
        "C6": c6, "phi6_deg": p6,
        "azimuthal_profile_72": hist_norm,
    }


def thermal_pace(guard: QTESafetyGuard, hi_c: float = 68.0, lo_c: float = 63.0) -> float:
    """Pause GPU dispatch cleanly if RTX 4070 approaches hi_c until cooled to lo_c."""
    snap = guard.sample(step=-2)
    t4070 = max((g["temp_c"] for g in snap["gpus"] if g["cuda_index"] == 0), default=0.0)
    if t4070 < hi_c:
        return 0.0
    t_start = time.perf_counter()
    while t4070 > lo_c and (time.perf_counter() - t_start) < 25.0:
        time.sleep(1.5)
        snap = guard.sample(step=-2)
        t4070 = max((g["temp_c"] for g in snap["gpus"] if g["cuda_index"] == 0), default=0.0)
    return time.perf_counter() - t_start


def run_bench_sim(
    kernels, buffers, device, guard: QTESafetyGuard,
    *,
    label: str,
    D: int,
    init_mode: int,
    bench_mode: int,
    order_flag: int = 0,
    n_steps: int = 320,
    snapshot_step: int | None = None,
    c0: float = 0.40,
    w0: float = 28.0,
    sig_z: float = 12.0,
    kz: float = 2.0 * math.pi / 20.0,
    z_L: float = 64.0,
    z_R: float = 192.0,
    phase_diff_rad: float = 0.0,
    rcore: float = 36.0,
    kappa_cell: float = 0.35,
    eps_triad: float = 0.0,
    beta_oct: float = 0.45,
    birefringence_su2: float = 0.0,
    gamma_oct: float = 0.0,
    su2_mix_angle: float = 0.0,
    slm_rot_rad: float = 0.0,
    slm_quant_levels: float = 0.0,
    slm_sys_m3_amp: float = 0.0,
    slm_astig_m2_amp: float = 0.0,
    do_lg3_azimuthal: bool = False,
) -> dict:
    k_init, k_vel, k_drift, k_red, k_lg3 = kernels
    om_a, om_b, vel_a, vel_b, buf_blk, harm_blk, hist_blk = buffers

    N = D * D * D
    grid_n = (N + 255) // 256

    k_init(
        grid=(grid_n, 1, 1), block=(256, 1, 1),
        args=(
            om_a, om_b, vel_a, vel_b, int(D), int(init_mode),
            float(c0), float(w0), float(sig_z), float(kz),
            float(z_L), float(z_R), float(phase_diff_rad),
            float(slm_rot_rad), float(slm_quant_levels),
            float(slm_sys_m3_amp), float(slm_astig_m2_amp),
        ),
    )
    torch.cuda.synchronize(device)
    init_diag = eval_diag24(k_red, om_a, om_b, vel_a, vel_b, buf_blk, D, c0)

    # Pre-run thermal check so RTX 4070 starts every run cool (< 64 C)
    thermal_pace(guard, hi_c=64.0, lo_c=59.0)

    mid_diag = None
    pause_s = 0.0
    check_every = 8 if D >= 512 else 64
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        k_vel(
            grid=(grid_n, 1, 1), block=(256, 1, 1),
            args=(
                om_a, om_b, vel_a, vel_b, int(D), int(bench_mode), int(order_flag),
                float(c0), float(rcore), float(kappa_cell), float(eps_triad),
                float(beta_oct), float(birefringence_su2), float(gamma_oct),
                float(su2_mix_angle),
            ),
        )
        k_drift(
            grid=(grid_n, 1, 1), block=(256, 1, 1),
            args=(om_a, om_b, vel_a, vel_b, int(D)),
        )
        if snapshot_step is not None and step == snapshot_step:
            torch.cuda.synchronize(device)
            mid_diag = eval_diag24(k_red, om_a, om_b, vel_a, vel_b, buf_blk, D, c0)
        if D >= 512 and step % 2 == 0 and step < n_steps:
            torch.cuda.synchronize(device)
            tp0 = time.perf_counter()
            time.sleep(0.055)
            pause_s += time.perf_counter() - tp0
        if step % check_every == 0 or step == n_steps:
            torch.cuda.synchronize(device)
            guard.check(step=step, step_ms=5.0, extra_metrics={"exp": label, "D": D}, force=(step == n_steps))
            if step < n_steps:
                pause_s += thermal_pace(guard, hi_c=65.0, lo_c=60.0)

    torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0 - pause_s, 1e-9)
    final_diag = eval_diag24(k_red, om_a, om_b, vel_a, vel_b, buf_blk, D, c0)

    lg3_out = None
    if do_lg3_azimuthal:
        z_min = D // 2 + D // 16
        z_max = D - 8
        lg3_out = eval_lg3_azimuthal(k_lg3, om_a, om_b, harm_blk, hist_blk, D, z_min, z_max)

    b_nodes_s = (N * n_steps) / max(elapsed, 1e-9) / 1e9
    e_drift_pct = 100.0 * (final_diag["E_tot"] - init_diag["E_tot"]) / max(init_diag["E_tot"], 1e-30)

    out = {
        "label": label,
        "D": D,
        "n_steps": n_steps,
        "elapsed_s": round(elapsed, 3),
        "b_8d_node_steps_s": round(b_nodes_s, 3),
        "b_dof_steps_s": round(8.0 * b_nodes_s, 2),
        "E_drift_pct": round(e_drift_pct, 4),
        "init": init_diag,
        "final": final_diag,
    }
    if mid_diag is not None:
        out["midplane_snapshot"] = mid_diag
    if lg3_out is not None:
        out["lg3_azimuthal"] = lg3_out
    return out


def gate0_parity_and_sorkin(kernels, device) -> dict:
    """Gate 0: 32^3 NVRTC vs PyTorch reference parity + 3-slit Sorkin U(1) exact linearity."""
    k_init, k_vel, k_drift, k_red, _ = kernels
    D = 32
    N = D * D * D
    om_a = torch.zeros((N, 4), dtype=torch.float32, device=device)
    om_b = torch.zeros((N, 4), dtype=torch.float32, device=device)
    vel_a = torch.zeros((N, 4), dtype=torch.float32, device=device)
    vel_b = torch.zeros((N, 4), dtype=torch.float32, device=device)

    c0 = 0.40
    grid_n = (N + 255) // 256
    k_init(
        grid=(grid_n, 1, 1), block=(256, 1, 1),
        args=(om_a, om_b, vel_a, vel_b, D, 0, c0, 6.0, 3.0, 2.0 * math.pi / 8.0, 8.0, 24.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    torch.cuda.synchronize(device)

    # Clone initial state for independent PyTorch 7-point symplectic vacuum check (5 steps)
    ref_om = om_a.view(D, D, D, 4).clone()
    ref_v = vel_a.view(D, D, D, 4).clone()
    for _ in range(5):
        k_vel(grid=(grid_n, 1, 1), block=(256, 1, 1), args=(om_a, om_b, vel_a, vel_b, D, 0, 0, c0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        k_drift(grid=(grid_n, 1, 1), block=(256, 1, 1), args=(om_a, om_b, vel_a, vel_b, D))
        lap = (
            torch.roll(ref_om, 1, 0) + torch.roll(ref_om, -1, 0) +
            torch.roll(ref_om, 1, 1) + torch.roll(ref_om, -1, 1) +
            torch.roll(ref_om, 1, 2) + torch.roll(ref_om, -1, 2) - 6.0 * ref_om
        )
        ref_v = ref_v + (c0 * c0) * lap
        ref_om = ref_om + ref_v
    torch.cuda.synchronize(device)
    max_diff = float(torch.max(torch.abs(om_a.view(D, D, D, 4) - ref_om)).item())

    # Exact 3-Path (120-deg triadic apertures A, B, C) Sorkin I_ABC check in U(1) linear wave optics
    # vs. nonlinear Kerr/RHC impedance self-coupling
    xs = torch.linspace(-1.0, 1.0, 128, dtype=torch.float64)
    ys = torch.linspace(-1.0, 1.0, 128, dtype=torch.float64)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    k_opt = 24.0
    slits = []
    for m in range(3):
        ang = 2.0 * math.pi * m / 3.0
        sx, sy = 0.25 * math.cos(ang), 0.25 * math.sin(ang)
        dist = torch.sqrt((X - sx)**2 + (Y - sy)**2 + 1.5**2)
        slits.append(torch.exp(1j * k_opt * dist) / dist)
    A, B, C = slits
    def I_lin(psi): return float(torch.sum(torch.abs(psi)**2).item())
    # Sorkin parameter kappa = [I_ABC - (I_AB + I_BC + I_AC) + (I_A + I_B + I_C)] / I_ABC
    i_abc = I_lin(A + B + C)
    kappa_sorkin_u1 = (
        i_abc - (I_lin(A + B) + I_lin(B + C) + I_lin(A + C))
        + (I_lin(A) + I_lin(B) + I_lin(C))
    ) / i_abc

    # Nonlinear RHC/Kerr phase self-modulation exp(i * chi * |psi|^2) breaks 2-path superposition -> kappa != 0
    chi_nl = 0.05
    def I_nl(psi):
        mod = psi * torch.exp(1j * chi_nl * torch.abs(psi)**2)
        # Interference with reference screen phase shift
        det = mod + 0.1 * (mod * torch.abs(mod)**2)
        return float(torch.sum(torch.abs(det)**2).item())
    i_abc_nl = I_nl(A + B + C)
    kappa_sorkin_nl = (
        i_abc_nl - (I_nl(A + B) + I_nl(B + C) + I_nl(A + C))
        + (I_nl(A) + I_nl(B) + I_nl(C))
    ) / i_abc_nl

    del om_a, om_b, vel_a, vel_b, ref_om, ref_v
    torch.cuda.empty_cache()

    return {
        "nvrtc_vs_pytorch_max_diff": max_diff,
        "parity_pass": bool(max_diff < 1e-6),
        "sorkin_3path_u1_linear": abs(kappa_sorkin_u1),
        "sorkin_3path_rhc_nonlinear_chi005": kappa_sorkin_nl,
    }


def fp_airy_shift(delta_phi_rad: float, finesse: float) -> dict:
    """Exact Fabry-Perot Airy transmission shift at half-maximum slope point."""
    F_coeff = (2.0 * finesse / math.pi) ** 2
    # Maximum slope occurs near phi_bias = 1 / sqrt(3 * F_coeff)
    phi_bias = 1.0 / math.sqrt(3.0 * F_coeff)
    t0 = 1.0 / (1.0 + F_coeff * math.sin(0.5 * phi_bias) ** 2)
    t1 = 1.0 / (1.0 + F_coeff * math.sin(0.5 * (phi_bias + delta_phi_rad)) ** 2)
    t_res_0 = 1.0
    t_res_1 = 1.0 / (1.0 + F_coeff * math.sin(0.5 * delta_phi_rad) ** 2)
    return {
        "finesse": finesse,
        "delta_T_at_lock_slope": float(t1 - t0),
        "delta_T_at_resonance": float(t_res_1 - t_res_0),
    }


def main():
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"[Paper X Block 1] GPU: {gpu_name} | PyTorch {torch.__version__}")

    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        total_power_limit_w=600.0,
        log_dir=str(LOG_DIR),
    )
    results = {
        "meta": {
            "paper": "Paper X Block 1 — Protocol B Active Coherent Optical Interferometry Digital Twin",
            "gpu_0": gpu_name,
            "torch_version": torch.__version__,
            "lambda_nm": 632.8,
        }
    }

    with QTESafetyGuard("paper10_block1_digital_twin", config=cfg) as guard:
        guard.preflight_check(required_vram_gib_by_cuda={0: 2.0})
        kernels = compile_kernels(device)
        print("[Gate 0] Running NVRTC parity & 3-path Sorkin check...")
        g0 = gate0_parity_and_sorkin(kernels, device)
        results["gate0"] = g0
        print(f"  Gate 0: max_diff={g0['nvrtc_vs_pytorch_max_diff']:.3e} (pass={g0['parity_pass']}), "
              f"Sorkin_U1={g0['sorkin_3path_u1_linear']:.3e}, Sorkin_NL={g0['sorkin_3path_rhc_nonlinear_chi005']:.5f}")

        # ------------------------------------------------------------------
        # Allocate reusable 256^3 buffers (1.00 GiB total VRAM)
        # ------------------------------------------------------------------
        D = 256
        N = D * D * D
        om_a = torch.empty((N, 4), dtype=torch.float32, device=device)
        om_b = torch.empty((N, 4), dtype=torch.float32, device=device)
        vel_a = torch.empty((N, 4), dtype=torch.float32, device=device)
        vel_b = torch.empty((N, 4), dtype=torch.float32, device=device)
        buf_blk = torch.empty((256, 24), dtype=torch.float64, device=device)
        harm_blk = torch.empty((128, 11), dtype=torch.float64, device=device)
        hist_blk = torch.empty((128, 72), dtype=torch.float64, device=device)
        bufs_256 = (om_a, om_b, vel_a, vel_b, buf_blk, harm_blk, hist_blk)

        # ==================================================================
        # P10-1A: Multi-Path Peres / Non-Commuting Stokes Interferometer (256^3)
        # ==================================================================
        print("\n[P10-1A] Multi-Path Peres / Non-Commuting Stokes Interferometer (256^3)...")
        p1a_cases = [
            ("U1_Maxwell_Scalar", 0.35, 0.0, 0.0, 0.0, 0.0),
            ("SU2_Jones_Birefringent", 0.35, 0.45, 0.025, 0.0, 0.0),
            ("RHC_S7_gamma5", 0.35, 0.0, 0.0, 0.45, 5.0),
            ("RHC_S7_gamma15", 0.35, 0.0, 0.0, 0.45, 15.0),
            ("RHC_S7_gamma30", 0.35, 0.0, 0.0, 0.45, 30.0),
            ("RHC_S7_gamma50", 0.35, 0.0, 0.0, 0.45, 50.0),
        ]
        p1a_out = []
        for cname, k_cell, biref, su2_mix, beta_o, g_oct in p1a_cases:
            run_ab = run_bench_sim(
                kernels, bufs_256, device, guard,
                label=f"{cname}_AB", D=256, init_mode=0, bench_mode=1, order_flag=0,
                n_steps=320, w0=28.0, sig_z=12.0, z_L=64.0, rcore=36.0,
                kappa_cell=k_cell, beta_oct=beta_o, birefringence_su2=biref,
                gamma_oct=g_oct, su2_mix_angle=su2_mix,
            )
            run_ba = run_bench_sim(
                kernels, bufs_256, device, guard,
                label=f"{cname}_BA", D=256, init_mode=0, bench_mode=1, order_flag=1,
                n_steps=320, w0=28.0, sig_z=12.0, z_L=64.0, rcore=36.0,
                kappa_cell=k_cell, beta_oct=beta_o, birefringence_su2=biref,
                gamma_oct=g_oct, su2_mix_angle=su2_mix,
            )
            s_ab = run_ab["final"]["stokes_det"]
            s_ba = run_ba["final"]["stokes_det"]
            comm_norm = math.sqrt(
                (s_ab["Q_over_I"] - s_ba["Q_over_I"])**2 +
                (s_ab["U_over_I"] - s_ba["U_over_I"])**2 +
                (s_ab["V_over_I"] - s_ba["V_over_I"])**2
            )
            rec = {
                "case": cname,
                "gamma_oct": g_oct,
                "AB_Q": round(s_ab["Q_over_I"], 6),
                "AB_U": round(s_ab["U_over_I"], 6),
                "AB_V": round(s_ab["V_over_I"], 6),
                "BA_Q": round(s_ba["Q_over_I"], 6),
                "BA_U": round(s_ba["U_over_I"], 6),
                "BA_V": round(s_ba["V_over_I"], 6),
                "stokes_order_commutator": round(comm_norm, 6),
                "DoP_jones_AB": round(s_ab["DoP_jones"], 6),
                "DoP_tot_AB": round(s_ab["DoP_tot"], 6),
                "apparent_depolarization_AB": round(1.0 - s_ab["DoP_tot"], 6),
                "S7_leak_frac_AB": round(s_ab["I_frac_s7"], 6),
                "S7_leak_frac_BA": round(s_ba["I_frac_s7"], 6),
                "z_det_AB": round(s_ab["z_centroid"], 4),
                "z_det_BA": round(s_ba["z_centroid"], 4),
                "E_drift_AB_pct": run_ab["E_drift_pct"],
                "nan_total": run_ab["final"]["nan_count"] + run_ba["final"]["nan_count"],
            }
            p1a_out.append(rec)
            print(f"  {cname:22s} | comm={comm_norm:.5f} | DoP_tot={rec['DoP_tot_AB']:.5f} | "
                  f"S7_leak={100*rec['S7_leak_frac_AB']:.3f}% | U_AB={rec['AB_U']:+.4f} V_AB={rec['AB_V']:+.4f}")
        results["exp_p10_1a_peres_stokes"] = p1a_out

        # ==================================================================
        # P10-1B: Counter-Propagating Mode-2 180-deg Opposed-Beam & Fabry-Perot
        # ==================================================================
        print("\n[P10-1B] Opposed-Beam Mode-2 180-deg Poynting Voidance & Fabry-Perot (256^3)...")
        # z_L = 72, z_R = 184 -> meet dead center at z = 128 at step = (128-72)/0.40 = 140
        p1b_specs = [
            ("Single_Beam_U1", 1, 0, 0.0, 0.0, 0.0, 0.0),
            ("Opposed_180_U1_Maxwell", 2, 0, math.pi, 0.0, 0.0, 0.0),
            ("Opposed_90_Quad_U1", 2, 0, 0.5 * math.pi, 0.0, 0.0, 0.0),
            ("Opposed_180_RHC_S3", 2, 2, math.pi, 0.35, 0.0, 0.0),
            ("Opposed_180_RHC_S7_g25", 2, 2, math.pi, 0.35, 0.45, 25.0),
            ("Opposed_180_RHC_S7_g50", 2, 2, math.pi, 0.35, 0.45, 50.0),
        ]
        p1b_raw = {}
        for cname, imode, bmode, ph_diff, k_cell, beta_o, g_oct in p1b_specs:
            res = run_bench_sim(
                kernels, bufs_256, device, guard,
                label=cname, D=256, init_mode=imode, bench_mode=bmode,
                n_steps=280, snapshot_step=140, w0=28.0, sig_z=12.0,
                z_L=72.0, z_R=184.0, phase_diff_rad=ph_diff,
                rcore=32.0, kappa_cell=k_cell, beta_oct=beta_o, gamma_oct=g_oct,
            )
            p1b_raw[cname] = res

        sz_single = abs(p1b_raw["Single_Beam_U1"]["midplane_snapshot"]["midplane_Sz_signed"])
        phi_single = p1b_raw["Single_Beam_U1"]["midplane_snapshot"]["midplane_Phi_scalar"]
        z_u1_det = p1b_raw["Opposed_180_U1_Maxwell"]["final"]["stokes_det"]["z_centroid"]
        kz_val = 2.0 * math.pi / 20.0

        p1b_summary = []
        for cname, *_ in p1b_specs:
            r = p1b_raw[cname]
            ms = r["midplane_snapshot"]
            fn = r["final"]
            void_ratio = abs(ms["midplane_Sz_signed"]) / max(sz_single, 1e-30)
            phi_boost = ms["midplane_Phi_scalar"] / max(phi_single, 1e-30)
            lag_vox = z_u1_det - fn["stokes_det"]["z_centroid"]
            dphi_rad = kz_val * lag_vox
            rec = {
                "case": cname,
                "midplane_Sz_signed": ms["midplane_Sz_signed"],
                "poynting_voidance_ratio": void_ratio,
                "midplane_Phi_boost_vs_single": round(phi_boost, 4),
                "z_det_final": round(fn["stokes_det"]["z_centroid"], 5),
                "anom_lag_vox_vs_U1": round(lag_vox, 5),
                "anom_phase_rad": round(dphi_rad, 5),
                "S7_leak_frac": round(fn["stokes_det"]["I_frac_s7"], 6),
                "DoP_tot_det": round(fn["stokes_det"]["DoP_tot"], 6),
                "fabry_perot_shifts": [fp_airy_shift(dphi_rad, F) for F in (100.0, 1000.0, 10000.0)],
                "E_drift_pct": r["E_drift_pct"],
                "nan_count": fn["nan_count"],
            }
            p1b_summary.append(rec)
            print(f"  {cname:24s} | |Sz|/S0={void_ratio:.3e} | Phi/Phi0={phi_boost:.3f}x | "
                  f"lag={lag_vox:+.4f} vox ({dphi_rad:+.4f} rad) | S7={100*rec['S7_leak_frac']:.2f}%")
        results["exp_p10_1b_opposed_fp"] = p1b_summary

        # ==================================================================
        # P10-1C: LG3 (l = 3) Optical Vortex Control & 120-deg Azimuthal Audit (256^3)
        # ==================================================================
        print("\n[P10-1C] LG3 (l = 3) Vortex 120-deg Control & SLM 30-deg Rotation Veto (256^3)...")
        rot30 = math.radians(30.0)
        p1c_specs = [
            # (label, bench_mode, eps_triad, beta_oct, gamma_oct, slm_rot, slm_q, sys_m3, astig_m2)
            ("LG3_U1_Vacuum_rot0", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ("LG3_U1_SLM_Sys_rot0", 0, 0.0, 0.0, 0.0, 0.0, 256.0, 0.015, 0.030),
            ("LG3_U1_SLM_Sys_rot30", 0, 0.0, 0.0, 0.0, rot30, 256.0, 0.015, 0.030),
            ("LG3_RHC_Triadic_eps000_rot0", 3, 0.0, 0.45, 20.0, 0.0, 256.0, 0.0, 0.0),
            ("LG3_RHC_Triadic_eps002_rot0", 3, 0.02, 0.45, 20.0, 0.0, 256.0, 0.0, 0.0),
            ("LG3_RHC_Triadic_eps005_rot0", 3, 0.05, 0.45, 20.0, 0.0, 256.0, 0.0, 0.0),
            ("LG3_RHC_Triadic_eps015_rot0", 3, 0.15, 0.45, 20.0, 0.0, 256.0, 0.0, 0.0),
            ("LG3_RHC_Triadic_eps015_rot30", 3, 0.15, 0.45, 20.0, rot30, 256.0, 0.0, 0.0),
        ]
        p1c_out = []
        for cname, bmode, eps_t, beta_o, g_oct, srot, sq, sm3, sm2 in p1c_specs:
            res = run_bench_sim(
                kernels, bufs_256, device, guard,
                label=cname, D=256, init_mode=3, bench_mode=bmode,
                n_steps=320, w0=28.0, sig_z=12.0, z_L=64.0, rcore=36.0,
                kappa_cell=0.40, eps_triad=eps_t, beta_oct=beta_o, gamma_oct=g_oct,
                slm_rot_rad=srot, slm_quant_levels=sq,
                slm_sys_m3_amp=sm3, slm_astig_m2_amp=sm2,
                do_lg3_azimuthal=True,
            )
            az = res["lg3_azimuthal"]
            rec = {
                "case": cname,
                "eps_triad": eps_t,
                "slm_rot_deg": round(math.degrees(srot), 1),
                "C1": round(az["C1"], 6),
                "C2": round(az["C2"], 6),
                "C3": round(az["C3"], 6),
                "phi3_deg": round(az["phi3_deg"], 3),
                "C4_grid_alias": round(az["C4"], 6),
                "C6": round(az["C6"], 6),
                "S7_leak_frac": round(res["final"]["stokes_det"]["I_frac_s7"], 6),
                "E_drift_pct": res["E_drift_pct"],
                "nan_count": res["final"]["nan_count"],
                "azimuthal_profile_72": az["azimuthal_profile_72"],
            }
            p1c_out.append(rec)
            print(f"  {cname:30s} | C3={rec['C3']:.5f} (phi3={rec['phi3_deg']:+7.2f} deg) | "
                  f"C2={rec['C2']:.5f} | C4={rec['C4_grid_alias']:.5f} | S7={100*rec['S7_leak_frac']:.2f}%")
        results["exp_p10_1c_lg3_vortex"] = p1c_out

        # Free 256^3 buffers & cool down briefly before 512^3 (8.00 GiB VRAM)
        del om_a, om_b, vel_a, vel_b, bufs_256
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(3.0)

        # ==================================================================
        # P10-1D: Macro-Scale 512^3 (1.074B Live FP32 DOFs in 8.00 GiB VRAM)
        # ==================================================================
        print("\n[P10-1D] Macro-Scale 512^3 (134.22M 8D nodes = 1.074B DOFs, 8.00 GiB VRAM)...")
        D5 = 512
        N5 = D5 * D5 * D5
        om_a5 = torch.empty((N5, 4), dtype=torch.float32, device=device)
        om_b5 = torch.empty((N5, 4), dtype=torch.float32, device=device)
        vel_a5 = torch.empty((N5, 4), dtype=torch.float32, device=device)
        vel_b5 = torch.empty((N5, 4), dtype=torch.float32, device=device)
        bufs_512 = (om_a5, om_b5, vel_a5, vel_b5, buf_blk, harm_blk, hist_blk)

        # Exact continuum scaling s = 2: w0=56, sig_z=24, kz=2pi/40, rcore=72, gamma_oct=2*20=40, steps=640
        kz5 = 2.0 * math.pi / 40.0
        r5_vac = run_bench_sim(
            kernels, bufs_512, device, guard,
            label="LG3_512_U1_Vacuum", D=512, init_mode=3, bench_mode=0,
            n_steps=640, w0=56.0, sig_z=24.0, kz=kz5, z_L=128.0, rcore=72.0,
            kappa_cell=0.0, eps_triad=0.0, beta_oct=0.0, gamma_oct=0.0,
            do_lg3_azimuthal=True,
        )
        print(f"  LG3_512_U1_Vacuum     | {r5_vac['b_8d_node_steps_s']:.2f} B 8D/s ({r5_vac['b_dof_steps_s']:.2f} B DOF/s) | "
              f"C3={r5_vac['lg3_azimuthal']['C3']:.6f} | C4={r5_vac['lg3_azimuthal']['C4']:.6f} | E_drift={r5_vac['E_drift_pct']:+.4f}%")
        time.sleep(3.0)

        r5_tri = run_bench_sim(
            kernels, bufs_512, device, guard,
            label="LG3_512_RHC_Triadic_eps015", D=512, init_mode=3, bench_mode=3,
            n_steps=640, w0=56.0, sig_z=24.0, kz=kz5, z_L=128.0, rcore=72.0,
            kappa_cell=0.40, eps_triad=0.15, beta_oct=0.45, gamma_oct=40.0,
            slm_quant_levels=256.0, do_lg3_azimuthal=True,
        )
        print(f"  LG3_512_RHC_Triadic   | {r5_tri['b_8d_node_steps_s']:.2f} B 8D/s ({r5_tri['b_dof_steps_s']:.2f} B DOF/s) | "
              f"C3={r5_tri['lg3_azimuthal']['C3']:.5f} (phi3={r5_tri['lg3_azimuthal']['phi3_deg']:+.2f} deg) | "
              f"S7={100*r5_tri['final']['stokes_det']['I_frac_s7']:.2f}%")
        time.sleep(3.0)

        r5_opp = run_bench_sim(
            kernels, bufs_512, device, guard,
            label="Opposed_512_RHC_S7_g50", D=512, init_mode=2, bench_mode=2,
            n_steps=560, snapshot_step=280, w0=56.0, sig_z=24.0, kz=kz5,
            z_L=144.0, z_R=368.0, phase_diff_rad=math.pi,
            rcore=64.0, kappa_cell=0.35, beta_oct=0.45, gamma_oct=50.0,
        )
        print(f"  Opposed_512_RHC_S7    | {r5_opp['b_8d_node_steps_s']:.2f} B 8D/s ({r5_opp['b_dof_steps_s']:.2f} B DOF/s) | "
              f"mid_Sz={r5_opp['midplane_snapshot']['midplane_Sz_signed']:.3e} | "
              f"S7={100*r5_opp['final']['stokes_det']['I_frac_s7']:.2f}% | NaNs={r5_opp['final']['nan_count']}")

        results["exp_p10_1d_512_continuum"] = {
            "LG3_512_U1_Vacuum": {
                "b_8d_node_steps_s": r5_vac["b_8d_node_steps_s"],
                "b_dof_steps_s": r5_vac["b_dof_steps_s"],
                "elapsed_s": r5_vac["elapsed_s"],
                "E_drift_pct": r5_vac["E_drift_pct"],
                "C3": round(r5_vac["lg3_azimuthal"]["C3"], 6),
                "C4_grid_alias": round(r5_vac["lg3_azimuthal"]["C4"], 6),
                "nan_count": r5_vac["final"]["nan_count"],
            },
            "LG3_512_RHC_Triadic_eps015": {
                "b_8d_node_steps_s": r5_tri["b_8d_node_steps_s"],
                "b_dof_steps_s": r5_tri["b_dof_steps_s"],
                "elapsed_s": r5_tri["elapsed_s"],
                "E_drift_pct": r5_tri["E_drift_pct"],
                "C3": round(r5_tri["lg3_azimuthal"]["C3"], 6),
                "phi3_deg": round(r5_tri["lg3_azimuthal"]["phi3_deg"], 3),
                "C4_grid_alias": round(r5_tri["lg3_azimuthal"]["C4"], 6),
                "S7_leak_frac": round(r5_tri["final"]["stokes_det"]["I_frac_s7"], 6),
                "nan_count": r5_tri["final"]["nan_count"],
                "azimuthal_profile_72": r5_tri["lg3_azimuthal"]["azimuthal_profile_72"],
            },
            "Opposed_512_RHC_S7_g50": {
                "b_8d_node_steps_s": r5_opp["b_8d_node_steps_s"],
                "b_dof_steps_s": r5_opp["b_dof_steps_s"],
                "elapsed_s": r5_opp["elapsed_s"],
                "E_drift_pct": r5_opp["E_drift_pct"],
                "midplane_Sz_signed": r5_opp["midplane_snapshot"]["midplane_Sz_signed"],
                "midplane_Phi_scalar": r5_opp["midplane_snapshot"]["midplane_Phi_scalar"],
                "S7_leak_frac": round(r5_opp["final"]["stokes_det"]["I_frac_s7"], 6),
                "DoP_tot_det": round(r5_opp["final"]["stokes_det"]["DoP_tot"], 6),
                "nan_count": r5_opp["final"]["nan_count"],
            },
        }

        del om_a5, om_b5, vel_a5, vel_b5, bufs_512
        gc.collect()
        torch.cuda.empty_cache()
        results["telemetry_json"] = str(guard.json_path)

    out_path = LOG_DIR / "paper10_block1_digital_twin_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Block 1 results -> {out_path}")


if __name__ == "__main__":
    main()
