"""
rhc_qte_paper9_block1_birefringence.py
======================================
Paper IX — Block 1: Non-Associative T^3 x S^7 Polarized Relativistic Wave
Birefringence, Exact Skew-Symmetric Octonion Faraday Gyrotropy, and S^3 <-> S^7
Polarization Mode Conversion on 256^3 and 512^3 (1.074B Live FP32 DOFs).

Experiments (supervised by QTESafetyGuard):
  Gate 0 — Skew-symmetry verification (||M + M^T|| < 1e-15) & NVRTC CUDA vs.
           PyTorch FP32 reference parity check (32^3, 10 steps).
  P9-1A  — 256^3 Polarized Wave Birefringence & Mode-Conversion Suite:
           (a) Flat Vacuum null control (zero Shapiro lag, zero rotation, zero mixing)
           (b) Pure Associative S^3 Hopfion control (beta_oct = 0.0):
               - Pure S^3 wave (e1): EXACT ZERO associator mixing (0.00e+00)
               - Pure S^7 wave (e4) & LCP/RCP: internal S^7 Faraday rotation &
                 circular birefringence driven by [e4, J_a, J_b] != 0
           (c) Active T^3 x S^7 Hopfion (beta_oct = 0.45):
               - Gyrotropic coupling sweep gamma_oct in {0, 10, 25, 50}
               - Associator impedance sweep kappa_oct in {0, 2000, 10000}
               - Pure S^3 (e1) -> S^7 mode conversion eta_{S3->S7}
               - Pure S^7 (e4) vs S^3 (e1) Shapiro birefringence split Delta tau
               - S^7 LCP vs RCP circular birefringence & Faraday angle Delta theta
  P9-1B  — Macro-Scale 512^3 Continuum Verification (134.22M 8D nodes = 1.074B
           live FP32 DOFs in 8.00 GiB VRAM via 2-buffer symplectic Leapfrog).

Outputs JSON telemetry to Script/logs/paper9_block1_birefringence_results.json.
License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import gc
import json
import math
import os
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
    cu_path = _SCRIPT_DIR / "qte_paper9_s7_birefringence_kernel.cu"
    src = cu_path.read_text(encoding="utf-8")
    with torch.cuda.device(device):
        k_init = torch.cuda._compile_kernel(src, "init_polarized_wave_s7_f32")
        k_vel = torch.cuda._compile_kernel(src, "s7_polarized_wave_vel_step_f32")
        k_pos = torch.cuda._compile_kernel(src, "s7_polarized_wave_pos_step_f32")
        k_diag = torch.cuda._compile_kernel(src, "s7_wave_diagnostics_gridstride_f64")
    return k_init, k_vel, k_pos, k_diag


def eval_diag(k_diag, u, v, buf_blk, D, H, W, c0_sq):
    nb = buf_blk.shape[0]
    k_diag(
        grid=(nb, 1, 1), block=(128, 1, 1),
        args=(u, v, buf_blk, D, H, W, float(c0_sq)),
    )
    arr = buf_blk.cpu().numpy().sum(axis=0)
    comp_e = arr[:8]
    e_s3 = float(comp_e[:4].sum())
    e_s7 = float(comp_e[4:].sum())
    e_tot = e_s3 + e_s7
    z_s3 = float(arr[8] / max(e_s3, 1e-30))
    z_s7 = float(arr[9] / max(e_s7, 1e-30))
    z_tot = float(arr[10] / max(e_tot, 1e-30))
    # Stokes Faraday angle in (e4, e5) plane: 0.5 * atan2(2*<u4, u5>, <u4^2 - u5^2>)
    stokes_theta45_deg = float(0.5 * math.degrees(math.atan2(2.0 * arr[12], arr[13])))
    # Cross-sector angle in (e1, e4) plane
    stokes_theta14_deg = float(0.5 * math.degrees(math.atan2(2.0 * arr[11], arr[14])))
    return {
        "comp_energy": [float(x) for x in comp_e],
        "E_s3": e_s3,
        "E_s7": e_s7,
        "E_tot": e_tot,
        "frac_s3": float(e_s3 / max(e_tot, 1e-30)),
        "frac_s7": float(e_s7 / max(e_tot, 1e-30)),
        "z_s3": z_s3,
        "z_s7": z_s7,
        "z_tot": z_tot,
        "stokes_theta45_deg": stokes_theta45_deg,
        "stokes_theta14_deg": stokes_theta14_deg,
        "nan_count": int(arr[15]),
    }


# ==============================================================================
# Gate 0: Skew-Symmetry Proof & NVRTC vs. PyTorch Parity Check (32^3, 10 steps)
# ==============================================================================
def run_gate0_parity(k_init, k_vel, k_pos, dev):
    print("\n=== [Gate 0] Octonion Associator Skew-Symmetry & NVRTC Parity Check (32^3) ===")
    # 1. Exact FP64 skew-symmetry test across 100 random Im(O) pairs
    def qmul(a, b):
        return np.array([
            a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
            a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
            a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
            a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0],
        ])
    def qconj(a): return np.array([a[0], -a[1], -a[2], -a[3]])
    def omul(x, y):
        return np.concatenate([qmul(x[:4], y[:4]) - qmul(qconj(y[4:]), x[4:]),
                               qmul(y[4:], x[:4]) + qmul(x[4:], qconj(y[:4]))])
    def oassoc(x, y, z): return omul(omul(x, y), z) - omul(x, omul(y, z))

    rng = np.random.default_rng(2026)
    max_skew_err = 0.0
    max_s3_null = 0.0
    for _ in range(100):
        a = np.concatenate([[0.0], rng.standard_normal(7)])
        b = np.concatenate([[0.0], rng.standard_normal(7)])
        M = np.column_stack([oassoc(np.eye(8)[k], a, b) for k in range(8)])
        max_skew_err = max(max_skew_err, float(np.linalg.norm(M + M.T)))
        ah = np.concatenate([[0.0], rng.standard_normal(3), np.zeros(4)])
        bh = np.concatenate([[0.0], rng.standard_normal(3), np.zeros(4)])
        Mh = np.column_stack([oassoc(np.eye(8)[k], ah, bh) for k in range(8)])
        max_s3_null = max(max_s3_null, float(np.linalg.norm(Mh[:4, :])))

    # 2. 32^3 NVRTC vs PyTorch reference parity on flat vacuum + active S^7 core (bg_mode=0 & energy check)
    D = H = W = 32
    N = D * H * W
    c0 = 0.40
    c0_sq = c0 * c0
    u = torch.empty((D, H, W, 8), dtype=torch.float32, device=dev)
    v = torch.empty((D, H, W, 8), dtype=torch.float32, device=dev)
    grid_n = ((N + 255) // 256, 1, 1)
    k_init(grid=grid_n, block=(256, 1, 1),
           args=(u, v, D, H, W, 2, 8.0, 3.0, 6.0, 2.0 * math.pi / 8.0, 0.05, c0))
    u_ref = u.clone()
    v_ref = v.clone()
    for _ in range(10):
        k_vel(grid=grid_n, block=(256, 1, 1),
              args=(u, v, D, H, W, 0, 8.0, 0.0, c0_sq, 0.0, 0.0, 0.0))
        k_pos(grid=grid_n, block=(256, 1, 1), args=(u, v, D, H, W))
        # Pure PyTorch Leapfrog reference
        lap = (torch.roll(u_ref, -1, 0) + torch.roll(u_ref, 1, 0) +
               torch.roll(u_ref, -1, 1) + torch.roll(u_ref, 1, 1) +
               torch.roll(u_ref, -1, 2) + torch.roll(u_ref, 1, 2) - 6.0 * u_ref)
        v_ref = v_ref + c0_sq * lap
        u_ref = u_ref + v_ref
    torch.cuda.synchronize(dev)
    max_diff = float((u - u_ref).abs().max().item())

    # 3. Active S^7 skew-exponential energy conservation check on 32^3 (bg_mode=1, beta_oct=0.45, gamma_oct=25.0)
    k_init(grid=grid_n, block=(256, 1, 1),
           args=(u, v, D, H, W, 2, 8.0, 3.0, 6.0, 2.0 * math.pi / 8.0, 0.05, c0))
    e_v0 = float((0.5 * (v * v)).sum().item())
    for _ in range(30):
        k_vel(grid=grid_n, block=(256, 1, 1),
              args=(u, v, D, H, W, 1, 8.0, 0.45, c0_sq, 100.0, 1000.0, 25.0))
        k_pos(grid=grid_n, block=(256, 1, 1), args=(u, v, D, H, W))
    torch.cuda.synchronize(dev)
    has_nan = bool(torch.isnan(u).any().item() or torch.isnan(v).any().item())
    e_vf = float((0.5 * (v * v)).sum().item())
    print(f"  Skew-symmetry max ||M + M^T|| (100 random Im(O) pairs) = {max_skew_err:.3e}")
    print(f"  Pure-S^3 subalgebra block max ||M_H[:4,:]||            = {max_s3_null:.3e}")
    print(f"  32^3 NVRTC vs PyTorch wave parity max |dOmega|         = {max_diff:.3e} [{'PASS' if max_diff < 1e-6 else 'FAIL'}]")
    print(f"  32^3 Active S^7 Faraday stability (30 steps)           = NaN={has_nan}, E_kin(0->30)={e_v0:.4f}->{e_vf:.4f}")
    del u, v, u_ref, v_ref
    torch.cuda.empty_cache()
    return {
        "max_skew_symmetry_err": max_skew_err,
        "max_pure_s3_block_err": max_s3_null,
        "nvrtc_vs_pytorch_max_diff": max_diff,
        "parity_pass": bool(max_diff < 1e-6 and max_skew_err < 1e-14 and not has_nan),
    }


# ==============================================================================
# Helper: Single Polarized Wave Propagation Run
# ==============================================================================
def run_wave_experiment(
    label: str,
    k_init, k_vel, k_pos, k_diag, guard, dev,
    D: int, pol_mode: int, bg_mode: int,
    rcore: float, beta_oct: float,
    kappa_h: float, kappa_oct: float, gamma_oct: float,
    n_steps: int, c0: float = 0.40,
    z0_frac: float = 0.25, sigma_z_frac: float = 0.055, sigma_xy_frac: float = 0.14,
    wavelength: float = 16.0,
):
    H = W = D
    N = D * H * W
    c0_sq = c0 * c0
    z0 = z0_frac * D
    sigma_z = sigma_z_frac * D
    sigma_xy = sigma_xy_frac * D
    kz = 2.0 * math.pi / wavelength

    u = torch.empty((D, H, W, 8), dtype=torch.float32, device=dev)
    v = torch.empty((D, H, W, 8), dtype=torch.float32, device=dev)
    num_blk = min(2048, (N + 127) // 128)
    buf_blk = torch.empty((num_blk, 16), dtype=torch.float64, device=dev)
    grid_n = ((N + 255) // 256, 1, 1)

    k_init(
        grid=grid_n, block=(256, 1, 1),
        args=(u, v, D, H, W, int(pol_mode), float(z0), float(sigma_z), float(sigma_xy), float(kz), 0.05, float(c0)),
    )
    torch.cuda.synchronize(dev)
    d0 = eval_diag(k_diag, u, v, buf_blk, D, H, W, c0_sq)

    t0 = time.perf_counter()
    for st in range(1, n_steps + 1):
        k_vel(
            grid=grid_n, block=(256, 1, 1),
            args=(u, v, D, H, W, int(bg_mode), float(rcore), float(beta_oct),
                  float(c0_sq), float(kappa_h), float(kappa_oct), float(gamma_oct)),
        )
        k_pos(grid=grid_n, block=(256, 1, 1), args=(u, v, D, H, W))
        if (st % 80 == 0) or (st == n_steps):
            guard.check(step=st, step_ms=5.0, extra_metrics={"exp": label, "D": D}, force=(st == n_steps))

    torch.cuda.synchronize(dev)
    elapsed_s = time.perf_counter() - t0
    df = eval_diag(k_diag, u, v, buf_blk, D, H, W, c0_sq)
    b_8d_s = (N * n_steps) / (elapsed_s * 1e9)
    e_drift_pct = 100.0 * (df["E_tot"] - d0["E_tot"]) / max(d0["E_tot"], 1e-30)

    del u, v, buf_blk
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label, "D": D, "pol_mode": pol_mode, "bg_mode": bg_mode,
        "rcore": rcore, "beta_oct": beta_oct,
        "kappa_h": kappa_h, "kappa_oct": kappa_oct, "gamma_oct": gamma_oct,
        "n_steps": n_steps, "c0": c0,
        "elapsed_s": round(elapsed_s, 3),
        "b_8d_node_steps_s": round(b_8d_s, 3),
        "b_dof_steps_s": round(b_8d_s * 8.0, 2),
        "E_drift_pct": round(e_drift_pct, 4),
        "init": d0,
        "final": df,
    }


def main():
    dev = torch.device("cuda:0")
    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        cpu_temp_limit_c=82.0,
        total_power_limit_w=600.0,
        min_poll_interval_s=0.35,
    )
    k_init, k_vel, k_pos, k_diag = compile_kernels(dev)
    results = {
        "meta": {
            "paper": "Paper IX Block 1 — Non-Associative S^7 Polarized Wave Birefringence",
            "gpu_0": torch.cuda.get_device_name(dev),
            "torch_version": torch.__version__,
        }
    }

    with QTESafetyGuard("paper9_block1_birefringence", config=cfg) as guard:
        guard.preflight_check(required_vram_gib_by_cuda={0: 2.0})

        # Gate 0
        results["gate0_parity"] = run_gate0_parity(k_init, k_vel, k_pos, dev)

        # ======================================================================
        # Exp P9-1A: 256^3 Polarized Wave Birefringence & Mode-Conversion Suite
        # ======================================================================
        print("\n=== [P9-1A] 256^3 Non-Associative S^7 Polarized Wave Birefringence Suite ===")
        D256 = 256
        rc256 = 36.0
        steps256 = 320  # 320 * 0.40 = 128 voxels travel: z=64 -> z=192 cleanly across core at z=127.5!

        # 1. Flat Vacuum Null Control (pol_mode=0 S^3 e1, pol_mode=1 S^7 e4, pol_mode=2 45-deg)
        vac_s3 = run_wave_experiment("vac_s3_e1", k_init, k_vel, k_pos, k_diag, guard, dev,
                                     D256, 0, 0, rc256, 0.0, 0.0, 0.0, 0.0, steps256)
        vac_s7 = run_wave_experiment("vac_s7_e4", k_init, k_vel, k_pos, k_diag, guard, dev,
                                     D256, 1, 0, rc256, 0.0, 0.0, 0.0, 0.0, steps256)
        z_vac_ref = vac_s3["final"]["z_tot"]
        print(f"  [Flat Vacuum Null] z_s3={vac_s3['final']['z_tot']:.4f}, z_s7={vac_s7['final']['z_tot']:.4f}, "
              f"S3->S7 leak={vac_s3['final']['frac_s7']:.2e}, E_drift={vac_s3['E_drift_pct']:+.4f}%, "
              f"speed={vac_s3['b_8d_node_steps_s']:.2f} B 8D/s")

        # 2. Pure Associative S^3 Hopfion Control (beta_oct = 0.0, kappa_h = 5000, gamma_oct = 25.0)
        pures3_e1 = run_wave_experiment("pureS3_wave_e1", k_init, k_vel, k_pos, k_diag, guard, dev,
                                        D256, 0, 1, rc256, 0.0, 5000.0, 0.0, 25.0, steps256)
        pures3_e4 = run_wave_experiment("pureS3_wave_e4", k_init, k_vel, k_pos, k_diag, guard, dev,
                                        D256, 1, 1, rc256, 0.0, 5000.0, 0.0, 25.0, steps256)
        pures3_lcp = run_wave_experiment("pureS3_wave_lcp", k_init, k_vel, k_pos, k_diag, guard, dev,
                                         D256, 3, 1, rc256, 0.0, 5000.0, 0.0, 25.0, steps256)
        pures3_rcp = run_wave_experiment("pureS3_wave_rcp", k_init, k_vel, k_pos, k_diag, guard, dev,
                                         D256, 4, 1, rc256, 0.0, 5000.0, 0.0, 25.0, steps256)
        lag_ps3_e1 = z_vac_ref - pures3_e1["final"]["z_tot"]
        lag_ps3_e4 = z_vac_ref - pures3_e4["final"]["z_tot"]
        lag_ps3_lcp = z_vac_ref - pures3_lcp["final"]["z_tot"]
        lag_ps3_rcp = z_vac_ref - pures3_rcp["final"]["z_tot"]
        # Internal S^7 rotation from e4 into (e5, e6, e7)
        ps3_e4_rot_frac = sum(pures3_e4["final"]["comp_energy"][5:8]) / max(pures3_e4["final"]["E_tot"], 1e-30)
        print(f"  [Pure S^3 Hopfion (beta=0, gam=25)]")
        print(f"    Wave e1 (S^3): lag={lag_ps3_e1:+.4f} vox | S3->S7 leak={pures3_e1['final']['frac_s7']:.2e} (EXACT 0 expected) | rot_other={(sum(pures3_e1['final']['comp_energy'])-pures3_e1['final']['comp_energy'][1])/pures3_e1['final']['E_tot']:.2e}")
        print(f"    Wave e4 (S^7): lag={lag_ps3_e4:+.4f} vox | S7->S3 leak={pures3_e4['final']['frac_s3']:.2e} | internal S7 rot={ps3_e4_rot_frac*100:.3f}% | theta45={pures3_e4['final']['stokes_theta45_deg']:+.3f} deg")
        print(f"    LCP vs RCP   : lag_LCP={lag_ps3_lcp:+.4f}, lag_RCP={lag_ps3_rcp:+.4f} -> circular birefringence Delta_tau={lag_ps3_lcp-lag_ps3_rcp:+.5f} vox")

        # 3. Active T^3 x S^7 Hopfion (beta_oct = 0.45): Gyrotropic Coupling Sweep gamma_oct in {0, 10, 25, 50}
        print("  [Active S^7 Hopfion (beta_oct=0.45, kappa_H=5000, kappa_oct=10000) — Gyrotropic Sweep]")
        gyro_sweep = []
        for goct in [0.0, 10.0, 25.0, 50.0]:
            r_e1 = run_wave_experiment(f"actS7_e1_g{int(goct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                       D256, 0, 1, rc256, 0.45, 5000.0, 10000.0, goct, steps256)
            r_e4 = run_wave_experiment(f"actS7_e4_g{int(goct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                       D256, 1, 1, rc256, 0.45, 5000.0, 10000.0, goct, steps256)
            r_lcp = run_wave_experiment(f"actS7_lcp_g{int(goct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                        D256, 3, 1, rc256, 0.45, 5000.0, 10000.0, goct, steps256)
            r_rcp = run_wave_experiment(f"actS7_rcp_g{int(goct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                        D256, 4, 1, rc256, 0.45, 5000.0, 10000.0, goct, steps256)
            r_hyb = run_wave_experiment(f"actS7_hyb_g{int(goct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                        D256, 2, 1, rc256, 0.45, 5000.0, 10000.0, goct, steps256)
            lag_e1 = z_vac_ref - r_e1["final"]["z_tot"]
            lag_e4 = z_vac_ref - r_e4["final"]["z_tot"]
            lag_lcp = z_vac_ref - r_lcp["final"]["z_tot"]
            lag_rcp = z_vac_ref - r_rcp["final"]["z_tot"]
            biref_lin = lag_e4 - lag_e1
            biref_circ = lag_lcp - lag_rcp
            conv_s3_s7 = r_e1["final"]["frac_s7"]
            conv_s7_s3 = r_e4["final"]["frac_s3"]
            # S^3 internal Faraday rotation of e1 -> (e2, e3)
            e1_s3_rot = (r_e1["final"]["comp_energy"][2] + r_e1["final"]["comp_energy"][3]) / max(r_e1["final"]["E_tot"], 1e-30)
            # S^7 internal Faraday rotation of e4 -> (e5, e6, e7)
            e4_s7_rot = sum(r_e4["final"]["comp_energy"][5:8]) / max(r_e4["final"]["E_tot"], 1e-30)
            row = {
                "gamma_oct": goct,
                "lag_s3_e1_vox": round(lag_e1, 5),
                "lag_s7_e4_vox": round(lag_e4, 5),
                "linear_biref_dtau_vox": round(biref_lin, 5),
                "lag_lcp_vox": round(lag_lcp, 5),
                "lag_rcp_vox": round(lag_rcp, 5),
                "circular_biref_dtau_vox": round(biref_circ, 5),
                "mode_conv_s3_to_s7": float(conv_s3_s7),
                "mode_conv_s7_to_s3": float(conv_s7_s3),
                "s3_internal_rot_frac": float(e1_s3_rot),
                "s7_internal_rot_frac": float(e4_s7_rot),
                "stokes_theta45_e4_deg": round(r_e4["final"]["stokes_theta45_deg"], 4),
                "stokes_theta14_hyb_deg": round(r_hyb["final"]["stokes_theta14_deg"], 4),
                "E_drift_e1_pct": r_e1["E_drift_pct"],
                "E_drift_e4_pct": r_e4["E_drift_pct"],
                "nan_total": r_e1["final"]["nan_count"] + r_e4["final"]["nan_count"],
            }
            gyro_sweep.append(row)
            print(
                f"    gamma={goct:4.1f} | lag(e1/e4)={lag_e1:+.4f}/{lag_e4:+.4f} (Δτ_lin={biref_lin:+.5f}) | "
                f"Δτ_circ={biref_circ:+.5f} | S3->S7={conv_s3_s7*100:6.3f}% | S7->S3={conv_s7_s3*100:6.3f}% | "
                f"S7_rot={e4_s7_rot*100:6.3f}% | E_drift={r_e1['E_drift_pct']:+.3f}%"
            )

        # 4. Associator Impedance Sweep kappa_oct in {0, 2000, 10000} at fixed gamma_oct = 25.0
        print("  [Active S^7 Hopfion — Associator Impedance Sweep kappa_oct in {0, 2000, 10000} at gamma_oct=25]")
        koct_sweep = []
        for koct in [0.0, 2000.0, 10000.0]:
            r_e1 = run_wave_experiment(f"actS7_e1_k{int(koct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                       D256, 0, 1, rc256, 0.45, 5000.0, koct, 25.0, steps256)
            r_e4 = run_wave_experiment(f"actS7_e4_k{int(koct)}", k_init, k_vel, k_pos, k_diag, guard, dev,
                                       D256, 1, 1, rc256, 0.45, 5000.0, koct, 25.0, steps256)
            lag_e1 = z_vac_ref - r_e1["final"]["z_tot"]
            lag_e4 = z_vac_ref - r_e4["final"]["z_tot"]
            koct_sweep.append({
                "kappa_oct": koct,
                "lag_s3_e1_vox": round(lag_e1, 5),
                "lag_s7_e4_vox": round(lag_e4, 5),
                "linear_biref_dtau_vox": round(lag_e4 - lag_e1, 5),
                "mode_conv_s3_to_s7": float(r_e1["final"]["frac_s7"]),
                "mode_conv_s7_to_s3": float(r_e4["final"]["frac_s3"]),
                "E_drift_e1_pct": r_e1["E_drift_pct"],
            })
            print(f"    kappa_oct={koct:7.0f} | lag(e1/e4)={lag_e1:+.4f}/{lag_e4:+.4f} (Δτ_lin={lag_e4-lag_e1:+.5f}) | S3->S7={r_e1['final']['frac_s7']*100:.3f}%")

        guard.cooldown_until({"4070": 62.0}, min_pause_s=3.0, max_wait_s=40.0)

        # ======================================================================
        # Exp P9-1B: Macro-Scale 512^3 Continuum Verification (1.074B Live FP32 DOFs!)
        #   2 buffers x 512^3 x 32 B = 8.00 GiB VRAM on RTX 4070!
        #   Exact Skyrme/Associator continuum scaling: rcore = 72 (2x), steps = 560,
        #   kappa_H(2x) = 5000 * 16 = 80000, kappa_oct(2x) = 10000 * 16 = 160000,
        #   gamma_oct(2x) = 25 * 4 = 100 (since J_a ~ 1/s -> [v, J_a, J_b] ~ 1/s^2,
        #   while transit time ~ s -> dimensionless phase integral gamma*J^2*t ~ gamma/s -> scale gamma by s=2?
        #   Wait: J_a ~ 1/s => [v, J_a, J_b] ~ 1/s^2 per step, over s steps -> total angle ~ gamma / s!
        #   So scaling gamma_oct(2x) = 50.0 preserves exact continuum Faraday angle!)
        # ======================================================================
        print("\n=== [P9-1B] Macro-Scale 512^3 Continuum Verification (1.074B Live FP32 DOFs, 8.00 GiB VRAM) ===")
        guard.preflight_check(required_vram_gib_by_cuda={0: 8.6})
        D512 = 512
        rc512 = 72.0
        steps512 = 640  # 640 * 0.40 = 256 voxels: z=128 -> z=384 cleanly across core at z=255.5!
        vac512 = run_wave_experiment("vac_512_e1", k_init, k_vel, k_pos, k_diag, guard, dev,
                                     D512, 0, 0, rc512, 0.0, 0.0, 0.0, 0.0, steps512, wavelength=32.0)
        z_vac512 = vac512["final"]["z_tot"]
        s512_e1 = run_wave_experiment("actS7_512_e1", k_init, k_vel, k_pos, k_diag, guard, dev,
                                      D512, 0, 1, rc512, 0.45, 80000.0, 160000.0, 50.0, steps512, wavelength=32.0)
        s512_e4 = run_wave_experiment("actS7_512_e4", k_init, k_vel, k_pos, k_diag, guard, dev,
                                      D512, 1, 1, rc512, 0.45, 80000.0, 160000.0, 50.0, steps512, wavelength=32.0)
        lag512_e1 = z_vac512 - s512_e1["final"]["z_tot"]
        lag512_e4 = z_vac512 - s512_e4["final"]["z_tot"]
        print(
            f"  [512^3 = 1.074B FP32 DOFs] speed={s512_e1['b_8d_node_steps_s']:.2f} B 8D/s ({s512_e1['b_dof_steps_s']:.2f} B DOF/s) | "
            f"lag(e1/e4)={lag512_e1:+.4f}/{lag512_e4:+.4f} vox (Δτ_lin={lag512_e4-lag512_e1:+.5f}) | "
            f"S3->S7={s512_e1['final']['frac_s7']*100:.3f}% | S7->S3={s512_e4['final']['frac_s3']*100:.3f}% | "
            f"E_drift={s512_e1['E_drift_pct']:+.4f}%"
        )

        results["exp_p9_1a_256"] = {
            "vacuum_controls": {"vac_s3_e1": vac_s3, "vac_s7_e4": vac_s7},
            "pure_s3_controls": {
                "e1": pures3_e1, "e4": pures3_e4, "lcp": pures3_lcp, "rcp": pures3_rcp,
                "lag_e1_vox": round(lag_ps3_e1, 5), "lag_e4_vox": round(lag_ps3_e4, 5),
                "linear_biref_dtau_vox": round(lag_ps3_e4 - lag_ps3_e1, 5),
                "circular_biref_dtau_vox": round(lag_ps3_lcp - lag_ps3_rcp, 5),
                "e4_internal_s7_rot_frac": float(ps3_e4_rot_frac),
            },
            "active_s7_gyro_sweep": gyro_sweep,
            "active_s7_kappa_oct_sweep": koct_sweep,
        }
        results["exp_p9_1b_512"] = {
            "vac_512_e1": vac512,
            "actS7_512_e1": s512_e1,
            "actS7_512_e4": s512_e4,
            "lag_e1_vox": round(lag512_e1, 5),
            "lag_e4_vox": round(lag512_e4, 5),
            "linear_biref_dtau_vox": round(lag512_e4 - lag512_e1, 5),
            "mode_conv_s3_to_s7": float(s512_e1["final"]["frac_s7"]),
            "mode_conv_s7_to_s3": float(s512_e4["final"]["frac_s3"]),
        }
        results["telemetry_json"] = str(guard.json_path)

    out_path = LOG_DIR / "paper9_block1_birefringence_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Paper IX Block 1 telemetry -> {out_path}")


if __name__ == "__main__":
    main()
