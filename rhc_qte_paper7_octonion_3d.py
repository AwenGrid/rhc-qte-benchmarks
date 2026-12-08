"""
rhc_qte_paper7_octonion_3d.py
=============================
Awen Grid — Paper VII Block 1: Full Back-Reactive S^3 <-> S^7 Non-Associative
Octonionic Field Dynamics on T^3 x S^7 (Monolithic 8D CUDA + Dual-GPU Closed Loop).

Experiments (all supervised by QTESafetyGuard):
  Exp 1A — Gate 0 Exact Algebraic & Subalgebra Verification:
      Verifies CUDA Cayley-Dickson o_mul against awen_collider.algebra.octonion_mul,
      Hurwitz composition norm, Moufang alternativity, and pure-S^3 zero-associator control.
  Exp 1B — Back-Reaction on Derrick Stability & Dedekind Breather (128^3):
      Sweeps non-associative associator coupling kappa_oct in {0, 500, 2500, 10000} at
      marginal kappa_H = 100 (2,000 steps) and under eta = 0.96 Hold Lock (600 steps),
      measuring B_S3 preservation, core radius R_*, and breather FFT amplitude/frequency.
  Exp 1C — Closing Paper V's Dual-GPU Collider Loop (RTX 4070 S^3 <-> RTX 2080S S^7):
      True bidirectional closed-loop counter-rotating collision (128^3, 500 steps) where
      GPU 1 computes voxel-wise Cayley-Dickson Associative Rift R_oct(x) and streams it
      back via pinned PCIe DMA into GPU 0's lam_eff(x) across kappa_rift in {0, 50, 250, 1000}.
  Exp 1D — Macro-Scale 8D float8 S^7 Scaling (256^3 & 512^3 = 134.22M 8D Nodes =
      1.074 Billion Live FP32 Components, 512 Octonionic Hopfions, Dual-Trial).

License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPT_DIR.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

_COLLIDER_V1_ROOT = _ROOT_DIR / "awen-grid-digital-collider-master" / "awen-grid-digital-collider-master"
if str(_COLLIDER_V1_ROOT) not in sys.path:
    sys.path.insert(0, str(_COLLIDER_V1_ROOT))

from awen_collider import algebra as awen_alg
from awen_collider import constants as awen_const
from qte_safety_guard import QTESafetyGuard, SafetyConfig, SafetyTripError

OCT_CU = _SCRIPT_DIR / "qte_paper7_octonion_kernel.cu"
P6_512_CU = _SCRIPT_DIR / "qte_paper6_512_kernel.cu"
LOG_DIR = _SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOST_2_THRUST = 2.0 / 7.0
GOLDEN_ANGLE_DEG = 137.5
ETA_HOLD = 24.0 / 25.0
ETA_ZERO = 1.00
RED_BLOCKS = 2048


def build_rhc_rotors(fold_deg: float = GOLDEN_ANGLE_DEG):
    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    bw, bx, by, bz = math.cos(theta_120 / 2.0), s_120, s_120, s_120
    aw, ax, ay, az = bw, -bx, -by, -bz
    f_rad = math.radians(fold_deg)
    fw, fx = math.cos(f_rad), math.sin(f_rad)
    return (bw, bx, by, bz), (aw, ax, ay, az), (fw, fx)


def advance_vacuum(bg: Tuple[float, float, float, float], b, a, f, eta: float) -> Tuple[float, float, float, float]:
    mw, mx, my, mz = bg
    bw, bx, by, bz = b
    aw, ax, ay, az = a
    fw, fx = f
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
    inv = 1.0 / math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12)
    return (nw * inv, nx * inv, ny * inv, nz * inv)


def _cleanup_all():
    gc.collect()
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.synchronize(i)
            torch.cuda.empty_cache()


def _hw_stats(guard: QTESafetyGuard, start_idx: int) -> Dict[str, Any]:
    samples = guard.history[start_idx:]
    if not samples:
        return {}
    stats: Dict[str, Any] = {}
    for cidx in (0, 1):
        temps, pwrs, fans, vrams = [], [], [], []
        for s in samples:
            for g in s["gpus"]:
                if g["cuda_index"] == cidx:
                    temps.append(g["temp_c"])
                    pwrs.append(g["power_w"])
                    if g["fan_pct"] is not None:
                        fans.append(g["fan_pct"])
                    vrams.append(g["vram_used_gib"])
        if temps:
            stats[f"gpu{cidx}_max_c"] = round(max(temps), 1)
            stats[f"gpu{cidx}_avg_w"] = round(sum(pwrs) / len(pwrs), 2)
            stats[f"gpu{cidx}_max_w"] = round(max(pwrs), 2)
            stats[f"gpu{cidx}_max_fan_pct"] = max(fans) if fans else None
            stats[f"gpu{cidx}_peak_vram_gib"] = round(max(vrams), 2)
    sys_pwrs = [s["est_total_system_w"] for s in samples]
    stats["sys_max_w"] = round(max(sys_pwrs), 2)
    return stats


def compile_kernels(dev0: torch.device) -> Dict[str, Any]:
    oct_src = OCT_CU.read_text(encoding="utf-8")
    p6_src = P6_512_CU.read_text(encoding="utf-8")
    out = {}
    with torch.cuda.device(dev0):
        for name in (
            "octonion_algebra_selftest_kernel",
            "init_octonion_hopfion_kernel",
            "octonion_backreactive_step_kernel",
            "octonion_diagnostics_gridstride_kernel",
            "collider_closed_loop_step_kernel",
        ):
            out[name] = torch.cuda._compile_kernel(oct_src, name)
        for name in (
            "init_dual_hopfion_3d_kernel",
            "collider_diagnostics_gridstride_kernel",
        ):
            out[name] = torch.cuda._compile_kernel(p6_src, name)
    return out


def _thermal_pace(guard: QTESafetyGuard, soft_c: float = 68.0, cool_to_c: float = 61.0):
    """Proactive thermal pacing: if RTX 4070 reaches soft_c, pause briefly before ever nearing 75 C."""
    snap = guard.sample(step=-3)
    for g in snap["gpus"]:
        if g["cuda_index"] == 0 and g["temp_c"] >= soft_c:
            guard.cooldown_until({"4070": cool_to_c, "2080": 62.0}, min_pause_s=3.0, max_wait_s=45.0)
            return


def eval_oct_diag(k_red, om_tensor, red_buf, side, cell_size, bg, dev) -> Dict[str, Any]:
    n_knots = (side // cell_size) ** 3
    N = side ** 3
    with torch.cuda.device(dev):
        k_red(
            grid=(RED_BLOCKS, 1, 1), block=(128, 1, 1),
            args=(om_tensor, red_buf, side, side, side, int(cell_size), bg[0], bg[1], bg[2], bg[3]),
        )
        torch.cuda.synchronize(dev)
        arr = red_buf.cpu().numpy()
    sums = arr[:, :9].sum(axis=0)
    max_mouf = float(arr[:, 9].max())
    max_ne = float(arr[:, 10].max())
    nan_cnt = float(arr[:, 11].sum())
    inv_2pi2 = 1.0 / (2.0 * math.pi * math.pi)
    r_core_mean = float(sums[7] / max(sums[8], 1e-12))
    return {
        "b_signed": round(float(sums[0] * inv_2pi2), 6),
        "b_per_knot": round(float(sums[1] * inv_2pi2 / n_knots), 6),
        "f2_per_knot": round(float(sums[2] / n_knots), 6),
        "a2_per_knot": round(float(sums[3] / n_knots), 6),
        "phi2_frac": round(float(sums[4] / N), 6),
        "align3d_s7": round(float(sums[5] / N), 6),
        "core_vol_frac": round(float(sums[6] / N), 6),
        "r_core_mean": round(r_core_mean, 4),
        "max_moufang_err": max_mouf,
        "max_norm_err_s7": max_ne,
        "all_finite": (nan_cnt == 0.0),
    }


# ==============================================================================
# EXP 1A: Gate 0 — Exact Cayley-Dickson & Pure-S^3 Zero-Associator Verification
# ==============================================================================

def run_exp_1a(kernels, guard, dev0) -> Dict[str, Any]:
    print("\n=== EXP 1A — GATE 0: CAYLEY-DICKSON O_MUL, HURWITZ, MOUFANG & PURE-S^3 CONTROL ===")
    rng = np.random.default_rng(2026)
    n_test = 65536
    x_np = awen_alg.random_unit_octonions(n_test, rng).astype(np.float32)
    y_np = awen_alg.random_unit_octonions(n_test, rng).astype(np.float32)
    z_np = awen_alg.random_unit_octonions(n_test, rng).astype(np.float32)

    xy_ref = awen_alg.octonion_mul(x_np.astype(np.float64), y_np.astype(np.float64)).astype(np.float32)
    assoc_ref = awen_alg.associator(
        x_np.astype(np.float64), y_np.astype(np.float64), z_np.astype(np.float64)
    ).astype(np.float32)

    with torch.cuda.device(dev0):
        tx = torch.tensor(x_np, device=dev0)
        ty = torch.tensor(y_np, device=dev0)
        tz = torch.tensor(z_np, device=dev0)
        txy = torch.empty_like(tx)
        tas = torch.empty_like(tx)
        tmf = torch.empty((n_test,), dtype=torch.float32, device=dev0)
        blk = (n_test + 255) // 256
        kernels["octonion_algebra_selftest_kernel"](
            grid=(blk, 1, 1), block=(256, 1, 1),
            args=(tx, ty, tz, txy, tas, tmf, int(n_test)),
        )
        torch.cuda.synchronize(dev0)
        xy_gpu = txy.cpu().numpy()
        as_gpu = tas.cpu().numpy()
        mf_max = float(tmf.max().item())
        del tx, ty, tz, txy, tas, tmf
    _cleanup_all()

    mul_err = float(np.max(np.abs(xy_gpu - xy_ref)))
    assoc_err = float(np.max(np.abs(as_gpu - assoc_ref)))
    hurwitz_err = float(np.max(np.abs(np.linalg.norm(xy_gpu, axis=-1) - 1.0)))
    mean_assoc_norm = float(np.mean(np.linalg.norm(as_gpu, axis=-1)))

    # Pure S^3 Hopfion control on 128^3 -> A_3D^2 MUST be identically 0.0
    side = 128
    N = side ** 3
    with torch.cuda.device(dev0):
        om = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
        rb = torch.empty((RED_BLOCKS, 12), dtype=torch.float64, device=dev0)
        kernels["init_octonion_hopfion_kernel"](
            grid=((N + 255) // 256, 1, 1), block=(256, 1, 1),
            args=(om, side, side, side, side, 16.0, 0.0),
        )
        m_s3 = eval_oct_diag(kernels["octonion_diagnostics_gridstride_kernel"], om, rb, side, side, (1, 0, 0, 0), dev0)
        del om, rb
    _cleanup_all()

    passed = (mul_err < 1e-6 and assoc_err < 2e-6 and hurwitz_err < 1e-6 and mf_max < 2e-6 and m_s3["a2_per_knot"] == 0.0)
    print(
        f"  [Gate 0] o_mul_err={mul_err:.2e} | assoc_err={assoc_err:.2e} | hurwitz_err={hurwitz_err:.2e} | "
        f"moufang_err={mf_max:.2e} | mean||[x,y,z]||={mean_assoc_norm:.4f} | "
        f"Pure-S^3 A_3D^2={m_s3['a2_per_knot']:.2e} | PASS={passed}"
    )
    if not passed:
        raise RuntimeError("Exp 1A Gate 0 failed!")
    return {
        "o_mul_max_err": mul_err,
        "assoc_max_err": assoc_err,
        "hurwitz_norm_err": hurwitz_err,
        "moufang_max_err": mf_max,
        "mean_random_s7_assoc_norm": round(mean_assoc_norm, 5),
        "pure_s3_a2": m_s3["a2_per_knot"],
        "pure_s3_b": m_s3["b_signed"],
        "passed": passed,
    }


# ==============================================================================
# EXP 1B: Octonionic Back-Reaction on Derrick Collapse & Dedekind Breather (128^3)
# ==============================================================================

def run_exp_1b(kernels, guard, dev0) -> Dict[str, Any]:
    print("\n=== EXP 1B — NON-ASSOCIATIVE S^7 BACK-REACTION: DERRICK STABILITY & DEDEKIND BREATHER (128^3) ===")
    side = 128
    N = side ** 3
    threads = 256
    blocks = (N + threads - 1) // threads
    b_rot, a_rot, f_rot = build_rhc_rotors(GOLDEN_ANGLE_DEG)
    oct_ang = 2.0 * math.pi * (awen_const.CHANNEL_PINEAL_HZ / (awen_const.ROTOR_RPM / 60.0)) * awen_const.BASE13_CLOCK_RATIO / 24.0

    # --- Part 1B-i: Marginal Derrick Stability Sweep (eta=1.00, kappa_H=100, 2,000 steps) ---
    derrick_cases = [
        ("Pure_S3_Control",       0.00,     0.0),
        ("S7_Passive_ko0",        0.45,     0.0),
        ("S7_BackReact_ko500",    0.45,   500.0),
        ("S7_BackReact_ko2500",   0.45,  2500.0),
        ("S7_BackReact_ko10000",  0.45, 10000.0),
    ]
    derrick_rows = []
    steps_d = 2000
    lam = 0.50
    kh = 100.0

    for label, beta_oct, ko in derrick_cases:
        guard.preflight_check(required_vram_gib_by_cuda={0: 0.4})
        with torch.cuda.device(dev0):
            om_a = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
            om_b = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
            rb = torch.empty((RED_BLOCKS, 12), dtype=torch.float64, device=dev0)
            kernels["init_octonion_hopfion_kernel"](
                grid=(blocks, 1, 1), block=(threads, 1, 1),
                args=(om_a, side, side, side, side, 16.0, float(beta_oct)),
            )
            torch.cuda.synchronize(dev0)
            bg = (1.0, 0.0, 0.0, 0.0)
            m0 = eval_oct_diag(kernels["octonion_diagnostics_gridstride_kernel"], om_a, rb, side, side, bg, dev0)
            cur_in, cur_out = om_a, om_b
            b_trace = {0: m0["b_signed"]}
            a2_trace = {0: m0["a2_per_knot"]}

            for st in range(1, steps_d + 1):
                kernels["octonion_backreactive_step_kernel"](
                    grid=(blocks, 1, 1), block=(threads, 1, 1),
                    args=(
                        cur_in, cur_out, side, side, side,
                        float(lam), float(kh), float(ko),
                        b_rot[0], b_rot[1], b_rot[2], b_rot[3],
                        a_rot[0], a_rot[1], a_rot[2], a_rot[3],
                        f_rot[0], f_rot[1], float(ETA_ZERO), float(oct_ang),
                    ),
                )
                cur_in, cur_out = cur_out, cur_in
                bg = advance_vacuum(bg, b_rot, a_rot, f_rot, ETA_ZERO)
                if st % 250 == 0:
                    torch.cuda.synchronize(dev0)
                    guard.check(step=st, step_ms=1.0, extra_metrics={"exp": "1B-i", "label": label}, force=True)
                    _thermal_pace(guard, soft_c=68.0, cool_to_c=60.0)
                if st % 500 == 0:
                    m = eval_oct_diag(kernels["octonion_diagnostics_gridstride_kernel"], cur_in, rb, side, side, bg, dev0)
                    b_trace[st] = m["b_signed"]
                    a2_trace[st] = m["a2_per_knot"]

            m_end = m
            del cur_in, cur_out, om_a, om_b, rb
        _cleanup_all()
        guard.cooldown_until({"4070": 60.0}, min_pause_s=3.0, max_wait_s=40.0)

        row = {
            "label": label,
            "beta_oct": beta_oct,
            "kappa_oct": ko,
            "b_0": m0["b_signed"],
            "b_500": b_trace[500],
            "b_1000": b_trace[1000],
            "b_1500": b_trace[1500],
            "b_2000": m_end["b_signed"],
            "a2_0": m0["a2_per_knot"],
            "a2_2000": m_end["a2_per_knot"],
            "phi2_0": m0["phi2_frac"],
            "phi2_2000": m_end["phi2_frac"],
            "r_core_2000": m_end["r_core_mean"],
            "max_moufang_err": m_end["max_moufang_err"],
            "max_norm_err_s7": m_end["max_norm_err_s7"],
        }
        derrick_rows.append(row)
        print(
            f"  [1B-i Derrick {label:<22s}] B_S3: {row['b_0']:+.4f} -> 500:{row['b_500']:+.4f} -> "
            f"1000:{row['b_1000']:+.4f} -> 2000:{row['b_2000']:+.4f} | "
            f"A^2(0)={row['a2_0']:.4f} -> {row['a2_2000']:.4f} | R*={row['r_core_2000']:.2f} | Mouf={row['max_moufang_err']:.2e}"
        )

    # --- Part 1B-ii: Dedekind eta=0.96 Breather Shift Sweep (600 steps, kappa_H=250) ---
    breather_cases = [
        ("Pure_S3_eta096",       0.00,     0.0),
        ("S7_Passive_eta096",    0.45,     0.0),
        ("S7_BackReact_ko2500",  0.45,  2500.0),
        ("S7_BackReact_ko10000", 0.45, 10000.0),
    ]
    breather_rows = []
    for label, beta_oct, ko in breather_cases:
        with torch.cuda.device(dev0):
            om_a = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
            om_b = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
            rb = torch.empty((RED_BLOCKS, 12), dtype=torch.float64, device=dev0)
            kernels["init_octonion_hopfion_kernel"](
                grid=(blocks, 1, 1), block=(threads, 1, 1),
                args=(om_a, side, side, side, side, 16.0, float(beta_oct)),
            )
            torch.cuda.synchronize(dev0)
            bg = (1.0, 0.0, 0.0, 0.0)
            cur_in, cur_out = om_a, om_b
            r_series = []
            for st in range(1, 601):
                kernels["octonion_backreactive_step_kernel"](
                    grid=(blocks, 1, 1), block=(threads, 1, 1),
                    args=(
                        cur_in, cur_out, side, side, side,
                        0.50, 250.0, float(ko),
                        b_rot[0], b_rot[1], b_rot[2], b_rot[3],
                        a_rot[0], a_rot[1], a_rot[2], a_rot[3],
                        f_rot[0], f_rot[1], float(ETA_HOLD), float(oct_ang),
                    ),
                )
                cur_in, cur_out = cur_out, cur_in
                bg = advance_vacuum(bg, b_rot, a_rot, f_rot, ETA_HOLD)
                if st % 200 == 0:
                    torch.cuda.synchronize(dev0)
                    guard.check(step=st, step_ms=1.0, extra_metrics={"exp": "1B-ii", "label": label}, force=True)
                    _thermal_pace(guard, soft_c=68.0, cool_to_c=60.0)
                if st >= 200 and st % 2 == 0:
                    m = eval_oct_diag(kernels["octonion_diagnostics_gridstride_kernel"], cur_in, rb, side, side, bg, dev0)
                    r_series.append(m["r_core_mean"])
            m_end = eval_oct_diag(kernels["octonion_diagnostics_gridstride_kernel"], cur_in, rb, side, side, bg, dev0)
            del cur_in, cur_out, om_a, om_b, rb
        _cleanup_all()
        guard.cooldown_until({"4070": 60.0}, min_pause_s=3.0, max_wait_s=40.0)

        rs = np.array(r_series, dtype=np.float64)
        r_mean = float(rs.mean())
        r_amp = float(0.5 * (rs.max() - rs.min()))
        # Dominant FFT frequency (dt = 2 steps)
        spec = np.abs(np.fft.rfft(rs - r_mean))
        freqs = np.fft.rfftfreq(len(rs), d=2.0)
        dom_f = float(freqs[1 + int(np.argmax(spec[1:]))]) if len(spec) > 2 else 0.0
        brow = {
            "label": label,
            "beta_oct": beta_oct,
            "kappa_oct": ko,
            "r_mean_px": round(r_mean, 4),
            "breather_amp_px": round(r_amp, 4),
            "dom_freq_cyc_per_step": round(dom_f, 4),
            "b_end": m_end["b_signed"],
            "a2_end": m_end["a2_per_knot"],
        }
        breather_rows.append(brow)
        print(
            f"  [1B-ii Breather {label:<21s}] R_mean={brow['r_mean_px']:.3f} px | "
            f"Amp={brow['breather_amp_px']:.4f} px | f_dom={brow['dom_freq_cyc_per_step']:.4f} | A^2={brow['a2_end']:.4f}"
        )

    return {"derrick_stability_sweep": derrick_rows, "dedekind_breather_sweep": breather_rows}


# ==============================================================================
# EXP 1C: Closing Paper V's Dual-GPU Collider Loop (RTX 4070 <-> RTX 2080 SUPER)
# ==============================================================================

def run_exp_1c_closed_loop(kernels, guard, dev0, dev1) -> Dict[str, Any]:
    print("\n=== EXP 1C — DUAL-GPU CLOSED-LOOP COLLIDER (RTX 4070 S^3 <-> RTX 2080 SUPER S^7 RIFT) ===")
    side = 128
    N = side ** 3
    threads = 256
    blocks = (N + threads - 1) // threads
    slab_hw = 4
    z_mid = 0.5 * (side - 1)
    z0 = max(0, int(round(z_mid)) - slab_hw)
    z1 = min(side, int(round(z_mid)) + slab_hw + 1)
    n_slab_z = z1 - z0
    n_slab = n_slab_z * side * side
    b_rot, a_rot, f_rot = build_rhc_rotors(GOLDEN_ANGLE_DEG)

    # Setup GPU 1 S^7 Cayley-Dickson Imaginary Ledger (exact Paper V / Collider v1 generators)
    rng = np.random.default_rng(1400)
    psi_i_np = awen_alg.random_unit_octonions(n_slab, rng).astype(np.float32)
    q_obs_np = awen_alg.from_axis_angle(
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), awen_const.OBSERVER_THETA
    )
    probe_np = np.zeros((1, 8), dtype=np.float32)
    probe_np[0, :4] = q_obs_np.astype(np.float32)

    f_ref = awen_const.ROTOR_RPM / 60.0
    ang_a = 2.0 * math.pi * (awen_const.CHANNEL_A_HZ / f_ref) * awen_const.BASE13_CLOCK_RATIO / 24.0
    ang_p = 2.0 * math.pi * (awen_const.CHANNEL_PINEAL_HZ / f_ref) * awen_const.BASE13_CLOCK_RATIO / 24.0
    g_l_np = np.zeros((1, 8), dtype=np.float32)
    g_r_np = np.zeros((1, 8), dtype=np.float32)
    g_l_np[0, 0], g_l_np[0, 4] = math.cos(ang_p), math.sin(ang_p)
    g_r_np[0, 0], g_r_np[0, 1] = math.cos(ang_a), math.sin(ang_a)

    rows = []
    steps = 560  # Captures full deep head-on collision peak
    for kr in (0.0, 50.0, 250.0, 1000.0):
        guard.preflight_check(required_vram_gib_by_cuda={0: 0.4, 1: 0.4})
        hist_start = len(guard.history)

        # Pinned host bridges for bidirectional GPU 0 <-> GPU 1 feedback
        h_slab_0to1 = torch.empty((n_slab_z, side, side, 4), dtype=torch.float32, pin_memory=True)
        h_rift_1to0 = torch.empty((n_slab_z, side, side), dtype=torch.float32, pin_memory=True)

        with torch.cuda.device(dev1):
            psi_i = torch.tensor(psi_i_np, dtype=torch.float32, device=dev1)
            probe = torch.tensor(probe_np, dtype=torch.float32, device=dev1)
            gen_l = torch.tensor(g_l_np, dtype=torch.float32, device=dev1)
            gen_r_inv = awen_alg.oinverse(torch.tensor(g_r_np, dtype=torch.float32, device=dev1), xp=torch)
            d1_slab = torch.empty((n_slab_z, side, side, 4), dtype=torch.float32, device=dev1)

        with torch.cuda.device(dev0):
            psi_a = torch.empty((side, side, side, 4), dtype=torch.float32, device=dev0)
            psi_b = torch.empty((side, side, side, 4), dtype=torch.float32, device=dev0)
            d0_rift = torch.zeros((n_slab_z, side, side), dtype=torch.float32, device=dev0)
            red_buf = torch.empty((RED_BLOCKS, 26), dtype=torch.float64, device=dev0)

            kernels["init_dual_hopfion_3d_kernel"](
                grid=(blocks, 1, 1), block=(threads, 1, 1),
                args=(psi_a, side, side, side, float(z_mid - 19.0), float(z_mid + 19.0), 16.0, 1.0, -1.0, 2),
            )
            psi_b.copy_(psi_a)
            torch.cuda.synchronize(dev0)

        bg = (1.0, 0.0, 0.0, 0.0)
        cur_in, cur_out = psi_a, psi_b
        peak_tzz = -1e9
        peak_phi = -1e9
        peak_step = 0
        peak_diag = {}
        peak_qqo_core = 0.0

        def eval_col_diag():
            with torch.cuda.device(dev0):
                kernels["collider_diagnostics_gridstride_kernel"](
                    grid=(RED_BLOCKS, 1, 1), block=(128, 1, 1),
                    args=(
                        cur_out, cur_in, red_buf,
                        side, side, side, float(z_mid), int(slab_hw),
                        bg[0], bg[1], bg[2], bg[3],
                        b_rot[0], b_rot[1], b_rot[2], b_rot[3],
                        a_rot[0], a_rot[1], a_rot[2], a_rot[3],
                        f_rot[0], f_rot[1], float(ETA_ZERO),
                    ),
                )
                torch.cuda.synchronize(dev0)
                arr = red_buf.cpu().numpy()
            tot = arr[:, :24].sum(axis=0)
            inv_2pi2 = 1.0 / (2.0 * math.pi * math.pi)
            S_perp = math.hypot(tot[11], tot[12])
            S_tot = float(tot[14])
            return {
                "b_pos": float(tot[0] * inv_2pi2),
                "b_neg": float(tot[1] * inv_2pi2),
                "t_zz_slab": float(tot[5]),
                "phi_slab": float(tot[6]),
                "voidance_S_perp": S_perp / max(S_tot, 1e-12),
                "max_norm_err": float(arr[:, 24].max()),
            }

        for st in range(1, steps + 1):
            # Bidirectional S^3 -> S^7 -> S^3 feedback every 4 steps
            if st % 4 == 1:
                with torch.cuda.device(dev0):
                    h_slab_0to1.copy_(cur_in[z0:z1])
                with torch.cuda.device(dev1):
                    d1_slab.copy_(h_slab_0to1)
                    # Advance S^7 octonion ledger on GPU 1
                    z_oct = awen_alg.octonion_mul(gen_l, psi_i, xp=torch)
                    psi_i = awen_alg.octonion_mul(z_oct, gen_r_inv, xp=torch)
                    psi_i = psi_i / (torch.linalg.norm(psi_i, dim=-1, keepdim=True) + 1e-12)

                    # Embed co-moving S^3 slab into O and compute local Associative Rift field ||[Psi_rel, Probe, Omega_I]||^2
                    bg_t = torch.tensor(bg, dtype=torch.float32, device=dev1).view(1, 1, 1, 4)
                    bg_c = torch.tensor([bg[0], -bg[1], -bg[2], -bg[3]], dtype=torch.float32, device=dev1).view(1, 1, 1, 4)
                    rel_q = awen_alg.hamilton(bg_c, d1_slab, xp=torch).reshape(-1, 4)
                    o_real = torch.zeros((n_slab, 8), dtype=torch.float32, device=dev1)
                    o_real[:, :4] = rel_q
                    # Core weight suppresses vacuum noise so rift feedback activates strictly on colliding matter
                    w_core = torch.clamp(1.0 - rel_q[:, 0] - 0.05, min=0.0)
                    assoc_vec = awen_alg.associator(o_real, probe, psi_i, xp=torch)
                    rift_sq = (assoc_vec * assoc_vec).sum(dim=-1)
                    # Weighted core rift for telemetry & spatial feedback
                    core_mask = (w_core > 0.15)
                    if core_mask.any():
                        qqo_c = float(torch.sqrt(rift_sq[core_mask]).mean().item())
                        if qqo_c > peak_qqo_core:
                            peak_qqo_core = qqo_c
                    rift_field = (rift_sq * (w_core * w_core)).reshape(n_slab_z, side, side)
                    h_rift_1to0.copy_(rift_field)
                with torch.cuda.device(dev0):
                    d0_rift.copy_(h_rift_1to0)

            with torch.cuda.device(dev0):
                kernels["collider_closed_loop_step_kernel"](
                    grid=(blocks, 1, 1), block=(threads, 1, 1),
                    args=(
                        cur_in, cur_out, d0_rift,
                        side, side, side, int(z0), int(z1),
                        0.30, 250.0, float(kr), float(LOST_2_THRUST),
                        float(z_mid), 4.0, 6.0,
                        b_rot[0], b_rot[1], b_rot[2], b_rot[3],
                        a_rot[0], a_rot[1], a_rot[2], a_rot[3],
                        f_rot[0], f_rot[1], float(ETA_ZERO),
                    ),
                )
            cur_in, cur_out = cur_out, cur_in
            bg = advance_vacuum(bg, b_rot, a_rot, f_rot, ETA_ZERO)

            if st % 40 == 0 or st == steps:
                m = eval_col_diag()
                guard.check(step=st, step_ms=2.0, extra_metrics={"exp": "1C", "kr": kr})
                if m["t_zz_slab"] > peak_tzz:
                    peak_tzz = m["t_zz_slab"]
                    peak_step = st
                    peak_diag = m
                if m["phi_slab"] > peak_phi:
                    peak_phi = m["phi_slab"]

        hw = _hw_stats(guard, hist_start)
        del cur_in, cur_out, psi_a, psi_b, d0_rift, red_buf, psi_i, probe, gen_l, gen_r_inv, d1_slab
        del h_slab_0to1, h_rift_1to0
        _cleanup_all()
        guard.cooldown_until({"4070": 60.0, "2080": 58.0}, min_pause_s=3.0, max_wait_s=40.0)

        row = {
            "mode": "Open-Loop (Paper V)" if kr == 0.0 else f"Closed-Loop kr={kr:.0f}",
            "kappa_rift": kr,
            "peak_step": peak_step,
            "peak_t_zz_slab": round(peak_tzz, 3),
            "peak_phi_slab": round(peak_phi, 3),
            "b_pos_at_peak": round(peak_diag["b_pos"], 5),
            "b_neg_at_peak": round(peak_diag["b_neg"], 5),
            "voidance_S_perp_at_peak": peak_diag["voidance_S_perp"],
            "peak_qqo_core": round(peak_qqo_core, 5),
            "max_norm_err": peak_diag["max_norm_err"],
            "hardware": hw,
        }
        rows.append(row)
        print(
            f"  [1C {row['mode']:<21s}] peak@{peak_step:3d} | T_zz={row['peak_t_zz_slab']:+8.2f} | "
            f"Phi={row['peak_phi_slab']:7.2f} | B(+/-)=({row['b_pos_at_peak']:+.4f},{row['b_neg_at_peak']:+.4f}) | "
            f"|S_p|/S={row['voidance_S_perp_at_peak']:.2e} | QQO_core={row['peak_qqo_core']:.4f}"
        )

    return {"closed_loop_sweep": rows}


# ==============================================================================
# EXP 1D: Macro-Scale 8D float8 S^7 Scaling (256^3 & 512^3 = 1.074B Live Floats)
# ==============================================================================

def run_exp_1d_macro_s7(kernels, guard, dev0) -> Dict[str, Any]:
    print("\n=== EXP 1D — MONOLITHIC 8D S^7 OCTONION SCALING (256^3 & 512^3 = 1.074B LIVE FLOATS, DUAL-TRIAL) ===")
    b_rot, a_rot, f_rot = build_rhc_rotors(GOLDEN_ANGLE_DEG)
    oct_ang = 2.0 * math.pi * (awen_const.CHANNEL_PINEAL_HZ / (awen_const.ROTOR_RPM / 60.0)) * awen_const.BASE13_CLOCK_RATIO / 24.0
    threads = 256
    results = []

    for side, steps in ((256, 80), (512, 50)):
        N = side ** 3
        n_knots = (side // 64) ** 3
        vram_need_gib = (2 * N * 32) / (1024 ** 3) + 0.35
        blocks = (N + threads - 1) // threads

        for trial in (1, 2):
            guard.preflight_check(required_vram_gib_by_cuda={0: vram_need_gib})
            hist_start = len(guard.history)
            with torch.cuda.device(dev0):
                om_a = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
                om_b = torch.empty((side, side, side, 8), dtype=torch.float32, device=dev0)
                rb = torch.empty((RED_BLOCKS, 12), dtype=torch.float64, device=dev0)

                kernels["init_octonion_hopfion_kernel"](
                    grid=(blocks, 1, 1), block=(threads, 1, 1),
                    args=(om_a, side, side, side, 64, 14.0, 0.35),
                )
                torch.cuda.synchronize(dev0)
                bg = (1.0, 0.0, 0.0, 0.0)
                cur_in, cur_out = om_a, om_b

                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                elapsed_ms = 0.0
                ev0.record()
                for st in range(1, steps + 1):
                    kernels["octonion_backreactive_step_kernel"](
                        grid=(blocks, 1, 1), block=(threads, 1, 1),
                        args=(
                            cur_in, cur_out, side, side, side,
                            0.50, 250.0, 2500.0,
                            b_rot[0], b_rot[1], b_rot[2], b_rot[3],
                            a_rot[0], a_rot[1], a_rot[2], a_rot[3],
                            f_rot[0], f_rot[1], float(ETA_HOLD), float(oct_ang),
                        ),
                    )
                    cur_in, cur_out = cur_out, cur_in
                    bg = advance_vacuum(bg, b_rot, a_rot, f_rot, ETA_HOLD)
                    if st % 10 == 0 or st == steps:
                        ev1.record()
                        torch.cuda.synchronize(dev0)
                        elapsed_ms += ev0.elapsed_time(ev1)
                        guard.check(step=st, step_ms=50.0, extra_metrics={"exp": "1D", "side": side, "trial": trial}, force=True)
                        _thermal_pace(guard, soft_c=68.0, cool_to_c=60.0)
                        if st < steps:
                            ev0.record()
                step_ms = elapsed_ms / steps
                guard.check(step=steps, step_ms=step_ms, force=True)

                m_end = eval_oct_diag(kernels["octonion_diagnostics_gridstride_kernel"], cur_in, rb, side, 64, bg, dev0)
                del cur_in, cur_out, om_a, om_b, rb
            _cleanup_all()

            hw = _hw_stats(guard, hist_start)
            b_oct_s = (N * steps) / (elapsed_ms * 1e6)
            eff_m_j = round((b_oct_s * 1000.0) / max(hw.get("gpu0_avg_w", 1.0), 1.0), 2)
            row = {
                "side": side,
                "trial": trial,
                "nodes_8d": N,
                "scalar_dof_fp32": N * 8,
                "n_knots": n_knots,
                "steps": steps,
                "step_ms": round(step_ms, 3),
                "b_oct_node_steps_s": round(b_oct_s, 3),
                "gpu_eff_M_8d_per_J": eff_m_j,
                "final": m_end,
                "hardware": hw,
            }
            results.append(row)
            print(
                f"  [1D {side}^3 8D Trial {trial}] {N:>11,d} oct-nodes ({N*8/1e9:.3f}B FP32) | "
                f"{row['step_ms']:.2f} ms/st ({row['b_oct_node_steps_s']:.2f} B 8D/s) | "
                f"B/knot={m_end['b_per_knot']:+.5f} | A^2/knot={m_end['a2_per_knot']:.4f} | "
                f"Mouf={m_end['max_moufang_err']:.2e} | S7Err={m_end['max_norm_err_s7']:.2e} | "
                f"4070 {hw.get('gpu0_max_c',0):.0f}C/{hw.get('gpu0_max_w',0):.0f}W"
            )
            guard.cooldown_until({"4070": 62.0}, min_pause_s=4.0, max_wait_s=40.0)

    return {"macro_s7_trials": results}


def main() -> int:
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    print("=" * 94)
    print("AWEN GRID — PAPER VII BLOCK 1: BACK-REACTIVE S^3 <-> S^7 OCTONIONIC FIELD SUITE")
    print(f"  GPU 0: {torch.cuda.get_device_name(dev0)} | GPU 1: {torch.cuda.get_device_name(dev1)}")
    print("Safety Caps: 4070 <= 75 C | 2080S <= 78 C | 5800X3D <= 82 C | RM750 <= 600 W | TDR <= 1200 ms")
    print("=" * 94)

    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        cpu_temp_limit_c=82.0,
        total_power_limit_w=600.0,
        min_poll_interval_s=0.35,
    )
    out_path = LOG_DIR / "paper7_block1_octonion_results.json"
    summary: Dict[str, Any] = {"status": "RUNNING"}
    t0 = time.perf_counter()

    try:
        with QTESafetyGuard("paper7_block1_octonion", config=cfg) as guard:
            kernels = compile_kernels(dev0)
            summary["exp_1a_gate0"] = run_exp_1a(kernels, guard, dev0)
            summary["exp_1b_derrick_breather"] = run_exp_1b(kernels, guard, dev0)
            summary["exp_1c_closed_loop_collider"] = run_exp_1c_closed_loop(kernels, guard, dev0, dev1)
            summary["exp_1d_macro_s7"] = run_exp_1d_macro_s7(kernels, guard, dev0)
            summary["status"] = "PASS"
            summary["total_wall_s"] = round(time.perf_counter() - t0, 2)
            summary["overall_hw_peaks"] = _hw_stats(guard, 0)
            summary["telemetry_json"] = str(guard.json_path)
    except SafetyTripError as e:
        summary["status"] = "SAFETY_TRIPPED"
        summary["trip_reason"] = e.reason
        summary["telemetry_json"] = e.log_path
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[HALTED SAFELY BY WATCHDOG] {e.reason}")
        return 1

    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ov = summary["overall_hw_peaks"]
    print("\n" + "=" * 94)
    print(
        f"BLOCK 1 COMPLETE ({summary['total_wall_s']:.1f}s) | "
        f"4070 Peak: {ov.get('gpu0_max_c',0):.1f}C / {ov.get('gpu0_max_w',0):.1f}W | "
        f"2080S Peak: {ov.get('gpu1_max_c',0):.1f}C / {ov.get('gpu1_max_w',0):.1f}W | "
        f"RM750 Peak: {ov.get('sys_max_w',0):.1f}W / 600W"
    )
    print(f"Results JSON : {out_path}")
    print("=" * 94)
    return 0


if __name__ == "__main__":
    sys.exit(main())
