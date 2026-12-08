"""
rhc_qte_paper7_lensing_flip.py
==============================
Awen Grid — Paper VII Block 2 (60-Second Loop-Closer):
Smooth-Core vs. Steep-Core Relativistic Wave Lensing Crossover on 512^3 (134.2M nodes).

Directly tests the Paper VI physical diagnosis:
  - Steep Hopfion impedance cliff (R*=52, kappa_H=64,000, n_max=3.01, delta ~ 6 vox):
    produces outward Fresnel barrier deflection (dTheta < 0).
  - Smooth adiabatic Hopfion (R*=96, skin depth delta >> lambda=8, moderate n_max ~ 1.25-1.8):
    tests whether smoothing the topological gradient transitions scattering into
    genuine positive inward acoustic-metric gravitational lensing (dTheta > 0),
    benchmarked directly against a pure smooth Gaussian Gordon-metric control.

Supervised by QTESafetyGuard (4070 <= 75 C, RM750 <= 600 W, TDR <= 1200 ms).

License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from qte_safety_guard import QTESafetyGuard, SafetyConfig, SafetyTripError

P6_512_CU = _SCRIPT_DIR / "qte_paper6_512_kernel.cu"
LOG_DIR = _SCRIPT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Extra 1-function NVRTC kernel for pure Gaussian Gordon-metric control (no background Psi twist)
GORDON_CTRL_CU = r"""
extern "C" __global__ void wave_pure_gordon_step_kernel(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    float* __restrict__ psi_next,
    int D, int H, int W,
    double d_c0_sq,
    double d_dn2,      // n_eff^2(r) = 1 + dn2 * exp(-r^2 / (2 * r_g^2))
    double d_rg
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    size_t wh = (size_t)W * (size_t)H;
    int z = (int)(idx / wh);
    size_t rem = idx - (size_t)z * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
    int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

    float lx = (float)x - 0.5f * (float)(W - 1);
    float ly = (float)y - 0.5f * (float)(H - 1);
    float lz = (float)z - 0.5f * (float)(D - 1);
    float r2 = lx * lx + ly * ly + lz * lz;
    float rg = (float)d_rg;
    float n2 = 1.0f + (float)d_dn2 * expf(-0.5f * r2 / (rg * rg));
    float c_eff_sq = (float)d_c0_sq / n2;

    const float4* g_curr = reinterpret_cast<const float4*>(psi_curr);
    const float4* g_prev = reinterpret_cast<const float4*>(psi_prev);
    float4 c  = g_curr[idx];
    float4 p  = g_prev[idx];
    float4 xf = g_curr[(size_t)z * wh + (size_t)y * W + xp];
    float4 xn = g_curr[(size_t)z * wh + (size_t)y * W + xm];
    float4 yf = g_curr[(size_t)z * wh + (size_t)yp * W + x];
    float4 yn = g_curr[(size_t)z * wh + (size_t)ym * W + x];
    float4 zf = g_curr[(size_t)zp * wh + (size_t)y * W + x];
    float4 zn = g_curr[(size_t)zm * wh + (size_t)y * W + x];

    float nw = 2.0f * c.x - p.x + c_eff_sq * (xf.x + xn.x + yf.x + yn.x + zf.x + zn.x - 6.0f * c.x);
    float nx = 2.0f * c.y - p.y + c_eff_sq * (xf.y + xn.y + yf.y + yn.y + zf.y + zn.y - 6.0f * c.y);
    float ny = 2.0f * c.z - p.z + c_eff_sq * (xf.z + xn.z + yf.z + yn.z + zf.z + zn.z - 6.0f * c.z);
    float nz = 2.0f * c.w - p.w + c_eff_sq * (xf.w + xn.w + yf.w + yn.w + zf.w + zn.w - 6.0f * c.w);

    float inv_n = rsqrtf(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12f);
    reinterpret_cast<float4*>(psi_next)[idx] = make_float4(nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n);
}
"""


def _cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _measure_packet(tot_win: np.ndarray, bg_win: np.ndarray, win_x, win_y, x_min: int) -> Dict[str, float]:
    bw, bx, by, bz = bg_win[..., 0], bg_win[..., 1], bg_win[..., 2], bg_win[..., 3]
    tw, tx, ty, tz = tot_win[..., 0], tot_win[..., 1], tot_win[..., 2], tot_win[..., 3]
    ri = bw * tx - bx * tw - by * tz + bz * ty
    rj = bw * ty + bx * tz - by * tw - bz * tx
    rk = bw * tz - bx * ty + by * tx - bz * tw
    e_pkt = (ri * ri + rj * rj + rk * rk).astype(np.float64)

    x_rel = max(0, x_min - win_x[0])
    sub = e_pkt[:, :, x_rel:]
    w_sum = float(sub.sum())
    if w_sum <= 1e-18:
        return {"x_cm": 0.0, "y_cm": 0.0, "pkt_energy": 0.0}
    xs = np.arange(win_x[0] + x_rel, win_x[1], dtype=np.float64)
    ys = np.arange(win_y[0], win_y[1], dtype=np.float64)
    sub_yx = sub.sum(axis=0)
    return {
        "x_cm": float((sub_yx.sum(axis=0) * xs).sum() / w_sum),
        "y_cm": float((sub_yx.sum(axis=1) * ys).sum() / w_sum),
        "pkt_energy": w_sum,
    }


def _mid_energy(tot_m: np.ndarray, bg_m: np.ndarray) -> np.ndarray:
    bw, bx, by, bz = bg_m[..., 0], bg_m[..., 1], bg_m[..., 2], bg_m[..., 3]
    tw, tx, ty, tz = tot_m[..., 0], tot_m[..., 1], tot_m[..., 2], tot_m[..., 3]
    ri = bw * tx - bx * tw - by * tz + bz * ty
    rj = bw * ty + bx * tz - by * tw - bz * tx
    rk = bw * tz - bx * ty + by * tx - bz * tw
    return (ri * ri + rj * rj + rk * rk).astype(np.float32)


def main() -> int:
    dev = torch.device("cuda:0")
    side = 512
    N = side ** 3
    threads = 256
    blocks = (N + threads - 1) // threads
    c0 = 0.45
    c0_sq = c0 * c0
    amp = 0.03
    sig_x = 12.0
    sig_perp = 10.0
    kx = 2.0 * math.pi / 8.0  # lambda = 8 voxels for clean adiabatic regime (delta >> lambda)
    x0 = 116.0
    z0 = 256.0
    steps = 520  # Travels ~234 voxels -> x_cm ~ 350 (94 voxels downstream of lens at x=256)
    win_x = (240, 470)
    win_y = (160, 400)
    win_z = (192, 320)
    x_down = 290

    print("=" * 92)
    print("AWEN GRID — PAPER VII BLOCK 2: 512^3 SMOOTH-CORE vs STEEP-CORE LENSING CROSSOVER CHECK")
    print("Safety Caps: 4070 <= 75 C | 2080S <= 78 C | RM750 <= 600 W | TDR <= 1200 ms")
    print("=" * 92)

    cfg = SafetyConfig(
        gpu_temp_limits_c={"4070": 75.0, "2080": 78.0},
        cpu_temp_limit_c=82.0,
        total_power_limit_w=600.0,
        min_poll_interval_s=0.35,
    )
    out_path = LOG_DIR / "paper7_block2_lensing_flip_results.json"
    t0 = time.perf_counter()

    with QTESafetyGuard("paper7_block2_lensing_flip", config=cfg) as guard:
        p6_src = P6_512_CU.read_text(encoding="utf-8")
        with torch.cuda.device(dev):
            k_init = torch.cuda._compile_kernel(p6_src, "init_acoustic_lens_kernel")
            k_step = torch.cuda._compile_kernel(p6_src, "wave_acoustic_metric_step_kernel")
            k_neff = torch.cuda._compile_kernel(p6_src, "extract_midplane_neff_kernel")
            k_gord = torch.cuda._compile_kernel(GORDON_CTRL_CU, "wave_pure_gordon_step_kernel")

        def run_sim(lens_mode: int, r_core: float, kappa_h: float, amp_in: float, b_imp: float,
                    tag: str, pure_gordon: Tuple[float, float] | None = None):
            guard.preflight_check(required_vram_gib_by_cuda={0: 6.35})
            with torch.cuda.device(dev):
                p_prev = torch.empty((side, side, side, 4), dtype=torch.float32, device=dev)
                p_curr = torch.empty((side, side, side, 4), dtype=torch.float32, device=dev)
                p_next = torch.empty((side, side, side, 4), dtype=torch.float32, device=dev)
                k_init(
                    grid=(blocks, 1, 1), block=(threads, 1, 1),
                    args=(
                        p_prev, p_curr, side, side, side,
                        int(lens_mode), float(r_core), 0.0,
                        float(amp_in), float(x0), float(256.0 + b_imp), float(z0),
                        float(sig_x), float(sig_perp), float(kx), float(c0),
                    ),
                )
                torch.cuda.synchronize(dev)

                n_max = 1.0
                if amp_in == 0.0 and lens_mode > 0:
                    ng = torch.empty((side, side), dtype=torch.float32, device=dev)
                    k_neff(
                        grid=((side * side + 255) // 256, 1, 1), block=(256, 1, 1),
                        args=(p_curr, ng, side, side, side, int(side // 2), float(kappa_h)),
                    )
                    torch.cuda.synchronize(dev)
                    n_max = float(ng.max().item())
                    del ng
                elif pure_gordon is not None:
                    n_max = math.sqrt(1.0 + pure_gordon[0])

                for st in range(1, steps + 1):
                    if pure_gordon is not None:
                        k_gord(
                            grid=(blocks, 1, 1), block=(threads, 1, 1),
                            args=(p_prev, p_curr, p_next, side, side, side, float(c0_sq), float(pure_gordon[0]), float(pure_gordon[1])),
                        )
                    else:
                        k_step(
                            grid=(blocks, 1, 1), block=(threads, 1, 1),
                            args=(p_prev, p_curr, p_next, side, side, side, float(c0_sq), float(kappa_h)),
                        )
                    p_prev, p_curr, p_next = p_curr, p_next, p_prev
                    if st % 25 == 0 or st == steps:
                        torch.cuda.synchronize(dev)
                        guard.check(step=st, step_ms=18.0, extra_metrics={"tag": tag})

                win = p_curr[win_z[0]:win_z[1], win_y[0]:win_y[1], win_x[0]:win_x[1], :].detach().cpu().numpy().copy()
                mid = p_curr[side // 2, :, :, :].detach().cpu().numpy().copy()
                del p_prev, p_curr, p_next
            _cleanup()
            guard.cooldown_until({"4070": 62.0}, min_pause_s=3.0, max_wait_s=35.0)
            return win, mid, n_max

        vac_bg = np.zeros((win_z[1] - win_z[0], win_y[1] - win_y[0], win_x[1] - win_x[0], 4), dtype=np.float32)
        vac_bg[..., 0] = 1.0
        vac_mid_bg = np.zeros((side, side, 4), dtype=np.float32)
        vac_mid_bg[..., 0] = 1.0

        # 0. Flat Vacuum Control at b=44
        vac_win, vac_mid, _ = run_sim(0, 96.0, 0.0, amp, 44.0, "vac_b44")
        ctrl = _measure_packet(vac_win, vac_bg, win_x, win_y, x_down)
        print(f"  [Control] Flat Vacuum (b=44, lam=8): x_cm={ctrl['x_cm']:.3f}, y_cm={ctrl['y_cm']:.3f}")

        # 1. Pure Smooth Gaussian Gordon Metric Control (dn2=0.80 -> n_max=1.342, rg=48, b=44)
        #    Tests pure refractive index attraction with ZERO background S^3 topological curvature
        gord_win, gord_mid, n_gord = run_sim(0, 96.0, 0.0, amp, 44.0, "pure_gordon_b44", pure_gordon=(0.80, 48.0))
        m_gord = _measure_packet(gord_win, vac_bg, win_x, win_y, x_down)

        # 2. Smooth Adiabatic Hopfion (R*=96, kappa_H=150,000, b=44 -> gentle n_max ~ 1.3-1.6)
        h_sm_bg, h_sm_bg_mid, n_sm1 = run_sim(1, 96.0, 150000.0, 0.0, 44.0, "smooth_hopf_bg1")
        h_sm_w1, h_sm_m1, _ = run_sim(1, 96.0, 150000.0, amp, 44.0, "smooth_hopf_k150k_b44")
        m_sm1 = _measure_packet(h_sm_w1, h_sm_bg, win_x, win_y, x_down)

        # 3. Stronger Smooth Adiabatic Hopfion (R*=96, kappa_H=600,000, b=44 -> stronger smooth well)
        h_sm_bg2, h_sm_bg_mid2, n_sm2 = run_sim(1, 96.0, 600000.0, 0.0, 44.0, "smooth_hopf_bg2")
        h_sm_w2, h_sm_m2, _ = run_sim(1, 96.0, 600000.0, amp, 44.0, "smooth_hopf_k600k_b44")
        m_sm2 = _measure_packet(h_sm_w2, h_sm_bg2, win_x, win_y, x_down)

        # 4. Pure Smooth Hopfion with kappa_H = 0 (ZERO refractive index n_eff==1, PURE S^3 geometric potential!)
        h_k0_bg, h_k0_bg_mid, n_k0 = run_sim(1, 96.0, 0.0, 0.0, 44.0, "smooth_hopf_k0_bg")
        h_k0_w, h_k0_m, _ = run_sim(1, 96.0, 0.0, amp, 44.0, "smooth_hopf_k0_b44")
        m_k0 = _measure_packet(h_k0_w, h_k0_bg, win_x, win_y, x_down)

        def fmt_case(name: str, meas: Dict[str, float], n_max: float):
            shapiro = ctrl["x_cm"] - meas["x_cm"]
            dy_inward = ctrl["y_cm"] - meas["y_cm"]  # POSITIVE = bent INWARD toward lens (attractive lensing!)
            lever = max(meas["x_cm"] - 256.0, 1.0)
            theta_deg = math.degrees(math.atan2(dy_inward, lever))
            regime = "INWARD_LENSING (+)" if theta_deg > 0.1 else ("OUTWARD_SCATTER (-)" if theta_deg < -0.1 else "NEUTRAL")
            row = {
                "case": name,
                "n_max": round(n_max, 4),
                "x_cm": round(meas["x_cm"], 3),
                "y_cm": round(meas["y_cm"], 3),
                "shapiro_lag_vox": round(shapiro, 4),
                "dy_inward_vox": round(dy_inward, 4),
                "deflection_deg": round(theta_deg, 4),
                "regime": regime,
            }
            print(
                f"  [{name:<34s}] n_max={row['n_max']:.3f} | Shapiro={row['shapiro_lag_vox']:+.3f} vox | "
                f"Inward dy={row['dy_inward_vox']:+.3f} vox -> dTheta={row['deflection_deg']:+.3f} deg  [{regime}]"
            )
            return row

        cases = [
            fmt_case("Pure Gordon Metric (n=1.34, rg=48)", m_gord, n_gord),
            fmt_case("Smooth Hopfion (R=96, kH=0, n=1.0)", m_k0, n_k0),
            fmt_case("Smooth Hopfion (R=96, kH=150k)", m_sm1, n_sm1),
            fmt_case("Smooth Hopfion (R=96, kH=600k)", m_sm2, n_sm2),
        ]

        # Save midplane slices for Paper VII Figure
        npz_path = LOG_DIR / "paper7_block2_lensing_flip_slices.npz"
        np.savez_compressed(
            npz_path,
            vac_e=_mid_energy(vac_mid, vac_mid_bg),
            gordon_e=_mid_energy(gord_mid, vac_mid_bg),
            hopf_k0_e=_mid_energy(h_k0_m, h_k0_bg_mid),
            hopf_k150k_e=_mid_energy(h_sm_m1, h_sm_bg_mid),
            hopf_k600k_e=_mid_energy(h_sm_m2, h_sm_bg_mid),
        )

        payload = {
            "status": "PASS",
            "control_vac_b44": {k: round(v, 4) for k, v in ctrl.items()},
            "cases": cases,
            "slices_npz": str(npz_path),
            "wall_s": round(time.perf_counter() - t0, 2),
            "telemetry_json": str(guard.json_path),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nBLOCK 2 COMPLETE ({payload['wall_s']:.1f}s) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
