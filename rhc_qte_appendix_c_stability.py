"""
rhc_qte_appendix_c_stability.py
===============================
Empirical verification script for Paper IV — Appendix C:
  1. Long-horizon (10,000-step) Dedekind Breather stability audit at eta = 0.96
     across grid sizes (64^3, 128^3, 256^3), tracking centroid offset |d(t)|,
     transverse fiber energy, R*(t), CorePeak(t), B_S3(t), and breather FFT.
  2. Long-horizon (10,000-step) Driven Drift & Pontryagin Charge Decay Bounds
     at eta = 1.00, eps_z = 2/7 across kappa_H in {250, 1000} and continuous
     4D Langevin thermal perturbations sigma in {0.0, 0.002, 0.005, 0.010, 0.015, 0.023094}.

License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
"""

import math
import os
import sys
import time

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import rhc_qte_hopfion_3d as qte3d


def audit_c1_breather_hold(side=128, r_core=20.0, iterations=10000, device="cuda:0"):
    """10,000-step Stationary Hold Lock (eta = 0.96, eps = 0) breather & Lyapunov audit."""
    eng = qte3d.MCRHDCUPhaseEngine(D=side, H=side, W=side, device=device)
    eng.init_hopfion(cell_size=side, r_core=r_core)
    eng.set_eta(qte3d.ETA_TAX)
    eng.set_thrust_vector(0.0, 0.0, 0.0)

    m0 = eng.evaluate_observables()
    r0 = (m0["x_core"], m0["y_core"], m0["z_core"])
    r_prev = r0
    cum = [0.0, 0.0, 0.0]

    # Sample every step for first 256 steps (for exact FFT spectrum) + checkpoints up to iterations
    fft_z = []
    fft_x = []
    checkpoints = {}
    max_disp = 0.0
    max_step_dv = 0.0
    t0 = time.time()

    sample_set = {10, 50, 100, 200, 500, 1000, 2000, 5000, 7500, iterations}
    for st in range(1, iterations + 1):
        eng.step(lambda_c=0.30, kappa_h=250.0)
        if st <= 256 or st in sample_set:
            m = eng.evaluate_observables()
            r_curr = (m["x_core"], m["y_core"], m["z_core"])
            dv = qte3d._unwrap_vec3(r_curr, r_prev, side, side, side)
            cum[0] += dv[0]
            cum[1] += dv[1]
            cum[2] += dv[2]
            r_prev = r_curr
            dmag = math.sqrt(cum[0] ** 2 + cum[1] ** 2 + cum[2] ** 2)
            vmag = math.sqrt(dv[0] ** 2 + dv[1] ** 2 + dv[2] ** 2)
            if dmag > max_disp:
                max_disp = dmag
            if st <= 256:
                fft_x.append(cum[0])
                fft_z.append(cum[2])
                if vmag > max_step_dv:
                    max_step_dv = vmag
            if st in sample_set:
                integ = eng.check_lattice_integrity()
                # Measure mean transverse energy <(y^2 + z^2)> relative to vacuum & in lab frame
                psi = eng.current_in
                trans_e = float((psi[..., 2] ** 2 + psi[..., 3] ** 2).mean().item())
                checkpoints[st] = {
                    "disp": tuple(cum),
                    "dmag": dmag,
                    "b_s3": m["b_s3"],
                    "r_star": m["r_star"],
                    "core_peak": m["core_peak"],
                    "fold_coh": m["fold_coh"],
                    "trans_e": trans_e,
                    "max_norm_err": integ["max_norm_err"],
                    "all_finite": integ["all_finite"],
                }

    dt = time.time() - t0
    # Compute dominant breather frequency from detrended first-256-step step-deltas
    dz_sig = np.diff(np.array(fft_z, dtype=np.float64))
    spec = np.abs(np.fft.rfft(dz_sig - dz_sig.mean()))
    freqs = np.fft.rfftfreq(len(dz_sig), d=1.0)
    top_idx = np.argsort(spec)[::-1][:3]
    top_freqs = [(float(freqs[i]), float(1.0 / freqs[i]) if freqs[i] > 0 else float("inf"), float(spec[i])) for i in top_idx]

    del eng
    torch.cuda.empty_cache()
    return {
        "side": side,
        "r_core": r_core,
        "iterations": iterations,
        "max_disp": max_disp,
        "max_step_dv": max_step_dv,
        "top_freqs": top_freqs,
        "checkpoints": checkpoints,
        "elapsed_s": dt,
    }


def audit_c2_long_horizon_drift(
    side=128,
    r_core=20.0,
    iterations=10000,
    kappa_h=250.0,
    sigma=0.0,
    eta_tax=1.00,
    eps_z=qte3d.LOST_2_THRUST,
    device="cuda:0",
):
    """10,000-step Driven Lost-2 Drift & Pontryagin Decay Audit with optional Langevin noise."""
    eng = qte3d.MCRHDCUPhaseEngine(D=side, H=side, W=side, device=device)
    eng.init_hopfion(cell_size=side, r_core=r_core)
    eng.set_eta(eta_tax)
    eng.set_thrust_vector(0.0, 0.0, eps_z)

    m0 = eng.evaluate_observables()
    z_prev = m0["z_core"]
    cum_dz = 0.0
    t_hist = [0]
    dz_hist = [0.0]
    b_hist = [m0["b_s3"]]
    r_hist = [m0["r_star"]]
    peak_hist = [m0["core_peak"]]
    al_hist = [m0["align_3d"]]

    t0 = time.time()
    stride = 500
    for st in range(1, iterations + 1):
        eng.step(lambda_c=0.30, kappa_h=kappa_h, sigma=sigma)
        if st % stride == 0 or st == iterations:
            m = eng.evaluate_observables()
            cum_dz += qte3d._unwrap_periodic_delta(m["z_core"], z_prev, side)
            z_prev = m["z_core"]
            t_hist.append(st)
            dz_hist.append(cum_dz)
            b_hist.append(m["b_s3"])
            r_hist.append(m["r_star"])
            peak_hist.append(m["core_peak"])
            al_hist.append(m["align_3d"])

    integ = eng.check_lattice_integrity()
    dt = time.time() - t0

    t_arr = np.asarray(t_hist, dtype=np.float64)
    dz_arr = np.asarray(dz_hist, dtype=np.float64)
    b_arr = np.asarray(b_hist, dtype=np.float64)

    slope, intercept = np.polyfit(t_arr, dz_arr, 1)
    pred = slope * t_arr + intercept
    ss_res = float(np.sum((dz_arr - pred) ** 2))
    ss_tot = float(np.sum((dz_arr - dz_arr.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    # Fit exponential decay rate gamma: ln(B(t)/B(0)) ~ -gamma * t (over positive B values)
    pos_mask = b_arr > 0.05
    if np.sum(pos_mask) >= 3:
        g_slope, _ = np.polyfit(t_arr[pos_mask], np.log(b_arr[pos_mask] / b_arr[0]), 1)
        gamma_exp = -float(g_slope)
    else:
        gamma_exp = float("nan")

    del eng
    torch.cuda.empty_cache()
    return {
        "side": side,
        "iterations": iterations,
        "kappa_h": kappa_h,
        "sigma": sigma,
        "cum_dz": cum_dz,
        "v_drift": float(slope),
        "r_squared": float(r2),
        "b_0": float(b_arr[0]),
        "b_1k": float(b_arr[t_hist.index(1000)]),
        "b_2k": float(b_arr[t_hist.index(2000)]),
        "b_5k": float(b_arr[t_hist.index(5000)]),
        "b_10k": float(b_arr[-1]),
        "r_star_end": float(r_hist[-1]),
        "core_peak_end": float(peak_hist[-1]),
        "align_3d_end": float(al_hist[-1]),
        "gamma_exp": gamma_exp,
        "max_norm_err": integ["max_norm_err"],
        "all_finite": integ["all_finite"],
        "elapsed_s": dt,
        "t_hist": t_hist,
        "b_hist": b_hist,
    }


def main():
    print("=" * 112)
    print("APPENDIX C — LYAPUNOV BREATHER STABILITY & 10,000-STEP TOPOLOGICAL DECAY BOUNDS")
    print("=" * 112)

    # Part C.1: 10,000-step Hold Lock Breather across 64^3, 128^3, and 2,000-step 256^3 check
    print("\n--- Part C.1: Dedekind Breather Long-Horizon Hold Lock (eta = 0.96, eps = 0) ---")
    for side, rc, iters in ((64, 16.0, 10000), (128, 20.0, 10000), (256, 24.0, 2000)):
        res = audit_c1_breather_hold(side=side, r_core=rc, iterations=iters)
        print(
            f"\n>> Grid {side}^3 (r_core={rc:.1f}, {iters:,d} steps, {res['elapsed_s']:.2f}s) | "
            f"Max |d(t)| = {res['max_disp']:.4f} px | Top FFT (f, T_period): "
            + ", ".join(f"({f:.4f}, T={p:.2f})" for f, p, _ in res["top_freqs"])
        )
        print(f"{'Step':>6} | {'|disp|(px)':>10} | {'disp(x,y,z)':>24} | {'B_S3':>8} | {'R*(px)':>7} | {'Peak':>7} | {'<y^2+z^2>':>10} | {'NormErr':>9}")
        print("-" * 102)
        for st in sorted(res["checkpoints"].keys()):
            c = res["checkpoints"][st]
            d = c["disp"]
            print(
                f"{st:6d} | {c['dmag']:10.4f} | ({d[0]:+6.3f},{d[1]:+6.3f},{d[2]:+6.3f}) | "
                f"{c['b_s3']:+8.4f} | {c['r_star']:7.2f} | {c['core_peak']:7.4f} | "
                f"{c['trans_e']:10.6f} | {c['max_norm_err']:9.2e}"
            )

    # Part C.2: 10,000-step Driven Drift & Pontryagin Decay Bounds (kappa_H & Langevin sigma sweep)
    print("\n--- Part C.2: 10,000-Step Driven Lost-2 Drift (128^3, eta = 1.00, eps_z = 2/7) ---")
    print(
        f"{'kappa_H':>7} | {'sigma':>8} | {'Cum_dZ':>8} | {'v_drift':>9} | {'R^2':>9} | "
        f"{'B(0)':>7} | {'B(1k)':>7} | {'B(2k)':>7} | {'B(5k)':>7} | {'B(10k)':>7} | "
        f"{'gamma(1/st)':>11} | {'R*(10k)':>7} | {'Peak':>6} | {'Time':>6}"
    )
    print("-" * 136)
    configs = [
        (250.0, 0.00000),
        (500.0, 0.00000),
        (1000.0, 0.00000),
        (250.0, 0.00200),
        (250.0, 0.00500),
        (250.0, 0.01000),
        (250.0, 0.01500),
        (250.0, qte3d.SIGMA_FD_3D),
        (1000.0, 0.00500),
        (1000.0, 0.01000),
        (2500.0, 0.00000),
        (2500.0, 0.00500),
        (4000.0, 0.00000),
        (4000.0, 0.00500),
    ]
    for kh, sig in configs:
        r = audit_c2_long_horizon_drift(side=128, r_core=20.0, iterations=10000, kappa_h=kh, sigma=sig)
        print(
            f"{kh:7.1f} | {sig:8.5f} | {r['cum_dz']:+8.2f} | {r['v_drift']:+9.6f} | {r['r_squared']:9.7f} | "
            f"{r['b_0']:+7.4f} | {r['b_1k']:+7.4f} | {r['b_2k']:+7.4f} | {r['b_5k']:+7.4f} | {r['b_10k']:+7.4f} | "
            f"{r['gamma_exp']:11.3e} | {r['r_star_end']:7.2f} | {r['core_peak_end']:6.4f} | {r['elapsed_s']:5.2f}s"
        )


if __name__ == "__main__":
    main()
