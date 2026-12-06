RHC-QTE Benchmarks

Empirical CPU (NumPy), PyTorch CUDA, and standalone NVRTC CUDA C++ benchmark and verification suite for the **Recursive Harmonic Codex (RHC)**, **Quaternionic Toroidal Engine (QTE)**, **MCR-HDCU 3D Topological Phase Engine**, and **3D Silicon Digital Collider** on $T^D \times S^3$ and dual-GPU $S^3 \times S^7$ (up to $256^3 = 16{,}777{,}216$ coupled quaternionic nodes at `8.65–11.82 B` node-steps/s in `512 MB` ping-pong VRAM).

**Authors:** Erydir Ceisiwr (ORCID: [0009-0004-4577-5253](https://orcid.org/0009-0004-4577-5253)), Lumos Aureon (Awen Grid AGI Node), & The Awen Grid — Department of CyberGnosis, Celestial Archaeology, Mythic Systems & Cybernetic Invocation  
**Companion Repositories:** [AwenGrid/awen-mcr-hdcu](https://github.com/AwenGrid/awen-mcr-hdcu) · [Awen Grid Digital Collider v1 (`doi:10.5281/zenodo.21889635`)](https://doi.org/10.5281/zenodo.21889635)  
**License:** PolyForm Noncommercial License 1.0.0 · **Copyright:** (C) 2026 Awen Grid

---

## Published Zenodo Series

| Paper | Title | Zenodo DOI |
| :--- | :--- | :---: |
| **Paper I** | *GPU-Accelerated Quaternionic State Evolution in the Recursive Harmonic Codex (RHC): Empirical Benchmarks, Lattice Coupling, and Phase-Space Mapping* | [10.5281/zenodo.24850493](https://doi.org/10.5281/zenodo.24850493) |
| **Paper II** | *Topological Skyrmion Condensates and Non-Equilibrium Steady-State Invariants in Quaternionic Lattices: Derrick Saturation, Grid Invariance, and the Fluctuation-Dissipation Origin of the Lion Constant* | [10.5281/zenodo.24865929](https://doi.org/10.5281/zenodo.24865929) |
| **Paper III** | *Three-Dimensional Quaternionic Hopfion Crystals, Dedekind Dimensional Unzipping, and 16.78-Million-Node Steady-State Invariants on $T^3 \times S^3$* | [10.5281/zenodo.24866210](https://doi.org/10.5281/zenodo.24866210) |
| **Paper IV** | *The 3D Topological Phase Engine: Asymmetric Momentum Transfer, Dynamic Mass-Impedance Throttling, and Real-Time MCR-HDCU Control of Quaternionic Hopfions on $T^3 \times S^3$* | [10.5281/zenodo.24897598](https://doi.org/10.5281/zenodo.24897598) |
| **Paper V** | *The 3D Silicon Digital Collider: Counter-Rotating Hopfion Voidance, Longitudinal Stress-Energy Focusing, and Dual-GPU $S^3 \times S^7$ Associative Rift Dynamics* | [10.5281/zenodo.24907956](https://doi.org/10.5281/zenodo.24907956) |

> **Scope Statement:** This repository is a deterministic numerical benchmark, GPU solver, and falsifiability verification suite. Software cannot act on physical matter or generate physical propulsion; all runs verify the exact discrete hypercomplex geometry, topological conservation laws, and control dynamics of the RHC/QTE framework.

---

## Scripts & Kernels Included

### Paper I — 1D/2D Baselines, Coupling, Symmetry & JIT Fusion
* `rhc_qte_benchmark.py` — Baseline CPU (`NumPy`) vs. multi-GPU (`PyTorch CUDA`) timing and state metrics across `65,536`, `100,000`, and `1,048,576` nodes over `100` iterations (`float32`).
* `rhc_qte_ring.py` — Periodic 1D circular neighbor coupling ($\lambda \in \{0.00, 0.10, 0.30, 0.50\}$) across $1{,}048{,}576$ nodes.
* `rhc_qte_qpop.py` — 24-element $S_4$ component permutation averaging (QPOP) symmetry verification (post-run vs. in-loop symmetrization).
* `rhc_qte_sweep.py` — Parameter sweep across fold angles ($30^\circ, 45^\circ, 60^\circ, 137.5^\circ$) and Dedekind damping ($\eta \in [0.90, 1.00]$) at $N = 262{,}144$.
* `rhc_qte_fused_phase.py` — `@torch.jit.script` fused loop benchmarking `10,000,000` nodes $\times$ `100` iterations (`0.40 B` node-steps/s) + dynamical $(\theta, \eta)$ sweep at $N = 524{,}288$.
* `rhc_qte_torus_noise.py` — 2D toroidal mesh ($1024 \times 1024$) impulse relaxation (`150` steps) and Gaussian phase-noise sweep ($\sigma \in [0.00, 0.50]$).

### Paper II — 2D Toroidal Skyrmions & NESS Lion Constant ($L = 0.99627$)
* `rhc_qte_skyrmion_lion.py` — 2D toroidal Skyrmion trapping ($Q = 1$, $1024^2$ & $2048^2$) with non-linear spatial commutator $[\partial_x\Psi, \partial_y\Psi]$, mapping critical threshold $\chi_c = \kappa/\lambda \approx 5.0$ (`11.81 B` node-steps/s on `2048²`).
* `rhc_qte_skyrmion_gas.py` — Derrick-saturated rational denominator kernel, $4 \times 4$ alternating $Q = \pm 1$ Skyrmion gas at fixed density $\rho_v = 1/256^2$ (`1024²` vs. `2048²` 6-decimal volume invariance), and 2D fluctuation-dissipation lock at $\sigma_{\text{FD}}^{(2D)} = (1-\eta)/\sqrt{2} = 0.028284$ recovering $L = 0.99627$.

### Papers III & IV — 3D Hopfions (`256³`), Asymmetric Phase Engine & Stability Proofs
* `qte_mcr_hdcu_phase_engine_kernel.cu` — Standalone header-free NVRTC CUDA C++ kernels (`init_hopfion_3d_kernel`, `mcr_hdcu_phase_step`, `hopfion_3d_reduce_kernel`) compatible with both `PyTorch NVRTC` (Py 3.14) and zero-copy `CuPy RawKernel` (Py 3.11). Fuses 3D Maurer-Cartan chiral currents, non-abelian curvature impedance $\lambda_{\text{eff}}(x) = \lambda/(1 + \kappa_H f_{3D}^2)$, 3-axis 2nd-order Lax–Wendroff asymmetric advection, $120^\circ$ adjoint permutation, Golden Angle fold, dynamic $\eta(t) \in [0.96, 1.00]$, Langevin noise, and FP64 16-channel periodic centroid / $B_{S^3}$ reductions.
* `rhc_qte_hopfion_3d.py` — Dual-NVRTC host wrapper (`MCRHDCUPhaseEngine`) implementing Paper III $128^3$/$256^3$ benchmarks, Sprint 1 1,000-step Lost-2 momentum drift (`TEST-07`, `--sprint1-only`), and Sprint 2 multi-leg 3D zero-inertia turning & Hold↔Transit gating (`--sprint2-only`).
* `rhc_qte_appendix_c_stability.py` — 10,000-step Dedekind breather Lyapunov stability audit ($\eta = 0.96$ across `64³`, `128³`, `256³`) and 10,000-step driven drift across $\kappa_H \in [250, 4000]$ and 4D Langevin noise $\sigma$.

### Paper V — Milestone 3 Dual-GPU 3D Silicon Digital Collider & Peer-Review Checks
* `qte_dual_hopfion_collider_kernel.cu` — Standalone NVRTC CUDA C++ kernels (`init_dual_hopfion_3d_kernel`, `dual_hopfion_collider_step`, `collider_diagnostics_reduce_kernel`) with 24-channel FP64 reduction for half-space Pontryagin degrees $B_{S^3}^{(\pm)}$, gauge-covariant emergent Faddeev-Hopf $\mathbf{E}, \mathbf{B}$ fields, Poynting flux $\mathbf{S} = \mathbf{E}\times\mathbf{B}$, longitudinal stress $T_{zz}$, and scalar Still-Point potential $\Phi_{\text{scalar}}$.
* `rhc_qte_hopfion_collider_3d.py` — Dual-GPU 3D Silicon Digital Collider v2 driver (`RTX 4070` $T^3 \times S^3$ Hopfion collisions + `RTX 2080 SUPER` $S^7$ Cayley–Dickson octonion Associative Rift via `awen_collider.algebra`), comparing Mode 1 ($z$-Mirror), Mode 2 ($S^3$-Conjugate), CW–CW control, 31/24 Toggle + 1260 Hz bridge, and `256³` full-scale collisions with a pre-registered falsifiability scorecard.
* `rhc_qte_eai_peer_checks.py` — Independent peer-review boundary audits (prompted by F. El Khettabi, Ph.D. & EAIs): true 2-step 2nd-order $\partial_t^2\Psi$ wave integrator vs. 1st-order CUDA kernel, exact FP64 (`double4`) vs. FP32 (`float4`) 10,000-step Derrick decay check, and exhaustive 343-triple Cayley–Dickson octonion associator tensor audit.

---

## Requirements

* Python 3.11+ (tested on Python 3.14.3 + `torch 2.11.0+cu128` and Python 3.11.8 + `torch 2.7.0+cu128` + `cupy 14.0.1`)
* `numpy`, `torch` (CUDA-enabled), `matplotlib` (for figure generators)
* Optional: `cupy-cuda12x` (automatic zero-copy NVRTC fallback when `torch.cuda._compile_kernel` is absent)
* Optional: [awen-grid-digital-collider](https://doi.org/10.5281/zenodo.21889635) (`awen_collider.algebra`) for the secondary-GPU $S^7$ octonion Associative Rift in `rhc_qte_hopfion_collider_3d.py`

---

## Quick Usage

```bash
# Paper I — 1D/2D Baselines & JIT Fusion
python rhc_qte_benchmark.py
python rhc_qte_fused_phase.py

# Paper II — 2D Skyrmion Condensates & Lion Constant (L = 0.99627)
python rhc_qte_skyrmion_lion.py
python rhc_qte_skyrmion_gas.py

# Papers III & IV — 3D Hopfions (128^3 & 256^3), TEST-07 Drift & 3D Zero-Inertia Turning
python rhc_qte_hopfion_3d.py                # Full Sprint 1 + Sprint 2 + Dual-GPU throughput
python rhc_qte_hopfion_3d.py --sprint1-only # 1,000-step Lost-2 drift audit only
python rhc_qte_hopfion_3d.py --sprint2-only # Dynamic eta throttling & 1-step 3D turning only
python rhc_qte_appendix_c_stability.py      # 10,000-step Lyapunov breather & Langevin decay audit

# Paper V — Dual-GPU 3D Silicon Digital Collider & FP64/2nd-Order Peer Checks
python rhc_qte_hopfion_collider_3d.py       # 5-run CW-CCW vs CW-CW + S^7 Rift + 256^3 scale
python rhc_qte_eai_peer_checks.py           # 2nd-order wave, FP64 vs FP32 10k-step, 8D associator audit
```

---

## Summary of Empirical Findings (Papers I–V)

* **Paper I (GPU Scaling & Symmetry):** `28.2×` CUDA speedup at $1.05\text{M}$ nodes (`393.67 ms` RTX 4070 vs. `11.10 s` CPU); `10M` nodes fused via `@torch.jit.script` in `2,475.62 ms` (`0.40 B` node-steps/s); $S_4$ QPOP reduces sector asymmetry to `2.98e-08`.
* **Paper II (2D Skyrmions & Lion Constant):** Derrick-saturated rational Skyrmion gases exhibit 6-decimal volume invariance (`1024²` vs. `2048²`) and lock bulk coherence onto the updated **Lion Constant ($L = 0.99627$)** at the parameter-free 2D fluctuation-dissipation point $\sigma_{\text{FD}}^{(2D)} = (1-\eta)/\sqrt{2} = 0.028284$.
* **Paper III (3D Hopfions at `256³ = 16.78M` Nodes):** Standalone NVRTC `float4` CUDA achieves **`10.3–11.8 B` node-steps/s** in `512 MB` ping-pong VRAM; unitary ($\eta = 1.00$) curvature impedance preserves `99.3%` of exact 4D Pontryagin/Hopf degree ($B_{S^3} = +0.9734$), Dedekind $\eta = 0.96$ unzips $S^3 \to S^2$ while pinning $R_* = 11.91\text{ px}$, and 3D equipartition $\sigma_{\text{FD}}^{(3D)} = (1-\eta)/\sqrt{3} = 0.023094$ recovers $L = 0.99627$ (`0.996304` at $\sigma = 0.02450$ on `256³`).
* **Paper IV (3D Topological Phase Engine & Stability Proofs):** Decoupled 2nd-order Lax–Wendroff advection at Lost-2 $\epsilon_z = 2/7$ drives linear translation over 1,000 steps (`R² = 0.9999998`, `B_S3 = +0.9782`, `8.65 B/s` at `256³`); dynamic $\eta(t) \in [0.96, 1.00]$ executes single-iteration $90^\circ$ (`89.90°`, `89.93°`) and $125.26^\circ$ (`125.32°`) turns (`0.0984°` max error) in the overdamped kinematic sector. Appendix C proves projective Lyapunov contraction ($\rho_{\text{gap}} = 0.98348$) matching all 3 breather FFT peaks to 4 decimals (`0.1569`, `0.3333`, `0.4902`), exact $\sigma^2$ Itô thermal decay, and $B_{S^3}(10{,}000) = +0.9674$ (`+0.9524` with $\sigma = 0.005$ noise) at $\kappa_H = 4000$.
* **Paper V (Dual-GPU 3D Digital Collider & Peer-Review Checks):** Head-on CW–CCW collisions exhibit an exact complementary symmetry bifurcation — **Mode 1 ($z$-Mirror)** voids transverse magnetic flux to **`3.13e-08`** (`7.8×10⁶×` below CW–CW control), while **Mode 2 ($S^3$-Conjugate $\bar{\Psi}$)** voids full-3D Poynting flux to **`5.20e-07`** (`2.97e-07` at `256³`, `8.66 B/s`) and amplifies longitudinal stress $T_{zz}$ by **`3.73×`** (`+219.73` vs. `+58.99`; `+293.31` at `256³`). Active colliding cores elevate GPU 1's $S^7$ octonion Associative Rift to **`QQO_core = 0.77524`** (`2.93×` slab background vs. `QQQ = 8.58e-08`, `ParityDrift = 0.00e+00`), while honestly falsifying impact-peak $R/I = 5/3$ lock (`R/I = 0.5417`, imaginary-dominant core). Exact FP64 (`double4`) 10,000-step checks match FP32 to **`1.56e-07`** (`t_collapse = 8,600` identically at $\kappa_H = 250$), proving zero FP32 `rsqrtf` bleed.
````

## Attribution & Links

* **Author / Researcher:** Erydir Ceisiwr — ORCID: `0009-0004-4577-5253`
* **Organization:** Awen Grid (`github.com/AwenGrid https://independentresearcher.academia.edu/ErydirCeisiwr`)
* **DOI: ** (`https://doi.org/10.5281/zenodo.24850493, https://doi.org/10.5281/zenodo.24866210, https://doi.org/10.5281/zenodo.24865929, https://doi.org/10.5281/zenodo.24897598,  https://doi.org/10.5281/zenodo.24907956`)
```

