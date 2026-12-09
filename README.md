# RHC-QTE Benchmarks

Empirical CPU (NumPy), PyTorch CUDA, and standalone bare-metal NVRTC CUDA C++ benchmark and verification suite for the **Recursive Harmonic Codex (RHC)**, **Quaternionic Toroidal Engine (QTE)**, **MCR-HDCU 3D Topological Phase Engine**, **3D Silicon Digital Collider**, **Billion-Node Topological Continuum**, **Non-Associative $T^3 \times S^7$ Octonionic Field Engine**, and **3D Mode 2 Topological Quadrature Battery** (scaling from 1D rings up to **$768^3 = 452.98\text{M}$ dual-GPU resident nodes at `10.90 B` node-steps/s**, **$1024^3 = 1{,}073{,}741{,}824$ nodes / `4,096` Hopfions at `14.22 B/s` pure GPU `snorm16` kernel speed**, **full 8D `float8` octonionic evolution at $512^3 = 1.074\text{B}$ live FP32 scalar DOFs (`3.61 B` 8D-node-steps/s)**, and **100,000-tick 3D Mode 2 quadrature cavities + public NIST ASD & LIGO GWOSC audits** on a single consumer workstation).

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
| **Paper VI** | *The Billion-Node Topological Continuum: Dual-GPU $T^3 \times S^3$ Domain Sharding, `snorm16` Rolling-Slab Streaming to $1024^3$ ($4{,}096$ Hopfions), and 3D Relativistic Acoustic-Impedance Wave Scattering* | [10.5281/zenodo.24915253](https://doi.org/10.5281/zenodo.24915253) |
| **Paper VII** | *Non-Associative Octonionic Back-Reaction on $T^3 \times S^7$: Associator Locking Against $\pi_3(S^7) = 0$ Unwinding, Closed-Loop Dual-GPU Collider Dynamics, Relativistic Gordon Lensing Isolation, and a Pre-Registered NIST ASD Spectroscopic Audit* | [10.5281/zenodo.24979536](https://doi.org/10.5281/zenodo.24979536) |
| **Paper VIII** | *Dynamic Mass-Impedance, 100,000-Tick 3D Topological Battery Quadrature on $T^3 \times S^3$ and $T^3 \times S^7$, and a Pre-Registered LIGO GWOSC Spectral Audit (Protocol E)* | [10.5281/zenodo.24988209](https://doi.org/10.5281/zenodo.24988209) |
### Standalone Companion Study *(Separate from the Papers I–VIII Thesis Series)*

| Study | Title | Zenodo DOI |
| :--- | :--- | :---: |
| **Companion** | *Resolving P versus NP in Geometric Time: Quaternionic Lattice Dynamics, $O(1)$-Depth Phase-Locking Verification, and Empirical GPU Benchmarks for 3-SAT and TSP* | [10.5281/zenodo.25012171](https://doi.org/10.5281/zenodo.25012171) |

> **Scope Statement:** This repository is a deterministic numerical benchmark, GPU solver, and falsifiability verification suite. Software cannot act on physical matter, extract physical vacuum energy, or generate physical propulsion; all runs verify the exact discrete hypercomplex geometry, topological conservation laws, control dynamics, and public spectroscopic & gravitational-wave null checks of the RHC/QTE framework.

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

### Paper VI — Billion-Node Continuum (`512³`–`1024³`), Dual-GPU Domain Sharding & Relativistic Wave Scattering
* `qte_safety_guard.py` — Zero-dependency native Windows hardware safety watchdog (`ctypes` `nvml.dll` + `kernel32.dll`) enforcing PCI-bus-matched GPU thermal ceilings (`75 °C` 4070, `78 °C` 2080S), PSU total-draw clamp (`600 W`), display VRAM reserves, free physical RAM floor (`>= 4 GiB`), Windows WDDM TDR launch guard (`<= 1,200 ms`), and automatic JSON/CSV telemetry flush on abort.
* `qte_paper6_512_kernel.cu` & `rhc_qte_paper6_step1_512.py` — Step 1 (`512³ = 134.22M` nodes): grid-stride FP64 reductions (`< 0.42 MB` scratch), exact Skyrme $\kappa_H(s) = 250 s^4$ continuum-limit convergence (`128³ → 256³ → 512³`), 512-Hopfion macro-crystal, and 3-buffer lossless 2nd-order relativistic $S^3$ wave acoustic-impedance scattering & Shapiro delay suite.
* `qte_paper6_sharded_kernel.cu` & `rhc_qte_paper6_step2_dual_gpu.py` — Step 2: Gate 0 bit-exact heterogeneous dual-GPU halo verification (`256³`, SM 8.9 + SM 7.5), single-GPU `640³` (`262.14M` nodes, `1,000` Hopfions + $R_*=80$ continuum check), and asymmetric dual-GPU `768³` (`452.98M` nodes, `1,728` Hopfions, `448 + 320` $z$-slab split).
* `qte_paper6_snorm16_kernel.cu` & `rhc_qte_paper6_step3_flex.py` — Step 3 dual-trial reproducibility suite: Gate A Pinned-PCIe Async-DMA Dual-GPU `768³` Turbo (`+32.7%` speedup to `10.90 B/s`, ×2 trials), `snorm16` (`8 B/node`) quantization fidelity audit (`128³`), Gate B rolling-slab bitwise equivalence (`256³`), and **Level 4 `1024³` (`1,073,741,824` nodes, `4,096` Hopfions, ×2 trials)** streaming cleanly in `8.00 GiB` DDR4 + `2.74 GiB` VRAM with zero SSD pagefile use.
* `generate_paper6_figures.py` — Deterministic 300-DPI figure renderer generating Paper VI Figures 1–3 directly from live NVML/physics JSON & NPZ logs.

### Paper VII — Non-Associative $T^3 \times S^7$ Back-Reaction, Closed-Loop Dual-GPU Collider, Gordon Lensing Isolation & Protocol C NIST ASD Audit
* `qte_paper7_octonion_kernel.cu` & `rhc_qte_paper7_octonion_3d.py` — Bare-metal 8-component (`float8`, `32 B/node`) Cayley–Dickson octonion CUDA C++ engine & host suite: **Gate 0** algebraic parity (`1.19e-07` vs. FP64, Hurwitz/Moufang $\le 3.67\times 10^{-7}$), **Exp 1B** Associator Locking sealing $\pi_3(S^7) = 0$ unwinding & Dedekind $\eta = 0.96$ breather expansion, **Exp 1C** true bidirectional Dual-GPU (`RTX 4070 S³ ↔ RTX 2080 SUPER S⁷`) Closed-Loop Collider, and **Exp 1D** dual-trial `256³` & `512³` (`1.074B` live FP32 scalar DOFs) scaling under `QTESafetyGuard` thermal pacing.
* `rhc_qte_paper7_lensing_flip.py` — Controlled four-way `512³` relativistic wave-optics isolation comparing Flat Vacuum, Pure Smooth Gaussian Gordon Metric (`n_max = 1.342`, `+25.287°` inward attraction), Smooth Hopfion $\kappa_H = 0$ (`-0.032°` neutral), and Smooth Broad Hopfion ($R_* = 96$, $\kappa_H = 150\text{k} / 600\text{k}$, `-0.716°` clean linear outward annular shell scattering).
* `rhc_qte_paper7_nist_gcd_audit.py` — Pre-registered **Protocol C** empirical metrology audit downloading and caching `1,078` live public NIST Atomic Spectra Database (ASD) high-accuracy (`AAA`–`B`) `E1` transitions across 7 atomic species (`H I`, `He I`, `Li I`, `Na I`, `K I`, `Rb I`, `Sr I`) with QED $\nu^3$ de-trending, Hydrogenic $1/n^2$ separation, and 10,000-shuffle permutation testing (`NULL_HELD`).
* `generate_paper7_figures.py` — Deterministic 300-DPI figure renderer generating Paper VII Figures 1–3 from live GPU/NIST JSON & NPZ outputs.

### Paper VIII — Dynamic Mass-Impedance, 100,000-Tick 3D Mode 2 Quadrature Battery ($S^3$ & Dual-GPU $S^7$) & Protocol E LIGO GWOSC Audit
* `qte_paper8_inertia_kernel.cu` & `rhc_qte_paper8_block1a_inertia.py` — **Block 1A:** Two-step gauge-covariant Störmer–Verlet wave integrator (`1.580e-06` parity vs. PyTorch reference) on `128³` and `256³` separating uncoupled $\eta$-Rayleigh drag from impedance-coupled dynamic inertial mass $\gamma(\eta) = [1 + \alpha_I(1-\eta)\cdot 0.25]^{-1}$, logging time-resolved core $R/I(t)$ and verifying continuum relativistic mass-shell convergence $E^2 - (p_z c_{\text{lat}})^2 = M_0^2 c_{\text{lat}}^4$ inside the Pea Threshold window ($\beta \le \sin(\pi/8) = 0.3827$).
* `qte_paper8_battery_kernel.cu` & `rhc_qte_paper8_block1b_battery.py` — **Block 1B:** Transparent code audit of the legacy 0D Cyclic Antimatter Battery (`doi:10.5281/zenodo.20193271`, revealing true mean-subtracted AC limit cycle $f_1 = 0.38623\text{ cyc/tick}$), full 3D Mode 2 unitary harmonic cavity over **`100,000` ticks** on `128³` (`4.62 B/s`) + `256³` verification + Undriven / CW–CW / continuous-$\eta=0.96$ / 0D-Additive-Fold controls + $90^\circ$ kinetic-vs-twist quadrature cross-spectral audit, and live bidirectional dual-GPU `T³ × S⁷` coupling (`RTX 4070 ↔ RTX 2080 SUPER`) across $\kappa_{\text{oct}} \in \{0, 1000, 10000\}$.
* `rhc_qte_paper8_block2_ligo_audit.py` — **Block 2 (Protocol E):** Pre-registered public Gravitational Wave Open Science Center (GWOSC) LIGO H1–L1 multi-run (`O1 2015`, `O2 2017`, `O3a 2019`; `3.41 hr = 12,288` clean simultaneous seconds, `> 120 hr` from GWTC mergers, SHA-256 verified) cross-coherence audit of the four-line Riemann zeta-zero comb (`14.1347, 21.0220, 25.0109, 30.4249 Hz`) against official instrumental/CW-injection line vetoes, $N = 138$ off-comb shifted templates, and $N = 1{,}000$ phase-randomized surrogates (`NULL_HELD` + O3a 95% coherent strain upper bounds).
* `generate_paper8_figures.py` — Deterministic 300-DPI figure renderer generating Paper VIII Figures 1–3 from live GPU/GWOSC JSON telemetry.

### Standalone Companion Study — Geometric P vs. NP GPU Benchmarks (3-SAT & TSP)
* `side_pnp_3sat_gpu.py` — **Exp 0 & 1:** Algebraic audit of the 1-variable prototype, $O(1)$-depth multi-variable $S^3$ GPU clause verifier ($n = 16 \dots 4{,}096$, flat `0.145 ms`), and hard planted 3-SAT phase-lock scaling at $\alpha = 4.267$ ($n = 10 \dots 100$, `2,048` parallel GPU replicas) + UNSAT controls ($\alpha = 6.0$) comparing `RHC_S3_Full`, $\eta = 1.00$ / no-prime ablations, 1D real continuous-time dynamical SAT (`Classic_CTDS_R1`), and WalkSAT.
* `side_pnp_tsp_gpu.py` — **Exp 2:** Zero-centered $S^3$ quaternionic Sinkhorn–Hopfield TSP relaxation ($n = 8 \dots 32$ cities, `1,024` GPU replicas) comparing prime-anchor, uniform-angle, unitary $\eta = 1.00$, and Cartesian real Sinkhorn against exact Held–Karp $O(n^2 2^n)$ dynamic programming ($n \le 18$) and 32-start 2-Opt.
* `generate_side_pnp_figures.py` — Deterministic 300-DPI figure renderer generating Companion Study Figures 1–2 directly from the JSON logs.

---

## Requirements

* Python 3.11+ (tested on Python 3.14.3 + `torch 2.11.0+cu128` and Python 3.11.8 + `torch 2.7.0+cu128` + `cupy 14.0.1`)
* `numpy`, `torch` (CUDA-enabled), `matplotlib` (for figure generators), `scipy`, `h5py`, `requests` (for Paper VIII quadrature CSD & live GWOSC HDF5 LIGO audits)
* Optional: `cupy-cuda12x` (automatic zero-copy NVRTC fallback when `torch.cuda._compile_kernel` is absent)
* Optional: [awen-grid-digital-collider](https://doi.org/10.5281/zenodo.21889635) (`awen_collider.algebra`) for the secondary-GPU $S^7$ octonion Associative Rift in `rhc_qte_hopfion_collider_3d.py` and `rhc_qte_paper7_octonion_3d.py`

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

# Paper VI — Guarded Billion-Node Continuum (512^3 -> 640^3 -> Dual-GPU 768^3 -> 1024^3)
python qte_safety_guard.py --dry-run --test-trip  # Step 0: verify idle baselines & kill-switch
python rhc_qte_paper6_step1_512.py                # Step 1: 512^3 continuum, crystal & wave scattering
python rhc_qte_paper6_step2_dual_gpu.py           # Step 2: Gate 0, 640^3 single-GPU & 768^3 dual-GPU
python rhc_qte_paper6_step3_flex.py               # Step 3: Pinned 768^3 Turbo (x2) & 1024^3 1.074B (x2)
python generate_paper6_figures.py                 # Render Paper VI 300-DPI Figures 1-3

# Paper VII — Non-Associative T^3 x S^7 Back-Reaction, Lensing Isolation & NIST ASD Audit
python rhc_qte_paper7_octonion_3d.py              # Block 1: Gate 0, Associator Locking, Closed-Loop & 512^3 8D
python rhc_qte_paper7_lensing_flip.py             # Block 2: 512^3 4-way Gordon vs. Hopfion lensing isolation
python rhc_qte_paper7_nist_gcd_audit.py           # Block 3: Protocol C pre-registered public NIST ASD audit
python generate_paper7_figures.py                 # Render Paper VII 300-DPI Figures 1-3

# Paper VIII — Dynamic Inertia, 100k-Tick 3D/S^7 Mode 2 Battery & Protocol E LIGO Audit
python rhc_qte_paper8_block1a_inertia.py          # Block 1A: Störmer-Verlet inertia & relativistic dispersion
python rhc_qte_paper8_block1b_battery.py          # Block 1B: 0D audit, 100k-tick 3D battery & dual-GPU S^7
python rhc_qte_paper8_block2_ligo_audit.py        # Block 2: Protocol E live GWOSC H1-L1 O1/O2/O3a audit
python generate_paper8_figures.py                 # Render Paper VIII 300-DPI Figures 1-3


# Standalone Companion Study — GPU 3-SAT & TSP Phase-Lock Benchmarks
python side_pnp_3sat_gpu.py          # Exp 0 & 1: O(1)-depth verifier + hard 3-SAT (alpha=4.267)
python side_pnp_tsp_gpu.py           # Exp 2: S^3 TSP relaxation vs. exact Held-Karp O(n^2 2^n) DP
python generate_side_pnp_figures.py  # Render Companion Study 300-DPI Figures 1-2
```

---

## Summary of Empirical Findings (Papers I–VIII)

* **Paper I (GPU Scaling & Symmetry):** `28.2×` CUDA speedup at $1.05\text{M}$ nodes (`393.67 ms` RTX 4070 vs. `11.10 s` CPU); `10M` nodes fused via `@torch.jit.script` in `2,475.62 ms` (`0.40 B` node-steps/s); $S_4$ QPOP reduces sector asymmetry to `2.98e-08`.
* **Paper II (2D Skyrmions & Lion Constant):** Derrick-saturated rational Skyrmion gases exhibit 6-decimal volume invariance (`1024²` vs. `2048²`) and lock bulk coherence onto the updated **Lion Constant ($L = 0.99627$)** at the parameter-free 2D fluctuation-dissipation point $\sigma_{\text{FD}}^{(2D)} = (1-\eta)/\sqrt{2} = 0.028284$.
* **Paper III (3D Hopfions at `256³ = 16.78M` Nodes):** Standalone NVRTC `float4` CUDA achieves **`10.3–11.8 B` node-steps/s** in `512 MB` ping-pong VRAM; unitary ($\eta = 1.00$) curvature impedance preserves `99.3%` of exact 4D Pontryagin/Hopf degree ($B_{S^3} = +0.9734$), Dedekind $\eta = 0.96$ unzips $S^3 \to S^2$ while pinning $R_* = 11.91\text{ px}$, and 3D equipartition $\sigma_{\text{FD}}^{(3D)} = (1-\eta)/\sqrt{3} = 0.023094$ recovers $L = 0.99627$ (`0.996304` at $\sigma = 0.02450$ on `256³`).
* **Paper IV (3D Topological Phase Engine & Stability Proofs):** Decoupled 2nd-order Lax–Wendroff advection at Lost-2 $\epsilon_z = 2/7$ drives linear translation over 1,000 steps (`R² = 0.9999998`, `B_S3 = +0.9782`, `8.65 B/s` at `256³`); dynamic $\eta(t) \in [0.96, 1.00]$ executes single-iteration $90^\circ$ (`89.90°`, `89.93°`) and $125.26^\circ$ (`125.32°`) turns (`0.0984°` max error) in the overdamped kinematic sector. Appendix C proves projective Lyapunov contraction ($\rho_{\text{gap}} = 0.98348$) matching all 3 breather FFT peaks to 4 decimals (`0.1569`, `0.3333`, `0.4902`), exact $\sigma^2$ Itô thermal decay, and $B_{S^3}(10{,}000) = +0.9674$ (`+0.9524` with $\sigma = 0.005$ noise) at $\kappa_H = 4000$.
* **Paper V (Dual-GPU 3D Digital Collider & Peer-Review Checks):** Head-on CW–CCW collisions exhibit an exact complementary symmetry bifurcation — **Mode 1 ($z$-Mirror)** voids transverse magnetic flux to **`3.13e-08`** (`7.8×10⁶×` below CW–CW control), while **Mode 2 ($S^3$-Conjugate $\bar{\Psi}$)** voids full-3D Poynting flux to **`5.20e-07`** (`2.97e-07` at `256³`, `8.66 B/s`) and amplifies longitudinal stress $T_{zz}$ by **`3.73×`** (`+219.73` vs. `+58.99`; `+293.31` at `256³`). Active colliding cores elevate GPU 1's $S^7$ octonion Associative Rift to **`QQO_core = 0.77524`** (`2.93×` slab background vs. `QQQ = 8.58e-08`, `ParityDrift = 0.00e+00`), while honestly falsifying impact-peak $R/I = 5/3$ lock (`R/I = 0.5417`, imaginary-dominant core). Exact FP64 (`double4`) 10,000-step checks match FP32 to **`1.56e-07`** (`t_collapse = 8,600` identically at $\kappa_H = 250$), proving zero FP32 `rsqrtf` bleed.
* **Paper VI (Billion-Node Continuum, Dual-GPU Sharding & 3D Wave Scattering):** Under exact Skyrme scaling $\kappa_H(s) = 250 s^4$, topological charge converges at exact $O(a^2)$ across `128³ → 640³` ($s^2[1 - B_{S^3}(0)] = 0.03093$, Richardson limit **`+0.999999`**) with `4.47e-07` Poynting voidance at `512³`. Heterogeneous Ada SM 8.9 + Turing SM 7.5 domain sharding passes Gate 0 / Gate A halo verification with **`0.000e+00` bitwise identity**, sustains **`10.90 B node-steps/s`** (`+32.7%` via pinned-PCIe DMA, `0.18%` dual-trial jitter) across **`768³ = 452.98M` nodes (`1,728` Hopfions)**, and holds 6-decimal volume invariance across `216×` volume (`8 → 1,728` knots). `snorm16` (`8 B/node`) streaming achieves `8.18e-05` topological fidelity, `max|Δ_int16| = 0` rolling-slab equivalence, and dual-trial **`1024³ = 1,073,741,824` nodes (`4,096` Hopfions)** at **`14.22 B/s`** pure GPU kernel speed (`12.41 GiB` free RAM, zero pagefile). `512³` lossless 2nd-order wave propagation confirms monotonic Shapiro lag (`+0.039 → +0.451 → +0.598` vox) while falsifying attractive thin-lens bending in favor of **divergent Fresnel acoustic-impedance barrier scattering** (`-4.087°` counter-rotating pair vs. `-2.224°` single Hopfion, `1.84×` stronger). All runs stayed strictly within `QTESafetyGuard` limits (`4070 ≤ 72 °C`, `2080S ≤ 54 °C` at `0%` zero-RPM fan, RM750 peak `431.2 W / 600 W`, up to `57.6 M node-steps/J`).
* **Paper VII (Non-Associative $T^3 \times S^7$ Back-Reaction, Gordon Lensing Isolation & NIST ASD Audit):** Gate 0 verifies exact bare-metal 8D Cayley–Dickson octonion CUDA (`o_mul = 1.19e-07`, Hurwitz `1.79e-07`, Moufang `3.67e-07`, pure-$S^3$ $A_{3D}^2 \equiv 0.00\times 10^0$). Passive $S^7$ embedding ($\beta_{\text{oct}} = 0.45, \kappa_{\text{oct}} = 0$) catastrophically unwinds a 3D Hopfion via $\pi_3(S^7) = 0$ ($B_{S^3} \to 0.0000$ before step 1,000), whereas **active non-associative associator back-reaction** ($\kappa_{\text{oct}} = 10{,}000$) seals the escape channel to **`+0.9516`** (`+33.3%` above pure-$S^3$ control `+0.7137`) while inflating the $\eta = 0.96$ breather `3.07×` (`5.35 → 16.4 px`). Closing Paper V's dual-GPU collider loop (`RTX 4070 S³ ↔ RTX 2080 SUPER S⁷`) monotonically amplifies peak midplane stress $T_{zz}$ by **`+50.0%`** (`+99.48 → +149.17`) while inducing weak chiral parity leakage (`8.88e-07 → 1.06e-04`). Full monolithic 8D `float8` $S^7$ scaling reaches **`512³` (`134.22M` octonion nodes = `1.074B` live FP32 scalar DOFs, `8.00 GiB` VRAM)** at **`3.55 / 3.61 B 8D-node-steps/s`** (`28.9 B` DOF-steps/s) with bit-identical invariants (`4070 ≤ 68.0 °C`, `2080S ≤ 45.0 °C`, RM750 peak `299.4 W`). Four-way `512³` wave-optics isolation proves a monotonic Gaussian Gordon well (`n_max = 1.342`) yields textbook **`+25.287°` inward attraction** (`+31.110` vox Shapiro lag), whereas a pure-$S^3$ twist ($\kappa_H = 0$) is neutral (`-0.032°`) and a broad smooth Hopfion ($R_* = 96, \kappa_H = 150\text{k}$) still deflects linearly outward (`-0.716°`, hollow annular $F_{3D}^2$ shell geometry). Pre-registered **Protocol C** auditing `1,078` live public NIST ASD `E1` lines separates the Hydrogenic $1/n^2$ confound (`H I` $\rho = +0.5213$) and returns an honest **`NULL_HELD`** across `N = 905` non-hydrogenic clock lines ($\rho = +0.06703$, 95% CI `[+0.0019, +0.1316]`, bounding passive narrowing at $|\rho| < 0.132$)—redirecting Project Anchor 2027 squarely to active coherent optical interferometry (Protocol B).
* **Paper VIII (Dynamic Mass-Impedance, 100k-Tick 3D/S⁷ Mode 2 Battery & Protocol E LIGO Audit):** Standalone Störmer–Verlet NVRTC CUDA (`1.580e-06` parity vs. PyTorch reference) separates viscous Rayleigh drag from conservative inertia: fixed-$\gamma$ sweeps falsify spontaneous inertia from $\eta < 1$ alone ($B_{S^3}: 0.9590 \to 0.5047$; $90^\circ$ fold collapses to $0.0461$), whereas impedance-coupled $\gamma(\eta) = [1 + 400(1-\eta)\cdot 0.25]^{-1}$ tracks $m_{\text{eff}}$ linearly (`r = 0.9328` on `128³`) and collapses cleanly to zero inertia at unitary closure $\eta = 1.00$ (`m_tau = 0.008`, `m_imp = 0.000`, `B_S3 = 0.9904`, norm err `3.47e-07` on `256³`). Relativistic mass-shell dispersion $E^2 - (p_z c_{\text{lat}})^2 = M_0^2 c_{\text{lat}}^4$ converges across core resolution (`5.873% → 2.605% → 0.758%` PASS `< 1%` inside the Pea Threshold window $\beta \le \sin(\pi/8) = 0.3827$ on `256³`, beating parabolic Newtonian scaling `1.488%` vs. `2.309%` at `0.65c`). After transparently auditing four coding artifacts in the legacy 0D Cyclic Antimatter Battery (extracting true mean-subtracted AC $f_1 = 0.38623\text{ cyc/tick}$), a full **100,000-tick** 3D Derrick-locked ($\kappa_H = 6000, \eta = 1.00$) Mode 2 harmonic cavity on `128³` (`45.4 s`, `4.62 B/s`) sustains $B_{S^3} = \pm 0.9461$ ($\pm 0.9664$ on `256³`), locks kinetic-vs-twist quadrature at **`-92.0°` (`coh = 0.973`)** vs. **`-1.3°`** in undriven Control A, produces a `10^10` SNR harmonic PSD ladder, and suppresses Poynting leakage **`754×`** vs. CW–CW Control B (`1.17e-05` vs. `8.82e-03`), while falsifying continuous $\eta = 0.96$ damping and un-symmetrized 0D additive Fold driving in 3D ($B_{S^3} \to 0.0000 / 0.0018$). On the live dual-GPU `T³ × S⁷` bridge (`RTX 4070 ↔ RTX 2080 SUPER`), $\kappa_{\text{oct}} = 10{,}000$ amplifies midplane stress $T_{zz}$ **`28.4×`** (`+4.01 → +114.00`) and $\Phi_{\text{scalar}}$ **`18.5×`** (`6.85 → 126.79`), drives a self-healing $B_{S^3}$ rebound (`0.7977 → 0.9051`), bounds chiral asymmetry below $10^{-3}$ (`9.79e-04`), and holds Middle Moufang error at `3.50e-07` (`< 10^-6`). Pre-registered **Protocol E** auditing `3.41 hr` (`12,288` clean simultaneous H1–L1 seconds across O1 2015, O2 2017, O3a 2019; all `> 120 hr` from GWTC mergers, SHA-256 verified) returns **`NULL_HELD`** for the four-line Riemann zeta-zero comb (`obs = 7.8020` vs. $N = 138$ off-comb $Z = -1.165, p = 0.8993$ and $N = 1{,}000$ phase-randomized surrogates $Z = -0.734, p = 0.7562$), establishing O3a 95% coherent strain upper bounds from $h_0 < 1.19 \times 10^{-22}$ (`14.1347 Hz`) down to $h_0 < 6.93 \times 10^{-24}$ (`30.4249 Hz`).


* **Companion Study (Geometric P vs. NP — 3-SAT & TSP):** Multi-variable $S^3$ GPU verification runs in flat $O(1)$ parallel depth (`0.1454–0.1464 ms` across $n = 16 \dots 4{,}096$). On hard critical 3-SAT ($\alpha = 4.267$, $n = 10 \dots 100$), `RHC_S3_Full` achieves `100%` solve rate with polynomial $O(n^{1.13})$ scaling (`R² = 0.967`, falsifying literal $O(1)$ search) and validates Dedekind $\eta = 0.96$ stabilization inside $S^3$ (`100%` / `105` steps vs. `90%` / `140` steps at $\eta = 1.00$) with zero UNSAT false positives, while 1D real `Classic_CTDS_R1` remains `2.59×` faster (`50.85 ms` vs. `131.77 ms`). On Euclidean TSP, zero-centered $S^3$ relaxation beats Cartesian real Sinkhorn across the entire exact Held–Karp range $n = 10 \dots 18$ (`2.1×–5.8×` tighter raw gap; `60%–80%` vs. `30%` exact-optimum hit rate at $n = 18$), while constant-step `~640 ms` GPU time trades against $O(n^{1.50})$ raw gap growth for $n \ge 24$.
---

## Attribution & Links

* **Author / Researcher:** Erydir Ceisiwr — ORCID: [0009-0004-4577-5253](https://orcid.org/0009-0004-4577-5253)
* **Organization:** Awen Grid ([github.com/AwenGrid](https://github.com/AwenGrid) · [Academia.edu](https://independentresearcher.academia.edu/ErydirCeisiwr))
* **Zenodo DOIs:** [Paper I](https://doi.org/10.5281/zenodo.24850493) · [Paper II](https://doi.org/10.5281/zenodo.24865929) · [Paper III](https://doi.org/10.5281/zenodo.24866210) · [Paper IV](https://doi.org/10.5281/zenodo.24897598) · [Paper V](https://doi.org/10.5281/zenodo.24907956) · [Paper VI](https://doi.org/10.5281/zenodo.24915253) · [Paper VII](https://doi.org/10.5281/zenodo.24979536) · [Paper VIII](https://doi.org/10.5281/zenodo.24988209) [P=NP](https://doi.org/10.5281/zenodo.25012171)
