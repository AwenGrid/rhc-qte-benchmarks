# rhc-qte-benchmarks
CPU vs. dual-GPU PyTorch benchmarks for Recursive Harmonic Codex (RHC) and Quaternionic Toroidal Engine (QTE) state evolution, including 1D ring coupling, S4 QPOP symmetry checks, parameter sweeps, 10M-node JIT fusion, 2D torus relaxation, and noise tests.
# RHC-QTE Benchmarks

Empirical CPU (NumPy) and GPU (PyTorch CUDA) benchmark scripts for **Recursive Harmonic Codex (RHC)** and **Quaternionic Toroidal Engine (QTE)** quaternionic state evolution on the unit 3-sphere ($S^3$).

## Scripts Included

* `rhc_qte_benchmark.py` — Baseline CPU (`NumPy`) vs. multi-GPU (`PyTorch CUDA`) timing and state metrics across `65,536`, `100,000`, and `1,048,576` nodes over `100` iterations (`float32`), using quaternion-sandwich conjugation, a $45^\circ$ Clifford fold rotor, asymmetric Dedekind Eta transverse damping ($\eta = 24/25 = 0.96$), and exact $S^3$ expectation scaling.
* `rhc_qte_ring.py` — Step 1 collective lattice experiment adding periodic 1D circular neighbor coupling ($\lambda \in \{0.00, 0.10, 0.30, 0.50\}$) across $1,048,576$ nodes to measure nearest-neighbor alignment and attractor shifts.
* `rhc_qte_qpop.py` — Step 2 symmetry verification testing 24-element $S_4$ component permutation averaging (QPOP) on biased state vectors and comparing post-run vs. in-loop symmetrization.
* `rhc_qte_sweep.py` — Step 3 grid sweep across fold rotor angles ($30^\circ, 45^\circ, 60^\circ, 137.5^\circ$) and transverse damping factors ($\eta \in [0.90, 1.00]$) at $N = 262,144$.
* `rhc_qte_fused_phase.py` — Step 4 `@torch.jit.script` fused evolution loop benchmarking `10,000,000` nodes $\times$ `100` iterations alongside a clean dynamical $(\text{angle}, \eta)$ sweep at $N = 524,288$.
* `rhc_qte_torus_noise.py` — 2D periodic toroidal mesh ($1024 \times 1024 = 1,048,576$ nodes) point-impulse relaxation test (`150` iterations, $\lambda = 0.40$) and dynamic Gaussian phase-noise sweep ($\sigma \in [0.00, 0.50]$, $\lambda = 0.50$).

## Requirements

* Python 3.10+
* `numpy`
* `torch` (with CUDA enabled for GPU benchmarks)

## Usage

```bash
python rhc_qte_benchmark.py
python rhc_qte_ring.py
python rhc_qte_qpop.py
python rhc_qte_sweep.py
python rhc_qte_fused_phase.py
python rhc_qte_torus_noise.py
