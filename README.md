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

```

## Summary of Empirical Findings

* **GPU Scaling & Fusion:** At $1,048,576$ nodes (`100` iterations, `float32`), CUDA execution achieved `28.2x` speedup on an RTX 4070 (`393.669 ms` vs. `11,100.753 ms` on CPU) and `23.3x` on an RTX 2080 SUPER (`476.908 ms`). With `@torch.jit.script` fusion, `10,000,000` nodes ran `100` iterations in `2,475.62 ms` (`0.40 B node-steps/s`) on the RTX 4070.
* **1D Ring Coupling:** Adding periodic neighbor coupling raised adjacent-node cosine alignment from `+0.00006` ($\lambda = 0.00$) to `+0.99357` ($\lambda = 0.50$).
* **$S_4$ QPOP Symmetry:** Averaging over all 24 $S_4$ index permutations reduced sector asymmetry from `6.2226e-03` to `2.9802e-08` (`float32` rounding floor); applying $S_4$ averaging inside the loop collapsed states onto the $(1,1,1,1)$ diagonal attractor ($\text{FoldCoh} \approx 0.70711$, $O_{\text{dim}} \approx 10.4093$).
* **Phase Sweep ($\theta_{\text{fold}} \times \eta$):** At $\eta = 1.00$, all tested fold angles converged smoothly to $O_{\text{dim}} \approx 7.500$ and $\text{FoldCoh} \approx 2/3$ (`0.6667`), while lowering $\eta$ increased $\text{FoldCoh}$ monotonically (reaching `0.83841` at $137.5^\circ$, $\eta = 0.90$) with no sharp jump at $\eta = 0.96$.
* **2D Torus & Noise Tolerance:** A central impulse on a $1024 \times 1024$ torus (`150` steps, $\lambda = 0.40$) relaxed toward uniform alignment (`+1.00000`, peak deviation `1.2929` $\to$ `0.0039`). Under per-step Gaussian noise ($\lambda = 0.50$, `100` steps), neighbor alignment stayed above `0.99` through $\sigma = 0.02$ (`+0.99187`), above `0.95` at $\sigma = 0.10$ (`+0.95076`), and dropped to `+0.23046` at $\sigma = 0.50$.

## Attribution & Links

* **Author / Researcher:** Erydir Ceisiwr — ORCID: `0009-0004-4577-5253`
* **Organization:** Awen Grid (`github.com/AwenGrid`)
* **DOI: ** (`https://doi.org/10.5281/zenodo.24850493, https://doi.org/10.5281/zenodo.24866210, https://doi.org/10.5281/zenodo.24865929`)
```

