import time
import math
import numpy as np
import torch

# ==============================================================================
# RHC / QTE — CPU (NumPy) vs. GPU (PyTorch CUDA) Empirical Benchmark
# ==============================================================================

LION_CONSTANT = 0.99627          # Updated Awen Grid Digital Collider constant
ETA_TAX = 24.0 / 25.0            # 0.96 Dedekind Eta lattice damping factor
S3_ABS_EXPECTATION = 4.0 / (3.0 * math.pi)  # Exact E[|q_k|] on unit 3-sphere S^3 (~0.424413)


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for (N, 4) arrays [w, x, y, z]."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.column_stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_mul_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Vectorized Hamilton product for (N, 4) tensors [w, x, y, z]."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=1)


def build_rotors_np():
    # 45-degree Clifford Fold Rotor F = (1 + i) / sqrt(2)
    f_re = math.cos(math.pi / 4.0)
    f_im = math.sin(math.pi / 4.0)
    q_fold = np.array([[f_re, f_im, 0.0, 0.0]], dtype=np.float32)

    # 120-degree Minimal Closure Rotor (1 + w + w^2 = 0 -> 2*pi/3 phase twist)
    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = np.array([[math.cos(theta_120 / 2.0), s_120, s_120, s_120]], dtype=np.float32)
    q_a_inv = np.array([[math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120]], dtype=np.float32)
    return q_fold, q_b, q_a_inv


def run_cpu_benchmark(num_nodes: int = 100_000, iterations: int = 100, seed: int = 42):
    rng = np.random.default_rng(seed)
    nodes = rng.standard_normal((num_nodes, 4), dtype=np.float32)
    nodes /= np.linalg.norm(nodes, axis=1, keepdims=True)

    q_fold, q_b, q_a_inv = build_rotors_np()
    tax_vec = np.array([[1.0, 1.0, ETA_TAX, ETA_TAX]], dtype=np.float32)

    # 1 warmup step
    _ = quat_mul_np(nodes[:1024], q_fold)

    t0 = time.perf_counter()
    for _ in range(iterations):
        # 1. Quaternion-sandwich evolution: Psi_{n+1} = q_b * Psi_n * q_a^-1
        psi = quat_mul_np(quat_mul_np(q_b, nodes), q_a_inv)
        # 2. 45-deg Clifford Fold Rotor
        psi = quat_mul_np(psi, q_fold)
        # 3. Asymmetric Dedekind Eta Tax damping on transverse axes (y, z)
        psi *= tax_vec
        # 4. S^3 Unit Manifold Closure (x^5 = x boundary projection)
        norm = np.linalg.norm(psi, axis=1, keepdims=True)
        norm[norm == 0.0] = 1.0
        nodes = psi / norm
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Metrics
    r_mean = float(np.mean(np.abs(nodes[:, 0])))
    i_mean = float(np.mean(np.abs(nodes[:, 1])))
    # Map S^3 expectation (~0.4244) to Observer Vector O = 2.5r + 1.5i
    o_real = r_mean * (2.5 / S3_ABS_EXPECTATION)
    o_imag = i_mean * (1.5 / S3_ABS_EXPECTATION)
    obs_dim = (o_real * o_imag) / 0.5
    null_ledger = float(np.abs(np.mean(nodes[:, 0] + nodes[:, 1])))
    coherence_ratio = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))

    return {
        "device": "CPU (NumPy float32)",
        "nodes": num_nodes,
        "iterations": iterations,
        "time_ms": elapsed_ms,
        "obs_dim": obs_dim,
        "null_ledger_residual": null_ledger,
        "fold_plane_coherence": coherence_ratio,
    }


def run_gpu_benchmark(device_idx: int = 0, num_nodes: int = 100_000, iterations: int = 100, seed: int = 42):
    device = torch.device(f"cuda:{device_idx}")
    gpu_name = torch.cuda.get_device_name(device_idx)

    torch.manual_seed(seed)
    nodes = torch.randn((num_nodes, 4), device=device, dtype=torch.float32)
    nodes = torch.nn.functional.normalize(nodes, p=2, dim=1)

    q_fold_np, q_b_np, q_a_inv_np = build_rotors_np()
    q_fold = torch.from_numpy(q_fold_np).to(device)
    q_b = torch.from_numpy(q_b_np).to(device)
    q_a_inv = torch.from_numpy(q_a_inv_np).to(device)
    tax_vec = torch.tensor([[1.0, 1.0, ETA_TAX, ETA_TAX]], device=device, dtype=torch.float32)

    # Warmup CUDA kernels and allocator
    for _ in range(5):
        w_psi = quat_mul_torch(quat_mul_torch(q_b, nodes), q_a_inv)
        w_psi = quat_mul_torch(w_psi, q_fold) * tax_vec
        _ = torch.nn.functional.normalize(w_psi, p=2, dim=1)
    torch.cuda.synchronize(device)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iterations):
        psi = quat_mul_torch(quat_mul_torch(q_b, nodes), q_a_inv)
        psi = quat_mul_torch(psi, q_fold)
        psi = psi * tax_vec
        nodes = torch.nn.functional.normalize(psi, p=2, dim=1)
    end_event.record()
    torch.cuda.synchronize(device)

    elapsed_ms = start_event.elapsed_time(end_event)

    r_mean = torch.mean(torch.abs(nodes[:, 0])).item()
    i_mean = torch.mean(torch.abs(nodes[:, 1])).item()
    o_real = r_mean * (2.5 / S3_ABS_EXPECTATION)
    o_imag = i_mean * (1.5 / S3_ABS_EXPECTATION)
    obs_dim = (o_real * o_imag) / 0.5
    null_ledger = torch.abs(torch.mean(nodes[:, 0] + nodes[:, 1])).item()
    coherence_ratio = torch.mean(torch.hypot(nodes[:, 0], nodes[:, 1])).item()

    return {
        "device": f"GPU {device_idx} ({gpu_name})",
        "nodes": num_nodes,
        "iterations": iterations,
        "time_ms": elapsed_ms,
        "obs_dim": obs_dim,
        "null_ledger_residual": null_ledger,
        "fold_plane_coherence": coherence_ratio,
    }


def main():
    node_batches = [65_536, 100_000, 1_048_576]  # 2^16, 100k, 2^20
    iterations = 100

    print("=" * 84)
    print(f"RHC / QTE HARDWARE BENCHMARK | Lion Constant Target L = {LION_CONSTANT} | Eta Tax = {ETA_TAX:.2f}")
    print("=" * 84)

    for n in node_batches:
        print(f"\n--- Batch Size: {n:,} nodes x {iterations} iterations ---")
        cpu_res = run_cpu_benchmark(num_nodes=n, iterations=iterations)
        print(
            f"{cpu_res['device']:<34} | {cpu_res['time_ms']:8.3f} ms | "
            f"O_dim: {cpu_res['obs_dim']:.4f} | FoldCoh: {cpu_res['fold_plane_coherence']:.5f} | "
            f"NullRes: {cpu_res['null_ledger_residual']:.5f}"
        )

        if torch.cuda.is_available():
            for dev_idx in range(torch.cuda.device_count()):
                gpu_res = run_gpu_benchmark(device_idx=dev_idx, num_nodes=n, iterations=iterations)
                speedup = cpu_res["time_ms"] / max(gpu_res["time_ms"], 1e-6)
                print(
                    f"{gpu_res['device']:<34} | {gpu_res['time_ms']:8.3f} ms | "
                    f"O_dim: {gpu_res['obs_dim']:.4f} | FoldCoh: {gpu_res['fold_plane_coherence']:.5f} | "
                    f"NullRes: {gpu_res['null_ledger_residual']:.5f} | Speedup: {speedup:6.1f}x"
                )
        else:
            print("CUDA not detected — skipping GPU benchmark.")


if __name__ == "__main__":
    main()
