import itertools
import math
import torch
import torch.nn.functional as F

LION_CONSTANT = 0.99627
OBS_TARGET = 7.500
S3_ABS_EXPECTATION = 4.0 / (3.0 * math.pi)


@torch.jit.script
def fused_qte_evolve(
    nodes: torch.Tensor,
    q_b: torch.Tensor,
    q_a_inv: torch.Tensor,
    q_fold: torch.Tensor,
    tax_vec: torch.Tensor,
    iterations: int,
) -> torch.Tensor:
    """JIT-fused single-graph evolution loop minimizing Python/CUDA dispatch overhead."""
    bw, bx, by, bz = q_b[0], q_b[1], q_b[2], q_b[3]
    aw, ax, ay, az = q_a_inv[0], q_a_inv[1], q_a_inv[2], q_a_inv[3]
    fw, fx, fy, fz = q_fold[0], q_fold[1], q_fold[2], q_fold[3]
    tw, tx, ty, tz = tax_vec[0], tax_vec[1], tax_vec[2], tax_vec[3]

    for _ in range(iterations):
        w = nodes[:, 0]
        x = nodes[:, 1]
        y = nodes[:, 2]
        z = nodes[:, 3]

        # 1. Left product: t = q_b * Psi
        lw = bw * w - bx * x - by * y - bz * z
        lx = bw * x + bx * w + by * z - bz * y
        ly = bw * y - bx * z + by * w + bz * x
        lz = bw * z + bx * y - by * x + bz * w

        # 2. Right product: s = t * q_a_inv
        sw = lw * aw - lx * ax - ly * ay - lz * az
        sx = lw * ax + lx * aw + ly * az - lz * ay
        sy = lw * ay - lx * az + ly * aw + lz * ax
        sz = lw * az + lx * ay - ly * ax + lz * aw

        # 3. Fold rotor + asymmetric Eta damping
        nw = (sw * fw - sx * fx - sy * fy - sz * fz) * tw
        nx = (sw * fx + sx * fw + sy * fz - sz * fy) * tx
        ny = (sw * fy - sx * fz + sy * fw + sz * fx) * ty
        nz = (sw * fz + sx * fy - sy * fx + sz * fw) * tz

        # 4. In-register S^3 normalization
        inv_norm = torch.rsqrt(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12)
        nodes = torch.stack((nw * inv_norm, nx * inv_norm, ny * inv_norm, nz * inv_norm), dim=1)

    return nodes


def main():
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    perms_24 = torch.tensor(list(itertools.permutations(range(4))), device=device, dtype=torch.long)

    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = torch.tensor([math.cos(theta_120 / 2.0), s_120, s_120, s_120], device=device, dtype=torch.float32)
    q_a_inv = torch.tensor([math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120], device=device, dtype=torch.float32)

    # --- Part A: 10M-Node Fused Throughput Benchmark ---
    n_bench = 10_000_000
    torch.manual_seed(42)
    big_nodes = F.normalize(torch.randn((n_bench, 4), device=device, dtype=torch.float32), p=2, dim=1)
    q_fold_45 = torch.tensor([math.cos(math.radians(45.0)), math.sin(math.radians(45.0)), 0.0, 0.0], device=device)
    tax_96 = torch.tensor([1.0, 1.0, 0.96, 0.96], device=device)

    # Warmup JIT compilation
    _ = fused_qte_evolve(big_nodes[:4096], q_b, q_a_inv, q_fold_45, tax_96, 5)
    torch.cuda.synchronize(device)

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    big_out = fused_qte_evolve(big_nodes, q_b, q_a_inv, q_fold_45, tax_96, 100)
    ev1.record()
    torch.cuda.synchronize(device)
    ms_10m = ev0.elapsed_time(ev1)
    print(f"Step 4 Fused Throughput ({gpu_name}) | 10,000,000 nodes x 100 iters = {ms_10m:.2f} ms "
          f"({(1e9 / (ms_10m / 1000.0)) / 1e9:.2f} B node-steps/sec)")
    del big_nodes, big_out
    torch.cuda.empty_cache()

    # --- Part B: True Dynamical Phase Sweep (S4 measured as diagnostic readout) ---
    n_sweep = 524_288
    etas = [round(0.90 + 0.01 * k, 2) for k in range(11)]
    angles_deg = [30.0, 45.0, 60.0, 137.5]

    print(f"\nTrue Dynamical Phase Sweep | N={n_sweep:,} | 100 iters/point")
    print("-" * 92)
    print(f"{'Angle':>7} | {'Eta':>5} | {'FoldCoh':>9} | {'d(0.99627)':>10} | {'O_dim':>8} | {'d(7.500)':>8} | {'Asym(S4)':>11}")
    print("-" * 92)

    best_lion = (float("inf"), None)
    best_obs = (float("inf"), None)

    for deg in angles_deg:
        rad = math.radians(deg)
        q_fold = torch.tensor([math.cos(rad), math.sin(rad), 0.0, 0.0], device=device, dtype=torch.float32)
        for eta in etas:
            torch.manual_seed(42)
            nodes = F.normalize(torch.randn((n_sweep, 4), device=device, dtype=torch.float32), p=2, dim=1)
            tax_vec = torch.tensor([1.0, 1.0, eta, eta], device=device, dtype=torch.float32)

            out = fused_qte_evolve(nodes, q_b, q_a_inv, q_fold, tax_vec, 100)

            r_mean = torch.mean(torch.abs(out[:, 0])).item()
            i_mean = torch.mean(torch.abs(out[:, 1])).item()
            obs_dim = ((r_mean * (2.5 / S3_ABS_EXPECTATION)) * (i_mean * (1.5 / S3_ABS_EXPECTATION))) / 0.5
            fold_coh = torch.mean(torch.hypot(out[:, 0], out[:, 1])).item()

            # Diagnostic S4 QPOP readout
            qpop = F.normalize(out[:, perms_24].permute(1, 0, 2).mean(dim=0), p=2, dim=1)
            means = qpop.mean(dim=0)
            asym_s4 = (means.max() - means.min()).item()

            d_lion = abs(fold_coh - LION_CONSTANT)
            d_obs = abs(obs_dim - OBS_TARGET)
            if d_lion < best_lion[0]:
                best_lion = (d_lion, (deg, eta, fold_coh, obs_dim))
            if d_obs < best_obs[0]:
                best_obs = (d_obs, (deg, eta, fold_coh, obs_dim))

            print(
                f"{deg:6.1f}° | {eta:5.2f} | {fold_coh:9.5f} | {d_lion:10.5f} | "
                f"{obs_dim:8.4f} | {d_obs:8.4f} | {asym_s4:11.3e}"
            )

    print("-" * 92)
    print(f"Closest to Lion (0.99627): angle={best_lion[1][0]}°, eta={best_lion[1][1]:.2f} -> FoldCoh={best_lion[1][2]:.5f}")
    print(f"Closest to O_dim (7.5000): angle={best_obs[1][0]}°, eta={best_obs[1][1]:.2f} -> O_dim={best_obs[1][3]:.4f}")


if __name__ == "__main__":
    main()
