import itertools
import math
import torch
import torch.nn.functional as F

LION_CONSTANT = 0.99627
YANG_MILLS_GAP = 0.657
OBS_TARGET = 7.500
S3_ABS_EXPECTATION = 4.0 / (3.0 * math.pi)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=1)


def s4_qpop_average(psi: torch.Tensor, perms_tensor: torch.Tensor) -> torch.Tensor:
    permuted = psi[:, perms_tensor].permute(1, 0, 2)
    return F.normalize(permuted.mean(dim=0), p=2, dim=1)


def run_sweep(device_idx: int = 0, num_nodes: int = 262_144, iterations: int = 100, seed: int = 42):
    device = torch.device(f"cuda:{device_idx}")
    gpu_name = torch.cuda.get_device_name(device_idx)

    etas = [round(0.90 + 0.01 * k, 2) for k in range(11)]  # 0.90 .. 1.00
    angles_deg = [30.0, 45.0, 60.0, 137.5]

    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = torch.tensor([[math.cos(theta_120 / 2.0), s_120, s_120, s_120]], device=device, dtype=torch.float32)
    q_a_inv = torch.tensor([[math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120]], device=device, dtype=torch.float32)
    perms_24 = torch.tensor(list(itertools.permutations(range(4))), device=device, dtype=torch.long)

    # Warmup
    torch.manual_seed(seed)
    w_nodes = F.normalize(torch.randn((num_nodes, 4), device=device, dtype=torch.float32), p=2, dim=1)
    q_fold_w = torch.tensor([[math.cos(math.radians(45.0)), math.sin(math.radians(45.0)), 0.0, 0.0]], device=device)
    tax_w = torch.tensor([[1.0, 1.0, 0.96, 0.96]], device=device)
    for _ in range(3):
        p = F.normalize(quat_mul(quat_mul(q_b, w_nodes), q_a_inv), p=2, dim=1)
        w_nodes = s4_qpop_average(F.normalize(quat_mul(p, q_fold_w) * tax_w, p=2, dim=1), perms_24)
    torch.cuda.synchronize(device)

    print(f"Step 3 Phase Sweep on {gpu_name} | N={num_nodes:,} | {iterations} iters/point")
    print("-" * 92)
    print(f"{'Angle':>7} | {'Eta':>5} | {'FoldCoh':>9} | {'d(0.99627)':>10} | {'O_dim':>8} | {'d(7.500)':>8} | {'Asym(S4)':>11}")
    print("-" * 92)

    best_lion = (float("inf"), None)
    best_obs = (float("inf"), None)

    for deg in angles_deg:
        rad = math.radians(deg)
        q_fold = torch.tensor([[math.cos(rad), math.sin(rad), 0.0, 0.0]], device=device, dtype=torch.float32)

        for eta in etas:
            torch.manual_seed(seed)
            nodes = F.normalize(torch.randn((num_nodes, 4), device=device, dtype=torch.float32), p=2, dim=1)
            tax_vec = torch.tensor([[1.0, 1.0, eta, eta]], device=device, dtype=torch.float32)

            for _ in range(iterations):
                psi = quat_mul(quat_mul(q_b, nodes), q_a_inv)
                psi = F.normalize(quat_mul(psi, q_fold) * tax_vec, p=2, dim=1)
                nodes = s4_qpop_average(psi, perms_24)

            r_mean = torch.mean(torch.abs(nodes[:, 0])).item()
            i_mean = torch.mean(torch.abs(nodes[:, 1])).item()
            obs_dim = ((r_mean * (2.5 / S3_ABS_EXPECTATION)) * (i_mean * (1.5 / S3_ABS_EXPECTATION))) / 0.5
            fold_coh = torch.mean(torch.hypot(nodes[:, 0], nodes[:, 1])).item()
            means = nodes.mean(dim=0)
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
    if torch.cuda.is_available():
        run_sweep(device_idx=0)
    else:
        print("CUDA not available.")
