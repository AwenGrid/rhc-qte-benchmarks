import math
import torch
import torch.nn.functional as F

LION_CONSTANT = 0.99627
ETA_TAX = 24.0 / 25.0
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


def ring_neighbor_mix(psi: torch.Tensor, lam: float) -> torch.Tensor:
    """1D periodic ring coupling: (1 - lam)*psi[k] + (lam/2)*(psi[k-1] + psi[k+1])."""
    if lam <= 0.0:
        return psi
    # psi shape: (N, 4) -> (1, 4, N) for circular conv1d
    x = psi.transpose(0, 1).unsqueeze(0)
    x_pad = F.pad(x, (1, 1), mode="circular")
    # Kernel weight for [k-1, k, k+1] per channel
    w_center = 1.0 - lam
    w_side = 0.5 * lam
    kernel = torch.tensor([[[w_side, w_center, w_side]]], device=psi.device, dtype=psi.dtype).repeat(4, 1, 1)
    mixed = F.conv1d(x_pad, kernel, groups=4)
    return mixed.squeeze(0).transpose(0, 1)


def run_ring_sim(
    device_idx: int = 0,
    num_nodes: int = 1_048_576,
    iterations: int = 100,
    coupling_lambda: float = 0.25,
    fold_deg: float = 45.0,
    eta: float = ETA_TAX,
    seed: int = 42,
):
    device = torch.device(f"cuda:{device_idx}")
    torch.manual_seed(seed)

    nodes = torch.randn((num_nodes, 4), device=device, dtype=torch.float32)
    nodes = F.normalize(nodes, p=2, dim=1)

    f_rad = math.radians(fold_deg)
    q_fold = torch.tensor([[math.cos(f_rad), math.sin(f_rad), 0.0, 0.0]], device=device, dtype=torch.float32)

    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = torch.tensor([[math.cos(theta_120 / 2.0), s_120, s_120, s_120]], device=device, dtype=torch.float32)
    q_a_inv = torch.tensor([[math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120]], device=device, dtype=torch.float32)
    tax_vec = torch.tensor([[1.0, 1.0, eta, eta]], device=device, dtype=torch.float32)

    # Warmup
    for _ in range(3):
        coupled = ring_neighbor_mix(nodes, coupling_lambda)
        psi = quat_mul(quat_mul(q_b, coupled), q_a_inv)
        psi = quat_mul(psi, q_fold) * tax_vec
        _ = F.normalize(psi, p=2, dim=1)
    torch.cuda.synchronize(device)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    start_ev.record()
    for _ in range(iterations):
        coupled = ring_neighbor_mix(nodes, coupling_lambda)
        psi = quat_mul(quat_mul(q_b, coupled), q_a_inv)
        psi = quat_mul(psi, q_fold)
        psi = psi * tax_vec
        nodes = F.normalize(psi, p=2, dim=1)
    end_ev.record()
    torch.cuda.synchronize(device)

    elapsed_ms = start_ev.elapsed_time(end_ev)

    # Neighbor cosine alignment on S^3 (1.0 = locked ring, ~0.0 = uncorrelated)
    next_nodes = torch.roll(nodes, shifts=-1, dims=0)
    neighbor_align = torch.mean(torch.sum(nodes * next_nodes, dim=1)).item()

    r_mean = torch.mean(torch.abs(nodes[:, 0])).item()
    i_mean = torch.mean(torch.abs(nodes[:, 1])).item()
    obs_dim = ((r_mean * (2.5 / S3_ABS_EXPECTATION)) * (i_mean * (1.5 / S3_ABS_EXPECTATION))) / 0.5
    fold_coh = torch.mean(torch.hypot(nodes[:, 0], nodes[:, 1])).item()

    return {
        "ms": elapsed_ms,
        "neighbor_align": neighbor_align,
        "obs_dim": obs_dim,
        "fold_coh": fold_coh,
    }


def main():
    if not torch.cuda.is_available():
        print("No CUDA GPU available.")
        return

    num_nodes = 1_048_576
    lambdas = [0.0, 0.1, 0.3, 0.5]
    print(f"Step 1 Ring Coupling Sweep | N={num_nodes:,} | 100 iters | eta={ETA_TAX:.2f} | L_target={LION_CONSTANT}")
    for dev_idx in range(torch.cuda.device_count()):
        print(f"\n=== GPU {dev_idx}: {torch.cuda.get_device_name(dev_idx)} ===")
        for lam in lambdas:
            res = run_ring_sim(device_idx=dev_idx, num_nodes=num_nodes, iterations=100, coupling_lambda=lam)
            print(
                f"lambda={lam:4.2f} | {res['ms']:7.2f} ms | "
                f"NeighborAlign={res['neighbor_align']:+.5f} | "
                f"O_dim={res['obs_dim']:.4f} | FoldCoh={res['fold_coh']:.5f}"
            )


if __name__ == "__main__":
    main()
