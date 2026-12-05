import math
import torch
import torch.nn.functional as F

ETA_TAX = 24.0 / 25.0


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=1)


def torus_neighbor_mix(psi_grid: torch.Tensor, lam: float) -> torch.Tensor:
    """
    2D periodic torus coupling on shape (1, 4, H, W):
    (1 - lam) * center + (lam / 4) * (up + down + left + right).
    """
    if lam <= 0.0:
        return psi_grid
    x_pad = F.pad(psi_grid, (1, 1, 1, 1), mode="circular")
    w_c = 1.0 - lam
    w_e = 0.25 * lam
    k = torch.tensor([
        [[0.0, w_e, 0.0],
         [w_e, w_c, w_e],
         [0.0, w_e, 0.0]]
    ], device=psi_grid.device, dtype=psi_grid.dtype).repeat(4, 1, 1).unsqueeze(1)
    return F.conv2d(x_pad, k, groups=4)


def run_2d_torus_impulse(device_idx: int = 0, h: int = 1024, w: int = 1024, iterations: int = 150, lam: float = 0.40):
    device = torch.device(f"cuda:{device_idx}")
    n = h * w

    # Initialize coherent background + localized point impulse at center (cy, cx)
    base_q = F.normalize(torch.tensor([[0.8, 0.4, 0.3, 0.31622777]], device=device, dtype=torch.float32), p=2, dim=1)
    grid = base_q.view(1, 4, 1, 1).expand(1, 4, h, w).clone()

    cy, cx = h // 2, w // 2
    # Point impulse: invert/twist a 3x3 core patch around (cy, cx)
    grid[:, 0, cy - 1:cy + 2, cx - 1:cx + 2] *= -1.0
    grid[:, 1, cy, cx] += 1.5
    grid = F.normalize(grid, p=2, dim=1)

    f_rad = math.radians(45.0)
    q_fold = torch.tensor([[math.cos(f_rad), math.sin(f_rad), 0.0, 0.0]], device=device, dtype=torch.float32)

    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = torch.tensor([[math.cos(theta_120 / 2.0), s_120, s_120, s_120]], device=device, dtype=torch.float32)
    q_a_inv = torch.tensor([[math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120]], device=device, dtype=torch.float32)
    tax_vec = torch.tensor([[1.0, 1.0, ETA_TAX, ETA_TAX]], device=device, dtype=torch.float32)

    # Measure initial core vs outer background deviation (1 - cos_sim to outer corner)
    corner_q = grid[:, :, 0, 0].view(1, 4)
    flat_init = grid.squeeze(0).permute(1, 2, 0).reshape(n, 4)
    init_dev = (1.0 - (flat_init * corner_q).sum(dim=1)).view(h, w)
    init_core_peak = init_dev[cy - 8:cy + 9, cx - 8:cx + 9].max().item()
    init_bg_mean = init_dev[:64, :64].mean().item()

    # Warmup
    for _ in range(3):
        m = torus_neighbor_mix(grid, lam).squeeze(0).permute(1, 2, 0).reshape(n, 4)
        p = F.normalize(quat_mul(quat_mul(q_b, m), q_a_inv) * tax_vec, p=2, dim=1)
        p = F.normalize(quat_mul(p, q_fold), p=2, dim=1)
        _ = p.view(h, w, 4).permute(2, 0, 1).unsqueeze(0)
    torch.cuda.synchronize(device)

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iterations):
        mixed = torus_neighbor_mix(grid, lam).squeeze(0).permute(1, 2, 0).reshape(n, 4)
        psi = quat_mul(quat_mul(q_b, mixed), q_a_inv)
        psi = quat_mul(psi, q_fold) * tax_vec
        psi = F.normalize(psi, p=2, dim=1)
        grid = psi.view(h, w, 4).permute(2, 0, 1).unsqueeze(0)
    ev1.record()
    torch.cuda.synchronize(device)

    flat_end = grid.squeeze(0).permute(1, 2, 0).reshape(n, 4)
    bg_q = flat_end[0:1, :]
    dev_end = (1.0 - (flat_end * bg_q).sum(dim=1)).view(h, w)

    # 2D neighbor cosine alignment (x and y directions)
    right_q = torch.roll(flat_end, shifts=-1, dims=0)
    down_q = grid.squeeze(0).permute(1, 2, 0)
    down_flat = torch.roll(down_q, shifts=-1, dims=0).reshape(n, 4)
    align_2d = 0.5 * (
        torch.mean(torch.sum(flat_end * right_q, dim=1)).item()
        + torch.mean(torch.sum(flat_end * down_flat, dim=1)).item()
    )

    core_peak_end = dev_end[cy - 8:cy + 9, cx - 8:cx + 9].max().item()
    core_mean_end = dev_end[cy - 4:cy + 5, cx - 4:cx + 5].mean().item()
    bg_mean_end = dev_end[:64, :64].mean().item()
    min_norm_sq = torch.min((flat_end * flat_end).sum(dim=1)).item()

    return {
        "ms": ev0.elapsed_time(ev1),
        "align_2d": align_2d,
        "init_core_peak": init_core_peak,
        "init_bg_mean": init_bg_mean,
        "core_peak_end": core_peak_end,
        "core_mean_end": core_mean_end,
        "bg_mean_end": bg_mean_end,
        "min_norm_sq": min_norm_sq,
    }


def run_noise_robustness(device_idx: int = 0, num_nodes: int = 1_048_576, iterations: int = 100, lam: float = 0.50):
    device = torch.device(f"cuda:{device_idx}")
    sigmas = [0.00, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

    f_rad = math.radians(45.0)
    q_fold = torch.tensor([[math.cos(f_rad), math.sin(f_rad), 0.0, 0.0]], device=device, dtype=torch.float32)
    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = torch.tensor([[math.cos(theta_120 / 2.0), s_120, s_120, s_120]], device=device, dtype=torch.float32)
    q_a_inv = torch.tensor([[math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120]], device=device, dtype=torch.float32)
    tax_vec = torch.tensor([[1.0, 1.0, ETA_TAX, ETA_TAX]], device=device, dtype=torch.float32)

    w_c = 1.0 - lam
    w_s = 0.5 * lam
    kernel = torch.tensor([[[w_s, w_c, w_s]]], device=device, dtype=torch.float32).repeat(4, 1, 1)

    results = []
    for sigma in sigmas:
        torch.manual_seed(42)
        nodes = F.normalize(torch.randn((num_nodes, 4), device=device, dtype=torch.float32), p=2, dim=1)

        for _ in range(iterations):
            x = F.pad(nodes.transpose(0, 1).unsqueeze(0), (1, 1), mode="circular")
            coupled = F.conv1d(x, kernel, groups=4).squeeze(0).transpose(0, 1)
            psi = quat_mul(quat_mul(q_b, coupled), q_a_inv)
            psi = quat_mul(psi, q_fold) * tax_vec
            if sigma > 0.0:
                psi = psi + sigma * torch.randn_like(psi)
            nodes = F.normalize(psi, p=2, dim=1)

        next_nodes = torch.roll(nodes, shifts=-1, dims=0)
        align = torch.mean(torch.sum(nodes * next_nodes, dim=1)).item()
        results.append((sigma, align))

    return results


def main():
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    dev_idx = 0
    gpu_name = torch.cuda.get_device_name(dev_idx)

    print(f"=== 2D Toroidal Spatial Mesh (1024x1024 = 1,048,576 nodes) on {gpu_name} ===")
    t_res = run_2d_torus_impulse(device_idx=dev_idx, h=1024, w=1024, iterations=150, lam=0.40)
    print(f"Runtime (150 iters): {t_res['ms']:.2f} ms | 2D NeighborAlign: {t_res['align_2d']:+.5f}")
    print(
        f"Impulse Deviation (1 - cos_sim): "
        f"Init Core Peak={t_res['init_core_peak']:.4f} (BG={t_res['init_bg_mean']:.4f}) -> "
        f"End Core Peak={t_res['core_peak_end']:.4f}, Core 9x9 Mean={t_res['core_mean_end']:.4f}, BG Mean={t_res['bg_mean_end']:.4f}"
    )
    print(f"Min ||q||^2 across grid: {t_res['min_norm_sq']:.6f}")

    print(f"\n=== Dynamic Gaussian Phase Noise Robustness (N=1,048,576, 100 iters, lambda=0.50) ===")
    n_res = run_noise_robustness(device_idx=dev_idx, num_nodes=1_048_576, iterations=100, lam=0.50)
    for sigma, align in n_res:
        status = "LOCKED (>=0.99)" if align >= 0.99 else ("PARTIAL (0.50-0.99)" if align >= 0.50 else "DECOHERED (<0.50)")
        print(f"sigma={sigma:4.2f} | NeighborAlign={align:+.5f} | {status}")


if __name__ == "__main__":
    main()
