import itertools
import math
import torch
import torch.nn.functional as F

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


def s4_qpop_average(psi: torch.Tensor, perms_tensor: torch.Tensor) -> torch.Tensor:
    """
    Averages psi (N, 4) across all 24 S_4 component permutations,
    then re-projects onto the unit 3-sphere S^3.
    """
    # perms_tensor shape: (24, 4) -> permuted shape: (24, N, 4)
    permuted = psi[:, perms_tensor].permute(1, 0, 2)
    avg = permuted.mean(dim=0)
    return F.normalize(avg, p=2, dim=1)


def sector_asymmetry(psi: torch.Tensor) -> float:
    """Measures spread across the 4 component means [mean(w), mean(x), mean(y), mean(z)]."""
    means = psi.mean(dim=0)
    return (means.max() - means.min()).item()


def run_qpop_test(device_idx: int = 0, num_nodes: int = 1_048_576, iterations: int = 100, seed: int = 42):
    device = torch.device(f"cuda:{device_idx}")
    torch.manual_seed(seed)

    # Inject an explicit sector asymmetry across the 4 axes before S^3 normalization
    bias = torch.tensor([[0.40, -0.25, 0.15, -0.30]], device=device, dtype=torch.float32)
    nodes = torch.randn((num_nodes, 4), device=device, dtype=torch.float32) + bias
    nodes = F.normalize(nodes, p=2, dim=1)

    f_rad = math.radians(45.0)
    q_fold = torch.tensor([[math.cos(f_rad), math.sin(f_rad), 0.0, 0.0]], device=device, dtype=torch.float32)

    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    q_b = torch.tensor([[math.cos(theta_120 / 2.0), s_120, s_120, s_120]], device=device, dtype=torch.float32)
    q_a_inv = torch.tensor([[math.cos(theta_120 / 2.0), -s_120, -s_120, -s_120]], device=device, dtype=torch.float32)
    tax_vec = torch.tensor([[1.0, 1.0, ETA_TAX, ETA_TAX]], device=device, dtype=torch.float32)

    perms_24 = torch.tensor(list(itertools.permutations(range(4))), device=device, dtype=torch.long)

    # Warmup
    for _ in range(3):
        w_psi = quat_mul(quat_mul(q_b, nodes), q_a_inv)
        w_psi = F.normalize(quat_mul(w_psi, q_fold) * tax_vec, p=2, dim=1)
        _ = s4_qpop_average(w_psi, perms_24)
    torch.cuda.synchronize(device)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    start_ev.record()
    for _ in range(iterations):
        psi = quat_mul(quat_mul(q_b, nodes), q_a_inv)
        psi = F.normalize(quat_mul(psi, q_fold) * tax_vec, p=2, dim=1)
        nodes = s4_qpop_average(psi, perms_24)
    end_ev.record()
    torch.cuda.synchronize(device)

    # Compare un-averaged vs S_4 averaged asymmetry on the final step
    raw_step = F.normalize(quat_mul(quat_mul(q_b, nodes), q_a_inv) * tax_vec, p=2, dim=1)
    qpop_step = s4_qpop_average(raw_step, perms_24)

    return {
        "ms": start_ev.elapsed_time(end_ev),
        "asym_raw": sector_asymmetry(raw_step),
        "asym_qpop": sector_asymmetry(qpop_step),
        "fold_coh": torch.mean(torch.hypot(qpop_step[:, 0], qpop_step[:, 1])).item(),
    }


def main():
    if not torch.cuda.is_available():
        print("No CUDA GPU available.")
        return

    print("Step 2 S_4 QPOP Symmetry Test | N=1,048,576 | 100 iters | float32 eps ~ 1.19e-7")
    for dev_idx in range(torch.cuda.device_count()):
        res = run_qpop_test(device_idx=dev_idx)
        print(
            f"GPU {dev_idx} ({torch.cuda.get_device_name(dev_idx)}) | {res['ms']:7.2f} ms | "
            f"Asym(raw)={res['asym_raw']:.6e} -> Asym(S4)={res['asym_qpop']:.6e} | "
            f"FoldCoh={res['fold_coh']:.5f}"
        )


if __name__ == "__main__":
    main()
