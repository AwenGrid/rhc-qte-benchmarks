import math
import torch
import torch.nn.functional as F

# ==============================================================================
# RHC / QTE — 2D Toroidal Skyrmion / Vorticity Trapping & Lion Invariant Hunt
# ==============================================================================
# Architecture:
#   - Mesh shape: (H, W, 4) unit quaternions [w, x, y, z] on T^2 x S^3
#   - Spatial rolls fixed strictly to dims=0 (y) and dims=1 (x)
#   - Seed: Topological hedgehog/vortex knot (Q = 1) transitioning smoothly from
#           pure imaginary core (0, cos(phi), sin(phi), 0) -> vacuum (1, 0, 0, 0)
#   - Non-linear Skyrme / Vorticity commutator: +kappa * [d_x Psi, d_y Psi]
#   - RHC Pipeline: 120-deg adjoint permutation + 137.5-deg Golden Angle fold +
#                   asymmetric Dedekind Eta tax (eta = 24/25 = 0.96) + S^3 norm
#   - Execution: Single-pass NVRTC Fused float4 CUDA C++ kernel + TorchScript
#                spatial-roll verification (with auto torch.compile probe)
# ==============================================================================

LION_CONSTANT = 0.99627
ETA_TAX = 24.0 / 25.0
GOLDEN_ANGLE_DEG = 137.5
OBS_TARGET = 7.500
S3_ABS_EXPECTATION = 4.0 / (3.0 * math.pi)


CUDA_SKYRME_KERNEL_SRC = r'''
extern "C" __global__ void qte_skyrmion_fused_step(
    const float* __restrict__ psi_in,
    float* __restrict__ psi_out,
    int H, int W,
    double d_lam, double d_kappa,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;

    float lam = (float)d_lam, kappa = (float)d_kappa;
    float bw = (float)d_bw, bx = (float)d_bx, by = (float)d_by, bz = (float)d_bz;
    float aw = (float)d_aw, ax = (float)d_ax, ay = (float)d_ay, az = (float)d_az;
    float fw = (float)d_fw, fx = (float)d_fx, eta = (float)d_eta;

    int y = idx / W;
    int x = idx - y * W;

    // Periodic toroidal boundary indices on T^2 (dims 0 and 1)
    int ym = (y == 0) ? (H - 1) : (y - 1);
    int yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1);
    int xp = (x == W - 1) ? 0 : (x + 1);

    // Coalesced float4 loads: (.x = w, .y = x_i, .z = y_j, .w = z_k)
    const float4* grid = reinterpret_cast<const float4*>(psi_in);
    float4 c  = grid[y * W + x];
    float4 up = grid[ym * W + x];
    float4 dn = grid[yp * W + x];
    float4 lf = grid[y * W + xm];
    float4 rt = grid[y * W + xp];

    // Central spatial finite differences: d_x Psi, d_y Psi
    float d_xi = 0.5f * (rt.y - lf.y);
    float d_xj = 0.5f * (rt.z - lf.z);
    float d_xk = 0.5f * (rt.w - lf.w);

    float d_yi = 0.5f * (dn.y - up.y);
    float d_yj = 0.5f * (dn.z - up.z);
    float d_yk = 0.5f * (dn.w - up.w);

    // Quaternionic spatial commutator: [d_x Psi, d_y Psi] = (0, 2 * (d_x_vec x d_y_vec))
    float comm_i = 2.0f * (d_xj * d_yk - d_xk * d_yj);
    float comm_j = 2.0f * (d_xk * d_yi - d_xi * d_yk);
    float comm_k = 2.0f * (d_xi * d_yj - d_xj * d_yi);

    // 5-point toroidal diffusive stencil + non-linear Skyrme vorticity lift
    float wc = 1.0f - lam;
    float wn = 0.25f * lam;
    float mw = wc * c.x + wn * (up.x + dn.x + lf.x + rt.x);
    float mx = wc * c.y + wn * (up.y + dn.y + lf.y + rt.y) + kappa * comm_i;
    float my = wc * c.z + wn * (up.z + dn.z + lf.z + rt.z) + kappa * comm_j;
    float mz = wc * c.w + wn * (up.w + dn.w + lf.w + rt.w) + kappa * comm_k;

    // 1. Left Hamilton product: l = q_b * mixed
    float lw = bw * mw - bx * mx - by * my - bz * mz;
    float lx = bw * mx + bx * mw + by * mz - bz * my;
    float ly = bw * my - bx * mz + by * mw + bz * mx;
    float lz = bw * mz + bx * my - by * mx + bz * mw;

    // 2. Right Hamilton product: s = l * q_a_inv (120-deg cyclic adjoint permutation)
    float sw = lw * aw - lx * ax - ly * ay - lz * az;
    float sx = lw * ax + lx * aw + ly * az - lz * ay;
    float sy = lw * ay - lx * az + ly * aw + lz * ax;
    float sz = lw * az + lx * ay - ly * ax + lz * aw;

    // 3. Golden Angle Clifford Fold F = (fw, fx, 0, 0) + Asymmetric Dedekind Eta Tax
    float nw = sw * fw - sx * fx;
    float nx = sw * fx + sx * fw;
    float ny = (sy * fw + sz * fx) * eta;
    float nz = (sz * fw - sy * fx) * eta;

    // 4. S^3 Unit Manifold Projection
    float inv_n = rsqrtf(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12f);
    reinterpret_cast<float4*>(psi_out)[idx] = make_float4(
        nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n
    );
}
'''


def skyrmion_step_pytorch_impl(
    psi: torch.Tensor,
    q_b: torch.Tensor,
    q_a_inv: torch.Tensor,
    q_fold: torch.Tensor,
    tax_vec: torch.Tensor,
    lam: float,
    kappa: float,
) -> torch.Tensor:
    """
    Reference 2D toroidal Skyrme + RHC step on shape (H, W, 4).
    All spatial rolls operate strictly on spatial dimensions dims=0 (y) and dims=1 (x).
    """
    up = torch.roll(psi, shifts=1, dims=0)
    dn = torch.roll(psi, shifts=-1, dims=0)
    lf = torch.roll(psi, shifts=1, dims=1)
    rt = torch.roll(psi, shifts=-1, dims=1)

    dx = 0.5 * (rt - lf)
    dy = 0.5 * (dn - up)

    # [d_x Psi, d_y Psi] = d_x Psi * d_y Psi - d_y Psi * d_x Psi = (0, 2 * (dx_vec x dy_vec))
    comm_w = torch.zeros_like(dx[:, :, 0])
    comm_x = 2.0 * (dx[:, :, 2] * dy[:, :, 3] - dx[:, :, 3] * dy[:, :, 2])
    comm_y = 2.0 * (dx[:, :, 3] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 3])
    comm_z = 2.0 * (dx[:, :, 1] * dy[:, :, 2] - dx[:, :, 2] * dy[:, :, 1])
    comm = torch.stack((comm_w, comm_x, comm_y, comm_z), dim=-1)

    mixed = (1.0 - lam) * psi + 0.25 * lam * (up + dn + lf + rt) + kappa * comm

    mw, mx, my, mz = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2], mixed[:, :, 3]
    bw, bx, by, bz = q_b[0], q_b[1], q_b[2], q_b[3]
    aw, ax, ay, az = q_a_inv[0], q_a_inv[1], q_a_inv[2], q_a_inv[3]
    fw, fx = q_fold[0], q_fold[1]
    eta = tax_vec[2]

    lw = bw * mw - bx * mx - by * my - bz * mz
    lx = bw * mx + bx * mw + by * mz - bz * my
    ly = bw * my - bx * mz + by * mw + bz * mx
    lz = bw * mz + bx * my - by * mx + bz * mw

    sw = lw * aw - lx * ax - ly * ay - lz * az
    sx = lw * ax + lx * aw + ly * az - lz * ay
    sy = lw * ay - lx * az + ly * aw + lz * ax
    sz = lw * az + lx * ay - ly * ax + lz * aw

    nw = sw * fw - sx * fx
    nx = sw * fx + sx * fw
    ny = (sy * fw + sz * fx) * eta
    nz = (sz * fw - sy * fx) * eta

    inv_n = torch.rsqrt(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12)
    return torch.stack((nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n), dim=-1)


skyrmion_step_jit = torch.jit.script(skyrmion_step_pytorch_impl)


def build_rhc_rotors(fold_deg: float = GOLDEN_ANGLE_DEG, eta: float = ETA_TAX):
    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    bw, bx, by, bz = math.cos(theta_120 / 2.0), s_120, s_120, s_120
    aw, ax, ay, az = bw, -bx, -by, -bz
    f_rad = math.radians(fold_deg)
    fw, fx = math.cos(f_rad), math.sin(f_rad)
    return (bw, bx, by, bz), (aw, ax, ay, az), (fw, fx), eta


def init_topological_hedgehog(
    h: int,
    w: int,
    r_core: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Seeds a Q = 1 topological hedgehog/vortex knot on (H, W, 4), centered on the
    dual plaquette (H/2 - 0.5, W/2 - 0.5) to avoid coordinate singularity:
      - r -> 0      : alpha -> pi/2  => pure imaginary core (0, cos(phi), sin(phi), 0)
      - r >= R_core : alpha = 0      => scalar vacuum (1, 0, 0, 0)
    """
    yy = torch.arange(h, device=device, dtype=torch.float32) - (h / 2.0 - 0.5)
    xx = torch.arange(w, device=device, dtype=torch.float32) - (w / 2.0 - 0.5)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")

    r = torch.hypot(grid_x, grid_y)
    phi = torch.atan2(grid_y, grid_x)

    # Smooth C^1 cosine-squared interpolation from pi/2 (core) to 0 (vacuum)
    u = torch.clamp(r / r_core, max=1.0)
    alpha = 0.5 * math.pi * (0.5 * (1.0 + torch.cos(math.pi * u)))

    psi = torch.stack(
        (
            torch.cos(alpha),
            torch.sin(alpha) * torch.cos(phi),
            torch.sin(alpha) * torch.sin(phi),
            torch.zeros_like(r),
        ),
        dim=-1,
    ).contiguous()
    return F.normalize(psi, p=2, dim=-1).contiguous()


def compute_loop_winding_q(psi: torch.Tensor) -> float:
    """
    Computes discrete topological phase winding Q around the equatorial ring
    r_eq where ||Im(Phi)||_2 is maximal in the co-moving vacuum frame
    Phi = Psi * conj(Psi_bg). Returns 0.0 if core amplitude has flattened (<0.05).
    """
    h, w, _ = psi.shape
    cy, cx = h // 2, w // 2
    bg = psi[0, 0]
    bw, bx, by, bz = bg[0], -bg[1], -bg[2], -bg[3]
    px = psi[:, :, 0] * bx + psi[:, :, 1] * bw + psi[:, :, 2] * bz - psi[:, :, 3] * by
    py = psi[:, :, 0] * by - psi[:, :, 1] * bz + psi[:, :, 2] * bw + psi[:, :, 3] * bx
    pz = psi[:, :, 0] * bz + psi[:, :, 1] * by - psi[:, :, 2] * bx + psi[:, :, 3] * bw

    # Locate active equatorial radius r_eq in [2, 32] along +x/+y cross-section
    im_norm = torch.sqrt(px * px + py * py + pz * pz)
    max_im = im_norm[cy - 32:cy + 32, cx - 32:cx + 32].max().item()
    if max_im < 0.05:
        return 0.0

    radial_prof = 0.25 * (
        im_norm[cy, cx + 1:cx + 25]
        + im_norm[cy, cx - 24:cx].flip(0)
        + im_norm[cy + 1:cy + 25, cx]
        + im_norm[cy - 24:cy, cx].flip(0)
    )
    r = int(torch.argmax(radial_prof).item()) + 1
    r = max(2, min(r, 24))

    top = slice(cx - r, cx + r)
    right = slice(cy - r, cy + r)
    pts_x = torch.cat([
        px[cy - r, top],
        px[right, cx + r],
        px[cy + r, cx - r + 1:cx + r + 1].flip(0),
        px[cy - r + 1:cy + r + 1, cx - r].flip(0),
    ])
    pts_y = torch.cat([
        py[cy - r, top],
        py[right, cx + r],
        py[cy + r, cx - r + 1:cx + r + 1].flip(0),
        py[cy - r + 1:cy + r + 1, cx - r].flip(0),
    ])
    pts_z = torch.cat([
        pz[cy - r, top],
        pz[right, cx + r],
        pz[cy + r, cx - r + 1:cx + r + 1].flip(0),
        pz[cy - r + 1:cy + r + 1, cx - r].flip(0),
    ])

    vec3 = torch.stack([pts_x, pts_y, pts_z], dim=-1)
    cov = vec3.T @ vec3
    _, eigvecs = torch.linalg.eigh(cov)
    plane = vec3 @ eigvecs[:, 1:3]
    angles = torch.atan2(plane[:, 1], plane[:, 0])
    d_ang = torch.atan2(
        torch.sin(torch.roll(angles, -1, dims=0) - angles),
        torch.cos(torch.roll(angles, -1, dims=0) - angles),
    )
    return abs(d_ang.sum().item()) / (2.0 * math.pi)


def evaluate_torus_telemetry(psi: torch.Tensor, core_box_half: int = 32) -> dict:
    """Computes core deviation, global spatial alignment (dims 0 & 1), and RHC metrics."""
    h, w, _ = psi.shape
    cy, cx = h // 2, w // 2

    # Instantaneous far-field vacuum reference at outer corner (0, 0)
    bg_q = psi[0, 0]
    dev = 1.0 - torch.sum(psi * bg_q, dim=-1)

    core_patch = dev[cy - core_box_half:cy + core_box_half, cx - core_box_half:cx + core_box_half]
    core_peak = core_patch.max().item()
    core_9x9 = dev[cy - 4:cy + 5, cx - 4:cx + 5].mean().item()
    bg_mean = dev[:64, :64].mean().item()
    active_frac = (dev > 0.10).float().mean().item()

    # Fixed 2D spatial neighbor cosine alignment along dims=1 (x) and dims=0 (y)
    right_q = torch.roll(psi, shifts=-1, dims=1)
    down_q = torch.roll(psi, shifts=-1, dims=0)
    align_x = torch.sum(psi * right_q, dim=-1).mean().item()
    align_y = torch.sum(psi * down_q, dim=-1).mean().item()
    neighbor_align = 0.5 * (align_x + align_y)

    # Global macroscopic order parameter ||<Psi>||_2 on T^2
    global_coh = torch.linalg.norm(psi.mean(dim=(0, 1))).item()

    # Fold-plane coherence and Observer Coordinate O_dim
    fold_coh = torch.hypot(psi[:, :, 0], psi[:, :, 1]).mean().item()
    r_mean = psi[:, :, 0].abs().mean().item()
    i_mean = psi[:, :, 1].abs().mean().item()
    obs_dim = ((r_mean * (2.5 / S3_ABS_EXPECTATION)) * (i_mean * (1.5 / S3_ABS_EXPECTATION))) / 0.5

    min_norm_sq = torch.sum(psi * psi, dim=-1).min().item()
    winding_q = compute_loop_winding_q(psi)

    return {
        "core_peak": core_peak,
        "core_9x9": core_9x9,
        "bg_mean": bg_mean,
        "active_frac": active_frac,
        "neighbor_align": neighbor_align,
        "global_coh": global_coh,
        "fold_coh": fold_coh,
        "obs_dim": obs_dim,
        "min_norm_sq": min_norm_sq,
        "winding_q": winding_q,
    }


def get_StepCompiler(device: torch.device):
    """
    Probes torch.compile (Inductor/Triton) first; falls back cleanly to TorchScript
    for the PyTorch roll reference alongside the NVRTC fused float4 CUDA kernel.
    """
    probe = torch.ones((16, 16, 4), device=device, dtype=torch.float32)
    qb = torch.tensor([0.5, 0.5, 0.5, 0.5], device=device)
    qa = torch.tensor([0.5, -0.5, -0.5, -0.5], device=device)
    qf = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
    tv = torch.tensor([1.0, 1.0, 0.96, 0.96], device=device)
    try:
        compiled_fn = torch.compile(skyrmion_step_pytorch_impl)
        _ = compiled_fn(probe, qb, qa, qf, tv, 0.25, 1.25)
        return compiled_fn, "torch.compile (Inductor)"
    except Exception:
        _ = skyrmion_step_jit(probe, qb, qa, qf, tv, 0.25, 1.25)
        return skyrmion_step_jit, "TorchScript (@torch.jit.script)"


def run_fused_cuda_evolution(
    kernel,
    psi_init: torch.Tensor,
    iterations: int,
    lam: float,
    kappa: float,
    fold_deg: float = GOLDEN_ANGLE_DEG,
    eta: float = ETA_TAX,
    checkpoints: tuple = (),
):
    device = psi_init.device
    h, w, _ = psi_init.shape
    n = h * w
    threads = 256
    blocks = (n + threads - 1) // threads

    (bw, bx, by, bz), (aw, ax, ay, az), (fw, fx), eta_val = build_rhc_rotors(fold_deg, eta)
    psi_a = psi_init.clone().contiguous()
    psi_b = torch.empty_like(psi_a)

    history = {}
    if 0 in checkpoints:
        history[0] = evaluate_torus_telemetry(psi_a)

    # Warmup (boost GPU clocks to steady P0 state before timing)
    for _ in range(20):
        kernel(
            (blocks, 1, 1), (threads, 1, 1),
            (psi_a, psi_b, h, w, lam, kappa, bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta_val),
        )
    torch.cuda.synchronize(device)

    psi_a = psi_init.clone().contiguous()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    ev0.record()
    for step in range(1, iterations + 1):
        kernel(
            (blocks, 1, 1), (threads, 1, 1),
            (psi_a, psi_b, h, w, lam, kappa, bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta_val),
        )
        psi_a, psi_b = psi_b, psi_a
        if step in checkpoints:
            torch.cuda.synchronize(device)
            history[step] = evaluate_torus_telemetry(psi_a)
    ev1.record()
    torch.cuda.synchronize(device)

    elapsed_ms = ev0.elapsed_time(ev1)
    final_metrics = history.get(iterations) or evaluate_torus_telemetry(psi_a)
    return psi_a, elapsed_ms, final_metrics, history


def main():
    if not torch.cuda.is_available():
        print("CUDA GPU not available.")
        return

    print("=" * 100)
    print(
        f"RHC / QTE — 2D TOROIDAL SKYRMION TRAPPING & LION INVARIANT HUNT\n"
        f"Target Lion Constant L = {LION_CONSTANT} | Golden Angle = {GOLDEN_ANGLE_DEG}° | "
        f"Dedekind Eta = {ETA_TAX:.2f}"
    )
    print("=" * 100)

    # Compile single-pass NVRTC float4 CUDA kernel
    cuda_kernel = torch.cuda._compile_kernel(CUDA_SKYRME_KERNEL_SRC, "qte_skyrmion_fused_step")

    # --------------------------------------------------------------------------
    # PART 1: Kernel Verification & Multi-GPU Throughput (1024x1024 & 2048x2048)
    # --------------------------------------------------------------------------
    dev0 = torch.device("cuda:0")
    py_step_fn, py_backend_name = get_StepCompiler(dev0)

    # 1-step numerical parity check between PyTorch roll(dims=0,1) and Fused CUDA
    psi_test = init_topological_hedgehog(256, 256, r_core=24.0, device=dev0)
    (bw, bx, by, bz), (aw, ax, ay, az), (fw, fx), _ = build_rhc_rotors()
    qb_t = torch.tensor([bw, bx, by, bz], device=dev0, dtype=torch.float32)
    qa_t = torch.tensor([aw, ax, ay, az], device=dev0, dtype=torch.float32)
    qf_t = torch.tensor([fw, fx, 0.0, 0.0], device=dev0, dtype=torch.float32)
    tv_t = torch.tensor([1.0, 1.0, ETA_TAX, ETA_TAX], device=dev0, dtype=torch.float32)

    out_py = py_step_fn(psi_test, qb_t, qa_t, qf_t, tv_t, 0.40, 2.00)
    out_cu = torch.empty_like(psi_test)
    cuda_kernel(
        ((256 * 256 + 255) // 256, 1, 1), (256, 1, 1),
        (psi_test, out_cu, 256, 256, 0.40, 2.00, bw, bx, by, bz, aw, ax, ay, az, fw, fx, ETA_TAX),
    )
    torch.cuda.synchronize(dev0)
    max_diff = (out_py - out_cu).abs().max().item()
    init_q = compute_loop_winding_q(psi_test)
    print(f"\n[Verification] Initial Hedgehog Winding Q = {init_q:.4f} (Target Q = 1.0000)")
    print(f"[Verification] PyTorch Backend: {py_backend_name} + NVRTC Fused float4 CUDA C++")
    print(f"[Verification] Single-Step Parity max|PyTorch(dims=0,1) - FusedCUDA| = {max_diff:.3e}")

    print("\n--- Part 1: 500-Iteration Fused Kernel Throughput (1024x1024 vs 2048x2048) ---")
    for dev_idx in range(torch.cuda.device_count()):
        dev = torch.device(f"cuda:{dev_idx}")
        gname = torch.cuda.get_device_name(dev_idx)
        with torch.cuda.device(dev):
            kern_dev = torch.cuda._compile_kernel(CUDA_SKYRME_KERNEL_SRC, "qte_skyrmion_fused_step")
            for side in (1024, 2048):
                psi0 = init_topological_hedgehog(side, side, r_core=32.0, device=dev)
                _, ms_cu, met, _ = run_fused_cuda_evolution(
                    kern_dev, psi0, iterations=500, lam=0.40, kappa=2.00
                )
                gsteps_s = (side * side * 500) / (ms_cu / 1000.0) / 1e9
                print(
                    f"GPU {dev_idx} ({gname:<26}) | {side}x{side} ({side*side:>9,} nodes) x 500 | "
                    f"Fused CUDA: {ms_cu:7.2f} ms ({gsteps_s:5.2f} B node-steps/s) | "
                    f"min||q||^2={met['min_norm_sq']:.6f}"
                )

    # Compare against PyTorch roll(dims=0,1) TorchScript runtime on GPU 0 (1024x1024 x 500)
    psi_py = init_topological_hedgehog(1024, 1024, r_core=32.0, device=dev0)
    for _ in range(3):
        psi_py = py_step_fn(psi_py, qb_t, qa_t, qf_t, tv_t, 0.40, 2.00)
    torch.cuda.synchronize(dev0)
    psi_py = init_topological_hedgehog(1024, 1024, r_core=32.0, device=dev0)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(500):
        psi_py = py_step_fn(psi_py, qb_t, qa_t, qf_t, tv_t, 0.40, 2.00)
    ev1.record()
    torch.cuda.synchronize(dev0)
    ms_py = ev0.elapsed_time(ev1)
    print(
        f"GPU 0 ({py_backend_name:<26}) | 1024x1024 (1,048,576 nodes) x 500 | "
        f"Roll Kernel: {ms_py:7.2f} ms ({(1024*1024*500)/(ms_py/1000.0)/1e9:5.2f} B node-steps/s)"
    )

    # --------------------------------------------------------------------------
    # PART 2: 500-Iteration Core Survival Trajectory (Diffusive vs Trapped Knot)
    # --------------------------------------------------------------------------
    checkpoints = (0, 50, 100, 150, 200, 300, 400, 500)
    regimes = [
        ("Control: Diffusive Flattening (R=16, lam=0.40, kappa=0.00)", 16.0, 0.40, 0.00),
        ("Critical Soliton Lock (R=32, lam=0.40, kappa=2.00, chi=5.0)", 32.0, 0.40, 2.00),
        ("Stationary Soliton Lock (R=64, lam=0.25, kappa=1.25, chi=5.0)", 64.0, 0.25, 1.25),
        ("Lion Vorticity Regime (R=64, lam=0.25, kappa=2.00, Lost-2)", 64.0, 0.25, 2.00),
    ]

    print("\n--- Part 2: 500-Iteration Core Deviation & Topological Survival Telemetry (1024x1024) ---")
    for label, r_c, lam_v, kap_v in regimes:
        print(f"\n>> {label}")
        print(
            f"{'Step':>5} | {'CorePeak':>8} | {'Core9x9':>8} | {'BGMean':>8} | "
            f"{'WindingQ':>8} | {'NeighAlign':>10} | {'GlobCoh':>9} | {'FoldCoh':>8}"
        )
        print("-" * 88)
        psi0 = init_topological_hedgehog(1024, 1024, r_core=r_c, device=dev0)
        _, _, _, hist = run_fused_cuda_evolution(
            cuda_kernel, psi0, iterations=500, lam=lam_v, kappa=kap_v, checkpoints=checkpoints
        )
        for st in checkpoints:
            m = hist[st]
            print(
                f"{st:5d} | {m['core_peak']:8.4f} | {m['core_9x9']:8.4f} | {m['bg_mean']:8.6f} | "
                f"{m['winding_q']:8.4f} | {m['neighbor_align']:10.6f} | {m['global_coh']:9.6f} | {m['fold_coh']:8.5f}"
            )

    # --------------------------------------------------------------------------
    # PART 3: Phase Transition & Lion Constant (L = 0.99627) Sweep at 500 Iters
    # --------------------------------------------------------------------------
    print("\n--- Part 3A: Skyrme Coupling Sweep (1024x1024, R_core=64, lam=0.25, 500 iters) ---")
    print(
        f"{'Kappa':>6} | {'Chi=k/l':>7} | {'CorePeak':>8} | {'WindingQ':>8} | "
        f"{'NeighAlign':>10} | {'|Al - L|':>9} | {'GlobCoh':>9} | {'|Gl - L|':>9} | {'Status'}"
    )
    print("-" * 98)
    kappas_a = [0.00, 0.50, 1.00, 1.20, 1.25, 1.50, 1.80, 1.95, 2.00, 2.02, 2.05, 2.25]
    best_align_hit = (float("inf"), None)
    best_glob_hit = (float("inf"), None)

    psi0_64 = init_topological_hedgehog(1024, 1024, r_core=64.0, device=dev0)
    for kap in kappas_a:
        _, _, m, _ = run_fused_cuda_evolution(cuda_kernel, psi0_64, iterations=500, lam=0.25, kappa=kap)
        d_al = abs(m["neighbor_align"] - LION_CONSTANT)
        d_gl = abs(m["global_coh"] - LION_CONSTANT)
        if d_al < best_align_hit[0]:
            best_align_hit = (d_al, (kap, m["neighbor_align"], m["core_peak"]))
        if d_gl < best_glob_hit[0]:
            best_glob_hit = (d_gl, (kap, m["global_coh"], m["core_peak"]))
        status = "TRAPPED SOLITON" if m["core_peak"] > 1.5 else "DIFFUSIVE DECAY"
        print(
            f"{kap:6.2f} | {kap/0.25:7.2f} | {m['core_peak']:8.4f} | {m['winding_q']:8.4f} | "
            f"{m['neighbor_align']:10.6f} | {d_al:9.6f} | {m['global_coh']:9.6f} | {d_gl:9.6f} | {status}"
        )

    print("\n--- Part 3B: Sharp Core-Survival Threshold (1024x1024, R_core=16, lam=0.40, 500 iters) ---")
    print(
        f"{'Kappa':>6} | {'Chi=k/l':>7} | {'CorePeak':>8} | {'WindingQ':>8} | "
        f"{'NeighAlign':>10} | {'|Al - L|':>9} | {'GlobCoh':>9} | {'|Gl - L|':>9} | {'Status'}"
    )
    print("-" * 98)
    kappas_b = [0.00, 1.50, 2.00, 2.10, 2.15, 2.18, 2.20, 2.22, 2.25, 2.40]
    psi0_16 = init_topological_hedgehog(1024, 1024, r_core=16.0, device=dev0)
    for kap in kappas_b:
        _, _, m, _ = run_fused_cuda_evolution(cuda_kernel, psi0_16, iterations=500, lam=0.40, kappa=kap)
        d_al = abs(m["neighbor_align"] - LION_CONSTANT)
        d_gl = abs(m["global_coh"] - LION_CONSTANT)
        if d_al < best_align_hit[0]:
            best_align_hit = (d_al, (kap, m["neighbor_align"], m["core_peak"]))
        if d_gl < best_glob_hit[0]:
            best_glob_hit = (d_gl, (kap, m["global_coh"], m["core_peak"]))
        status = "TRAPPED SOLITON" if m["core_peak"] > 1.5 else "FLATTENED"
        print(
            f"{kap:6.2f} | {kap/0.40:7.2f} | {m['core_peak']:8.4f} | {m['winding_q']:8.4f} | "
            f"{m['neighbor_align']:10.6f} | {d_al:9.6f} | {m['global_coh']:9.6f} | {d_gl:9.6f} | {status}"
        )

    # --------------------------------------------------------------------------
    # PART 4: Long-Horizon Asymptotic Check (2,000 Iterations) & Scale Check
    # --------------------------------------------------------------------------
    print("\n--- Part 4: Long-Horizon Stationarity Audit (500 vs 2,000 Iters on 1024x1024) ---")
    for label, r_c, lam_v, kap_v in [
        ("Diffusive Baseline (lam=0.25, kappa=0.00)", 64.0, 0.25, 0.00),
        ("Critical Ridge Chi=5.0 (lam=0.25, kappa=1.25)", 64.0, 0.25, 1.25),
        ("Supercritical Lost-2 (lam=0.25, kappa=2.00)", 64.0, 0.25, 2.00),
    ]:
        psi0 = init_topological_hedgehog(1024, 1024, r_core=r_c, device=dev0)
        _, _, _, h2k = run_fused_cuda_evolution(
            cuda_kernel, psi0, iterations=2000, lam=lam_v, kappa=kap_v, checkpoints=(500, 2000)
        )
        m5, m20 = h2k[500], h2k[2000]
        print(
            f"{label:<46} | "
            f"500: Peak={m5['core_peak']:.4f}, Al={m5['neighbor_align']:.6f}, Gl={m5['global_coh']:.6f} -> "
            f"2000: Peak={m20['core_peak']:.4f}, Al={m20['neighbor_align']:.6f}, Gl={m20['global_coh']:.6f}"
        )

    print("\n" + "=" * 100)
    print(
        f"Closest NeighborAlign to Lion ({LION_CONSTANT}): kappa={best_align_hit[1][0]:.2f} -> "
        f"NeighborAlign={best_align_hit[1][1]:.6f} (|d|={best_align_hit[0]:.6f}, CorePeak={best_align_hit[1][2]:.4f})"
    )
    print(
        f"Closest GlobalCoh to Lion ({LION_CONSTANT})    : kappa={best_glob_hit[1][0]:.2f} -> "
        f"GlobalCoh={best_glob_hit[1][1]:.6f} (|d|={best_glob_hit[0]:.6f}, CorePeak={best_glob_hit[1][2]:.4f})"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
