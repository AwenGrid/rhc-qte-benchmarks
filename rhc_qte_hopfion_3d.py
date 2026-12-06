import argparse
import math
import os
import warnings

import numpy as np
import torch

# ==============================================================================
# RHC / QTE — 3D Toroidal Hopfion Knots & MCR-HDCU Phase Engine (up to 256^3)
# ==============================================================================
# Integrates external NVRTC CUDA kernel `qte_mcr_hdcu_phase_engine_kernel.cu`:
#   - Dual NVRTC backend: `torch.cuda._compile_kernel` (PyTorch 2.11+ / Py 3.14)
#     with automatic zero-copy `cupy.RawKernel` fallback (PyTorch 2.7 / Py 3.11)
#   - 3D Mesh: (D, H, W, 4) up to 256^3 = 16,777,216 nodes (512 MB ping-pong VRAM)
#   - MCRHDCUPhaseEngine host wrapper exposing:
#       * `epsilon_z_thrust` (plus 3-axis steering `epsilon_x`, `epsilon_y`)
#       * Dynamic `eta_tax` modulation (0.96 stationary lock <-> 1.00 zero-inertia)
#       * `compute_centroid_z()` / `compute_centroid_3d()` (periodic-safe on T^3)
#       * Exact 4D Pontryagin/Hopf degree B_S3 = Q_H in FP64
#
# License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
# ==============================================================================

LION_CONSTANT = 0.99627
ETA_TAX = 24.0 / 25.0                          # 0.96 Stationary Hold Lock (m_eff = 0.0100)
ETA_ZERO_INERTIA = 1.00                        # 1.00 Zero-Inertia Translation (m_eff = 0.0000)
DEDEKIND_FRICTION_HOLD = 0.480000038           # Plan §6.2 / §6.3 hover lock value
LOST_2_THRUST = 2.0 / 7.0                      # ~0.28571429 (3-4-5 topological debt)
SIGMA_FD_3D = (1.0 - ETA_TAX) / math.sqrt(3.0)  # ~0.02309401
GOLDEN_ANGLE_DEG = 137.5
S3_ABS_EXPECTATION = 4.0 / (3.0 * math.pi)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KERNEL_CU_PATH = os.path.join(_SCRIPT_DIR, "qte_mcr_hdcu_phase_engine_kernel.cu")


class _CuPyKernelAdapter:
    """Zero-copy CuPy RawKernel wrapper matching torch.cuda._compile_kernel call ABI."""

    def __init__(self, cp_module, raw_kernel):
        self._cp = cp_module
        self._kernel = raw_kernel

    def __call__(self, grid, block, args):
        cp = self._cp
        converted = []
        for a in args:
            if isinstance(a, torch.Tensor):
                converted.append(cp.from_dlpack(a))
            elif isinstance(a, bool):
                converted.append(np.int32(int(a)))
            elif isinstance(a, int):
                converted.append(np.int32(a))
            elif isinstance(a, float):
                converted.append(np.float64(a))
            else:
                converted.append(a)
        self._kernel(grid, block, tuple(converted))


def load_cuda_source(cu_path: str = KERNEL_CU_PATH) -> str:
    with open(cu_path, "r", encoding="utf-8") as f:
        return f.read()


def compile_3d_kernels(device: torch.device, cu_path: str = KERNEL_CU_PATH):
    """
    Compiles `init_hopfion_3d_kernel`, `mcr_hdcu_phase_step`, and
    `hopfion_3d_reduce_kernel` from `qte_mcr_hdcu_phase_engine_kernel.cu` via
    PyTorch NVRTC (preferred) or zero-copy CuPy RawKernel fallback.
    """
    cuda_src = load_cuda_source(cu_path)
    dev_idx = device.index if device.index is not None else 0

    if hasattr(torch.cuda, "_compile_kernel"):
        with torch.cuda.device(device):
            k_init = torch.cuda._compile_kernel(cuda_src, "init_hopfion_3d_kernel")
            k_step = torch.cuda._compile_kernel(cuda_src, "mcr_hdcu_phase_step")
            k_red = torch.cuda._compile_kernel(cuda_src, "hopfion_3d_reduce_kernel")
        return k_init, k_step, k_red, "PyTorch NVRTC (_compile_kernel)"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        import cupy as cp

    with cp.cuda.Device(dev_idx):
        k_init = _CuPyKernelAdapter(cp, cp.RawKernel(cuda_src, "init_hopfion_3d_kernel"))
        k_step = _CuPyKernelAdapter(cp, cp.RawKernel(cuda_src, "mcr_hdcu_phase_step"))
        k_red = _CuPyKernelAdapter(cp, cp.RawKernel(cuda_src, "hopfion_3d_reduce_kernel"))
    return k_init, k_step, k_red, f"CuPy NVRTC (RawKernel {cp.__version__})"


@torch.jit.script
def hopfion_3d_step_jit(
    psi: torch.Tensor,
    q_b: torch.Tensor,
    q_a_inv: torch.Tensor,
    q_fold: torch.Tensor,
    eta: float,
    lam: float,
    kappa_h: float,
    eps_x: float = 0.0,
    eps_y: float = 0.0,
    eps_z: float = 0.0,
) -> torch.Tensor:
    """
    Reference TorchScript 3D step on shape (D, H, W, 4) with periodic rolls
    strictly on spatial axes dims=0 (z), dims=1 (y), and dims=2 (x), including
    the 2nd-order Lax-Wendroff asymmetric momentum-transfer operator.
    """
    zn = torch.roll(psi, shifts=1, dims=0)
    zf = torch.roll(psi, shifts=-1, dims=0)
    yn = torch.roll(psi, shifts=1, dims=1)
    yf = torch.roll(psi, shifts=-1, dims=1)
    xn = torch.roll(psi, shifts=1, dims=2)
    xf = torch.roll(psi, shifts=-1, dims=2)

    dx = 0.5 * (xf - xn)
    dy = 0.5 * (yf - yn)
    dz = 0.5 * (zf - zn)

    cw, cx, cy, cz = psi[..., 0], psi[..., 1], psi[..., 2], psi[..., 3]

    lxi = cw * dx[..., 1] - cx * dx[..., 0] - cy * dx[..., 3] + cz * dx[..., 2]
    lxj = cw * dx[..., 2] + cx * dx[..., 3] - cy * dx[..., 0] - cz * dx[..., 1]
    lxk = cw * dx[..., 3] - cx * dx[..., 2] + cy * dx[..., 1] - cz * dx[..., 0]

    lyi = cw * dy[..., 1] - cx * dy[..., 0] - cy * dy[..., 3] + cz * dy[..., 2]
    lyj = cw * dy[..., 2] + cx * dy[..., 3] - cy * dy[..., 0] - cz * dy[..., 1]
    lyk = cw * dy[..., 3] - cx * dy[..., 2] + cy * dy[..., 1] - cz * dy[..., 0]

    lzi = cw * dz[..., 1] - cx * dz[..., 0] - cy * dz[..., 3] + cz * dz[..., 2]
    lzj = cw * dz[..., 2] + cx * dz[..., 3] - cy * dz[..., 0] - cz * dz[..., 1]
    lzk = cw * dz[..., 3] - cx * dz[..., 2] + cy * dz[..., 1] - cz * dz[..., 0]

    cxy_i = 2.0 * (lxj * lyk - lxk * lyj)
    cxy_j = 2.0 * (lxk * lyi - lxi * lyk)
    cxy_k = 2.0 * (lxi * lyj - lxj * lyi)

    cyz_i = 2.0 * (lyj * lzk - lyk * lzj)
    cyz_j = 2.0 * (lyk * lzi - lyi * lzk)
    cyz_k = 2.0 * (lyi * lzj - lyj * lzi)

    czx_i = 2.0 * (lzj * lxk - lzk * lxj)
    czx_j = 2.0 * (lzk * lxi - lzi * lxk)
    czx_k = 2.0 * (lzi * lxj - lzj * lxi)

    f_sq = (
        (cxy_i * cxy_i + cxy_j * cxy_j + cxy_k * cxy_k)
        + (cyz_i * cyz_i + cyz_j * cyz_j + cyz_k * cyz_k)
        + (czx_i * czx_i + czx_j * czx_j + czx_k * czx_k)
    )

    lam_eff = (lam / (1.0 + kappa_h * f_sq)).unsqueeze(-1)
    nb_avg = (xn + xf + yn + yf + zn + zf) * (1.0 / 6.0)
    mixed = (1.0 - lam_eff) * psi + lam_eff * nb_avg

    if eps_x != 0.0 or eps_y != 0.0 or eps_z != 0.0:
        vx = (lam / 3.0) * eps_x
        vy = (lam / 3.0) * eps_y
        vz = (lam / 3.0) * eps_z
        d2x = xf - 2.0 * psi + xn
        d2y = yf - 2.0 * psi + yn
        d2z = zf - 2.0 * psi + zn
        mixed = (
            mixed
            + (-vx * dx + 0.5 * vx * vx * d2x)
            + (-vy * dy + 0.5 * vy * vy * d2y)
            + (-vz * dz + 0.5 * vz * vz * d2z)
        )

    mw, mx, my, mz = mixed[..., 0], mixed[..., 1], mixed[..., 2], mixed[..., 3]
    bw, bx, by, bz = q_b[0], q_b[1], q_b[2], q_b[3]
    aw, ax, ay, az = q_a_inv[0], q_a_inv[1], q_a_inv[2], q_a_inv[3]
    fw, fx = q_fold[0], q_fold[1]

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


def build_rhc_rotors(fold_deg: float = GOLDEN_ANGLE_DEG):
    theta_120 = 2.0 * math.pi / 3.0
    s_120 = math.sin(theta_120 / 2.0) / math.sqrt(3.0)
    bw, bx, by, bz = math.cos(theta_120 / 2.0), s_120, s_120, s_120
    aw, ax, ay, az = bw, -bx, -by, -bz
    f_rad = math.radians(fold_deg)
    fw, fx = math.cos(f_rad), math.sin(f_rad)
    return (bw, bx, by, bz), (aw, ax, ay, az), (fw, fx)


def _circular_centroid(c_sum: float, s_sum: float, span: int) -> float:
    if abs(c_sum) < 1e-12 and abs(s_sum) < 1e-12:
        return 0.5 * (span - 1)
    ang = math.atan2(s_sum, c_sum)
    if ang < 0.0:
        ang += 2.0 * math.pi
    return ang * span / (2.0 * math.pi)


class MCRHDCUPhaseEngine:
    """
    Python host wrapper for the fused 3D MCR-HDCU Phase Engine on T^3 x S^3.
    Allocates two contiguous ping-pong float4 buffers (512 MB total at 256^3)
    and exposes asymmetric momentum thrust (`epsilon_z_thrust`), dynamic
    Dedekind Eta modulation (`eta_tax`), and periodic-safe centroid tracking.
    """

    def __init__(
        self,
        D: int = 128,
        H: int = 128,
        W: int = 128,
        device: str = "cuda:0",
        cu_path: str = KERNEL_CU_PATH,
    ):
        self.D, self.H, self.W = int(D), int(H), int(W)
        self.device = torch.device(device)
        self.total_voxels = self.D * self.H * self.W
        self.threads = 256
        self.blocks = (self.total_voxels + self.threads - 1) // self.threads

        self.k_init, self.k_step, self.k_red, self.backend_name = compile_3d_kernels(
            self.device, cu_path=cu_path
        )

        # Dual ping-pong state buffers (512 MB at 256^3) + compact FP64 reduction scratch
        self.buffer_a = torch.empty((self.D, self.H, self.W, 4), dtype=torch.float32, device=self.device)
        self.buffer_b = torch.empty_like(self.buffer_a)
        self.current_in = self.buffer_a
        self.current_out = self.buffer_b
        self.block_sums = torch.empty((self.blocks, 16), dtype=torch.float64, device=self.device)

        self.step_count = 0
        self.cell_size = self.D
        self.eta_tax = ETA_TAX
        self.last_eta = ETA_TAX
        self.thrust_vec = (0.0, 0.0, 0.0)
        self.psi_vac = (1.0, 0.0, 0.0, 0.0)
        self._q_b, self._q_a_inv, _ = build_rhc_rotors(GOLDEN_ANGLE_DEG)

    def _advance_vacuum(
        self,
        bw: float, bx: float, by: float, bz: float,
        aw: float, ax: float, ay: float, az: float,
        fw: float, fx: float,
        eta: float,
    ):
        """Advances the exact uniform vacuum quaternion Psi_vac(t) on S^3 (noise-free, wrap-proof)."""
        mw, mx, my, mz = self.psi_vac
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
        inv_n = 1.0 / math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12)
        self.psi_vac = (nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n)

    def set_eta(self, eta_tax: float, clamp: bool = True) -> float:
        """Modulates Dedekind Eta impedance tax dynamically in [0.96, 1.00]."""
        val = float(eta_tax)
        if clamp:
            val = max(ETA_TAX, min(ETA_ZERO_INERTIA, val))
        self.eta_tax = val
        return self.eta_tax

    def set_impedance_mode(self, mode: str) -> float:
        """Switches between 'HOLD' (eta=0.96, m_eff=0.01) and 'TRANSIT'/'ZERO_INERTIA' (eta=1.00, m_eff=0.0)."""
        key = mode.strip().upper()
        if key in ("HOLD", "STATIONARY", "LOCK"):
            return self.set_eta(ETA_TAX)
        if key in ("TRANSIT", "ZERO_INERTIA", "PULSE", "UNZIP"):
            return self.set_eta(ETA_ZERO_INERTIA)
        raise ValueError(f"Unknown impedance mode: {mode!r}")

    def set_thrust_vector(self, eps_x: float = 0.0, eps_y: float = 0.0, eps_z: float = 0.0) -> tuple:
        """Sets the 3D asymmetric momentum-transfer vector (eps_x, eps_y, eps_z)."""
        self.thrust_vec = (float(eps_x), float(eps_y), float(eps_z))
        return self.thrust_vec

    def set_thrust_direction(self, direction_xyz, magnitude: float = LOST_2_THRUST) -> tuple:
        """Normalizes a 3D direction vector and scales by `magnitude` (default 2/7)."""
        dx, dy, dz = float(direction_xyz[0]), float(direction_xyz[1]), float(direction_xyz[2])
        nrm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if nrm < 1e-12 or magnitude == 0.0:
            self.thrust_vec = (0.0, 0.0, 0.0)
        else:
            s = float(magnitude) / nrm
            self.thrust_vec = (dx * s, dy * s, dz * s)
        return self.thrust_vec

    def init_hopfion(self, cell_size: int = None, r_core: float = 20.0):
        """Seeds a single Q_H=+1 Hopfion (cell_size=D) or alternating 3D crystal."""
        self.cell_size = self.D if cell_size is None else int(cell_size)
        self.step_count = 0
        self.thrust_vec = (0.0, 0.0, 0.0)
        self.psi_vac = (1.0, 0.0, 0.0, 0.0)
        self.current_in = self.buffer_a
        self.current_out = self.buffer_b
        with torch.cuda.device(self.device):
            self.k_init(
                (self.blocks, 1, 1),
                (self.threads, 1, 1),
                (self.current_in, self.D, self.H, self.W, self.cell_size, float(r_core)),
            )
            torch.cuda.synchronize(self.device)

    def step(
        self,
        lambda_c: float = 0.30,
        kappa_h: float = 250.0,
        eta_tax: float = None,
        epsilon_z_thrust: float = None,
        epsilon_x: float = None,
        epsilon_y: float = None,
        fold_deg: float = GOLDEN_ANGLE_DEG,
        sigma: float = 0.0,
    ):
        """Advances the 3D quaternionic lattice by one fused NVRTC CUDA step."""
        self.step_count += 1
        eta_val = self.eta_tax if eta_tax is None else float(eta_tax)
        ex = self.thrust_vec[0] if epsilon_x is None else float(epsilon_x)
        ey = self.thrust_vec[1] if epsilon_y is None else float(epsilon_y)
        ez = self.thrust_vec[2] if epsilon_z_thrust is None else float(epsilon_z_thrust)

        self.eta_tax = eta_val
        self.last_eta = eta_val
        self.thrust_vec = (ex, ey, ez)

        bw, bx, by, bz = self._q_b
        aw, ax, ay, az = self._q_a_inv
        f_rad = math.radians(fold_deg)
        fw, fx = math.cos(f_rad), math.sin(f_rad)

        with torch.cuda.device(self.device):
            self.k_step(
                (self.blocks, 1, 1),
                (self.threads, 1, 1),
                (
                    self.current_in,
                    self.current_out,
                    self.D,
                    self.H,
                    self.W,
                    self.step_count,
                    float(lambda_c),
                    float(kappa_h),
                    float(sigma),
                    ex,
                    ey,
                    ez,
                    bw,
                    bx,
                    by,
                    bz,
                    aw,
                    ax,
                    ay,
                    az,
                    fw,
                    fx,
                    eta_val,
                ),
            )
        self._advance_vacuum(bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta_val)
        self.current_in, self.current_out = self.current_out, self.current_in

    @staticmethod
    def compute_effective_mass(eta_tax: float) -> float:
        """Effective imaginary mass-impedance: m_eff(t) = (1.0 - eta(t)) * 0.25."""
        return (1.0 - float(eta_tax)) * 0.25

    @staticmethod
    def compute_dedekind_friction_index(eta_tax: float) -> float:
        """Dedekind Friction Index F_eta: 0.480000038 at Hold (0.96) -> 1.000 at Transit (1.00)."""
        frac = (float(eta_tax) - ETA_TAX) / (ETA_ZERO_INERTIA - ETA_TAX)
        frac = max(0.0, min(1.0, frac))
        return DEDEKIND_FRICTION_HOLD + (1.0 - DEDEKIND_FRICTION_HOLD) * frac

    def check_lattice_integrity(self) -> dict:
        """Verifies zero NaN/Inf overflow and unit S^3 norm conservation across all voxels."""
        with torch.cuda.device(self.device):
            all_finite = bool(torch.isfinite(self.current_in).all().item())
            norm_sq = (self.current_in * self.current_in).sum(dim=-1)
            norm_err = (norm_sq - 1.0).abs().max().item()
            min_n2 = norm_sq.min().item()
            max_n2 = norm_sq.max().item()
        return {
            "all_finite": all_finite,
            "max_norm_err": float(norm_err),
            "min_norm_sq": float(min_n2),
            "max_norm_sq": float(max_n2),
        }

    def evaluate_observables(self) -> dict:
        """Runs single-pass FP64 GPU reduction across all voxels."""
        n = self.total_voxels
        num_knots = max(
            (self.D // self.cell_size) * (self.H // self.cell_size) * (self.W // self.cell_size),
            1,
        )
        bg_w, bg_x, bg_y, bg_z = self.psi_vac
        with torch.cuda.device(self.device):
            self.k_red(
                (self.blocks, 1, 1),
                (self.threads, 1, 1),
                (
                    self.current_in,
                    self.block_sums,
                    self.D,
                    self.H,
                    self.W,
                    bg_w,
                    bg_x,
                    bg_y,
                    bg_z,
                ),
            )
        tot = self.block_sums.sum(dim=0).cpu().tolist()

        b_s3 = tot[0] / (2.0 * math.pi * math.pi)
        align_3d = tot[1] / (3.0 * n)
        glob_coh = math.sqrt(
            (tot[2] / n) ** 2 + (tot[3] / n) ** 2 + (tot[4] / n) ** 2 + (tot[5] / n) ** 2
        )
        fold_coh = tot[6] / n
        vol_per_knot = tot[7] / num_knots
        r_star = ((3.0 * vol_per_knot) / (4.0 * math.pi)) ** (1.0 / 3.0)
        ring_vox = tot[8] / num_knots
        dens_int = tot[9]

        x_core = _circular_centroid(tot[10], tot[11], self.W)
        y_core = _circular_centroid(tot[12], tot[13], self.H)
        z_core = _circular_centroid(tot[14], tot[15], self.D)

        # Peak deviation in a local window around tracked centroid (periodic wrap-safe)
        bg = torch.tensor(self.psi_vac, device=self.device, dtype=torch.float32)
        cz = int(round(z_core)) % self.D
        cy = int(round(y_core)) % self.H
        cx = int(round(x_core)) % self.W
        rad = min(10, self.D // 4)
        z_idx = (torch.arange(cz - rad, cz + rad + 1, device=self.device) % self.D)
        y_idx = (torch.arange(cy - rad, cy + rad + 1, device=self.device) % self.H)
        x_idx = (torch.arange(cx - rad, cx + rad + 1, device=self.device) % self.W)
        core_box = self.current_in[z_idx[:, None, None], y_idx[None, :, None], x_idx[None, None, :]]
        core_peak = (1.0 - torch.sum(core_box * bg, dim=-1)).max().item()

        return {
            "b_s3": b_s3,
            "align_3d": align_3d,
            "glob_coh": glob_coh,
            "fold_coh": fold_coh,
            "r_star": r_star,
            "ring_vox": ring_vox,
            "core_peak": core_peak,
            "dens_int": dens_int,
            "x_core": x_core,
            "y_core": y_core,
            "z_core": z_core,
            "eta_tax": self.last_eta,
            "m_eff": self.compute_effective_mass(self.last_eta),
            "f_eta": self.compute_dedekind_friction_index(self.last_eta),
            "thrust_vec": self.thrust_vec,
        }

    def compute_centroid_z(self) -> float:
        """
        Returns the periodic-safe Z-axis center of mass <z_core(t)> of the
        topological Hopfion core in the co-moving vacuum frame (1 - <Psi, Psi_bg>).
        """
        return self.evaluate_observables()["z_core"]

    def compute_centroid_3d(self) -> tuple:
        """Returns periodic-safe 3D centroid (x_core, y_core, z_core)."""
        m = self.evaluate_observables()
        return (m["x_core"], m["y_core"], m["z_core"])


def _unwrap_periodic_delta(curr: float, prev: float, period: int) -> float:
    return ((curr - prev + 0.5 * period) % period) - 0.5 * period


def run_sprint1_momentum_audit(
    side: int = 128,
    iterations: int = 1000,
    checkpoint_stride: int = 100,
    r_core: float = 20.0,
    lambda_c: float = 0.30,
    kappa_h: float = 250.0,
    eta_tax: float = 1.00,
    epsilon_z_thrust: float = LOST_2_THRUST,
    device: str = "cuda:0",
    verbose: bool = True,
) -> dict:
    """
    Sprint 1 Validation Runner: records <z_core(t)> and B_S3(t) over `iterations`
    steps for `epsilon_z_thrust` and computes linear drift velocity & R^2 fit.
    """
    engine = MCRHDCUPhaseEngine(D=side, H=side, W=side, device=device)
    engine.init_hopfion(cell_size=side, r_core=r_core)

    m0 = engine.evaluate_observables()
    z_prev = m0["z_core"]
    cum_dz = 0.0
    t_hist = [0]
    dz_hist = [0.0]
    b_hist = [m0["b_s3"]]

    if verbose:
        print(
            f"\n>> {side}^3 ({side**3:,} nodes) | eps_z={epsilon_z_thrust:.6f} | "
            f"lam={lambda_c:.2f} | kappa_H={kappa_h:.1f} | eta={eta_tax:.2f} | "
            f"m_eff={engine.compute_effective_mass(eta_tax):.4f}"
        )
        print(
            f"{'Step':>5} | {'<z_core>':>9} | {'Cum_dZ':>9} | {'B_S3':>8} | "
            f"{'R*(px)':>7} | {'CorePeak':>8} | {'Align3D':>9}"
        )
        print("-" * 74)
        print(
            f"{0:5d} | {m0['z_core']:9.3f} | {0.0:+9.3f} | {m0['b_s3']:+8.4f} | "
            f"{m0['r_star']:7.2f} | {m0['core_peak']:8.4f} | {m0['align_3d']:9.6f}"
        )

    with torch.cuda.device(engine.device):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(engine.device)
        ev0.record()

        for st in range(1, iterations + 1):
            engine.step(
                lambda_c=lambda_c,
                kappa_h=kappa_h,
                eta_tax=eta_tax,
                epsilon_x=0.0,
                epsilon_y=0.0,
                epsilon_z_thrust=epsilon_z_thrust,
            )
            if st % checkpoint_stride == 0 or st == iterations:
                m = engine.evaluate_observables()
                step_dz = _unwrap_periodic_delta(m["z_core"], z_prev, side)
                cum_dz += step_dz
                z_prev = m["z_core"]
                t_hist.append(st)
                dz_hist.append(cum_dz)
                b_hist.append(m["b_s3"])
                if verbose:
                    print(
                        f"{st:5d} | {m['z_core']:9.3f} | {cum_dz:+9.3f} | {m['b_s3']:+8.4f} | "
                        f"{m['r_star']:7.2f} | {m['core_peak']:8.4f} | {m['align_3d']:9.6f}"
                    )

        ev1.record()
        torch.cuda.synchronize(engine.device)
        elapsed_ms = ev0.elapsed_time(ev1)

    t_arr = np.asarray(t_hist, dtype=np.float64)
    dz_arr = np.asarray(dz_hist, dtype=np.float64)
    slope, intercept = np.polyfit(t_arr, dz_arr, 1)
    pred = slope * t_arr + intercept
    ss_res = float(np.sum((dz_arr - pred) ** 2))
    ss_tot = float(np.sum((dz_arr - dz_arr.mean()) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-8 else 1.0
    v_theory = (lambda_c / 3.0) * epsilon_z_thrust

    passed = (
        (epsilon_z_thrust == 0.0 and abs(cum_dz) < 1e-3 and b_hist[-1] > 0.95)
        or (epsilon_z_thrust > 0.0 and slope > 0.0 and r_squared > 0.999 and b_hist[-1] > 0.95)
    )

    if verbose:
        print(
            f"   [Summary] Runtime={elapsed_ms:.2f} ms | "
            f"v_drift={slope:+.6f} vox/step (theory={v_theory:+.6f}) | "
            f"R^2={r_squared:.7f} | B_S3(end)={b_hist[-1]:+.4f} | "
            f"TEST-07={'PASS' if passed else 'FAIL'}"
        )

    del engine
    torch.cuda.empty_cache()

    return {
        "side": side,
        "iterations": iterations,
        "epsilon_z_thrust": epsilon_z_thrust,
        "cum_dz": cum_dz,
        "v_drift": float(slope),
        "v_theory": float(v_theory),
        "r_squared": float(r_squared),
        "b_s3_init": float(b_hist[0]),
        "b_s3_end": float(b_hist[-1]),
        "elapsed_ms": float(elapsed_ms),
        "passed": bool(passed),
    }


def _vec3_angle_deg(a: tuple, b: tuple) -> float:
    na = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    nb = math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    cos_t = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)
    cos_t = max(-1.0, min(1.0, cos_t))
    return math.degrees(math.acos(cos_t))


def _unwrap_vec3(curr: tuple, prev: tuple, D: int, H: int, W: int) -> tuple:
    return (
        _unwrap_periodic_delta(curr[0], prev[0], W),
        _unwrap_periodic_delta(curr[1], prev[1], H),
        _unwrap_periodic_delta(curr[2], prev[2], D),
    )


def run_sprint2_maneuver_audit(
    side: int = 128,
    leg_steps: int = 200,
    r_core: float = 20.0,
    lambda_c: float = 0.30,
    kappa_h: float = 250.0,
    thrust_mag: float = LOST_2_THRUST,
    device: str = "cuda:0",
    verbose: bool = True,
) -> dict:
    """
    Sprint 2 Validation Runner:
      - Audit 2A: Multi-leg 3D zero-inertia turning sequence (+Z -> +X -> +Y ->
        oblique (-1,-1,-1)/sqrt(3) -> ramped Dedekind Hold brake 1.00 -> 0.96).
        Proves single-iteration trajectory reorientation (< 1 deg alignment error
        on the very first step after each turn), B_S3 > 0.95 preservation across
        all zero-inertia legs, and zero lattice deformation / overflow.
      - Audit 2B: Dynamic Hold (0.96) <-> Zero-Inertia Pulse (1.00) gating cycle
        verifying runtime eta_tax modulation, m_eff(t) = (1 - eta) * 0.25 tracking,
        single-step launch, 90-deg turn, and instant Hold arrest.
    """
    v_theory = (lambda_c / 3.0) * thrust_mag

    # --------------------------------------------------------------------------
    # Audit 2A: Multi-Leg 3D Zero-Inertia Turning Maneuver + Terminal Hold Brake
    # --------------------------------------------------------------------------
    engine = MCRHDCUPhaseEngine(D=side, H=side, W=side, device=device)
    engine.init_hopfion(cell_size=side, r_core=r_core)
    m0 = engine.evaluate_observables()
    r_star_init = m0["r_star"]

    legs_2a = [
        ("Leg 1: +Z Transit", (0.0, 0.0, 1.0), thrust_mag, ETA_ZERO_INERTIA, leg_steps, False),
        ("Leg 2: +X 90-deg Turn", (1.0, 0.0, 0.0), thrust_mag, ETA_ZERO_INERTIA, leg_steps, False),
        ("Leg 3: +Y 90-deg Turn", (0.0, 1.0, 0.0), thrust_mag, ETA_ZERO_INERTIA, leg_steps, False),
        ("Leg 4: Oblique 3D (-1,-1,-1)", (-1.0, -1.0, -1.0), thrust_mag, ETA_ZERO_INERTIA, leg_steps, False),
        ("Leg 5: Zero-Inertia Brake", (0.0, 0.0, 0.0), 0.0, ETA_ZERO_INERTIA, 20, False),
        ("Leg 6: Hold Lock (1.00->0.96)", (0.0, 0.0, 0.0), 0.0, ETA_TAX, 100, True),
    ]

    if verbose:
        print(
            f"\n>> [Audit 2A] Multi-Leg 3D Zero-Inertia Turning Maneuver | {side}^3 ({side**3:,} nodes) | "
            f"lam={lambda_c:.2f} | kappa_H={kappa_h:.1f} | |eps|={thrust_mag:.6f} (v_theory={v_theory:.6f})"
        )
        print(
            f"{'Phase':<31} | {'Step':>4} | {'eta':>6} | {'m_eff':>6} | {'Centroid (x, y, z)':>24} | "
            f"{'1-Step Err':>10} | {'TurnDeg':>7} | {'B_S3':>7} | {'R*(px)':>6} | {'MaxNormErr':>10}"
        )
        print("-" * 138)

    turn_reports = []
    leg_reports = []
    max_norm_err_2a = 0.0
    all_finite_2a = True
    min_b_s3_transit = 1e9
    max_r_star_drift_transit = 0.0

    r_curr = (m0["x_core"], m0["y_core"], m0["z_core"])
    v_prev_step = (0.0, 0.0, 0.0)
    total_step = 0

    with torch.cuda.device(engine.device):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(engine.device)
        ev0.record()

        for leg_idx, (label, u_dir, mag, eta_target, n_steps, ramp_eta) in enumerate(legs_2a):
            u_norm = math.sqrt(u_dir[0] ** 2 + u_dir[1] ** 2 + u_dir[2] ** 2)
            u_hat = (u_dir[0] / u_norm, u_dir[1] / u_norm, u_dir[2] / u_norm) if u_norm > 0 else (0.0, 0.0, 0.0)
            engine.set_thrust_direction(u_dir, magnitude=mag)

            leg_start_r = r_curr
            eta_start = engine.eta_tax

            # --- Step 1 of leg: single-iteration reorientation probe ---
            eta_s1 = (
                eta_start + (eta_target - eta_start) * (1.0 / 20.0)
                if ramp_eta
                else eta_target
            )
            engine.set_eta(eta_s1)
            engine.step(lambda_c=lambda_c, kappa_h=kappa_h)
            total_step += 1

            m1 = engine.evaluate_observables()
            integ1 = engine.check_lattice_integrity()
            all_finite_2a = all_finite_2a and integ1["all_finite"]
            max_norm_err_2a = max(max_norm_err_2a, integ1["max_norm_err"])

            r_after_1 = (m1["x_core"], m1["y_core"], m1["z_core"])
            v_post_1 = _unwrap_vec3(r_after_1, r_curr, side, side, side)
            v_post_mag = math.sqrt(v_post_1[0] ** 2 + v_post_1[1] ** 2 + v_post_1[2] ** 2)

            if mag > 0.0:
                cmd_err_deg = _vec3_angle_deg(v_post_1, u_hat)
                turn_deg = _vec3_angle_deg(v_prev_step, v_post_1) if leg_idx > 0 else 0.0
                expected_turn_deg = (
                    _vec3_angle_deg(legs_2a[leg_idx - 1][1], u_dir) if leg_idx > 0 else 0.0
                )
                turn_reports.append(
                    {
                        "leg": label,
                        "step": total_step,
                        "turn_deg": turn_deg,
                        "expected_turn_deg": expected_turn_deg,
                        "cmd_err_deg": cmd_err_deg,
                        "v_step1_mag": v_post_mag,
                        "b_s3": m1["b_s3"],
                        "r_star": m1["r_star"],
                        "max_norm_err": integ1["max_norm_err"],
                    }
                )
            else:
                cmd_err_deg = 0.0
                turn_deg = 0.0

            if verbose:
                c_str = f"({r_after_1[0]:6.2f},{r_after_1[1]:6.2f},{r_after_1[2]:6.2f})"
                err_str = f"{cmd_err_deg:7.3f} dg" if mag > 0.0 else f"|v|={v_post_mag:.1e}"
                trn_str = f"{turn_deg:6.2f}" if (leg_idx > 0 and mag > 0.0) else "   -- "
                print(
                    f"{label + ' [s+1]':<31} | {total_step:4d} | {m1['eta_tax']:6.4f} | {m1['m_eff']:6.4f} | "
                    f"{c_str:>24} | {err_str:>10} | {trn_str:>7} | {m1['b_s3']:+7.4f} | "
                    f"{m1['r_star']:6.2f} | {integ1['max_norm_err']:10.2e}"
                )

            r_curr = r_after_1

            # --- Remaining steps of leg (up to n_steps - 1), measuring last 1-step velocity ---
            for k in range(2, n_steps + 1):
                if ramp_eta:
                    frac = min(1.0, k / 20.0)
                    engine.set_eta(eta_start + (eta_target - eta_start) * frac)
                else:
                    engine.set_eta(eta_target)

                if k == n_steps:
                    r_before_last = engine.compute_centroid_3d()

                engine.step(lambda_c=lambda_c, kappa_h=kappa_h)
                total_step += 1

            m_end = engine.evaluate_observables()
            integ_end = engine.check_lattice_integrity()
            all_finite_2a = all_finite_2a and integ_end["all_finite"]
            max_norm_err_2a = max(max_norm_err_2a, integ_end["max_norm_err"])

            r_end = (m_end["x_core"], m_end["y_core"], m_end["z_core"])
            v_prev_step = _unwrap_vec3(r_end, r_before_last, side, side, side)
            disp_vec = _unwrap_vec3(r_end, leg_start_r, side, side, side)
            disp_mag = math.sqrt(disp_vec[0] ** 2 + disp_vec[1] ** 2 + disp_vec[2] ** 2)
            v_avg = disp_mag / n_steps
            leg_align_err = _vec3_angle_deg(disp_vec, u_hat) if mag > 0.0 else 0.0

            if mag > 0.0:
                min_b_s3_transit = min(min_b_s3_transit, m_end["b_s3"])
                max_r_star_drift_transit = max(max_r_star_drift_transit, abs(m_end["r_star"] - r_star_init))

            leg_reports.append(
                {
                    "leg": label,
                    "end_step": total_step,
                    "eta_end": m_end["eta_tax"],
                    "m_eff_end": m_end["m_eff"],
                    "f_eta_end": m_end["f_eta"],
                    "disp_vec": disp_vec,
                    "disp_mag": disp_mag,
                    "v_avg": v_avg,
                    "v_step1_mag": v_post_mag,
                    "leg_align_err_deg": leg_align_err,
                    "b_s3_end": m_end["b_s3"],
                    "r_star_end": m_end["r_star"],
                    "core_peak_end": m_end["core_peak"],
                    "v_last_step_mag": math.sqrt(
                        v_prev_step[0] ** 2 + v_prev_step[1] ** 2 + v_prev_step[2] ** 2
                    ),
                }
            )

            if verbose:
                c_str = f"({r_end[0]:6.2f},{r_end[1]:6.2f},{r_end[2]:6.2f})"
                err_str = f"{leg_align_err:7.3f} dg" if mag > 0.0 else f"|v|={leg_reports[-1]['v_last_step_mag']:.1e}"
                print(
                    f"{label + ' [end]':<31} | {total_step:4d} | {m_end['eta_tax']:6.4f} | {m_end['m_eff']:6.4f} | "
                    f"{c_str:>24} | {err_str:>10} | {'  end ':>7} | {m_end['b_s3']:+7.4f} | "
                    f"{m_end['r_star']:6.2f} | {integ_end['max_norm_err']:10.2e}"
                )

            r_curr = r_end

        ev1.record()
        torch.cuda.synchronize(engine.device)
        elapsed_2a_ms = ev0.elapsed_time(ev1)

    # Verify analytical vacuum tracker against far lattice corner
    bg_corner = engine.current_in[0, 0, 0].cpu().tolist()
    vac_err = max(abs(a - b) for a, b in zip(engine.psi_vac, bg_corner))

    del engine
    torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Audit 2B: Dynamic Hold (0.96) <-> Zero-Inertia Pulse (1.00) Gating Cycle
    # --------------------------------------------------------------------------
    eng_b = MCRHDCUPhaseEngine(D=side, H=side, W=side, device=device)
    eng_b.init_hopfion(cell_size=side, r_core=r_core)
    mb0 = eng_b.evaluate_observables()
    rb_curr = (mb0["x_core"], mb0["y_core"], mb0["z_core"])

    phases_2b = [
        ("Phase 1: Hold Lock (eta=0.96)", "HOLD", (0.0, 0.0, 0.0), 0.0, 50),
        ("Phase 2: Pulse +Z (eta=1.00)", "TRANSIT", (0.0, 0.0, 1.0), thrust_mag, 100),
        ("Phase 3: Turn +X (eta=1.00)", "TRANSIT", (1.0, 0.0, 0.0), thrust_mag, 100),
        ("Phase 4: Dead-Stop (eta=1.00)", "TRANSIT", (0.0, 0.0, 0.0), 0.0, 10),
        ("Phase 5: Re-Lock Hold (0.96)", "HOLD", (0.0, 0.0, 0.0), 0.0, 50),
    ]

    if verbose:
        print(
            f"\n>> [Audit 2B] Pulsed Hold (0.96) <-> Zero-Inertia (1.00) Gating Cycle | {side}^3"
        )
        print(
            f"{'Phase':<31} | {'Step':>4} | {'eta':>6} | {'m_eff':>6} | {'F_eta':>8} | "
            f"{'1-Step |v|':>10} | {'1-Step Err':>10} | {'R*(px)':>6} | {'CorePeak':>8} | {'MaxNormErr':>10}"
        )
        print("-" * 124)

    gating_reports = []
    max_norm_err_2b = 0.0
    all_finite_2b = True
    step_b = 0

    for p_label, mode, u_dir, mag, n_steps in phases_2b:
        eng_b.set_impedance_mode(mode)
        eng_b.set_thrust_direction(u_dir, magnitude=mag)
        u_norm = math.sqrt(u_dir[0] ** 2 + u_dir[1] ** 2 + u_dir[2] ** 2)
        u_hat = (u_dir[0] / u_norm, u_dir[1] / u_norm, u_dir[2] / u_norm) if u_norm > 0 else (0.0, 0.0, 0.0)

        # Single-step transition response
        eng_b.step(lambda_c=lambda_c, kappa_h=kappa_h)
        step_b += 1
        m_s1 = eng_b.evaluate_observables()
        integ_s1 = eng_b.check_lattice_integrity()
        all_finite_2b = all_finite_2b and integ_s1["all_finite"]
        max_norm_err_2b = max(max_norm_err_2b, integ_s1["max_norm_err"])

        r_s1 = (m_s1["x_core"], m_s1["y_core"], m_s1["z_core"])
        v_s1 = _unwrap_vec3(r_s1, rb_curr, side, side, side)
        v_s1_mag = math.sqrt(v_s1[0] ** 2 + v_s1[1] ** 2 + v_s1[2] ** 2)
        s1_err = _vec3_angle_deg(v_s1, u_hat) if mag > 0.0 else 0.0

        for _ in range(2, n_steps + 1):
            eng_b.step(lambda_c=lambda_c, kappa_h=kappa_h)
            step_b += 1

        m_pe = eng_b.evaluate_observables()
        integ_pe = eng_b.check_lattice_integrity()
        all_finite_2b = all_finite_2b and integ_pe["all_finite"]
        max_norm_err_2b = max(max_norm_err_2b, integ_pe["max_norm_err"])
        r_pe = (m_pe["x_core"], m_pe["y_core"], m_pe["z_core"])
        disp_p = _unwrap_vec3(r_pe, rb_curr, side, side, side)
        rb_curr = r_pe

        gating_reports.append(
            {
                "phase": p_label,
                "mode": mode,
                "eta": m_pe["eta_tax"],
                "m_eff": m_pe["m_eff"],
                "f_eta": m_pe["f_eta"],
                "v_step1_mag": v_s1_mag,
                "cmd_err_step1_deg": s1_err,
                "disp_vec": disp_p,
                "r_star": m_pe["r_star"],
                "core_peak": m_pe["core_peak"],
                "b_s3": m_pe["b_s3"],
            }
        )

        if verbose:
            err_s = f"{s1_err:7.3f} dg" if mag > 0.0 else "   hold   "
            print(
                f"{p_label:<31} | {step_b:4d} | {m_pe['eta_tax']:6.4f} | {m_pe['m_eff']:6.4f} | "
                f"{m_pe['f_eta']:8.6f} | {v_s1_mag:10.6f} | {err_s:>10} | {m_pe['r_star']:6.2f} | "
                f"{m_pe['core_peak']:8.4f} | {integ_pe['max_norm_err']:10.2e}"
            )

    del eng_b
    torch.cuda.empty_cache()

    # Pass criteria for Sprint 2
    max_turn_cmd_err = max(t["cmd_err_deg"] for t in turn_reports)
    max_gating_cmd_err = max(
        g["cmd_err_step1_deg"] for g in gating_reports if g["phase"].startswith(("Phase 2", "Phase 3"))
    )
    dead_stop_2a_v = leg_reports[4]["v_step1_mag"]       # Leg 5: 1-step zero-inertia arrest
    hold_lock_2a_disp = leg_reports[5]["disp_mag"]       # Leg 6: bounded Dedekind Hold breather
    dead_stop_2b_v = gating_reports[3]["v_step1_mag"]    # Phase 4: 1-step dead-stop
    hold_relock_2b_disp = math.sqrt(sum(v * v for v in gating_reports[4]["disp_vec"]))
    m_eff_hold_ok = abs(MCRHDCUPhaseEngine.compute_effective_mass(ETA_TAX) - 0.01) < 1e-12
    m_eff_zero_ok = abs(MCRHDCUPhaseEngine.compute_effective_mass(ETA_ZERO_INERTIA) - 0.0) < 1e-12

    passed = (
        all_finite_2a
        and all_finite_2b
        and max_norm_err_2a < 1e-5
        and max_norm_err_2b < 1e-5
        and max_turn_cmd_err < 0.25
        and max_gating_cmd_err < 1.0
        and min_b_s3_transit > 0.95
        and dead_stop_2a_v < 1e-4
        and dead_stop_2b_v < 1e-3
        and hold_lock_2a_disp < 1.5
        and hold_relock_2b_disp < 1.5
        and m_eff_hold_ok
        and m_eff_zero_ok
    )

    if verbose:
        print(
            f"\n[Sprint 2 Summary] Runtime(2A)={elapsed_2a_ms:.2f} ms | "
            f"Max 1-Step Turn Err (2A)={max_turn_cmd_err:.4f} deg | "
            f"Max 1-Step Gate Err (2B)={max_gating_cmd_err:.4f} deg | "
            f"1-Step Brake |v|={max(dead_stop_2a_v, dead_stop_2b_v):.2e} | "
            f"Hold Breather |d|={max(hold_lock_2a_disp, hold_relock_2b_disp):.3f} px | "
            f"Min Transit B_S3={min_b_s3_transit:+.4f} | "
            f"MaxNormErr={max(max_norm_err_2a, max_norm_err_2b):.2e} | "
            f"VacTrackErr={vac_err:.2e} | "
            f"SPRINT-2={'PASS' if passed else 'FAIL'}"
        )

    return {
        "side": side,
        "elapsed_2a_ms": float(elapsed_2a_ms),
        "turn_reports": turn_reports,
        "leg_reports": leg_reports,
        "gating_reports": gating_reports,
        "max_turn_cmd_err_deg": float(max_turn_cmd_err),
        "max_gating_cmd_err_deg": float(max_gating_cmd_err),
        "dead_stop_1step_v": float(max(dead_stop_2a_v, dead_stop_2b_v)),
        "hold_breather_disp_px": float(max(hold_lock_2a_disp, hold_relock_2b_disp)),
        "min_b_s3_transit": float(min_b_s3_transit),
        "max_r_star_drift_transit": float(max_r_star_drift_transit),
        "max_norm_err": float(max(max_norm_err_2a, max_norm_err_2b)),
        "vac_track_err": float(vac_err),
        "all_finite": bool(all_finite_2a and all_finite_2b),
        "passed": bool(passed),
    }


def main():
    parser = argparse.ArgumentParser(
        description="RHC / QTE 3D Hopfion & MCR-HDCU Phase Engine Benchmark Suite"
    )
    parser.add_argument(
        "--sprint1-only",
        action="store_true",
        help="Run Sprint 1 asymmetric momentum-transfer & 1000-step centroid drift verification only.",
    )
    parser.add_argument(
        "--sprint2-only",
        action="store_true",
        help="Run Sprint 2 dynamic impedance throttling & 3D single-step turning audit only.",
    )
    parser.add_argument(
        "--skip-256",
        action="store_true",
        help="Skip 256^3 (16.78M-node) runs for quick local testing.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA GPU not available.")
        return

    print("=" * 108)
    print(
        f"RHC / QTE — 3D HOPFION KNOTS & MCR-HDCU ASYMMETRIC MOMENTUM ENGINE (UP TO 256^3 = 16.78M NODES)\n"
        f"Kernel Source: {os.path.basename(KERNEL_CU_PATH)} | Lion L = {LION_CONSTANT} | "
        f"Lost-2 eps_z = 2/7 = {LOST_2_THRUST:.6f}"
    )
    print("=" * 108)

    dev0 = torch.device("cuda:0")
    k_init0, k_step0, k_red0, backend_name = compile_3d_kernels(dev0)
    (bw, bx, by, bz), (aw, ax, ay, az), (fw, fx) = build_rhc_rotors()

    # --------------------------------------------------------------------------
    # Verification: 3D TorchScript roll(dims=0,1,2) vs External .cu NVRTC Kernel
    #               WITH Asymmetric Momentum Transfer active (eps_z = 2/7)
    # --------------------------------------------------------------------------
    s_ver = 64
    n_ver = s_ver ** 3
    blk_ver = (n_ver + 255) // 256
    psi_v = torch.empty((s_ver, s_ver, s_ver, 4), device=dev0, dtype=torch.float32)
    psi_cu = torch.empty_like(psi_v)

    k_init0((blk_ver, 1, 1), (256, 1, 1), (psi_v, s_ver, s_ver, s_ver, s_ver, 16.0))
    qb_t = torch.tensor([bw, bx, by, bz], device=dev0, dtype=torch.float32)
    qa_t = torch.tensor([aw, ax, ay, az], device=dev0, dtype=torch.float32)
    qf_t = torch.tensor([fw, fx], device=dev0, dtype=torch.float32)

    out_jit = hopfion_3d_step_jit(
        psi_v, qb_t, qa_t, qf_t, 1.00, 0.30, 250.0, 0.0, 0.0, LOST_2_THRUST
    )
    k_step0(
        (blk_ver, 1, 1),
        (256, 1, 1),
        (
            psi_v,
            psi_cu,
            s_ver,
            s_ver,
            s_ver,
            1,
            0.30,
            250.0,
            0.0,
            0.0,
            0.0,
            LOST_2_THRUST,
            bw,
            bx,
            by,
            bz,
            aw,
            ax,
            ay,
            az,
            fw,
            fx,
            1.00,
        ),
    )
    torch.cuda.synchronize(dev0)
    max_diff = (out_jit - psi_cu).abs().max().item()
    print(f"\n[Verification] NVRTC Backend: {backend_name} on {torch.cuda.get_device_name(0)}")
    print(f"[Verification] 3D Asymmetric Parity max|TorchScript(dims=0,1,2) - External.cu| = {max_diff:.3e}")
    del psi_v, psi_cu, out_jit
    torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # SPRINT 2 ONLY FAST PATH
    # --------------------------------------------------------------------------
    if args.sprint2_only:
        print("\n" + "=" * 108)
        print("SPRINT 2: DYNAMIC IMPEDANCE THROTTLING (eta: 0.96 <-> 1.00) & 3D ZERO-INERTIA TURNING")
        print("=" * 108)
        res_s2 = run_sprint2_maneuver_audit(side=128, leg_steps=200, device="cuda:0")
        print("=" * 108)
        print(
            f"[Sprint 2 Verdict] 1-Step Turn Err={res_s2['max_turn_cmd_err_deg']:.4f} deg | "
            f"Min Transit B_S3={res_s2['min_b_s3_transit']:+.4f} | "
            f"MaxNormErr={res_s2['max_norm_err']:.2e} | "
            f"PASS={res_s2['passed']}"
        )
        print("=" * 108)
        return

    # --------------------------------------------------------------------------
    # SPRINT 1: 1,000-Iteration Asymmetric Momentum-Transfer & Centroid Drift
    # --------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("SPRINT 1: ASYMMETRIC MOMENTUM-TRANSFER KERNEL & 1,000-ITERATION CENTROID DRIFT (TEST-07)")
    print("=" * 108)

    res_ctrl_128 = run_sprint1_momentum_audit(
        side=128, iterations=1000, checkpoint_stride=200, r_core=20.0,
        lambda_c=0.30, kappa_h=250.0, eta_tax=1.00, epsilon_z_thrust=0.0, device="cuda:0"
    )
    res_drive_128 = run_sprint1_momentum_audit(
        side=128, iterations=1000, checkpoint_stride=100, r_core=20.0,
        lambda_c=0.30, kappa_h=250.0, eta_tax=1.00, epsilon_z_thrust=LOST_2_THRUST, device="cuda:0"
    )

    if not args.skip_256:
        res_drive_256 = run_sprint1_momentum_audit(
            side=256, iterations=1000, checkpoint_stride=200, r_core=24.0,
            lambda_c=0.30, kappa_h=250.0, eta_tax=1.00, epsilon_z_thrust=LOST_2_THRUST, device="cuda:0"
        )
        tput_256 = (256**3 * 1000) / (res_drive_256["elapsed_ms"] / 1000.0) / 1e9
        print(
            f"\n[Sprint 1 256^3 Scale] 16,777,216 nodes x 1,000 asymmetric thrust steps = "
            f"{res_drive_256['elapsed_ms']:.2f} ms ({tput_256:.2f} B node-steps/s)"
        )

    if args.sprint1_only:
        print("\n" + "=" * 108)
        print(
            f"[Sprint 1 Verdict] Control 128^3 dz={res_ctrl_128['cum_dz']:+.4f} (B_S3={res_ctrl_128['b_s3_end']:+.4f}) | "
            f"Drive 128^3 dz={res_drive_128['cum_dz']:+.3f} (R^2={res_drive_128['r_squared']:.7f}, "
            f"B_S3={res_drive_128['b_s3_end']:+.4f})"
        )
        print("=" * 108)
        return

    # --------------------------------------------------------------------------
    # SPRINT 2: Dynamic Impedance Throttling & 3D Zero-Inertia Turning Maneuvers
    # --------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print("SPRINT 2: DYNAMIC IMPEDANCE THROTTLING (eta: 0.96 <-> 1.00) & 3D ZERO-INERTIA TURNING")
    print("=" * 108)
    run_sprint2_maneuver_audit(side=128, leg_steps=200, device="cuda:0")

    # --------------------------------------------------------------------------
    # PAPER III BASELINE BENCHMARKS (128^3 & 256^3 Throughput + Eta Unzipping)
    # --------------------------------------------------------------------------
    print("\n--- Paper III Throughput Benchmark: 128^3 (2.10M) & 256^3 (16.78M Nodes) ---")
    for dev_idx in range(torch.cuda.device_count()):
        dev = torch.device(f"cuda:{dev_idx}")
        gname = torch.cuda.get_device_name(dev_idx)
        for side, iters in ((128, 200), (256, 100)):
            if args.skip_256 and side == 256:
                continue
            eng = MCRHDCUPhaseEngine(D=side, H=side, W=side, device=f"cuda:{dev_idx}")
            eng.init_hopfion(cell_size=64, r_core=16.0)
            for _ in range(10):
                eng.step(lambda_c=0.40, kappa_h=250.0, eta_tax=ETA_TAX, sigma=SIGMA_FD_3D)
            torch.cuda.synchronize(dev)

            with torch.cuda.device(dev):
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    eng.step(lambda_c=0.40, kappa_h=250.0, eta_tax=ETA_TAX, sigma=SIGMA_FD_3D)
                ev1.record()
                torch.cuda.synchronize(dev)
                ms = ev0.elapsed_time(ev1)
            gsteps = (side**3 * iters) / (ms / 1000.0) / 1e9
            vram_mb = (eng.buffer_a.numel() + eng.buffer_b.numel()) * 4 / (1024**2)
            print(
                f"GPU {dev_idx} ({gname:<26}) | {side}^3 ({side**3:>10,} nodes) x {iters:3d} | "
                f"{ms:7.2f} ms ({gsteps:5.2f} B node-steps/s) | Ping-Pong VRAM: {vram_mb:5.0f} MB"
            )
            del eng
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
