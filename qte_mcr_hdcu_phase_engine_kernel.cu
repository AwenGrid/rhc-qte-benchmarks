// ==============================================================================
// qte_mcr_hdcu_phase_engine_kernel.cu
// ==============================================================================
// Awen Grid — Fused 3D Quaternionic Phase Engine & MCR-HDCU CUDA C++ Kernels
// Targets: NVIDIA SM 8.9 (Ada Lovelace / RTX 4070) & SM 7.5 (Turing / RTX 2080S)
// Runtime: NVRTC-compatible (zero external header dependencies; supports both
//          torch.cuda._compile_kernel and cupy.RawKernel zero-copy dispatch).
//
// Kernels:
//   1. init_hopfion_3d_kernel    : Compactified C^2 Q_H = +-1 Hopfion seed
//   2. mcr_hdcu_phase_step       : Single-pass 3D float4 step fusing:
//        - 3D SO(4)-invariant su(2) Maurer-Cartan currents L_a = Im(conj(c)*d_a c)
//        - Non-abelian 3-plane Skyrme-Faddeev curvature impedance lam_eff(x)
//        - 3-axis 3-4-5 Lost-2 asymmetric momentum transfer (2nd-order Lax-Wendroff)
//        - 120-deg cyclic adjoint permutation (q_b * Psi * q_a_inv)
//        - Golden Angle Clifford fold rotor F(theta)
//        - Dynamic Dedekind Eta transverse damping (eta_tax in [0.96, 1.00])
//        - Optional in-register PCG + Box-Muller 4D Gaussian Langevin noise
//        - S^3 unit hypersphere projection (rsqrtf)
//   3. hopfion_3d_reduce_kernel  : FP64 shared-memory block reduction for
//        B_S3 (4x4 Pontryagin/Hopf degree), 3D neighbor alignment, global
//        magnetization, FoldCoh, active core volume, linked Hopf ring voxels,
//        and periodic-safe 3D core centroid (x_core, y_core, z_core).
//
// License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
// ==============================================================================

__device__ __forceinline__ unsigned int pcg_hash(unsigned int input) {
    unsigned int state = input * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float2 box_muller(unsigned int s1, unsigned int s2) {
    float u1 = ((float)(pcg_hash(s1) | 1u)) * 2.3283064365386963e-10f;
    float u2 = ((float)pcg_hash(s2)) * 2.3283064365386963e-10f;
    float r = sqrtf(-2.0f * logf(u1 + 1e-12f));
    float theta = 6.283185307179586f * u2;
    return make_float2(r * cosf(theta), r * sinf(theta));
}

extern "C" __global__ void init_hopfion_3d_kernel(
    float* __restrict__ psi_out,
    int D, int H, int W, int cell_size, double d_rcore
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    size_t wh = (size_t)W * (size_t)H;
    int z = (int)(idx / wh);
    size_t rem = idx - (size_t)z * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int cz = z / cell_size, cy = y / cell_size, cx = x / cell_size;
    float sign_q = (((cz + cy + cx) & 1) == 0) ? -1.0f : 1.0f;

    float half_c = 0.5f * (float)cell_size - 0.5f;
    float lx = (float)(x % cell_size) - half_c;
    float ly = (float)(y % cell_size) - half_c;
    float lz = (float)(z % cell_size) - half_c;

    float r = sqrtf(lx * lx + ly * ly + lz * lz);
    float rcore = (float)d_rcore;
    float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;

    if (r < rcore && r > 1e-6f) {
        // C^2 compactified degree-1 map T^3 -> S^3 (Hopf invariant Q_H = +-1)
        float u = r / rcore;
        float alpha = 3.141592653589793f * (1.0f - u) * (1.0f - u) * (1.0f + 2.0f * u);
        float sa = sinf(alpha) / r;
        qw = cosf(alpha);
        qx = sign_q * sa * lx;
        qy = sa * ly;
        qz = sa * lz;
    }

    float inv_n = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
    reinterpret_cast<float4*>(psi_out)[idx] = make_float4(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);
}

extern "C" __global__ void mcr_hdcu_phase_step(
    const float* __restrict__ psi_in,
    float* __restrict__ psi_out,
    int D, int H, int W, int step_idx,
    double d_lam, double d_kappa_h, double d_sigma,
    double d_eps_x, double d_eps_y, double d_eps_z,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h, sigma = (float)d_sigma;
    float ex = (float)d_eps_x, ey = (float)d_eps_y, ez = (float)d_eps_z;
    float bw = (float)d_bw, bx = (float)d_bx, by = (float)d_by, bz = (float)d_bz;
    float aw = (float)d_aw, ax = (float)d_ax, ay = (float)d_ay, az = (float)d_az;
    float fw = (float)d_fw, fx = (float)d_fx, eta = (float)d_eta;

    size_t wh = (size_t)W * (size_t)H;
    int z = (int)(idx / wh);
    size_t rem = idx - (size_t)z * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
    int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

    const float4* grid = reinterpret_cast<const float4*>(psi_in);
    float4 c  = grid[idx];
    float4 xf = grid[(size_t)z * wh + (size_t)y * W + xp];
    float4 xn = grid[(size_t)z * wh + (size_t)y * W + xm];
    float4 yf = grid[(size_t)z * wh + (size_t)yp * W + x];
    float4 yn = grid[(size_t)z * wh + (size_t)ym * W + x];
    float4 zf = grid[(size_t)zp * wh + (size_t)y * W + x];
    float4 zn = grid[(size_t)zm * wh + (size_t)y * W + x];

    // Central spatial finite differences on T^3
    float dxw = 0.5f * (xf.x - xn.x), dxi = 0.5f * (xf.y - xn.y), dxj = 0.5f * (xf.z - xn.z), dxk = 0.5f * (xf.w - xn.w);
    float dyw = 0.5f * (yf.x - yn.x), dyi = 0.5f * (yf.y - yn.y), dyj = 0.5f * (yf.z - yn.z), dyk = 0.5f * (yf.w - yn.w);
    float dzw = 0.5f * (zf.x - zn.x), dzi = 0.5f * (zf.y - zn.y), dzj = 0.5f * (zf.z - zn.z), dzk = 0.5f * (zf.w - zn.w);

    // SO(4)-invariant su(2) Maurer-Cartan chiral currents L_a = Im(conj(c) * d_a c)
    float lxi = c.x * dxi - c.y * dxw - c.z * dxk + c.w * dxj;
    float lxj = c.x * dxj + c.y * dxk - c.z * dxw - c.w * dxi;
    float lxk = c.x * dxk - c.y * dxj + c.z * dxi - c.w * dxw;

    float lyi = c.x * dyi - c.y * dyw - c.z * dyk + c.w * dyj;
    float lyj = c.x * dyj + c.y * dyk - c.z * dyw - c.w * dyi;
    float lyk = c.x * dyk - c.y * dyj + c.z * dyi - c.w * dyw;

    float lzi = c.x * dzi - c.y * dzw - c.z * dzk + c.w * dzj;
    float lzj = c.x * dzj + c.y * dzk - c.z * dzw - c.w * dzi;
    float lzk = c.x * dzk - c.y * dzj + c.z * dzi - c.w * dzw;

    // 3D Skyrme-Faddeev non-abelian field strength F_ab = [L_a, L_b]
    float cxy_i = 2.0f * (lxj * lyk - lxk * lyj), cxy_j = 2.0f * (lxk * lyi - lxi * lyk), cxy_k = 2.0f * (lxi * lyj - lxj * lyi);
    float cyz_i = 2.0f * (lyj * lzk - lyk * lzj), cyz_j = 2.0f * (lyk * lzi - lyi * lzk), cyz_k = 2.0f * (lyi * lzj - lyj * lzi);
    float czx_i = 2.0f * (lzj * lxk - lzk * lxj), czx_j = 2.0f * (lzk * lxi - lzi * lxk), czx_k = 2.0f * (lzi * lxj - lzj * lxi);

    float f_3d_sq = (cxy_i * cxy_i + cxy_j * cxy_j + cxy_k * cxy_k)
                  + (cyz_i * cyz_i + cyz_j * cyz_j + cyz_k * cyz_k)
                  + (czx_i * czx_i + czx_j * czx_j + czx_k * czx_k);

    // Derrick-saturated topological curvature impedance (unconditionally convex on S^3)
    float lam_eff = lam / (1.0f + kh * f_3d_sq);
    float wc = 1.0f - lam_eff;
    float wn = lam_eff * (1.0f / 6.0f);

    float mw = wc * c.x + wn * (xn.x + xf.x + yn.x + yf.x + zn.x + zf.x);
    float mx = wc * c.y + wn * (xn.y + xf.y + yn.y + yf.y + zn.y + zf.y);
    float my = wc * c.z + wn * (xn.z + xf.z + yn.z + yf.z + zn.z + zf.z);
    float mz = wc * c.w + wn * (xn.w + xf.w + yn.w + yf.w + zn.w + zf.w);

    // 3-Axis Asymmetric 3-4-5 Momentum-Transfer Advection (2nd-order Lax-Wendroff)
    // Courant velocity v_a = (lam / 3.0) * eps_a; zero leading-order numerical diffusion.
    if (ex != 0.0f || ey != 0.0f || ez != 0.0f) {
        float vx = (lam * (1.0f / 3.0f)) * ex;
        float vy = (lam * (1.0f / 3.0f)) * ey;
        float vz = (lam * (1.0f / 3.0f)) * ez;

        float hx2 = 0.5f * vx * vx;
        float hy2 = 0.5f * vy * vy;
        float hz2 = 0.5f * vz * vz;

        float d2xw = xf.x - 2.0f * c.x + xn.x, d2xi = xf.y - 2.0f * c.y + xn.y;
        float d2xj = xf.z - 2.0f * c.z + xn.z, d2xk = xf.w - 2.0f * c.w + xn.w;
        float d2yw = yf.x - 2.0f * c.x + yn.x, d2yi = yf.y - 2.0f * c.y + yn.y;
        float d2yj = yf.z - 2.0f * c.z + yn.z, d2yk = yf.w - 2.0f * c.w + yn.w;
        float d2zw = zf.x - 2.0f * c.x + zn.x, d2zi = zf.y - 2.0f * c.y + zn.y;
        float d2zj = zf.z - 2.0f * c.z + zn.z, d2zk = zf.w - 2.0f * c.w + zn.w;

        mw += (-vx * dxw + hx2 * d2xw) + (-vy * dyw + hy2 * d2yw) + (-vz * dzw + hz2 * d2zw);
        mx += (-vx * dxi + hx2 * d2xi) + (-vy * dyi + hy2 * d2yi) + (-vz * dzi + hz2 * d2zi);
        my += (-vx * dxj + hx2 * d2xj) + (-vy * dyj + hy2 * d2yj) + (-vz * dzj + hz2 * d2zj);
        mz += (-vx * dxk + hx2 * d2xk) + (-vy * dyk + hy2 * d2yk) + (-vz * dzk + hz2 * d2zk);
    }

    // 120-deg cyclic adjoint permutation: q_b * m * q_a_inv
    float lw = bw * mw - bx * mx - by * my - bz * mz;
    float lx = bw * mx + bx * mw + by * mz - bz * my;
    float ly = bw * my - bx * mz + by * mw + bz * mx;
    float lz = bw * mz + bx * my - by * mx + bz * mw;

    float sw = lw * aw - lx * ax - ly * ay - lz * az;
    float sx = lw * ax + lx * aw + ly * az - lz * ay;
    float sy = lw * ay - lx * az + ly * aw + lz * ax;
    float sz = lw * az + lx * ay - ly * ax + lz * aw;

    // Golden Angle Clifford Fold + Dynamic Dedekind Eta Transverse Damping
    float nw = sw * fw - sx * fx;
    float nx = sw * fx + sx * fw;
    float ny = (sy * fw + sz * fx) * eta;
    float nz = (sz * fw - sy * fx) * eta;

    // Optional Driven-Dissipative 3D Langevin Phase Noise
    if (sigma > 0.0f) {
        unsigned int seed_u = (unsigned int)idx ^ ((unsigned int)step_idx * 1664525u + 1013904223u);
        float2 g01 = box_muller(seed_u * 4u + 0u, seed_u * 4u + 1u);
        float2 g23 = box_muller(seed_u * 4u + 2u, seed_u * 4u + 3u);
        nw += sigma * g01.x;
        nx += sigma * g01.y;
        ny += sigma * g23.x;
        nz += sigma * g23.y;
    }

    float inv_n = rsqrtf(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12f);
    reinterpret_cast<float4*>(psi_out)[idx] = make_float4(
        nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n
    );
}

extern "C" __global__ void hopfion_3d_reduce_kernel(
    const float* __restrict__ psi_in,
    double* __restrict__ block_sums,
    int D, int H, int W,
    double d_bgw, double d_bgx, double d_bgy, double d_bgz
) {
    // Accumulates 16 FP64 observables per 256-thread block:
    //  [0]  : det[Psi, d_x Psi, d_y Psi, d_z Psi] -> B_S3 = Q_H = sum / (2*pi^2)
    //  [1]  : 3D 6-neighbor cosine alignment sum (+x, +y, +z)
    //  [2..5]: sum(w, x, y, z) -> GlobalCoh = ||<Psi>||_2
    //  [6]  : sum(hypot(w, x)) -> FoldCoh
    //  [7]  : active soliton core voxels (1 - <Psi, Psi_bg> > 0.20)
    //  [8]  : linked South-Pole Hopfion torus ring voxels (n_1 < -0.5)
    //  [9]  : total core density integral sum(dens) for centroid normalization
    //  [10,11]: sum(dens * cos(theta_x)), sum(dens * sin(theta_x)) -> periodic x_core
    //  [12,13]: sum(dens * cos(theta_y)), sum(dens * sin(theta_y)) -> periodic y_core
    //  [14,15]: sum(dens * cos(theta_z)), sum(dens * sin(theta_z)) -> periodic z_core
    __shared__ double sdata[256 * 16];
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
    size_t N = (size_t)D * (size_t)H * (size_t)W;

    for (int k = 0; k < 16; ++k) sdata[tid * 16 + k] = 0.0;

    if (idx < N) {
        size_t wh = (size_t)W * (size_t)H;
        int z = (int)(idx / wh);
        size_t rem = idx - (size_t)z * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        const float4* grid = reinterpret_cast<const float4*>(psi_in);
        float4 c  = grid[idx];
        float4 xf = grid[(size_t)z * wh + (size_t)y * W + xp];
        float4 xn = grid[(size_t)z * wh + (size_t)y * W + xm];
        float4 yf = grid[(size_t)z * wh + (size_t)yp * W + x];
        float4 yn = grid[(size_t)z * wh + (size_t)ym * W + x];
        float4 zf = grid[(size_t)zp * wh + (size_t)y * W + x];
        float4 zn = grid[(size_t)zm * wh + (size_t)y * W + x];

        double dx0 = 0.5 * (xf.x - xn.x), dx1 = 0.5 * (xf.y - xn.y), dx2 = 0.5 * (xf.z - xn.z), dx3 = 0.5 * (xf.w - xn.w);
        double dy0 = 0.5 * (yf.x - yn.x), dy1 = 0.5 * (yf.y - yn.y), dy2 = 0.5 * (yf.z - yn.z), dy3 = 0.5 * (yf.w - yn.w);
        double dz0 = 0.5 * (zf.x - zn.x), dz1 = 0.5 * (zf.y - zn.y), dz2 = 0.5 * (zf.z - zn.z), dz3 = 0.5 * (zf.w - zn.w);

        double m23_01 = dy2 * dz3 - dy3 * dz2, m23_02 = dy1 * dz3 - dy3 * dz1, m23_03 = dy1 * dz2 - dy2 * dz1;
        double m23_12 = dy0 * dz3 - dy3 * dz0, m23_13 = dy0 * dz2 - dy2 * dz0, m23_23 = dy0 * dz1 - dy1 * dz0;
        double c0 =  dx1 * m23_01 - dx2 * m23_02 + dx3 * m23_03;
        double c1 = -dx0 * m23_01 + dx2 * m23_12 - dx3 * m23_13;
        double c2 =  dx0 * m23_02 - dx1 * m23_12 + dx3 * m23_23;
        double c3 = -dx0 * m23_03 + dx1 * m23_13 - dx2 * m23_23;
        double det4 = c.x * c0 + c.y * c1 + c.z * c2 + c.w * c3;

        double al = (c.x * xf.x + c.y * xf.y + c.z * xf.z + c.w * xf.w)
                  + (c.x * yf.x + c.y * yf.y + c.z * yf.z + c.w * yf.w)
                  + (c.x * zf.x + c.y * zf.y + c.z * zf.z + c.w * zf.w);

        // Exact co-moving vacuum reference (wrap-proof across arbitrary 3D T^3 trajectories)
        float4 bg = make_float4((float)d_bgw, (float)d_bgx, (float)d_bgy, (float)d_bgz);
        float pw =  c.x * bg.x + c.y * bg.y + c.z * bg.z + c.w * bg.w;
        float px = -c.x * bg.y + c.y * bg.x - c.z * bg.w + c.w * bg.z;
        float py = -c.x * bg.z + c.y * bg.w + c.z * bg.x - c.w * bg.y;
        float pz = -c.x * bg.w - c.y * bg.z + c.z * bg.y + c.w * bg.x;
        float hopf_n1 = pw * pw + px * px - py * py - pz * pz;

        // C^1-smooth quadratic core weight eliminates discrete shell-crossing centroid ripple
        double d_raw = 1.0 - (double)pw - 0.05;
        double dens = (d_raw > 0.0) ? (d_raw * d_raw) : 0.0;

        double two_pi = 6.283185307179586;
        double ax_ang = two_pi * (double)x / (double)W;
        double ay_ang = two_pi * (double)y / (double)H;
        double az_ang = two_pi * (double)z / (double)D;

        sdata[tid * 16 + 0]  = det4;
        sdata[tid * 16 + 1]  = al;
        sdata[tid * 16 + 2]  = c.x;
        sdata[tid * 16 + 3]  = c.y;
        sdata[tid * 16 + 4]  = c.z;
        sdata[tid * 16 + 5]  = c.w;
        sdata[tid * 16 + 6]  = sqrtf(c.x * c.x + c.y * c.y);
        sdata[tid * 16 + 7]  = (1.0f - pw > 0.20f) ? 1.0 : 0.0;
        sdata[tid * 16 + 8]  = (hopf_n1 < -0.5f) ? 1.0 : 0.0;
        sdata[tid * 16 + 9]  = dens;
        sdata[tid * 16 + 10] = dens * cos(ax_ang);
        sdata[tid * 16 + 11] = dens * sin(ax_ang);
        sdata[tid * 16 + 12] = dens * cos(ay_ang);
        sdata[tid * 16 + 13] = dens * sin(ay_ang);
        sdata[tid * 16 + 14] = dens * cos(az_ang);
        sdata[tid * 16 + 15] = dens * sin(az_ang);
    }
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 16; ++k) {
                sdata[tid * 16 + k] += sdata[(tid + s) * 16 + k];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 16; ++k) {
            block_sums[(size_t)blockIdx.x * 16 + k] = sdata[k];
        }
    }
}
