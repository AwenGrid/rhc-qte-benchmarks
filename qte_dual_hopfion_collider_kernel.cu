// ==============================================================================
// qte_dual_hopfion_collider_kernel.cu
// ==============================================================================
// Awen Grid — Milestone 3 Dual-Hopfion Digital Collider CUDA C++ Kernels
// Targets: NVIDIA SM 8.9 (Ada Lovelace / RTX 4070) & SM 7.5 (Turing / RTX 2080S)
// Runtime: Standalone NVRTC (zero header dependencies; PyTorch & CuPy compatible)
//
// Kernels:
//   1. init_dual_hopfion_3d_kernel : Seeds two 3D Hopfions (Q_H1, Q_H2 in {+1,-1})
//        at z1 and z2 via exact S^3 quaternion composition Psi_0 = Psi_1 * Psi_2.
//   2. dual_hopfion_collider_step  : Single-pass float4 evolution fusing:
//        - 3D SO(4)-invariant Maurer-Cartan currents L_a = Im(conj(c)*d_a c)
//        - Non-abelian 3-plane Skyrme-Faddeev curvature impedance lam_eff(x)
//        - Converging Lost-2 2nd-order Lax-Wendroff head-on collision advection
//          with optional 31/24 Difference-7 toggle bias (eps_bias)
//        - 120-deg cyclic adjoint permutation + Golden Angle Clifford fold
//        - Dynamic Dedekind Eta damping (eta_tax) + optional 4D Langevin noise
//        - Unit S^3 projection (rsqrtf)
//   3. collider_diagnostics_reduce_kernel : 24-channel FP64 reduction (128-thread
//        blocks -> 24 KB shared mem) measuring exact half-space Pontryagin degrees
//        B_S3^(+), B_S3^(-), gauge-covariant emergent Hopf-Faddeev E & B fields,
//        Poynting flux S = E x B, longitudinal stress T_zz, scalar Still-Point
//        potential Phi_scalar = 0.5*(|E|^2 + |B|^2), dipole/Poynting voidance
//        ratios at the collision slab, and knot/COM periodic z-centroids.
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

__device__ __forceinline__ float4 eval_single_hopfion(
    float lx, float ly, float lz, float rcore, float q_chirality, int anti_mode
) {
    // q_chirality >= 0 -> Q_H = +1 (CW: (-x, +y, +z))
    // q_chirality <  0 -> Q_H = -1 (CCW):
    //   anti_mode == 0 : x-axis reflection  (+x, +y, +z)
    //   anti_mode == 1 : z-plane mirror     (-x, +y, -z)
    //   anti_mode == 2 : full S^3 conjugate (+x, -y, -z) [exact su(2) inverse]
    float r = sqrtf(lx * lx + ly * ly + lz * lz);
    float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
    if (r < rcore && r > 1e-6f) {
        float u = r / rcore;
        float alpha = 3.141592653589793f * (1.0f - u) * (1.0f - u) * (1.0f + 2.0f * u);
        float sa = sinf(alpha) / r;
        float sx = -1.0f, sy = 1.0f, sz = 1.0f;
        if (q_chirality < 0.0f) {
            if (anti_mode == 0) { sx = 1.0f; sy = 1.0f; sz = 1.0f; }
            else if (anti_mode == 1) { sx = -1.0f; sy = 1.0f; sz = -1.0f; }
            else { sx = 1.0f; sy = -1.0f; sz = -1.0f; }
        }
        qw = cosf(alpha);
        qx = sx * sa * lx;
        qy = sy * sa * ly;
        qz = sz * sa * lz;
    } else if (r <= 1e-6f) {
        qw = -1.0f;
    }
    float inv_n = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
    return make_float4(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);
}

__device__ __forceinline__ float4 q_mul(float4 a, float4 b) {
    return make_float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

__device__ __forceinline__ float4 apply_rhc_rotor(
    float4 m,
    float bw, float bx, float by, float bz,
    float aw, float ax, float ay, float az,
    float fw, float fx, float eta
) {
    float lw = bw * m.x - bx * m.y - by * m.z - bz * m.w;
    float lx = bw * m.y + bx * m.x + by * m.w - bz * m.z;
    float ly = bw * m.z - bx * m.w + by * m.x + bz * m.y;
    float lz = bw * m.w + bx * m.z - by * m.y + bz * m.x;

    float sw = lw * aw - lx * ax - ly * ay - lz * az;
    float sx = lw * ax + lx * aw + ly * az - lz * ay;
    float sy = lw * ay - lx * az + ly * aw + lz * ax;
    float sz = lw * az + lx * ay - ly * ax + lz * aw;

    float nw = sw * fw - sx * fx;
    float nx = sw * fx + sx * fw;
    float ny = (sy * fw + sz * fx) * eta;
    float nz = (sz * fw - sy * fx) * eta;
    float inv_n = rsqrtf(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12f);
    return make_float4(nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n);
}

extern "C" __global__ void init_dual_hopfion_3d_kernel(
    float* __restrict__ psi_out,
    int D, int H, int W,
    double d_z1, double d_z2,
    double d_rcore,
    double d_q1, double d_q2,
    int anti_mode
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    size_t wh = (size_t)W * (size_t)H;
    int z = (int)(idx / wh);
    size_t rem = idx - (size_t)z * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    float xc = 0.5f * (float)(W - 1);
    float yc = 0.5f * (float)(H - 1);
    float lx = (float)x - xc;
    float ly = (float)y - yc;

    float4 h1 = eval_single_hopfion(lx, ly, (float)z - (float)d_z1, (float)d_rcore, (float)d_q1, anti_mode);
    float4 h2 = eval_single_hopfion(lx, ly, (float)z - (float)d_z2, (float)d_rcore, (float)d_q2, anti_mode);
    float4 comp = q_mul(h1, h2);
    float inv_n = rsqrtf(comp.x * comp.x + comp.y * comp.y + comp.z * comp.z + comp.w * comp.w + 1e-12f);
    reinterpret_cast<float4*>(psi_out)[idx] = make_float4(
        comp.x * inv_n, comp.y * inv_n, comp.z * inv_n, comp.w * inv_n
    );
}

extern "C" __global__ void dual_hopfion_collider_step(
    const float* __restrict__ psi_in,
    float* __restrict__ psi_out,
    int D, int H, int W, int step_idx,
    double d_lam, double d_kappa_h, double d_sigma,
    double d_eps_collide, double d_eps_bias,
    double d_z_mid, double d_w_ramp, double d_w_edge,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h, sigma = (float)d_sigma;
    float eps_col = (float)d_eps_collide, eps_bias = (float)d_eps_bias;
    float z_mid = (float)d_z_mid, w_ramp = (float)d_w_ramp, w_edge = (float)d_w_edge;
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

    float cxy_i = 2.0f * (lxj * lyk - lxk * lyj), cxy_j = 2.0f * (lxk * lyi - lxi * lyk), cxy_k = 2.0f * (lxi * lyj - lxj * lyi);
    float cyz_i = 2.0f * (lyj * lzk - lyk * lzj), cyz_j = 2.0f * (lyk * lzi - lyi * lzk), cyz_k = 2.0f * (lyi * lzj - lyj * lzi);
    float czx_i = 2.0f * (lzj * lxk - lzk * lxj), czx_j = 2.0f * (lzk * lxi - lzi * lxk), czx_k = 2.0f * (lzi * lxj - lzj * lxi);

    float f_3d_sq = (cxy_i * cxy_i + cxy_j * cxy_j + cxy_k * cxy_k)
                  + (cyz_i * cyz_i + cyz_j * cyz_j + cyz_k * cyz_k)
                  + (czx_i * czx_i + czx_j * czx_j + czx_k * czx_k);

    // Derrick-saturated curvature-impeded diffusion
    float lam_eff = lam / (1.0f + kh * f_3d_sq);
    float wc = 1.0f - lam_eff;
    float wn = lam_eff * (1.0f / 6.0f);

    float mw = wc * c.x + wn * (xn.x + xf.x + yn.x + yf.x + zn.x + zf.x);
    float mx = wc * c.y + wn * (xn.y + xf.y + yn.y + yf.y + zn.y + zf.y);
    float my = wc * c.z + wn * (xn.z + xf.z + yn.z + yf.z + zn.z + zf.z);
    float mz = wc * c.w + wn * (xn.w + xf.w + yn.w + yf.w + zn.w + zf.w);

    // Converging Lost-2 Head-On Collision Advection (2nd-order Lax-Wendroff along Z)
    float dist_edge = fminf((float)z, (float)(D - 1 - z));
    float edge_taper = (w_edge > 1e-4f) ? tanhf(dist_edge / w_edge) : 1.0f;
    float ez_local = -eps_col * tanhf(((float)z - z_mid) / w_ramp) * edge_taper + eps_bias;

    if (fabsf(ez_local) > 1e-7f) {
        float vz = (lam * (1.0f / 3.0f)) * ez_local;
        float hz2 = 0.5f * vz * vz;
        float d2zw = zf.x - 2.0f * c.x + zn.x;
        float d2zi = zf.y - 2.0f * c.y + zn.y;
        float d2zj = zf.z - 2.0f * c.z + zn.z;
        float d2zk = zf.w - 2.0f * c.w + zn.w;

        mw += (-vz * dzw + hz2 * d2zw);
        mx += (-vz * dzi + hz2 * d2zi);
        my += (-vz * dzj + hz2 * d2zj);
        mz += (-vz * dzk + hz2 * d2zk);
    }

    // 120-deg cyclic adjoint permutation + Golden Angle fold + Dedekind Eta damping
    float4 m_vec = make_float4(mw, mx, my, mz);
    float4 out_q = apply_rhc_rotor(m_vec, bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);

    if (sigma > 0.0f) {
        unsigned int seed_u = (unsigned int)idx ^ ((unsigned int)step_idx * 1664525u + 1013904223u);
        float2 g01 = box_muller(seed_u * 4u + 0u, seed_u * 4u + 1u);
        float2 g23 = box_muller(seed_u * 4u + 2u, seed_u * 4u + 3u);
        out_q.x += sigma * g01.x;
        out_q.y += sigma * g01.y;
        out_q.z += sigma * g23.x;
        out_q.w += sigma * g23.y;
        float inv_n = rsqrtf(out_q.x * out_q.x + out_q.y * out_q.y + out_q.z * out_q.z + out_q.w * out_q.w + 1e-12f);
        out_q = make_float4(out_q.x * inv_n, out_q.y * inv_n, out_q.z * inv_n, out_q.w * inv_n);
    }

    reinterpret_cast<float4*>(psi_out)[idx] = out_q;
}

__device__ __forceinline__ float3 hopf_project(float4 q) {
    // Canonical Hopf fibration n = conj(q) * i * q in S^2
    return make_float3(
        q.x * q.x + q.y * q.y - q.z * q.z - q.w * q.w,
        2.0f * (q.y * q.z - q.x * q.w),
        2.0f * (q.y * q.w + q.x * q.z)
    );
}

__device__ __forceinline__ double triple_prod(float3 a, float3 b, float3 c) {
    return (double)a.x * ((double)b.y * (double)c.z - (double)b.z * (double)c.y)
         + (double)a.y * ((double)b.z * (double)c.x - (double)b.x * (double)c.z)
         + (double)a.z * ((double)b.x * (double)c.y - (double)b.y * (double)c.x);
}

extern "C" __global__ void collider_diagnostics_reduce_kernel(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    double* __restrict__ block_sums,
    int D, int H, int W,
    double d_z_mid, int slab_half_width,
    double d_bgw, double d_bgx, double d_bgy, double d_bgz,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    // 128 threads x 24 FP64 channels = 24 KB shared memory (safe on SM 7.5 & SM 8.9)
    // Channels:
    //  [0]     : B_S3^(+) (z < z_mid)
    //  [1]     : B_S3^(-) (z > z_mid)
    //  [2]     : Global gradient energy 0.5*(|Lx|^2 + |Ly|^2 + |Lz|^2)
    //  [3]     : Global covariant kinetic energy 0.5*|Lt_phys|^2
    //  [4]     : Global longitudinal stress T_zz = 0.5*(|Lz|^2 - |Lx|^2 - |Ly|^2)
    //  [5]     : Collision-slab longitudinal stress T_zz
    //  [6]     : Collision-slab scalar Still-Point potential Phi = 0.5*(|E|^2 + |B|^2)
    //  [7..9]  : Collision-slab net emergent Hopf magnetic vector (Bx, By, Bz)
    //  [10]    : Collision-slab total |B|
    //  [11..13]: Collision-slab net Poynting flux S = E x B (Sx, Sy, Sz)
    //  [14]    : Collision-slab total |S|
    //  [15]    : Collision-slab total |E|
    //  [16,17] : Knot-1 (z < z_mid) periodic z-centroid cos/sin
    //  [18,19] : Knot-2 (z > z_mid) periodic z-centroid cos/sin
    //  [20,21] : Global COM periodic z-centroid cos/sin
    //  [22,23] : Collision-slab co-moving |p_w| and ||p_im|| weighted by w_core
    __shared__ double sdata[128 * 24];
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
    size_t N = (size_t)D * (size_t)H * (size_t)W;

    for (int k = 0; k < 24; ++k) sdata[tid * 24 + k] = 0.0;

    if (idx < N) {
        size_t wh = (size_t)W * (size_t)H;
        int z = (int)(idx / wh);
        size_t rem = idx - (size_t)z * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        const float4* g_curr = reinterpret_cast<const float4*>(psi_curr);
        const float4* g_prev = reinterpret_cast<const float4*>(psi_prev);
        float4 c  = g_curr[idx];
        float4 xf = g_curr[(size_t)z * wh + (size_t)y * W + xp];
        float4 xn = g_curr[(size_t)z * wh + (size_t)y * W + xm];
        float4 yf = g_curr[(size_t)z * wh + (size_t)yp * W + x];
        float4 yn = g_curr[(size_t)z * wh + (size_t)ym * W + x];
        float4 zf = g_curr[(size_t)zp * wh + (size_t)y * W + x];
        float4 zn = g_curr[(size_t)zm * wh + (size_t)y * W + x];

        // 4x4 Pontryagin Jacobian determinant in FP64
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

        // SO(4)-invariant gradient norms ||d_a Psi||^2 = ||L_a||^2
        double gx2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3;
        double gy2 = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
        double gz2 = dz0 * dz0 + dz1 * dz1 + dz2 * dz2 + dz3 * dz3;
        double e_grad = 0.5 * (gx2 + gy2 + gz2);
        double t_zz   = 0.5 * (gz2 - gx2 - gy2);

        // Gauge-covariant kinetic velocity current (subtracts uniform RHC vacuum rotation)
        float4 p_rot = apply_rhc_rotor(
            g_prev[idx],
            (float)d_bw, (float)d_bx, (float)d_by, (float)d_bz,
            (float)d_aw, (float)d_ax, (float)d_ay, (float)d_az,
            (float)d_fw, (float)d_fx, (float)d_eta
        );
        float4 dt_q = make_float4(c.x - p_rot.x, c.y - p_rot.y, c.z - p_rot.z, c.w - p_rot.w);
        double e_kin = 0.5 * ((double)dt_q.x * dt_q.x + (double)dt_q.y * dt_q.y
                            + (double)dt_q.z * dt_q.z + (double)dt_q.w * dt_q.w);

        // Co-moving quaternion relative to exact analytical vacuum Psi_vac (gauge-invariant Hopf fibration)
        float4 bg = make_float4((float)d_bgw, (float)d_bgx, (float)d_bgy, (float)d_bgz);
        float4 bg_conj = make_float4(bg.x, -bg.y, -bg.z, -bg.w);

        float4 rel_c  = q_mul(bg_conj, c);
        float4 rel_pr = q_mul(bg_conj, p_rot);
        float3 n_c  = hopf_project(rel_c);
        float3 n_pr = hopf_project(rel_pr);
        float3 dn_t = make_float3(n_c.x - n_pr.x, n_c.y - n_pr.y, n_c.z - n_pr.z);

        float3 n_xf = hopf_project(q_mul(bg_conj, xf));
        float3 n_xn = hopf_project(q_mul(bg_conj, xn));
        float3 n_yf = hopf_project(q_mul(bg_conj, yf));
        float3 n_yn = hopf_project(q_mul(bg_conj, yn));
        float3 n_zf = hopf_project(q_mul(bg_conj, zf));
        float3 n_zn = hopf_project(q_mul(bg_conj, zn));

        float3 dn_x = make_float3(0.5f * (n_xf.x - n_xn.x), 0.5f * (n_xf.y - n_xn.y), 0.5f * (n_xf.z - n_xn.z));
        float3 dn_y = make_float3(0.5f * (n_yf.x - n_yn.x), 0.5f * (n_yf.y - n_yn.y), 0.5f * (n_yf.z - n_yn.z));
        float3 dn_z = make_float3(0.5f * (n_zf.x - n_zn.x), 0.5f * (n_zf.y - n_zn.y), 0.5f * (n_zf.z - n_zn.z));

        // Emergent Faddeev-Hopf magnetic field B_k = 0.5 * eps_ijk n . (d_i n x d_j n)
        // and emergent electric field E_a = n . (d_t n x d_a n)
        double Bx = triple_prod(n_c, dn_y, dn_z);
        double By = triple_prod(n_c, dn_z, dn_x);
        double Bz = triple_prod(n_c, dn_x, dn_y);
        double Ex = triple_prod(n_c, dn_t, dn_x);
        double Ey = triple_prod(n_c, dn_t, dn_y);
        double Ez = triple_prod(n_c, dn_t, dn_z);

        // Poynting flux S = E x B and Scalar Still-Point potential Phi = 0.5*(|E|^2 + |B|^2)
        double Sx = Ey * Bz - Ez * By;
        double Sy = Ez * Bx - Ex * Bz;
        double Sz = Ex * By - Ey * Bx;
        double B_mag = sqrt(Bx * Bx + By * By + Bz * Bz);
        double E_mag = sqrt(Ex * Ex + Ey * Ey + Ez * Ez);
        double S_mag = sqrt(Sx * Sx + Sy * Sy + Sz * Sz);
        double phi_sc = 0.5 * (Ex * Ex + Ey * Ey + Ez * Ez + Bx * Bx + By * By + Bz * Bz);

        // Smooth C^1 core weight for periodic z-centroid tracking
        double d_raw = 1.0 - (double)rel_c.x - 0.05;
        double w_core = (d_raw > 0.0) ? (d_raw * d_raw) : 0.0;
        double az = 6.283185307179586 * (double)z / (double)D;
        double cz_w = w_core * cos(az);
        double sz_w = w_core * sin(az);

        double z_mid = d_z_mid;
        int in_slab = (fabs((double)z - z_mid) <= (double)slab_half_width) ? 1 : 0;

        if ((double)z < z_mid) {
            sdata[tid * 24 + 0]  = det4;
            sdata[tid * 24 + 16] = cz_w;
            sdata[tid * 24 + 17] = sz_w;
        } else {
            sdata[tid * 24 + 1]  = det4;
            sdata[tid * 24 + 18] = cz_w;
            sdata[tid * 24 + 19] = sz_w;
        }

        sdata[tid * 24 + 2]  = e_grad;
        sdata[tid * 24 + 3]  = e_kin;
        sdata[tid * 24 + 4]  = t_zz;
        sdata[tid * 24 + 20] = cz_w;
        sdata[tid * 24 + 21] = sz_w;

        if (in_slab) {
            double p_im = sqrt((double)rel_c.y * rel_c.y + (double)rel_c.z * rel_c.z + (double)rel_c.w * rel_c.w);
            sdata[tid * 24 + 5]  = t_zz;
            sdata[tid * 24 + 6]  = phi_sc;
            sdata[tid * 24 + 7]  = Bx;
            sdata[tid * 24 + 8]  = By;
            sdata[tid * 24 + 9]  = Bz;
            sdata[tid * 24 + 10] = B_mag;
            sdata[tid * 24 + 11] = Sx;
            sdata[tid * 24 + 12] = Sy;
            sdata[tid * 24 + 13] = Sz;
            sdata[tid * 24 + 14] = S_mag;
            sdata[tid * 24 + 15] = E_mag;
            sdata[tid * 24 + 22] = w_core * fabs((double)rel_c.x);
            sdata[tid * 24 + 23] = w_core * p_im;
        }
    }
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 24; ++k) {
                sdata[tid * 24 + k] += sdata[(tid + s) * 24 + k];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 24; ++k) {
            block_sums[(size_t)blockIdx.x * 24 + k] = sdata[k];
        }
    }
}
