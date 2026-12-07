// ==============================================================================
// qte_paper6_512_kernel.cu
// ==============================================================================
// Awen Grid — Paper VI Step 1: 512^3 (134.2M-Node) Continuum Convergence,
// 512-Hopfion Macro-Crystal, and 2nd-Order Acoustic Metric Lensing Kernels.
//
// Targets: NVIDIA SM 8.9 (RTX 4070) & SM 7.5 (RTX 2080 SUPER)
// Runtime: Standalone NVRTC (zero external headers; PyTorch & CuPy compatible)
//
// Key Memory Optimization for 512^3+ Lattices:
//   All FP64 diagnostic reductions use fixed-grid grid-stride loops (2048 blocks)
//   requiring < 0.5 MB of reduction scratch VRAM and computing max| ||Psi||^2 - 1 |
//   and finiteness in-register without allocating temporary 512 MB PyTorch tensors.
//
// License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
// ==============================================================================

__device__ __forceinline__ float4 eval_single_hopfion(
    float lx, float ly, float lz, float rcore, float q_chirality, int anti_mode
) {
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

__device__ __forceinline__ float3 hopf_project(float4 q) {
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

// ==============================================================================
// 1. Block A & B Initializers + Fused Evolution Steps
// ==============================================================================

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

extern "C" __global__ void init_hopfion_crystal_3d_kernel(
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
        float u = r / rcore;
        float alpha = 3.141592653589793f * (1.0f - u) * (1.0f - u) * (1.0f + 2.0f * u);
        float sa = sinf(alpha) / r;
        qw = cosf(alpha);
        qx = sign_q * sa * lx;
        qy = sa * ly;
        qz = sa * lz;
    } else if (r <= 1e-6f) {
        qw = -1.0f;
    }

    float inv_n = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
    reinterpret_cast<float4*>(psi_out)[idx] = make_float4(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);
}

extern "C" __global__ void dual_hopfion_collider_step(
    const float* __restrict__ psi_in,
    float* __restrict__ psi_out,
    int D, int H, int W,
    double d_lam, double d_kappa_h,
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

    float lam = (float)d_lam, kh = (float)d_kappa_h;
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

    float dxw = 0.5f * (xf.x - xn.x), dxi = 0.5f * (xf.y - xn.y), dxj = 0.5f * (xf.z - xn.z), dxk = 0.5f * (xf.w - xn.w);
    float dyw = 0.5f * (yf.x - yn.x), dyi = 0.5f * (yf.y - yn.y), dyj = 0.5f * (yf.z - yn.z), dyk = 0.5f * (yf.w - yn.w);
    float dzw = 0.5f * (zf.x - zn.x), dzi = 0.5f * (zf.y - zn.y), dzj = 0.5f * (zf.z - zn.z), dzk = 0.5f * (zf.w - zn.w);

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

    float lam_eff = lam / (1.0f + kh * f_3d_sq);
    float wc = 1.0f - lam_eff;
    float wn = lam_eff * (1.0f / 6.0f);

    float mw = wc * c.x + wn * (xn.x + xf.x + yn.x + yf.x + zn.x + zf.x);
    float mx = wc * c.y + wn * (xn.y + xf.y + yn.y + yf.y + zn.y + zf.y);
    float my = wc * c.z + wn * (xn.z + xf.z + yn.z + yf.z + zn.z + zf.z);
    float mz = wc * c.w + wn * (xn.w + xf.w + yn.w + yf.w + zn.w + zf.w);

    if (fabsf(eps_col) > 1e-7f || fabsf(eps_bias) > 1e-7f) {
        float dist_edge = fminf((float)z, (float)(D - 1 - z));
        float edge_taper = (w_edge > 1e-4f) ? tanhf(dist_edge / w_edge) : 1.0f;
        float ez_local = -eps_col * tanhf(((float)z - z_mid) / w_ramp) * edge_taper + eps_bias;
        if (fabsf(ez_local) > 1e-7f) {
            float vz = (lam * (1.0f / 3.0f)) * ez_local;
            float hz2 = 0.5f * vz * vz;
            mw += (-vz * dzw + hz2 * (zf.x - 2.0f * c.x + zn.x));
            mx += (-vz * dzi + hz2 * (zf.y - 2.0f * c.y + zn.y));
            my += (-vz * dzj + hz2 * (zf.z - 2.0f * c.z + zn.z));
            mz += (-vz * dzk + hz2 * (zf.w - 2.0f * c.w + zn.w));
        }
    }

    float4 out_q = apply_rhc_rotor(
        make_float4(mw, mx, my, mz),
        bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta
    );
    reinterpret_cast<float4*>(psi_out)[idx] = out_q;
}

// ==============================================================================
// 2. Grid-Stride FP64 Collider Diagnostics (24 sum channels + max_norm_err + nan)
// ==============================================================================

extern "C" __global__ void collider_diagnostics_gridstride_kernel(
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
    // 128 threads x 26 FP64 channels = 26 KB shared memory
    // [0..23]: identical to Paper V collider diagnostics
    // [24]   : max | ||Psi||^2 - 1 | (reduced via fmax)
    // [25]   : count of non-finite floats (reduced via sum)
    __shared__ double sdata[128 * 26];
    int tid = threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    size_t wh = (size_t)W * (size_t)H;

    double acc[24];
    for (int k = 0; k < 24; ++k) acc[k] = 0.0;
    double max_nerr = 0.0;
    double nan_cnt = 0.0;

    const float4* g_curr = reinterpret_cast<const float4*>(psi_curr);
    const float4* g_prev = reinterpret_cast<const float4*>(psi_prev);
    float4 bg = make_float4((float)d_bgw, (float)d_bgx, (float)d_bgy, (float)d_bgz);
    float4 bg_conj = make_float4(bg.x, -bg.y, -bg.z, -bg.w);

    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid; idx < N; idx += stride) {
        int z = (int)(idx / wh);
        size_t rem = idx - (size_t)z * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        float4 c  = g_curr[idx];
        double nsq = (double)c.x * c.x + (double)c.y * c.y + (double)c.z * c.z + (double)c.w * c.w;
        if (!isfinite(nsq)) {
            nan_cnt += 1.0;
            continue;
        }
        double ne = fabs(nsq - 1.0);
        if (ne > max_nerr) max_nerr = ne;

        float4 xf = g_curr[(size_t)z * wh + (size_t)y * W + xp];
        float4 xn = g_curr[(size_t)z * wh + (size_t)y * W + xm];
        float4 yf = g_curr[(size_t)z * wh + (size_t)yp * W + x];
        float4 yn = g_curr[(size_t)z * wh + (size_t)ym * W + x];
        float4 zf = g_curr[(size_t)zp * wh + (size_t)y * W + x];
        float4 zn = g_curr[(size_t)zm * wh + (size_t)y * W + x];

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

        double gx2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3;
        double gy2 = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
        double gz2 = dz0 * dz0 + dz1 * dz1 + dz2 * dz2 + dz3 * dz3;
        double e_grad = 0.5 * (gx2 + gy2 + gz2);
        double t_zz   = 0.5 * (gz2 - gx2 - gy2);

        float4 p_rot = apply_rhc_rotor(
            g_prev[idx],
            (float)d_bw, (float)d_bx, (float)d_by, (float)d_bz,
            (float)d_aw, (float)d_ax, (float)d_ay, (float)d_az,
            (float)d_fw, (float)d_fx, (float)d_eta
        );
        float4 dt_q = make_float4(c.x - p_rot.x, c.y - p_rot.y, c.z - p_rot.z, c.w - p_rot.w);
        double e_kin = 0.5 * ((double)dt_q.x * dt_q.x + (double)dt_q.y * dt_q.y
                            + (double)dt_q.z * dt_q.z + (double)dt_q.w * dt_q.w);

        float4 rel_c = q_mul(bg_conj, c);
        double d_raw = 1.0 - (double)rel_c.x - 0.05;
        double w_core = (d_raw > 0.0) ? (d_raw * d_raw) : 0.0;
        double az = 6.283185307179586 * (double)z / (double)D;
        double cz_w = w_core * cos(az);
        double sz_w = w_core * sin(az);

        if ((double)z < d_z_mid) {
            acc[0]  += det4;
            acc[16] += cz_w;
            acc[17] += sz_w;
        } else {
            acc[1]  += det4;
            acc[18] += cz_w;
            acc[19] += sz_w;
        }
        acc[2]  += e_grad;
        acc[3]  += e_kin;
        acc[4]  += t_zz;
        acc[20] += cz_w;
        acc[21] += sz_w;

        if (fabs((double)z - d_z_mid) <= (double)slab_half_width) {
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

            double Bx = triple_prod(n_c, dn_y, dn_z);
            double By = triple_prod(n_c, dn_z, dn_x);
            double Bz = triple_prod(n_c, dn_x, dn_y);
            double Ex = triple_prod(n_c, dn_t, dn_x);
            double Ey = triple_prod(n_c, dn_t, dn_y);
            double Ez = triple_prod(n_c, dn_t, dn_z);

            double Sx = Ey * Bz - Ez * By;
            double Sy = Ez * Bx - Ex * Bz;
            double Sz = Ex * By - Ey * Bx;
            double B_mag = sqrt(Bx * Bx + By * By + Bz * Bz);
            double E_mag = sqrt(Ex * Ex + Ey * Ey + Ez * Ez);
            double S_mag = sqrt(Sx * Sx + Sy * Sy + Sz * Sz);
            double phi_sc = 0.5 * (Ex * Ex + Ey * Ey + Ez * Ez + Bx * Bx + By * By + Bz * Bz);
            double p_im = sqrt((double)rel_c.y * rel_c.y + (double)rel_c.z * rel_c.z + (double)rel_c.w * rel_c.w);

            acc[5]  += t_zz;
            acc[6]  += phi_sc;
            acc[7]  += Bx;
            acc[8]  += By;
            acc[9]  += Bz;
            acc[10] += B_mag;
            acc[11] += Sx;
            acc[12] += Sy;
            acc[13] += Sz;
            acc[14] += S_mag;
            acc[15] += E_mag;
            acc[22] += w_core * fabs((double)rel_c.x);
            acc[23] += w_core * p_im;
        }
    }

    for (int k = 0; k < 24; ++k) sdata[tid * 26 + k] = acc[k];
    sdata[tid * 26 + 24] = max_nerr;
    sdata[tid * 26 + 25] = nan_cnt;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 24; ++k) sdata[tid * 26 + k] += sdata[(tid + s) * 26 + k];
            double other_ne = sdata[(tid + s) * 26 + 24];
            if (other_ne > sdata[tid * 26 + 24]) sdata[tid * 26 + 24] = other_ne;
            sdata[tid * 26 + 25] += sdata[(tid + s) * 26 + 25];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 26; ++k) block_sums[(size_t)blockIdx.x * 26 + k] = sdata[k];
    }
}

// ==============================================================================
// 3. Block B: Grid-Stride FP64 Macro-Crystal Diagnostics (512 Hopfions @ 512^3)
// ==============================================================================

extern "C" __global__ void crystal_diagnostics_gridstride_kernel(
    const float* __restrict__ psi_curr,
    double* __restrict__ block_sums,
    int D, int H, int W, int cell_size,
    double d_bgw, double d_bgx, double d_bgy, double d_bgz
) {
    // 128 threads x 10 FP64 channels:
    // [0]: Signed B_S3 raw det4 sum
    // [1]: Checkerboard-parity-weighted det4 sum (yields exact mean |B| per knot)
    // [2]: Sum |det4|
    // [3]: 3D neighbor alignment sum
    // [4]: FoldCoh = sqrt(w^2 + x^2) sum
    // [5]: Gradient energy sum
    // [6]: Active core voxel count (1 - <Psi, Psi_vac> > 0.05)
    // [7]: Global magnetization vector norm helper -> sum <Psi, Psi_vac>
    // [8]: max | ||Psi||^2 - 1 | (reduced via fmax)
    // [9]: non-finite count
    __shared__ double sdata[128 * 10];
    int tid = threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    size_t wh = (size_t)W * (size_t)H;

    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double max_nerr = 0.0, nan_cnt = 0.0;
    const float4* g = reinterpret_cast<const float4*>(psi_curr);

    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid; idx < N; idx += stride) {
        int z = (int)(idx / wh);
        size_t rem = idx - (size_t)z * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        float4 c  = g[idx];
        double nsq = (double)c.x * c.x + (double)c.y * c.y + (double)c.z * c.z + (double)c.w * c.w;
        if (!isfinite(nsq)) { nan_cnt += 1.0; continue; }
        double ne = fabs(nsq - 1.0);
        if (ne > max_nerr) max_nerr = ne;

        float4 xf = g[(size_t)z * wh + (size_t)y * W + xp];
        float4 xn = g[(size_t)z * wh + (size_t)y * W + xm];
        float4 yf = g[(size_t)z * wh + (size_t)yp * W + x];
        float4 yn = g[(size_t)z * wh + (size_t)ym * W + x];
        float4 zf = g[(size_t)zp * wh + (size_t)y * W + x];
        float4 zn = g[(size_t)zm * wh + (size_t)y * W + x];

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

        int cz = z / cell_size, cy = y / cell_size, cx = x / cell_size;
        double parity = (((cz + cy + cx) & 1) == 0) ? 1.0 : -1.0;

        double al_x = (double)c.x * xf.x + (double)c.y * xf.y + (double)c.z * xf.z + (double)c.w * xf.w;
        double al_y = (double)c.x * yf.x + (double)c.y * yf.y + (double)c.z * yf.z + (double)c.w * yf.w;
        double al_z = (double)c.x * zf.x + (double)c.y * zf.y + (double)c.z * zf.z + (double)c.w * zf.w;

        double gx2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3;
        double gy2 = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
        double gz2 = dz0 * dz0 + dz1 * dz1 + dz2 * dz2 + dz3 * dz3;
        double dot_vac = (double)c.x * d_bgw + (double)c.y * d_bgx + (double)c.z * d_bgy + (double)c.w * d_bgz;

        acc[0] += det4;
        acc[1] += parity * det4;
        acc[2] += fabs(det4);
        acc[3] += (al_x + al_y + al_z) / 3.0;
        acc[4] += sqrt((double)c.x * c.x + (double)c.y * c.y);
        acc[5] += 0.5 * (gx2 + gy2 + gz2);
        if ((1.0 - dot_vac) > 0.05) acc[6] += 1.0;
        acc[7] += dot_vac;
    }

    for (int k = 0; k < 8; ++k) sdata[tid * 10 + k] = acc[k];
    sdata[tid * 10 + 8] = max_nerr;
    sdata[tid * 10 + 9] = nan_cnt;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 8; ++k) sdata[tid * 10 + k] += sdata[(tid + s) * 10 + k];
            if (sdata[(tid + s) * 10 + 8] > sdata[tid * 10 + 8]) sdata[tid * 10 + 8] = sdata[(tid + s) * 10 + 8];
            sdata[tid * 10 + 9] += sdata[(tid + s) * 10 + 9];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 10; ++k) block_sums[(size_t)blockIdx.x * 10 + k] = sdata[k];
    }
}

// ==============================================================================
// 4. Block C: 2nd-Order Relativistic S^3 Wave Acoustic Metric Lensing & Shapiro Delay
// ==============================================================================
// Emergent optical/acoustic refractive index from Maurer-Cartan Skyrme curvature:
//     c_eff^2(x) = c0^2 / (1 + kappa_h * F_3D^2(x))
//     n_eff(x)   = sqrt(1 + kappa_h * F_3D^2(x)) >= 1
//
// Wave evolution (exact 3-buffer leapfrog on S^3, eta = 1.00 lossless Goldstone):
//     Psi_{n+1} = normalize( 2*Psi_n - Psi_{n-1} + c_eff^2(x) * Lap_6(Psi_n) )

extern "C" __global__ void init_acoustic_lens_kernel(
    float* __restrict__ psi_prev,
    float* __restrict__ psi_curr,
    int D, int H, int W,
    int lens_mode,      // 0 = flat vacuum, 1 = single Hopfion, 2 = compressed S^3-conjugate pair
    double d_rcore,
    double d_sep_half,
    double d_amp,       // 0.0 = lens-only baseline, >0 = lens + right-moving Goldstone probe packet
    double d_x0, double d_y0, double d_z0,
    double d_sig_x, double d_sig_perp,
    double d_kx, double d_c0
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
    float zc = 0.5f * (float)(D - 1);
    float lx = (float)x - xc;
    float ly = (float)y - yc;
    float lz = (float)z - zc;

    float4 base = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    if (lens_mode == 1) {
        base = eval_single_hopfion(lx, ly, lz, (float)d_rcore, 1.0f, 2);
    } else if (lens_mode == 2) {
        float sh = (float)d_sep_half;
        float4 h1 = eval_single_hopfion(lx, ly, lz + sh, (float)d_rcore,  1.0f, 2);
        float4 h2 = eval_single_hopfion(lx, ly, lz - sh, (float)d_rcore, -1.0f, 2);
        base = q_mul(h1, h2);
        float inv_n = rsqrtf(base.x * base.x + base.y * base.y + base.z * base.z + base.w * base.w + 1e-12f);
        base = make_float4(base.x * inv_n, base.y * inv_n, base.z * inv_n, base.w * inv_n);
    }

    float4 q_curr = base;
    float4 q_prev = base;

    if (d_amp > 0.0) {
        float amp = (float)d_amp;
        float dy = (float)y - (float)d_y0;
        float dz = (float)z - (float)d_z0;
        float inv_2sp = 0.5f / ((float)d_sig_perp * (float)d_sig_perp);
        float env_yz = expf(-(dy * dy + dz * dz) * inv_2sp);

        if (env_yz > 1e-7f) {
            float inv_2sx = 0.5f / ((float)d_sig_x * (float)d_sig_x);
            float kx = (float)d_kx;
            float c0 = (float)d_c0;

            // t = 0 (psi_curr)
            float dx0 = (float)x - (float)d_x0;
            float th0 = amp * env_yz * expf(-dx0 * dx0 * inv_2sx) * cosf(kx * dx0);
            float4 p0 = make_float4(cosf(th0), 0.0f, sinf(th0), 0.0f);
            q_curr = q_mul(base, p0);

            // t = -1 (psi_prev -> exact +X group velocity c0)
            float dxm = (float)x - ((float)d_x0 - c0);
            float thm = amp * env_yz * expf(-dxm * dxm * inv_2sx) * cosf(kx * dxm);
            float4 pm = make_float4(cosf(thm), 0.0f, sinf(thm), 0.0f);
            q_prev = q_mul(base, pm);
        }
    }

    reinterpret_cast<float4*>(psi_prev)[idx] = q_prev;
    reinterpret_cast<float4*>(psi_curr)[idx] = q_curr;
}

extern "C" __global__ void wave_acoustic_metric_step_kernel(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    float* __restrict__ psi_next,
    int D, int H, int W,
    double d_c0_sq,
    double d_kappa_h
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float c0_sq = (float)d_c0_sq;
    float kh = (float)d_kappa_h;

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
    float4 p  = g_prev[idx];
    float4 xf = g_curr[(size_t)z * wh + (size_t)y * W + xp];
    float4 xn = g_curr[(size_t)z * wh + (size_t)y * W + xm];
    float4 yf = g_curr[(size_t)z * wh + (size_t)yp * W + x];
    float4 yn = g_curr[(size_t)z * wh + (size_t)ym * W + x];
    float4 zf = g_curr[(size_t)zp * wh + (size_t)y * W + x];
    float4 zn = g_curr[(size_t)zm * wh + (size_t)y * W + x];

    // Maurer-Cartan 3-plane curvature F_3D^2 -> emergent refractive index n_eff^2 = 1 + kh * F_3D^2
    float c_eff_sq = c0_sq;
    if (kh > 0.0f) {
        float dxw = 0.5f * (xf.x - xn.x), dxi = 0.5f * (xf.y - xn.y), dxj = 0.5f * (xf.z - xn.z), dxk = 0.5f * (xf.w - xn.w);
        float dyw = 0.5f * (yf.x - yn.x), dyi = 0.5f * (yf.y - yn.y), dyj = 0.5f * (yf.z - yn.z), dyk = 0.5f * (yf.w - yn.w);
        float dzw = 0.5f * (zf.x - zn.x), dzi = 0.5f * (zf.y - zn.y), dzj = 0.5f * (zf.z - zn.z), dzk = 0.5f * (zf.w - zn.w);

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
        c_eff_sq = c0_sq / (1.0f + kh * f_3d_sq);
    }

    float lap_w = xf.x + xn.x + yf.x + yn.x + zf.x + zn.x - 6.0f * c.x;
    float lap_x = xf.y + xn.y + yf.y + yn.y + zf.y + zn.y - 6.0f * c.y;
    float lap_y = xf.z + xn.z + yf.z + yn.z + zf.z + zn.z - 6.0f * c.z;
    float lap_z = xf.w + xn.w + yf.w + yn.w + zf.w + zn.w - 6.0f * c.w;

    float nw = 2.0f * c.x - p.x + c_eff_sq * lap_w;
    float nx = 2.0f * c.y - p.y + c_eff_sq * lap_x;
    float ny = 2.0f * c.z - p.z + c_eff_sq * lap_y;
    float nz = 2.0f * c.w - p.w + c_eff_sq * lap_z;

    float inv_n = rsqrtf(nw * nw + nx * nx + ny * ny + nz * nz + 1e-12f);
    reinterpret_cast<float4*>(psi_next)[idx] = make_float4(nw * inv_n, nx * inv_n, ny * inv_n, nz * inv_n);
}

// Compute analytical refractive index n_eff(x, y, z_mid) on the midplane slice z = z_slice
// for direct comparison of observed wave deflection vs. Eikonal acoustic-metric integral.
extern "C" __global__ void extract_midplane_neff_kernel(
    const float* __restrict__ psi_curr,
    float* __restrict__ neff_out,
    int D, int H, int W, int z_slice, double d_kappa_h
) {
    size_t idx2d = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t M = (size_t)H * (size_t)W;
    if (idx2d >= M) return;

    int y = (int)(idx2d / (size_t)W);
    int x = (int)(idx2d - (size_t)y * (size_t)W);
    int z = z_slice;
    size_t wh = (size_t)W * (size_t)H;
    size_t idx = (size_t)z * wh + idx2d;

    int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
    int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

    const float4* g = reinterpret_cast<const float4*>(psi_curr);
    float4 c  = g[idx];
    float4 xf = g[(size_t)z * wh + (size_t)y * W + xp];
    float4 xn = g[(size_t)z * wh + (size_t)y * W + xm];
    float4 yf = g[(size_t)z * wh + (size_t)yp * W + x];
    float4 yn = g[(size_t)z * wh + (size_t)ym * W + x];
    float4 zf = g[(size_t)zp * wh + (size_t)y * W + x];
    float4 zn = g[(size_t)zm * wh + (size_t)y * W + x];

    float dxw = 0.5f * (xf.x - xn.x), dxi = 0.5f * (xf.y - xn.y), dxj = 0.5f * (xf.z - xn.z), dxk = 0.5f * (xf.w - xn.w);
    float dyw = 0.5f * (yf.x - yn.x), dyi = 0.5f * (yf.y - yn.y), dyj = 0.5f * (yf.z - yn.z), dyk = 0.5f * (yf.w - yn.w);
    float dzw = 0.5f * (zf.x - zn.x), dzi = 0.5f * (zf.y - zn.y), dzj = 0.5f * (zf.z - zn.z), dzk = 0.5f * (zf.w - zn.w);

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
    neff_out[idx2d] = sqrtf(1.0f + (float)d_kappa_h * f_3d_sq);
}
