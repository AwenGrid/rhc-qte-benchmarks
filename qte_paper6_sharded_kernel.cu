// ==============================================================================
// qte_paper6_sharded_kernel.cu
// ==============================================================================
// Awen Grid — Paper VI Step 2: Halo-Padded Domain-Sharded 3D Quaternionic
// Hopfion CUDA C++ Kernels for Single-GPU 640^3 (262.1M) & Dual-GPU 768^3 (453.0M).
//
// Memory Layout per GPU shard:
//   Tensor shape: (Dz_local + 2, H, W, 4) float32 (float4)
//   - local_z == 0            : Lower periodic ghost halo (from neighbor GPU)
//   - local_z in [1..Dz_local]: Owned interior slices (z_global = z_offset + local_z - 1)
//   - local_z == Dz_local + 1 : Upper periodic ghost halo (from neighbor GPU)
//
// Because ghost halos sit directly at local_z = 0 and Dz_local + 1, the 6-neighbor
// stencil executes branch-free along Z and supports split boundary/interior launches
// for overlapped PCIe halo exchange and dual-GPU compute.
//
// License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
// ==============================================================================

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

// ==============================================================================
// 1. Sharded Hopfion Macro-Crystal Initializer (owned slices local_z in [1..Dz_local])
// ==============================================================================

extern "C" __global__ void sharded_init_crystal_kernel(
    float* __restrict__ psi_out,
    int Dz_local, int H, int W,
    int z_offset, int cell_size, double d_rcore
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)Dz_local * (size_t)H * (size_t)W;
    if (idx >= N) return;

    size_t wh = (size_t)W * (size_t)H;
    int lz0 = (int)(idx / wh);
    size_t rem = idx - (size_t)lz0 * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int z_global = z_offset + lz0;
    int cz = z_global / cell_size, cy = y / cell_size, cx = x / cell_size;
    float sign_q = (((cz + cy + cx) & 1) == 0) ? -1.0f : 1.0f;

    float half_c = 0.5f * (float)cell_size - 0.5f;
    float lx = (float)(x % cell_size) - half_c;
    float ly = (float)(y % cell_size) - half_c;
    float lz = (float)(z_global % cell_size) - half_c;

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
    // Write to padded index (lz0 + 1)
    size_t pad_idx = (size_t)(lz0 + 1) * wh + rem;
    reinterpret_cast<float4*>(psi_out)[pad_idx] = make_float4(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);
}

// ==============================================================================
// 2. Sharded Single-Hopfion Continuum Initializer (for 640^3 R_core=80 check)
// ==============================================================================

extern "C" __global__ void sharded_init_single_hopfion_kernel(
    float* __restrict__ psi_out,
    int Dz_local, int H, int W,
    int z_offset, int D_global, double d_rcore
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)Dz_local * (size_t)H * (size_t)W;
    if (idx >= N) return;

    size_t wh = (size_t)W * (size_t)H;
    int lz0 = (int)(idx / wh);
    size_t rem = idx - (size_t)lz0 * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int z_global = z_offset + lz0;
    float xc = 0.5f * (float)(W - 1);
    float yc = 0.5f * (float)(H - 1);
    float zc = 0.5f * (float)(D_global - 1);
    float lx = (float)x - xc;
    float ly = (float)y - yc;
    float lz = (float)z_global - zc;

    float r = sqrtf(lx * lx + ly * ly + lz * lz);
    float rcore = (float)d_rcore;
    float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;

    if (r < rcore && r > 1e-6f) {
        float u = r / rcore;
        float alpha = 3.141592653589793f * (1.0f - u) * (1.0f - u) * (1.0f + 2.0f * u);
        float sa = sinf(alpha) / r;
        qw = cosf(alpha);
        qx = -sa * lx;
        qy =  sa * ly;
        qz =  sa * lz;
    } else if (r <= 1e-6f) {
        qw = -1.0f;
    }

    float inv_n = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
    size_t pad_idx = (size_t)(lz0 + 1) * wh + rem;
    reinterpret_cast<float4*>(psi_out)[pad_idx] = make_float4(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);
}

// ==============================================================================
// 3. Sharded Fused 3D Evolution Kernel (supports arbitrary z-range [z_beg, z_end))
//    Reads ghost halos at local_z = 0 and Dz_local + 1 branch-free!
// ==============================================================================

extern "C" __global__ void sharded_hopfion_step_kernel(
    const float* __restrict__ psi_in,
    float* __restrict__ psi_out,
    int z_beg, int z_end, int H, int W,
    double d_lam, double d_kappa_h,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    int num_z = z_end - z_beg;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t wh = (size_t)W * (size_t)H;
    size_t N = (size_t)num_z * wh;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h;
    float bw = (float)d_bw, bx = (float)d_bx, by = (float)d_by, bz = (float)d_bz;
    float aw = (float)d_aw, ax = (float)d_ax, ay = (float)d_ay, az = (float)d_az;
    float fw = (float)d_fw, fx = (float)d_fx, eta = (float)d_eta;

    int lz = z_beg + (int)(idx / wh);
    size_t rem = idx - (size_t)(lz - z_beg) * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

    const float4* grid = reinterpret_cast<const float4*>(psi_in);
    size_t z_off = (size_t)lz * wh;
    size_t p_idx = z_off + rem;

    float4 c  = grid[p_idx];
    float4 xf = grid[z_off + (size_t)y * W + xp];
    float4 xn = grid[z_off + (size_t)y * W + xm];
    float4 yf = grid[z_off + (size_t)yp * W + x];
    float4 yn = grid[z_off + (size_t)ym * W + x];
    float4 zf = grid[(size_t)(lz + 1) * wh + rem];
    float4 zn = grid[(size_t)(lz - 1) * wh + rem];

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

    float4 out_q = apply_rhc_rotor(
        make_float4(mw, mx, my, mz),
        bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta
    );
    reinterpret_cast<float4*>(psi_out)[p_idx] = out_q;
}

// ==============================================================================
// 4. Sharded Grid-Stride FP64 Diagnostics Reduction (owned slices [1..Dz_local])
// ==============================================================================

extern "C" __global__ void sharded_crystal_reduce_kernel(
    const float* __restrict__ psi_curr,
    double* __restrict__ block_sums,
    int Dz_local, int H, int W,
    int z_offset, int cell_size,
    double d_bgw, double d_bgx, double d_bgy, double d_bgz
) {
    // 128 threads x 10 FP64 channels:
    // [0]: Signed B_S3 raw det4 sum
    // [1]: Checkerboard-parity-weighted det4 sum
    // [2]: Sum |det4|
    // [3]: 3D neighbor alignment sum
    // [4]: FoldCoh = sqrt(w^2 + x^2) sum
    // [5]: Gradient energy sum
    // [6]: Active core voxel count (1 - <Psi, Psi_vac> > 0.05)
    // [7]: Sum <Psi, Psi_vac>
    // [8]: max | ||Psi||^2 - 1 | (reduced via fmax)
    // [9]: non-finite count
    __shared__ double sdata[128 * 10];
    int tid = threadIdx.x;
    size_t wh = (size_t)W * (size_t)H;
    size_t N = (size_t)Dz_local * wh;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;

    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double max_nerr = 0.0, nan_cnt = 0.0;
    const float4* g = reinterpret_cast<const float4*>(psi_curr);

    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid; idx < N; idx += stride) {
        int lz0 = (int)(idx / wh);
        int lz = lz0 + 1;
        size_t rem = idx - (size_t)lz0 * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        size_t z_off = (size_t)lz * wh;
        float4 c  = g[z_off + rem];
        double nsq = (double)c.x * c.x + (double)c.y * c.y + (double)c.z * c.z + (double)c.w * c.w;
        if (!isfinite(nsq)) { nan_cnt += 1.0; continue; }
        double ne = fabs(nsq - 1.0);
        if (ne > max_nerr) max_nerr = ne;

        float4 xf = g[z_off + (size_t)y * W + xp];
        float4 xn = g[z_off + (size_t)y * W + xm];
        float4 yf = g[z_off + (size_t)yp * W + x];
        float4 yn = g[z_off + (size_t)ym * W + x];
        float4 zf = g[(size_t)(lz + 1) * wh + rem];
        float4 zn = g[(size_t)(lz - 1) * wh + rem];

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

        int z_global = z_offset + lz0;
        int cz = z_global / cell_size, cy = y / cell_size, cx = x / cell_size;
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
