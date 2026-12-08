// ==============================================================================
// qte_paper8_inertia_kernel.cu
// ==============================================================================
// Awen Grid — Paper VIII Block 1A: Dynamic Inertial Mass (m = i, E = ic^2) and
// Relativistic Mass-Shell Dispersion (E^2 - p^2 c^2 = M_0^2 c^4) on T^3 x S^3.
//
// Kernels:
//   1. init_hopfion_boosted_p8_f32 : Seeds a Q_H = +1 3D Hopfion at (x0, y0, z0)
//        with optional Lorentz boost velocity beta_z = v_z / c_lat (setting both
//        Psi_{n-1} and Psi_n consistently for conservative dispersion sweeps).
//   2. stormer_verlet_inertia_step_f32 : True two-step gauge-covariant
//        Stormer-Verlet wave integrator with:
//        - Maurer-Cartan curvature impedance lam_eff(x) = lam / (1 + kH * F^2)
//        - 2nd-order field momentum (1 - gamma) * (Psi_n - M_eta * Psi_{n-1})
//        - Lost-2 Lax-Wendroff thrust drive eps_z (weighted by gamma_drive)
//        - 120-deg cyclic adjoint + configurable Fold angle theta_fold + eta
//        - Exact unit S^3 projection via rsqrtf
//   3. inertia_diagnostics_gridstride_f64 : 16-channel FP64 reduction computing
//        B_S3, circular z-centroid (sin/cos), kinetic energy E_kin, gradient
//        energy E_grad, curvature energy F_3D^2, canonical momentum p_z,
//        core-weighted Real/Imag channels (R/I and Mass Index), core radius,
//        max S^3 norm error, and NaN count.
//
// License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
// ==============================================================================

__device__ __forceinline__ float4 apply_rotor_p8_f32(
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
    return make_float4(nw, nx, ny, nz);
}

__device__ __forceinline__ float4 eval_hopfion_at_f32(
    float lx, float ly, float lz, float rcore, float gamma_L
) {
    // Lorentz contraction along z by gamma_L = 1 / sqrt(1 - beta^2)
    float lz_p = lz * gamma_L;
    float r = sqrtf(lx * lx + ly * ly + lz_p * lz_p);
    float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
    if (r < rcore && r > 1e-6f) {
        float u = r / rcore;
        float alpha = 3.141592653589793f * (1.0f - u) * (1.0f - u) * (1.0f + 2.0f * u);
        float sa = sinf(alpha) / r;
        qw = cosf(alpha);
        qx = -sa * lx;
        qy =  sa * ly;
        qz =  sa * lz_p;
    } else if (r <= 1e-6f) {
        qw = -1.0f;
    }
    float inv_n = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
    return make_float4(qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);
}

extern "C" __global__ void init_hopfion_boosted_p8_f32(
    float* __restrict__ psi_prev_out,
    float* __restrict__ psi_curr_out,
    int D, int H, int W,
    double d_rcore,
    double d_vz,      // initial velocity in voxels/step (0.0 for static rest)
    double d_c_lat    // lattice wave speed c_lat = sqrt(lam / 6)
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

    float rcore = (float)d_rcore;
    float vz = (float)d_vz;
    float c_lat = (float)d_c_lat;
    float beta = (c_lat > 1e-6f) ? (vz / c_lat) : 0.0f;
    float gamma_L = 1.0f / sqrtf(fmaxf(1.0f - beta * beta, 1e-4f));

    // Psi_curr at t = 0, Psi_prev at t = -1 (shifted back by -vz along z)
    float4 p_curr = eval_hopfion_at_f32(lx, ly, lz, rcore, gamma_L);
    float4 p_prev = eval_hopfion_at_f32(lx, ly, lz + vz, rcore, gamma_L);

    reinterpret_cast<float4*>(psi_curr_out)[idx] = p_curr;
    reinterpret_cast<float4*>(psi_prev_out)[idx] = p_prev;
}

extern "C" __global__ void stormer_verlet_inertia_step_f32(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    float* __restrict__ psi_next,
    int D, int H, int W,
    double d_lam, double d_kappa_h,
    double d_gamma_damp, double d_gamma_drive,
    double d_eps_z,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h;
    float gam = (float)d_gamma_damp, gdrv = (float)d_gamma_drive;
    float ez = (float)d_eps_z;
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

    const float4* g_curr = reinterpret_cast<const float4*>(psi_curr);
    const float4* g_prev = reinterpret_cast<const float4*>(psi_prev);

    float4 c  = g_curr[idx];
    float4 xf = g_curr[(size_t)z * wh + (size_t)y * W + xp];
    float4 xn = g_curr[(size_t)z * wh + (size_t)y * W + xm];
    float4 yf = g_curr[(size_t)z * wh + (size_t)yp * W + x];
    float4 yn = g_curr[(size_t)z * wh + (size_t)ym * W + x];
    float4 zf = g_curr[(size_t)zp * wh + (size_t)y * W + x];
    float4 zn = g_curr[(size_t)zm * wh + (size_t)y * W + x];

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
    float wn = lam_eff * (1.0f / 6.0f);
    float lap_w = wn * (xn.x + xf.x + yn.x + yf.x + zn.x + zf.x - 6.0f * c.x);
    float lap_x = wn * (xn.y + xf.y + yn.y + yf.y + zn.y + zf.y - 6.0f * c.y);
    float lap_y = wn * (xn.z + xf.z + yn.z + yf.z + zn.z + zf.z - 6.0f * c.z);
    float lap_z = wn * (xn.w + xf.w + yn.w + yf.w + zn.w + zf.w - 6.0f * c.w);

    // Parallel-transport Psi_{n-1} into Psi_n's gauge frame
    float4 p_rot = apply_rotor_p8_f32(g_prev[idx], bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);
    float pinv = rsqrtf(p_rot.x * p_rot.x + p_rot.y * p_rot.y + p_rot.z * p_rot.z + p_rot.w * p_rot.w + 1e-12f);
    p_rot = make_float4(p_rot.x * pinv, p_rot.y * pinv, p_rot.z * pinv, p_rot.w * pinv);

    float inert = 1.0f - gam;
    float mw = c.x + inert * (c.x - p_rot.x) + lap_w;
    float mx = c.y + inert * (c.y - p_rot.y) + lap_x;
    float my = c.z + inert * (c.z - p_rot.z) + lap_y;
    float mz = c.w + inert * (c.w - p_rot.w) + lap_z;

    if (fabsf(ez) > 1e-8f) {
        float vz = (lam * (1.0f / 3.0f)) * ez;
        float hz2 = 0.5f * vz * vz;
        float d2zw = zf.x - 2.0f * c.x + zn.x;
        float d2zi = zf.y - 2.0f * c.y + zn.y;
        float d2zj = zf.z - 2.0f * c.z + zn.z;
        float d2zk = zf.w - 2.0f * c.w + zn.w;
        mw += gdrv * (-vz * dzw + hz2 * d2zw);
        mx += gdrv * (-vz * dzi + hz2 * d2zi);
        my += gdrv * (-vz * dzj + hz2 * d2zj);
        mz += gdrv * (-vz * dzk + hz2 * d2zk);
    }

    float4 rot = apply_rotor_p8_f32(make_float4(mw, mx, my, mz), bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);
    float inv_n = rsqrtf(rot.x * rot.x + rot.y * rot.y + rot.z * rot.z + rot.w * rot.w + 1e-12f);
    reinterpret_cast<float4*>(psi_next)[idx] = make_float4(rot.x * inv_n, rot.y * inv_n, rot.z * inv_n, rot.w * inv_n);
}

// 16-channel FP64 reduction:
//  [0]  B_S3 (Pontryagin integral)
//  [1]  sin_z_w (circular centroid numerator)
//  [2]  cos_z_w (circular centroid denominator)
//  [3]  sum_w_core (core weight sum)
//  [4]  E_kin = 0.5 * sum |Psi_n - M_eta Psi_{n-1}|^2
//  [5]  E_grad = 0.5 * c_lat^2 * sum |grad Psi_n|^2
//  [6]  E_curv = sum F_3D^2
//  [7]  p_z = -sum <Psi_n - M_eta Psi_{n-1}, d_z Psi_n>
//  [8]  core_real_sum = sum w_core * |Psi_w|
//  [9]  core_imag_sum = sum w_core * |Im(Psi)|
// [10]  core_r_sum = sum w_core * r_perp
// [11]  core_voxels = count(1 - Psi_w > 0.05)
// [12]  E_kin_tang = 0.5 * sum |v_perp|^2 (tangent-projected on S^3)
// [13]  max_norm_err
// [14]  nan_count
// [15]  sum_lam_eff_core (weighted by w_core)
extern "C" __global__ void inertia_diagnostics_gridstride_f64(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    double* __restrict__ block_out,
    int D, int H, int W,
    double d_lam, double d_kappa_h,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    __shared__ double sdata[128 * 16];
    int tid = threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    size_t wh = (size_t)W * (size_t)H;

    double acc[16];
    for (int k = 0; k < 16; ++k) acc[k] = 0.0;

    float bw = (float)d_bw, bx = (float)d_bx, by = (float)d_by, bz = (float)d_bz;
    float aw = (float)d_aw, ax = (float)d_ax, ay = (float)d_ay, az = (float)d_az;
    float fw = (float)d_fw, fx = (float)d_fx, eta = (float)d_eta;
    double c_lat_sq = d_lam / 6.0;
    double two_pi_over_D = 6.2831853071795864769 / (double)D;
    double xc = 0.5 * (double)(W - 1);
    double yc = 0.5 * (double)(H - 1);

    const float4* g_curr = reinterpret_cast<const float4*>(psi_curr);
    const float4* g_prev = reinterpret_cast<const float4*>(psi_prev);

    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
         idx < N;
         idx += (size_t)gridDim.x * (size_t)blockDim.x) {

        int z = (int)(idx / wh);
        size_t rem = idx - (size_t)z * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        float4 c  = g_curr[idx];
        double cw = (double)c.x, cx = (double)c.y, cy = (double)c.z, cz = (double)c.w;
        double n2 = cw * cw + cx * cx + cy * cy + cz * cz;
        if (isnan(n2) || isinf(n2)) {
            acc[14] += 1.0;
            continue;
        }
        double nerr = fabs(n2 - 1.0);
        if (nerr > acc[13]) acc[13] = nerr;

        float4 xf = g_curr[(size_t)z * wh + (size_t)y * W + xp];
        float4 xn = g_curr[(size_t)z * wh + (size_t)y * W + xm];
        float4 yf = g_curr[(size_t)z * wh + (size_t)yp * W + x];
        float4 yn = g_curr[(size_t)z * wh + (size_t)ym * W + x];
        float4 zf = g_curr[(size_t)zp * wh + (size_t)y * W + x];
        float4 zn = g_curr[(size_t)zm * wh + (size_t)y * W + x];

        double dxw = 0.5 * ((double)xf.x - (double)xn.x), dxi = 0.5 * ((double)xf.y - (double)xn.y);
        double dxj = 0.5 * ((double)xf.z - (double)xn.z), dxk = 0.5 * ((double)xf.w - (double)xn.w);
        double dyw = 0.5 * ((double)yf.x - (double)yn.x), dyi = 0.5 * ((double)yf.y - (double)yn.y);
        double dyj = 0.5 * ((double)yf.z - (double)yn.z), dyk = 0.5 * ((double)yf.w - (double)yn.w);
        double dzw = 0.5 * ((double)zf.x - (double)zn.x), dzi = 0.5 * ((double)zf.y - (double)zn.y);
        double dzj = 0.5 * ((double)zf.z - (double)zn.z), dzk = 0.5 * ((double)zf.w - (double)zn.w);

        double lxi = cw * dxi - cx * dxw - cy * dxk + cz * dxj;
        double lxj = cw * dxj + cx * dxk - cy * dxw - cz * dxi;
        double lxk = cw * dxk - cx * dxj + cy * dxi - cz * dxw;
        double lyi = cw * dyi - cx * dyw - cy * dyk + cz * dyj;
        double lyj = cw * dyj + cx * dyk - cy * dyw - cz * dyi;
        double lyk = cw * dyk - cx * dyj + cy * dyi - cz * dyw;
        double lzi = cw * dzi - cx * dzw - cy * dzk + cz * dzj;
        double lzj = cw * dzj + cx * dzk - cy * dzw - cz * dzi;
        double lzk = cw * dzk - cx * dzj + cy * dzi - cz * dzw;

        // Pontryagin density: det(L) / (2 * pi^2)
        double detL = lxi * (lyj * lzk - lyk * lzj)
                    - lxj * (lyi * lzk - lyk * lzi)
                    + lxk * (lyi * lzj - lyj * lzi);
        acc[0] += detL / 19.739208802178716; // 2 * pi^2

        double cxy_i = 2.0 * (lxj * lyk - lxk * lyj), cxy_j = 2.0 * (lxk * lyi - lxi * lyk), cxy_k = 2.0 * (lxi * lyj - lxj * lyi);
        double cyz_i = 2.0 * (lyj * lzk - lyk * lzj), cyz_j = 2.0 * (lyk * lzi - lyi * lzk), cyz_k = 2.0 * (lyi * lzj - lyj * lzi);
        double czx_i = 2.0 * (lzj * lxk - lzk * lxj), czx_j = 2.0 * (lzk * lxi - lzi * lxk), czx_k = 2.0 * (lzi * lxj - lzj * lxi);
        double f2 = (cxy_i * cxy_i + cxy_j * cxy_j + cxy_k * cxy_k)
                  + (cyz_i * cyz_i + cyz_j * cyz_j + cyz_k * cyz_k)
                  + (czx_i * czx_i + czx_j * czx_j + czx_k * czx_k);
        acc[6] += f2;

        // Gradient energy using forward finite differences (matches discrete Laplacian exactly)
        double g2 = ((double)xf.x - cw) * ((double)xf.x - cw) + ((double)xf.y - cx) * ((double)xf.y - cx)
                  + ((double)xf.z - cy) * ((double)xf.z - cy) + ((double)xf.w - cz) * ((double)xf.w - cz)
                  + ((double)yf.x - cw) * ((double)yf.x - cw) + ((double)yf.y - cx) * ((double)yf.y - cx)
                  + ((double)yf.z - cy) * ((double)yf.z - cy) + ((double)yf.w - cz) * ((double)yf.w - cz)
                  + ((double)zf.x - cw) * ((double)zf.x - cw) + ((double)zf.y - cx) * ((double)zf.y - cx)
                  + ((double)zf.z - cy) * ((double)zf.z - cy) + ((double)zf.w - cz) * ((double)zf.w - cz);
        acc[5] += 0.5 * c_lat_sq * g2;

        // Gauge-covariant temporal velocity d_t Psi = Psi_n - M_eta Psi_{n-1}
        float4 pr = apply_rotor_p8_f32(g_prev[idx], bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);
        float pinv = rsqrtf(pr.x * pr.x + pr.y * pr.y + pr.z * pr.z + pr.w * pr.w + 1e-12f);
        double vw = cw - (double)(pr.x * pinv);
        double vx = cx - (double)(pr.y * pinv);
        double vy = cy - (double)(pr.z * pinv);
        double vz = cz - (double)(pr.w * pinv);

        acc[4] += 0.5 * (vw * vw + vx * vx + vy * vy + vz * vz);
        // Tangent-projected velocity on S^3
        double vdotc = vw * cw + vx * cx + vy * cy + vz * cz;
        double tw = vw - vdotc * cw, tx = vx - vdotc * cx, ty = vy - vdotc * cy, tz = vz - vdotc * cz;
        acc[12] += 0.5 * (tw * tw + tx * tx + ty * ty + tz * tz);

        // Canonical field momentum along z: p_z = -<d_t Psi, d_z Psi>
        acc[7] += -(vw * dzw + vx * dzi + vy * dzj + vz * dzk);

        // Core weight from topological energy density (SO(4) gauge invariant: f2 + grad^2)
        double e_dens = f2 + 0.1 * g2;
        if (e_dens > 1e-5) {
            double ang = two_pi_over_D * (double)z;
            acc[1] += e_dens * sin(ang);
            acc[2] += e_dens * cos(ang);
            acc[3] += e_dens;

            double imag_mag = sqrt(cx * cx + cy * cy + cz * cz);
            acc[8] += e_dens * fabs(cw);
            acc[9] += e_dens * imag_mag;
            double r_perp = sqrt(((double)x - xc) * ((double)x - xc) + ((double)y - yc) * ((double)y - yc));
            acc[10] += e_dens * r_perp;
            acc[15] += e_dens * (d_lam / (1.0 + d_kappa_h * f2));
        }
        if (g2 > 0.02) acc[11] += 1.0;
    }

    for (int k = 0; k < 16; ++k) sdata[tid * 16 + k] = acc[k];
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 13; ++k) sdata[tid * 16 + k] += sdata[(tid + s) * 16 + k];
            if (sdata[(tid + s) * 16 + 13] > sdata[tid * 16 + 13]) sdata[tid * 16 + 13] = sdata[(tid + s) * 16 + 13];
            sdata[tid * 16 + 14] += sdata[(tid + s) * 16 + 14];
            sdata[tid * 16 + 15] += sdata[(tid + s) * 16 + 15];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 16; ++k) block_out[(size_t)blockIdx.x * 16 + k] = sdata[k];
    }
}
