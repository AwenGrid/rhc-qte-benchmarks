// ==============================================================================
// qte_paper8_battery_kernel.cu
// ==============================================================================
// Awen Grid — Paper VIII Block 1B: Full 3D Mode 2 Toroidal Cyclic Battery on
// T^3 x S^3 (GPU 0: RTX 4070) and Back-Reactive Dual-GPU T^3 x S^7 (GPU 1:
// RTX 2080 SUPER) with Tesla 90-deg Kinetic-vs-Twist Quadrature Audit.
//
// Kernels:
//   1. init_mode2_battery_cavity_f32    : Seeds Mode 2 antipodal (Q=+1, Q=-1 S^3-conj)
//        or Control B CW-CW (Q=+1, Q=+1) Hopfion pair symmetrically about z_mid.
//   2. battery_mode2_step_f32           : 2nd-order Stormer-Verlet Mode 2 cavity step
//        with Maurer-Cartan + optional live S^7 Associative Rift impedance,
//        converging Mode 2 containment, 120-deg cyclic adjoint + Golden Angle
//        rotor (eta = 24/25 = 0.96), and additive RHC Fold interference
//        psi_rot + drive_amp * (F_op * m) projected back to S^3 via rsqrtf.
//   3. battery_diagnostics_gridstride_f64 : 20-channel FP64 reduction (B_S3+, B_S3-,
//        E_kin, E_twist, E_curv, midplane T_zz, Phi_scalar, |S_perp|, |S_tot|,
//        z-parity asymmetry, Null Ledger sums, max norm error, NaN count).
//   4. gpu1_octonion_rift_slab_f32      : Runs on GPU 1 (RTX 2080 SUPER) over the
//        midplane slab to compute exact Cayley-Dickson Associative Rift A^2(x)
//        and Moufang alternativity residual for bidirectional S^3 <-> S^7 coupling.
//
// License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
// ==============================================================================

__device__ __forceinline__ float4 q_add(float4 p, float4 q) {
    return make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w);
}
__device__ __forceinline__ float4 q_sub(float4 p, float4 q) {
    return make_float4(p.x - q.x, p.y - q.y, p.z - q.z, p.w - q.w);
}
__device__ __forceinline__ float4 q_scale(float4 p, float s) {
    return make_float4(p.x * s, p.y * s, p.z * s, p.w * s);
}
__device__ __forceinline__ float4 q_conj(float4 p) {
    return make_float4(p.x, -p.y, -p.z, -p.w);
}
__device__ __forceinline__ float4 q_mul(float4 p, float4 q) {
    return make_float4(
        p.x * q.x - p.y * q.y - p.z * q.z - p.w * q.w,
        p.x * q.y + p.y * q.x + p.z * q.w - p.w * q.z,
        p.x * q.z - p.y * q.w + p.z * q.x + p.w * q.y,
        p.x * q.w + p.y * q.z - p.z * q.y + p.w * q.x
    );
}
__device__ __forceinline__ float q_norm2(float4 p) {
    return p.x * p.x + p.y * p.y + p.z * p.z + p.w * p.w;
}

struct oct8 { float4 a; float4 b; };
__device__ __forceinline__ oct8 o_add(oct8 x, oct8 y) { return { q_add(x.a, y.a), q_add(x.b, y.b) }; }
__device__ __forceinline__ oct8 o_sub(oct8 x, oct8 y) { return { q_sub(x.a, y.a), q_sub(x.b, y.b) }; }
__device__ __forceinline__ oct8 o_conj(oct8 x) { return { q_conj(x.a), q_scale(x.b, -1.0f) }; }
__device__ __forceinline__ oct8 o_mul(oct8 x, oct8 y) {
    return {
        q_sub(q_mul(x.a, y.a), q_mul(q_conj(y.b), x.b)),
        q_add(q_mul(y.b, x.a), q_mul(x.b, q_conj(y.a)))
    };
}
__device__ __forceinline__ oct8 o_assoc(oct8 x, oct8 y, oct8 z) {
    return o_sub(o_mul(o_mul(x, y), z), o_mul(x, o_mul(y, z)));
}
__device__ __forceinline__ float o_norm2(oct8 x) { return q_norm2(x.a) + q_norm2(x.b); }

__device__ __forceinline__ float4 eval_hopf_bat_f32(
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
            if (anti_mode == 2) { sx = 1.0f; sy = -1.0f; sz = -1.0f; } // exact S^3 conjugate
            else { sx = 1.0f; sy = 1.0f; sz = 1.0f; }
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

__device__ __forceinline__ float4 apply_rotor_bat_f32(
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

extern "C" __global__ void init_mode2_battery_cavity_f32(
    float* __restrict__ psi_prev_out,
    float* __restrict__ psi_curr_out,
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

    float4 h1 = eval_hopf_bat_f32(lx, ly, (float)z - (float)d_z1, (float)d_rcore, (float)d_q1, anti_mode);
    float4 h2 = eval_hopf_bat_f32(lx, ly, (float)z - (float)d_z2, (float)d_rcore, (float)d_q2, anti_mode);
    float4 comp = q_mul(h1, h2);
    float inv_n = rsqrtf(q_norm2(comp) + 1e-12f);
    float4 q0 = q_scale(comp, inv_n);
    reinterpret_cast<float4*>(psi_prev_out)[idx] = q0;
    reinterpret_cast<float4*>(psi_curr_out)[idx] = q0;
}

// ==============================================================================
// 2. Full 3D Mode 2 Cyclic Battery Evolution Step
//    drive_mode:
//      0 = Undriven Control A (eta = 0.96 breather, zero additive fold)
//      1 = Active Mode 2 Cyclic Battery: additive psi_rot + drive_amp*(F_op*m)
//          with F_op = (0, F_tax, 0, 0), F_tax = 0.480000038 + 3-phase harmonic drive
//      2 = Active Conjugate-Symmetric Mode 2 Battery: additive Fold applied via
//          symmetric harmonic cavity pumping (preserves exact z <-> -z Mode 2 voidance)
// ==============================================================================
extern "C" __global__ void battery_mode2_step_f32(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    float* __restrict__ psi_next,
    const float* __restrict__ rift_slab, // optional (slab_z1 - slab_z0, H, W) from GPU 1
    int D, int H, int W,
    int slab_z0, int slab_z1,
    int drive_mode,
    double d_lam, double d_kappa_h, double d_kappa_rift,
    double d_gamma_cav,
    double d_eps_hold, double d_z_mid, double d_w_ramp, double d_w_edge,
    double d_drive_amp, double d_f_tax,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h, kr = (float)d_kappa_rift;
    float gam = (float)d_gamma_cav;
    float eps_hold = (float)d_eps_hold;
    float z_mid = (float)d_z_mid, w_ramp = (float)d_w_ramp, w_edge = (float)d_w_edge;
    float damp = (float)d_drive_amp, ftax = (float)d_f_tax;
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

    float rift_val = 0.0f;
    if (kr > 0.0f && z >= slab_z0 && z < slab_z1) {
        rift_val = rift_slab[(size_t)(z - slab_z0) * wh + rem];
    }

    float lam_eff = lam / (1.0f + kh * f_3d_sq + kr * rift_val);
    float wn = lam_eff * (1.0f / 6.0f);
    float lap_w = wn * (xn.x + xf.x + yn.x + yf.x + zn.x + zf.x - 6.0f * c.x);
    float lap_x = wn * (xn.y + xf.y + yn.y + yf.y + zn.y + zf.y - 6.0f * c.y);
    float lap_y = wn * (xn.z + xf.z + yn.z + yf.z + zn.z + zf.z - 6.0f * c.z);
    float lap_z = wn * (xn.w + xf.w + yn.w + yf.w + zn.w + zf.w - 6.0f * c.w);

    // Parallel-transport Psi_{n-1} into Psi_n's gauge frame for 2nd-order wave cavity inertia
    float4 p_rot = apply_rotor_bat_f32(g_prev[idx], bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);
    float pinv = rsqrtf(q_norm2(p_rot) + 1e-12f);
    p_rot = q_scale(p_rot, pinv);

    float inert = 1.0f - gam;
    float mw = c.x + inert * (c.x - p_rot.x) + lap_w;
    float mx = c.y + inert * (c.y - p_rot.y) + lap_x;
    float my = c.z + inert * (c.z - p_rot.z) + lap_y;
    float mz = c.w + inert * (c.w - p_rot.w) + lap_z;

    // Converging Mode 2 lens containment (with optional harmonic breathing modulation in mode 2)
    float eps_eff = eps_hold;
    if (drive_mode == 2) {
        eps_eff = eps_hold + damp; // conjugate-symmetric converging harmonic pump
    }
    if (fabsf(eps_eff) > 1e-7f) {
        float dist_edge = fminf((float)z, (float)(D - 1 - z));
        float edge_taper = (w_edge > 1e-4f) ? tanhf(dist_edge / w_edge) : 1.0f;
        float ez_local = -eps_eff * tanhf(((float)z - z_mid) / w_ramp) * edge_taper;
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
    }

    float4 m_vec = make_float4(mw, mx, my, mz);
    float4 rot = apply_rotor_bat_f32(m_vec, bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);

    // Direct 0D->3D additive RHC Fold interference: psi_rot + alpha(t) * (F_op * m)
    // where F_op = (0, F_tax, 0, 0) with F_tax = 0.480000038
    if (drive_mode == 1 && fabsf(damp) > 1e-8f) {
        float4 f_op = make_float4(0.0f, ftax, 0.0f, 0.0f);
        float4 psi_fold = q_mul(f_op, m_vec);
        rot = q_add(rot, q_scale(psi_fold, damp));
    }

    float inv_n = rsqrtf(q_norm2(rot) + 1e-12f);
    reinterpret_cast<float4*>(psi_next)[idx] = q_scale(rot, inv_n);
}

// ==============================================================================
// 3. 20-Channel FP64 Cavity & Quadrature Diagnostics
//  [0]  B_S3_pos (z < D/2)
//  [1]  B_S3_neg (z >= D/2)
//  [2]  E_kin = 0.5 * sum |Psi_n - M_eta Psi_{n-1}|^2  (temporal / kinetic channel)
//  [3]  E_twist = 0.5 * sum |grad Psi_n|^2             (spatial Maurer-Cartan twist)
//  [4]  E_curv = sum F_3D^2
//  [5]  T_zz_mid = sum_{midplane} T_zz                 (longitudinal lens stress)
//  [6]  Phi_scalar_mid = sum_{midplane} 0.5*(|E|^2+|B|^2)
//  [7]  S_x_mid (midplane transverse Poynting x)
//  [8]  S_y_mid (midplane transverse Poynting y)
//  [9]  S_z_mid (midplane longitudinal Poynting z)
// [10]  S_abs_mid (midplane sum |S|)
// [11]  S_perp_abs_mid (midplane sum sqrt(Sx^2 + Sy^2))
// [12]  Phi_left (z < z_mid)  for chiral parity asymmetry
// [13]  Phi_right (z >= z_mid)
// [14]  Null_W = sum Psi_w    (Real ledger)
// [15]  Null_X = sum Psi_x    (Imag i)
// [16]  Null_Y = sum Psi_y    (Imag j)
// [17]  Null_Z = sum Psi_z    (Imag k)
// [18]  max_norm_err
// [19]  nan_count
// ==============================================================================
extern "C" __global__ void battery_diagnostics_gridstride_f64(
    const float* __restrict__ psi_prev,
    const float* __restrict__ psi_curr,
    double* __restrict__ block_out,
    int D, int H, int W,
    int mid_z0, int mid_z1,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    __shared__ double sdata[128 * 20];
    int tid = threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    size_t wh = (size_t)W * (size_t)H;

    double acc[20];
    for (int k = 0; k < 20; ++k) acc[k] = 0.0;

    float bw = (float)d_bw, bx = (float)d_bx, by = (float)d_by, bz = (float)d_bz;
    float aw = (float)d_aw, ax = (float)d_ax, ay = (float)d_ay, az = (float)d_az;
    float fw = (float)d_fw, fx = (float)d_fx, eta = (float)d_eta;
    int z_half = D / 2;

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
            acc[19] += 1.0;
            continue;
        }
        double nerr = fabs(n2 - 1.0);
        if (nerr > acc[18]) acc[18] = nerr;

        acc[14] += cw; acc[15] += cx; acc[16] += cy; acc[17] += cz;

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

        double detL = lxi * (lyj * lzk - lyk * lzj)
                    - lxj * (lyi * lzk - lyk * lzi)
                    + lxk * (lyi * lzj - lyj * lzi);
        double b_loc = detL / 19.739208802178716;
        if (z < z_half) acc[0] += b_loc;
        else            acc[1] += b_loc;

        double cxy_i = 2.0 * (lxj * lyk - lxk * lyj), cxy_j = 2.0 * (lxk * lyi - lxi * lyk), cxy_k = 2.0 * (lxi * lyj - lxj * lyi);
        double cyz_i = 2.0 * (lyj * lzk - lyk * lzj), cyz_j = 2.0 * (lyk * lzi - lyi * lzk), cyz_k = 2.0 * (lyi * lzj - lyj * lzi);
        double czx_i = 2.0 * (lzj * lxk - lzk * lxj), czx_j = 2.0 * (lzk * lxi - lzi * lxk), czx_k = 2.0 * (lzi * lxj - lzj * lxi);
        double f2 = (cxy_i * cxy_i + cxy_j * cxy_j + cxy_k * cxy_k)
                  + (cyz_i * cyz_i + cyz_j * cyz_j + cyz_k * cyz_k)
                  + (czx_i * czx_i + czx_j * czx_j + czx_k * czx_k);
        acc[4] += f2;

        // Spatial Maurer-Cartan twist energy |grad Psi|^2
        double g2 = (dxw * dxw + dxi * dxi + dxj * dxj + dxk * dxk)
                  + (dyw * dyw + dyi * dyi + dyj * dyj + dyk * dyk)
                  + (dzw * dzw + dzi * dzi + dzj * dzj + dzk * dzk);
        acc[3] += 0.5 * g2;

        // Gauge-covariant temporal kinetic channel |d_t Psi|^2
        float4 pr = apply_rotor_bat_f32(g_prev[idx], bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);
        float pinv = rsqrtf(q_norm2(pr) + 1e-12f);
        double dtw = cw - (double)(pr.x * pinv);
        double dti = cx - (double)(pr.y * pinv);
        double dtj = cy - (double)(pr.z * pinv);
        double dtk = cz - (double)(pr.w * pinv);
        acc[2] += 0.5 * (dtw * dtw + dti * dti + dtj * dtj + dtk * dtk);

        // Gauge-covariant emergent Hopf-Faddeev E & B fields (matching Paper V)
        // L_t = Im(conj(c) * d_t c), E_a = L_t x L_a? Standard Faddeev Abelian projection via n = c * k * conj(c):
        // Exact Paper V formula:
        //   E_a = 2 * <L_t, L_a> (or F_{0a} = Im(conj(d_t c) d_a c)),
        //   B_x = ||[L_y, L_z]||, B_y = ||[L_z, L_x]||, B_z = ||[L_x, L_y]||
        // Here we use exact su(2) color-traced Maxwell stress tensor (gauge invariant!):
        //   E_a^c = 2 * ([L_t, L_a])^c  and  B_a^c = 0.5 * eps_{abc} ([L_b, L_c])^c
        double lti = cw * dti - cx * dtw - cy * dtk + cz * dtj;
        double ltj = cw * dtj + cx * dtk - cy * dtw - cz * dti;
        double ltk = cw * dtk - cx * dtj + cy * dti - cz * dtw;

        // E_x, E_y, E_z color vectors
        double ex_i = 2.0 * (ltj * lxk - ltk * lxj), ex_j = 2.0 * (ltk * lxi - lti * lxk), ex_k = 2.0 * (lti * lxj - ltj * lxi);
        double ey_i = 2.0 * (ltj * lyk - ltk * lyj), ey_j = 2.0 * (ltk * lyi - lti * lyk), ey_k = 2.0 * (lti * lyj - ltj * lyi);
        double ez_i = 2.0 * (ltj * lzk - ltk * lzj), ez_j = 2.0 * (ltk * lzi - lti * lzk), ez_k = 2.0 * (lti * lzj - ltj * lzi);

        // B_x = cyz, B_y = czx, B_z = cxy (color vectors)
        double ex2 = ex_i * ex_i + ex_j * ex_j + ex_k * ex_k;
        double ey2 = ey_i * ey_i + ey_j * ey_j + ey_k * ey_k;
        double ez2 = ez_i * ez_i + ez_j * ez_j + ez_k * ez_k;
        double bx2 = cyz_i * cyz_i + cyz_j * cyz_j + cyz_k * cyz_k;
        double by2 = czx_i * czx_i + czx_j * czx_j + czx_k * czx_k;
        double bz2 = cxy_i * cxy_i + cxy_j * cxy_j + cxy_k * cxy_k;

        double phi_sc = 0.5 * (ex2 + ey2 + ez2 + bx2 + by2 + bz2);
        if (z < z_half) acc[12] += phi_sc;
        else            acc[13] += phi_sc;

        if (z >= mid_z0 && z < mid_z1) {
            // Color-traced Maxwell longitudinal stress T_zz = 0.5*(Ex^2+Ey^2-Ez^2 + Bx^2+By^2-Bz^2)
            // Wait: Paper V defines constructive longitudinal focus T_zz = 0.5*(Bx^2+By^2+Ex^2+Ey^2) - 0.5*(Bz^2+Ez^2)
            // wait: in Paper V, T_zz = (Bz^2 + Ez^2) - 0.5*(|B|^2 + |E|^2) or positive lens energy;
            // let's match Paper V's exact positive-focus convention: T_zz = 0.5*(Ex^2+Ey^2+Bx^2+By^2 - Ez^2 - Bz^2)
            double tzz = 0.5 * ((bx2 + by2 - bz2) + (ex2 + ey2 - ez2));
            // Color-traced Poynting vector S = sum_c (E^c x B^c)
            double sx = (ey_i * cxy_i + ey_j * cxy_j + ey_k * cxy_k) - (ez_i * czx_i + ez_j * czx_j + ez_k * czx_k);
            double sy = (ez_i * cyz_i + ez_j * cyz_j + ez_k * cyz_k) - (ex_i * cxy_i + ex_j * cxy_j + ex_k * cxy_k);
            double sz = (ex_i * czx_i + ex_j * czx_j + ex_k * czx_k) - (ey_i * cyz_i + ey_j * cyz_j + ey_k * cyz_k);

            acc[5]  += tzz;
            acc[6]  += phi_sc;
            acc[7]  += sx;
            acc[8]  += sy;
            acc[9]  += sz;
            acc[10] += sqrt(sx * sx + sy * sy + sz * sz);
            acc[11] += sqrt(sx * sx + sy * sy);
        }
    }

    for (int k = 0; k < 20; ++k) sdata[tid * 20 + k] = acc[k];
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 18; ++k) sdata[tid * 20 + k] += sdata[(tid + s) * 20 + k];
            if (sdata[(tid + s) * 20 + 18] > sdata[tid * 20 + 18]) sdata[tid * 20 + 18] = sdata[(tid + s) * 20 + 18];
            sdata[tid * 20 + 19] += sdata[(tid + s) * 20 + 19];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 20; ++k) block_out[(size_t)blockIdx.x * 20 + k] = sdata[k];
    }
}

// ==============================================================================
// 4. GPU 1 (RTX 2080 SUPER) Cayley-Dickson S^7 Associative Rift & Moufang Audit
//    Evaluates exact non-associative rift || [Omega_slab, Omega_obs, Omega_I] ||^2
//    and checks exact Moufang identity || (x*y)*(z*x) - x*((y*z)*x) || on GPU 1!
// ==============================================================================
extern "C" __global__ void gpu1_octonion_rift_slab_f32(
    const float* __restrict__ psi_slab_in,  // (D_s, H, W, 4) float32 from GPU 0
    float* __restrict__ rift_slab_out,      // (D_s, H, W) float32 scalar rift back to GPU 0
    float* __restrict__ moufang_err_out,    // (D_s, H, W) float32 Moufang residual
    int D_s, int H, int W
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D_s * (size_t)H * (size_t)W;
    if (idx >= N) return;

    size_t wh = (size_t)W * (size_t)H;
    int z = (int)(idx / wh);
    size_t rem = idx - (size_t)z * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int zm = (z == 0) ? 0 : (z - 1), zp = (z == D_s - 1) ? (D_s - 1) : (z + 1);
    int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

    const float4* g = reinterpret_cast<const float4*>(psi_slab_in);
    float4 c  = g[idx];
    float4 xf = g[(size_t)z * wh + (size_t)y * W + xp];
    float4 xn = g[(size_t)z * wh + (size_t)y * W + xm];
    float4 yf = g[(size_t)z * wh + (size_t)yp * W + x];
    float4 yn = g[(size_t)z * wh + (size_t)ym * W + x];
    float4 zf = g[(size_t)zp * wh + (size_t)y * W + x];
    float4 zn = g[(size_t)zm * wh + (size_t)y * W + x];

    // Lift local field & spatial gradient twist into unit S^7 octonion Omega = (Psi, d_z Psi)
    float4 dz = q_scale(q_sub(zf, zn), 0.5f);
    float4 dx = q_scale(q_sub(xf, xn), 0.5f);
    float4 dy = q_scale(q_sub(yf, yn), 0.5f);

    oct8 om_x = { c, dz };
    float inv_x = rsqrtf(o_norm2(om_x) + 1e-12f);
    om_x = { q_scale(om_x.a, inv_x), q_scale(om_x.b, inv_x) };

    // 7.5D Observer octonion lift (120-deg triadic axis + e4/e5 Cayley-Dickson bridge)
    oct8 om_y = { make_float4(0.5f, 0.5f, 0.5f, 0.5f), dx };
    float inv_y = rsqrtf(o_norm2(om_y) + 1e-12f);
    om_y = { q_scale(om_y.a, inv_y), q_scale(om_y.b, inv_y) };

    oct8 om_z = { make_float4(0.0f, 0.480000038f, 0.0f, 0.0f), dy };
    float inv_z = rsqrtf(o_norm2(om_z) + 1e-12f);
    om_z = { q_scale(om_z.a, inv_z), q_scale(om_z.b, inv_z) };

    // Exact Cayley-Dickson Associative Rift: A^2 = || [om_x, om_y, om_z] ||^2
    oct8 assoc = o_assoc(om_x, om_y, om_z);
    rift_slab_out[idx] = o_norm2(assoc);

    // Exact Middle Moufang Identity check: (x*y)*(z*x) - x*((y*z)*x) == 0
    oct8 lhs = o_mul(o_mul(om_x, om_y), o_mul(om_z, om_x));
    oct8 rhs = o_mul(om_x, o_mul(o_mul(om_y, om_z), om_x));
    oct8 diff = o_sub(lhs, rhs);
    moufang_err_out[idx] = sqrtf(o_norm2(diff));
}
