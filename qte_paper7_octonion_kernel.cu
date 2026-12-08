// ==============================================================================
// qte_paper7_octonion_kernel.cu
// ==============================================================================
// Awen Grid — Paper VII Block 1: Bare-Metal NVRTC CUDA C++ Full 8D Octonionic
// (T^3 x S^7) Non-Associative Field Evolution & Closed-Loop Dual-GPU Back-Reaction.
//
// Exact Cayley-Dickson Construction matching awen_collider/algebra.py:
//   Omega = (a, b) with a, b in H (float4), ||a||^2 + ||b||^2 = 1 (unit S^7).
//   Product: (a, b) * (c, d) = ( a*c - conj(d)*b ,  d*a + b*conj(c) )
//   Conjugate: conj(a, b)    = ( conj(a) , -b )
//
// Non-Associative Back-Reaction Observable:
//   J_mu = Im(conj(Omega) * d_mu Omega) in Im(O) ~ R^7  (mu in {x, y, z})
//   F_3D^2 = sum_{a<b} || [J_a, J_b] ||^2                 (commutator curvature)
//   A_3D^2 = || [J_x, J_y, J_z] ||^2 + sum_{a<b} || [Omega, J_a, J_b] ||^2
//            (strictly zero on S^3 quaternions; strictly positive on S^7 octonions)
//   lam_eff(x) = lam / (1 + kappa_H * F_3D^2(x) + kappa_oct * A_3D^2(x))
//
// Kernels:
//   1. init_octonion_hopfion_kernel     : Seeds single or crystal S^3 x S^7 Hopfion(s)
//   2. octonion_backreactive_step       : Full 8D float8 (2 x float4) S^7 evolution
//   3. octonion_diagnostics_gridstride  : 2,048-block FP64 reduction (B_S3, F^2, A^2,
//                                         Moufang alternativity residual, S^7 norm err)
//   4. collider_closed_loop_step_kernel : Dual-GPU closed-loop S^3 step reading live
//                                         midplane Associative Rift slab from GPU 1
//
// License: PolyForm Noncommercial License 1.0.0 | Copyright: (C) 2026 Awen Grid
// ==============================================================================

struct oct8 {
    float4 a; // Quaternionic sector (e0, e1, e2, e3)
    float4 b; // Octonionic rift sector (e4, e5, e6, e7)
};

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

__device__ __forceinline__ float4 q_normalize(float4 q) {
    float s = rsqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w + 1e-12f);
    return make_float4(q.x * s, q.y * s, q.z * s, q.w * s);
}

__device__ __forceinline__ oct8 o_load(const float* __restrict__ ptr, size_t idx) {
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    oct8 out;
    out.a = p4[idx * 2u + 0u];
    out.b = p4[idx * 2u + 1u];
    return out;
}

__device__ __forceinline__ void o_store(float* __restrict__ ptr, size_t idx, oct8 v) {
    float4* p4 = reinterpret_cast<float4*>(ptr);
    p4[idx * 2u + 0u] = v.a;
    p4[idx * 2u + 1u] = v.b;
}

__device__ __forceinline__ oct8 o_add(oct8 x, oct8 y) {
    return { q_add(x.a, y.a), q_add(x.b, y.b) };
}

__device__ __forceinline__ oct8 o_sub(oct8 x, oct8 y) {
    return { q_sub(x.a, y.a), q_sub(x.b, y.b) };
}

__device__ __forceinline__ oct8 o_scale(oct8 x, float s) {
    return { q_scale(x.a, s), q_scale(x.b, s) };
}

__device__ __forceinline__ oct8 o_conj(oct8 x) {
    return { q_conj(x.a), q_scale(x.b, -1.0f) };
}

__device__ __forceinline__ oct8 o_mul(oct8 x, oct8 y) {
    // Exact Cayley-Dickson: (a, b)(c, d) = (a*c - conj(d)*b, d*a + b*conj(c))
    oct8 r;
    r.a = q_sub(q_mul(x.a, y.a), q_mul(q_conj(y.b), x.b));
    r.b = q_add(q_mul(y.b, x.a), q_mul(x.b, q_conj(y.a)));
    return r;
}

__device__ __forceinline__ float o_norm2(oct8 x) {
    return q_norm2(x.a) + q_norm2(x.b);
}

__device__ __forceinline__ oct8 o_im(oct8 x) {
    return { make_float4(0.0f, x.a.y, x.a.z, x.a.w), x.b };
}

__device__ __forceinline__ oct8 o_comm(oct8 x, oct8 y) {
    return o_sub(o_mul(x, y), o_mul(y, x));
}

__device__ __forceinline__ oct8 o_assoc(oct8 x, oct8 y, oct8 z) {
    return o_sub(o_mul(o_mul(x, y), z), o_mul(x, o_mul(y, z)));
}

__device__ __forceinline__ float4 apply_rhc_rotor_f32(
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

// ==============================================================================
// 1. Algebraic Self-Test Kernel (verifies o_mul, Hurwitz norm, Moufang identity)
// ==============================================================================

extern "C" __global__ void octonion_algebra_selftest_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ y_in,
    const float* __restrict__ z_in,
    float* __restrict__ xy_out,
    float* __restrict__ assoc_out,
    float* __restrict__ moufang_err_out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    oct8 x = o_load(x_in, (size_t)idx);
    oct8 y = o_load(y_in, (size_t)idx);
    oct8 z = o_load(z_in, (size_t)idx);

    oct8 xy = o_mul(x, y);
    oct8 a3 = o_assoc(x, y, z);

    // Left alternativity [x, x, y] and Middle Moufang (x*y)*(z*x) - x*((y*z)*x)
    oct8 alt_l = o_assoc(x, x, y);
    oct8 alt_r = o_assoc(y, x, x);
    oct8 mouf  = o_sub(o_mul(o_mul(x, y), o_mul(z, x)), o_mul(x, o_mul(o_mul(y, z), x)));

    o_store(xy_out, (size_t)idx, xy);
    o_store(assoc_out, (size_t)idx, a3);
    moufang_err_out[idx] = sqrtf(o_norm2(alt_l) + o_norm2(alt_r) + o_norm2(mouf));
}

// ==============================================================================
// 2. Initialize S^3 x S^7 Hopfion (Single or Macro-Crystal)
//    beta_oct = 0.0 -> exact pure S^3 Hopfion (Phi == 0, A_3D^2 == 0)
//    beta_oct > 0.0 -> localized octonionic twist in core:
//       Omega = (cos(beta(r)) * Psi_hopf, sin(beta(r)) * Phi_twist)
// ==============================================================================

extern "C" __global__ void init_octonion_hopfion_kernel(
    float* __restrict__ omega_out,
    int D, int H, int W,
    int cell_size, double d_rcore,
    double d_beta_oct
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
    float sign_q = (cell_size < D && (((cz + cy + cx) & 1) == 1)) ? 1.0f : -1.0f;

    float half_c = 0.5f * (float)cell_size - 0.5f;
    float lx = (float)(x % cell_size) - half_c;
    float ly = (float)(y % cell_size) - half_c;
    float lz = (float)(z % cell_size) - half_c;

    float r = sqrtf(lx * lx + ly * ly + lz * lz);
    float rcore = (float)d_rcore;
    float beta_max = (float)d_beta_oct;

    float4 psi = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    float4 phi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (r < rcore && r > 1e-6f) {
        float u = r / rcore;
        float prof = (1.0f - u) * (1.0f - u) * (1.0f + 2.0f * u);
        float alpha = 3.141592653589793f * prof;
        float sa = sinf(alpha) / r;
        psi = make_float4(cosf(alpha), sign_q * sa * lx, sa * ly, sa * lz);

        if (beta_max > 0.0f) {
            // Smooth core-localized octonionic fiber twist spanning Fano-complement axes (e4..e7)
            // Uses spatially twisted profile orthogonal to psi so [Jx, Jy, Jz] != 0 in the core!
            float beta = beta_max * sinf(3.141592653589793f * u);
            float cb = cosf(beta);
            float sb = sinf(beta);
            float inv_r = 1.0f / r;
            // Twisted e4..e7 unit quaternion aligned to chiral (lz, lx, ly) + scalar phase
            float tw = cosf(0.5f * alpha);
            float ts = sinf(0.5f * alpha) * inv_r;
            float4 phi_u = make_float4(tw, ts * ly, -ts * lz, ts * lx);
            float inv_pu = rsqrtf(q_norm2(phi_u) + 1e-12f);
            phi = q_scale(phi_u, sb * inv_pu);
            psi = q_scale(psi, cb);
        }
    } else if (r <= 1e-6f) {
        psi = make_float4(-1.0f, 0.0f, 0.0f, 0.0f);
    }

    oct8 om = { psi, phi };
    float inv_n = rsqrtf(o_norm2(om) + 1e-12f);
    o_store(omega_out, idx, o_scale(om, inv_n));
}

// ==============================================================================
// 3. Full 8D Back-Reactive S^7 Octonion Evolution Step
// ==============================================================================

extern "C" __global__ void octonion_backreactive_step_kernel(
    const float* __restrict__ omega_in,
    float* __restrict__ omega_out,
    int D, int H, int W,
    double d_lam, double d_kappa_h, double d_kappa_oct,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta,
    double d_oct_phase_rad  // Base-13 / Pineal S^7 internal rotation angle per step
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h, ko = (float)d_kappa_oct;
    float bw = (float)d_bw, bx = (float)d_bx, by = (float)d_by, bz = (float)d_bz;
    float aw = (float)d_aw, ax = (float)d_ax, ay = (float)d_ay, az = (float)d_az;
    float fw = (float)d_fw, fx = (float)d_fx, eta = (float)d_eta;
    float oct_ang = (float)d_oct_phase_rad;

    size_t wh = (size_t)W * (size_t)H;
    int z = (int)(idx / wh);
    size_t rem = idx - (size_t)z * wh;
    int y = (int)(rem / (size_t)W);
    int x = (int)(rem - (size_t)y * (size_t)W);

    int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
    int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
    int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

    oct8 c  = o_load(omega_in, idx);
    oct8 xf = o_load(omega_in, (size_t)z * wh + (size_t)y * W + xp);
    oct8 xn = o_load(omega_in, (size_t)z * wh + (size_t)y * W + xm);
    oct8 yf = o_load(omega_in, (size_t)z * wh + (size_t)yp * W + x);
    oct8 yn = o_load(omega_in, (size_t)z * wh + (size_t)ym * W + x);
    oct8 zf = o_load(omega_in, (size_t)zp * wh + (size_t)y * W + x);
    oct8 zn = o_load(omega_in, (size_t)zm * wh + (size_t)y * W + x);

    // Central spatial finite differences on T^3 in O
    oct8 dx = o_scale(o_sub(xf, xn), 0.5f);
    oct8 dy = o_scale(o_sub(yf, yn), 0.5f);
    oct8 dz = o_scale(o_sub(zf, zn), 0.5f);

    // 7D Octonionic Maurer-Cartan chiral currents J_a = Im(conj(c) * d_a c)
    oct8 cc = o_conj(c);
    oct8 Jx = o_im(o_mul(cc, dx));
    oct8 Jy = o_im(o_mul(cc, dy));
    oct8 Jz = o_im(o_mul(cc, dz));

    // Commutator curvature F_3D^2 = sum_{a<b} || [J_a, J_b] ||^2
    // (Matches 4 * ||L_a x L_b||^2 identically when Phi == 0!)
    oct8 cxy = o_comm(Jx, Jy);
    oct8 cyz = o_comm(Jy, Jz);
    oct8 czx = o_comm(Jz, Jx);
    float f_3d_sq = o_norm2(cxy) + o_norm2(cyz) + o_norm2(czx);

    // Non-Associative Octonionic Associator Curvature A_3D^2 (ZERO on S^3, >0 on S^7)
    float a_3d_sq = 0.0f;
    if (ko > 0.0f) {
        oct8 a_xyz = o_assoc(Jx, Jy, Jz);
        oct8 a_cxy = o_assoc(c, Jx, Jy);
        oct8 a_cyz = o_assoc(c, Jy, Jz);
        oct8 a_czx = o_assoc(c, Jz, Jx);
        a_3d_sq = o_norm2(a_xyz) + o_norm2(a_cxy) + o_norm2(a_cyz) + o_norm2(a_czx);
    }

    float lam_eff = lam / (1.0f + kh * f_3d_sq + ko * a_3d_sq);
    float wc = 1.0f - lam_eff;
    float wn = lam_eff * (1.0f / 6.0f);

    float4 ma = make_float4(
        wc * c.a.x + wn * (xn.a.x + xf.a.x + yn.a.x + yf.a.x + zn.a.x + zf.a.x),
        wc * c.a.y + wn * (xn.a.y + xf.a.y + yn.a.y + yf.a.y + zn.a.y + zf.a.y),
        wc * c.a.z + wn * (xn.a.z + xf.a.z + yn.a.z + yf.a.z + zn.a.z + zf.a.z),
        wc * c.a.w + wn * (xn.a.w + xf.a.w + yn.a.w + yf.a.w + zn.a.w + zf.a.w)
    );
    float4 mb = make_float4(
        wc * c.b.x + wn * (xn.b.x + xf.b.x + yn.b.x + yf.b.x + zn.b.x + zf.b.x),
        wc * c.b.y + wn * (xn.b.y + xf.b.y + yn.b.y + yf.b.y + zn.b.y + zf.b.y),
        wc * c.b.z + wn * (xn.b.z + xf.b.z + yn.b.z + yf.b.z + zn.b.z + zf.b.z),
        wc * c.b.w + wn * (xn.b.w + xf.b.w + yn.b.w + yf.b.w + zn.b.w + zf.b.w)
    );

    // Apply RHC quaternionic rotor to even sector; unitary internal rotation + eta to odd sector
    float4 out_a = apply_rhc_rotor_f32(ma, bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta);
    float4 out_b = mb;
    if (fabsf(oct_ang) > 1e-7f) {
        float co = cosf(oct_ang), so = sinf(oct_ang);
        out_b = make_float4(
            mb.x * co - mb.y * so,
            mb.x * so + mb.y * co,
            (mb.z * co - mb.w * so) * eta,
            (mb.z * so + mb.w * co) * eta
        );
    } else {
        out_b = make_float4(mb.x, mb.y, mb.z * eta, mb.w * eta);
    }

    oct8 out_om = { out_a, out_b };
    float inv_n = rsqrtf(o_norm2(out_om) + 1e-12f);
    o_store(omega_out, idx, o_scale(out_om, inv_n));
}

// ==============================================================================
// 4. Grid-Stride FP64 Diagnostics for 8D S^7 Lattice (2,048 blocks, < 0.5 MB)
// ==============================================================================

extern "C" __global__ void octonion_diagnostics_gridstride_kernel(
    const float* __restrict__ omega_curr,
    double* __restrict__ block_sums,
    int D, int H, int W, int cell_size,
    double d_bgw, double d_bgx, double d_bgy, double d_bgz
) {
    // 128 threads x 12 FP64 channels:
    //  [0] : Signed projected S^3 Pontryagin det4 sum (normalized even sector)
    //  [1] : Checkerboard-parity-weighted det4 sum
    //  [2] : Total commutator curvature sum F_3D^2
    //  [3] : Total non-associative associator curvature sum A_3D^2
    //  [4] : Total octonionic odd-sector energy sum ||Phi||^2
    //  [5] : 3D S^7 neighbor cosine alignment sum
    //  [6] : Active core volume count (1 - <Psi, Psi_vac> > 0.05)
    //  [7] : Weighted core radius numerator sum(w_core * r_local)
    //  [8] : Weighted core radius denominator sum(w_core)
    //  [9] : Max Moufang alternativity residual ||[c,c,Jx]|| (reduced via fmax)
    //  [10]: Max | ||Omega||^2 - 1 | (reduced via fmax)
    //  [11]: Non-finite count
    __shared__ double sdata[128 * 12];
    int tid = threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    size_t wh = (size_t)W * (size_t)H;

    double acc[9] = {0,0,0,0,0,0,0,0,0};
    double max_mouf = 0.0, max_nerr = 0.0, nan_cnt = 0.0;

    float half_c = 0.5f * (float)cell_size - 0.5f;

    for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid; idx < N; idx += stride) {
        int z = (int)(idx / wh);
        size_t rem = idx - (size_t)z * wh;
        int y = (int)(rem / (size_t)W);
        int x = (int)(rem - (size_t)y * (size_t)W);

        int zm = (z == 0) ? (D - 1) : (z - 1), zp = (z == D - 1) ? 0 : (z + 1);
        int ym = (y == 0) ? (H - 1) : (y - 1), yp = (y == H - 1) ? 0 : (y + 1);
        int xm = (x == 0) ? (W - 1) : (x - 1), xp = (x == W - 1) ? 0 : (x + 1);

        oct8 c = o_load(omega_curr, idx);
        double nsq = (double)c.a.x * c.a.x + (double)c.a.y * c.a.y + (double)c.a.z * c.a.z + (double)c.a.w * c.a.w
                   + (double)c.b.x * c.b.x + (double)c.b.y * c.b.y + (double)c.b.z * c.b.z + (double)c.b.w * c.b.w;
        if (!isfinite(nsq)) { nan_cnt += 1.0; continue; }
        double ne = fabs(nsq - 1.0);
        if (ne > max_nerr) max_nerr = ne;

        oct8 xf = o_load(omega_curr, (size_t)z * wh + (size_t)y * W + xp);
        oct8 xn = o_load(omega_curr, (size_t)z * wh + (size_t)y * W + xm);
        oct8 yf = o_load(omega_curr, (size_t)z * wh + (size_t)yp * W + x);
        oct8 yn = o_load(omega_curr, (size_t)z * wh + (size_t)ym * W + x);
        oct8 zf = o_load(omega_curr, (size_t)zp * wh + (size_t)y * W + x);
        oct8 zn = o_load(omega_curr, (size_t)zm * wh + (size_t)y * W + x);

        // Projected unit S^3 Pontryagin determinant on even sector (renormalized locally if Phi != 0)
        float4 qc  = q_normalize(c.a);
        float4 qxf = q_normalize(xf.a), qxn = q_normalize(xn.a);
        float4 qyf = q_normalize(yf.a), qyn = q_normalize(yn.a);
        float4 qzf = q_normalize(zf.a), qzn = q_normalize(zn.a);

        double dx0 = 0.5 * (qxf.x - qxn.x), dx1 = 0.5 * (qxf.y - qxn.y), dx2 = 0.5 * (qxf.z - qxn.z), dx3 = 0.5 * (qxf.w - qxn.w);
        double dy0 = 0.5 * (qyf.x - qyn.x), dy1 = 0.5 * (qyf.y - qyn.y), dy2 = 0.5 * (qyf.z - qyn.z), dy3 = 0.5 * (qyf.w - qyn.w);
        double dz0 = 0.5 * (qzf.x - qzn.x), dz1 = 0.5 * (qzf.y - qzn.y), dz2 = 0.5 * (qzf.z - qzn.z), dz3 = 0.5 * (qzf.w - qzn.w);

        double m23_01 = dy2 * dz3 - dy3 * dz2, m23_02 = dy1 * dz3 - dy3 * dz1, m23_03 = dy1 * dz2 - dy2 * dz1;
        double m23_12 = dy0 * dz3 - dy3 * dz0, m23_13 = dy0 * dz2 - dy2 * dz0, m23_23 = dy0 * dz1 - dy1 * dz0;
        double c0 =  dx1 * m23_01 - dx2 * m23_02 + dx3 * m23_03;
        double c1 = -dx0 * m23_01 + dx2 * m23_12 - dx3 * m23_13;
        double c2 =  dx0 * m23_02 - dx1 * m23_12 + dx3 * m23_23;
        double c3 = -dx0 * m23_03 + dx1 * m23_13 - dx2 * m23_23;
        double det4 = qc.x * c0 + qc.y * c1 + qc.z * c2 + qc.w * c3;

        int cz = z / cell_size, cy = y / cell_size, cx = x / cell_size;
        double parity = (cell_size < D && (((cz + cy + cx) & 1) == 1)) ? -1.0 : 1.0;

        // Octonionic currents, F^2, A^2, and Moufang alternativity residual
        oct8 odx = o_scale(o_sub(xf, xn), 0.5f);
        oct8 ody = o_scale(o_sub(yf, yn), 0.5f);
        oct8 odz = o_scale(o_sub(zf, zn), 0.5f);
        oct8 cc = o_conj(c);
        oct8 Jx = o_im(o_mul(cc, odx));
        oct8 Jy = o_im(o_mul(cc, ody));
        oct8 Jz = o_im(o_mul(cc, odz));

        double f2 = (double)o_norm2(o_comm(Jx, Jy)) + (double)o_norm2(o_comm(Jy, Jz)) + (double)o_norm2(o_comm(Jz, Jx));
        double a2 = (double)o_norm2(o_assoc(Jx, Jy, Jz))
                  + (double)o_norm2(o_assoc(c, Jx, Jy))
                  + (double)o_norm2(o_assoc(c, Jy, Jz))
                  + (double)o_norm2(o_assoc(c, Jz, Jx));
        double mouf = sqrt((double)o_norm2(o_assoc(c, c, Jx)));
        if (mouf > max_mouf) max_mouf = mouf;

        double phi2 = (double)q_norm2(c.b);
        double alx = (double)c.a.x * xf.a.x + (double)c.a.y * xf.a.y + (double)c.a.z * xf.a.z + (double)c.a.w * xf.a.w
                   + (double)c.b.x * xf.b.x + (double)c.b.y * xf.b.y + (double)c.b.z * xf.b.z + (double)c.b.w * xf.b.w;
        double aly = (double)c.a.x * yf.a.x + (double)c.a.y * yf.a.y + (double)c.a.z * yf.a.z + (double)c.a.w * yf.a.w
                   + (double)c.b.x * yf.b.x + (double)c.b.y * yf.b.y + (double)c.b.z * yf.b.z + (double)c.b.w * yf.b.w;
        double alz = (double)c.a.x * zf.a.x + (double)c.a.y * zf.a.y + (double)c.a.z * zf.a.z + (double)c.a.w * zf.a.w
                   + (double)c.b.x * zf.b.x + (double)c.b.y * zf.b.y + (double)c.b.z * zf.b.z + (double)c.b.w * zf.b.w;

        double dot_vac = (double)c.a.x * d_bgw + (double)c.a.y * d_bgx + (double)c.a.z * d_bgy + (double)c.a.w * d_bgz;
        double d_raw = 1.0 - dot_vac - 0.05;
        double w_core = (d_raw > 0.0) ? (d_raw * d_raw) : 0.0;

        float lx_loc = (float)(x % cell_size) - half_c;
        float ly_loc = (float)(y % cell_size) - half_c;
        float lz_loc = (float)(z % cell_size) - half_c;
        double r_loc = sqrt((double)lx_loc * lx_loc + (double)ly_loc * ly_loc + (double)lz_loc * lz_loc);

        acc[0] += det4;
        acc[1] += parity * det4;
        acc[2] += f2;
        acc[3] += a2;
        acc[4] += phi2;
        acc[5] += (alx + aly + alz) / 3.0;
        if ((1.0 - dot_vac) > 0.05) acc[6] += 1.0;
        acc[7] += w_core * r_loc;
        acc[8] += w_core;
    }

    for (int k = 0; k < 9; ++k) sdata[tid * 12 + k] = acc[k];
    sdata[tid * 12 + 9]  = max_mouf;
    sdata[tid * 12 + 10] = max_nerr;
    sdata[tid * 12 + 11] = nan_cnt;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 9; ++k) sdata[tid * 12 + k] += sdata[(tid + s) * 12 + k];
            if (sdata[(tid + s) * 12 + 9]  > sdata[tid * 12 + 9])  sdata[tid * 12 + 9]  = sdata[(tid + s) * 12 + 9];
            if (sdata[(tid + s) * 12 + 10] > sdata[tid * 12 + 10]) sdata[tid * 12 + 10] = sdata[(tid + s) * 12 + 10];
            sdata[tid * 12 + 11] += sdata[(tid + s) * 12 + 11];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int k = 0; k < 12; ++k) block_sums[(size_t)blockIdx.x * 12 + k] = sdata[k];
    }
}

// ==============================================================================
// 5. Closed-Loop Dual-GPU S^3 Collider Step with Live S^7 Rift Feedback Slab
//    GPU 1 (RTX 2080S) computes the midplane Cayley-Dickson Associative Rift
//    field rift_slab[z - z0, y, x] = ||assoc(Psi_slab, Psi_obs, Omega_I)||^2
//    and streams it back to GPU 0 (RTX 4070) to modulate lam_eff(x) live!
// ==============================================================================

extern "C" __global__ void collider_closed_loop_step_kernel(
    const float* __restrict__ psi_in,
    float* __restrict__ psi_out,
    const float* __restrict__ rift_slab, // (z1 - z0, H, W) float32 scalar Associative Rift from GPU 1
    int D, int H, int W,
    int slab_z0, int slab_z1,
    double d_lam, double d_kappa_h, double d_kappa_rift,
    double d_eps_collide,
    double d_z_mid, double d_w_ramp, double d_w_edge,
    double d_bw, double d_bx, double d_by, double d_bz,
    double d_aw, double d_ax, double d_ay, double d_az,
    double d_fw, double d_fx,
    double d_eta
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (idx >= N) return;

    float lam = (float)d_lam, kh = (float)d_kappa_h, kr = (float)d_kappa_rift;
    float eps_col = (float)d_eps_collide;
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

    // Live bidirectional S^7 Associative Rift feedback from GPU 1 inside the collision slab!
    float rift_val = 0.0f;
    if (kr > 0.0f && z >= slab_z0 && z < slab_z1) {
        size_t s_idx = (size_t)(z - slab_z0) * wh + rem;
        rift_val = rift_slab[s_idx];
    }

    float lam_eff = lam / (1.0f + kh * f_3d_sq + kr * rift_val);
    float wc = 1.0f - lam_eff;
    float wn = lam_eff * (1.0f / 6.0f);

    float mw = wc * c.x + wn * (xn.x + xf.x + yn.x + yf.x + zn.x + zf.x);
    float mx = wc * c.y + wn * (xn.y + xf.y + yn.y + yf.y + zn.y + zf.y);
    float my = wc * c.z + wn * (xn.z + xf.z + yn.z + yf.z + zn.z + zf.z);
    float mz = wc * c.w + wn * (xn.w + xf.w + yn.w + yf.w + zn.w + zf.w);

    if (fabsf(eps_col) > 1e-7f) {
        float dist_edge = fminf((float)z, (float)(D - 1 - z));
        float edge_taper = (w_edge > 1e-4f) ? tanhf(dist_edge / w_edge) : 1.0f;
        float ez_local = -eps_col * tanhf(((float)z - z_mid) / w_ramp) * edge_taper;
        if (fabsf(ez_local) > 1e-7f) {
            float vz = (lam * (1.0f / 3.0f)) * ez_local;
            float hz2 = 0.5f * vz * vz;
            mw += (-vz * dzw + hz2 * (zf.x - 2.0f * c.x + zn.x));
            mx += (-vz * dzi + hz2 * (zf.y - 2.0f * c.y + zn.y));
            my += (-vz * dzj + hz2 * (zf.z - 2.0f * c.z + zn.z));
            mz += (-vz * dzk + hz2 * (zf.w - 2.0f * c.w + zn.w));
        }
    }

    float4 rot = apply_rhc_rotor_f32(
        make_float4(mw, mx, my, mz),
        bw, bx, by, bz, aw, ax, ay, az, fw, fx, eta
    );
    float inv_n = rsqrtf(rot.x * rot.x + rot.y * rot.y + rot.z * rot.z + rot.w * rot.w + 1e-12f);
    reinterpret_cast<float4*>(psi_out)[idx] = make_float4(rot.x * inv_n, rot.y * inv_n, rot.z * inv_n, rot.w * inv_n);
}
