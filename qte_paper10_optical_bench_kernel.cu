// ============================================================================
// Paper X: Protocol B Active Coherent Optical Interferometry Digital Twin
// Standalone Header-Free NVRTC CUDA C++ Kernel (2-Buffer Symplectic Leapfrog
// + 4th-Order Strang-Split Skew-Symmetric SO(7) Octonion Faraday Gyrotropy)
//
// Field representation per 3D voxel (x, y, z):
//   float4 A = (e0, e1, e2, e3)  -> Jones / Quaternionic S^3 optical state:
//       E_x = e0 + i*e1  (Horizontal polarization complex amplitude)
//       E_y = e2 + i*e3  (Vertical polarization complex amplitude)
//   float4 B = (e4, e5, e6, e7)  -> Non-associative Octonionic S^7 fiber
//
// Memory footprint at 512^3 (134,217,728 8D nodes = 1.074B live FP32 DOFs):
//   Omega (A,B) = 4.00 GiB + Vel (A,B) = 4.00 GiB -> 8.00 GiB total VRAM
//   (Background optical medium / waveplates / triadic lattice evaluated
//    analytically on the fly in registers -> 0 bytes background VRAM!)
// ============================================================================

struct Oct8 {
    float4 a;
    float4 b;
};

__device__ __forceinline__ Oct8 oct_add(const Oct8& x, const Oct8& y) {
    Oct8 r;
    r.a = make_float4(x.a.x + y.a.x, x.a.y + y.a.y, x.a.z + y.a.z, x.a.w + y.a.w);
    r.b = make_float4(x.b.x + y.b.x, x.b.y + y.b.y, x.b.z + y.b.z, x.b.w + y.b.w);
    return r;
}

__device__ __forceinline__ Oct8 oct_sub(const Oct8& x, const Oct8& y) {
    Oct8 r;
    r.a = make_float4(x.a.x - y.a.x, x.a.y - y.a.y, x.a.z - y.a.z, x.a.w - y.a.w);
    r.b = make_float4(x.b.x - y.b.x, x.b.y - y.b.y, x.b.z - y.b.z, x.b.w - y.b.w);
    return r;
}

__device__ __forceinline__ Oct8 oct_scale(const Oct8& x, float s) {
    Oct8 r;
    r.a = make_float4(x.a.x * s, x.a.y * s, x.a.z * s, x.a.w * s);
    r.b = make_float4(x.b.x * s, x.b.y * s, x.b.z * s, x.b.w * s);
    return r;
}

// Quaternion multiplication on float4: (w, i, j, k)
__device__ __forceinline__ float4 q_mul(const float4& p, const float4& q) {
    return make_float4(
        p.x*q.x - p.y*q.y - p.z*q.z - p.w*q.w,
        p.x*q.y + p.y*q.x + p.z*q.w - p.w*q.z,
        p.x*q.z - p.y*q.w + p.z*q.x + p.w*q.y,
        p.x*q.w + p.y*q.z - p.z*q.y + p.w*q.x
    );
}

__device__ __forceinline__ float4 q_conj(const float4& p) {
    return make_float4(p.x, -p.y, -p.z, -p.w);
}

// Cayley-Dickson octonion multiplication: (a, b)*(c, d) = (a*c - d^* * b, d*a + b * c^*)
__device__ __forceinline__ Oct8 oct_mul(const Oct8& x, const Oct8& y) {
    float4 ac = q_mul(x.a, y.a);
    float4 dcb = q_mul(q_conj(y.b), x.b);
    float4 da = q_mul(y.b, x.a);
    float4 bcc = q_mul(x.b, q_conj(y.a));
    Oct8 r;
    r.a = make_float4(ac.x - dcb.x, ac.y - dcb.y, ac.z - dcb.z, ac.w - dcb.w);
    r.b = make_float4(da.x + bcc.x, da.y + bcc.y, da.z + bcc.z, da.w + bcc.w);
    return r;
}

// Exact octonion associator [x, y, z] = (x*y)*z - x*(y*z)
__device__ __forceinline__ Oct8 oct_assoc(const Oct8& x, const Oct8& y, const Oct8& z) {
    return oct_sub(oct_mul(oct_mul(x, y), z), oct_mul(x, oct_mul(y, z)));
}

// Analytical localized RHC optical interaction cell currents Jx, Jy, Jz in Im(O)
// Returns (c_eff_sq_x, c_eff_sq_y, Jx, Jy, Jz) where:
//   bench_mode == 0 : Vacuum (flat U(1) Maxwell, c_eff^2 = c0^2, M_curv = 0)
//   bench_mode == 1 : Peres/Stokes Dual-Slab Cell (Slab A + Slab B; order_flag 0=AB, 1=BA)
//                     Supports pure U(1) scalar, classical SU(2) birefringent Jones,
//                     and active S^7 skew-symmetric SO(7) Faraday gyrotropy
//   bench_mode == 2 : Opposed-Beam Midplane Still-Point Zone (isotropic S^3/S^7 optical cell)
//   bench_mode == 3 : LG3 120-deg Triadic Azimuthal Lattice Cell (m=3 cos(3*phi) + S^7)
__device__ __forceinline__ void eval_optical_cell(
    int ix, int iy, int iz, int D,
    int bench_mode, int order_flag,
    float c0, float rcore, float kappa_cell, float eps_triad,
    float beta_oct, float birefringence_su2,
    float& c2_H, float& c2_V,
    Oct8& Jx, Oct8& Jy, Oct8& Jz
) {
    float half = 0.5f * (float)D;
    float x = (float)ix - half;
    float y = (float)iy - half;
    float z = (float)iz - half;
    float r2_xy = x*x + y*y;
    float r2_3d = r2_xy + z*z;
    float inv_r = 1.0f / (rcore + 1e-6f);

    // Default vacuum
    c2_H = c0 * c0;
    c2_V = c0 * c0;
    Jx.a = make_float4(0.f, 0.f, 0.f, 0.f); Jx.b = make_float4(0.f, 0.f, 0.f, 0.f);
    Jy.a = make_float4(0.f, 0.f, 0.f, 0.f); Jy.b = make_float4(0.f, 0.f, 0.f, 0.f);
    Jz.a = make_float4(0.f, 0.f, 0.f, 0.f); Jz.b = make_float4(0.f, 0.f, 0.f, 0.f);

    if (bench_mode == 0) {
        return;
    }

    if (bench_mode == 1) {
        // Dual-slab optical cell centered at z = 0:
        // Slab 1 at z1 = -0.35*rcore, Slab 2 at z2 = +0.35*rcore, thickness w_z = 0.22*rcore
        float wz = 0.22f * rcore;
        float z_shift = 0.35f * rcore;
        float zA = (order_flag == 0) ? -z_shift : +z_shift;
        float zB = (order_flag == 0) ? +z_shift : -z_shift;

        float env_r = expf(-r2_xy / (2.5f * rcore * rcore));
        float envA = expf(-((z - zA)*(z - zA)) / (2.0f * wz * wz)) * env_r;
        float envB = expf(-((z - zB)*(z - zB)) / (2.0f * wz * wz)) * env_r;

        // Scalar & birefringent refractive index (classical SU(2) waveplate)
        // Slab A delays V relative to H; Slab B has rotated/mixed index + scalar shift
        float idx_H = 1.0f + kappa_cell * (envA * 1.0f + envB * 1.25f);
        float idx_V = 1.0f + kappa_cell * (envA * (1.0f + birefringence_su2) + envB * (1.25f - 0.5f * birefringence_su2));
        c2_H = (c0 * c0) / idx_H;
        c2_V = (c0 * c0) / idx_V;

        // Octonionic non-associative currents active inside slabs A & B
        // Slab A drives (e1, e2, e4), Slab B drives 120-deg rotated (e2, e3, e5, e6)
        float sA = envA * inv_r;
        float sB = envB * inv_r;
        Jx.a = make_float4(0.f, 1.0f * sA - 0.5f * sB, 0.8660254f * sB, 0.f);
        Jx.b = make_float4(beta_oct * sA, 0.f, beta_oct * 0.5f * sB, 0.f);
        Jy.a = make_float4(0.f, 0.f, 1.0f * sA, 0.8660254f * sB);
        Jy.b = make_float4(0.f, beta_oct * sA, 0.f, beta_oct * 0.8660254f * sB);
        Jz.a = make_float4(0.f, 0.35f * sB, 0.f, 1.0f * sA);
        Jz.b = make_float4(beta_oct * 0.5f * sB, 0.f, beta_oct * sA, 0.f);
        return;
    }

    if (bench_mode == 2) {
        // Opposed-beam still-point interaction cell centered at origin (smooth spherical Hopfion-like zone)
        float env = expf(-r2_3d / (rcore * rcore));
        float idx = 1.0f + kappa_cell * env;
        c2_H = (c0 * c0) / idx;
        c2_V = c2_H;

        float ux = x * inv_r;
        float uy = y * inv_r;
        float uz = z * inv_r;
        float s = env * inv_r;
        Jx.a = make_float4(0.f, s, -uz * s, uy * s);
        Jx.b = make_float4(beta_oct * s, beta_oct * ux * s, 0.f, 0.f);
        Jy.a = make_float4(0.f, uz * s, s, -ux * s);
        Jy.b = make_float4(0.f, beta_oct * s, beta_oct * uy * s, 0.f);
        Jz.a = make_float4(0.f, -uy * s, ux * s, s);
        Jz.b = make_float4(0.f, 0.f, beta_oct * s, beta_oct * uz * s);
        return;
    }

    if (bench_mode == 3) {
        // LG3 120-degree triadic lattice interaction cell centered at z = 0
        float wz = 0.55f * rcore;
        float env_z = expf(-(z * z) / (2.0f * wz * wz));
        float env_r = expf(-r2_xy / (1.8f * rcore * rcore));
        float env = env_z * env_r;

        // Exact cos(3*phi) = (x^3 - 3*x*y^2) / r^3 (branch-cut free, zero atan2 cost!)
        float r_xy = sqrtf(r2_xy + 1e-8f);
        float cos3phi = (x*x*x - 3.0f*x*y*y) / (r_xy*r_xy*r_xy + 1e-8f);
        float sin3phi = (3.0f*x*x*y - y*y*y) / (r_xy*r_xy*r_xy + 1e-8f);
        // Smooth radial ramp (r/rcore)^2 so origin is C^2 smooth
        float r_ramp = r2_xy / (r2_xy + 0.15f * rcore * rcore);

        float idx = 1.0f + kappa_cell * env * (1.0f + eps_triad * r_ramp * cos3phi);
        if (idx < 0.25f) idx = 0.25f;
        c2_H = (c0 * c0) / idx;
        c2_V = c2_H;

        float s = env * inv_r;
        Jx.a = make_float4(0.f, s, eps_triad * cos3phi * s, 0.f);
        Jx.b = make_float4(beta_oct * s, beta_oct * eps_triad * sin3phi * s, 0.f, 0.f);
        Jy.a = make_float4(0.f, 0.f, s, eps_triad * sin3phi * s);
        Jy.b = make_float4(0.f, beta_oct * s, beta_oct * eps_triad * cos3phi * s, 0.f);
        Jz.a = make_float4(0.f, eps_triad * sin3phi * s, 0.f, s);
        Jz.b = make_float4(0.f, 0.f, beta_oct * s, beta_oct * s);
        return;
    }
}

// Apply exact skew-symmetric octonionic curvature operator M_curv(v)
// M_curv(v) = [v, Jx, Jy] + [v, Jy, Jz] + [v, Jz, Jx]
__device__ __forceinline__ Oct8 apply_M_curv(
    const Oct8& v, const Oct8& Jx, const Oct8& Jy, const Oct8& Jz
) {
    Oct8 t1 = oct_assoc(v, Jx, Jy);
    Oct8 t2 = oct_assoc(v, Jy, Jz);
    Oct8 t3 = oct_assoc(v, Jz, Jx);
    return oct_add(oct_add(t1, t2), t3);
}

// 4th-order Taylor skew-exponential rotation: v <- exp(h * M_curv) * v
__device__ __forceinline__ Oct8 skew_exp4(
    const Oct8& v, const Oct8& Jx, const Oct8& Jy, const Oct8& Jz, float h
) {
    if (fabsf(h) < 1e-12f) return v;
    Oct8 m1 = oct_scale(apply_M_curv(v, Jx, Jy, Jz), h);
    Oct8 m2 = oct_scale(apply_M_curv(m1, Jx, Jy, Jz), 0.5f * h);
    Oct8 m3 = oct_scale(apply_M_curv(m2, Jx, Jy, Jz), (1.0f / 3.0f) * h);
    Oct8 m4 = oct_scale(apply_M_curv(m3, Jx, Jy, Jz), 0.25f * h);
    return oct_add(v, oct_add(oct_add(m1, m2), oct_add(m3, m4)));
}

// ============================================================================
// KERNEL 1: Initialize Optical Bench Wave Packets (Gaussian, Opposed-Beam, LG3)
// init_mode:
//   0 = Planar/Gaussian diagonal polarization (Ex+Ey)/sqrt(2) along +z (P10-1A)
//   1 = Single Gaussian beam along +z from z_L (P10-1B control)
//   2 = Opposed-Beam counter-propagating (+z from z_L, -z from z_R) with phase_diff_rad (P10-1B)
//   3 = LG3 (l = 3) Laguerre-Gauss Vortex beam along +z with slm_rot_rad & slm_sys_amp (P10-1C/D)
// ============================================================================
extern "C" __global__ void init_optical_bench_kernel(
    float4* __restrict__ om_a,
    float4* __restrict__ om_b,
    float4* __restrict__ vel_a,
    float4* __restrict__ vel_b,
    int D,
    int init_mode,
    double d_c0,
    double d_w0,
    double d_sig_z,
    double d_kz,
    double d_z_L,
    double d_z_R,
    double d_phase_diff_rad,
    double d_slm_rot_rad,
    double d_slm_quant_levels,
    double d_slm_sys_m3_amp,
    double d_slm_astig_m2_amp
) {
    float c0 = (float)d_c0;
    float w0 = (float)d_w0;
    float sig_z = (float)d_sig_z;
    float kz = (float)d_kz;
    float z_L = (float)d_z_L;
    float z_R = (float)d_z_R;
    float phase_diff_rad = (float)d_phase_diff_rad;
    float slm_rot_rad = (float)d_slm_rot_rad;
    float slm_quant_levels = (float)d_slm_quant_levels;
    float slm_sys_m3_amp = (float)d_slm_sys_m3_amp;
    float slm_astig_m2_amp = (float)d_slm_astig_m2_amp;

    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N = (long long)D * (long long)D * (long long)D;
    if (idx >= N) return;

    int ix = (int)(idx % D);
    int iy = (int)((idx / D) % D);
    int iz = (int)(idx / ((long long)D * D));

    float half = 0.5f * (float)D;
    float x = (float)ix - half;
    float y = (float)iy - half;
    float r2 = x*x + y*y;
    float z = (float)iz;

    float4 oa = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ob = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 vb = make_float4(0.f, 0.f, 0.f, 0.f);

    float omega = c0 * kz;

    if (init_mode == 0) {
        // Diagonal (Ex + Ey)/sqrt(2) Gaussian pulse moving in +z
        float dz = z - z_L;
        float env_xy = expf(-r2 / (w0 * w0));
        float env_z = expf(-(dz * dz) / (2.0f * sig_z * sig_z));
        float amp = 0.70710678f * env_xy * env_z;
        float ph = kz * dz;
        float cph = cosf(ph);
        float sph = sinf(ph);
        // Time derivative of f(z - c0*t) = -c0 * df/dz
        // d/dz [env_z * cos(kz*dz)] = env_z * (-(dz/sig_z^2)*cos - kz*sin)
        float env_slope = -dz / (sig_z * sig_z);
        float dcos_dt = -c0 * (env_slope * cph - kz * sph);
        float dsin_dt = -c0 * (env_slope * sph + kz * cph);

        oa = make_float4(amp * cph, amp * sph, amp * cph, amp * sph);
        va = make_float4(0.70710678f * env_xy * env_z * dcos_dt,
                         0.70710678f * env_xy * env_z * dsin_dt,
                         0.70710678f * env_xy * env_z * dcos_dt,
                         0.70710678f * env_xy * env_z * dsin_dt);
    } else if (init_mode == 1 || init_mode == 2) {
        // Beam 1 (+z from z_L): H-polarized (e0, e1) + small diagonal component
        float env_xy = expf(-r2 / (w0 * w0));
        float dz1 = z - z_L;
        float env1 = expf(-(dz1 * dz1) / (2.0f * sig_z * sig_z));
        float ph1 = kz * dz1;
        float c1 = cosf(ph1), s1 = sinf(ph1);
        float sl1 = -dz1 / (sig_z * sig_z);
        float dc1_dt = -c0 * (sl1 * c1 - kz * s1);
        float ds1_dt = -c0 * (sl1 * s1 + kz * c1);

        float amp1 = env_xy * env1;
        oa.x += amp1 * c1;
        oa.y += amp1 * s1;
        va.x += amp1 * dc1_dt;
        va.y += amp1 * ds1_dt;

        if (init_mode == 2) {
            // Beam 2 (-z from z_R) with phase_diff_rad (pi for 180-deg opposition, pi/2 for quadrature)
            float dz2 = z - z_R;
            float env2 = expf(-(dz2 * dz2) / (2.0f * sig_z * sig_z));
            float ph2 = -kz * dz2 + phase_diff_rad;
            float c2 = cosf(ph2), s2 = sinf(ph2);
            float sl2 = -dz2 / (sig_z * sig_z);
            // Moving in -z: f(z + c0*t) -> df/dt = +c0 * df/dz
            float dc2_dt = +c0 * (sl2 * c2 + kz * s2);
            float ds2_dt = +c0 * (sl2 * s2 - kz * c2);

            float amp2 = env_xy * env2;
            oa.x += amp2 * c2;
            oa.y += amp2 * s2;
            va.x += amp2 * dc2_dt;
            va.y += amp2 * ds2_dt;
        }
    } else if (init_mode == 3) {
        // LG3 (l = 3) Laguerre-Gauss Optical Vortex pulse along +z
        float dz = z - z_L;
        float env_z = expf(-(dz * dz) / (2.0f * sig_z * sig_z));
        float r = sqrtf(r2);
        float rho = 1.41421356f * r / (w0 + 1e-6f);
        float phi = atan2f(y, x);
        // Helical SLM phase 3*(phi - slm_rot_rad)
        float slm_phi = 3.0f * (phi - slm_rot_rad);
        // Optional realistic 8-bit SLM phase quantization (if slm_quant_levels > 1)
        if (slm_quant_levels > 1.0f) {
            float two_pi = 6.2831853f;
            float wrapped = fmodf(slm_phi, two_pi);
            if (wrapped < 0.f) wrapped += two_pi;
            float step_q = two_pi / slm_quant_levels;
            slm_phi = floorf(wrapped / step_q + 0.5f) * step_q;
        }
        // Optional classical SLM amplitude/astigmatism systematics (co-rotating with SLM!)
        float sys_mod = 1.0f
            + slm_sys_m3_amp * cosf(3.0f * (phi - slm_rot_rad))
            + slm_astig_m2_amp * cosf(2.0f * (phi - slm_rot_rad));

        float env_lg = (rho * rho * rho) * expf(-r2 / (w0 * w0)) * env_z * sys_mod;
        float ph = kz * dz + slm_phi;
        float cph = cosf(ph);
        float sph = sinf(ph);
        float sl = -dz / (sig_z * sig_z);
        float dcos_dt = -c0 * (sl * cph - kz * sph);
        float dsin_dt = -c0 * (sl * sph + kz * cph);

        // Linear H-polarized LG3 vortex in (e0, e1)
        oa.x = env_lg * cph;
        oa.y = env_lg * sph;
        va.x = env_lg * dcos_dt;
        va.y = env_lg * dsin_dt;
    }

    om_a[idx] = oa;
    om_b[idx] = ob;
    vel_a[idx] = va;
    vel_b[idx] = vb;
}

// ============================================================================
// KERNEL 2: Symplectic 2-Buffer Velocity Kick + 4th-Order Strang Skew-Exp
// ============================================================================
extern "C" __global__ void optical_bench_vel_step_kernel(
    const float4* __restrict__ om_a,
    const float4* __restrict__ om_b,
    float4* __restrict__ vel_a,
    float4* __restrict__ vel_b,
    int D,
    int bench_mode,
    int order_flag,
    double d_c0,
    double d_rcore,
    double d_kappa_cell,
    double d_eps_triad,
    double d_beta_oct,
    double d_birefringence_su2,
    double d_gamma_oct,
    double d_su2_mix_angle
) {
    float c0 = (float)d_c0;
    float rcore = (float)d_rcore;
    float kappa_cell = (float)d_kappa_cell;
    float eps_triad = (float)d_eps_triad;
    float beta_oct = (float)d_beta_oct;
    float birefringence_su2 = (float)d_birefringence_su2;
    float gamma_oct = (float)d_gamma_oct;
    float su2_mix_angle = (float)d_su2_mix_angle;

    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N = (long long)D * (long long)D * (long long)D;
    if (idx >= N) return;

    int ix = (int)(idx % D);
    int iy = (int)((idx / D) % D);
    int iz = (int)(idx / ((long long)D * D));

    int xm = (ix == 0) ? (D - 1) : (ix - 1);
    int xp = (ix == D - 1) ? 0 : (ix + 1);
    int ym = (iy == 0) ? (D - 1) : (iy - 1);
    int yp = (iy == D - 1) ? 0 : (iy + 1);
    int zm = (iz == 0) ? (D - 1) : (iz - 1);
    int zp = (iz == D - 1) ? 0 : (iz + 1);

    long long stride_y = (long long)D;
    long long stride_z = (long long)D * D;
    long long base_yz = (long long)iz * stride_z + (long long)iy * stride_y;

    float4 oa0 = om_a[idx];
    float4 ob0 = om_b[idx];

    float4 lap_a = make_float4(-6.f * oa0.x, -6.f * oa0.y, -6.f * oa0.z, -6.f * oa0.w);
    float4 lap_b = make_float4(-6.f * ob0.x, -6.f * ob0.y, -6.f * ob0.z, -6.f * ob0.w);

    long long nb[6] = {
        base_yz + xm,
        base_yz + xp,
        (long long)iz * stride_z + (long long)ym * stride_y + ix,
        (long long)iz * stride_z + (long long)yp * stride_y + ix,
        (long long)zm * stride_z + (long long)iy * stride_y + ix,
        (long long)zp * stride_z + (long long)iy * stride_y + ix
    };
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float4 na = om_a[nb[k]];
        float4 nbv = om_b[nb[k]];
        lap_a.x += na.x; lap_a.y += na.y; lap_a.z += na.z; lap_a.w += na.w;
        lap_b.x += nbv.x; lap_b.y += nbv.y; lap_b.z += nbv.z; lap_b.w += nbv.w;
    }

    float c2_H, c2_V;
    Oct8 Jx, Jy, Jz;
    eval_optical_cell(
        ix, iy, iz, D, bench_mode, order_flag,
        c0, rcore, kappa_cell, eps_triad, beta_oct, birefringence_su2,
        c2_H, c2_V, Jx, Jy, Jz
    );

    Oct8 v;
    v.a = vel_a[idx];
    v.b = vel_b[idx];

    // Half-step skew-symmetric SO(7) octonion Faraday rotation (exact skip when J=0 or v=0)
    float h = 0.5f * gamma_oct;
    float j_mag = fabsf(Jx.a.y) + fabsf(Jx.a.z) + fabsf(Jx.b.x) + fabsf(Jy.a.z) + fabsf(Jy.b.y) + fabsf(Jz.a.w) + fabsf(Jz.b.z);
    bool do_gyro = (bench_mode != 0 && fabsf(h) > 1e-12f && j_mag > 1e-7f);
    if (do_gyro) {
        float v_mag = fabsf(v.a.x) + fabsf(v.a.y) + fabsf(v.a.z) + fabsf(v.a.w)
                    + fabsf(v.b.x) + fabsf(v.b.y) + fabsf(v.b.z) + fabsf(v.b.w);
        if (v_mag > 1e-12f) {
            v = skew_exp4(v, Jx, Jy, Jz, h);
        }
    }

    // Optional classical lossless SU(2) waveplate mixing in Slab B (rotates H <-> V strictly inside S^3!)
    // Applied symmetrically around Laplacian kick so Jones order AB != BA is classically exact
    float mix_B = 0.0f;
    if (bench_mode == 1 && fabsf(su2_mix_angle) > 1e-12f) {
        float half_d = 0.5f * (float)D;
        float x = (float)ix - half_d, y = (float)iy - half_d, z = (float)iz - half_d;
        float wz = 0.22f * rcore;
        float zB = (order_flag == 0) ? +0.35f * rcore : -0.35f * rcore;
        float envB = expf(-((z - zB)*(z - zB)) / (2.0f * wz * wz)) * expf(-(x*x + y*y) / (2.5f * rcore * rcore));
        mix_B = 0.5f * su2_mix_angle * envB;
    }

    if (fabsf(mix_B) > 1e-12f) {
        float cm = cosf(mix_B), sm = sinf(mix_B);
        float vx_r = cm * v.a.x - sm * v.a.z;
        float vy_r = sm * v.a.x + cm * v.a.z;
        float vx_i = cm * v.a.y - sm * v.a.w;
        float vy_i = sm * v.a.y + cm * v.a.w;
        v.a = make_float4(vx_r, vx_i, vy_r, vy_i);
    }

    // Symplectic Laplacian velocity kick (anisotropic c2_H, c2_V on S^3; average c2 on S^7)
    float c2_s7 = 0.5f * (c2_H + c2_V);
    v.a.x += c2_H * lap_a.x;
    v.a.y += c2_H * lap_a.y;
    v.a.z += c2_V * lap_a.z;
    v.a.w += c2_V * lap_a.w;
    v.b.x += c2_s7 * lap_b.x;
    v.b.y += c2_s7 * lap_b.y;
    v.b.z += c2_s7 * lap_b.z;
    v.b.w += c2_s7 * lap_b.w;

    if (fabsf(mix_B) > 1e-12f) {
        float cm = cosf(mix_B), sm = sinf(mix_B);
        float vx_r = cm * v.a.x - sm * v.a.z;
        float vy_r = sm * v.a.x + cm * v.a.z;
        float vx_i = cm * v.a.y - sm * v.a.w;
        float vy_i = sm * v.a.y + cm * v.a.w;
        v.a = make_float4(vx_r, vx_i, vy_r, vy_i);
    }

    // Second half-step skew-symmetric SO(7) octonion Faraday rotation
    if (do_gyro) {
        float v_mag2 = fabsf(v.a.x) + fabsf(v.a.y) + fabsf(v.a.z) + fabsf(v.a.w)
                     + fabsf(v.b.x) + fabsf(v.b.y) + fabsf(v.b.z) + fabsf(v.b.w);
        if (v_mag2 > 1e-12f) {
            v = skew_exp4(v, Jx, Jy, Jz, h);
        }
    }

    vel_a[idx] = v.a;
    vel_b[idx] = v.b;
}

// ============================================================================
// KERNEL 3: Symplectic Drift Update (Omega <- Omega + vel)
// ============================================================================
extern "C" __global__ void optical_bench_drift_kernel(
    float4* __restrict__ om_a,
    float4* __restrict__ om_b,
    const float4* __restrict__ vel_a,
    const float4* __restrict__ vel_b,
    int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N = (long long)D * (long long)D * (long long)D;
    if (idx >= N) return;
    float4 oa = om_a[idx], ob = om_b[idx];
    float4 va = vel_a[idx], vb = vel_b[idx];
    om_a[idx] = make_float4(oa.x + va.x, oa.y + va.y, oa.z + va.z, oa.w + va.w);
    om_b[idx] = make_float4(ob.x + vb.x, ob.y + vb.y, ob.z + vb.z, ob.w + vb.w);
}

// ============================================================================
// KERNEL 4: FP64 Grid-Stride Optical Bench Diagnostics Reduction (24 channels)
//   [0..7]   : Per-component kinetic energy 0.5 * v_c^2 (e0..e7)
//   [8..11]  : Integrated Optical Stokes (I_jones, Q, U, V) from Omega (e0..e3)
//   [12]     : Integrated S^7 optical intensity I_s7 = sum(e4..e7)^2
//   [13]     : Total z-weighted centroid num (z * E_tot)
//   [14]     : Midplane slab (|z - D/2| <= 2) signed Poynting flux S_z = -<v, d_z Omega>
//   [15]     : Midplane slab |S_z| magnitude
//   [16]     : Midplane slab scalar energy density Phi_scalar
//   [17]     : Detector-zone (z > D/2 + 8) E_tot
//   [18]     : Detector-zone z-weighted centroid num
//   [19]     : Detector-zone Stokes Q
//   [20]     : Detector-zone Stokes U
//   [21]     : Detector-zone Stokes V
//   [22]     : Detector-zone I_s7
//   [23]     : NaN count
// ============================================================================
extern "C" __global__ void optical_bench_reduce_kernel(
    const float4* __restrict__ om_a,
    const float4* __restrict__ om_b,
    const float4* __restrict__ vel_a,
    const float4* __restrict__ vel_b,
    double* __restrict__ out24,
    int D,
    double d_c0
) {
    float c0 = (float)d_c0;
    double acc[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc[i] = 0.0;

    long long N = (long long)D * (long long)D * (long long)D;
    long long stride_z = (long long)D * D;
    int half = D / 2;

    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < N;
         idx += (long long)gridDim.x * blockDim.x)
    {
        float4 oa = om_a[idx];
        float4 ob = om_b[idx];
        float4 va = vel_a[idx];
        float4 vb = vel_b[idx];

        if (isnan(oa.x) || isnan(oa.y) || isnan(oa.z) || isnan(oa.w) ||
            isnan(ob.x) || isnan(ob.y) || isnan(ob.z) || isnan(ob.w) ||
            isnan(va.x) || isnan(vb.x)) {
            acc[23] += 1.0;
            continue;
        }

        double e0 = 0.5 * (double)va.x * va.x;
        double e1 = 0.5 * (double)va.y * va.y;
        double e2 = 0.5 * (double)va.z * va.z;
        double e3 = 0.5 * (double)va.w * va.w;
        double e4 = 0.5 * (double)vb.x * vb.x;
        double e5 = 0.5 * (double)vb.y * vb.y;
        double e6 = 0.5 * (double)vb.z * vb.z;
        double e7 = 0.5 * (double)vb.w * vb.w;

        acc[0] += e0; acc[1] += e1; acc[2] += e2; acc[3] += e3;
        acc[4] += e4; acc[5] += e5; acc[6] += e6; acc[7] += e7;

        double ih = (double)oa.x * oa.x + (double)oa.y * oa.y;
        double iv = (double)oa.z * oa.z + (double)oa.w * oa.w;
        double ij = ih + iv;
        double q_st = ih - iv;
        double u_st = 2.0 * ((double)oa.x * oa.z + (double)oa.y * oa.w);
        double v_st = 2.0 * ((double)oa.x * oa.w - (double)oa.y * oa.z);
        double is7 = (double)ob.x * ob.x + (double)ob.y * ob.y + (double)ob.z * ob.z + (double)ob.w * ob.w;

        acc[8]  += ij;
        acc[9]  += q_st;
        acc[10] += u_st;
        acc[11] += v_st;
        acc[12] += is7;

        int iz = (int)(idx / stride_z);
        double etot = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        acc[13] += (double)iz * etot;

        // Midplane Poynting flux & Still-Point energy density
        if (iz >= half - 2 && iz <= half + 2) {
            int zm = (iz == 0) ? (D - 1) : (iz - 1);
            int zp = (iz == D - 1) ? 0 : (iz + 1);
            long long rem = idx - (long long)iz * stride_z;
            float4 oam = om_a[(long long)zm * stride_z + rem];
            float4 oap = om_a[(long long)zp * stride_z + rem];
            float4 obm = om_b[(long long)zm * stride_z + rem];
            float4 obp = om_b[(long long)zp * stride_z + rem];

            double dza_x = 0.5 * ((double)oap.x - oam.x);
            double dza_y = 0.5 * ((double)oap.y - oam.y);
            double dza_z = 0.5 * ((double)oap.z - oam.z);
            double dza_w = 0.5 * ((double)oap.w - oam.w);
            double dzb_x = 0.5 * ((double)obp.x - obm.x);
            double dzb_y = 0.5 * ((double)obp.y - obm.y);
            double dzb_z = 0.5 * ((double)obp.z - obm.z);
            double dzb_w = 0.5 * ((double)obp.w - obm.w);

            double sz = -(
                (double)va.x*dza_x + (double)va.y*dza_y + (double)va.z*dza_z + (double)va.w*dza_w +
                (double)vb.x*dzb_x + (double)vb.y*dzb_y + (double)vb.z*dzb_z + (double)vb.w*dzb_w
            );
            double gradz2 = dza_x*dza_x + dza_y*dza_y + dza_z*dza_z + dza_w*dza_w +
                            dzb_x*dzb_x + dzb_y*dzb_y + dzb_z*dzb_z + dzb_w*dzb_w;
            acc[14] += sz;
            acc[15] += fabs(sz);
            acc[16] += etot + 0.5 * (double)c0 * c0 * gradz2;
        }

        // Downstream detector zone (transmitted wave after interaction cell)
        if (iz > half + D / 16) {
            acc[17] += ij + is7;
            acc[18] += (double)iz * (ij + is7);
            acc[19] += q_st;
            acc[20] += u_st;
            acc[21] += v_st;
            acc[22] += is7;
        }
    }

    // Lock-free block reduction into per-block FP64 row (out24_blk[blockIdx.x * 24 + c])
    __shared__ double smem[256];
    int tid = threadIdx.x;
    #pragma unroll
    for (int c = 0; c < 24; ++c) {
        smem[tid] = acc[c];
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        if (tid == 0) out24[(long long)blockIdx.x * 24 + c] = smem[0];
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 5: Azimuthal Fourier Mode Extractor on Detector Slab (for LG3 Vortex)
// Integrates intensity I(x,y) = |Omega|^2 over detector z-window [z_min, z_max]
// Lock-free per-block FP64 accumulation:
//   out_harm_blk[blockIdx.x * 11 + 0..10] -> m=0, and cos/sin for m in {1,2,3,4,6}
//   out_hist_blk[blockIdx.x * 72 + 0..71] -> 72-bin angular profile (5 deg/bin)
// ============================================================================
extern "C" __global__ void lg3_azimuthal_reduce_kernel(
    const float4* __restrict__ om_a,
    const float4* __restrict__ om_b,
    double* __restrict__ out_harm_blk,
    double* __restrict__ out_hist_blk,
    int D,
    int z_min,
    int z_max
) {
    long long plane_N = (long long)D * D;
    long long stride_z = plane_N;
    float half = 0.5f * (float)D;
    int tid = threadIdx.x;

    double h_loc[11];
    #pragma unroll
    for (int i = 0; i < 11; ++i) h_loc[i] = 0.0;

    __shared__ float sh_hist_f[72];
    if (tid < 72) sh_hist_f[tid] = 0.0f;
    __syncthreads();

    for (long long p = (long long)blockIdx.x * blockDim.x + tid;
         p < plane_N;
         p += (long long)gridDim.x * blockDim.x)
    {
        int ix = (int)(p % D);
        int iy = (int)(p / D);
        float x = (float)ix - half;
        float y = (float)iy - half;
        float r2 = x*x + y*y;
        if (r2 < 4.0f) continue;

        double intensity = 0.0;
        for (int iz = z_min; iz <= z_max; ++iz) {
            long long idx = (long long)iz * stride_z + p;
            float4 oa = om_a[idx];
            float4 ob = om_b[idx];
            intensity += (double)oa.x*oa.x + (double)oa.y*oa.y + (double)oa.z*oa.z + (double)oa.w*oa.w
                       + (double)ob.x*ob.x + (double)ob.y*ob.y + (double)ob.z*ob.z + (double)ob.w*ob.w;
        }
        if (intensity <= 0.0) continue;

        double phi = atan2((double)y, (double)x);
        h_loc[0]  += intensity;
        h_loc[1]  += intensity * cos(1.0 * phi);
        h_loc[2]  += intensity * sin(1.0 * phi);
        h_loc[3]  += intensity * cos(2.0 * phi);
        h_loc[4]  += intensity * sin(2.0 * phi);
        h_loc[5]  += intensity * cos(3.0 * phi);
        h_loc[6]  += intensity * sin(3.0 * phi);
        h_loc[7]  += intensity * cos(4.0 * phi);
        h_loc[8]  += intensity * sin(4.0 * phi);
        h_loc[9]  += intensity * cos(6.0 * phi);
        h_loc[10] += intensity * sin(6.0 * phi);

        double phi_pos = (phi < 0.0) ? (phi + 6.283185307179586) : phi;
        int bin = (int)(phi_pos * (72.0 / 6.283185307179586));
        if (bin < 0) bin = 0;
        if (bin >= 72) bin = 71;
        atomicAdd(&sh_hist_f[bin], (float)intensity);
    }
    __syncthreads();

    if (tid < 72) {
        out_hist_blk[(long long)blockIdx.x * 72 + tid] = (double)sh_hist_f[tid];
    }

    __shared__ double smem[256];
    #pragma unroll
    for (int c = 0; c < 11; ++c) {
        smem[tid] = h_loc[c];
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        if (tid == 0) out_harm_blk[(long long)blockIdx.x * 11 + c] = smem[0];
        __syncthreads();
    }
}
