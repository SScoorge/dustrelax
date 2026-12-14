// Single-file zero-dependency C++17 + OpenMP + optional CUDA native kernel for dustrelax.
//
// Compile for multi-core CPU (OpenMP):
//   g++ -O3 -march=native -fopenmp -shared -fPIC dustrelax_kernels.cpp -o libdustrelax_omp.so
// Compile with NVIDIA CUDA + OpenMP:
//   nvcc -O3 -std=c++17 -Xcompiler "-fopenmp -fPIC" --shared -x cu dustrelax_kernels.cpp -o libdustrelax_cuda.so
//
// Exposes plain C ABI (`extern "C"`) for zero-friction Python `ctypes` loading across all Python versions.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD_FUNC __host__ __device__
#else
#define HD_FUNC inline
#endif

static constexpr double C_G        = 6.67430e-8;
static constexpr double C_MP       = 1.67262192369e-24;
static constexpr double C_SIGMA_H2 = 2.0e-15;
static constexpr double C_BROWN    = 4.2592967532662155e-24;
static constexpr double C_PI       = 3.14159265358979323846;
static constexpr double C_YEAR     = 31557600.0;

HD_FUNC double oc07_vrel2(double St1, double St2, double s) {
    if (s >= 1.0) return 0.0;
    const double a_ = 0.51505382481121010;
    const double b_ = 0.12876345620280252;
    double st_hi = St1 > St2 ? St1 : St2;
    double Sts = (st_hi > 1.0)
        ? 1.0
        : st_hi * (1.0 - b_ + std::sqrt(b_ * b_ + a_ * (1.0 - st_hi) / (1.0 + st_hi)));
    if (s > Sts) Sts = s;

    auto V1 = [Sts](double St) -> double {
        return (St * St * (1.0 - Sts)) / ((Sts + St) * (1.0 + St));
    };
    auto V2 = [Sts, s](double St) -> double {
        const double ds = Sts - s;
        return ds * (St * (Sts + s) + Sts * s) / ((St + Sts) * (St + s));
    };
    const double sum_st = St1 + St2;
    const double term = (sum_st > 0.0 ? ((St1 - St2) / sum_st) * (V1(St1) - V1(St2)) : 0.0)
                        + V2(St1) + V2(St2);
    return term > 0.0 ? term : 0.0;
}

// ============================================================================
// Dense Gaussian elimination with partial pivoting for dynamic `na` (host)
// ============================================================================
static bool solve_linear_host(int na, double* aug, double* x) {
    const int stride = na + 1;
    for (int col = 0; col < na; ++col) {
        int piv = col;
        double max_a = std::abs(aug[col * stride + col]);
        for (int r = col + 1; r < na; ++r) {
            double v = std::abs(aug[r * stride + col]);
            if (v > max_a) { max_a = v; piv = r; }
        }
        if (!(max_a > 0.0) || !std::isfinite(max_a)) return false;
        if (piv != col) {
            for (int c = col; c <= na; ++c) {
                std::swap(aug[col * stride + c], aug[piv * stride + c]);
            }
        }
        const double inv_piv = 1.0 / aug[col * stride + col];
        for (int r = col + 1; r < na; ++r) {
            const double factor = aug[r * stride + col] * inv_piv;
            if (factor == 0.0) continue;
            for (int c = col + 1; c <= na; ++c) {
                aug[r * stride + c] -= factor * aug[col * stride + c];
            }
        }
    }
    for (int r = na - 1; r >= 0; --r) {
        double s = aug[r * stride + na];
        for (int c = r + 1; c < na; ++c) s -= aug[r * stride + c] * x[c];
        x[r] = s / aug[r * stride + r];
        if (!std::isfinite(x[r])) return false;
    }
    return true;
}

// ============================================================================
// 1. Closed-box local coagulation-fragmentation equilibrium solver (OpenMP CPU)
//    Supports ANY runtime `na`, full 2D T/cs2, vr_gas, vfrag, alpha, & gravity!
// ============================================================================
static void solve_one_target_cell_host(
    int c,
    int na,
    int P,
    double Mstar,
    double mu,
    double rho_s,
    int gravity_mode,
    const double* a,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const double* half,
    const int32_t* overflow,
    const int32_t* g_in_idx,
    const double* g_in_val,
    const double* g_loss_j,
    const double* g_loss_k,
    const int32_t* f_corr_idx,
    const double* f_corr_val,
    const double* f_loss_j,
    const double* f_loss_k,
    const double* debris_frac,
    const double* R_arr,
    const double* z_arr,
    const double* rho_arr,
    const double* cs2_arr,
    const double* uc_arr,
    const double* vr_arr,
    const double* alpha_arr,
    const double* vfrag_arr,
    double* out_f,
    double* out_qfrag,
    double* out_qgrow,
    int32_t& out_steps,
    double& out_rel_net,
    double& out_worst_pop,
    int32_t& out_status,
    // Pre-allocated thread-local scratch buffers:
    std::vector<double>& st,
    std::vector<double>& vR,
    std::vector<double>& vphi,
    std::vector<double>& vz,
    std::vector<double>& cg,
    std::vector<double>& cf,
    std::vector<double>& J,
    std::vector<double>& deb_J,
    std::vector<double>& aug
) {
    const double R = R_arr[c];
    const double z = z_arr[c];
    const double rho_g = rho_arr[c];
    const double cs2 = cs2_arr[c];
    const double cs = std::sqrt(cs2);
    const double uc = uc_arr[c];
    const double vr_g = vr_arr[c];
    const double alpha = alpha_arr[c];
    const double vfrag = vfrag_arr[c];

    const double omega = std::sqrt(C_G * Mstar / (R * R * R));
    const double mfp = mu * C_MP / (rho_g * C_SIGMA_H2);
    const double denom_re = alpha * cs / omega / mfp;
    const double s_eddy = denom_re > 0.0 ? (1.0 / std::sqrt(denom_re)) : 1e30;
    const double sph_fac = (gravity_mode == 1) ? std::pow(1.0 + (z * z) / (R * R), -1.5) : 1.0;

    const double ts_pref = std::sqrt(C_PI / 8.0) * rho_s / (rho_g * cs);
    for (int i = 0; i < na; ++i) {
        st[i] = ts_pref * a[i] * omega;
        const double denom = 1.0 + st[i] * st[i];
        vR[i] = (vr_g + st[i] * uc) / denom;
        vphi[i] = omega * R + uc / (2.0 * denom);
        const double st_cap = st[i] < 0.5 ? st[i] : 0.5;
        vz[i] = -st_cap * omega * z * sph_fac;
    }

    const double vf2_1p5 = 1.5 * vfrag * vfrag;
    for (int p = 0; p < P; ++p) {
        const int j = large[p];
        const int k = small[p];
        double dv2 = alpha * cs2 * oc07_vrel2(st[j], st[k], s_eddy);
        dv2 += C_BROWN * mu * (1.0 / m[j] + 1.0 / m[k]) * cs2;
        const double dvr = vR[j] - vR[k];
        const double dvp = vphi[j] - vphi[k];
        const double dvz = vz[j] - vz[k];
        dv2 += dvr * dvr + dvp * dvp + dvz * dvz;
        const double dv = std::sqrt(dv2);
        const double x = dv2 > 0.0 ? (vf2_1p5 / dv2) : 1e30;
        const double pf = (x < 700.0) ? ((1.0 + x) * std::exp(-x)) : 0.0;
        const double pg = (x < 700.0) ? (-std::expm1(std::log1p(x) - x)) : 1.0;
        const double xsec = C_PI * (a[j] + a[k]) * (a[j] + a[k]);
        // Scale internal time by C_YEAR for well-conditioned Newton numbers; unscale qfrag/qgrow on exit
        const double rate = C_YEAR * half[p] * xsec * dv / (m[j] * m[k]);
        cg[p] = overflow[p] ? 0.0 : (rate * pg);
        cf[p] = rate * pf;
    }

    std::vector<double> f(na, 0.0), plus(na, 0.0), minus(na, 0.0), deb_w(na, 0.0);
    std::vector<double> qf_yr(na, 0.0), qg_yr(na, 0.0);

    auto eval_fluxes = [&](const double* fv, double* pl, double* mn, double* qf_out, double* qg_out) {
        std::fill(deb_w.begin(), deb_w.end(), 0.0);
        for (int i = 0; i < na; ++i) {
            pl[i] = 0.0; mn[i] = 0.0;
            if (qf_out) qf_out[i] = 0.0;
            if (qg_out) qg_out[i] = 0.0;
        }
        for (int p = 0; p < P; ++p) {
            const int j = large[p];
            const int k = small[p];
            const double pair_f = fv[j] * fv[k];
            if (pair_f == 0.0) continue;
            const double cgp = cg[p] * pair_f;
            const double cfp = cf[p] * pair_f;
            if (cgp > 0.0) {
                for (int t = 0; t < 2; ++t) {
                    int b = g_in_idx[2 * p + t];
                    if (b >= 0) {
                        const double gain = cgp * g_in_val[2 * p + t];
                        pl[b] += gain;
                        if (qg_out) qg_out[b] += gain;
                    }
                }
                mn[j] += cgp * g_loss_j[p];
                if (k != j) mn[k] += cgp * g_loss_k[p];
            }
            if (cfp > 0.0) {
                deb_w[k] += cfp * (2.0 * m[k]);
                for (int t = 0; t < 3; ++t) {
                    int b = f_corr_idx[3 * p + t];
                    if (b >= 0) {
                        const double gain = cfp * f_corr_val[3 * p + t];
                        pl[b] += gain;
                        if (qf_out) qf_out[b] += gain;
                    }
                }
                mn[j] += cfp * f_loss_j[p];
                if (k != j) mn[k] += cfp * f_loss_k[p];
            }
        }
        for (int i = 0; i < na; ++i) {
            double acc = 0.0;
            for (int k = i; k < na; ++k) {
                acc += debris_frac[k * na + i] * deb_w[k];
            }
            pl[i] += acc;
            if (qf_out) qf_out[i] += acc;
        }
    };

    f[0] = 1.0;
    eval_fluxes(f.data(), plus.data(), minus.data(), qf_yr.data(), qg_yr.data());
    if (minus[0] <= 1e-300) {
        for (int i = 0; i < na; ++i) {
            out_f[i] = f[i];
            out_qfrag[i] = qf_yr[i] / C_YEAR;
            out_qgrow[i] = qg_yr[i] / C_YEAR;
        }
        out_steps = 0; out_rel_net = 0.0; out_worst_pop = 0.0;
        out_status = 2;  // Explicitly mark collisionless frozen monomer state!
        return;
    }

    const double minus0 = minus[0];
    double dtau = 1.0 / minus0;
    double rel_net = 1.0, worst_pop = 1.0;
    int status = 0;
    int step = 0;
    // Mass-ratio threshold for top-saturated runaway growth (resolution-independent!)
    const double m_top_cut = 0.01 * m[na - 1];

    std::vector<double> df(na), f_cand(na), plus_c(na), minus_c(na);
    const int stride = na + 1;

    for (step = 0; step < 2500; ++step) {
        eval_fluxes(f.data(), plus.data(), minus.data(), nullptr, nullptr);
        double sum_p = 0.0, sum_m = 0.0;
        for (int i = 0; i < na; ++i) {
            sum_p += plus[i];
            sum_m += minus[i];
        }
        const double gamma_top = (sum_m - sum_p > 1e-12 * sum_m) ? (sum_m - sum_p) : 0.0;
        double act = 0.0, abs_net = 0.0;
        worst_pop = 0.0;
        int imax = 0;
        double top_mass = 0.0;
        for (int i = 0; i < na; ++i) {
            if (f[i] > f[imax]) imax = i;
            if (m[i] >= m_top_cut) top_mass += f[i];
            const double p_eff = plus[i] + gamma_top * f[i];
            const double a_i = p_eff + minus[i];
            const double r_i = std::abs(p_eff - minus[i]);
            act += a_i;
            abs_net += r_i;
            if (f[i] > 1e-8 && a_i > 0.0) {
                const double w = r_i / a_i;
                if (w > worst_pop) worst_pop = w;
            }
        }
        if (act <= 1e-20 * minus0 || (act <= 1e-8 * minus0 && top_mass > 1.0 - 1e-5)) {
            rel_net = act > 0.0 ? (abs_net / act) : 0.0;
            status = 2;
            break;
        }
        rel_net = abs_net / act;
        if (rel_net < 1e-9 && worst_pop < 1e-5) {
            status = 1;
            break;
        }

        // 1) Assemble exact analytical Jacobian J[na * na]
        std::fill(J.begin(), J.end(), 0.0);
        std::fill(deb_J.begin(), deb_J.end(), 0.0);
        for (int p = 0; p < P; ++p) {
            const int j = large[p];
            const int k = small[p];
            const double fj = f[j], fk = f[k];
            if (fj == 0.0 && fk == 0.0) continue;
            const double cgp = cg[p];
            const double cfp = cf[p];
            if (cgp > 0.0) {
                for (int t = 0; t < 2; ++t) {
                    int b = g_in_idx[2 * p + t];
                    if (b >= 0) {
                        const double v = cgp * g_in_val[2 * p + t];
                        J[b * na + j] += fk * v;
                        J[b * na + k] += fj * v;
                    }
                }
                const double vj = -cgp * g_loss_j[p];
                J[j * na + j] += fk * vj;
                J[j * na + k] += fj * vj;
                if (k != j) {
                    const double vk = -cgp * g_loss_k[p];
                    J[k * na + j] += fk * vk;
                    J[k * na + k] += fj * vk;
                }
            }
            if (cfp > 0.0) {
                const double d_val = cfp * (2.0 * m[k]);
                deb_J[k * na + j] += fk * d_val;
                deb_J[k * na + k] += fj * d_val;
                for (int t = 0; t < 3; ++t) {
                    int b = f_corr_idx[3 * p + t];
                    if (b >= 0) {
                        const double v = cfp * f_corr_val[3 * p + t];
                        J[b * na + j] += fk * v;
                        J[b * na + k] += fj * v;
                    }
                }
                const double vj = -cfp * f_loss_j[p];
                J[j * na + j] += fk * vj;
                J[j * na + k] += fj * vj;
                if (k != j) {
                    const double vk = -cfp * f_loss_k[p];
                    J[k * na + j] += fk * vk;
                    J[k * na + k] += fj * vk;
                }
            }
        }
        for (int i = 0; i < na; ++i) {
            for (int k = i; k < na; ++k) {
                const double w = debris_frac[k * na + i];
                if (w == 0.0) continue;
                for (int m_col = 0; m_col < na; ++m_col) {
                    J[i * na + m_col] += w * deb_J[k * na + m_col];
                }
            }
        }

        if (gamma_top > 0.0) {
            for (int m_col = 0; m_col < na; ++m_col) {
                double col_sum = 0.0;
                for (int r = 0; r < na; ++r) col_sum += J[r * na + m_col];
                for (int i = 0; i < na; ++i) J[i * na + m_col] -= f[i] * col_sum;
                J[m_col * na + m_col] += gamma_top;
            }
        }

        const double inv_dtau = (rel_net < 5e-2) ? 0.0 : (1.0 / dtau);
        for (int i = 0; i < na; ++i) {
            for (int m_col = 0; m_col < na; ++m_col) aug[i * stride + m_col] = -J[i * na + m_col];
            aug[i * stride + i] += inv_dtau;
            aug[i * stride + na] = plus[i] + gamma_top * f[i] - minus[i];
        }
        for (int m_col = 0; m_col < na; ++m_col) aug[imax * stride + m_col] = 1.0;
        aug[imax * stride + na] = 0.0;

        bool accepted = false;
        if (solve_linear_host(na, aug.data(), df.data())) {
            double alpha_ls = 1.0;
            for (int i = 0; i < na; ++i) {
                if (f[i] + df[i] < -1e-9 && df[i] < 0.0) {
                    double a_max = -f[i] / df[i];
                    if (0.98 * a_max < alpha_ls) alpha_ls = 0.98 * a_max;
                }
            }
            if (alpha_ls > 0.5) {
                double sum_c = 0.0;
                for (int i = 0; i < na; ++i) {
                    double v = f[i] + alpha_ls * df[i];
                    f_cand[i] = v > 0.0 ? v : 0.0;
                    sum_c += f_cand[i];
                }
                if (sum_c > 0.0) {
                    for (int i = 0; i < na; ++i) f_cand[i] /= sum_c;
                    eval_fluxes(f_cand.data(), plus_c.data(), minus_c.data(), nullptr, nullptr);
                    double sp_c = 0.0, sm_c = 0.0;
                    for (int i = 0; i < na; ++i) { sp_c += plus_c[i]; sm_c += minus_c[i]; }
                    const double gtop_c = (sm_c - sp_c > 1e-12 * sm_c) ? (sm_c - sp_c) : 0.0;
                    double act_c = 0.0, net_c = 0.0;
                    for (int i = 0; i < na; ++i) {
                        const double pe_c = plus_c[i] + gtop_c * f_cand[i];
                        act_c += pe_c + minus_c[i];
                        net_c += std::abs(pe_c - minus_c[i]);
                    }
                    const double rel_c = act_c > 0.0 ? (net_c / act_c) : 0.0;
                    if (rel_c < rel_net || step < 4) {
                        double tv_n = 0.0;
                        for (int i = 0; i < na; ++i) tv_n += std::abs(f_cand[i] - f[i]);
                        f.swap(f_cand);
                        dtau = std::min(dtau * (tv_n < 0.05 ? 5.0 : 2.0), 1e24 / minus0);
                        accepted = true;
                    }
                }
            }
        }
        if (accepted) continue;

        // 2) Unconditionally positive zero-column-sum Markov M-matrix continuation step
        std::fill(J.begin(), J.end(), 0.0);
        std::fill(deb_J.begin(), deb_J.end(), 0.0);
        for (int p = 0; p < P; ++p) {
            const int j = large[p];
            const int k = small[p];
            const double fj = f[j], fk = f[k];
            if (fj == 0.0 && fk == 0.0) continue;
            const double cgp = cg[p];
            const double cfp = cf[p];
            const double lj = cgp * g_loss_j[p] + cfp * f_loss_j[p];
            const double lk = (j == k) ? 0.0 : (cgp * g_loss_k[p] + cfp * f_loss_k[p]);
            const double ltot = lj + lk;
            if (ltot <= 0.0) continue;
            const double wj = lj / ltot;
            const double wk = 1.0 - wj;

            if (fk > 0.0 && wj > 0.0) {
                J[j * na + j] -= lj * fk;
                const double mul = wj * fk;
                if (cgp > 0.0) {
                    for (int t = 0; t < 2; ++t) {
                        int b = g_in_idx[2 * p + t];
                        if (b >= 0) J[b * na + j] += cgp * g_in_val[2 * p + t] * mul;
                    }
                }
                if (cfp > 0.0) {
                    deb_J[k * na + j] += cfp * (2.0 * m[k]) * mul;
                    for (int t = 0; t < 3; ++t) {
                        int b = f_corr_idx[3 * p + t];
                        if (b >= 0) J[b * na + j] += cfp * f_corr_val[3 * p + t] * mul;
                    }
                }
            }
            if (k != j && fj > 0.0 && wk > 0.0) {
                J[k * na + k] -= lk * fj;
                const double mul = wk * fj;
                if (cgp > 0.0) {
                    for (int t = 0; t < 2; ++t) {
                        int b = g_in_idx[2 * p + t];
                        if (b >= 0) J[b * na + k] += cgp * g_in_val[2 * p + t] * mul;
                    }
                }
                if (cfp > 0.0) {
                    deb_J[k * na + k] += cfp * (2.0 * m[k]) * mul;
                    for (int t = 0; t < 3; ++t) {
                        int b = f_corr_idx[3 * p + t];
                        if (b >= 0) J[b * na + k] += cfp * f_corr_val[3 * p + t] * mul;
                    }
                }
            }
        }
        for (int i = 0; i < na; ++i) {
            for (int k = i; k < na; ++k) {
                const double w = debris_frac[k * na + i];
                if (w == 0.0) continue;
                for (int m_col = 0; m_col < na; ++m_col) {
                    J[i * na + m_col] += w * deb_J[k * na + m_col];
                }
            }
        }
        if (gamma_top > 0.0) {
            // Fleming-Viot zero-column-sum M-matrix completion for open upper size boundary:
            for (int m_col = 0; m_col < na; ++m_col) {
                double col_sum = 0.0;
                for (int r = 0; r < na; ++r) col_sum += J[r * na + m_col];
                const double leak_col = (-col_sum > 0.0) ? (-col_sum) : 0.0;
                if (leak_col > 0.0) {
                    for (int i = 0; i < na; ++i) J[i * na + m_col] += f[i] * leak_col;
                }
            }
        }
        double max_diag = 0.0;
        for (int i = 0; i < na; ++i) {
            if (-J[i * na + i] > max_diag) max_diag = -J[i * na + i];
        }
        if (max_diag <= 1e-300) {
            status = 2;
            break;
        }
        const double mu_reg = std::max(1.0 / dtau, 1e-13 * max_diag);
        for (int i = 0; i < na; ++i) {
            for (int m_col = 0; m_col < na; ++m_col) aug[i * stride + m_col] = -J[i * na + m_col];
            aug[i * stride + i] += mu_reg;
            aug[i * stride + na] = mu_reg * f[i];
        }
        if (!solve_linear_host(na, aug.data(), f_cand.data())) break;
        double sum_c = 0.0, tv = 0.0;
        for (int i = 0; i < na; ++i) {
            f_cand[i] = f_cand[i] > 0.0 ? f_cand[i] : 0.0;
            sum_c += f_cand[i];
        }
        if (sum_c <= 0.0) { dtau *= 0.2; continue; }
        for (int i = 0; i < na; ++i) {
            f_cand[i] /= sum_c;
            tv += 0.5 * std::abs(f_cand[i] - f[i]);
        }
        f.swap(f_cand);
        dtau = std::min(dtau * 3.5, 1e35 / minus0);
        if (tv < 1e-12 || (step > 200 && tv < 1e-10)) {
            eval_fluxes(f.data(), plus.data(), minus.data(), nullptr, nullptr);
            double sp_f = 0.0, sm_f = 0.0;
            for (int i = 0; i < na; ++i) { sp_f += plus[i]; sm_f += minus[i]; }
            const double gtop_f = (sm_f - sp_f > 1e-12 * sm_f) ? (sm_f - sp_f) : 0.0;
            double a_tot = 0.0, n_tot = 0.0;
            worst_pop = 0.0;
            for (int i = 0; i < na; ++i) {
                double pe_f = plus[i] + gtop_f * f[i];
                double ai = pe_f + minus[i];
                double ri = std::abs(pe_f - minus[i]);
                a_tot += ai; n_tot += ri;
                if (f[i] > 1e-8 && ai > 0.0 && ri / ai > worst_pop) worst_pop = ri / ai;
            }
            rel_net = a_tot > 0.0 ? (n_tot / a_tot) : 0.0;
            status = (rel_net < 1e-9 && worst_pop < 1e-5) ? 1 : 2;
            break;
        }
    }

    eval_fluxes(f.data(), plus.data(), minus.data(), qf_yr.data(), qg_yr.data());
    for (int i = 0; i < na; ++i) {
        out_f[i] = f[i];
        out_qfrag[i] = qf_yr[i] / C_YEAR;
        out_qgrow[i] = qg_yr[i] / C_YEAR;
    }
    out_steps = step;
    out_rel_net = rel_net;
    out_worst_pop = worst_pop;
    out_status = status;
}

// ============================================================================
// 2. CUDA Kernels (compiled only when __CUDACC__ is defined)
// ============================================================================
#ifdef __CUDACC__

__global__ void eval_step_rates_cuda_kernel(
    int N,
    int na,
    int P,
    double Mstar,
    double mu,
    double rho_s,
    int gravity_mode,
    const double* __restrict__ a,
    const double* __restrict__ m,
    const int32_t* __restrict__ large,
    const int32_t* __restrict__ small,
    const double* __restrict__ half,
    const int32_t* __restrict__ overflow,
    const int32_t* __restrict__ g_in_idx,
    const double* __restrict__ g_in_val,
    const double* __restrict__ g_loss_j,
    const double* __restrict__ g_loss_k,
    const int32_t* __restrict__ f_corr_idx,
    const double* __restrict__ f_corr_val,
    const double* __restrict__ f_loss_j,
    const double* __restrict__ f_loss_k,
    const double* __restrict__ debris_frac,
    const double* __restrict__ R_arr,
    const double* __restrict__ z_arr,
    const double* __restrict__ rho_arr,
    const double* __restrict__ cs2_arr,
    const double* __restrict__ uc_arr,
    const double* __restrict__ vr_arr,
    const double* __restrict__ alpha_arr,
    const double* __restrict__ vfrag_arr,
    const double* __restrict__ sol,         // [N * na]
    const double* __restrict__ f_eq,        // [N * na]
    double* __restrict__ out_nu_minus,      // [N * na]
    double* __restrict__ out_lam_grow_eq,   // [N * na] (if non-null)
    double* __restrict__ out_q_fg_cur,      // [N * na]
    double* __restrict__ out_q_cg_cur       // [N * na]
) {
    // 1 CUDA block (128 threads) processes 1 spatial cell `c` at a time via grid-stride loop!
    extern __shared__ double smem[];
    // Shared memory layout (7 * na doubles -> e.g. 7 * 150 * 8 = 8.4 KB << 48 KB):
    double* s_st    = smem;
    double* s_vR    = s_st + na;
    double* s_vphi  = s_vR + na;
    double* s_vz    = s_vphi + na;
    double* s_comp  = s_vz + na;      // comp_old / m
    double* s_feqm  = s_comp + na;    // f_eq / m
    double* s_deb   = s_feqm + na;    // deb_w[na]
    double* s_num   = s_deb + na;     // nu_minus[na]
    double* s_lgeq  = s_num + na;     // lam_grow_eq[na]
    double* s_qfg   = s_lgeq + na;    // q_fg_cur[na]
    double* s_qcg   = s_qfg + na;     // q_cg_cur[na]

    const int tid = threadIdx.x;
    for (int c = blockIdx.x; c < N; c += gridDim.x) {
        const double R = R_arr[c];
        const double z = z_arr[c];
        const double rho_g = rho_arr[c];
        const double cs2 = cs2_arr[c];
        const double cs = std::sqrt(cs2);
        const double uc = uc_arr[c];
        const double vr_g = vr_arr[c];
        const double alpha = alpha_arr[c];
        const double vfrag = vfrag_arr[c];
        const double omega = std::sqrt(C_G * Mstar / (R * R * R));
        const double mfp = mu * C_MP / (rho_g * C_SIGMA_H2);
        const double denom_re = alpha * cs / omega / mfp;
        const double s_eddy = denom_re > 0.0 ? (1.0 / std::sqrt(denom_re)) : 1e30;
        const double sph_fac = (gravity_mode == 1) ? std::pow(1.0 + (z * z) / (R * R), -1.5) : 1.0;
        const double ts_pref = std::sqrt(C_PI / 8.0) * rho_s / (rho_g * cs);
        const double vf2_1p5 = 1.5 * vfrag * vfrag;

        // Compute etot across threads
        double loc_sum = 0.0;
        for (int i = tid; i < na; i += blockDim.x) loc_sum += sol[c * na + i];
        // Warp + block reduction via shared s_deb[0..blockDim.x-1] (blockDim.x == 128)
        __shared__ double red[128];
        red[tid] = loc_sum;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        const double etot = fmax(red[0], 1e-300);

        for (int i = tid; i < na; i += blockDim.x) {
            const double sti = ts_pref * a[i] * omega;
            s_st[i] = sti;
            const double denom = 1.0 + sti * sti;
            s_vR[i] = (vr_g + sti * uc) / denom;
            s_vphi[i] = omega * R + uc / (2.0 * denom);
            const double st_cap = sti < 0.5 ? sti : 0.5;
            s_vz[i] = -st_cap * omega * z * sph_fac;
            s_comp[i] = (sol[c * na + i] / etot) / m[i];
            s_feqm[i] = (out_lam_grow_eq && f_eq) ? (f_eq[c * na + i] / m[i]) : 0.0;
            s_deb[i] = 0.0;
            s_num[i] = 0.0;
            s_lgeq[i] = 0.0;
            s_qfg[i] = 0.0;
            s_qcg[i] = 0.0;
        }
        __syncthreads();

        for (int p = tid; p < P; p += blockDim.x) {
            const int j = large[p];
            const int k = small[p];
            double dv2 = alpha * cs2 * oc07_vrel2(s_st[j], s_st[k], s_eddy);
            dv2 += C_BROWN * mu * (1.0 / m[j] + 1.0 / m[k]) * cs2;
            const double dvr = s_vR[j] - s_vR[k];
            const double dvp = s_vphi[j] - s_vphi[k];
            const double dvz = s_vz[j] - s_vz[k];
            dv2 += dvr * dvr + dvp * dvp + dvz * dvz;
            const double dv = std::sqrt(dv2);
            const double x = dv2 > 0.0 ? (vf2_1p5 / dv2) : 1e30;
            const double pf = (x < 700.0) ? ((1.0 + x) * std::exp(-x)) : 0.0;
            const double pg = (x < 700.0) ? (-std::expm1(std::log1p(x) - x)) : 1.0;
            const double xsec = C_PI * (a[j] + a[k]) * (a[j] + a[k]);
            const double K_base = half[p] * xsec * dv;
            const double Kc = overflow[p] ? 0.0 : (K_base * pg);
            const double Kf = K_base * pf;

            // 1) Loss rates nu_minus (and optional unit Kramers-Moyal growth rate u_grow_unit on current comp):
            const double loss_tot_j = (Kc * g_loss_j[p] + Kf * f_loss_j[p]) / m[j];
            atomicAdd(&s_num[j], rho_g * etot * loss_tot_j * s_comp[k]);
            if (out_lam_grow_eq && Kc > 0.0) {
                atomicAdd(&s_lgeq[j], Kc * log1p(m[k] / m[j]) * s_comp[k]);
            }
            if (k != j) {
                const double loss_tot_k = (Kc * g_loss_k[p] + Kf * f_loss_k[p]) / m[k];
                atomicAdd(&s_num[k], rho_g * etot * loss_tot_k * s_comp[j]);
            }

            // 2) Unit-density composition gains q_fg_cur & q_cg_cur:
            const double pair_c = s_comp[j] * s_comp[k];
            if (pair_c > 0.0) {
                const double cgp = Kc * pair_c;
                const double cfp = Kf * pair_c;
                if (cgp > 0.0) {
                    for (int t = 0; t < 2; ++t) {
                        int b = g_in_idx[2 * p + t];
                        if (b >= 0) atomicAdd(&s_qcg[b], cgp * g_in_val[2 * p + t]);
                    }
                }
                if (cfp > 0.0) {
                    atomicAdd(&s_deb[k], cfp * (2.0 * m[k]));
                    for (int t = 0; t < 3; ++t) {
                        int b = f_corr_idx[3 * p + t];
                        if (b >= 0) atomicAdd(&s_qfg[b], cfp * f_corr_val[3 * p + t]);
                    }
                }
            }
        }
        __syncthreads();

        for (int i = tid; i < na; i += blockDim.x) {
            double acc = 0.0;
            for (int k = i; k < na; ++k) {
                acc += debris_frac[k * na + i] * s_deb[k];
            }
            out_nu_minus[c * na + i] = s_num[i];
            if (out_lam_grow_eq) out_lam_grow_eq[c * na + i] = s_lgeq[i];
            out_q_fg_cur[c * na + i] = s_qfg[i] + acc;
            out_q_cg_cur[c * na + i] = s_qcg[i];
        }
        __syncthreads();
    }
}

#endif  // __CUDACC__

// ============================================================================
// 3. Fused OpenMP Step-2 Collision Rates & Sparse-Pair Gain Kernel (CPU)
// ============================================================================
static void eval_step_rates_omp_impl(
    int N,
    int na,
    int P,
    double Mstar,
    double mu,
    double rho_s,
    int gravity_mode,
    const double* a,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const double* half,
    const int32_t* overflow,
    const int32_t* g_in_idx,
    const double* g_in_val,
    const double* g_loss_j,
    const double* g_loss_k,
    const int32_t* f_corr_idx,
    const double* f_corr_val,
    const double* f_loss_j,
    const double* f_loss_k,
    const double* debris_frac,
    const double* R_arr,
    const double* z_arr,
    const double* rho_arr,
    const double* cs2_arr,
    const double* uc_arr,
    const double* vr_arr,
    const double* alpha_arr,
    const double* vfrag_arr,
    const double* sol,
    const double* f_eq,
    double* out_nu_minus,
    double* out_lam_grow_eq,
    double* out_q_fg_cur,
    double* out_q_cg_cur
) {
    #pragma omp parallel
    {
        std::vector<double> st(na), vR(na), vphi(na), vz(na);
        std::vector<double> comp_m(na), feq_m(na), deb_w(na);
        std::vector<double> num(na), lgeq(na), qfg(na), qcg(na);

        #pragma omp for schedule(static)
        for (int c = 0; c < N; ++c) {
            const double R = R_arr[c];
            const double z = z_arr[c];
            const double rho_g = rho_arr[c];
            const double cs2 = cs2_arr[c];
            const double cs = std::sqrt(cs2);
            const double uc = uc_arr[c];
            const double vr_g = vr_arr[c];
            const double alpha = alpha_arr[c];
            const double vfrag = vfrag_arr[c];

            const double omega = std::sqrt(C_G * Mstar / (R * R * R));
            const double mfp = mu * C_MP / (rho_g * C_SIGMA_H2);
            const double denom_re = alpha * cs / omega / mfp;
            const double s_eddy = denom_re > 0.0 ? (1.0 / std::sqrt(denom_re)) : 1e30;
            const double sph_fac = (gravity_mode == 1) ? std::pow(1.0 + (z * z) / (R * R), -1.5) : 1.0;
            const double ts_pref = std::sqrt(C_PI / 8.0) * rho_s / (rho_g * cs);
            const double vf2_1p5 = 1.5 * vfrag * vfrag;

            double etot = 0.0;
            for (int i = 0; i < na; ++i) etot += sol[c * na + i];
            etot = std::max(etot, 1e-300);

            for (int i = 0; i < na; ++i) {
                st[i] = ts_pref * a[i] * omega;
                const double denom = 1.0 + st[i] * st[i];
                vR[i] = (vr_g + st[i] * uc) / denom;
                vphi[i] = omega * R + uc / (2.0 * denom);
                const double st_cap = st[i] < 0.5 ? st[i] : 0.5;
                vz[i] = -st_cap * omega * z * sph_fac;
                comp_m[i] = (sol[c * na + i] / etot) / m[i];
                if (out_lam_grow_eq && f_eq) feq_m[i] = f_eq[c * na + i] / m[i];
                deb_w[i] = 0.0;
                num[i] = 0.0;
                lgeq[i] = 0.0;
                qfg[i] = 0.0;
                qcg[i] = 0.0;
            }

            for (int p = 0; p < P; ++p) {
                const int j = large[p];
                const int k = small[p];
                double dv2 = alpha * cs2 * oc07_vrel2(st[j], st[k], s_eddy);
                dv2 += C_BROWN * mu * (1.0 / m[j] + 1.0 / m[k]) * cs2;
                const double dvr = vR[j] - vR[k];
                const double dvp = vphi[j] - vphi[k];
                const double dvz = vz[j] - vz[k];
                dv2 += dvr * dvr + dvp * dvp + dvz * dvz;
                const double dv = std::sqrt(dv2);
                const double x = dv2 > 0.0 ? (vf2_1p5 / dv2) : 1e30;
                const double pf = (x < 700.0) ? ((1.0 + x) * std::exp(-x)) : 0.0;
                const double pg = (x < 700.0) ? (-std::expm1(std::log1p(x) - x)) : 1.0;
                const double xsec = C_PI * (a[j] + a[k]) * (a[j] + a[k]);
                const double K_base = half[p] * xsec * dv;
                const double Kc = overflow[p] ? 0.0 : (K_base * pg);
                const double Kf = K_base * pf;

                const double loss_tot_j = (Kc * g_loss_j[p] + Kf * f_loss_j[p]) / m[j];
                num[j] += rho_g * etot * loss_tot_j * comp_m[k];
                if (out_lam_grow_eq && Kc > 0.0) {
                    lgeq[j] += Kc * std::log1p(m[k] / m[j]) * comp_m[k];
                }
                if (k != j) {
                    const double loss_tot_k = (Kc * g_loss_k[p] + Kf * f_loss_k[p]) / m[k];
                    num[k] += rho_g * etot * loss_tot_k * comp_m[j];
                }

                const double pair_c = comp_m[j] * comp_m[k];
                if (pair_c > 0.0) {
                    const double cgp = Kc * pair_c;
                    const double cfp = Kf * pair_c;
                    if (cgp > 0.0) {
                        for (int t = 0; t < 2; ++t) {
                            int b = g_in_idx[2 * p + t];
                            if (b >= 0) qcg[b] += cgp * g_in_val[2 * p + t];
                        }
                    }
                    if (cfp > 0.0) {
                        deb_w[k] += cfp * (2.0 * m[k]);
                        for (int t = 0; t < 3; ++t) {
                            int b = f_corr_idx[3 * p + t];
                            if (b >= 0) qfg[b] += cfp * f_corr_val[3 * p + t];
                        }
                    }
                }
            }

            for (int i = 0; i < na; ++i) {
                double acc = 0.0;
                for (int k = i; k < na; ++k) {
                    acc += debris_frac[k * na + i] * deb_w[k];
                }
                out_nu_minus[c * na + i] = num[i];
                if (out_lam_grow_eq) out_lam_grow_eq[c * na + i] = lgeq[i];
                out_q_fg_cur[c * na + i] = qfg[i] + acc;
                out_q_cg_cur[c * na + i] = qcg[i];
            }
        }
    }
}

static void thomas_solve_segment(
    int i0,
    int i1,
    const double* dl,
    const double* dd,
    const double* du,
    const double* rhs,
    double* out,
    double* c_prime
) {
    const int len = i1 - i0;
    if (len <= 0) return;
    if (len == 1) {
        out[i0] = rhs[i0] / dd[i0];
        return;
    }
    c_prime[i0] = du[i0] / dd[i0];
    out[i0] = rhs[i0] / dd[i0];
    for (int p = i0 + 1; p < i1; ++p) {
        const double denom = dd[p] - dl[p] * c_prime[p - 1];
        c_prime[p] = (p < i1 - 1) ? (du[p] / denom) : 0.0;
        out[p] = (rhs[p] - dl[p] * out[p - 1]) / denom;
    }
    for (int p = i1 - 2; p >= i0; --p) {
        out[p] -= c_prime[p] * out[p + 1];
    }
}

static void line_sgs_precond(
    int n_seg,
    const int32_t* seg_ptr,
    const int32_t* lr_idx,
    const int32_t* ur_idx,
    const double* dd,
    const double* lz,
    const double* uz,
    const double* lr,
    const double* ur,
    const double* r,
    double* out_z,
    double* w_buf,
    double* u_buf,
    double* c_prime
) {
    for (int s = 0; s < n_seg; ++s) {
        const int i0 = seg_ptr[s], i1 = seg_ptr[s + 1];
        for (int p = i0; p < i1; ++p) {
            const int il = lr_idx[p];
            w_buf[p] = r[p] - ((il >= 0 && il < i0) ? (lr[p] * u_buf[il]) : 0.0);
        }
        thomas_solve_segment(i0, i1, lz, dd, uz, w_buf, u_buf, c_prime);
    }
    for (int s = n_seg - 1; s >= 0; --s) {
        const int i0 = seg_ptr[s], i1 = seg_ptr[s + 1];
        for (int p = i0; p < i1; ++p) {
            const int iu = ur_idx[p];
            w_buf[p] -= ((iu >= i1) ? (ur[p] * out_z[iu]) : 0.0);
        }
        thomas_solve_segment(i0, i1, lz, dd, uz, w_buf, out_z, c_prime);
    }
}

static void spmv_5pt(
    int N,
    const int32_t* lr_idx,
    const int32_t* ur_idx,
    const double* dd,
    const double* lz,
    const double* uz,
    const double* lr,
    const double* ur,
    const double* x,
    double* y
) {
    for (int p = 0; p < N; ++p) {
        double v = dd[p] * x[p];
        if (p > 0 && lz[p] != 0.0) v += lz[p] * x[p - 1];
        if (p + 1 < N && uz[p] != 0.0) v += uz[p] * x[p + 1];
        const int il = lr_idx[p];
        if (il >= 0) v += lr[p] * x[il];
        const int iu = ur_idx[p];
        if (iu >= 0) v += ur[p] * x[iu];
        y[p] = v;
    }
}

extern "C" {

int dustrelax_has_cuda() {
#ifdef __CUDACC__
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0) return 1;
#endif
    return 0;
}

int dustrelax_solve_targets(
    int N,
    int na,
    int P,
    double Mstar,
    double mu,
    double rho_s,
    int gravity_mode,
    int use_gpu,
    int num_threads,
    const double* a,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const double* half,
    const int32_t* overflow,
    const int32_t* g_in_idx,
    const double* g_in_val,
    const double* g_loss_j,
    const double* g_loss_k,
    const int32_t* f_corr_idx,
    const double* f_corr_val,
    const double* f_loss_j,
    const double* f_loss_k,
    const double* debris_frac,
    const double* R_arr,
    const double* z_arr,
    const double* rho_arr,
    const double* cs2_arr,
    const double* uc_arr,
    const double* vr_arr,
    const double* alpha_arr,
    const double* vfrag_arr,
    double* out_f,
    double* out_qfrag,
    double* out_qgrow,
    int32_t* out_steps,
    double* out_rel_net,
    double* out_worst_pop,
    int32_t* out_status
) {
    (void)use_gpu;  // Target solve runs in ~0.3-1.5s on OpenMP CPU across any dynamic `na`!
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        std::vector<double> st(na), vR(na), vphi(na), vz(na), cg(P), cf(P);
        std::vector<double> J(na * na), deb_J(na * na), aug(na * (na + 1));
        #pragma omp for schedule(dynamic, 16)
        for (int c = 0; c < N; ++c) {
            solve_one_target_cell_host(
                c, na, P, Mstar, mu, rho_s, gravity_mode,
                a, m, large, small, half, overflow,
                g_in_idx, g_in_val, g_loss_j, g_loss_k,
                f_corr_idx, f_corr_val, f_loss_j, f_loss_k, debris_frac,
                R_arr, z_arr, rho_arr, cs2_arr, uc_arr, vr_arr, alpha_arr, vfrag_arr,
                out_f + c * na, out_qfrag + c * na, out_qgrow + c * na,
                out_steps[c], out_rel_net[c], out_worst_pop[c], out_status[c],
                st, vR, vphi, vz, cg, cf, J, deb_J, aug
            );
        }
    }
    return 0;
}

int dustrelax_eval_step_rates(
    int N,
    int na,
    int P,
    double Mstar,
    double mu,
    double rho_s,
    int gravity_mode,
    int use_gpu,
    int num_threads,
    const double* a,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const double* half,
    const int32_t* overflow,
    const int32_t* g_in_idx,
    const double* g_in_val,
    const double* g_loss_j,
    const double* g_loss_k,
    const int32_t* f_corr_idx,
    const double* f_corr_val,
    const double* f_loss_j,
    const double* f_loss_k,
    const double* debris_frac,
    const double* R_arr,
    const double* z_arr,
    const double* rho_arr,
    const double* cs2_arr,
    const double* uc_arr,
    const double* vr_arr,
    const double* alpha_arr,
    const double* vfrag_arr,
    const double* sol,
    const double* f_eq,
    double* out_nu_minus,
    double* out_lam_grow_eq,
    double* out_q_fg_cur,
    double* out_q_cg_cur
) {
#ifdef __CUDACC__
    if (use_gpu && dustrelax_has_cuda()) {
        // Persistent / simple device execution for large grids
        auto alloc_copy = [](const void* src, size_t bytes) -> void* {
            if (!src || bytes == 0) return nullptr;
            void* ptr = nullptr;
            if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
            cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice);
            return ptr;
        };
        double* d_a    = (double*)alloc_copy(a, na * sizeof(double));
        double* d_m    = (double*)alloc_copy(m, na * sizeof(double));
        int32_t* d_lg  = (int32_t*)alloc_copy(large, P * sizeof(int32_t));
        int32_t* d_sm  = (int32_t*)alloc_copy(small, P * sizeof(int32_t));
        double* d_hf   = (double*)alloc_copy(half, P * sizeof(double));
        int32_t* d_ov  = (int32_t*)alloc_copy(overflow, P * sizeof(int32_t));
        int32_t* d_gi  = (int32_t*)alloc_copy(g_in_idx, 2 * P * sizeof(int32_t));
        double* d_gv   = (double*)alloc_copy(g_in_val, 2 * P * sizeof(double));
        double* d_glj  = (double*)alloc_copy(g_loss_j, P * sizeof(double));
        double* d_glk  = (double*)alloc_copy(g_loss_k, P * sizeof(double));
        int32_t* d_fi  = (int32_t*)alloc_copy(f_corr_idx, 3 * P * sizeof(int32_t));
        double* d_fv   = (double*)alloc_copy(f_corr_val, 3 * P * sizeof(double));
        double* d_flj  = (double*)alloc_copy(f_loss_j, P * sizeof(double));
        double* d_flk  = (double*)alloc_copy(f_loss_k, P * sizeof(double));
        double* d_deb  = (double*)alloc_copy(debris_frac, na * na * sizeof(double));
        double* d_R    = (double*)alloc_copy(R_arr, N * sizeof(double));
        double* d_z    = (double*)alloc_copy(z_arr, N * sizeof(double));
        double* d_rho  = (double*)alloc_copy(rho_arr, N * sizeof(double));
        double* d_cs2  = (double*)alloc_copy(cs2_arr, N * sizeof(double));
        double* d_uc   = (double*)alloc_copy(uc_arr, N * sizeof(double));
        double* d_vr   = (double*)alloc_copy(vr_arr, N * sizeof(double));
        double* d_alp  = (double*)alloc_copy(alpha_arr, N * sizeof(double));
        double* d_vf   = (double*)alloc_copy(vfrag_arr, N * sizeof(double));
        double* d_sol  = (double*)alloc_copy(sol, (size_t)N * na * sizeof(double));
        double* d_feq  = (out_lam_grow_eq && f_eq) ? (double*)alloc_copy(f_eq, (size_t)N * na * sizeof(double)) : nullptr;

        double *d_num = nullptr, *d_lgeq = nullptr, *d_qfg = nullptr, *d_qcg = nullptr;
        const size_t out_bytes = (size_t)N * na * sizeof(double);
        cudaMalloc(&d_num, out_bytes);
        if (out_lam_grow_eq) cudaMalloc(&d_lgeq, out_bytes);
        cudaMalloc(&d_qfg, out_bytes);
        cudaMalloc(&d_qcg, out_bytes);

        const int blocks = std::min(N, 2048);
        const size_t smem_bytes = (size_t)11 * na * sizeof(double);
        eval_step_rates_cuda_kernel<<<blocks, 128, smem_bytes>>>(
            N, na, P, Mstar, mu, rho_s, gravity_mode,
            d_a, d_m, d_lg, d_sm, d_hf, d_ov, d_gi, d_gv, d_glj, d_glk,
            d_fi, d_fv, d_flj, d_flk, d_deb,
            d_R, d_z, d_rho, d_cs2, d_uc, d_vr, d_alp, d_vf,
            d_sol, d_feq, d_num, d_lgeq, d_qfg, d_qcg
        );
        cudaError_t err = cudaDeviceSynchronize();
        if (err == cudaSuccess) {
            cudaMemcpy(out_nu_minus, d_num, out_bytes, cudaMemcpyDeviceToHost);
            if (out_lam_grow_eq) cudaMemcpy(out_lam_grow_eq, d_lgeq, out_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_q_fg_cur, d_qfg, out_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_q_cg_cur, d_qcg, out_bytes, cudaMemcpyDeviceToHost);
        }
        for (void* ptr : {(void*)d_a, (void*)d_m, (void*)d_lg, (void*)d_sm, (void*)d_hf, (void*)d_ov,
                          (void*)d_gi, (void*)d_gv, (void*)d_glj, (void*)d_glk, (void*)d_fi, (void*)d_fv,
                          (void*)d_flj, (void*)d_flk, (void*)d_deb, (void*)d_R, (void*)d_z, (void*)d_rho,
                          (void*)d_cs2, (void*)d_uc, (void*)d_vr, (void*)d_alp, (void*)d_vf, (void*)d_sol,
                          (void*)d_feq, (void*)d_num, (void*)d_lgeq, (void*)d_qfg, (void*)d_qcg}) {
            if (ptr) cudaFree(ptr);
        }
        if (err == cudaSuccess) return 0;
    }
#else
    (void)use_gpu;
#endif
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    eval_step_rates_omp_impl(
        N, na, P, Mstar, mu, rho_s, gravity_mode,
        a, m, large, small, half, overflow,
        g_in_idx, g_in_val, g_loss_j, g_loss_k,
        f_corr_idx, f_corr_val, f_loss_j, f_loss_k, debris_frac,
        R_arr, z_arr, rho_arr, cs2_arr, uc_arr, vr_arr, alpha_arr, vfrag_arr,
        sol, f_eq, out_nu_minus, out_lam_grow_eq, out_q_fg_cur, out_q_cg_cur
    );
    return 0;
}

int dustrelax_solve_transport_bicgstab(
    int na,
    int N,
    int n_seg,
    int max_iter,
    double rel_tol,
    int num_threads,
    const int32_t* seg_ptr,       // [n_seg + 1]
    const int32_t* lr_idx,        // [N] (-1 if none)
    const int32_t* ur_idx,        // [N] (-1 if none)
    const double* D_base,         // [na * N]
    const double* L_Z,            // [na * N]
    const double* U_Z,            // [na * N]
    const double* L_R,            // [na * N]
    const double* U_R,            // [na * N]
    const double* diag_add,       // [na * N]
    const double* rhs_all,        // [na * N]
    double* x_all,
    int32_t* out_converged        // [na] (1 if exact residual <= rel_tol, else 0)
) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        std::vector<double> dd(N), r(N), rhat(N), p_vec(N), v(N), y(N), s_vec(N), z_vec(N), t_vec(N), cp(N), w_buf(N), u_buf(N);
        auto dot = [N](const double* u, const double* w) -> double {
            double acc = 0.0;
            for (int i = 0; i < N; ++i) acc += u[i] * w[i];
            return acc;
        };

        #pragma omp for schedule(dynamic, 1)
        for (int k = 0; k < na; ++k) {
            const size_t off = (size_t)k * N;
            const double* db = D_base + off;
            const double* lz = L_Z + off;
            const double* uz = U_Z + off;
            const double* lr = L_R + off;
            const double* ur = U_R + off;
            const double* da = diag_add + off;
            const double* b  = rhs_all + off;
            double* x = x_all + off;

            double b_norm2 = 0.0;
            for (int i = 0; i < N; ++i) {
                dd[i] = db[i] + da[i];
                b_norm2 += b[i] * b[i];
            }
            const double b_norm = std::sqrt(b_norm2);
            if (b_norm <= 1e-300) {
                std::fill(x, x + N, 0.0);
                out_converged[k] = 1;
                continue;
            }

            spmv_5pt(N, lr_idx, ur_idx, dd.data(), lz, uz, lr, ur, x, v.data());
            double r_norm2 = 0.0;
            for (int i = 0; i < N; ++i) {
                r[i] = b[i] - v[i];
                rhat[i] = r[i];
                p_vec[i] = 0.0;
                v[i] = 0.0;
                r_norm2 += r[i] * r[i];
            }
            if (std::sqrt(r_norm2) <= rel_tol * b_norm) {
                out_converged[k] = 1;
                continue;
            }

            double rho_old = 1.0, alpha = 1.0, omega = 1.0;
            bool ok = false;

            for (int it = 0; it < max_iter; ++it) {
                const double rho_new = dot(rhat.data(), r.data());
                if (std::abs(rho_new) <= 1e-300 || !std::isfinite(rho_new)) break;
                const double beta = (it == 0) ? 0.0 : (rho_new / rho_old) * (alpha / omega);
                for (int i = 0; i < N; ++i) {
                    p_vec[i] = r[i] + beta * (p_vec[i] - omega * v[i]);
                }
                line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd.data(), lz, uz, lr, ur, p_vec.data(), y.data(), w_buf.data(), u_buf.data(), cp.data());
                spmv_5pt(N, lr_idx, ur_idx, dd.data(), lz, uz, lr, ur, y.data(), v.data());
                const double rhat_v = dot(rhat.data(), v.data());
                if (std::abs(rhat_v) <= 1e-300 || !std::isfinite(rhat_v)) break;
                alpha = rho_new / rhat_v;
                double s_norm2 = 0.0;
                for (int i = 0; i < N; ++i) {
                    s_vec[i] = r[i] - alpha * v[i];
                    s_norm2 += s_vec[i] * s_vec[i];
                }
                if (std::sqrt(s_norm2) <= 0.5 * rel_tol * b_norm) {
                    for (int i = 0; i < N; ++i) x[i] += alpha * y[i];
                    ok = true;
                    break;
                }
                line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd.data(), lz, uz, lr, ur, s_vec.data(), z_vec.data(), w_buf.data(), u_buf.data(), cp.data());
                spmv_5pt(N, lr_idx, ur_idx, dd.data(), lz, uz, lr, ur, z_vec.data(), t_vec.data());
                const double tt = dot(t_vec.data(), t_vec.data());
                if (tt <= 1e-300 || !std::isfinite(tt)) break;
                omega = dot(t_vec.data(), s_vec.data()) / tt;
                if (std::abs(omega) <= 1e-300 || !std::isfinite(omega)) break;
                double rn2 = 0.0;
                for (int i = 0; i < N; ++i) {
                    x[i] += alpha * y[i] + omega * z_vec[i];
                    r[i] = s_vec[i] - omega * t_vec[i];
                    rn2 += r[i] * r[i];
                }
                if (std::sqrt(rn2) <= 0.5 * rel_tol * b_norm) {
                    ok = true;
                    break;
                }
                rho_old = rho_new;
            }

            if (ok) {
                spmv_5pt(N, lr_idx, ur_idx, dd.data(), lz, uz, lr, ur, x, v.data());
                double true_r2 = 0.0;
                bool finite = true;
                for (int i = 0; i < N; ++i) {
                    if (!std::isfinite(x[i])) { finite = false; break; }
                    double diff = b[i] - v[i];
                    true_r2 += diff * diff;
                }
                out_converged[k] = (finite && std::sqrt(true_r2) <= rel_tol * b_norm) ? 1 : 0;
            } else {
                out_converged[k] = 0;
            }
        }
    }
    return 0;
}

int dustrelax_precompute_pairs(
    int N,
    int na,
    int P,
    double Mstar,
    double mu,
    double rho_s,
    int gravity_mode,
    int num_threads,
    const double* a,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const double* half,
    const int32_t* overflow,
    const double* R_arr,
    const double* z_arr,
    const double* rho_arr,
    const double* cs2_arr,
    const double* uc_arr,
    const double* vr_arr,
    const double* alpha_arr,
    const double* vfrag_arr,
    double* out_Kc64,             // [N * P]
    double* out_Kf64              // [N * P]
) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        std::vector<double> st(na), vR(na), vphi(na), vz(na);
        #pragma omp for schedule(static)
        for (int c = 0; c < N; ++c) {
            const double R = R_arr[c];
            const double z = z_arr[c];
            const double rho_g = rho_arr[c];
            const double cs2 = cs2_arr[c];
            const double cs = std::sqrt(cs2);
            const double uc = uc_arr[c];
            const double vr_g = vr_arr[c];
            const double alpha = alpha_arr[c];
            const double vfrag = vfrag_arr[c];
            const double omega = std::sqrt(C_G * Mstar / (R * R * R));
            const double mfp = mu * C_MP / (rho_g * C_SIGMA_H2);
            const double denom_re = alpha * cs / omega / mfp;
            const double s_eddy = denom_re > 0.0 ? (1.0 / std::sqrt(denom_re)) : 1e30;
            const double sph_fac = (gravity_mode == 1) ? std::pow(1.0 + (z * z) / (R * R), -1.5) : 1.0;
            const double ts_pref = std::sqrt(C_PI / 8.0) * rho_s / (rho_g * cs);
            const double vf2_1p5 = 1.5 * vfrag * vfrag;

            for (int i = 0; i < na; ++i) {
                st[i] = ts_pref * a[i] * omega;
                const double denom = 1.0 + st[i] * st[i];
                vR[i] = (vr_g + st[i] * uc) / denom;
                vphi[i] = omega * R + uc / (2.0 * denom);
                const double st_cap = st[i] < 0.5 ? st[i] : 0.5;
                vz[i] = -st_cap * omega * z * sph_fac;
            }
            const size_t base = (size_t)c * P;
            for (int p = 0; p < P; ++p) {
                const int j = large[p];
                const int k = small[p];
                double dv2 = alpha * cs2 * oc07_vrel2(st[j], st[k], s_eddy);
                dv2 += C_BROWN * mu * (1.0 / m[j] + 1.0 / m[k]) * cs2;
                const double dvr = vR[j] - vR[k];
                const double dvp = vphi[j] - vphi[k];
                const double dvz = vz[j] - vz[k];
                dv2 += dvr * dvr + dvp * dvp + dvz * dvz;
                const double dv = std::sqrt(dv2);
                const double x = dv2 > 0.0 ? (vf2_1p5 / dv2) : 1e30;
                const double pf = (x < 700.0) ? ((1.0 + x) * std::exp(-x)) : 0.0;
                const double pg = (x < 700.0) ? (-std::expm1(std::log1p(x) - x)) : 1.0;
                const double xsec = C_PI * (a[j] + a[k]) * (a[j] + a[k]);
                const double K_base = half[p] * xsec * dv;
                out_Kc64[base + p] = overflow[p] ? 0.0 : (K_base * pg);
                out_Kf64[base + p] = K_base * pf;
            }
        }
    }
    return 0;
}

int dustrelax_eval_cached_rates(
    int N,
    int na,
    int P,
    int num_threads,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const int32_t* g_in_idx,
    const double* g_in_val,
    const double* g_loss_j,
    const double* g_loss_k,
    const int32_t* f_corr_idx,
    const double* f_corr_val,
    const double* f_loss_j,
    const double* f_loss_k,
    const double* debris_frac,
    const double* rho_arr,
    const double* Kc64,
    const double* Kf64,
    const double* sol,
    double* out_nu_minus,
    double* out_u_grow_unit,
    double* out_q_fg_cur,
    double* out_q_cg_cur
) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    std::vector<double> km_ln(P, 0.0);
    for (int p = 0; p < P; ++p) km_ln[p] = std::log1p(m[small[p]] / m[large[p]]);

    #pragma omp parallel
    {
        std::vector<double> comp_m(na), deb_w(na), num(na), ug(na), qfg(na), qcg(na);
        #pragma omp for schedule(static)
        for (int c = 0; c < N; ++c) {
            const double rho_g = rho_arr[c];
            double etot = 0.0;
            for (int i = 0; i < na; ++i) etot += sol[c * na + i];
            etot = std::max(etot, 1e-300);
            for (int i = 0; i < na; ++i) {
                comp_m[i] = (sol[c * na + i] / etot) / m[i];
                deb_w[i] = 0.0;
                num[i] = 0.0;
                ug[i] = 0.0;
                qfg[i] = 0.0;
                qcg[i] = 0.0;
            }
            const double* kc_row = Kc64 + (size_t)c * P;
            const double* kf_row = Kf64 + (size_t)c * P;
            for (int p = 0; p < P; ++p) {
                const int j = large[p];
                const int k = small[p];
                const double Kc = kc_row[p];
                const double Kf = kf_row[p];

                if (Kc > 0.0) ug[j] += Kc * km_ln[p] * comp_m[k];
                const double loss_tot_j = (Kc * g_loss_j[p] + Kf * f_loss_j[p]) / m[j];
                num[j] += rho_g * etot * loss_tot_j * comp_m[k];
                if (k != j) {
                    const double loss_tot_k = (Kc * g_loss_k[p] + Kf * f_loss_k[p]) / m[k];
                    num[k] += rho_g * etot * loss_tot_k * comp_m[j];
                }
                const double pair_c = comp_m[j] * comp_m[k];
                if (pair_c > 0.0) {
                    const double cgp = Kc * pair_c;
                    const double cfp = Kf * pair_c;
                    if (cgp > 0.0) {
                        int b0 = g_in_idx[2 * p];
                        int b1 = g_in_idx[2 * p + 1];
                        if (b0 >= 0) qcg[b0] += cgp * g_in_val[2 * p];
                        if (b1 >= 0) qcg[b1] += cgp * g_in_val[2 * p + 1];
                    }
                    if (cfp > 0.0) {
                        deb_w[k] += cfp * (2.0 * m[k]);
                        int f0 = f_corr_idx[3 * p];
                        int f1 = f_corr_idx[3 * p + 1];
                        int f2 = f_corr_idx[3 * p + 2];
                        if (f0 >= 0) qfg[f0] += cfp * f_corr_val[3 * p];
                        if (f1 >= 0) qfg[f1] += cfp * f_corr_val[3 * p + 1];
                        if (f2 >= 0) qfg[f2] += cfp * f_corr_val[3 * p + 2];
                    }
                }
            }
            for (int i = 0; i < na; ++i) {
                double acc = 0.0;
                for (int k = i; k < na; ++k) acc += debris_frac[k * na + i] * deb_w[k];
                out_nu_minus[c * na + i] = num[i];
                out_u_grow_unit[c * na + i] = ug[i];
                out_q_fg_cur[c * na + i] = qfg[i] + acc;
                out_q_cg_cur[c * na + i] = qcg[i];
            }
        }
    }
    return 0;
}

static bool solve_bin_row_scaled_sgs_bicgstab(
    int N,
    int n_seg,
    int max_iter,
    double comp_rel_tol,
    const int32_t* seg_ptr,
    const int32_t* lr_idx,
    const int32_t* ur_idx,
    const double* db,
    const double* lz,
    const double* uz,
    const double* lr,
    const double* ur,
    const double* da,
    const double* b_raw,
    double* x,
    double* dd_unit,
    double* lz_s,
    double* uz_s,
    double* lr_s,
    double* ur_s,
    double* b_s,
    double* r,
    double* rhat,
    double* p_vec,
    double* v,
    double* y,
    double* s_vec,
    double* z_vec,
    double* t_vec,
    double* cp,
    double* w_buf,
    double* u_buf
) {
    double max_b = 0.0;
    for (int i = 0; i < N; ++i) {
        const double d_i = db[i] + da[i];
        const double inv_d = 1.0 / d_i;
        dd_unit[i] = 1.0;
        lz_s[i] = lz[i] * inv_d;
        uz_s[i] = uz[i] * inv_d;
        lr_s[i] = lr[i] * inv_d;
        ur_s[i] = ur[i] * inv_d;
        b_s[i]  = b_raw[i] * inv_d;
        if (std::abs(b_s[i]) > max_b) max_b = std::abs(b_s[i]);
    }
    if (max_b <= 1e-300) {
        std::fill(x, x + N, 0.0);
        return true;
    }

    const double floor_scale = 1e-14 * max_b + 1e-300;

    auto comp_err = [&](const double* xv, double* res_out) -> double {
        spmv_5pt(N, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, xv, v);
        double emax = 0.0;
        for (int i = 0; i < N; ++i) {
            const double ri = b_s[i] - v[i];
            if (res_out) res_out[i] = ri;
            const double scale = std::abs(b_s[i]) + std::abs(xv[i]) + floor_scale;
            const double ei = std::abs(ri) / scale;
            if (ei > emax) emax = ei;
        }
        return emax;
    };

    auto polish_and_return = [&]() -> bool {
        for (int sw = 0; sw < 2; ++sw) {
            comp_err(x, r);
            line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, r, y, w_buf, u_buf, cp);
            for (int i = 0; i < N; ++i) x[i] += y[i];
        }
        return true;
    };

    for (int sw = 0; sw < 2; ++sw) {
        double e_cur = comp_err(x, r);
        if (e_cur <= comp_rel_tol) return polish_and_return();
        line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, r, y, w_buf, u_buf, cp);
        for (int i = 0; i < N; ++i) x[i] += y[i];
    }

    double e0 = comp_err(x, r);
    if (e0 <= comp_rel_tol) return polish_and_return();

    auto dot = [N](const double* u, const double* w) -> double {
        double acc = 0.0;
        for (int i = 0; i < N; ++i) acc += u[i] * w[i];
        return acc;
    };

    for (int i = 0; i < N; ++i) {
        rhat[i] = r[i];
        p_vec[i] = 0.0;
        v[i] = 0.0;
    }
    double rho_old = 1.0, alpha = 1.0, omega = 1.0;

    for (int it = 0; it < max_iter; ++it) {
        const double rho_new = dot(rhat, r);
        if (std::abs(rho_new) <= 1e-300 || !std::isfinite(rho_new)) break;
        const double beta = (it == 0) ? 0.0 : (rho_new / rho_old) * (alpha / omega);
        for (int i = 0; i < N; ++i) p_vec[i] = r[i] + beta * (p_vec[i] - omega * v[i]);

        line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, p_vec, y, w_buf, u_buf, cp);
        spmv_5pt(N, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, y, v);
        const double rhat_v = dot(rhat, v);
        if (std::abs(rhat_v) <= 1e-300 || !std::isfinite(rhat_v)) break;
        alpha = rho_new / rhat_v;

        double s_emax = 0.0;
        for (int i = 0; i < N; ++i) {
            s_vec[i] = r[i] - alpha * v[i];
            const double x_cand = x[i] + alpha * y[i];
            const double ei = std::abs(s_vec[i]) / (std::abs(b_s[i]) + std::abs(x_cand) + floor_scale);
            if (ei > s_emax) s_emax = ei;
        }
        if (s_emax <= 0.8 * comp_rel_tol) {
            for (int i = 0; i < N; ++i) x[i] += alpha * y[i];
            if (comp_err(x, nullptr) <= comp_rel_tol) return polish_and_return();
        }

        line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, s_vec, z_vec, w_buf, u_buf, cp);
        spmv_5pt(N, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, z_vec, t_vec);
        const double tt = dot(t_vec, t_vec);
        if (tt <= 1e-300 || !std::isfinite(tt)) break;
        omega = dot(t_vec, s_vec) / tt;
        if (std::abs(omega) <= 1e-300 || !std::isfinite(omega)) break;

        double r_emax = 0.0;
        for (int i = 0; i < N; ++i) {
            x[i] += alpha * y[i] + omega * z_vec[i];
            r[i] = s_vec[i] - omega * t_vec[i];
            const double ei = std::abs(r[i]) / (std::abs(b_s[i]) + std::abs(x[i]) + floor_scale);
            if (ei > r_emax) r_emax = ei;
        }
        if (r_emax <= 0.8 * comp_rel_tol) {
            if (comp_err(x, r) <= comp_rel_tol) return polish_and_return();
        }
        rho_old = rho_new;
    }

    double ef = comp_err(x, r);
    if (ef <= comp_rel_tol) return polish_and_return();
    for (int sw = 0; sw < 6; ++sw) {
        line_sgs_precond(n_seg, seg_ptr, lr_idx, ur_idx, dd_unit, lz_s, uz_s, lr_s, ur_s, r, y, w_buf, u_buf, cp);
        for (int i = 0; i < N; ++i) x[i] += y[i];
        ef = comp_err(x, r);
        if (ef <= comp_rel_tol) return true;
    }
    bool all_fin = true;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(x[i])) { all_fin = false; break; }
    }
    return all_fin && (ef <= std::max(10.0 * comp_rel_tol, 1e-6));
}

static bool solve_macro_total_dust_5pt(
    int N,
    int n_seg,
    double macro_tol,
    const int32_t* seg_ptr,
    const int32_t* lr_idx,
    const int32_t* ur_idx,
    const double* D_bar,
    const double* LZ_bar,
    const double* UZ_bar,
    const double* LR_bar,
    const double* UR_bar,
    const double* diag_add_m,
    const double* rhs_m,
    double* E_out
) {
    std::vector<double> dd_u(N), lzs(N), uzs(N), lrs(N), urs(N), bs(N);
    std::vector<double> r(N), rh(N), pv(N), v(N), y(N), sv(N), zv(N), tv(N), cp(N), wb(N), ub(N);
    bool ok = false;
    for (int restart = 0; restart < 2; ++restart) {
        ok = solve_bin_row_scaled_sgs_bicgstab(
            N, n_seg, 220, macro_tol,
            seg_ptr, lr_idx, ur_idx,
            D_bar, LZ_bar, UZ_bar, LR_bar, UR_bar,
            diag_add_m, rhs_m, E_out,
            dd_u.data(), lzs.data(), uzs.data(), lrs.data(), urs.data(), bs.data(),
            r.data(), rh.data(), pv.data(), v.data(), y.data(), sv.data(), zv.data(), tv.data(),
            cp.data(), wb.data(), ub.data()
        );
        if (ok) break;
    }
    double max_e = 0.0;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(E_out[i])) return false;
        if (E_out[i] < 1e-300) E_out[i] = 1e-300;
        if (E_out[i] > max_e) max_e = E_out[i];
    }
    return ok && (max_e > 1e-290);
}

int dustrelax_solve_relaxation_loop(
    int N,
    int na,
    int P,
    int n_seg,
    int n_quad,
    int nit,
    double tol,
    double comp_tol,
    double damp,
    double ct,
    int norm_mode,                // 0 = none, 1 = total_mass, 2 = column_sigma
    double norm_target_val,       // target_mass_g (mode 1) or sigma_d (mode 2)
    int open_closure_mode,        // 0 = none, 1 = gain_norm, 2 = leaking_eigenmode
    int monotone_survival,        // 0 or 1
    int adaptive_coag,            // 0 or 1
    int use_anderson,             // 0 or 1
    int warmstart_scalar,
    int num_threads,
    const double* m,
    const int32_t* large,
    const int32_t* small,
    const int32_t* g_in_idx,
    const double* g_in_val,
    const double* g_loss_j,
    const double* g_loss_k,
    const int32_t* f_corr_idx,
    const double* f_corr_val,
    const double* f_loss_j,
    const double* f_loss_k,
    const double* debris_frac,
    const double* rho_arr,
    const double* wr,
    const double* col_weights,    // [N] (2 * rho * dz on norm column, else 0)
    const double* Kc64,           // [N * P]
    const double* Kf64,           // [N * P]
    const double* f_eq,           // [N * na]
    const double* phi,            // [N * na]
    const double* fg_eq_ref,      // [N * na]
    const double* cg_eq_ref,      // [N * na]
    const double* subz_weights,   // [n_quad]
    const double* subz_coeffs,    // [n_quad * N * na]
    const int32_t* seg_ptr,       // [n_seg + 1]
    const int32_t* lr_idx,        // [N]
    const int32_t* ur_idx,        // [N]
    const double* D_base,         // [na * N]
    const double* L_Z,            // [na * N]
    const double* U_Z,            // [na * N]
    const double* L_R,            // [na * N]
    const double* U_R,            // [na * N]
    const double* rhs_inflow,     // [N * na]
    const double* tot_out_coeff,  // [N * na]
    double* sol,                  // [N * na] (in: initial guess, out: converged eps)
    double* out_tc,               // [N * na]
    double* out_P,                // [N * na]
    double* out_ft,               // [N * na]
    double* out_global_hist,      // [nit]
    double* out_comp_hist,        // [nit]
    int32_t* out_iters,           // [1]
    int32_t* out_converged,       // [1]
    int32_t* out_pair_evals       // [1] total cell-pair evaluations performed
) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    const size_t NN = (size_t)N * na;
    std::vector<double> unit_num(NN, 0.0), q_fg_cur(NN, 0.0), q_cg_cur(NN, 0.0);
    std::vector<double> last_comp(NN, 0.0), comp_old(NN, 0.0), etot(N, 0.0);
    std::vector<double> P_mat(NN, 1.0), ft_mat(NN, 0.0), freq_mat(NN, 0.0);
    std::vector<double> diag_add(NN, 0.0), rhs_T(NN, 0.0), x_T(NN, 0.0), new_sol(NN, 0.0);
    std::vector<uint8_t> need_cell(N, 1);

    // Anderson Acceleration (m = 5) ring buffers in log(eps) space
    static constexpr int M_AA = 5;
    std::vector<double> aa_dX(M_AA * NN, 0.0), aa_dF(M_AA * NN, 0.0);
    std::vector<double> log_prev(NN, 0.0), f_prev(NN, 0.0), log_cur(NN, 0.0), f_cur(NN, 0.0);
    int aa_count = 0, aa_head = 0;
    double best_dln = 1e30;

    auto normalise_state = [&](double* s_arr) {
        if (norm_mode == 1) {
            double cur_m = 0.0;
            #pragma omp parallel for reduction(+:cur_m) schedule(static)
            for (int c = 0; c < N; ++c) {
                double row_s = 0.0;
                const double* r_ptr = s_arr + (size_t)c * na;
                for (int i = 0; i < na; ++i) row_s += r_ptr[i];
                cur_m += 2.0 * wr[c] * row_s;
            }
            const double scale = norm_target_val / std::max(cur_m, 1e-300);
            #pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < NN; ++idx) s_arr[idx] = std::max(s_arr[idx] * scale, 1e-300);
        } else if (norm_mode == 2) {
            double cur_sig = 0.0;
            for (int c = 0; c < N; ++c) {
                if (col_weights[c] > 0.0) {
                    double row_s = 0.0;
                    const double* r_ptr = s_arr + (size_t)c * na;
                    for (int i = 0; i < na; ++i) row_s += r_ptr[i];
                    cur_sig += col_weights[c] * row_s;
                }
            }
            const double scale = norm_target_val / std::max(cur_sig, 1e-300);
            #pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < NN; ++idx) s_arr[idx] = std::max(s_arr[idx] * scale, 1e-300);
        } else {
            #pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < NN; ++idx) s_arr[idx] = std::max(s_arr[idx], 1e-300);
        }
    };

    double prev_dln = 1.0, prev_dcomp = 1.0;
    bool in_stage1 = (warmstart_scalar != 0);
    bool in_final_polish = (warmstart_scalar == 0);
    bool force_exact_next = !in_stage1;
    int64_t total_pair_cells = 0;
    int converged = 0;
    int it_done = 0;
    const double inv_log10 = 1.0 / std::log(10.0);

    std::vector<double> chi_mat, D_bar, LZ_bar, UZ_bar, LR_bar, UR_bar, diag_m, rhs_m, E_macro, q_in_tot;
    if (warmstart_scalar != 0) {
        chi_mat.assign(NN, 0.0);
        D_bar.assign(N, 0.0);
        LZ_bar.assign(N, 0.0);
        UZ_bar.assign(N, 0.0);
        LR_bar.assign(N, 0.0);
        UR_bar.assign(N, 0.0);
        diag_m.assign(N, 0.0);
        rhs_m.assign(N, 0.0);
        E_macro.assign(N, 0.0);
        q_in_tot.assign(N, 0.0);
        for (int c = 0; c < N; ++c) {
            double qs = 0.0;
            const double* rq = rhs_inflow + (size_t)c * na;
            for (int i = 0; i < na; ++i) qs += rq[i];
            q_in_tot[c] = qs;
        }
    }

    // Precompute Kramers-Moyal log step ln(1 + m_k / m_j) per pair p once, plus u_grow_unit_eq on f_eq!
    std::vector<double> km_ln(P, 0.0);
    for (int p = 0; p < P; ++p) {
        km_ln[p] = std::log1p(m[small[p]] / m[large[p]]);
    }
    std::vector<double> u_grow_unit_cur(NN, 0.0);
    std::vector<double> u_grow_unit_eq(NN, 0.0);
    #pragma omp parallel
    {
        std::vector<double> feq_m(na), uge(na);
        #pragma omp for schedule(static)
        for (int c = 0; c < N; ++c) {
            const double* fe_row = f_eq + (size_t)c * na;
            for (int i = 0; i < na; ++i) { feq_m[i] = fe_row[i] / m[i]; uge[i] = 0.0; }
            const double* kc_row = Kc64 + (size_t)c * P;
            for (int p = 0; p < P; ++p) {
                const double Kc = kc_row[p];
                if (Kc > 0.0) uge[large[p]] += Kc * km_ln[p] * feq_m[small[p]];
            }
            double* dst = u_grow_unit_eq.data() + (size_t)c * na;
            for (int i = 0; i < na; ++i) dst[i] = uge[i];
        }
    }

    std::vector<double> unit_num_eq;
    if (in_stage1) {
        unit_num_eq.assign(NN, 0.0);
        #pragma omp parallel
        {
            std::vector<double> feq_m(na), unum(na);
            #pragma omp for schedule(static)
            for (int c = 0; c < N; ++c) {
                const double* fe_row = f_eq + (size_t)c * na;
                for (int i = 0; i < na; ++i) { feq_m[i] = fe_row[i] / m[i]; unum[i] = 0.0; }
                const double* kc_row = Kc64 + (size_t)c * P;
                const double* kf_row = Kf64 + (size_t)c * P;
                for (int p = 0; p < P; ++p) {
                    const int j = large[p], k = small[p];
                    const double Kc = kc_row[p], Kf = kf_row[p];
                    unum[j] += ((Kc * g_loss_j[p] + Kf * f_loss_j[p]) / m[j]) * feq_m[k];
                    if (k != j) unum[k] += ((Kc * g_loss_k[p] + Kf * f_loss_k[p]) / m[k]) * feq_m[j];
                }
                double* dst = unit_num_eq.data() + (size_t)c * na;
                for (int i = 0; i < na; ++i) dst[i] = unum[i];
            }
        }
        total_pair_cells += N;
    }

    for (int it = 0; it < nit; ++it) {
        it_done = it + 1;
        const bool force_all = (!in_stage1) && ((!adaptive_coag) || force_exact_next || (it % 15 == 0));
        force_exact_next = false;
        const double cell_thresh = std::clamp(0.15 * prev_dcomp, 1.5e-4, 2.5e-2);

        // 1. Compute etot, comp_old, and per-cell adaptive recompute mask (skipped completely in Stage 1!)
        double max_etot = 0.0;
        #pragma omp parallel for reduction(max:max_etot) schedule(static)
        for (int c = 0; c < N; ++c) {
            const double* s_row = sol + (size_t)c * na;
            double es = 0.0;
            for (int i = 0; i < na; ++i) es += s_row[i];
            es = std::max(es, 1e-300);
            etot[c] = es;
            if (es > max_etot) max_etot = es;

            double* co_row = comp_old.data() + (size_t)c * na;
            for (int i = 0; i < na; ++i) co_row[i] = s_row[i] / es;

            if (in_stage1) {
                need_cell[c] = 0;
            } else if (force_all) {
                need_cell[c] = 1;
            } else {
                const double* lc_row = last_comp.data() + (size_t)c * na;
                double max_dc = 0.0;
                for (int i = 0; i < na; ++i) {
                    if (co_row[i] > 1e-6 || lc_row[i] > 1e-6) {
                        double dc = std::abs(std::log(std::max(co_row[i], 1e-300) / std::max(lc_row[i], 1e-300))) * inv_log10;
                        if (dc > max_dc) max_dc = dc;
                    }
                }
                need_cell[c] = (max_dc > cell_thresh) ? 1 : 0;
            }
        }

        // Collect active cells needing 7260-pair update so OpenMP load-balances only those cells!
        std::vector<int> active_recomp;
        active_recomp.reserve(N);
        for (int c = 0; c < N; ++c) {
            if (need_cell[c]) active_recomp.push_back(c);
        }
        const int n_recomp = static_cast<int>(active_recomp.size());
        total_pair_cells += n_recomp;

        if (n_recomp > 0) {
            #pragma omp parallel
            {
                std::vector<double> comp_m(na), deb_w(na), unum(na), qfg(na), qcg(na), ugcur(na);
                #pragma omp for schedule(dynamic, 16)
                for (int idx_r = 0; idx_r < n_recomp; ++idx_r) {
                    const int c = active_recomp[idx_r];
                    const double* co_row = comp_old.data() + (size_t)c * na;
                    double* lc_row = last_comp.data() + (size_t)c * na;
                    for (int i = 0; i < na; ++i) {
                        lc_row[i] = co_row[i];
                        comp_m[i] = co_row[i] / m[i];
                        deb_w[i] = 0.0;
                        unum[i] = 0.0;
                        qfg[i] = 0.0;
                        qcg[i] = 0.0;
                        ugcur[i] = 0.0;
                    }
                    const double* kc_row = Kc64 + (size_t)c * P;
                    const double* kf_row = Kf64 + (size_t)c * P;
                    for (int p = 0; p < P; ++p) {
                        const int j = large[p];
                        const int k = small[p];
                        const double Kc = kc_row[p];
                        const double Kf = kf_row[p];

                        if (Kc > 0.0) ugcur[j] += Kc * km_ln[p] * comp_m[k];
                        const double loss_tot_j = (Kc * g_loss_j[p] + Kf * f_loss_j[p]) / m[j];
                        unum[j] += loss_tot_j * comp_m[k];
                        if (k != j) {
                            const double loss_tot_k = (Kc * g_loss_k[p] + Kf * f_loss_k[p]) / m[k];
                            unum[k] += loss_tot_k * comp_m[j];
                        }
                        const double pair_c = comp_m[j] * comp_m[k];
                        if (pair_c > 0.0) {
                            const double cgp = Kc * pair_c;
                            const double cfp = Kf * pair_c;
                            if (cgp > 0.0) {
                                int b0 = g_in_idx[2 * p], b1 = g_in_idx[2 * p + 1];
                                if (b0 >= 0) qcg[b0] += cgp * g_in_val[2 * p];
                                if (b1 >= 0) qcg[b1] += cgp * g_in_val[2 * p + 1];
                            }
                            if (cfp > 0.0) {
                                deb_w[k] += cfp * (2.0 * m[k]);
                                int f0 = f_corr_idx[3 * p], f1 = f_corr_idx[3 * p + 1], f2 = f_corr_idx[3 * p + 2];
                                if (f0 >= 0) qfg[f0] += cfp * f_corr_val[3 * p];
                                if (f1 >= 0) qfg[f1] += cfp * f_corr_val[3 * p + 1];
                                if (f2 >= 0) qfg[f2] += cfp * f_corr_val[3 * p + 2];
                            }
                        }
                    }
                    double* un_out = unit_num.data() + (size_t)c * na;
                    double* fg_out = q_fg_cur.data() + (size_t)c * na;
                    double* cg_out = q_cg_cur.data() + (size_t)c * na;
                    double* ug_out = u_grow_unit_cur.data() + (size_t)c * na;
                    for (int i = 0; i < na; ++i) {
                        double acc = 0.0;
                        for (int k = i; k < na; ++k) acc += debris_frac[k * na + i] * deb_w[k];
                        un_out[i] = unum[i];
                        fg_out[i] = qfg[i] + acc;
                        cg_out[i] = qcg[i];
                        ug_out[i] = ugcur[i];
                    }
                }
            }
        }

        // Optional leaking_eigenmode rate lambda_cur:
        double lam_cur = 0.0;
        if (open_closure_mode == 2) {
            double mdot_out_h = 0.0, mdot_in_h = 0.0, m_h = 0.0;
            #pragma omp parallel for reduction(+:mdot_out_h,mdot_in_h,m_h) schedule(static)
            for (int c = 0; c < N; ++c) {
                const size_t base = (size_t)c * na;
                double s_sum = 0.0;
                for (int i = 0; i < na; ++i) {
                    mdot_out_h += tot_out_coeff[base + i] * sol[base + i];
                    mdot_in_h  += rhs_inflow[base + i];
                    s_sum += sol[base + i];
                }
                m_h += wr[c] * s_sum;
            }
            lam_cur = std::max((mdot_out_h - mdot_in_h) / std::max(m_h, 1e-300), 0.0);
        }

        // 2. Fused per-cell WKB survival P, stopped-cascade target f* = -d_m(P * bar_F), loss-only nu_i^- clock, & linear RHS/diag!
        #pragma omp parallel
        {
            std::vector<double> f_tilde(na), tf_cum(na);
            #pragma omp for schedule(static)
            for (int c = 0; c < N; ++c) {
                const size_t base = (size_t)c * na;
                const double et = etot[c];
                const double rg = rho_arr[c];
                const double w_cell = wr[c];
                const double rg_et = rg * et;

                double* P_row = P_mat.data() + base;
                double* ft_row = ft_mat.data() + base;

                // 1) Self-consistent Kramers-Moyal logarithmic growth velocity u_grow[i]:
                const double* ug_unit_row = in_stage1 ? (u_grow_unit_eq.data() + base) : (u_grow_unit_cur.data() + base);
                for (int i = 0; i < na; ++i) {
                    f_tilde[i] = std::max(rg_et * ug_unit_row[i], 1e-300);
                }

                // 2) WKB survival probability P_i = exp(-int_{ln m_0}^{ln m_i} (Gamma_esc / u_grow) d ln m'):
                //    Note: `subz_coeffs` [N * na] passes the coordinate-free escape rate Gamma_esc[c, i] >= 0.
                P_row[0] = 1.0;
                double chi_acc = 0.0;
                double kn_prev = 0.0;
                for (int i = 1; i < na; ++i) {
                    const double g_esc_i = subz_coeffs[base + i];
                    const double kn_cur = g_esc_i / f_tilde[i];
                    const double dln_m = std::log(m[i] / m[i - 1]);
                    chi_acc += 0.5 * (kn_prev + kn_cur) * dln_m;
                    kn_prev = kn_cur;
                    P_row[i] = (chi_acc < 700.0) ? std::exp(-chi_acc) : 0.0;
                }

                // 3) Parent-filtered pre-arrest distribution f_tilde & stopped-cascade target f* = -d_m[P * bar_F]:
                //    `phi` passes f_stick_eq, `fg_eq_ref` passes nu_hat_eq, `cg_eq_ref` passes is_conv (1.0 or 0.0).
                const bool is_conv = (!in_stage1) && (cg_eq_ref[base] > 0.5);
                if (!is_conv) {
                    for (int i = 0; i < na; ++i) f_tilde[i] = f_eq[base + i];
                } else {
                    double ft_sum = 0.0;
                    for (int i = 0; i < na; ++i) {
                        const double inv_nuh = 1.0 / fg_eq_ref[base + i];
                        const double f_st_eq = phi[base + i];
                        const double g_frag = q_fg_cur[base + i] * inv_nuh;
                        const double g_stick = q_cg_cur[base + i] * inv_nuh;
                        const double g_stick_pre = P_row[i] * std::min(g_stick, f_st_eq) + (1.0 - P_row[i]) * f_st_eq;
                        const double v = std::max(g_stick_pre + g_frag, 0.0);
                        f_tilde[i] = v;
                        ft_sum += v;
                    }
                    if (ft_sum > 1e-300) {
                        const double inv_fts = 1.0 / ft_sum;
                        for (int i = 0; i < na; ++i) f_tilde[i] *= inv_fts;
                    } else {
                        for (int i = 0; i < na; ++i) f_tilde[i] = f_eq[base + i];
                    }
                }

                // Complementary cumulative tail bar_F_i = sum_{k >= i} f_tilde_k and f*_i = P_i bar_F_i - P_{i+1} bar_F_{i+1}:
                tf_cum[na - 1] = f_tilde[na - 1];
                for (int i = na - 2; i >= 0; --i) tf_cum[i] = tf_cum[i + 1] + f_tilde[i];

                double fts2 = 0.0;
                for (int i = 0; i < na; ++i) {
                    const double F_cur = P_row[i] * tf_cum[i];
                    const double F_next = (i + 1 < na) ? (P_row[i + 1] * tf_cum[i + 1]) : 0.0;
                    const double v = std::max(F_cur - F_next, 0.0);
                    ft_row[i] = v;
                    fts2 += v;
                }
                if (fts2 > 1e-300) {
                    const double inv_s2 = 1.0 / fts2;
                    for (int i = 0; i < na; ++i) ft_row[i] *= inv_s2;
                } else {
                    for (int i = 0; i < na; ++i) ft_row[i] = f_eq[base + i];
                }

                // 4) Loss-only collisional turnover clock nu_i = nu_i^- & mass-conserving effective pool eps_eff:
                double* fr_row = freq_mat.data() + base;
                const double inv_ct = 1.0 / ct;
                double eps_eff = et;
                if (in_stage1) {
                    double nu_a1 = 0.0;
                    const double* ueq = unit_num_eq.data() + base;
                    for (int i = 0; i < na; ++i) nu_a1 += ft_row[i] * (rg_et * ueq[i] * inv_ct);
                    nu_a1 = std::min(nu_a1, 1e10);
                    for (int i = 0; i < na; ++i) fr_row[i] = nu_a1;
                    eps_eff = et;
                } else {
                    double nu_ft_sum = 0.0, nu_sol_sum = 0.0;
                    for (int i = 0; i < na; ++i) {
                        const double fr = std::min((rg_et * unit_num[base + i]) * inv_ct, 1e10);
                        fr_row[i] = fr;
                        nu_ft_sum += fr * ft_row[i];
                        nu_sol_sum += fr * sol[base + i];
                    }
                    eps_eff = nu_sol_sum / std::max(nu_ft_sum, 1e-300);
                }

                // Write directly into bin-major [na, N] arrays for zero-copy linear solve!
                for (int i = 0; i < na; ++i) {
                    const size_t t_idx = (size_t)i * N + c;
                    const double fr = fr_row[i];
                    diag_add[t_idx] = w_cell * fr;
                    double r_val = w_cell * (fr * ft_row[i] * eps_eff) + rhs_inflow[base + i];
                    if (open_closure_mode == 2) r_val += (lam_cur * w_cell) * sol[base + i];
                    rhs_T[t_idx] = r_val;
                    x_T[t_idx] = sol[base + i];
                }
            }
        }

        const double tau_in = in_stage1
            ? std::clamp(0.05 * prev_dln, 2e-4, 5e-3)
            : (in_final_polish
                ? std::clamp(0.01 * prev_dln, 1e-10, 1e-4)
                : ((it == 0) ? 2e-3 : std::clamp(0.015 * prev_dln, 1e-9, 2e-3)));

        #pragma omp parallel
        {
            std::vector<double> dd_u(N), lzs(N), uzs(N), lrs(N), urs(N), bs(N);
            std::vector<double> r(N), rh(N), pv(N), v(N), y(N), sv(N), zv(N), tv(N), cp(N), wb(N), ub(N);
            #pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < na; ++k) {
                const size_t off = (size_t)k * N;
                solve_bin_row_scaled_sgs_bicgstab(
                    N, n_seg, 180, tau_in,
                    seg_ptr, lr_idx, ur_idx,
                    D_base + off, L_Z + off, U_Z + off, L_R + off, U_R + off,
                    diag_add.data() + off, rhs_T.data() + off, x_T.data() + off,
                    dd_u.data(), lzs.data(), uzs.data(), lrs.data(), urs.data(), bs.data(),
                    r.data(), rh.data(), pv.data(), v.data(), y.data(), sv.data(), zv.data(), tv.data(),
                    cp.data(), wb.data(), ub.data()
                );
            }
        }

        // Transpose x_T [na, N] -> new_sol [N, na] & normalise
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < N; ++c) {
            double* ns_row = new_sol.data() + (size_t)c * na;
            for (int i = 0; i < na; ++i) {
                ns_row[i] = std::max(x_T[(size_t)i * N + c], 1e-300);
            }
        }
        normalise_state(new_sol.data());

        const double live_cut = 1e-10 * max_etot;
        double dln_pure = 0.0;
        #pragma omp parallel for reduction(max:dln_pure) schedule(static)
        for (int c = 0; c < N; ++c) {
            if (etot[c] > live_cut) {
                double ns_tot = 0.0;
                const double* ns_row = new_sol.data() + (size_t)c * na;
                for (int i = 0; i < na; ++i) ns_tot += ns_row[i];
                const double dl = std::abs(std::log(std::max(ns_tot, 1e-300)) - std::log(etot[c]));
                if (dl > dln_pure) dln_pure = dl;
            }
        }

        double dln_macro = 0.0;
        bool used_macro = false;
        if (!in_final_polish) {
            double sum_r_rate = 0.0;
            double mdot_out_chi = 0.0, mdot_in_tot = 0.0, m_tot_h = 0.0;

            #pragma omp parallel for schedule(static)
            for (int c = 0; c < N; ++c) {
                const double* ns_row = new_sol.data() + (size_t)c * na;
                double s_tot = 0.0;
                for (int i = 0; i < na; ++i) s_tot += ns_row[i];
                s_tot = std::max(s_tot, 1e-300);
                double* ch_row = chi_mat.data() + (size_t)c * na;
                for (int i = 0; i < na; ++i) ch_row[i] = ns_row[i] / s_tot;
            }

            #pragma omp parallel for reduction(+:sum_r_rate,mdot_out_chi,mdot_in_tot,m_tot_h) schedule(static)
            for (int p = 0; p < N; ++p) {
                const double* ch_p = chi_mat.data() + (size_t)p * na;
                const double* ch_zm = (p > 0) ? (chi_mat.data() + (size_t)(p - 1) * na) : nullptr;
                const double* ch_zp = (p + 1 < N) ? (chi_mat.data() + (size_t)(p + 1) * na) : nullptr;
                const int lr_p = lr_idx[p];
                const int ur_p = ur_idx[p];
                const double* ch_rm = (lr_p >= 0) ? (chi_mat.data() + (size_t)lr_p * na) : nullptr;
                const double* ch_rp = (ur_p >= 0) ? (chi_mat.data() + (size_t)ur_p * na) : nullptr;

                double db_acc = 0.0, lz_acc = 0.0, uz_acc = 0.0, lr_acc = 0.0, ur_acc = 0.0;
                double cout_acc = 0.0;
                const size_t base_p = (size_t)p * na;
                for (int k = 0; k < na; ++k) {
                    const size_t off_kp = (size_t)k * N + p;
                    db_acc += D_base[off_kp] * ch_p[k];
                    if (ch_zm) lz_acc += L_Z[off_kp] * ch_zm[k];
                    if (ch_zp) uz_acc += U_Z[off_kp] * ch_zp[k];
                    if (ch_rm) lr_acc += L_R[off_kp] * ch_rm[k];
                    if (ch_rp) ur_acc += U_R[off_kp] * ch_rp[k];
                    if (norm_mode != 0) cout_acc += tot_out_coeff[base_p + k] * ch_p[k];
                }
                D_bar[p] = db_acc;
                LZ_bar[p] = lz_acc;
                UZ_bar[p] = uz_acc;
                LR_bar[p] = lr_acc;
                UR_bar[p] = ur_acc;
                sum_r_rate += (std::abs(lr_acc) + std::abs(ur_acc)) / std::max(wr[p], 1e-300);
                if (norm_mode != 0) {
                    mdot_out_chi += cout_acc * etot[p];
                    mdot_in_tot += q_in_tot[p];
                    m_tot_h += wr[p] * etot[p];
                }
            }

            const double mean_r_rate = sum_r_rate / std::max(N, 1);
            const double mu_macro = (norm_mode == 0)
                ? (1e-6 * mean_r_rate / std::max(n_seg, 1))
                : (0.02 * mean_r_rate / std::max(n_seg, 1));
            const double lam_chi = (norm_mode != 0)
                ? std::max((mdot_out_chi - mdot_in_tot) / std::max(m_tot_h, 1e-300), 0.0)
                : 0.0;

            for (int p = 0; p < N; ++p) {
                diag_m[p] = mu_macro * wr[p];
                rhs_m[p] = (mu_macro + lam_chi) * wr[p] * etot[p] + q_in_tot[p];
                E_macro[p] = etot[p];
            }

            const double macro_tol = std::clamp(0.01 * prev_dln, 1e-7, 2e-3);
            if (solve_macro_total_dust_5pt(
                    N, n_seg, macro_tol, seg_ptr, lr_idx, ur_idx,
                    D_bar.data(), LZ_bar.data(), UZ_bar.data(), LR_bar.data(), UR_bar.data(),
                    diag_m.data(), rhs_m.data(), E_macro.data())) {
                if (norm_mode == 1) {
                    double cur_m = 0.0;
                    for (int c = 0; c < N; ++c) cur_m += 2.0 * wr[c] * E_macro[c];
                    const double sc = norm_target_val / std::max(cur_m, 1e-300);
                    for (int c = 0; c < N; ++c) E_macro[c] = std::max(E_macro[c] * sc, 1e-300);
                } else if (norm_mode == 2) {
                    double cur_sig = 0.0;
                    for (int c = 0; c < N; ++c) if (col_weights[c] > 0.0) cur_sig += col_weights[c] * E_macro[c];
                    const double sc = norm_target_val / std::max(cur_sig, 1e-300);
                    for (int c = 0; c < N; ++c) E_macro[c] = std::max(E_macro[c] * sc, 1e-300);
                }

                for (int c = 0; c < N; ++c) {
                    if (etot[c] > live_cut) {
                        const double dl = std::abs(std::log(std::max(E_macro[c], 1e-300)) - std::log(etot[c]));
                        if (dl > dln_macro) dln_macro = dl;
                    }
                }
                used_macro = true;
            }
        }

        const double dln_global = used_macro ? std::max(dln_pure, dln_macro) : dln_pure;
        out_global_hist[it] = dln_global;

        if (used_macro) {
            const double beta_E = in_stage1 ? std::max(damp, 0.78) : std::max(damp, 0.65);
            const double beta_chi = in_stage1 ? std::max(damp, 0.78) : std::max(damp, 0.55);
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < N; ++c) {
                const double E_next = std::exp(
                    std::clamp((1.0 - beta_E) * std::log(etot[c]) + beta_E * std::log(E_macro[c]), -690.0, 50.0)
                );
                const size_t base = (size_t)c * na;
                double c_sum = 0.0;
                for (int i = 0; i < na; ++i) {
                    const double c_old = std::max(comp_old[base + i], 1e-300);
                    const double c_new = std::max(chi_mat[base + i], 1e-300);
                    const double cv = std::exp(std::clamp((1.0 - beta_chi) * std::log(c_old) + beta_chi * std::log(c_new), -690.0, 0.0));
                    sol[base + i] = cv;
                    c_sum += cv;
                }
                const double scale_c = E_next / std::max(c_sum, 1e-300);
                for (int i = 0; i < na; ++i) sol[base + i] = std::max(sol[base + i] * scale_c, 1e-300);
            }
            if (norm_mode == 1 || norm_mode == 2) normalise_state(sol);
        } else {
            #pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < NN; ++idx) {
                log_cur[idx] = std::log(std::max(sol[idx], 1e-300));
                f_cur[idx] = std::log(std::max(new_sol[idx], 1e-300)) - log_cur[idx];
            }

            bool did_aa = false;
            if (use_anderson && it >= 3) {
                if (dln_global > 2.5 * best_dln && dln_global > 5e-3) {
                    aa_count = 0;
                    aa_head = 0;
                } else {
                    const int slot = aa_head;
                    double* dx_s = aa_dX.data() + (size_t)slot * NN;
                    double* df_s = aa_dF.data() + (size_t)slot * NN;
                    #pragma omp parallel for schedule(static)
                    for (size_t idx = 0; idx < NN; ++idx) {
                        dx_s[idx] = log_cur[idx] - log_prev[idx];
                        df_s[idx] = f_cur[idx] - f_prev[idx];
                    }
                    aa_head = (aa_head + 1) % M_AA;
                    if (aa_count < M_AA) aa_count++;

                    const int mc = aa_count;
                    double H[M_AA * M_AA] = {0.0};
                    double g_rhs[M_AA] = {0.0};

                    #pragma omp parallel
                    {
                        double H_loc[M_AA * M_AA] = {0.0};
                        double g_loc[M_AA] = {0.0};
                        #pragma omp for schedule(static)
                        for (int c = 0; c < N; ++c) {
                            if (etot[c] <= live_cut) continue;
                            const double bin_cut = 1e-7 * etot[c];
                            const size_t base = (size_t)c * na;
                            for (int i = 0; i < na; ++i) {
                                const size_t idx = base + i;
                                if (sol[idx] < bin_cut && new_sol[idx] < bin_cut) continue;
                                const double fc = f_cur[idx];
                                for (int a = 0; a < mc; ++a) {
                                    const double dfa = aa_dF[(size_t)a * NN + idx];
                                    g_loc[a] += dfa * fc;
                                    for (int b = a; b < mc; ++b) {
                                        H_loc[a * mc + b] += dfa * aa_dF[(size_t)b * NN + idx];
                                    }
                                }
                            }
                        }
                        #pragma omp critical
                        {
                            for (int a = 0; a < mc; ++a) {
                                g_rhs[a] += g_loc[a];
                                for (int b = a; b < mc; ++b) H[a * mc + b] += H_loc[a * mc + b];
                            }
                        }
                    }

                    double tr = 0.0;
                    for (int a = 0; a < mc; ++a) tr += H[a * mc + a];
                    const double reg = 1e-6 * (tr / mc) + 1e-30;
                    std::vector<double> aug_aa(mc * (mc + 1), 0.0), gamma(mc, 0.0);
                    for (int a = 0; a < mc; ++a) {
                        for (int b = a; b < mc; ++b) {
                            double v = H[a * mc + b] + ((a == b) ? reg : 0.0);
                            aug_aa[a * (mc + 1) + b] = v;
                            aug_aa[b * (mc + 1) + a] = v;
                        }
                        aug_aa[a * (mc + 1) + mc] = g_rhs[a];
                    }
                    if (solve_linear_host(mc, aug_aa.data(), gamma.data())) {
                        double g_norm = 0.0;
                        for (int a = 0; a < mc; ++a) g_norm += gamma[a] * gamma[a];
                        if (std::isfinite(g_norm) && g_norm < 1e4) {
                            const double beta_aa = std::max(damp, 0.65);
                            #pragma omp parallel for schedule(static)
                            for (size_t idx = 0; idx < NN; ++idx) {
                                double x_bar = log_cur[idx];
                                double f_bar = f_cur[idx];
                                for (int a = 0; a < mc; ++a) {
                                    x_bar -= gamma[a] * aa_dX[(size_t)a * NN + idx];
                                    f_bar -= gamma[a] * aa_dF[(size_t)a * NN + idx];
                                }
                                double step = (x_bar + beta_aa * f_bar) - log_cur[idx];
                                step = std::clamp(step, -3.0, 3.0);
                                sol[idx] = std::exp(std::clamp(log_cur[idx] + step, -690.0, 50.0));
                            }
                            if (norm_mode == 1 || norm_mode == 2) normalise_state(sol);
                            did_aa = true;
                        }
                    }
                }
            }
            if (dln_global < best_dln) best_dln = dln_global;
            log_prev.swap(log_cur);
            f_prev.swap(f_cur);

            if (!did_aa) {
                const double damp_eff = in_stage1 ? std::max(damp, 0.78) : damp;
                #pragma omp parallel for schedule(static)
                for (size_t idx = 0; idx < NN; ++idx) {
                    sol[idx] = std::exp(std::clamp(log_prev[idx] + damp_eff * f_prev[idx], -690.0, 50.0));
                }
                if (in_final_polish && (norm_mode == 1 || norm_mode == 2)) normalise_state(sol);
            }
        }

        // 6. Compute global composition change dcomp_global
        double dcomp_global = 0.0;
        #pragma omp parallel for reduction(max:dcomp_global) schedule(static)
        for (int c = 0; c < N; ++c) {
            if (etot[c] <= live_cut) continue;
            const double* s_row = sol + (size_t)c * na;
            const double* co_row = comp_old.data() + (size_t)c * na;
            double sn_tot = 0.0;
            for (int i = 0; i < na; ++i) sn_tot += s_row[i];
            sn_tot = std::max(sn_tot, 1e-300);
            double c_max = 0.0;
            for (int i = 0; i < na; ++i) {
                const double cn = s_row[i] / sn_tot;
                if (cn > 1e-6 || co_row[i] > 1e-6) {
                    const double d = std::abs(std::log(std::max(cn, 1e-300) / std::max(co_row[i], 1e-300))) * inv_log10;
                    if (d > c_max) c_max = d;
                }
            }
            if (c_max > dcomp_global) dcomp_global = c_max;
        }
        out_comp_hist[it] = dcomp_global;
        prev_dln = dln_global;
        prev_dcomp = dcomp_global;

        if (in_stage1) {
            if ((dln_global < std::max(2.5e-3, 15.0 * tol) && dcomp_global < std::max(5e-3, 25.0 * comp_tol)) || it >= 25) {
                in_stage1 = false;
                if (open_closure_mode == 1) {
                    double out_check = 0.0;
                    for (size_t idx = 0; idx < NN; ++idx) out_check += tot_out_coeff[idx];
                    if (out_check > 0.0) in_final_polish = true;
                }
                force_exact_next = true;
                aa_count = 0;
                aa_head = 0;
                prev_dln = 5e-2;
                prev_dcomp = 5e-2;
            }
            continue;
        }

        if (!in_final_polish) {
            if ((dln_macro < std::max(3e-4, 3.0 * tol)
                 && dln_pure < std::max(2.5e-4, 2.5 * tol)
                 && dcomp_global < std::max(4e-4, 4.0 * comp_tol))
                || it >= nit - 25) {
                in_final_polish = true;
                force_exact_next = true;
                aa_count = 0;
                aa_head = 0;
            }
            continue;
        }

        if (dln_global < tol && (comp_tol <= 0.0 || dcomp_global < comp_tol)) {
            if (force_all) {
                converged = 1;
                break;
            } else {
                // Force 100% exact pair recompute on the very next step before declaring convergence!
                force_exact_next = true;
            }
        }
    }

    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < NN; ++idx) {
        out_tc[idx] = std::min(1.0 / std::max(freq_mat[idx], 1e-300), 1e300);
        out_P[idx] = P_mat[idx];
        out_ft[idx] = ft_mat[idx];
    }
    *out_iters = it_done;
    *out_converged = converged;
    *out_pair_evals = static_cast<int32_t>(total_pair_cells / std::max(N, 1));
    return 0;
}

}  // extern "C"
