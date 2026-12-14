"""Closed-box local coagulation-fragmentation equilibrium target solver f_eq(R, z).

Supports arbitrary runtime grain bin count `na`, 2D temperature `T(R, z)`, background gas
radial flow `vr_gas(R, z)`, spatially varying `vfrag(R, z)`, and both native C++/OpenMP/CUDA
and pure-NumPy fallback backends.
"""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Literal, Optional, Union
import numpy as np

from .backend import get_native_lib
from .constants import BROWN, MP, SIGMA_H2, YEAR
from .gas import GasDisk
from .microphysics import (
    CollisionTables,
    SizeGrid,
    build_collision_tables,
    epstein_stokes_number,
    eval_pair_gains_numpy,
    resolve_vfrag_2d,
    settling_velocity,
    vrel2_oc07,
)


class TargetStatus(IntEnum):
    INACTIVE = -1
    FAILED = 0
    CONVERGED = 1
    FROZEN_LOW_RATE = 2


@dataclass
class TargetResult:
    """Full 2D equilibrium target archive on `GasDisk.grid`."""

    f_eq: np.ndarray         # (nR, nz, na) closed-box mass fractions
    phi_eq: np.ndarray       # (nR, nz, na) equilibrium fragmentation gain share Q_frag^+ / Q_tot^+
    q_frag_eq: np.ndarray    # (nR, nz, na) unit-density fragmentation gain [cm^3 g^-1 s^-1]
    q_grow_eq: np.ndarray    # (nR, nz, na) unit-density sticking gain [cm^3 g^-1 s^-1]
    status: np.ndarray       # (nR, nz) int32 TargetStatus code
    steps: np.ndarray        # (nR, nz) int32 iteration count
    rel_net: np.ndarray      # (nR, nz) float64 |Q^+ - Q^-| / (Q^+ + Q^-)
    worst_pop: np.ndarray    # (nR, nz) float64 worst bin imbalance among f_i > 1e-8
    xi: float
    backend_used: str
    top_boundary: str = "closed"

    @property
    def n_converged(self) -> int:
        return int((self.status == TargetStatus.CONVERGED).sum())

    @property
    def n_frozen(self) -> int:
        return int((self.status == TargetStatus.FROZEN_LOW_RATE).sum())

    @property
    def n_failed(self) -> int:
        return int((self.status == TargetStatus.FAILED).sum())

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            f_eq=self.f_eq,
            phi_eq=self.phi_eq,
            q_frag_eq=self.q_frag_eq,
            q_grow_eq=self.q_grow_eq,
            status=self.status,
            steps=self.steps,
            rel_net=self.rel_net,
            worst_pop=self.worst_pop,
            xi=np.float64(self.xi),
            backend_used=np.str_(self.backend_used),
            top_boundary=np.str_(self.top_boundary),
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TargetResult":
        with np.load(path, allow_pickle=False) as d:
            return cls(
                f_eq=d["f_eq"].copy(),
                phi_eq=d["phi_eq"].copy(),
                q_frag_eq=d["q_frag_eq"].copy(),
                q_grow_eq=d["q_grow_eq"].copy(),
                status=d["status"].copy(),
                steps=d["steps"].copy(),
                rel_net=d["rel_net"].copy(),
                worst_pop=d["worst_pop"].copy(),
                xi=float(d["xi"]),
                backend_used=str(d["backend_used"]),
                top_boundary=str(d["top_boundary"]) if "top_boundary" in d else "closed",
            )


def _solve_targets_numpy_fallback(
    R_act: np.ndarray,
    z_act: np.ndarray,
    rho_act: np.ndarray,
    cs2_act: np.ndarray,
    uc_act: np.ndarray,
    vr_act: np.ndarray,
    alpha_act: np.ndarray,
    vfrag_act: np.ndarray,
    Mstar: float,
    mu: float,
    gravity: str,
    sizes: SizeGrid,
    tables: CollisionTables,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy implicit M-matrix continuation fallback when no C++ compiler is available."""
    N = R_act.size
    na = sizes.na
    a = sizes.a
    m = sizes.mass
    f_out = np.zeros((N, na), dtype=np.float64)
    qf_out = np.zeros((N, na), dtype=np.float64)
    qg_out = np.zeros((N, na), dtype=np.float64)
    steps_out = np.zeros(N, dtype=np.int32)
    rel_out = np.zeros(N, dtype=np.float64)
    wpop_out = np.zeros(N, dtype=np.float64)
    stat_out = np.zeros(N, dtype=np.int32)

    # Vectorized Newton + semi-implicit continuation in pure NumPy/SciPy (no C++ compiler required!)
    from .constants import G
    Om = np.sqrt(G * Mstar / R_act**3)
    cs = np.sqrt(cs2_act)
    st = epstein_stokes_number(a[None, :], sizes.rho_s, rho_act[:, None], cs[:, None], Om[:, None])
    vR = (vr_act[:, None] + st * uc_act[:, None]) / (1.0 + st**2)
    vphi = (Om * R_act)[:, None] + uc_act[:, None] / (2.0 * (1.0 + st**2))
    vz = settling_velocity(st, Om[:, None], R_act[:, None], z_act[:, None], gravity=gravity)
    mfp = mu * MP / (rho_act * SIGMA_H2)
    s_eddy = 1.0 / np.sqrt(np.maximum(alpha_act * cs / Om / mfp, 1e-300))
    brown_mat = BROWN * mu * (m[:, None] + m[None, :]) / (m[:, None] * m[None, :])
    xsec_mat = np.pi * (a[:, None] + a[None, :])**2

    for c in range(N):
        dv2 = alpha_act[c] * cs2_act[c] * vrel2_oc07(st[c, :, None], st[c, None, :], s_eddy[c])
        dv2 += brown_mat * cs2_act[c]
        dv2 += (vR[c, :, None] - vR[c, None, :])**2
        dv2 += (vphi[c, :, None] - vphi[c, None, :])**2
        dv2 += (vz[c, :, None] - vz[c, None, :])**2
        dv = np.sqrt(dv2)
        x = np.where(dv2 > 0.0, 1.5 * vfrag_act[c]**2 / dv2, 1e30)
        xc = np.minimum(x, 700.0)
        pf = np.where(x < 700.0, (1.0 + xc) * np.exp(-xc), 0.0)
        pg = np.where(x < 700.0, -np.expm1(np.log1p(xc) - xc), 1.0)
        K_loss_mat = dv * (pg * tables.loss_growth_w + pf * tables.loss_frag_w)
        Kc = (xsec_mat * dv * pg)[tables.large, tables.small]
        Kc[tables.overflow == 1] = 0.0
        Kf = (xsec_mat * dv * pf)[tables.large, tables.small]

        f = np.zeros(na, dtype=np.float64)
        f[0] = 1.0
        qf0, qg0 = eval_pair_gains_numpy(f[None, :], m, tables, Kc[None, :], Kf[None, :])
        minus0 = float((K_loss_mat @ (f / m))[0] * f[0])
        if minus0 <= 1e-300:
            f_out[c], qf_out[c], qg_out[c] = f, qf0[0], qg0[0]
            stat_out[c] = TargetStatus.FROZEN_LOW_RATE
            continue

        Kc_yr = YEAR * Kc[None, :]
        Kf_yr = YEAR * Kf[None, :]
        Kl_yr = YEAR * K_loss_mat
        dtau = 1.0 / (minus0 * YEAR)
        status = TargetStatus.FAILED
        rel_n = 1.0
        wpop = 1.0

        for step in range(400):
            qf_s, qg_s = eval_pair_gains_numpy(f[None, :], m, tables, Kc_yr, Kf_yr)
            plus = qf_s[0] + qg_s[0]
            rate_loss = Kl_yr @ (f / m)
            minus = f * rate_loss
            sum_p, sum_m = float(plus.sum()), float(minus.sum())
            gamma_top = (sum_m - sum_p) if (sum_m - sum_p > 1e-12 * sum_m) else 0.0
            plus_eff = plus + gamma_top * f
            act_tot = float((plus_eff + minus).sum())
            net_tot = float(np.abs(plus_eff - minus).sum())
            top_mass = float(f[m >= 0.01 * m[-1]].sum())
            if act_tot <= 1e-20 * (minus0 * YEAR) or (act_tot <= 1e-8 * (minus0 * YEAR) and top_mass > 1.0 - 1e-5):
                status = TargetStatus.FROZEN_LOW_RATE
                rel_n = net_tot / act_tot if act_tot > 0.0 else 0.0
                wpop = 0.0
                break
            rel_n = net_tot / act_tot
            pop_m = (f > 1e-8) & ((plus_eff + minus) > 0)
            wpop = float(np.max(np.abs(plus_eff[pop_m] - minus[pop_m]) / (plus_eff[pop_m] + minus[pop_m]))) if np.any(pop_m) else 0.0
            if rel_n < 1e-9 and wpop < 1e-5:
                status = TargetStatus.CONVERGED
                break

            # Try finite-difference / exact bilinear Jacobian Newton step every step after warm-up:
            if step >= 8:
                # Vectorized bilinear Jacobian: dR_i / df_m via batched perturbed columns I
                eye_f = np.eye(na, dtype=np.float64)
                # Bilinear polarization: B(f, e_m) = 0.5 * (Q(f + eps*e_m) - Q(f - eps*e_m)) / eps is exact for ANY eps=1!
                # Specifically: Q(f + e_m) - Q(f) - Q(e_m) == 2 * B(f, e_m) = dQ^+/df_m EXACTLY with zero truncation error!
                qf_fp, qg_fp = eval_pair_gains_numpy(f[None, :] + eye_f, m, tables, Kc_yr, Kf_yr)
                qf_em, qg_em = eval_pair_gains_numpy(eye_f, m, tables, Kc_yr, Kf_yr)
                J_plus = ((qf_fp + qg_fp) - plus[None, :] - (qf_em + qg_em)).T  # exact analytical Jacobian of Q^+!
                J_minus = np.diag(rate_loss) + f[:, None] * (Kl_yr / m[None, :])
                J = J_plus - J_minus
                if gamma_top > 0.0:
                    col_sum = J.sum(axis=0)
                    J = J - np.outer(f, col_sum) + gamma_top * eye_f
                imax = int(np.argmax(f))
                inv_dt = 0.0 if rel_n < 5e-2 else (1.0 / dtau)
                A_mat = -J
                A_mat[np.diag_indices(na)] += inv_dt
                rhs = plus_eff - minus
                A_mat[imax, :] = 1.0
                rhs[imax] = 0.0
                try:
                    df = np.linalg.solve(A_mat, rhs)
                    neg = (f + df < -1e-9) & (df < 0.0)
                    alpha_ls = float(np.min(0.98 * (-f[neg] / df[neg]))) if np.any(neg) else 1.0
                    if alpha_ls > 0.5:
                        f_cand = np.maximum(f + alpha_ls * df, 0.0)
                        f_cand /= f_cand.sum()
                        qf_c, qg_c = eval_pair_gains_numpy(f_cand[None, :], m, tables, Kc_yr, Kf_yr)
                        pl_c = qf_c[0] + qg_c[0]
                        mn_c = f_cand * (Kl_yr @ (f_cand / m))
                        sp_c, sm_c = float(pl_c.sum()), float(mn_c.sum())
                        gt_c = (sm_c - sp_c) if (sm_c - sp_c > 1e-12 * sm_c) else 0.0
                        pe_c = pl_c + gt_c * f_cand
                        rel_c = float(np.abs(pe_c - mn_c).sum() / max(float((pe_c + mn_c).sum()), 1e-300))
                        if rel_c < rel_n:
                            f = f_cand
                            dtau = min(dtau * 4.0, 1e24 / (minus0 * YEAR))
                            continue
                except np.linalg.LinAlgError:
                    pass

            f_new = (f + dtau * plus_eff) / (1.0 + dtau * rate_loss)
            f_new = np.maximum(f_new, 0.0)
            f_new /= f_new.sum()
            tv = float(np.abs(f_new - f).sum())
            f = f_new
            dtau = min(dtau * (3.0 if tv < 0.05 else 1.5), 1e24 / (minus0 * YEAR))

        qf_f, qg_f = eval_pair_gains_numpy(f[None, :], m, tables, Kc[None, :], Kf[None, :])
        f_out[c], qf_out[c], qg_out[c] = f, qf_f[0], qg_f[0]
        steps_out[c], rel_out[c], wpop_out[c], stat_out[c] = step, rel_n, wpop, status

    return f_out, qf_out, qg_out, steps_out, rel_out, wpop_out, stat_out


def solve_equilibrium_target(
    gas: GasDisk,
    sizes: SizeGrid,
    vfrag: Union[float, np.ndarray],
    xi: float = 11.0 / 6.0,
    top_boundary: Literal["closed", "outflow"] = "closed",
    tables: Optional[CollisionTables] = None,
    backend: Literal["auto", "openmp", "cuda", "numpy"] = "auto",
    threads: int = 0,
    verbose: bool = True,
) -> TargetResult:
    """Solve coagulation-fragmentation equilibrium `f_eq(R, z)` across all active cells."""
    grid = gas.grid
    if tables is None:
        tables = build_collision_tables(sizes, xi=xi, top_boundary=top_boundary)

    vfrag_2d = resolve_vfrag_2d(vfrag, (grid.nR, grid.nz))
    ii, jj = np.nonzero(grid.active)
    N = int(ii.size)
    na = sizes.na

    R_act = np.ascontiguousarray(grid.R[ii], dtype=np.float64)
    z_act = np.ascontiguousarray(grid.z[jj], dtype=np.float64)
    rho_act = np.ascontiguousarray(gas.rho_g[ii, jj], dtype=np.float64)
    cs2_act = np.ascontiguousarray(gas.cs2[ii, jj], dtype=np.float64)
    uc_act = np.ascontiguousarray(gas.u_c[ii, jj], dtype=np.float64)
    vr_act = np.ascontiguousarray(gas.vr_gas[ii, jj], dtype=np.float64)
    alpha_act = np.ascontiguousarray(gas.alpha_2d[ii, jj], dtype=np.float64)
    vf_act = np.ascontiguousarray(vfrag_2d[ii, jj], dtype=np.float64)
    grav_int = 1 if grid.gravity == "spherical" else 0

    lib = None
    b_name = "numpy"
    if backend != "numpy":
        lib, b_name = get_native_lib(prefer_cuda=(backend in ("auto", "cuda")), verbose=verbose)
        if backend in ("openmp", "cuda") and lib is None:
            raise RuntimeError(f"Requested native backend {backend!r}, but no C++ compiler was available.")

    if lib is not None:
        f_act = np.empty((N, na), dtype=np.float64)
        qf_act = np.empty((N, na), dtype=np.float64)
        qg_act = np.empty((N, na), dtype=np.float64)
        steps_act = np.empty(N, dtype=np.int32)
        rel_act = np.empty(N, dtype=np.float64)
        wpop_act = np.empty(N, dtype=np.float64)
        stat_act = np.empty(N, dtype=np.int32)

        lib.dustrelax_solve_targets(
            N, na, tables.n_pairs,
            gas.Mstar, gas.mu, sizes.rho_s, grav_int,
            1 if b_name == "cuda" else 0, int(threads),
            sizes.a, sizes.mass, tables.large, tables.small, tables.half, tables.overflow,
            tables.g_in_idx.ravel(), tables.g_in_val.ravel(), tables.g_loss_j, tables.g_loss_k,
            tables.f_corr_idx.ravel(), tables.f_corr_val.ravel(), tables.f_loss_j, tables.f_loss_k,
            tables.debris_frac.ravel(),
            R_act, z_act, rho_act, cs2_act, uc_act, vr_act, alpha_act, vf_act,
            f_act.ravel(), qf_act.ravel(), qg_act.ravel(),
            steps_act, rel_act, wpop_act, stat_act,
        )
    else:
        f_act, qf_act, qg_act, steps_act, rel_act, wpop_act, stat_act = _solve_targets_numpy_fallback(
            R_act, z_act, rho_act, cs2_act, uc_act, vr_act, alpha_act, vf_act,
            gas.Mstar, gas.mu, grid.gravity, sizes, tables,
        )

    tot_g = qf_act + qg_act
    phi_act = np.divide(qf_act, tot_g, out=np.zeros_like(qf_act), where=tot_g > 0.0)

    shape3 = (grid.nR, grid.nz, na)
    shape2 = (grid.nR, grid.nz)
    f_eq = np.zeros(shape3, dtype=np.float64)
    phi_eq = np.zeros(shape3, dtype=np.float64)
    q_frag_eq = np.zeros(shape3, dtype=np.float64)
    q_grow_eq = np.zeros(shape3, dtype=np.float64)
    status = np.full(shape2, TargetStatus.INACTIVE, dtype=np.int32)
    steps = np.zeros(shape2, dtype=np.int32)
    rel_net = np.full(shape2, np.nan, dtype=np.float64)
    worst_pop = np.full(shape2, np.nan, dtype=np.float64)

    f_eq[ii, jj] = f_act
    phi_eq[ii, jj] = phi_act
    q_frag_eq[ii, jj] = qf_act
    q_grow_eq[ii, jj] = qg_act
    status[ii, jj] = stat_act
    steps[ii, jj] = steps_act
    rel_net[ii, jj] = rel_act
    worst_pop[ii, jj] = wpop_act

    res = TargetResult(
        f_eq=f_eq,
        phi_eq=phi_eq,
        q_frag_eq=q_frag_eq,
        q_grow_eq=q_grow_eq,
        status=status,
        steps=steps,
        rel_net=rel_net,
        worst_pop=worst_pop,
        xi=float(tables.xi),
        backend_used=b_name,
        top_boundary=tables.top_boundary,
    )
    if verbose:
        print(
            f"[dustrelax.target] Active={N} | converged={res.n_converged} | "
            f"frozen_low_rate={res.n_frozen} | failed={res.n_failed} (backend={b_name})",
            flush=True,
        )
    return res
