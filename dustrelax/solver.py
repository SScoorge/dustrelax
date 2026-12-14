"""Clean, unified 2D axisymmetric dust coagulation-fragmentation-transport relaxation solver.

Core physics highlights:
  - 100% simulation-free inputs: requires only the gas background, grain microphysics, and initial dust budget.
  - Strictly mass-conserving Scharfetter-Gummel finite-volume discretization on arbitrary
    non-uniform `(Re, ze)` grids with full 2D `T(R, z)` and optional `vr_gas(R, z)`.
  - Coordinate-free directional comoving flux-divergence escape rate `Gamma_esc`, Kramers-Moyal
    logarithmic upward growth speed `u_grow`, WKB survival probability `P = exp(-chi)`,
    stopped-cascade target `f* = -d_m[P * bar_F]`, and loss-only collisional turnover clock `nu_i = nu_i^-`.
  - Supports closed boundaries, open advective outflow (with quasi-steady leaking eigenmode
    closure or gain-weighted normalization), and prescribed external inflow.
  - Accelerated in-memory via C++/OpenMP or CUDA (no temporary `.bin` files), with seamless
    fallback to `scipy.sparse.linalg.splu` producing identical mathematical results.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional, Union
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .backend import get_native_lib
from .boundaries import BoundaryConfig, PrescribedInflow
from .budget import (
    BudgetSpec,
    FixedTotalDustMass,
    InitialDustProfile,
    ReferenceColumnDust,
    SteadyInflowEquilibrium,
)
from .constants import BROWN, G, MP, SIGMA_H2, YEAR
from .gas import GasDisk
from .microphysics import (
    CollisionTables,
    SizeGrid,
    bernoulli,
    build_collision_tables,
    epstein_stokes_number,
    eval_pair_gains_numpy,
    resolve_vfrag_2d,
    settling_velocity,
    vrel2_oc07,
)
from .target_solver import TargetResult


@dataclass
class RelaxationResult:
    """Pure physical output of the 2D relaxation solver (zero artificial floors or post-scaling)."""

    eps: np.ndarray                 # (nR, nz, na) converged size-resolved dust-to-gas ratio
    converged: bool                 # True if global total & composition changes met tolerances
    iterations: int                 # Number of Picard iterations performed
    global_hist: np.ndarray         # (it,) max |d ln eps_tot| across all live active cells
    comp_hist: np.ndarray           # (it,) max |d log10(eps_k / eps_tot)| across live active cells
    t_relax: np.ndarray             # (nR, nz, na) collision relaxation timescale 1 / nu_k [s]
    p_survival: np.ndarray          # (nR, nz, na) effective growth survival probability P_k
    f_star: np.ndarray              # (nR, nz, na) local transport-modified target fraction f_k^*
    # Boundary mass-flux ledger (two-sided disc values):
    dust_mass_g: float              # Total two-sided dust mass in domain [g]
    mdot_inner_out: np.ndarray      # (na,) two-sided outward dust loss rate at R_in [g s^-1]
    mdot_outer_out: np.ndarray      # (na,) two-sided outward dust loss rate at R_out [g s^-1]
    mdot_top_out: np.ndarray        # (na,) two-sided outward dust loss rate at z_top [g s^-1]
    mdot_inflow: np.ndarray         # (na,) two-sided external dust inflow rate [g s^-1]
    lambda_loss: float              # Net fractional mass loss rate (Mdot_out - Mdot_in) / M_dust [s^-1]
    backend_used: str = "openmp"
    trap_radii_cm: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def eps_tot(self) -> np.ndarray:
        """Total dust-to-gas ratio `(nR, nz)`."""
        return self.eps.sum(axis=2)

    @property
    def tau_loss_yr(self) -> float:
        """Characteristic global dust depletion timescale `1 / lambda_loss` [yr]."""
        return (1.0 / self.lambda_loss) / YEAR if self.lambda_loss > 0.0 else np.inf

    def sigma_d(self, gas: GasDisk) -> np.ndarray:
        """Two-sided dust surface density `(nR,)` [g cm^-2]."""
        return 2.0 * (self.eps_tot * gas.rho_g * gas.grid.dz_cell[None, :] * gas.grid.active).sum(axis=1)

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            eps=self.eps,
            converged=np.bool_(self.converged),
            iterations=np.int32(self.iterations),
            global_hist=self.global_hist,
            comp_hist=self.comp_hist,
            t_relax=self.t_relax,
            p_survival=self.p_survival,
            f_star=self.f_star,
            dust_mass_g=np.float64(self.dust_mass_g),
            mdot_inner_out=self.mdot_inner_out,
            mdot_outer_out=self.mdot_outer_out,
            mdot_top_out=self.mdot_top_out,
            mdot_inflow=self.mdot_inflow,
            lambda_loss=np.float64(self.lambda_loss),
            backend_used=np.str_(self.backend_used),
            trap_radii_cm=self.trap_radii_cm,
        )


def detect_pressure_traps_and_watersheds(R: np.ndarray, uc_mid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Automatically detect radial convergent traps (du_c/dR < 0) and divergent gap watersheds (du_c/dR > 0).

    Returns
    -------
    traps : (n_traps,) array of trap radii [cm]
    cell_trap_R : (nR,) array assigning each radius `R[i]` to its watershed trap radius (`np.nan` if none).
    """
    traps = []
    watersheds = []
    for i in range(R.size - 1):
        u0, u1 = float(uc_mid[i]), float(uc_mid[i + 1])
        if u0 >= 0.0 and u1 < 0.0 and (u0 - u1) > 0.0:
            r_t = R[i] + (R[i + 1] - R[i]) * (u0 / (u0 - u1))
            traps.append(r_t)
        elif u0 < 0.0 and u1 >= 0.0 and (u1 - u0) > 0.0:
            r_w = R[i] + (R[i + 1] - R[i]) * ((-u0) / (u1 - u0))
            watersheds.append(r_w)

    traps_arr = np.asarray(traps, dtype=np.float64)
    cell_trap = np.full(R.size, np.nan, dtype=np.float64)
    if traps_arr.size == 0:
        return traps_arr, cell_trap
    if traps_arr.size == 1:
        cell_trap[:] = traps_arr[0]
        return traps_arr, cell_trap

    # Partition domain by watersheds (or midpoints if two traps aren't separated by a resolved zero)
    ws_arr = np.asarray(watersheds, dtype=np.float64)
    for i, r_val in enumerate(R):
        # Candidate traps not separated from r_val by a divergent watershed:
        best_r = np.nan
        best_dist = np.inf
        for rt in traps_arr:
            lo, hi = (r_val, rt) if r_val <= rt else (rt, r_val)
            if ws_arr.size > 0 and np.any((ws_arr > lo) & (ws_arr < hi)):
                continue
            d = abs(r_val - rt)
            if d < best_dist:
                best_dist = d
                best_r = rt
        if np.isnan(best_r):
            best_r = traps_arr[int(np.argmin(np.abs(traps_arr - r_val)))]
        cell_trap[i] = best_r
    return traps_arr, cell_trap


def compute_coordinate_free_escape(gas: GasDisk, sizes: SizeGrid) -> np.ndarray:
    """Coordinate-free net transport removal rate `Gamma_esc` on active cells `(N, na)` [s^-1].

    Uses comoving grain drift `w_m = v_m - u_g`, diffusivity `D_m`, and directional comoving
    flux divergence `S_alpha = (sqrt(g) * rho_g)^(-1) d_alpha(sqrt(g) * rho_g * w_{m,alpha})`
    without referencing explicit altitude `z` or searching for pressure trap locations `R_p`.
    """
    grid = gas.grid
    nR, nz = grid.nR, grid.nz
    na = sizes.na
    a = sizes.a
    Om_R = gas.omega_k_mid
    cs_2d = np.sqrt(gas.cs2)
    rg_2d = np.maximum(gas.rho_g, 1e-300)

    st_3d = epstein_stokes_number(
        a[None, None, :], sizes.rho_s, rg_2d[:, :, None], cs_2d[:, :, None], Om_R[:, None, None]
    )
    w1 = (gas.vr_gas[:, :, None] + st_3d * gas.u_c[:, :, None]) / (1.0 + st_3d**2) - gas.vr_gas[:, :, None]
    w2 = settling_velocity(st_3d, Om_R[:, None, None], grid.R[:, None, None], grid.z[None, :, None], gravity=grid.gravity)
    D_3d = (gas.alpha_2d[:, :, None] * gas.cs2[:, :, None] / Om_R[:, None, None]) / (1.0 + st_3d**2)

    # --- Axis 1 (R): S_R = (R * rho_g)^(-1) d_R(R * rho_g * w_R) ---
    G1 = np.zeros((nR, nz, na), dtype=np.float64)
    R = grid.R
    for j in range(nz):
        idx_j = np.nonzero(grid.active[:, j])[0]
        if idx_j.size < 2:
            continue
        splits = np.where(np.diff(idx_j) != 1)[0] + 1
        for run in np.split(idx_j, splits):
            if run.size < 2:
                continue
            eo = 2 if run.size >= 3 else 1
            Rj = R[run]
            rg_j = rg_2d[run, j]
            w1_j = w1[run, j, :]
            D1_j = D_3d[run, j, :]
            S1 = np.gradient((Rj * rg_j)[:, None] * w1_j, Rj, axis=0, edge_order=eo) / (Rj * rg_j)[:, None]
            ln_rg = np.log(rg_j)
            d1_ln = np.gradient(ln_rg, Rj, edge_order=eo)[:, None]
            d2_ln = np.gradient(d1_ln[:, 0], Rj, edge_order=eo)[:, None]
            kappa1_sq = np.maximum(d2_ln, d1_ln**2)
            G1[run, j, :] = np.where(
                S1 < 0.0,
                np.maximum(-S1 - 2.0 * D1_j * (S1**2) / np.maximum(w1_j**2, 1e-300), 0.0),
                np.maximum(S1 - 2.0 * D1_j * kappa1_sq, 0.0),
            )

    # --- Axis 2 (z): finite-volume face divergence across cell faces ze[0..nz_i] ---
    G2 = np.zeros((nR, nz, na), dtype=np.float64)
    for i in range(nR):
        nz_i = int(grid.active[i].sum())
        if nz_i < 2:
            continue
        rg_i = rg_2d[i, :nz_i]
        w2_i = w2[i, :nz_i, :]
        D2_i = D_3d[i, :nz_i, :]
        dz_i = grid.dz_cell[:nz_i]
        z_i = grid.z[:nz_i]
        ze_i = grid.ze[: nz_i + 1]

        flux_cell = rg_i[:, None] * w2_i
        flux_faces = np.zeros((nz_i + 1, na), dtype=np.float64)
        alpha_f = ((ze_i[1:nz_i] - z_i[:-1]) / np.maximum(z_i[1:] - z_i[:-1], 1e-300))[:, None]
        flux_faces[1:nz_i] = (1.0 - alpha_f) * flux_cell[:-1] + alpha_f * flux_cell[1:]
        if nz_i >= 3:
            extrap = (ze_i[nz_i] - ze_i[nz_i - 1]) / max(ze_i[nz_i - 1] - ze_i[nz_i - 2], 1e-300)
            flux_faces[nz_i] = flux_faces[nz_i - 1] + extrap * (flux_faces[nz_i - 1] - flux_faces[nz_i - 2])
        else:
            flux_faces[nz_i] = flux_cell[-1]

        S2 = (flux_faces[1:] - flux_faces[:-1]) / (rg_i * dz_i)[:, None]
        ln_rg_z = np.log(rg_i)
        d1_lnz = np.gradient(ln_rg_z, z_i, edge_order=1)[:, None]
        d2_lnz = np.gradient(d1_lnz[:, 0], z_i, edge_order=1)[:, None]
        kappa2_sq = np.maximum(d2_lnz, d1_lnz**2)

        G2[i, :nz_i, :] = np.where(
            S2 < 0.0,
            np.maximum(-S2 - 2.0 * D2_i * (S2**2) / np.maximum(w2_i**2, 1e-300), 0.0),
            np.maximum(S2 - 2.0 * D2_i * kappa2_sq, 0.0),
        )

    ii, jj = np.nonzero(grid.active)
    G_tot = G1[ii, jj, :] + G2[ii, jj, :]
    G_tot[:, 0] = 0.0
    return np.ascontiguousarray(G_tot, dtype=np.float64)


def _resolve_inflow_profile(spec: PrescribedInflow, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    raw = spec.eps_boundary(z, a) if callable(spec.eps_boundary) else np.asarray(spec.eps_boundary, dtype=np.float64)
    if raw.ndim == 1 and raw.shape == (a.size,):
        return np.broadcast_to(raw[None, :], (z.size, a.size)).copy()
    if raw.shape == (z.size, a.size):
        return raw.copy()
    raise ValueError(f"PrescribedInflow eps_boundary shape {raw.shape} != ({z.size}, {a.size})")


def solve_relaxation(
    gas: GasDisk,
    sizes: SizeGrid,
    target: TargetResult,
    vfrag: Union[float, np.ndarray],
    boundary: BoundaryConfig = BoundaryConfig(inner="advective_outflow"),
    budget: BudgetSpec = InitialDustProfile(0.01, open_closure="leaking_eigenmode"),
    tables: Optional[CollisionTables] = None,
    monotone_survival: bool = True,
    trap_radii: Optional[np.ndarray] = None,
    subz_quad_order: int = 8,
    ct: float = 1.0,
    nit: int = 800,
    tol: float = 1e-4,
    comp_tol: float = 1e-4,
    damp: float = 0.5,
    init_eps: Optional[np.ndarray] = None,
    backend: Literal["auto", "openmp", "cuda", "numpy"] = "auto",
    threads: int = 0,
    adaptive_coag: bool = True,
    use_anderson: bool = False,
    warmstart_scalar: bool = True,
    check_global: bool = True,
    verbose: bool = True,
    callback: Optional[Callable[[int, np.ndarray, float, float], None]] = None,
) -> RelaxationResult:
    """Solve the steady / quasi-steady 2D axisymmetric dust relaxation system (`Prg_noBM`)."""
    grid = gas.grid
    if tables is None:
        tables = build_collision_tables(
            sizes, xi=target.xi, top_boundary=getattr(target, "top_boundary", "closed")
        )

    nR, nz = grid.nR, grid.nz
    na = sizes.na
    a = sizes.a
    m = sizes.mass
    vfrag_2d = resolve_vfrag_2d(vfrag, (nR, nz))

    idx = -np.ones((nR, nz), dtype=np.int32)
    N = grid.n_active
    idx[grid.active] = np.arange(N, dtype=np.int32)
    ii, jj = np.nonzero(grid.active)

    rho = gas.rho_g[ii, jj]
    cs2_c = gas.cs2[ii, jj]
    cs_c = np.sqrt(cs2_c)
    alpha_c = gas.alpha_2d[ii, jj]
    uc_c = gas.u_c[ii, jj]
    vr_c = gas.vr_gas[ii, jj]
    vf_c = vfrag_2d[ii, jj]

    Om_R = gas.omega_k_mid
    Om_c = Om_R[ii]
    vol = grid.annulus_area[ii] * grid.dz_cell[jj]
    wr = vol * rho  # single-hemisphere gas mass per cell [g]

    st = epstein_stokes_number(a[None, :], sizes.rho_s, rho[:, None], cs_c[:, None], Om_c[:, None])

    # ---- 1. Build 5-point Scharfetter-Gummel transport operator on arbitrary (Re, ze) ----
    D_base = np.zeros((na, N), dtype=np.float64)
    L_Z = np.zeros((na, N), dtype=np.float64)
    U_Z = np.zeros((na, N), dtype=np.float64)
    L_R = np.zeros((na, N), dtype=np.float64)
    U_R = np.zeros((na, N), dtype=np.float64)
    lr_idx = np.full(N, -1, dtype=np.int32)
    ur_idx = np.full(N, -1, dtype=np.int32)

    # Contiguous vertical segments in lexicographic active ordering:
    seg_starts = [0]
    for p_i in range(1, N):
        if ii[p_i] != ii[p_i - 1] or jj[p_i] != jj[p_i - 1] + 1:
            seg_starts.append(p_i)
    seg_starts.append(N)
    seg_ptr = np.asarray(seg_starts, dtype=np.int32)
    n_seg = int(seg_ptr.size - 1)

    faces_sparse = []

    # Radial interior faces
    mR = grid.active[:-1] & grid.active[1:]
    fi, fj = np.nonzero(mR)
    if fi.size > 0:
        p, q = idx[fi, fj], idx[fi + 1, fj]
        ur_idx[p] = q
        lr_idx[q] = p
        rf = np.sqrt(gas.rho_g[fi, fj] * gas.rho_g[fi + 1, fj])
        cf = 0.5 * (gas.cs2[fi, fj] + gas.cs2[fi + 1, fj])
        af = 0.5 * (gas.alpha_2d[fi, fj] + gas.alpha_2d[fi + 1, fj])
        Of = np.sqrt(G * gas.Mstar / grid.Re[fi + 1]**3)
        dx = grid.R[fi + 1] - grid.R[fi]
        dz_f = grid.dz_cell[fj]
        stf = epstein_stokes_number(a[None, :], sizes.rho_s, rf[:, None], np.sqrt(cf)[:, None], Of[:, None])
        uf = (gas.rho_g[fi + 1, fj] * gas.cs2[fi + 1, fj] - gas.rho_g[fi, fj] * gas.cs2[fi, fj]) / dx / (rf * Of)
        vrf = 0.5 * (gas.vr_gas[fi, fj] + gas.vr_gas[fi + 1, fj])
        w = (vrf[:, None] + stf * uf[:, None]) / (1.0 + stf**2)
        Df = af[:, None] * cf[:, None] / Of[:, None] / (1.0 + stf**2)
        C = (2.0 * np.pi * grid.Re[fi + 1] * dz_f * rf)[:, None] * Df / dx[:, None]
        Pe = w * dx[:, None] / Df
        bm, bp = C * bernoulli(-Pe), C * bernoulli(Pe)
        # bm, bp have shape (n_faces_R, na) -> transpose to (na, n_faces_R)
        np.add.at(D_base, (slice(None), p), bm.T)
        np.add.at(D_base, (slice(None), q), bp.T)
        U_R[:, p] = -bp.T
        L_R[:, q] = -bm.T
        faces_sparse.append((p, q, bm, bp))

    # Vertical interior faces (note: q == p + 1 identically!)
    mZ = grid.active[:, :-1] & grid.active[:, 1:]
    fi, fj = np.nonzero(mZ)
    if fi.size > 0:
        p, q = idx[fi, fj], idx[fi, fj + 1]
        assert np.all(q == p + 1), "Active vertical neighbors must be contiguous in lexicographic order."
        rf = np.sqrt(gas.rho_g[fi, fj] * gas.rho_g[fi, fj + 1])
        cf = 0.5 * (gas.cs2[fi, fj] + gas.cs2[fi, fj + 1])
        af = 0.5 * (gas.alpha_2d[fi, fj] + gas.alpha_2d[fi, fj + 1])
        zf = grid.ze[fj + 1]
        dz_c = grid.z[fj + 1] - grid.z[fj]
        area_f = grid.annulus_area[fi]
        stf = epstein_stokes_number(a[None, :], sizes.rho_s, rf[:, None], np.sqrt(cf)[:, None], Om_R[fi][:, None])
        w = settling_velocity(stf, Om_R[fi][:, None], grid.R[fi][:, None], zf[:, None], gravity=grid.gravity)
        Df = af[:, None] * cf[:, None] / Om_R[fi][:, None] / (1.0 + stf**2)
        C = (area_f * rf)[:, None] * Df / dz_c[:, None]
        Pe = w * dz_c[:, None] / Df
        bm, bp = C * bernoulli(-Pe), C * bernoulli(Pe)
        np.add.at(D_base, (slice(None), p), bm.T)
        np.add.at(D_base, (slice(None), q), bp.T)
        U_Z[:, p] = -bp.T
        L_Z[:, q] = -bm.T
        faces_sparse.append((p, q, bm, bp))

    # ---- Boundary Conditions (inner, outer, top) ----
    rhs_inflow = np.zeros((N, na), dtype=np.float64)
    in_outflow_coeff = np.zeros((N, na), dtype=np.float64)
    out_outflow_coeff = np.zeros((N, na), dtype=np.float64)
    top_outflow_coeff = np.zeros((N, na), dtype=np.float64)

    # Inner radial boundary R = Re[0]
    if boundary.inner != "closed":
        in_mask = ii == 0
        p_in = np.nonzero(in_mask)[0]
        if p_in.size > 0:
            vR_in = (vr_c[in_mask][:, None] + st[in_mask] * uc_c[in_mask][:, None]) / (1.0 + st[in_mask]**2)
            arho_in = (2.0 * np.pi * grid.Re[0] * grid.dz_cell[jj[in_mask]] * rho[in_mask])[:, None]
            allow_out = boundary.inner == "advective_outflow" or (
                isinstance(boundary.inner, PrescribedInflow) and boundary.inner.allow_outflow
            )
            if allow_out:
                c_out = arho_in * np.maximum(-vR_in, 0.0)
                in_outflow_coeff[p_in] = c_out
                D_base[:, p_in] += c_out.T
            if isinstance(boundary.inner, PrescribedInflow):
                eps_b = _resolve_inflow_profile(boundary.inner, grid.z, a)[jj[in_mask]]
                rhs_inflow[p_in] += arho_in * np.maximum(vR_in, 0.0) * eps_b

    # Outer radial boundary R = Re[-1]
    if boundary.outer != "closed":
        out_mask = ii == (nR - 1)
        p_out = np.nonzero(out_mask)[0]
        if p_out.size > 0:
            vR_out = (vr_c[out_mask][:, None] + st[out_mask] * uc_c[out_mask][:, None]) / (1.0 + st[out_mask]**2)
            arho_out = (2.0 * np.pi * grid.Re[-1] * grid.dz_cell[jj[out_mask]] * rho[out_mask])[:, None]
            allow_out = boundary.outer == "advective_outflow" or (
                isinstance(boundary.outer, PrescribedInflow) and boundary.outer.allow_outflow
            )
            if allow_out:
                c_out = arho_out * np.maximum(vR_out, 0.0)
                out_outflow_coeff[p_out] = c_out
                D_base[:, p_out] += c_out.T
            if isinstance(boundary.outer, PrescribedInflow):
                eps_b = _resolve_inflow_profile(boundary.outer, grid.z, a)[jj[out_mask]]
                rhs_inflow[p_out] += arho_out * np.maximum(-vR_out, 0.0) * eps_b

    # Top boundary
    if boundary.top == "advective_outflow":
        is_top = (jj == nz - 1) | (~grid.active[ii, np.minimum(jj + 1, nz - 1)])
        p_top = np.nonzero(is_top)[0]
        if p_top.size > 0:
            zf_top = grid.ze[jj[p_top] + 1]
            vz_top = settling_velocity(
                st[p_top], Om_c[p_top][:, None], grid.R[ii[p_top]][:, None], zf_top[:, None], gravity=grid.gravity
            )
            arho_top = (grid.annulus_area[ii[p_top]] * rho[p_top])[:, None]
            c_out = arho_top * np.maximum(vz_top, 0.0)
            top_outflow_coeff[p_top] = c_out
            D_base[:, p_top] += c_out.T

    # Lazy CSC fallback builder (only built if backend == 'numpy' or BiCGSTAB ever flags a bin)
    tm_csc_cache: Optional[list[sp.csc_matrix]] = None

    def get_tm_csc() -> list[sp.csc_matrix]:
        nonlocal tm_csc_cache
        if tm_csc_cache is not None:
            return tm_csc_cache
        rows_l, cols_l, vals_l = [], [], []
        for p_, q_, bm_, bp_ in faces_sparse:
            rows_l.append(np.concatenate([p_, p_, q_, q_]))
            cols_l.append(np.concatenate([p_, q_, q_, p_]))
            vals_l.append(np.concatenate([bm_, -bp_, bp_, -bm_], axis=0))
        tot_out_diag = in_outflow_coeff + out_outflow_coeff + top_outflow_coeff
        if np.any(tot_out_diag > 0):
            p_all = np.arange(N, dtype=np.int32)
            rows_l.append(p_all)
            cols_l.append(p_all)
            vals_l.append(tot_out_diag)
        if rows_l:
            r_cat = np.concatenate(rows_l)
            c_cat = np.concatenate(cols_l)
            v_cat = np.concatenate(vals_l, axis=0)
            tm_csc_cache = [sp.csc_matrix((v_cat[:, k], (r_cat, c_cat)), shape=(N, N)) for k in range(na)]
        else:
            tm_csc_cache = [sp.csc_matrix((N, N), dtype=np.float64) for _ in range(na)]
        return tm_csc_cache

    # ---- 2. Closed-Box Target Reference & Coordinate-Free Escape Rate ----
    f_eq = target.f_eq[ii, jj].copy()
    empty = f_eq.sum(axis=1) <= 0.0
    if np.any(empty):
        f_eq[empty, 0] = 1.0
    f_eq /= f_eq.sum(axis=1, keepdims=True)
    fg_eq_ref = target.q_frag_eq[ii, jj].copy()
    cg_eq_ref = target.q_grow_eq[ii, jj].copy()
    is_conv_mask = target.status[ii, jj] == 1

    # Load native backend (or pure-NumPy fallback)
    lib = None
    b_name = "numpy"
    if backend != "numpy":
        lib, b_name = get_native_lib(prefer_cuda=(backend in ("auto", "cuda")), verbose=verbose)
        if backend in ("openmp", "cuda") and lib is None:
            raise RuntimeError(f"Requested native backend {backend!r}, but no C++ compiler was available.")

    R_act = np.ascontiguousarray(grid.R[ii], dtype=np.float64)
    z_act = np.ascontiguousarray(grid.z[jj], dtype=np.float64)
    rho_act = np.ascontiguousarray(rho, dtype=np.float64)
    cs2_act = np.ascontiguousarray(cs2_c, dtype=np.float64)
    uc_act = np.ascontiguousarray(uc_c, dtype=np.float64)
    vr_act = np.ascontiguousarray(vr_c, dtype=np.float64)
    alpha_act = np.ascontiguousarray(alpha_c, dtype=np.float64)
    vf_act = np.ascontiguousarray(vf_c, dtype=np.float64)
    grav_int = 1 if grid.gravity == "spherical" else 0

    if lib is not None:
        dummy_num = np.empty((N, na), dtype=np.float64)
        u_grow_unit_eq = np.empty((N, na), dtype=np.float64)
        dummy_qfg = np.empty((N, na), dtype=np.float64)
        dummy_qcg = np.empty((N, na), dtype=np.float64)
        f_eq_c = np.ascontiguousarray(f_eq, dtype=np.float64)
        lib.dustrelax_eval_step_rates(
            N, na, tables.n_pairs,
            gas.Mstar, gas.mu, sizes.rho_s, grav_int,
            1 if b_name == "cuda" else 0, int(threads),
            a, m, tables.large, tables.small, tables.half, tables.overflow,
            tables.g_in_idx.ravel(), tables.g_in_val.ravel(), tables.g_loss_j, tables.g_loss_k,
            tables.f_corr_idx.ravel(), tables.f_corr_val.ravel(), tables.f_loss_j, tables.f_loss_k,
            tables.debris_frac.ravel(),
            R_act, z_act, rho_act, cs2_act, uc_act, vr_act, alpha_act, vf_act,
            f_eq_c.ravel(),
            None,
            dummy_num.ravel(), u_grow_unit_eq.ctypes.data, dummy_qfg.ravel(), dummy_qcg.ravel(),
        )
        if np.all(fg_eq_ref == 0.0) and np.all(cg_eq_ref == 0.0):
            fg_eq_ref = dummy_qfg.copy()
            cg_eq_ref = dummy_qcg.copy()
        saved_unit_num_eq = dummy_num / rho[:, None]
        nu_hat_eq = np.maximum(saved_unit_num_eq, 1e-300)
        del dummy_num, dummy_qfg, dummy_qcg
        np_K_loss = np_U_km = np_Kc_pair = np_Kf_pair = None
        if b_name != "cuda" and (N * tables.n_pairs <= 350_000_000):
            Kc64_cache = np.empty((N, tables.n_pairs), dtype=np.float64)
            Kf64_cache = np.empty((N, tables.n_pairs), dtype=np.float64)
            lib.dustrelax_precompute_pairs(
                N, na, tables.n_pairs,
                gas.Mstar, gas.mu, sizes.rho_s, grav_int, int(threads),
                a, m, tables.large, tables.small, tables.half, tables.overflow,
                R_act, z_act, rho_act, cs2_act, uc_act, vr_act, alpha_act, vf_act,
                Kc64_cache.ravel(), Kf64_cache.ravel(),
            )
        else:
            Kc64_cache = Kf64_cache = None
    else:
        # Pure-NumPy precomputation of per-cell collision matrices
        mfp = gas.mu * MP / (rho * SIGMA_H2)
        s_eddy = 1.0 / np.sqrt(np.maximum(alpha_c * cs_c / Om_c / mfp, 1e-300))
        vR_all = (vr_c[:, None] + st * uc_c[:, None]) / (1.0 + st**2)
        vphi_all = (Om_c * R_act)[:, None] + uc_c[:, None] / (2.0 * (1.0 + st**2))
        vz_all = settling_velocity(st, Om_c[:, None], R_act[:, None], z_act[:, None], gravity=grid.gravity)
        brown_mat = BROWN * gas.mu * (m[:, None] + m[None, :]) / (m[:, None] * m[None, :])
        xsec_mat = np.pi * (a[:, None] + a[None, :])**2

        ov_mat = np.zeros((na, na), dtype=np.float64)
        ov_mat[tables.large, tables.small] = tables.overflow
        half_tril = np.tril(np.ones((na, na), dtype=np.float64))
        np.fill_diagonal(half_tril, 0.5)
        km_tril = half_tril * (1.0 - ov_mat) * np.log1p(np.minimum(m[None, :] / m[:, None], 1.0)) * xsec_mat / m[None, :]

        np_K_loss = np.empty((N, na, na), dtype=np.float64)
        np_U_km = np.empty((N, na, na), dtype=np.float64)
        np_Kc_pair = np.empty((N, tables.n_pairs), dtype=np.float64)
        np_Kf_pair = np.empty((N, tables.n_pairs), dtype=np.float64)
        saved_unit_num_eq = np.empty((N, na), dtype=np.float64)
        u_grow_unit_eq = np.empty((N, na), dtype=np.float64)
        f_over_m_eq = f_eq / m[None, :]

        for c0 in range(0, N, 400):
            sl = slice(c0, min(c0 + 400, N))
            dv2 = alpha_c[sl, None, None] * cs2_c[sl, None, None] * vrel2_oc07(st[sl, :, None], st[sl, None, :], s_eddy[sl, None, None])
            dv2 += brown_mat[None] * cs2_c[sl, None, None]
            dv2 += (vz_all[sl, :, None] - vz_all[sl, None, :])**2
            dv2 += (vR_all[sl, :, None] - vR_all[sl, None, :])**2
            dv2 += (vphi_all[sl, :, None] - vphi_all[sl, None, :])**2
            dv = np.sqrt(dv2)
            x2 = np.where(dv2 > 0.0, 1.5 * vf_c[sl, None, None]**2 / dv2, 1e30)
            x2_c = np.minimum(x2, 700.0)
            pf = np.where(x2 < 700.0, (1.0 + x2_c) * np.exp(-x2_c), 0.0)
            pg = np.where(x2 < 700.0, -np.expm1(np.log1p(x2_c) - x2_c), 1.0)
            Kg_mat = dv * pg * tables.loss_growth_w[None]
            Kf_mat = dv * pf * tables.loss_frag_w[None]
            np_K_loss[sl] = Kg_mat + Kf_mat
            np_U_km[sl] = dv * pg * km_tril[None]
            saved_unit_num_eq[sl] = np.matmul(np_K_loss[sl], f_over_m_eq[sl, :, None])[:, :, 0]
            u_grow_unit_eq[sl] = np.matmul(np_U_km[sl], f_eq[sl, :, None])[:, :, 0]
            kc_p = (xsec_mat[None] * dv * pg)[:, tables.large, tables.small]
            kc_p[:, tables.overflow == 1] = 0.0
            np_Kc_pair[sl] = kc_p
            np_Kf_pair[sl] = (xsec_mat[None] * dv * pf)[:, tables.large, tables.small]

        if np.all(fg_eq_ref == 0.0) and np.all(cg_eq_ref == 0.0):
            fg_eq_ref, cg_eq_ref = eval_pair_gains_numpy(f_eq, m, tables, np_Kc_pair, np_Kf_pair)
        nu_hat_eq = np.maximum(saved_unit_num_eq, 1e-300)

    f_stick_eq = np.where(is_conv_mask[:, None], np.maximum(f_eq - fg_eq_ref / nu_hat_eq, 0.0), f_eq)
    is_conv_arr = np.broadcast_to(is_conv_mask[:, None].astype(np.float64), (N, na)).copy()
    gamma_esc = compute_coordinate_free_escape(gas, sizes)

    # Diagnostic pressure-trap locations (reported in RelaxationResult.trap_radii_cm; not used by solver!)
    if trap_radii is None:
        traps_found, _ = detect_pressure_traps_and_watersheds(grid.R, gas.u_c[:, 0])
    else:
        traps_found = np.asarray(trap_radii, dtype=np.float64)

    # ---- 3. Budget & Initial Condition ----
    open_closure = "none"
    radial_scale_1d = np.ones(nR, dtype=np.float64)
    target_mass_g: Optional[float] = None

    if isinstance(budget, InitialDustProfile):
        target_mass_g, e1d = budget.resolve_mass_and_radial_profile(gas)
        mean_e = max(float(np.mean(e1d[e1d > 0])), 1e-300) if np.any(e1d > 0) else 1.0
        radial_scale_1d = e1d / mean_e
        open_closure = budget.open_closure
        def normalise(s_: np.ndarray) -> np.ndarray:
            cur_m = 2.0 * float((s_ * wr[:, None]).sum())
            return s_ * (target_mass_g / max(cur_m, 1e-300))
    elif isinstance(budget, FixedTotalDustMass):
        target_mass_g = float(budget.mass_g)
        open_closure = budget.open_closure
        def normalise(s_: np.ndarray) -> np.ndarray:
            cur_m = 2.0 * float((s_ * wr[:, None]).sum())
            return s_ * (target_mass_g / max(cur_m, 1e-300))
    elif isinstance(budget, ReferenceColumnDust):
        i_norm = int(np.argmin(np.abs(grid.R - budget.R_norm)))
        col_mask = ii == i_norm
        if not np.any(col_mask):
            raise ValueError(f"No active cells at normalization radius R={budget.R_norm}")
        open_closure = budget.open_closure
        dz_col = grid.dz_cell[jj[col_mask]]
        rho_col = rho[col_mask]
        def normalise(s_: np.ndarray) -> np.ndarray:
            cur_sig = 2.0 * float((s_[col_mask] * (rho_col * dz_col)[:, None]).sum())
            return s_ * (budget.sigma_d / max(cur_sig, 1e-300))
    elif isinstance(budget, SteadyInflowEquilibrium):
        if not boundary.has_external_inflow:
            raise ValueError("SteadyInflowEquilibrium requires at least one PrescribedInflow boundary.")
        open_closure = "none"
        def normalise(s_: np.ndarray) -> np.ndarray:
            return s_
    else:
        raise TypeError(f"Unsupported budget specification: {type(budget)}")

    if not boundary.has_open_loss:
        open_closure = "gain_norm" if open_closure == "leaking_eigenmode" else open_closure

    if init_eps is not None:
        ie = np.asarray(init_eps, dtype=np.float64)
        sol = np.maximum(ie[ii, jj] if ie.shape == (nR, nz, na) else ie, 1e-300).copy()
    else:
        # Simulation-free classical vertical settling-diffusion initial guess
        Hg_c = cs_c / Om_c
        Hd2 = Hg_c[:, None]**2 * alpha_c[:, None] / (alpha_c[:, None] + st)
        ln0 = -0.5 * z_act[:, None]**2 * (1.0 / Hd2 - 1.0 / Hg_c[:, None]**2)
        f_mid = f_eq[jj == 0].mean(axis=0) if np.any(jj == 0) else f_eq.mean(axis=0)
        f_mid = np.maximum(f_mid, 1e-30)
        f_mid /= f_mid.sum()
        sol = (radial_scale_1d[ii, None] * f_mid[None, :]) * np.exp(np.clip(ln0, -700.0, 50.0))
        if isinstance(budget, SteadyInflowEquilibrium):
            sol *= budget.init_eps / max(float(sol.sum(axis=1).mean()), 1e-300)
        else:
            sol = normalise(np.maximum(sol, 1e-300))

    # ---- 4. Whole-Loop Native C++ Engine (or Python Loop Fallback) ----
    tot_out_coeff = in_outflow_coeff + out_outflow_coeff + top_outflow_coeff

    if lib is not None and Kc64_cache is not None and callback is None:
        if isinstance(budget, (InitialDustProfile, FixedTotalDustMass)):
            norm_mode_int = 1
            norm_val_f = float(target_mass_g)
            col_w_arr = np.zeros(N, dtype=np.float64)
        elif isinstance(budget, ReferenceColumnDust):
            norm_mode_int = 2
            norm_val_f = float(budget.sigma_d)
            col_w_arr = np.zeros(N, dtype=np.float64)
            col_w_arr[col_mask] = 2.0 * rho_col * dz_col
        else:
            norm_mode_int = 0
            norm_val_f = 0.0
            col_w_arr = np.zeros(N, dtype=np.float64)

        oc_map = {"none": 0, "gain_norm": 1, "leaking_eigenmode": 2}
        oc_int = oc_map.get(open_closure, 0)
        subz_w_c = np.ones(1, dtype=np.float64)

        sol_c = np.ascontiguousarray(sol, dtype=np.float64)
        tc_c = np.empty((N, na), dtype=np.float64)
        P_c = np.empty((N, na), dtype=np.float64)
        ft_c = np.empty((N, na), dtype=np.float64)
        gh_c = np.zeros(int(nit), dtype=np.float64)
        ch_c = np.zeros(int(nit), dtype=np.float64)
        it_out = np.zeros(1, dtype=np.int32)
        conv_out = np.zeros(1, dtype=np.int32)
        pevals_out = np.zeros(1, dtype=np.int32)

        lib.dustrelax_solve_relaxation_loop(
            N, na, tables.n_pairs, n_seg, 1, int(nit),
            float(tol), float(comp_tol), float(damp), float(ct),
            norm_mode_int, norm_val_f, oc_int,
            1 if monotone_survival else 0,
            1 if adaptive_coag else 0,
            1 if use_anderson else 0,
            1 if (warmstart_scalar and init_eps is None) else 0,
            int(threads),
            m, tables.large, tables.small,
            tables.g_in_idx.ravel(), tables.g_in_val.ravel(), tables.g_loss_j, tables.g_loss_k,
            tables.f_corr_idx.ravel(), tables.f_corr_val.ravel(), tables.f_loss_j, tables.f_loss_k,
            tables.debris_frac.ravel(),
            rho_act, np.ascontiguousarray(wr, dtype=np.float64), col_w_arr,
            Kc64_cache.ravel(), Kf64_cache.ravel(),
            np.ascontiguousarray(f_eq, dtype=np.float64).ravel(),
            np.ascontiguousarray(f_stick_eq, dtype=np.float64).ravel(),
            np.ascontiguousarray(nu_hat_eq, dtype=np.float64).ravel(),
            is_conv_arr.ravel(),
            subz_w_c, gamma_esc.ravel(),
            seg_ptr, lr_idx, ur_idx,
            D_base.ravel(), L_Z.ravel(), U_Z.ravel(), L_R.ravel(), U_R.ravel(),
            np.ascontiguousarray(rhs_inflow, dtype=np.float64).ravel(),
            np.ascontiguousarray(tot_out_coeff, dtype=np.float64).ravel(),
            sol_c.ravel(), tc_c.ravel(), P_c.ravel(), ft_c.ravel(),
            gh_c, ch_c, it_out, conv_out, pevals_out,
        )

        sol = sol_c
        tc = tc_c
        P = P_c
        ft = ft_c
        it_final = int(it_out[0])
        converged = bool(conv_out[0] == 1)
        global_hist = gh_c[:it_final]
        comp_hist = ch_c[:it_final]
        if verbose:
            print(
                f"  [dustrelax] {'CONVERGED' if converged else 'MAX_IT'} in {it_final} steps "
                f"(equiv full pair passes={int(pevals_out[0])}/{it_final}, "
                f"dln={global_hist[-1]:.2e}, dcomp={comp_hist[-1]:.2e})",
                flush=True,
            )
    else:
        global_hist_l, comp_hist_l = [], []
        nu_minus = np.empty((N, na), dtype=np.float64)
        u_grow_unit_cur = np.empty((N, na), dtype=np.float64)
        q_fg_cur = np.empty((N, na), dtype=np.float64)
        q_cg_cur = np.empty((N, na), dtype=np.float64)
        conv_flags = np.empty(na, dtype=np.int32)
        converged = False
        in_stage1_py = bool(warmstart_scalar and init_eps is None)
        in_polish_py = not in_stage1_py
        q_in_tot_py = rhs_inflow.sum(axis=1)
        dln_m_steps = np.diff(np.log(m))[None, :]

        for it in range(int(nit)):
            etot = np.maximum(sol.sum(axis=1), 1e-300)
            comp_old = sol / etot[:, None]
            rg_et = rho[:, None] * etot[:, None]

            if not in_stage1_py:
                if lib is not None:
                    if Kc64_cache is not None:
                        lib.dustrelax_eval_cached_rates(
                            N, na, tables.n_pairs, int(threads),
                            m, tables.large, tables.small,
                            tables.g_in_idx.ravel(), tables.g_in_val.ravel(), tables.g_loss_j, tables.g_loss_k,
                            tables.f_corr_idx.ravel(), tables.f_corr_val.ravel(), tables.f_loss_j, tables.f_loss_k,
                            tables.debris_frac.ravel(),
                            rho_act, Kc64_cache.ravel(), Kf64_cache.ravel(),
                            np.ascontiguousarray(sol, dtype=np.float64).ravel(),
                            nu_minus.ravel(), u_grow_unit_cur.ravel(), q_fg_cur.ravel(), q_cg_cur.ravel(),
                        )
                    else:
                        lib.dustrelax_eval_step_rates(
                            N, na, tables.n_pairs,
                            gas.Mstar, gas.mu, sizes.rho_s, grav_int,
                            1 if b_name == "cuda" else 0, int(threads),
                            a, m, tables.large, tables.small, tables.half, tables.overflow,
                            tables.g_in_idx.ravel(), tables.g_in_val.ravel(), tables.g_loss_j, tables.g_loss_k,
                            tables.f_corr_idx.ravel(), tables.f_corr_val.ravel(), tables.f_loss_j, tables.f_loss_k,
                            tables.debris_frac.ravel(),
                            R_act, z_act, rho_act, cs2_act, uc_act, vr_act, alpha_act, vf_act,
                            np.ascontiguousarray(sol, dtype=np.float64).ravel(),
                            None,
                            nu_minus.ravel(), u_grow_unit_cur.ctypes.data, q_fg_cur.ravel(), q_cg_cur.ravel(),
                        )
                    nu_minus /= ct
                else:
                    n_dens = sol * rho[:, None] / m[None, :]
                    nu_minus = np.matmul(np_K_loss, n_dens[:, :, None])[:, :, 0] / ct
                    u_grow_unit_cur = np.matmul(np_U_km, comp_old[:, :, None])[:, :, 0]
                    q_fg_cur, q_cg_cur = eval_pair_gains_numpy(comp_old, m, tables, np_Kc_pair, np_Kf_pair)

            ug_unit_use = u_grow_unit_eq if in_stage1_py else u_grow_unit_cur
            u_grow = np.maximum(rg_et * ug_unit_use, 1e-300)
            kn = gamma_esc / u_grow
            kn[:, 0] = 0.0
            chi = np.zeros((N, na), dtype=np.float64)
            chi[:, 1:] = np.cumsum(0.5 * (kn[:, :-1] + kn[:, 1:]) * dln_m_steps, axis=1)
            P = np.where(chi < 700.0, np.exp(-np.minimum(chi, 700.0)), 0.0)
            P[:, 0] = 1.0

            if in_stage1_py:
                f_tilde = f_eq
            else:
                g_frag = q_fg_cur / nu_hat_eq
                g_stick = q_cg_cur / nu_hat_eq
                g_stick_pre = P * np.minimum(g_stick, f_stick_eq) + (1.0 - P) * f_stick_eq
                f_tilde_raw = np.where(is_conv_mask[:, None], np.maximum(g_stick_pre + g_frag, 0.0), f_eq)
                ft_sum = f_tilde_raw.sum(axis=1, keepdims=True)
                f_tilde = np.where(ft_sum > 1e-300, f_tilde_raw / np.maximum(ft_sum, 1e-300), f_eq)

            bar_F = np.cumsum(f_tilde[:, ::-1], axis=1)[:, ::-1]
            F_star = P * bar_F
            ft = np.empty_like(F_star)
            ft[:, :-1] = np.maximum(F_star[:, :-1] - F_star[:, 1:], 0.0)
            ft[:, -1] = np.maximum(F_star[:, -1], 0.0)
            ft_s = ft.sum(axis=1, keepdims=True)
            ft = np.where(ft_s > 1e-300, ft / np.maximum(ft_s, 1e-300), f_eq)

            if in_stage1_py:
                nu_a1 = np.minimum((ft * (rg_et * saved_unit_num_eq / ct)).sum(axis=1, keepdims=True), 1e10)
                frequency = np.broadcast_to(nu_a1, (N, na)).copy()
                eps_eff = etot[:, None]
            else:
                frequency = np.minimum(nu_minus, 1e10)
                nu_ft = (frequency * ft).sum(axis=1, keepdims=True)
                eps_eff = (frequency * sol).sum(axis=1, keepdims=True) / np.maximum(nu_ft, 1e-300)
            gain = frequency * ft * eps_eff

            diag_add = np.ascontiguousarray((wr[:, None] * frequency).T, dtype=np.float64)
            rhs_mat = wr[:, None] * gain + rhs_inflow
            if open_closure == "leaking_eigenmode":
                mdot_out_half = float((tot_out_coeff * sol).sum())
                mdot_in_half = float(rhs_inflow.sum())
                m_half = max(float((wr[:, None] * sol).sum()), 1e-300)
                lam_cur = max((mdot_out_half - mdot_in_half) / m_half, 0.0)
                rhs_mat = rhs_mat + (lam_cur * wr[:, None]) * sol

            rhs_T = np.ascontiguousarray(rhs_mat.T, dtype=np.float64)
            x_T = np.ascontiguousarray(sol.T.copy(), dtype=np.float64)

            if lib is not None:
                lib.dustrelax_solve_transport_bicgstab(
                    na, N, n_seg, 250, 1e-12, int(threads),
                    seg_ptr, lr_idx, ur_idx,
                    D_base.ravel(), L_Z.ravel(), U_Z.ravel(), L_R.ravel(), U_R.ravel(),
                    diag_add.ravel(), rhs_T.ravel(), x_T.ravel(), conv_flags,
                )
                if not np.all(conv_flags == 1):
                    tm_list = get_tm_csc()
                    for k_fail in np.flatnonzero(conv_flags == 0):
                        x_T[k_fail] = splu(tm_list[k_fail] + sp.diags(diag_add[k_fail], format="csc")).solve(rhs_T[k_fail])
            else:
                tm_list = get_tm_csc()
                for k_idx in range(na):
                    x_T[k_idx] = splu(tm_list[k_idx] + sp.diags(diag_add[k_idx], format="csc")).solve(rhs_T[k_idx])

            new = normalise(np.maximum(x_T.T, 1e-300))

            live = etot > 1e-10 * float(etot.max())
            delta_pure = np.abs(np.log(new.sum(axis=1)) - np.log(np.maximum(etot, 1e-300)))
            dln_pure = float(delta_pure[live].max()) if np.any(live) else 0.0
            if not np.isfinite(dln_pure):
                raise FloatingPointError(f"Non-finite iterate encountered at step {it + 1}")

            dln_macro = 0.0
            if not in_polish_py:
                chi_py = new / np.maximum(new.sum(axis=1, keepdims=True), 1e-300)
                d_b = (D_base.T * chi_py).sum(axis=1)
                m_lr = lr_idx >= 0
                m_ur = ur_idx >= 0
                lr_b = np.zeros(N, dtype=np.float64)
                ur_b = np.zeros(N, dtype=np.float64)
                lr_b[m_lr] = (L_R[:, m_lr].T * chi_py[lr_idx[m_lr]]).sum(axis=1)
                ur_b[m_ur] = (U_R[:, m_ur].T * chi_py[ur_idx[m_ur]]).sum(axis=1)
                lz_b = (L_Z[:, 1:].T * chi_py[:-1]).sum(axis=1) if N > 1 else np.empty(0)
                uz_b = (U_Z[:, :-1].T * chi_py[1:]).sum(axis=1) if N > 1 else np.empty(0)
                mean_r_rate = float(np.mean((np.abs(lr_b) + np.abs(ur_b)) / np.maximum(wr, 1e-300)))
                mu_macro = (1e-6 if isinstance(budget, SteadyInflowEquilibrium) else 0.02) * mean_r_rate / max(n_seg, 1)
                p_all = np.arange(N, dtype=np.int32)
                r_m = [p_all]
                c_m = [p_all]
                v_m = [d_b + mu_macro * wr]
                if N > 1:
                    r_m.extend([p_all[1:], p_all[:-1]])
                    c_m.extend([p_all[:-1], p_all[1:]])
                    v_m.extend([lz_b, uz_b])
                if np.any(m_lr):
                    r_m.append(p_all[m_lr]); c_m.append(lr_idx[m_lr]); v_m.append(lr_b[m_lr])
                if np.any(m_ur):
                    r_m.append(p_all[m_ur]); c_m.append(ur_idx[m_ur]); v_m.append(ur_b[m_ur])
                m_macro = sp.csc_matrix((np.concatenate(v_m), (np.concatenate(r_m), np.concatenate(c_m))), shape=(N, N))
                lam_chi = 0.0
                if not isinstance(budget, SteadyInflowEquilibrium):
                    mdot_o = float(((tot_out_coeff * chi_py).sum(axis=1) * etot).sum())
                    lam_chi = max((mdot_o - float(q_in_tot_py.sum())) / max(float((wr * etot).sum()), 1e-300), 0.0)
                rhs_m = (mu_macro + lam_chi) * wr * etot + q_in_tot_py
                E_m = np.maximum(splu(m_macro).solve(rhs_m), 1e-300)
                E_m_norm = normalise((chi_py * E_m[:, None])).sum(axis=1)
                dln_macro = float(np.abs(np.log(np.maximum(E_m_norm, 1e-300)) - np.log(etot))[live].max()) if np.any(live) else 0.0
                dln_global = max(dln_pure, dln_macro)
                b_e = max(damp, 0.78 if in_stage1_py else 0.65)
                b_c = max(damp, 0.78 if in_stage1_py else 0.55)
                e_next = np.exp((1.0 - b_e) * np.log(etot) + b_e * np.log(np.maximum(E_m_norm, 1e-300)))
                c_next = np.exp((1.0 - b_c) * np.log(np.maximum(comp_old, 1e-300)) + b_c * np.log(np.maximum(chi_py, 1e-300)))
                c_next /= np.maximum(c_next.sum(axis=1, keepdims=True), 1e-300)
                sol = normalise(np.maximum(c_next * e_next[:, None], 1e-300))
            else:
                dln_global = dln_pure
                sol = normalise(np.exp(damp * np.log(new) + (1.0 - damp) * np.log(sol)))

            global_hist_l.append(dln_global)
            comp_new = sol / np.maximum(sol.sum(axis=1, keepdims=True), 1e-300)
            comp_delta = np.abs(np.log10(np.maximum(comp_new, 1e-300) / np.maximum(comp_old, 1e-300)))
            comp_delta = np.max(np.where((comp_new > 1e-6) | (comp_old > 1e-6), comp_delta, 0.0), axis=1)
            dcomp_global = float(comp_delta[live].max()) if np.any(live) else 0.0
            comp_hist_l.append(dcomp_global)

            if callback is not None:
                callback(it + 1, sol, dln_global, dcomp_global)
            if verbose and (it % 10 == 0):
                print(f"  [dustrelax] it {it:3d}  max_dln_tot={dln_global:.2e}  max_dcomp_dex={dcomp_global:.2e}", flush=True)

            if in_stage1_py:
                if (dln_global < max(2.5e-3, 15.0 * tol) and dcomp_global < max(5e-3, 25.0 * comp_tol)) or it >= 25:
                    in_stage1_py = False
                    if open_closure == "gain_norm" and float(tot_out_coeff.sum()) > 0.0:
                        in_polish_py = True
                continue

            if not in_polish_py:
                if (dln_macro < max(3e-4, 3.0 * tol) and dln_pure < max(2.5e-4, 2.5 * tol) and dcomp_global < max(4e-4, 4.0 * comp_tol)) or it >= int(nit) - 25:
                    in_polish_py = True
                continue

            if dln_global < tol and (comp_tol <= 0.0 or dcomp_global < comp_tol):
                converged = True
                break

        it_final = it + 1
        global_hist = np.asarray(global_hist_l)
        comp_hist = np.asarray(comp_hist_l)
        tc = np.minimum(1.0 / np.maximum(frequency, 1e-300), 1e300)

    if verbose and not converged:
        print(
            f"  [dustrelax] WARNING: reached nit={nit} without full convergence "
            f"(max_dln_tot={global_hist[-1]:.2e}, max_dcomp_dex={comp_hist[-1]:.2e}).",
            flush=True,
        )

    # ---- 5. Assemble Pure Physical Result & Boundary Mass-Flux Ledger ----
    eps_3d = np.zeros((nR, nz, na), dtype=np.float64)
    tc_3d = np.full((nR, nz, na), np.nan, dtype=np.float64)
    p_3d = np.full((nR, nz, na), np.nan, dtype=np.float64)
    ft_3d = np.full((nR, nz, na), np.nan, dtype=np.float64)

    eps_3d[ii, jj] = sol
    tc_3d[ii, jj] = tc
    p_3d[ii, jj] = P
    ft_3d[ii, jj] = ft

    # Two-sided mass & boundary flux rates [g] and [g s^-1]
    dust_mass_2s = 2.0 * float((wr[:, None] * sol).sum())
    mdot_in_2s = 2.0 * (in_outflow_coeff * sol).sum(axis=0)
    mdot_out_2s = 2.0 * (out_outflow_coeff * sol).sum(axis=0)
    mdot_top_2s = 2.0 * (top_outflow_coeff * sol).sum(axis=0)
    mdot_ext_in_2s = 2.0 * rhs_inflow.sum(axis=0)
    net_out_2s = float((mdot_in_2s + mdot_out_2s + mdot_top_2s - mdot_ext_in_2s).sum())
    lam_final = max(net_out_2s / max(dust_mass_2s, 1e-300), 0.0)

    return RelaxationResult(
        eps=eps_3d,
        converged=converged,
        iterations=it_final,
        global_hist=np.asarray(global_hist),
        comp_hist=np.asarray(comp_hist),
        t_relax=tc_3d,
        p_survival=p_3d,
        f_star=ft_3d,
        dust_mass_g=dust_mass_2s,
        mdot_inner_out=mdot_in_2s,
        mdot_outer_out=mdot_out_2s,
        mdot_top_out=mdot_top_2s,
        mdot_inflow=mdot_ext_in_2s,
        lambda_loss=lam_final,
        backend_used=b_name,
        trap_radii_cm=traps_found,
    )
