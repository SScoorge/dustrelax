"""Grain size grid, exact closed-box sticking & SimpleErosion fragmentation transfer tables,
drag / relative velocity laws, and smooth fragmentation probability.

Guarantees identical collision ledger between the closed-box target solver and the 2D
relaxation solver: pairs whose combined mass exceeds the top receiving edge have sticking
rate strictly zeroed (`overflow == 1`), ensuring exact mass conservation with zero leakage.
"""

from dataclasses import dataclass
from typing import Literal, Union
import numpy as np

from .constants import BROWN, MP, SIGMA_H2


@dataclass(frozen=True)
class SizeGrid:
    """Logarithmic or arbitrary monotonically increasing spherical grain size grid."""

    a: np.ndarray        # (na,) grain radii [cm]
    rho_s: float         # internal solid density [g cm^-3]
    mass: np.ndarray     # (na,) grain masses 4/3 pi rho_s a^3 [g]

    @classmethod
    def from_radii(cls, a: np.ndarray, rho_s: float) -> "SizeGrid":
        a_arr = np.asarray(a, dtype=np.float64)
        if a_arr.ndim != 1 or a_arr.size < 2 or not np.all(np.diff(a_arr) > 0):
            raise ValueError("Grain radii `a` must be a strictly increasing 1D array with >= 2 bins.")
        m_arr = (4.0 / 3.0) * np.pi * float(rho_s) * (a_arr**3)
        return cls(a=a_arr, rho_s=float(rho_s), mass=m_arr)

    @classmethod
    def logspace(cls, a_min: float, a_max: float, na: int, rho_s: float, centers: str = "edges_geom") -> "SizeGrid":
        if centers == "edges_geom":
            edges = np.geomspace(a_min, a_max, na + 1)
            a_arr = np.sqrt(edges[:-1] * edges[1:])
        else:
            a_arr = np.geomspace(a_min, a_max, na)
        return cls.from_radii(a_arr, rho_s=rho_s)

    @property
    def na(self) -> int:
        return int(self.a.size)


@dataclass(frozen=True)
class CollisionTables:
    """Universal mass-conserving sparse pair transfer tables + rank-factored debris matrix.

    Used identically by both the closed-box equilibrium target solver and the 2D relaxation
    solver (`O(P + na^2)` per cell instead of `O(P * na)` dense matrix multiplication).
    """

    na: int
    n_pairs: int
    xi: float
    large: np.ndarray          # (P,) int32 index j >= k
    small: np.ndarray          # (P,) int32 index k <= j
    half: np.ndarray           # (P,) float64: 0.5 if j == k else 1.0
    overflow: np.ndarray       # (P,) int32: 1 if m[j] + m[k] > top_edge else 0 (sticking disabled!)
    g_in_idx: np.ndarray       # (P, 2) int32 receiving bins for sticking (-1 if unused)
    g_in_val: np.ndarray       # (P, 2) float64 mass gained by receiving bins
    g_loss_j: np.ndarray       # (P,) float64 net mass lost by bin j in sticking
    g_loss_k: np.ndarray       # (P,) float64 net mass lost by bin k (0 if k == j) in sticking
    f_corr_idx: np.ndarray     # (P, 3) int32 sparse remnant-minus-parent bins for fragmentation
    f_corr_val: np.ndarray     # (P, 3) float64 sparse net gain correction for fragmentation
    f_loss_j: np.ndarray       # (P,) float64 positive net mass lost by bin j in fragmentation
    f_loss_k: np.ndarray       # (P,) float64 positive net mass lost by bin k (0 if k == j)
    debris_frac: np.ndarray    # (na, na) float64: row k distributes debris 2*m[k] into bins i <= k
    loss_growth_w: np.ndarray  # (na, na) float64: cross_section * half * loss_i / m_i
    loss_frag_w: np.ndarray    # (na, na) float64: cross_section * half * frag_loss_i / m_i
    top_boundary: str = "closed"


def build_collision_tables(
    sizes: SizeGrid,
    xi: float = 11.0 / 6.0,
    top_boundary: Literal["closed", "outflow"] = "closed",
) -> CollisionTables:
    """Build Brauer sticking + SimpleErosion(Xi=1, xi) fragmentation tables.

    Parameters
    ----------
    top_boundary : {'closed', 'outflow'}
        - `'closed'` (default): pairs with `m[large] + m[small] > 0.5 * (m[-2] + m[-1])` have
          sticking disabled (`overflow = 1`), conserving mass strictly inside `[a_min, a_max]`.
        - `'outflow'`: pairs exceeding `0.5 * (m[-2] + m[-1])` coagulate out across `a_max`
          (parent mass is lost from `large` and `small`, on-grid receiving bins are empty),
          matching `cuDisc` open upper grain-size boundary semantics and avoiding ceiling pile-up.
    """
    if top_boundary not in ("closed", "outflow"):
        raise ValueError(f"Unknown top_boundary={top_boundary!r}; expected 'closed' or 'outflow'.")
    mass = sizes.mass
    a = sizes.a
    na = sizes.na
    large, small = np.tril_indices(na)
    n_pairs = large.size
    half = np.where(large == small, 0.5, 1.0)

    inner = 0.5 * (mass[:-1] + mass[1:])
    edges = np.r_[max(0.0, 2.0 * mass[0] - inner[0]), inner, 2.0 * mass[-1] - inner[-1]]
    top_receiving_edge = inner[-1]  # 0.5 * (mass[-2] + mass[-1])

    # --- 1. Brauer sticking ---
    dl = mass[large]
    ds = mass[small]
    product = dl + ds
    overflow_bool = product > top_receiving_edge
    on_grid = ~overflow_bool

    lower = np.clip(np.searchsorted(mass, product, side="right") - 1, 0, na - 2)
    upper = lower + 1
    w = np.clip((mass[upper] - product) / (mass[upper] - mass[lower]), 0.0, 1.0)
    lo = np.where(on_grid, product * w, 0.0)
    hi = np.where(on_grid, product * (1.0 - w), 0.0)

    row = np.arange(n_pairs)
    net_g = np.zeros((n_pairs, na), dtype=np.float64)
    net_g[row, lower] = lo
    net_g[row, upper] = hi
    returned_to_large = on_grid & ((lower == large) | (upper == large))
    others = np.where(lower == large, 0.0, lo) + np.where(upper == large, 0.0, hi)
    net_g[row, large] = np.where(on_grid, np.where(returned_to_large, ds - others, -dl), 0.0)
    net_g[row, small] -= np.where(on_grid, ds, 0.0)

    moved_g = np.abs(net_g).sum(axis=1)
    assert np.all(np.abs(net_g[on_grid].sum(axis=1)) <= 1e-12 * moved_g[on_grid] + 1e-300)

    if top_boundary == "outflow" and np.any(overflow_bool):
        ov_rows = row[overflow_bool]
        ov_l = large[overflow_bool]
        ov_s = small[overflow_bool]
        same_ls = ov_l == ov_s
        net_g[ov_rows, ov_l] = np.where(same_ls, -2.0 * dl[overflow_bool], -dl[overflow_bool])
        diff_mask = ~same_ls
        if np.any(diff_mask):
            net_g[ov_rows[diff_mask], ov_s[diff_mask]] = -ds[overflow_bool][diff_mask]
        overflow_kernel_flag = np.zeros(n_pairs, dtype=np.int32)
    else:
        overflow_kernel_flag = np.ascontiguousarray(overflow_bool.astype(np.int32))

    grow_in = np.maximum(net_g, 0.0)
    grow_out = np.maximum(-net_g, 0.0)

    # --- 2. SimpleErosion(Xi = 1, xi) fragmentation ---
    debris = 2.0 * ds
    remnant = dl - ds
    upper_e = np.minimum(edges[None, :], mass[:, None])
    exponent = 2.0 - float(xi)
    if abs(exponent) < 1e-14:
        cum = np.log(upper_e / edges[0]) / np.log(mass[:, None] / edges[0])
    else:
        low0 = edges[0]**exponent
        cum = (upper_e**exponent - low0) / (mass[:, None]**exponent - low0)
    debris_frac = np.ascontiguousarray(np.diff(cum, axis=1), dtype=np.float64)
    assert np.all(debris_frac >= 0.0) and np.allclose(debris_frac.sum(axis=1), 1.0)
    dust = debris[:, None] * debris_frac[small]

    lower_rem = np.clip(np.searchsorted(mass, remnant, side="right") - 1, 0, na - 2)
    lower_rem = np.minimum(lower_rem, np.maximum(0, large - 1))
    upper_rem = lower_rem + 1
    w_rem = np.clip(
        (mass[upper_rem] - dl + ds) / (mass[upper_rem] - mass[lower_rem]),
        0.0,
        1.0,
    )
    lo_rem = remnant * w_rem
    hi_rem = remnant * (1.0 - w_rem)
    rem_delta = np.zeros((n_pairs, na), dtype=np.float64)
    rem_delta[row, lower_rem] = lo_rem
    rem_delta[row, upper_rem] = hi_rem
    rem_delta[row, large] = (
        -ds
        - np.where(lower_rem == large, 0.0, lo_rem)
        - np.where(upper_rem == large, 0.0, hi_rem)
    )
    rem_delta[row, small] -= ds
    net_f = rem_delta + dust
    frag_in = np.maximum(net_f, 0.0)
    frag_out = np.maximum(-net_f, 0.0)
    moved_f = (frag_in + frag_out).sum(axis=1)
    roundoff = 64.0 * np.finfo(float).eps * ds
    assert np.all(np.abs(net_f.sum(axis=1)) <= 1e-13 * moved_f + roundoff)

    # --- 3. Pack sparse representations ---
    frag_corr = frag_in - dust
    frag_corr[np.abs(frag_corr) <= 1e-15 * ds[:, None]] = 0.0

    g_in_idx = np.full((n_pairs, 2), -1, dtype=np.int32)
    g_in_val = np.zeros((n_pairs, 2), dtype=np.float64)
    f_corr_idx = np.full((n_pairs, 3), -1, dtype=np.int32)
    f_corr_val = np.zeros((n_pairs, 3), dtype=np.float64)

    for p in range(n_pairs):
        if not overflow_bool[p]:
            gi = np.flatnonzero(grow_in[p] > 0.0)
            if gi.size > 2:
                raise RuntimeError(f"Pair {p} has {gi.size} > 2 sticking gain bins")
            g_in_idx[p, :gi.size] = gi
            g_in_val[p, :gi.size] = grow_in[p, gi]
        fi = np.flatnonzero(np.abs(frag_corr[p]) > 0.0)
        if fi.size > 3:
            raise RuntimeError(f"Pair {p} has {fi.size} > 3 fragmentation correction bins")
        f_corr_idx[p, :fi.size] = fi
        f_corr_val[p, :fi.size] = frag_corr[p, fi]

    g_loss_j = np.ascontiguousarray(grow_out[row, large], dtype=np.float64)
    g_loss_k = np.ascontiguousarray(np.where(large == small, 0.0, grow_out[row, small]), dtype=np.float64)
    f_loss_j = np.ascontiguousarray(frag_out[row, large], dtype=np.float64)
    f_loss_k = np.ascontiguousarray(np.where(large == small, 0.0, frag_out[row, small]), dtype=np.float64)

    cross_section = np.pi * (a[:, None] + a[None, :])**2
    loss_w_g = np.zeros((na, na), dtype=np.float64)
    loss_w_f = np.zeros((na, na), dtype=np.float64)
    for i_arr, j_arr in ((large, small), (small, large)):
        loss_w_g[i_arr, j_arr] = half * grow_out[row, i_arr] / mass[i_arr]
        loss_w_f[i_arr, j_arr] = half * frag_out[row, i_arr] / mass[i_arr]

    return CollisionTables(
        na=na,
        n_pairs=n_pairs,
        xi=float(xi),
        large=np.ascontiguousarray(large, dtype=np.int32),
        small=np.ascontiguousarray(small, dtype=np.int32),
        half=np.ascontiguousarray(half, dtype=np.float64),
        overflow=overflow_kernel_flag,
        g_in_idx=g_in_idx,
        g_in_val=g_in_val,
        g_loss_j=g_loss_j,
        g_loss_k=g_loss_k,
        f_corr_idx=f_corr_idx,
        f_corr_val=f_corr_val,
        f_loss_j=f_loss_j,
        f_loss_k=f_loss_k,
        debris_frac=debris_frac,
        loss_growth_w=np.ascontiguousarray(cross_section * loss_w_g, dtype=np.float64),
        loss_frag_w=np.ascontiguousarray(cross_section * loss_w_f, dtype=np.float64),
        top_boundary=top_boundary,
    )


def bernoulli(x: np.ndarray) -> np.ndarray:
    """Scharfetter-Gummel weight B(x) = x / (exp(x) - 1) with smooth limit B(0) = 1."""
    out = np.ones_like(x, dtype=np.float64)
    nz = np.abs(x) > 1e-12
    with np.errstate(over="ignore"):
        out[nz] = x[nz] / np.expm1(x[nz])
    return out


def epstein_stokes_number(a: np.ndarray, rho_s: float, rho_g: np.ndarray, cs: np.ndarray, omega_k: np.ndarray) -> np.ndarray:
    """Epstein Stokes number St = sqrt(pi/8) * rho_s * a * Omega_K / (rho_g * c_s)."""
    ts = np.sqrt(np.pi / 8.0) * rho_s * a / (rho_g * cs)
    return ts * omega_k


def settling_velocity(
    st: np.ndarray,
    omega_k_cyl: np.ndarray,
    R: np.ndarray,
    z: np.ndarray,
    gravity: str = "cylindrical",
) -> np.ndarray:
    """Terminal vertical settling speed v_z <= 0 under cylindrical or spherical vertical gravity."""
    vz = -np.minimum(st, 0.5) * omega_k_cyl * z
    if gravity == "spherical":
        sph_fac = (1.0 + (z / R)**2) ** (-1.5)
        vz = vz * sph_fac
    return vz


def vrel2_oc07(St1: np.ndarray, St2: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Ormel & Cuzzi (2007) turbulent relative velocity squared in units of alpha * c_s^2."""
    a_, b_ = 0.51505382481121010, 0.12876345620280252
    st_hi = np.maximum(St1, St2)
    st_clamped = np.minimum(st_hi, 1.0)
    st_star = np.where(
        st_hi > 1.0,
        1.0,
        st_hi * (1.0 - b_ + np.sqrt(b_ * b_ + a_ * (1.0 - st_clamped) / (1.0 + st_hi))),
    )
    Sts = np.maximum(st_star, s)
    V1_1 = (St1 * St1 * (1.0 - Sts)) / ((Sts + St1) * (1.0 + St1))
    V1_2 = (St2 * St2 * (1.0 - Sts)) / ((Sts + St2) * (1.0 + St2))
    ds = np.maximum(Sts - s, 0.0)
    V2_1 = ds * (St1 * (Sts + s) + Sts * s) / ((St1 + Sts) * (St1 + s))
    V2_2 = ds * (St2 * (Sts + s) + Sts * s) / ((St2 + Sts) * (St2 + s))
    sum_st = St1 + St2
    term1 = np.divide((St1 - St2) * (V1_1 - V1_2), sum_st, out=np.zeros_like(Sts), where=sum_st > 0)
    res = np.maximum(term1 + V2_1 + V2_2, 0.0)
    return np.where(s >= 1.0, 0.0, res)


def resolve_vfrag_2d(vfrag: Union[float, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Broadcast scalar, 1D radial, or 2D (R, z) fragmentation threshold speed [cm s^-1]."""
    vf = np.asarray(vfrag, dtype=np.float64)
    if vf.ndim == 0:
        return np.full(shape, float(vf), dtype=np.float64)
    if vf.ndim == 1 and vf.shape == (shape[0],):
        return np.broadcast_to(vf[:, None], shape).copy()
    if vf.shape == shape:
        return vf.copy()
    raise ValueError(f"vfrag shape {vf.shape} incompatible with grid {shape}")


def eval_pair_gains_numpy(
    comp_or_eps: np.ndarray,
    mass: np.ndarray,
    tables: CollisionTables,
    Kc_pair: np.ndarray,
    Kf_pair: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy/SciPy fallback using exact sparse-pair + rank-factored debris matrices."""
    import scipy.sparse as sp

    N, na = comp_or_eps.shape
    P = tables.n_pairs
    f_over_m = comp_or_eps / mass[None, :]
    pair_common = tables.half[None, :] * f_over_m[:, tables.large] * f_over_m[:, tables.small]
    cgp = pair_common * Kc_pair
    cfp = pair_common * Kf_pair

    # Cache sparse CSR operators on `tables` metadata cache if not built yet:
    cache = getattr(tables, "_scipy_cache", None)
    if cache is None:
        p_rows = np.arange(P, dtype=np.int32)
        g_r, g_c, g_v = [], [], []
        for slot in range(2):
            valid = tables.g_in_idx[:, slot] >= 0
            g_r.append(p_rows[valid])
            g_c.append(tables.g_in_idx[valid, slot])
            g_v.append(tables.g_in_val[valid, slot])
        G_mat = sp.csr_matrix((np.concatenate(g_v), (np.concatenate(g_r), np.concatenate(g_c))), shape=(P, na))

        deb_mat = sp.csr_matrix((2.0 * mass[tables.small], (p_rows, tables.small)), shape=(P, na))

        f_r, f_c, f_v = [], [], []
        for slot in range(3):
            valid = tables.f_corr_idx[:, slot] >= 0
            f_r.append(p_rows[valid])
            f_c.append(tables.f_corr_idx[valid, slot])
            f_v.append(tables.f_corr_val[valid, slot])
        Fcorr_mat = sp.csr_matrix((np.concatenate(f_v), (np.concatenate(f_r), np.concatenate(f_c))), shape=(P, na))
        cache = (G_mat, deb_mat, Fcorr_mat)
        object.__setattr__(tables, "_scipy_cache", cache)

    G_mat, deb_mat, Fcorr_mat = cache
    q_cg = np.asarray(cgp @ G_mat, dtype=np.float64)
    deb_w = np.asarray(cfp @ deb_mat, dtype=np.float64)
    q_fg = deb_w @ tables.debris_frac + np.asarray(cfp @ Fcorr_mat, dtype=np.float64)
    return q_fg, q_cg
