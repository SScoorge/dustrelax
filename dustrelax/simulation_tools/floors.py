"""Optional numerical floor alignment and residual metrics for comparing against explicit time-stepping codes.

Explicit time-integration codes (such as `cuDisc`) clamp per-bin dust-to-gas ratios to a positive
numerical floor (e.g. `0.1 * floor = 1e-12` or `1e-10` per bin) to prevent division by zero in
empty upper atmospheres. These helpers apply identical floors ONLY during post-processing comparison,
keeping `dustrelax` core outputs strictly floor-free and mass-conserving.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..gas import GasDisk


def apply_per_bin_floor(eps: np.ndarray, active: np.ndarray, floor_per_bin: float) -> np.ndarray:
    """Clamp active cells of `eps` `(nR, nz, na)` to `floor_per_bin`, leaving inactive cells 0."""
    if floor_per_bin <= 0.0:
        return eps.copy()
    out = np.zeros_like(eps, dtype=np.float64)
    out[active] = np.maximum(eps[active], float(floor_per_bin))
    return out


@dataclass(frozen=True)
class ComparisonMetrics:
    all_active_rms_dex: float
    all_active_max_dex: float
    masked_rms_dex: float
    masked_rms_pct: float
    col_median_pct: float
    mass_ratio_mod_over_sim: float


def compute_comparison_metrics(
    eps_model: np.ndarray,
    eps_sim: np.ndarray,
    gas: GasDisk,
    per_bin_floor: Optional[float] = None,
    density_mask_threshold: float = 1e-5,
) -> ComparisonMetrics:
    """Compute standardized 2D `(R, z)` and 1D column residual metrics against a simulation snapshot."""
    act = gas.grid.active
    mod_use = apply_per_bin_floor(eps_model, act, per_bin_floor) if per_bin_floor is not None else eps_model
    mod_2d = mod_use.sum(axis=2)
    sim_2d = eps_sim.sum(axis=2)

    dex = np.zeros_like(mod_2d)
    dex[act] = np.log10(np.maximum(mod_2d[act], 1e-300) / np.maximum(sim_2d[act], 1e-300))
    all_rms_dex = float(np.sqrt(np.mean(dex[act] ** 2)))
    all_max_dex = float(np.max(np.abs(dex[act])))

    m_dense = act & (sim_2d > density_mask_threshold)
    if np.any(m_dense):
        masked_rms_dex = float(np.sqrt(np.mean(dex[m_dense] ** 2)))
        pct = 100.0 * (mod_2d[m_dense] - sim_2d[m_dense]) / sim_2d[m_dense]
        masked_rms_pct = float(np.sqrt(np.mean(pct**2)))
    else:
        masked_rms_dex = np.nan
        masked_rms_pct = np.nan

    dz = gas.grid.dz_cell[None, :]
    sig_mod = 2.0 * (mod_2d * gas.rho_g * dz * act).sum(axis=1)
    sig_sim = 2.0 * (sim_2d * gas.rho_g * dz * act).sum(axis=1)
    valid_col = sig_sim > 0.0
    col_med_pct = float(np.median(np.abs(100.0 * (sig_mod[valid_col] - sig_sim[valid_col]) / sig_sim[valid_col])))

    vol_2s = 2.0 * gas.grid.cell_volume_half * act
    m_mod = float((mod_2d * gas.rho_g * vol_2s).sum())
    m_sim = float((sim_2d * gas.rho_g * vol_2s).sum())

    return ComparisonMetrics(
        all_active_rms_dex=all_rms_dex,
        all_active_max_dex=all_max_dex,
        masked_rms_dex=masked_rms_dex,
        masked_rms_pct=masked_rms_pct,
        col_median_pct=col_med_pct,
        mass_ratio_mod_over_sim=m_mod / max(m_sim, 1e-300),
    )
