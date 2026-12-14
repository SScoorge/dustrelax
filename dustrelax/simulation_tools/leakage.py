"""Optional post-processor mapping steady/quasi-steady boundary mass loss rates to finite simulation times.

Strictly isolated from `dustrelax` core physics: takes a converged `RelaxationResult` and
predicts the slow-leakage mass retention fraction `f_exp(t) = exp(-lambda_loss * t)` at a finite
evolution age `t` (e.g., 1 Myr or 5 Myr in time-dependent hydro/dust simulations).
"""

from dataclasses import dataclass
import math
import numpy as np

from ..constants import MSUN, YEAR
from ..solver import RelaxationResult


@dataclass(frozen=True)
class FiniteTimeLeakageEstimate:
    """Diagnostic & finite-time scaled dust distribution for open-boundary disc comparisons."""

    time_yr: float
    lambda_loss_s: float        # Instantaneous fractional loss rate Mdot_net_out / M_dust [s^-1]
    tau_loss_yr: float          # Characteristic e-folding depletion timescale 1 / lambda_loss [yr]
    mdot_net_msun_yr: float     # Net outward dust mass loss rate [Msun yr^-1]
    f_exp: float                # Exponential slow-leakage retention factor exp(-lambda_loss * t)
    f_linear: float             # First-order linear retention factor max(1 - lambda_loss * t, 0)
    eps_scaled: np.ndarray      # f_exp * result.eps (keeps inactive cells at 0)


def estimate_finite_time_leakage(result: RelaxationResult, time_yr: float) -> FiniteTimeLeakageEstimate:
    """Map boundary net outflow rate from `RelaxationResult` to finite simulation age `time_yr`."""
    t_s = float(time_yr) * YEAR
    lam = float(result.lambda_loss)
    tau_yr = (1.0 / lam) / YEAR if lam > 0.0 else math.inf
    net_g_s = float(
        (result.mdot_inner_out + result.mdot_outer_out + result.mdot_top_out - result.mdot_inflow).sum()
    )
    mdot_msun_yr = net_g_s * YEAR / MSUN
    f_exp = math.exp(-lam * t_s) if lam > 0.0 else 1.0
    f_lin = max(1.0 - lam * t_s, 0.0)
    return FiniteTimeLeakageEstimate(
        time_yr=float(time_yr),
        lambda_loss_s=lam,
        tau_loss_yr=tau_yr,
        mdot_net_msun_yr=mdot_msun_yr,
        f_exp=f_exp,
        f_linear=f_lin,
        eps_scaled=result.eps * f_exp,
    )
