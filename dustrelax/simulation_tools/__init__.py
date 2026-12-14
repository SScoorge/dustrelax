"""Optional simulation-comparison utilities (strictly decoupled from `dustrelax` core physics)."""

from .cudisc_adapter import build_cudisc_spherical_gas_disk
from .floors import ComparisonMetrics, apply_per_bin_floor, compute_comparison_metrics
from .leakage import FiniteTimeLeakageEstimate, estimate_finite_time_leakage

__all__ = [
    "ComparisonMetrics",
    "FiniteTimeLeakageEstimate",
    "apply_per_bin_floor",
    "build_cudisc_spherical_gas_disk",
    "compute_comparison_metrics",
    "estimate_finite_time_leakage",
]
