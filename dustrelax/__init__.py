"""dustrelax: Simulation-free 2D axisymmetric dust coagulation-fragmentation-transport relaxation solver.

Core physical modules are strictly separated from optional simulation-comparison utilities
(`dustrelax.simulation_tools`).
"""

from .boundaries import BoundaryConfig, PrescribedInflow
from .budget import (
    BudgetSpec,
    FixedTotalDustMass,
    InitialDustProfile,
    ReferenceColumnDust,
    SteadyInflowEquilibrium,
)
from .gas import GasDisk, sound_speed_sq
from .grid import Grid2D, spherical_centroid
from .microphysics import CollisionTables, SizeGrid, build_collision_tables
from .solver import (
    RelaxationResult,
    compute_coordinate_free_escape,
    detect_pressure_traps_and_watersheds,
    solve_relaxation,
)
from .target_solver import TargetResult, TargetStatus, solve_equilibrium_target

__version__ = "2.1.0"

__all__ = [
    "BoundaryConfig",
    "BudgetSpec",
    "CollisionTables",
    "FixedTotalDustMass",
    "GasDisk",
    "Grid2D",
    "InitialDustProfile",
    "PrescribedInflow",
    "ReferenceColumnDust",
    "RelaxationResult",
    "SizeGrid",
    "SteadyInflowEquilibrium",
    "TargetResult",
    "TargetStatus",
    "build_collision_tables",
    "compute_coordinate_free_escape",
    "detect_pressure_traps_and_watersheds",
    "solve_equilibrium_target",
    "solve_relaxation",
    "sound_speed_sq",
    "spherical_centroid",
]
