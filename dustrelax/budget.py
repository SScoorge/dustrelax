"""Initial dust budget & global normalization / open-boundary closure specifications."""

from dataclasses import dataclass
from typing import Callable, Literal, Union
import numpy as np

from .gas import GasDisk

OpenBoundaryClosure = Literal["leaking_eigenmode", "gain_norm", "none"]


@dataclass(frozen=True)
class InitialDustProfile:
    """Specify the dust budget via an initial dust-to-gas ratio `eps_init`.

    `eps_init` may be:
      - `float`: spatially uniform initial dust-to-gas ratio (e.g. `0.01`), so `M_dust = eps_init * M_gas`;
      - 1D `(nR,)` array or callable `f(R) -> (nR,)`: radially varying initial dust-to-gas ratio `eps_0(R)`
        (e.g. step function, power law, snowline enhancement), integrated against `Sigma_g(R)` to obtain
        exact initial total dust mass `M_dust = sum_i eps_0(R_i) Sigma_g(R_i) A_i` AND used to initialize
        the radial profile at iteration 0;
      - 2D `(nR, nz)` or 3D `(nR, nz, na)` array: full initial distribution.
    """

    eps_init: Union[float, np.ndarray, Callable[[np.ndarray], np.ndarray]]
    open_closure: OpenBoundaryClosure = "leaking_eigenmode"

    def resolve_mass_and_radial_profile(self, gas: GasDisk) -> tuple[float, np.ndarray]:
        g = gas.grid
        if callable(self.eps_init):
            e1d = np.asarray(self.eps_init(g.R), dtype=np.float64)
            if e1d.shape != (g.nR,):
                raise ValueError(f"Callable eps_init returned shape {e1d.shape}, expected ({g.nR},)")
            mass = float((e1d * gas.sigma_g * g.annulus_area).sum())
            return mass, e1d
        arr = np.asarray(self.eps_init, dtype=np.float64)
        if arr.ndim == 0:
            val = float(arr)
            e1d = np.full(g.nR, val, dtype=np.float64)
            return val * gas.total_gas_mass, e1d
        if arr.ndim == 1 and arr.shape == (g.nR,):
            mass = float((arr * gas.sigma_g * g.annulus_area).sum())
            return mass, arr.copy()
        if arr.ndim == 2 and arr.shape == (g.nR, g.nz):
            vol2 = 2.0 * g.cell_volume_half * g.active
            mass = float((arr * gas.rho_g * vol2).sum())
            col_d = 2.0 * (arr * gas.rho_g * g.dz_cell[None, :] * g.active).sum(axis=1)
            e1d = np.divide(col_d, gas.sigma_g, out=np.zeros(g.nR), where=gas.sigma_g > 0)
            return mass, e1d
        if arr.ndim == 3 and arr.shape[:2] == (g.nR, g.nz):
            tot2d = arr.sum(axis=2)
            vol2 = 2.0 * g.cell_volume_half * g.active
            mass = float((tot2d * gas.rho_g * vol2).sum())
            col_d = 2.0 * (tot2d * gas.rho_g * g.dz_cell[None, :] * g.active).sum(axis=1)
            e1d = np.divide(col_d, gas.sigma_g, out=np.zeros(g.nR), where=gas.sigma_g > 0)
            return mass, e1d
        raise ValueError(f"Unsupported eps_init shape {arr.shape}")


@dataclass(frozen=True)
class FixedTotalDustMass:
    """Specify total two-sided dust mass `mass_g` [g] directly."""

    mass_g: float
    open_closure: OpenBoundaryClosure = "leaking_eigenmode"


@dataclass(frozen=True)
class ReferenceColumnDust:
    """Pin the two-sided dust surface density `sigma_d` [g cm^-2] at radius `R_norm` [cm]."""

    R_norm: float
    sigma_d: float
    open_closure: OpenBoundaryClosure = "gain_norm"


@dataclass(frozen=True)
class SteadyInflowEquilibrium:
    """True unnormalized steady state driven by external `PrescribedInflow` balanced by outflow."""

    init_eps: float = 1e-4


BudgetSpec = Union[InitialDustProfile, FixedTotalDustMass, ReferenceColumnDust, SteadyInflowEquilibrium]
