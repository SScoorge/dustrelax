"""Pluggable boundary condition specifications for 2D axisymmetric dust transport."""

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Union
import numpy as np

BoundaryKind = Literal["closed", "advective_outflow"]


@dataclass(frozen=True)
class PrescribedInflow:
    """Prescribed inward advective mass-fraction boundary condition.

    Supplies dust into boundary cells when the total inward drift velocity points into the domain:
      - At `outer` boundary (`R = Re[-1]`): inflows when `v_R < 0`, carrying dust-to-gas ratio `eps_boundary`.
      - At `inner` boundary (`R = Re[0]`): inflows when `v_R > 0`, carrying dust-to-gas ratio `eps_boundary`.
    When velocity points out of the domain and `allow_outflow=True`, acts as open advective outflow.

    `eps_boundary` can be:
      - 1D `(na,)` array: vertically uniform size-resolved dust-to-gas ratio at the boundary, or
      - 2D `(nz, na)` array: height- and size-resolved boundary dust-to-gas ratio, or
      - Callable `(z, a) -> (nz, na)` array.
    """

    eps_boundary: Union[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]
    allow_outflow: bool = True


BoundarySide = Union[BoundaryKind, PrescribedInflow]


@dataclass(frozen=True)
class BoundaryConfig:
    """Boundary conditions on the `(R, z >= 0)` meridian domain.

    Note: The disc midplane (`z = 0`) is always a symmetry plane (`F_z(z=0) = 0`).
    """

    inner: BoundarySide = "closed"
    outer: BoundarySide = "closed"
    top: BoundaryKind = "closed"

    @property
    def has_open_loss(self) -> bool:
        for side in (self.inner, self.outer, self.top):
            if side == "advective_outflow":
                return True
            if isinstance(side, PrescribedInflow) and side.allow_outflow:
                return True
        return False

    @property
    def has_external_inflow(self) -> bool:
        return isinstance(self.inner, PrescribedInflow) or isinstance(self.outer, PrescribedInflow)
