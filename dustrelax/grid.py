"""2D axisymmetric meridian grid supporting arbitrary non-uniform (Re, ze) spacing
and selectable cylindrical thin-disc vs spherical-potential vertical gravity.
"""

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np

GravityMode = Literal["cylindrical", "spherical"]


def spherical_centroid(r0: np.ndarray, r1: np.ndarray) -> np.ndarray:
    """Volume-weighted radial centroid 0.75 * (r1^4 - r0^4) / (r1^3 - r0^3)."""
    return 0.75 * (r1**4 - r0**4) / (r1**3 - r0**3)


@dataclass(frozen=True)
class Grid2D:
    """Axisymmetric (R, z >= 0) finite-volume grid for one disc hemisphere.

    Parameters
    ----------
    Re : (nR + 1,) array
        Monotonically increasing radial cell edges [cm].
    ze : (nz + 1,) array
        Monotonically increasing vertical cell edges [cm], starting at midplane ze[0] == 0.
    R : (nR,) array, optional
        Radial cell centers [cm]. Defaults to `0.5 * (Re[:-1] + Re[1:])`.
    z : (nz,) array, optional
        Vertical cell centers [cm]. Defaults to `0.5 * (ze[:-1] + ze[1:])`.
    active : (nR, nz) bool array, optional
        Mask of active computational cells. Defaults to all True.
    gravity : {'cylindrical', 'spherical'}
        Vertical gravity convention for dust settling `v_z`:
        - `'cylindrical'`: thin-disc `Omega_K(R)^2 z` (matches standard cuDisc drag/coag convention).
        - `'spherical'`: exact point-mass vertical gravity `G M_* z / (R^2 + z^2)^{3/2}`.
    """

    Re: np.ndarray
    ze: np.ndarray
    R: np.ndarray
    z: np.ndarray
    active: np.ndarray
    gravity: GravityMode = "cylindrical"

    @classmethod
    def create(
        cls,
        Re: np.ndarray,
        ze: np.ndarray,
        R: Optional[np.ndarray] = None,
        z: Optional[np.ndarray] = None,
        active: Optional[np.ndarray] = None,
        gravity: GravityMode = "cylindrical",
        radial_center: Literal["arithmetic", "geometric", "spherical"] = "arithmetic",
    ) -> "Grid2D":
        Re_arr = np.asarray(Re, dtype=np.float64)
        ze_arr = np.asarray(ze, dtype=np.float64)
        if Re_arr.ndim != 1 or Re_arr.size < 2 or not np.all(np.diff(Re_arr) > 0):
            raise ValueError("Re must be a strictly increasing 1D array with at least 2 edges.")
        if ze_arr.ndim != 1 or ze_arr.size < 2 or not np.all(np.diff(ze_arr) > 0):
            raise ValueError("ze must be a strictly increasing 1D array with at least 2 edges.")
        if abs(ze_arr[0]) > 1e-6 * (ze_arr[1] - ze_arr[0]):
            raise ValueError(f"ze[0] must start at the midplane z = 0 (got {ze_arr[0]}).")
        ze_arr = ze_arr.copy()
        ze_arr[0] = 0.0

        if R is None:
            if radial_center == "spherical":
                R_arr = spherical_centroid(Re_arr[:-1], Re_arr[1:])
            elif radial_center == "geometric":
                R_arr = np.sqrt(Re_arr[:-1] * Re_arr[1:])
            else:
                R_arr = 0.5 * (Re_arr[:-1] + Re_arr[1:])
        else:
            R_arr = np.asarray(R, dtype=np.float64)

        z_arr = 0.5 * (ze_arr[:-1] + ze_arr[1:]) if z is None else np.asarray(z, dtype=np.float64)
        nR, nz = Re_arr.size - 1, ze_arr.size - 1
        if R_arr.shape != (nR,) or z_arr.shape != (nz,):
            raise ValueError("R or z shape does not match cell count implied by Re, ze.")

        act = np.ones((nR, nz), dtype=bool) if active is None else np.asarray(active, dtype=bool)
        if act.shape != (nR, nz):
            raise ValueError(f"active mask shape {act.shape} != ({nR}, {nz}).")
        if gravity not in ("cylindrical", "spherical"):
            raise ValueError(f"Unknown gravity mode: {gravity!r}")

        return cls(Re=Re_arr, ze=ze_arr, R=R_arr, z=z_arr, active=act, gravity=gravity)

    @property
    def nR(self) -> int:
        return int(self.R.size)

    @property
    def nz(self) -> int:
        return int(self.z.size)

    @property
    def n_active(self) -> int:
        return int(self.active.sum())

    @property
    def dR_cell(self) -> np.ndarray:
        return self.Re[1:] - self.Re[:-1]

    @property
    def dz_cell(self) -> np.ndarray:
        return self.ze[1:] - self.ze[:-1]

    @property
    def annulus_area(self) -> np.ndarray:
        """2D midplane annulus area pi * (Re_{i+1}^2 - Re_i^2) [cm^2]."""
        return np.pi * (self.Re[1:]**2 - self.Re[:-1]**2)

    @property
    def cell_volume_half(self) -> np.ndarray:
        """Single-hemisphere cylindrical cell volume (nR, nz) [cm^3]."""
        return self.annulus_area[:, None] * self.dz_cell[None, :]
