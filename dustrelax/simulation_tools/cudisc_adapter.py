"""Adapter utilities for building `GasDisk` on `cuDisc` spherical-polar `(r, theta)` conventions
without polluting `dustrelax` core physics modules.
"""

from typing import Optional, Union
import numpy as np

from ..constants import AMU, G, KB, MP
from ..gas import GasDisk
from ..grid import Grid2D, GravityMode, spherical_centroid


def build_cudisc_spherical_gas_disk(
    Re: np.ndarray,
    sigma_g_tab_r: np.ndarray,
    sigma_g_tab: np.ndarray,
    T_tab_r: np.ndarray,
    T_tab: np.ndarray,
    Mstar: float,
    alpha: float,
    dz_cm: float,
    theta_max: float = 0.30,
    nz_theta_native: int = 128,
    mu: float = 2.3,
    vr_tab: Optional[np.ndarray] = None,
    gravity: GravityMode = "cylindrical",
    gas_floor: float = 1e-100,
) -> GasDisk:
    """Reconstruct `cuDisc`'s spherical-elevation hydrostatic gas profile interpolated onto `(R, z)`.

    Note: `cuDisc` integrates hydrostatic balance along elevation angle `theta in [0, theta_max]`
    using molar gas constant `R_gas = k_B / AMU` in `hydrostatic.cu`, while using `MP` in `coagulation.cu`.
    Keeping this exact adapter here ensures 1-to-1 simulation reproducibility while keeping `GasDisk.from_1d`
    100% self-consistent on pure `(R, z)` grids.
    """
    Re_arr = np.asarray(Re, dtype=np.float64)
    R = spherical_centroid(Re_arr[:-1], Re_arr[1:])
    sigma_g = np.interp(R, sigma_g_tab_r, sigma_g_tab)
    T_1d = np.interp(R, T_tab_r, T_tab)
    vr_1d = np.interp(R, sigma_g_tab_r, vr_tab) if vr_tab is not None else None

    theta_e = np.linspace(0.0, theta_max, nz_theta_native + 1)
    tan_e = np.tan(theta_e)
    tan_c = 0.5 * (tan_e[:-1] + tan_e[1:])
    z_native = R[:, None] * tan_c[None, :]
    dsin = np.sin(theta_e[1:]) - np.sin(theta_e[:-1])
    vol_r = (Re_arr[1:]**3 - Re_arr[:-1]**3) / 3.0
    area_r = 0.5 * (Re_arr[1:]**2 - Re_arr[:-1]**2)

    cs2_hydro = (KB / (mu * AMU)) * T_1d
    rec = np.ones((R.size, nz_theta_native), dtype=np.float64)
    r_m = np.sqrt(R[:, None]**2 + z_native[:, :-1]**2)
    r_p = np.sqrt(R[:, None]**2 + z_native[:, 1:]**2)
    rec[:, 1:] = np.exp(((G * Mstar) / cs2_hydro[:, None]) * (1.0 / r_p - 1.0 / r_m))
    unnorm = np.cumprod(rec, axis=1) / cs2_hydro[:, None]
    norm_col = (unnorm * (vol_r[:, None] * dsin[None, :])).sum(axis=1)
    rho_g_native = np.maximum(unnorm * (0.5 * sigma_g * area_r / norm_col)[:, None], gas_floor)

    tan_max = np.tan(theta_max)
    nz = int(R.max() * tan_max / dz_cm)
    ze = np.arange(nz + 1, dtype=np.float64) * dz_cm
    z = 0.5 * (ze[:-1] + ze[1:])
    active = (z[None, :] <= R[:, None] * tan_max) & (
        np.array([np.interp(z, z_native[i], rho_g_native[i]) for i in range(R.size)]) > 10.0 * gas_floor
    )

    rho_g = np.empty((R.size, z.size), dtype=np.float64)
    for i in range(R.size):
        rho_g[i] = np.interp(z, z_native[i], rho_g_native[i])

    grid = Grid2D.create(Re=Re_arr, ze=ze, R=R, z=z, active=active, gravity=gravity)
    return GasDisk.from_2d(
        grid=grid,
        rho_g=rho_g,
        T=T_1d,
        Mstar=Mstar,
        alpha=alpha,
        mu=mu,
        vr_gas=vr_1d,
        sigma_g=sigma_g,
        m_unit=MP,
    )
