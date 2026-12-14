"""2D axisymmetric protoplanetary gas disc background state.

Cleanly supports:
  1. `GasDisk.from_1d(...)`: constructs vertically hydrostatic 2D `rho_g(R, z)` and pressure-gradient
     drift velocity `u_c(R, z)` from 1D `Sigma_g(R)` and `T(R)` (or 2D `T(R, z)`).
  2. `GasDisk.from_2d(...)`: accepts arbitrary precomputed 2D `rho_g(R, z)` and `T(R, z)` (e.g. from
     2D FLD radiative transfer or 3D hydro snapshots) plus optional gas radial velocity `vr_gas`.
"""

from dataclasses import dataclass
from typing import Optional, Union
import numpy as np

from .constants import G, KB, MP
from .grid import Grid2D


def sound_speed_sq(T: np.ndarray, mu: float = 2.3, m_unit: float = MP) -> np.ndarray:
    """Isothermal sound speed squared c_s^2 = k_B T / (mu * m_unit) [cm^2 s^-2]."""
    return (KB / (mu * m_unit)) * np.asarray(T, dtype=np.float64)


@dataclass(frozen=True)
class GasDisk:
    """2D axisymmetric gas background on a `Grid2D`.

    All spatial fields (`rho_g`, `T`, `cs2`, `u_c`, `vr_gas`, `alpha_2d`) are stored uniformly
    as 2D `(nR, nz)` float64 arrays so downstream solvers never make 1D/isothermal assumptions.
    """

    grid: Grid2D
    Mstar: float                 # Stellar mass [g]
    mu: float                    # Mean molecular weight
    rho_g: np.ndarray            # (nR, nz) gas density [g cm^-3]
    T: np.ndarray                # (nR, nz) gas temperature [K]
    cs2: np.ndarray              # (nR, nz) sound speed squared [cm^2 s^-2]
    u_c: np.ndarray              # (nR, nz) pressure-gradient velocity dP/dR / (rho_g * Omega_K) [cm s^-1]
    vr_gas: np.ndarray           # (nR, nz) background gas radial velocity [cm s^-1]
    alpha_2d: np.ndarray         # (nR, nz) turbulent viscosity/diffusivity parameter
    sigma_g: np.ndarray          # (nR,) two-sided gas surface density [g cm^-2]
    m_unit: float = MP

    @property
    def omega_k_mid(self) -> np.ndarray:
        """Cylindrical Keplerian frequency Omega_K(R) = sqrt(G M_* / R^3) [s^-1]."""
        return np.sqrt(G * self.Mstar / self.grid.R**3)

    @property
    def Hg_mid(self) -> np.ndarray:
        """Midplane gas pressure scale height c_s(R, 0) / Omega_K(R) [cm]."""
        return np.sqrt(self.cs2[:, 0]) / self.omega_k_mid

    @property
    def total_gas_mass(self) -> float:
        """Total two-sided gas mass within the radial grid [g]."""
        return float((self.sigma_g * self.grid.annulus_area).sum())

    @classmethod
    def from_2d(
        cls,
        grid: Grid2D,
        rho_g: np.ndarray,
        T: Union[float, np.ndarray],
        Mstar: float,
        alpha: Union[float, np.ndarray],
        mu: float = 2.3,
        vr_gas: Optional[np.ndarray] = None,
        u_c: Optional[np.ndarray] = None,
        sigma_g: Optional[np.ndarray] = None,
        m_unit: float = MP,
    ) -> "GasDisk":
        shape = (grid.nR, grid.nz)
        rho_arr = np.asarray(rho_g, dtype=np.float64)
        if rho_arr.shape != shape:
            raise ValueError(f"rho_g shape {rho_arr.shape} != {shape}")

        T_in = np.asarray(T, dtype=np.float64)
        if T_in.ndim == 0:
            T_arr = np.full(shape, float(T_in), dtype=np.float64)
        elif T_in.ndim == 1 and T_in.shape == (grid.nR,):
            T_arr = np.broadcast_to(T_in[:, None], shape).copy()
        elif T_in.shape == shape:
            T_arr = T_in.copy()
        else:
            raise ValueError(f"Incompatible T shape {T_in.shape} for grid {shape}")

        cs2_arr = sound_speed_sq(T_arr, mu=mu, m_unit=m_unit)

        if vr_gas is None:
            vr_arr = np.zeros(shape, dtype=np.float64)
        else:
            vr_in = np.asarray(vr_gas, dtype=np.float64)
            if vr_in.ndim == 0:
                vr_arr = np.full(shape, float(vr_in), dtype=np.float64)
            elif vr_in.ndim == 1 and vr_in.shape == (grid.nR,):
                vr_arr = np.broadcast_to(vr_in[:, None], shape).copy()
            elif vr_in.shape == shape:
                vr_arr = vr_in.copy()
            else:
                raise ValueError(f"Incompatible vr_gas shape {vr_in.shape} for grid {shape}")

        alpha_in = np.asarray(alpha, dtype=np.float64)
        if alpha_in.ndim == 0:
            alpha_arr = np.full(shape, float(alpha_in), dtype=np.float64)
        elif alpha_in.ndim == 1 and alpha_in.shape == (grid.nR,):
            alpha_arr = np.broadcast_to(alpha_in[:, None], shape).copy()
        elif alpha_in.shape == shape:
            alpha_arr = alpha_in.copy()
        else:
            raise ValueError(f"Incompatible alpha shape {alpha_in.shape} for grid {shape}")

        Om = np.sqrt(G * Mstar / grid.R**3)
        if u_c is None:
            P = rho_arr * cs2_arr
            dPdr = np.gradient(P, grid.R, axis=0, edge_order=2)
            uc_arr = dPdr / (np.maximum(rho_arr, 1e-300) * Om[:, None])
        else:
            uc_arr = np.asarray(u_c, dtype=np.float64).copy()
            if uc_arr.shape != shape:
                raise ValueError(f"u_c shape {uc_arr.shape} != {shape}")

        if sigma_g is None:
            sig_arr = 2.0 * (rho_arr * grid.dz_cell[None, :] * grid.active).sum(axis=1)
        else:
            sig_arr = np.asarray(sigma_g, dtype=np.float64).copy()

        return cls(
            grid=grid,
            Mstar=float(Mstar),
            mu=float(mu),
            rho_g=rho_arr,
            T=T_arr,
            cs2=cs2_arr,
            u_c=uc_arr,
            vr_gas=vr_arr,
            alpha_2d=alpha_arr,
            sigma_g=sig_arr,
            m_unit=float(m_unit),
        )

    @classmethod
    def from_1d(
        cls,
        grid: Grid2D,
        sigma_g: np.ndarray,
        T: Union[float, np.ndarray],
        Mstar: float,
        alpha: Union[float, np.ndarray],
        mu: float = 2.3,
        vr_gas: Optional[np.ndarray] = None,
        hydrostatic_gravity: Optional[str] = None,
        m_unit: float = MP,
        rho_floor: float = 1e-100,
    ) -> "GasDisk":
        """Integrate vertical hydrostatic equilibrium d(rho c_s^2)/dz = -rho g_z(R, z)
        normalized so `2 * sum_j rho_g(R_i, z_j) dz_j == Sigma_g(R_i)` over active cells.
        """
        sig_arr = np.asarray(sigma_g, dtype=np.float64)
        if sig_arr.shape != (grid.nR,):
            raise ValueError(f"sigma_g shape {sig_arr.shape} != ({grid.nR},)")

        shape = (grid.nR, grid.nz)
        T_in = np.asarray(T, dtype=np.float64)
        if T_in.ndim == 0:
            T_arr = np.full(shape, float(T_in), dtype=np.float64)
        elif T_in.ndim == 1 and T_in.shape == (grid.nR,):
            T_arr = np.broadcast_to(T_in[:, None], shape).copy()
        elif T_in.shape == shape:
            T_arr = T_in.copy()
        else:
            raise ValueError(f"Incompatible T shape {T_in.shape}")

        cs2_arr = sound_speed_sq(T_arr, mu=mu, m_unit=m_unit)
        grav = grid.gravity if hydrostatic_gravity is None else hydrostatic_gravity

        R2 = grid.R[:, None]**2
        z_c = grid.z[None, :]
        if grav == "spherical":
            # Exact integral of -g_z / c_s^2 between adjacent vertical centers j-1 and j
            r_m = np.sqrt(R2 + z_c[:, :-1]**2)
            r_p = np.sqrt(R2 + z_c[:, 1:]**2)
            cs2_mid = 0.5 * (cs2_arr[:, :-1] + cs2_arr[:, 1:])
            dphi = G * Mstar * (1.0 / r_p - 1.0 / r_m)
            log_step = dphi / cs2_mid
        elif grav == "cylindrical":
            Om2 = (G * Mstar / grid.R**3)[:, None]
            dz_mid = z_c[:, 1:] - z_c[:, :-1]
            z_avg = 0.5 * (z_c[:, :-1] + z_c[:, 1:])
            cs2_mid = 0.5 * (cs2_arr[:, :-1] + cs2_arr[:, 1:])
            log_step = -Om2 * z_avg * dz_mid / cs2_mid
        else:
            raise ValueError(f"Unknown hydrostatic_gravity {grav!r}")

        log_p = np.zeros(shape, dtype=np.float64)
        log_p[:, 1:] = np.cumsum(log_step, axis=1)
        log_p -= log_p[:, :1]
        unnorm_rho = np.exp(np.clip(log_p, -700.0, 50.0)) / cs2_arr
        col_half = (unnorm_rho * grid.dz_cell[None, :] * grid.active).sum(axis=1)
        scale = np.divide(0.5 * sig_arr, col_half, out=np.zeros_like(sig_arr), where=col_half > 0)
        rho_arr = np.maximum(unnorm_rho * scale[:, None], rho_floor)

        return cls.from_2d(
            grid=grid,
            rho_g=rho_arr,
            T=T_arr,
            Mstar=Mstar,
            alpha=alpha,
            mu=mu,
            vr_gas=vr_gas,
            sigma_g=sig_arr,
            m_unit=m_unit,
        )
