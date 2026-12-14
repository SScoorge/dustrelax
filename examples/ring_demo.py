"""Minimal pressure bump demo. Run after installing dustrelax."""
import numpy as np
import dustrelax as dr
from dustrelax.constants import AU, MSUN

grid = dr.Grid2D.create(Re=np.linspace(70, 130, 13)*AU,
                        ze=np.linspace(0, 12, 9)*AU)
r = grid.R / AU
sigma = 25 * np.exp(-0.5*((r-100)/23)**2)
gas = dr.GasDisk.from_1d(grid, sigma_g=sigma, T=12.3*(r/100)**-0.5,
                         Mstar=1.9*MSUN, alpha=1e-3, mu=2.3)
sizes = dr.SizeGrid.logspace(a_min=5e-5, a_max=10., na=36, rho_s=1.67)
vfrag = 500.0
target = dr.solve_equilibrium_target(gas, sizes, vfrag=vfrag, xi=11/6)
print("Closed box:", target.n_converged, "converged,", target.n_frozen,
      "frozen,", target.n_failed, "failed")
result = dr.solve_relaxation(gas, sizes, target, vfrag=vfrag,
                             boundary=dr.BoundaryConfig(),
                             budget=dr.InitialDustProfile(eps_init=0.01))
print(result.backend_used, result.converged, result.iterations, result.eps.shape)
if not result.converged or target.n_failed:
    raise RuntimeError("Check convergence before using the solution")
rho_d = result.eps * gas.rho_g[:, :, None]
sigma_d = result.sigma_d(gas)
print("Peak dust column at", r[sigma_d.argmax()], "au")
np.savez_compressed("ring_demo.npz", R_au=r, z_au=grid.z/AU, a_cm=sizes.a,
                    eps=result.eps, eps_tot=result.eps_tot, rho_d=rho_d,
                    sigma_d=sigma_d, f_eq=target.f_eq, f_star=result.f_star,
                    P=result.p_survival)
