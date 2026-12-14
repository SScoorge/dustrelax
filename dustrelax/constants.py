"""Unified CGS physical constants for dustrelax.

All modules in `dustrelax` import constants exclusively from this file to guarantee
strict consistency across hydrostatic gas equilibrium, target solvers, and 2D transport.
"""

import math

G: float = 6.67430e-8                   # Gravitational constant [cm^3 g^-1 s^-2]
KB: float = 1.380649e-16                # Boltzmann constant [erg K^-1]
MP: float = 1.67262192369e-24           # Proton mass [g] (default molecular weight unit)
AMU: float = 1.66053906660e-24          # Unified atomic mass unit [g]
MH: float = 1.6735575e-24               # Hydrogen atom mass [g]
AU: float = 1.495978707e13              # Astronomical unit [cm]
MSUN: float = 1.98847e33                # Solar mass [g]
RSUN: float = 6.957e10                  # Solar radius [cm]
SIGMA_SB: float = 5.670374419e-5        # Stefan-Boltzmann constant [erg cm^-2 s^-1 K^-4]
YEAR: float = 31557600.0                # Julian year [s]

# Collisional microphysics constants
SIGMA_H2: float = 2.0e-15               # H2 collisional cross section [cm^2]
# Prefactor of Brownian dv^2 = BROWN * mu * (m1 + m2)/(m1*m2) * c_s^2 = 8 k_B T / (pi * m_red)
BROWN: float = 8.0 * MP / math.pi       # 4.2592967532662155e-24 [g]
