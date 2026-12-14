# dustrelax

Estimate steady, size-resolved dust distributions in axisymmetric protoplanetary disks. Given the gas structure, grain properties, turbulence and initial dust budget, dustrelax computes a local collision equilibrium and then solves for the dust distribution in radius and height.

## Quick start

From the repository root, in a Python environment with NumPy and SciPy available or installable, run

```bash
python -m pip install .
python examples/ring_demo.py
```

The example uses a small pressure bump and closed boundaries. It writes `ring_demo.npz` in the current directory. This is a coarse demonstration for checking the installation.

## Inputs and outputs

Use CGS units unless otherwise indicated. Supply a surface density and temperature to `GasDisk.from_1d`, or use `GasDisk.from_2d` for a prescribed gas density and temperature field. The grid covers the upper half of a midplane-symmetric disk.

```python
import numpy as np
with np.load("ring_demo.npz") as data:
    print(data["eps"].shape)  # radius, height, grain size
    print(data["sigma_d"])   # two-sided dust surface density in g/cm^2
```

Check the target cell status and the relaxation convergence flag before interpreting a solution. The package can use a NumPy/SciPy backend or compile native kernels on first use. Memory requirements increase with grid resolution and the number of size bins.

## License

MIT
