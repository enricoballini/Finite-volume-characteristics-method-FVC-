"""Case 3 (three-dimensional) on the PorePy grids of meshes_pp (case_3_network_3d/make_grids.py).
Dimensionless units, g = 1, rho = (1, 0.5), mu = (1, 1)."""
import os

import numpy as np

from . import mesh
from .fluxes import Fluid

HERE = os.path.dirname(os.path.abspath(__file__))
GRIDDIR = os.path.join(HERE, "..", "meshes_pp")

CASES = {
    # Case 3: 3D benchmark geometry, gravity along y (height 2.25), Newton tol 2e-5 as in Ballini et al. (2024)
    "3": dict(T=0.01, dt=1e-5, out=[1.3e-4, 5e-4, 1e-3, 2.86e-3, 5e-3, 1e-2], z0=1.125, ztop=2.25,
              tol=2e-5,
              # permeabilities of the grids (make_grids.py), for the Wasserstein distance: matrix,
              # and the eight fractures along them
              K_m=100.0, K_f=[1e4] * 8),
}

_cache = {}


def grid_name(case, level):
    return f"case{case}_L{level}" if isinstance(level, (int, np.integer)) else f"case{case}_{level}"


def make_grid(case, level=0):
    key = (case, level)
    if key not in _cache:
        g = mesh.load_dfm(os.path.join(GRIDDIR, grid_name(case, level) + ".npz"))
        g.info["case"] = case
        if case == "3" and "half" in g.info:
            # all fractures of Case 3 are more permeable than the matrix, along and across:
            # no interface is a barrier, so none gets two flux functions (fvc.py)
            g.info["half"]["barrier"] = np.zeros(g.nf, bool)
        _cache[key] = g
    return _cache[key]


def fluid():
    return Fluid(rho=(1.0, 0.5), c=(1e-4, 1e-4), mu=(1.0, 1.0), g=1.0)


def initial_state(g, fl, case):
    """Heavy phase above mid-height, hydrostatic pressure."""
    c = CASES[case]
    z0, ztop = c["z0"], c["ztop"]
    S = (g.z > z0 + 1e-12).astype(float)
    r0, r1 = fl.rho0
    z = g.z
    p = np.where(z >= z0, r0 * fl.g * (ztop - z), r0 * fl.g * (ztop - z0) + r1 * fl.g * (z0 - z))
    return np.concatenate([p, S])
