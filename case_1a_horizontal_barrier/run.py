"""Case 1a: horizontal barrier (Case 1.a of Ballini et al. 2024).

Unit square with a horizontal fracture at y = 0.5 that is less permeable than the matrix
(k_perp = 0.1, K_matrix = 1, aperture 0.01, porosity 0.25); the heavy phase is initially above it.
The problem does not depend on x, so it is solved on a column of 1 x n cells, n = 20 * 2^level.
T = 20, nominal time step dt = 0.4.

Reference: the fracture resolved as a layer of thickness eps with permeability k_perp (16 cells
across the layer), fully implicit Godunov scheme, dt = 0.4 / 128 (``python run.py reference``).
A second reference with half the resolution in space and time (8 cells across the layer,
dt = 0.4 / 64) gives the uncertainty of the first one.  For eps -> 0 the problem has an exact
solution (src/exact.BarrierColumn), used in post.py for the convergence study on the grids
CONV_LEVELS.

GOD, the scheme of the references, is also run on the grids of the reduced model, as a fourth
scheme: there it has the series connection and a single flux function at the barrier.

Usage (one process; the whole case takes a few minutes, the references about ten):

    python run.py            # all runs
    python run.py reference  # recompute the resolved references
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import cases, mesh, sim  # noqa: E402
from src import paperlib as P  # noqa: E402

CASE = "1a"
NX = 1                      # column
LEVELS = (0, 1)             # n = 20 and n = 40: the cell sizes 0.05 and 0.025 of Ballini et al. (2024)
CONV_LEVELS = (0, 1, 2, 3, 4)   # n = 20 ... 320: convergence study against the exact solution
BASE = (4.0, 2.0, 1.0, 0.5, 0.25)   # time-step factors of PPU and HU-B24
REF = os.path.join(HERE, "results", "reference_resolved.npz")
REF2 = os.path.join(HERE, "results", "reference_resolved_coarse.npz")

study = P.Study(CASE, HERE)


def rule(level):
    """Time-step factor of FVC given by the Courant rule."""
    return P.rule_dtfac(CASE, level, NX)


SCHEMES = P.COMPARED + ("GOD",)     # GOD: the scheme of the references, on the reduced model


def sweep(level):
    r = rule(level)
    return {"FVC": tuple(r * f for f in (4.0, 2.0, 1.0, 0.5)), "PPU": BASE, "HU-B24": BASE, "GOD": BASE}


def reference(nsub=16, dtfac=2.0 ** -7, path=REF):
    """Resolved fracture: 1D column of height 1 + eps, layer of permeability k_perp."""
    c = cases.CASES[CASE]
    fl = cases.fluid(CASE)
    eps, kp = c["eps"][0], c["kperp"][0]
    h = eps / nsub
    ny = int(round((1 + eps) / h))
    nodes, cells, xs, ys = mesh.cartesian(1, ny, 1.0, 1 + eps)
    yc = 0.5 * (ys[:-1] + ys[1:])
    layer = (yc > 0.5) & (yc < 0.5 + eps)
    prm = dict(K_m=np.where(layer, kp, c["K_m"]), poro_m=c["poro"], K_f=[], kperp=[], eps=[], poro_f=[])
    g = mesh.build_dfm(nodes, cells, np.zeros((0, 2), int), np.zeros(0, int), prm)
    x0 = cases.initial_state(g, fl, z0=0.5 + eps, ztop=1 + eps)
    m = sim.Model(g, fl, sim.Scheme("GOD"))
    x, outs, st = sim.simulate(m, x0, c["T"], c["dt"] * dtfac, out_times=c["out"])
    yr = np.where(yc > 0.5 + eps, yc - eps, np.where(yc > 0.5, 0.5, yc))  # reduced coordinate
    np.savez_compressed(path, y=yr, layer=layer, dy=np.diff(ys), **{f"S_{t:.6g}": v for t, v in outs.items()})
    print("reference:", ny, "cells,", st.total_its, "Newton iterations", flush=True)


if __name__ == "__main__":
    if "reference" in sys.argv[1:] or not os.path.exists(REF):
        reference()
    if "reference" in sys.argv[1:] or not os.path.exists(REF2):
        reference(nsub=8, dtfac=2.0 ** -6, path=REF2)
    for level in LEVELS:
        for scheme, factors in sweep(level).items():
            for f in factors:
                study.run(scheme, level, f, nx=NX)
        study.units(level, NX, scheme="GOD")
    for level in CONV_LEVELS:    # the baselines with the step of Ballini et al. and with that of FVC
        study.run("FVC", level, rule(level), nx=NX)
        for scheme in ("PPU", "HU-B24", "GOD"):
            for f in (1.0, rule(level)):
                study.run(scheme, level, f, nx=NX)
