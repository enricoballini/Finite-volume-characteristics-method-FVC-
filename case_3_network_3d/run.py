"""Case 3: three-dimensional fracture network with small features.

Case 3 of Ballini et al. (2024); geometry of the 3D benchmark of Berre et al. (2021).  Eight
conductive fractures in a box of size 1 x 2.25 x 1, gravity along y, heavy phase initially in the
upper half.  K_matrix = 100, K_fracture = k_perp = 1e4, aperture 0.01, porosity 0.2, T = 0.01,
nominal time step dt = 1e-5, Newton tolerance 2e-5.

Grids (stored in ../meshes_pp, made by make_grids.py with PorePy):
    s2     coarse grid,  7 804 cells  (minutes per run on one core)
    s1p4   fine grid,   17 603 cells  (ten to fifteen minutes per run)
    L1     grid of level 1 of the benchmark, 165 960 cells: the reference solution

Reference solution (REFERENCE, REFERENCE2): GOD-resolved is GOD on L1 with dt/8.  Its
uncertainty is its distance from GOD with about twice the cell size and twice the time step, the
fine grid with dt/4, as in Cases 1a and 1c.  The run on L1 takes about 12 hours with 12 Pardiso
threads and about 3 GB of memory.

Usage (use a Python with pypardiso, otherwise SuperLU is used and the runs on L1 are out of
reach):

    python run.py                 # all runs of the coarse grid
    python run.py s1p4            # the runs of the fine grid (nominal step)
    python run.py s2 FVC 8        # a single run: grid, scheme, time-step factor
    python run.py reference       # the reference solution and the second one (uncertainty)
    python run.py ablation        # FVC without one ingredient, coarse grid, nominal step
    python run.py units s1p4      # unit costs of a grid (quiet machine)

Runs that are already stored in results/ are skipped.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASE = "3"
GRIDS = {"s2": "s2", "s1p4": "s1p4"}     # the grids of the comparison
# time-step factors (multiples of the nominal step of Ballini et al. 2024) on each grid: the
# sweep of the cost figure on the coarse grid, the nominal step on the fine grid
SWEEP = {"s2": {s: (64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.25) for s in P.ALL_SCHEMES},
         "s1p4": {s: (1.0,) for s in P.ALL_SCHEMES}}

ABLATION = ("FVC-oldvel", "FVC-oneflux")   # reduced versions of FVC (discussion of the paper)

# reference solutions: (scheme, grid, time-step factor)
REFERENCE = ("GOD", 1, 0.125)        # GOD-resolved, on the grid L1
REFERENCE2 = ("GOD", "s1p4", 0.25)   # uncertainty of GOD-resolved: about twice its cell size and step

study = P.Study(CASE, HERE)


def runs(grid):
    """All runs of a grid, the cheapest (largest steps) first."""
    factors = sorted({f for fs in SWEEP[grid].values() for f in fs}, reverse=True)
    return [(s, GRIDS[grid], f) for f in factors for s in P.ALL_SCHEMES if f in SWEEP[grid][s]]


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "units":
        for gname in a[1:] or ["s2"]:
            print(gname, study.units(GRIDS[gname]))
    elif a and a[0] == "ablation":
        for scheme in ABLATION:
            study.run(scheme, GRIDS["s2"], 1.0)
    elif a and a[0] == "reference":
        for ref in (REFERENCE2, REFERENCE):
            study.run(*ref)
    elif len(a) >= 3:
        study.run(a[1], {**GRIDS, "L1": 1}[a[0]], float(a[2]), verbose="-v" in a)
    else:
        for scheme, level, f in runs(a[0] if a else "s2"):
            study.run(scheme, level, f)
