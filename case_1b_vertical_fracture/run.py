"""Case 1b: vertical conductive fracture (Case 1.b of Ballini et al. 2024).

Unit square with a vertical fracture from (0.5, 0.3) to (0.5, 1) that is ten times more permeable
than the matrix (K_fracture = 10, K_matrix = 1, k_perp = 0.1, aperture 0.01, porosity 0.25); the
heavy phase is initially above y = 0.5.  Cartesian grids of n x n cells, n = 20 * 2^level.
T = 5, nominal time step dt = 0.1.

The case has no exact solution.  The error of a run is estimated from its partner, the run of the
same scheme on the next finer grid with half the time step (paperlib.Estimates).

Reference (figures and consistency check): the same reduced model on the grid of level 3
(160 x 160) with dt / 8, fully implicit Godunov scheme (about half an hour on one core).

Usage (one process; without the reference the case takes a few minutes):

    python run.py            # runs of the table and of the cost figure, reference
    python run.py partners   # partner runs (80 x 80) and third grids (160 x 160): ten minutes
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASE = "1b"
LEVELS = (1,)                                   # 40 x 40 cells
SWEEP = {s: (4.0, 2.0, 1.0, 0.5, 0.25) for s in P.ALL_SCHEMES}   # time-step factors
REFERENCE = ("GOD", 3, 0.125)

# partners of the runs of level 1 (paperlib.Estimates): level 2 with half the step
PARTNERS = [(s, lev + 1, f / 2) for lev in LEVELS for s in P.ALL_SCHEMES for f in SWEEP[s]]
# three grids with the same Courant number: observed orders and estimated error of the reference
SEQUENCES = {"FVC": [(1, 1.0), (2, 0.5), (3, 0.25)], "PPU": [(1, 1.0), (2, 0.5), (3, 0.25)],
             "HU-B24": [(1, 1.0), (2, 0.5), (3, 0.25)], "GOD": [(1, 0.5), (2, 0.25), (3, 0.125)]}

study = P.Study(CASE, HERE)


def rule(level):
    """Time-step factor of FVC given by the Courant rule."""
    return P.rule_dtfac(CASE, level)


if __name__ == "__main__":
    if "partners" in sys.argv[1:]:
        for cfg in PARTNERS + [(s, lev, f) for s, seq in SEQUENCES.items() for lev, f in seq]:
            study.run_fast(*cfg)
        sys.exit()
    for level in LEVELS:
        for scheme, factors in SWEEP.items():
            for f in factors:
                study.run(scheme, level, f)
        study.units(level)
    study.run(*REFERENCE)
