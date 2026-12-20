"""Case 2a: two-dimensional fracture network (Case 2 of Ballini et al. 2024).

Unit square with the ten fractures of benchmark 3 of Flemisch et al. (2018): eight conductive
fractures (K = k_perp = 100, as the matrix) and two barriers (K = k_perp = 0.01), aperture 0.01,
porosity 0.25; the heavy phase is initially above y = 0.5.  Conforming triangular grids of mesh
size 0.025 / 2^level.  T = 0.05, nominal time step dt = 2e-3.

The case has no exact solution.  The error of a run is estimated from its partner, the run of the
same scheme on the next finer grid with half the time step (paperlib.Estimates).

Reference (figures and consistency check): the same reduced model on the grid of level 2 with
dt / 8, fully implicit Godunov scheme with the series connection on the interfaces (hours on one
core).  FVC on the same grid with dt / 8 (about ten minutes) is the partner of its run of the
table on level 1.

Usage (one process; the runs of level 1 take up to half an hour each for PPU and HU-B24):

    python run.py             # all runs of levels 0 and 1
    python run.py reference   # the reference solution as well
    python run.py partners    # partner runs: level 1 for the sweeps of level 0, level 2 for the
                              # runs of the table of level 1 (PPU and HU-B24: an hour each), and
                              # the reference scheme on level 1
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASE = "2a"
LEVELS = (0, 1)                                 # 4 3xx and 16 xxx cells
# time-step factors; on level 1 the baselines are not run at 4 dt (they only cut it back)
SWEEP = {0: {s: (4.0, 2.0, 1.0, 0.5, 0.25) for s in P.ALL_SCHEMES},
         1: {"FVC": (4.0, 2.0, 1.0, 0.5, 0.25), "PPU": (2.0, 1.0, 0.5, 0.25), "HU-B24": (2.0, 1.0, 0.5, 0.25)}}
REFERENCE = ("GOD", 2, 0.125)     # fully implicit, interface coupling of the baselines
REFERENCE_FVC = ("FVC", 2, 0.125)

# partners (paperlib.Estimates): level 1 with half the step for every run of level 0; level 2
# for the runs of the table on level 1 only (the sweeps of level 1 would need days)
PARTNERS = ([(s, 1, f / 2) for s, fs in SWEEP[0].items() for f in fs]
            + [("FVC", 2, 0.125), ("PPU", 2, 0.5), ("HU-B24", 2, 0.5), ("GOD", 2, 0.5)])
# grids with the same Courant number: observed orders and estimated error of the reference
SEQUENCES = {"FVC": [(0, 0.5), (1, 0.25), (2, 0.125)], "PPU": [(0, 2.0), (1, 1.0), (2, 0.5)],
             "HU-B24": [(0, 2.0), (1, 1.0), (2, 0.5)], "GOD": [(1, 0.25), (2, 0.125)]}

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
        for scheme, factors in SWEEP[level].items():
            for f in factors:
                study.run(scheme, level, f)
        study.units(level)
    if "reference" in sys.argv[1:]:
        study.run(*REFERENCE_FVC)
        # SuperLU, as in the paper: with Pardiso, Newton takes another sequence of time steps
        study.run(*REFERENCE, solver="superlu")
