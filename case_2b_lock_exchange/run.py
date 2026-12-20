"""Case 2b: lock exchange in a fracture network (not in Ballini et al. 2024).

Unit square with the ten fractures of benchmark 3 of Flemisch et al. (2018), as in Case 2a, and
the matrix of Case 1 (K = 1, porosity 0.25): eight conductive fractures (K_f = k_perp = 100) and
two barriers (K_f = k_perp = 0.01), aperture 0.01.  The heavy phase initially fills the left half
of the domain.  It slumps under the light phase as a gravity current: the flow has a net total
velocity from the start and its stratification is stable, unlike in the other cases, so the
reference solutions converge without fingers.  Conforming triangular grids of mesh size
0.025 / 2^level (the grids of Case 2a).  T = 3, nominal time step dt = 0.1 (that of Cases 1b and
1c, which have the same matrix).

The case has no exact solution.  The error of a run is estimated from its partner, the run of the
same scheme on the next finer grid with half the time step (paperlib.Estimates).

Reference (figures and consistency check): the same reduced model on the grid of level 2 with
dt / 8, fully implicit Godunov scheme.

Usage (one process):

    python run.py             # all runs of levels 0 and 1
    python run.py reference   # the reference solution as well
    python run.py units       # unit costs of the two grids (quiet machine)
    python run.py partners    # partner runs: level 1 for the sweeps of level 0, level 2 for the
                              # runs of the table of level 1 (PPU and HU-B24: an hour each), and
                              # the reference scheme on level 1
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASE = "2b"
LEVELS = (0, 1)                                 # 4 420 and 16 242 cells
# time-step factors; the fully implicit schemes also with dt / 8, because their cost still
# decreases at dt / 4 (fewer rejected steps)
SWEEP = {lev: {s: (4.0, 2.0, 1.0, 0.5, 0.25) + (() if s == "FVC" else (0.125,))
              for s in (P.ALL_SCHEMES if lev == 0 else P.SCHEMES)}   # GOD: cost figure (level 0)
         for lev in LEVELS}
REFERENCE = ("GOD", 2, 0.125)

# partners (paperlib.Estimates): level 1 with half the step for every run of level 0; level 2
# for the runs of the table on level 1 only (the sweeps of level 1 would need days)
PARTNERS = ([(s, 1, f / 2) for s, fs in SWEEP[0].items() for f in fs]
            + [("FVC", 2, 0.25), ("PPU", 2, 0.5), ("HU-B24", 2, 0.5), ("GOD", 2, 0.5)])
# grids with the same Courant number: observed orders and estimated error of the reference
SEQUENCES = {"FVC": [(0, 1.0), (1, 0.5), (2, 0.25)], "PPU": [(0, 2.0), (1, 1.0), (2, 0.5)],
             "HU-B24": [(0, 2.0), (1, 1.0), (2, 0.5)], "GOD": [(1, 0.25), (2, 0.125)]}

study = P.Study(CASE, HERE)


def rule(level):
    """Time-step factor of FVC given by the Courant rule."""
    return P.rule_dtfac(CASE, level)


if __name__ == "__main__":
    a = sys.argv[1:]
    if "partners" in a:
        for cfg in PARTNERS + [(s, lev, f) for s, seq in SEQUENCES.items() for lev, f in seq]:
            study.run_fast(*cfg)
    elif "units" in a:
        for level in LEVELS:
            print(level, study.units(level))
    else:
        for level in LEVELS:
            for scheme, factors in SWEEP[level].items():
                for f in factors:
                    study.run(scheme, level, f)
        if "reference" in a:
            study.run(*REFERENCE)
