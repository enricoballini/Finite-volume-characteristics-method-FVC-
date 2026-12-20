"""Case 0: homogeneous column (verification against an exact solution; not in Ballini et al. 2024).

Column of height 1 without fractures, matrix and fluids of Case 1a (K = 1, porosity 0.25), heavy
phase initially above y = 0.5.  The total velocity vanishes and the saturation obeys a scalar
conservation law whose solution is a Riemann fan until the fronts reach the walls at t = 0.903
(src/exact.Column): a shock, a rarefaction through the sonic point and a second shock.
T = 0.8.  Grids: 1 x n cells, n = 20 * 2^level.  All schemes use the time step of the Courant
rule of FVC, 0.2 / 2^level (Courant number 3.2 on every grid).  GOD is the scheme of the reference
solutions of the other cases.

    python run.py            # all runs (a minute)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASE = "0"
NX = 1                          # column
LEVELS = (0, 1, 2, 3, 4, 5)     # n = 20 ... 640
SCHEMES = P.COMPARED + ("GOD",)

study = P.Study(CASE, HERE)


def rule(level):
    """Time-step factor given by the Courant rule of FVC (used by all schemes in this case)."""
    return P.rule_dtfac(CASE, level, NX)


def dtfac(scheme, level):
    """Time-step factor of a scheme: the rule of FVC for all schemes."""
    return rule(level)


if __name__ == "__main__":
    for level in LEVELS:
        for scheme in SCHEMES:
            study.run(scheme, level, dtfac(scheme, level), nx=NX)
