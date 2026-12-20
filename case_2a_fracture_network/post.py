"""Case 2a: table and figures of the paper (python post.py).

The case has no exact solution: the errors of the table and of the cost figure are estimates
from the partner of each run (paperlib.Estimates; ``python run.py partners``).  The cost figure
shows the coarse grid, whose time-step sweeps have partners on the fine grid.
``python post.py check`` prints the numbers quoted in the text."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import LEVELS, REFERENCE, SEQUENCES, SWEEP, P, rule, study  # noqa: E402
from src import analysis as A  # noqa: E402

TIMES = (0.013, 0.05)   # maps shown in the figure
GRID_LABELS = {0: "coarse grid", 1: "fine grid"}   # names of the grids in the paper
_proj = {}


def ref_on(level, t, ref=REFERENCE):
    """Reference saturation averaged on the matrix cells of the grid of the given level."""
    key = (ref, level, t)
    if key not in _proj:
        r = study.get(*ref)
        _proj[key] = A.project(r.outs[t], study.grid(ref[1]), study.grid(level))
    return _proj[key]


E = P.Estimates(study)                                       # estimated errors (table, cost figure)
EREF = P.Errors(study, ref_on, tag=P.run_name(*REFERENCE) + "-q")   # distances from the reference (check)


def error(run, times=None):
    """Estimated L1 error (used by method/ablation.py and method/validation.py)."""
    return E.l1(run, times)


def table():
    rows = [(s, lev, rule(lev) if s == "FVC" else 1.0, None) for lev in LEVELS for s in P.ALL_SCHEMES]
    P.write_table(study, rows, E, GRID_LABELS)


def check():
    """Numbers quoted in the text."""
    E.report(SEQUENCES, REFERENCE, pairs=(("PPU", "FVC"), ("HU-B24", "FVC")))
    print("distance from the reference against the estimated error, runs of the table [1e-2]: d_W, E_W | d_1, E_1")
    for lev in LEVELS:
        for s in P.COMPARED:
            r = study.get(s, lev, rule(lev) if s == "FVC" else 1.0)
            if r is not None and E.partner(r) is not None:
                print(f"   L{lev} {s:7s} {100 * EREF.w1(r):5.2f} {100 * E.w1(r):5.2f} | {100 * EREF.l1(r):5.2f} {100 * E.l1(r):5.2f}")
    print("estimated errors at the single output times, runs of the table [1e-2]: E_W | E_1")
    for lev in LEVELS:
        for s in P.COMPARED:
            r = study.get(s, lev, rule(lev) if s == "FVC" else 1.0)
            if r is not None and E.partner(r) is not None:
                print(f"   L{lev} {s:7s} " + " ".join(f"{100 * E.w1(r, [t]):5.2f}" for t in study.data["out"])
                      + " | " + " ".join(f"{100 * E.l1(r, [t]):5.2f}" for t in study.data["out"]))


def fig_solution(level=1):
    cols = [(P.REF_LABEL, study.grid(REFERENCE[1]), study.get(*REFERENCE).outs)]
    for s in P.ALL_SCHEMES:
        cols.append((s, study.grid(level), study.get(s, level, rule(level) if s == "FVC" else 1.0).outs))
    P.solution_maps(cols, TIMES, "case2a_solution", time_label=r"$t={:g}$")


def fig_cost(level=0):
    P.work_precision(study, [("", level, None, SWEEP[level])], E.w1, "case2a_cost",
                     rule={(level, None): rule(level)}, ylabel=P.EST_YLABEL)


if __name__ == "__main__":
    if "check" in sys.argv[1:]:
        check()
    else:
        table()
        fig_solution()
        fig_cost()
