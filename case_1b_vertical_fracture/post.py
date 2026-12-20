"""Case 1b: table and figures of the paper (python post.py).

The case has no exact solution: the errors of the table and of the cost figure are estimates
from the partner of each run (paperlib.Estimates; ``python run.py partners``).
``python post.py check`` prints the numbers quoted in the text: observed orders, estimated errors
on three grids, distances from the reference."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import LEVELS, REFERENCE, SEQUENCES, SWEEP, P, rule, study  # noqa: E402
from src import analysis as A  # noqa: E402

GRID_LABELS = {1: r"$40\times40$ squares"}   # names of the grids in the paper
_proj = {}


def ref_on(level, t, ref=REFERENCE):
    """Reference saturation averaged on the matrix cells of the grid of the given level."""
    if (ref, level, t) not in _proj:
        r = study.get(*ref)
        _proj[(ref, level, t)] = A.project(r.outs[t], study.grid(ref[1]), study.grid(level))
    return _proj[(ref, level, t)]


E = P.Estimates(study)                                       # estimated errors (table, cost figure)
EREF = P.Errors(study, ref_on, tag=P.run_name(*REFERENCE))   # distances from the reference (check)


def error(run, times=None):
    """Estimated L1 error (used by method/ablation.py)."""
    return E.l1(run, times)


def check():
    """Numbers quoted in the text."""
    E.report(SEQUENCES, REFERENCE, pairs=(("PPU", "FVC"), ("HU-B24", "FVC")))
    print("distance from the reference against the estimated error, grid of the table [1e-2]: d_W, E_W | d_1, E_1")
    for s in P.COMPARED:
        r = study.get(s, LEVELS[0], rule(LEVELS[0]) if s == "FVC" else 1.0)
        print(f"   {s:7s} {100 * EREF.w1(r):5.2f} {100 * E.w1(r):5.2f} | {100 * EREF.l1(r):5.2f} {100 * E.l1(r):5.2f}")


def table():
    rows = [(s, lev, rule(lev) if s == "FVC" else 1.0, None) for lev in LEVELS for s in P.ALL_SCHEMES]
    P.write_table(study, rows, E, GRID_LABELS)


def map_columns(level=1):
    """(title, grid, {time: S}) of the reference and the schemes (also method/fig_case1_maps.py)."""
    cols = [(P.REF_LABEL, study.grid(REFERENCE[1]), study.get(*REFERENCE).outs)]
    for s in P.ALL_SCHEMES:
        cols.append((s, study.grid(level), study.get(s, level, rule(level) if s == "FVC" else 1.0).outs))
    return cols


def fig_cost():
    panels = [("", lev, None, SWEEP) for lev in LEVELS]
    P.work_precision(study, panels, E.w1, "case1b_cost", rule={(lev, None): rule(lev) for lev in LEVELS},
                     ylabel=P.EST_YLABEL)


if __name__ == "__main__":
    if "check" in sys.argv[1:]:
        check()
    else:
        table()
        fig_cost()
