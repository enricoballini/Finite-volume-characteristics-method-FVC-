"""Ablation study of the discussion: FVC with one ingredient removed, at the time step of the
tables.  FVC-oldvel: no prediction, the velocity is evaluated at S^n (also run with a quarter of
the step).  FVC-oneflux: the interfaces are treated as faces (one flux function for the whole
connection).

The table gives the error of FVC (against the resolved reference in Case 1a, estimated from its
partner in Cases 1b, 1c and 2a) and the L1 distance of every reduced version from FVC on the same
grid: mean over the output times and value at the final time.  With E the error of FVC and d the
distance of a version from FVC, the error of that version lies between d - E and d + E (triangle
inequality): a version at a distance above 2 E is less accurate than FVC, and one at a distance
far below E is as accurate.  The distance needs no reference and no partner of the reduced
versions, whose errors need not decrease regularly with the grid.

    python ablation.py        # runs (a few minutes) and prints the table
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASES = [("Case 1a", "case_1a_horizontal_barrier", 1, 1), ("Case 1b", "case_1b_vertical_fracture", 1, None),
         ("Case 1c", "case_1c_inclined_barrier", 1, None), ("Case 2a", "case_2a_fracture_network", 1, None)]


def load_post(folder):
    """Import the post-processing module of a test case (its error measure and study)."""
    d = os.path.join(HERE, "..", folder)
    for name in ("run", "post"):
        sys.modules.pop(name, None)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("post", os.path.join(d, "post.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.remove(d)
    return mod


if __name__ == "__main__":
    lines = []
    for title, folder, level, nx in CASES:
        post = load_post(folder)
        est = P.Estimates(post.study, nx=nx)    # distances between two runs of the case
        f = post.rule(level)
        T = post.study.data["T"]
        fvc = post.study.get("FVC", level, f, nx)
        e_all, e_end = post.error(fvc), post.error(fvc, times=[T])
        row = [title, f"{100 * e_all:.2f} & {100 * e_end:.2f}"]
        # the two reduced versions with the step of the rule; the version without prediction also
        # with a quarter of that step
        for v, fac in (("FVC-oldvel", f), ("FVC-oldvel", f / 4), ("FVC-oneflux", f)):
            post.study.run(v, level, fac, nx=nx)
            r = post.study.get(v, level, fac, nx)
            d_all = est.d1(r, fvc, level)
            d_end = est.d1(r, fvc, level, times=[T])
            row.append(f"{100 * d_all:.2f} & {100 * d_end:.2f}")
            print(f"{title} {v} dt*{fac:g}: distance from FVC / error of FVC: mean {d_all / e_all:.2f}, at T {d_end / e_end:.2f}")
        lines.append(" & ".join(row) + r" \\")
        c0 = post.study.cost(fvc)
        c1 = post.study.cost(post.study.get("FVC-oldvel", level, f, nx))
        c4 = post.study.cost(post.study.get("FVC-oldvel", level, f / 4, nx))
        print(f"{title}: cost without prediction relative to FVC: same step {c1['flops'] / c0['flops']:.2f} (flops) "
              f"{c1['time'] / c0['time']:.2f} (time); quarter step {c4['flops'] / c0['flops']:.2f} (flops) "
              f"{c4['time'] / c0['time']:.2f} (time)")
    print("\n".join(lines))
    open(os.path.join(HERE, "ablation_table.tex"), "w").write("\n".join(lines) + "\n")
