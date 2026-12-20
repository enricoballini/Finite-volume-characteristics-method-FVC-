"""Validation of the error estimates of the paper (src/paperlib.Estimates) where exact
solutions exist, and the numbers behind them in the other cases.

The error of a run is estimated from its partner, the run of the same scheme on the next finer
grid with half the time step: E = D / (1 - 2^-p), D the distance between the two.

    python estimates.py exact     # Cases 0 and 1a: estimate against the exact error
    python estimates.py cases     # Cases 1b, 1c, 2a, 2b: orders, estimates, consistency checks
    python estimates.py validation  # table of the paper: Case 0, the error measured in three ways
    python estimates.py           # the first two

The partner runs must exist (``python run.py partners`` in the case folders).
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

CASES = ("case_1b_vertical_fracture", "case_1c_inclined_barrier", "case_2a_fracture_network", "case_2b_lock_exchange")


def load_post(folder):
    d = os.path.join(HERE, "..", folder)
    for name in ("run", "post"):
        sys.modules.pop(name, None)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("post", os.path.join(d, "post.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.remove(d)
    return mod


def exact_case0():
    """Case 0: estimate / exact error for the four schemes on the grids that have a finer one."""
    post = load_post("case_0_homogeneous_column")
    est = P.Estimates(post.study, nx=post.NX)
    lev = post.LEVELS
    print("Case 0: estimated error / exact error on the grids n = " + ", ".join(str(post.n_cells(l)) for l in lev[:-1]))
    lo, hi = [9, 9], [0, 0]
    D = {}
    for s in post.SCHEMES:
        runs = [post.study.get(s, l, post.dtfac(s, l), post.NX) for l in lev]
        true = [(post.E.w1(r), post.E.l1(r)) for r in runs]
        d = [est.distance(a, b, a.summary["level"]) for a, b in zip(runs[:-1], runs[1:])]
        D[s] = (d, true)
        for j, nm in ((0, "E_W"), (1, "E_1")):
            ratio = [d[i][j] * est.factor(j) / true[i][j] for i in range(len(d))]
            order = [np.log2(true[i][j] / true[i + 1][j]) for i in range(len(d))]
            lo[j], hi[j] = min(lo[j], min(ratio)), max(hi[j], max(ratio))
            print(f"  {s:7s} {nm}: " + " ".join(f"{x:5.2f}" for x in ratio) + "   exact orders " + " ".join(f"{x:4.2f}" for x in order))
    print(f"  range: E_W {lo[0]:.2f} to {hi[0]:.2f}, E_1 {lo[1]:.2f} to {hi[1]:.2f}")
    for j, nm in ((0, "E_W"), (1, "E_1")):
        for s in post.SCHEMES:
            if s == "FVC":
                continue
            te = [D[s][1][i][j] / D["FVC"][1][i][j] for i in range(len(lev) - 1)]
            td = [D[s][0][i][j] / D["FVC"][0][i][j] for i in range(len(lev) - 1)]
            print(f"  {nm} of {s:7s} / FVC: exact " + " ".join(f"{x:5.2f}" for x in te) + "   estimated " + " ".join(f"{x:5.2f}" for x in td)
                  + "   estimated / exact " + " ".join(f"{a / b:4.2f}" for a, b in zip(td, te)))
    # the estimate of a run without a partner, from the next coarser run (Estimates.finest)
    for j, nm in ((0, "E_W"), (1, "E_1")):
        for s in post.SCHEMES:
            d, true = D[s]
            ratio = [d[i][j] / (2.0 ** est.orders[j] - 1.0) / true[i + 1][j] for i in range(len(d))]
            print(f"  from the coarser run, {s:7s} {nm}: estimated / exact " + " ".join(f"{x:5.2f}" for x in ratio))
    # a numerical reference in place of the exact solution: GOD on a four times finer grid, as
    # in the two-dimensional cases
    print("  errors against GOD on the four times finer grid in place of the exact solution [1e-2]:")
    for i, l in enumerate(lev[:-2]):
        ref = post.study.get("GOD", lev[i + 2], post.dtfac("GOD", lev[i + 2]), post.NX)
        delta = (post.E.w1(ref), post.E.l1(ref))
        meas = {s: est.distance(post.study.get(s, l, post.dtfac(s, l), post.NX), ref, l) for s in P.COMPARED}
        for j, nm in ((0, "E_W"), (1, "E_1")):
            true = {s: D[s][1][i][j] for s in P.COMPARED}
            print(f"    n = {post.n_cells(l):4d} {nm}: error of the reference {100 * delta[j]:5.2f} | "
                  + " | ".join(f"{s} measured {100 * meas[s][j]:5.2f} exact {100 * true[s]:5.2f}" for s in P.COMPARED)
                  + f" | PPU / FVC measured {meas['PPU'][j] / meas['FVC'][j]:5.2f} exact {true['PPU'] / true['FVC']:5.2f}"
                  + f" | HU-B24 / FVC measured {meas['HU-B24'][j] / meas['FVC'][j]:5.2f} exact {true['HU-B24'] / true['FVC']:5.2f}")


def exact_case1a():
    """Case 1a: the estimate against the error from the resolved reference (both distances) and
    from the exact solution (upper half), with the time step of the rule on every grid."""
    post = load_post("case_1a_horizontal_barrier")
    est = P.Estimates(post.study, nx=post.NX)
    lev = post.CONV_LEVELS
    print("Case 1a: estimated error against the error from the resolved reference [1e-2], grids n = "
          + ", ".join(str(post.n_cells(l)) for l in lev[:-1]))
    for s in post.SCHEMES:
        runs = [post.study.get(s, l, post.rule(l), post.NX) for l in lev]
        if any(r is None for r in runs):
            print(f"  {s}: runs missing")
            continue
        for j, nm, f in ((0, "E_W", post.E.w1), (1, "E_1", post.E.l1)):
            e = [100 * (est.w1(r) if j == 0 else est.l1(r)) for r in runs[:-1]]
            t = [100 * f(r) for r in runs[:-1]]
            print(f"  {s:7s} {nm}: estimated " + " ".join(f"{x:6.2f}" for x in e) + "   measured " + " ".join(f"{x:6.2f}" for x in t)
                  + "   ratio " + " ".join(f"{a / b:5.2f}" for a, b in zip(e, t)))
        up = [100 * post.upper_error(r.outs, l) for r, l in zip(runs, lev)]
        ny = [post.n_cells(l) for l in lev]
        du = []
        for a, b, la, n in zip(runs[:-1], runs[1:], lev[:-1], ny[:-1]):
            du.append(100 * float(np.mean([np.mean(np.abs(a.outs[t][n // 2:n] - est.on(b, la, t)[n // 2:n])) for t in post.EXACT_TIMES])) * est.factor(1))
        print(f"  {s:7s} upper half, L1: estimated " + " ".join(f"{x:6.2f}" for x in du) + "   exact " + " ".join(f"{x:6.2f}" for x in up[:-1])
              + "   ratio " + " ".join(f"{a / b:5.2f}" for a, b in zip(du, up[:-1])))
    # the consistency check where the limits are known to differ
    print("Case 1a: refinement sequences with the step of the rule, and the consistency check on the finest grid")
    return est.report({s: [(l, post.rule(l)) for l in lev] for s in post.SCHEMES},
                      pairs=(("PPU", "FVC"), ("HU-B24", "FVC"), ("GOD", "FVC"), ("HU-B24", "PPU")))


def validation_table(level=2):
    """Table of the paper (Case 0): the errors of the four schemes on one grid, measured in three
    ways: against the exact solution, with the estimate (paperlib.Estimates), and against GOD on
    the four times finer grid, the kind of reference that the estimate replaces
    (method/estimate_validation_table.tex)."""
    post = load_post("case_0_homogeneous_column")
    est = P.Estimates(post.study, nx=post.NX)
    ref = post.study.get("GOD", level + 2, post.dtfac("GOD", level + 2), post.NX)
    lines = []
    for s in P.ALL_SCHEMES:
        r = post.study.get(s, level, post.dtfac(s, level), post.NX)
        exact = (post.E.w1(r), post.E.l1(r))
        estimate = (est.w1(r), est.l1(r))
        finer = est.distance(r, ref, level)
        cells = [P.STYLE[s]["label"]]
        for j in (0, 1):
            cells += [f"{100 * x:.2f}" for x in (exact[j], estimate[j], finer[j])]
        lines.append(" & ".join(cells) + r" \\")
    print(f"Case 0, n = {post.n_cells(level)}; reference on a finer grid: GOD on n = {post.n_cells(level + 2)}")
    print("\n".join(lines))
    open(os.path.join(HERE, "estimate_validation_table.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    what = sys.argv[1:] or ["exact", "cases"]
    if "exact" in what:
        exact_case0()
        exact_case1a()
    if "cases" in what:
        for folder in CASES:
            print("=====", folder)
            load_post(folder).check()
    if "validation" in what:
        validation_table()
