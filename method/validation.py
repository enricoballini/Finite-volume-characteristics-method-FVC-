"""Checks quoted in the setup and in the limits of the paper (nothing is stored; 2D only).

    python validation.py newton    # Newton iterations of PPU and HU-B24 with and without the limit
                                   # of 0.2 on the saturation update (the counts without the limit
                                   # are those to compare with Fig. 4 of Ballini et al. 2024)
    python validation.py courant   # FVC between the Courant numbers 4 and 5.6: temporal error
                                   # at the final time, the distance from the run with a quarter
                                   # of the step of the rule on the same grid (ten minutes)
    python validation.py           # both

Case 1a is run on the two cell sizes of Ballini et al. (0.05 and 0.025), Case 1c also on the grid
of mesh size 0.05, which is close to theirs.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from src import paperlib as P  # noqa: E402
from ablation import load_post  # noqa: E402

NEWTON = [("1a", 0, 1), ("1a", 1, 1), ("1b", 1, None), ("1c", 0, None), ("1c", 1, None), ("2a", 0, None)]
COURANT = [("1b", "case_1b_vertical_fracture", 1), ("1c", "case_1c_inclined_barrier", 1),
           ("2a", "case_2a_fracture_network", 0), ("2a", "case_2a_fracture_network", 1),
           ("2b", "case_2b_lock_exchange", 0), ("2b", "case_2b_lock_exchange", 1)]
CU = (4.0, 4.8, 5.6)


class _Run:
    """Stand-in of paperlib.Run for a run that is not stored (what the error functions need)."""

    def __init__(self, summ, arrs):
        self.summary = summ
        self.outs = {float(k[2:]): v for k, v in arrs.items() if k.startswith("S_")}
        self.x = arrs["x"]


def newton():
    for case, level, nx in NEWTON:
        g = P.make_grid(case, level, nx)
        for s in ("PPU", "HU-B24"):
            saved = P.IMPLICIT[s]
            P.IMPLICIT[s] = saved[:2] + (None,)          # no limit on the saturation update
            free, _ = P.simulate(case, s, level, 1.0, nx=nx)
            P.IMPLICIT[s] = saved
            lim, _ = P.simulate(case, s, level, 1.0, nx=nx)
            print(f"Case {case}, {g.n_matrix} matrix cells, {s:7s}: without the limit {free['its']:5d} iterations "
                  f"({free['cuts']:3d} cuts{', FAILED' if free['failed'] else ''}), with the limit {lim['its']:5d} "
                  f"({lim['cuts']:3d} cuts): factor {free['its'] / lim['its']:.2f}", flush=True)


def temporal(post, case, level, dtfac, small):
    """Temporal error of an FVC run that is not stored: its L1 distance from the run ``small``
    on the same grid with a quarter of the step of the rule, at the final time and as the mean
    over the output times.  It needs no reference."""
    import numpy as np
    g = post.study.grid(level)
    a = _Run(*P.simulate(case, "FVC", level, dtfac))
    ts = list(post.study.data["out"])
    d = [P.l1_matrix(a.outs[t], small.outs[t], g) for t in ts]
    return d[ts.index(post.study.data["T"])], float(np.mean(d))


def courant():
    """FVC above the bound of the rule: the temporal error at the final time (and its mean over
    the output times) for the Courant numbers CU, next to that of the step of the rule and of
    twice that step."""
    import numpy as np
    for case, folder, level in COURANT:
        post = load_post(folder)
        T = post.study.data["T"]
        ts = list(post.study.data["out"])
        rule = post.rule(level)
        cu1 = P.courant(case, level, 1.0)
        small = post.study.get("FVC", level, rule / 4)
        if small is None:                       # not among the stored runs of the case
            small = _Run(*P.simulate(case, "FVC", level, rule / 4))
        g = post.study.grid(level)

        def stored(f):
            r = post.study.get("FVC", level, f)
            d = [P.l1_matrix(r.outs[t], small.outs[t], g) for t in ts]
            return d[ts.index(T)], float(np.mean(d))
        e_end, e_all = stored(rule)
        line = (f"Case {case}, level {level}: temporal error at the final time (mean over the output times) [1e-2]: "
                f"Cu {cu1 * rule:.2f} (rule) {100 * e_end:.2f} ({100 * e_all:.2f})")
        for cu in CU:
            e_end, e_all = temporal(post, case, level, cu / cu1, small)
            line += f", Cu {cu:.1f} {100 * e_end:.2f} ({100 * e_all:.2f})"
        if post.study.get("FVC", level, 2 * rule) is not None:
            e_end, e_all = stored(2 * rule)
            line += f", Cu {2 * cu1 * rule:.2f} {100 * e_end:.2f} ({100 * e_all:.2f})"
        est = post.error(post.study.get("FVC", level, rule), times=[T])
        if est is not None:
            line += f"; estimated error of the step of the rule at the final time {100 * est:.2f}"
        print(line, flush=True)


if __name__ == "__main__":
    what = sys.argv[1:] or ["newton", "courant"]
    if "newton" in what:
        newton()
    if "courant" in what:
        courant()
