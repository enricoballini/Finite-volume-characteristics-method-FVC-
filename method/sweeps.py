"""Print the complete time-step sweeps of the 2D test cases (counts, costs, errors): the numbers
quoted in the text of the paper.  The errors are those of the paper: against the resolved
reference in Case 1a, estimated from the partner of each run in the other cases ("--" for a run
without a partner: the sweeps of the fine grids of Cases 2a and 2b).

    python sweeps.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ablation import CASES, load_post  # noqa: E402

SWEEPS = CASES + [("Case 2b", "case_2b_lock_exchange", 1, None)]


def num(x):
    return "    --" if x is None else f"{100 * x:6.2f}"


if __name__ == "__main__":
    for title, folder, level, nx in SWEEPS:
        post = load_post(folder)
        run = sys.modules["run"]
        levels = getattr(run, "LEVELS", (level,))
        T = post.study.data["T"]
        for lev in levels:
            sw = run.sweep(lev) if hasattr(run, "sweep") else (run.SWEEP[lev] if isinstance(next(iter(run.SWEEP)), int) else run.SWEEP)
            print(f"== {title}, level {lev}: Cu(dt) = {post.P.courant(post.study.case, lev, 1.0, nx):.2f}, rule factor {post.rule(lev)}")
            for s, factors in sw.items():
                for f in factors:
                    r = post.study.get(s, lev, f, nx)
                    if r is None:
                        continue
                    c = post.study.cost(r)
                    print(f"  {s:7s} dt*{f:<7g} steps {c['steps']:4d} cuts {c['cuts']:3d} solves {c['solves']:5d} (wasted {c['wasted']:4d}) "
                          f"psolves {c['psolves']:5d} sweeps {c['sweeps']:7.0f} time {c['time']:8.3g} flops {c['flops']:9.3g} "
                          f"E_W {num(post.E.w1(r))} E_1 {num(post.E.l1(r))} E_1 at T {num(post.E.l1(r, times=[T]))} "
                          f"mass {r.summary['mass_err']:9.1e}", flush=True)
