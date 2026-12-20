"""Numbers of the subsection "Origin of the savings" of the paper, for the runs of the tables:
cost of one FVC step in units of one coupled solve, Newton iterations of the fully implicit
schemes per accepted step, share of their iterations spent in rejected steps, and their cost
relative to FVC with and without the rejected steps.

    python savings.py
    python savings.py timing   # measured against modelled time of the 2D FVC runs (quiet machine)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

RUNS = [("1a", "case_1a_horizontal_barrier", 0, 1), ("1a", "case_1a_horizontal_barrier", 1, 1),
        ("1b", "case_1b_vertical_fracture", 1, None), ("1c", "case_1c_inclined_barrier", 1, None),
        ("2a", "case_2a_fracture_network", 0, None), ("2a", "case_2a_fracture_network", 1, None),
        ("2b", "case_2b_lock_exchange", 0, None), ("2b", "case_2b_lock_exchange", 1, None),
        ("3", "case_3_network_3d", "s2", None), ("3", "case_3_network_3d", "s1p4", None)]

def timing():
    """Repeat the two-dimensional FVC runs of the tables and compare their wall time with the
    modelled time; also check that they reproduce the stored runs."""
    import numpy as np
    P.simulate("1a", "FVC", 1, 0.25, nx=1)   # compiles or loads the transport kernel
    for case, folder, level, nx in RUNS:
        if case == "3":
            continue
        study = P.Study(case, os.path.join(HERE, "..", folder))
        u = study.units(level, nx, measure=False)
        f = P.rule_dtfac(case, level, nx)
        summ, arrs = P.simulate(case, "FVC", level, f, nx=nx)
        model = summ["its"] * u["t_solve"]["FVC"] + summ["psolves"] * u["t_p"] + summ["subs"] * u["t_sweep"]
        stored = study.get("FVC", level, f, nx)
        diff = float(np.abs(arrs["x"] - stored.x).max())
        print(f"Case {case}, grid {P.level_name(level, nx)} ({summ['nc']} cells): measured {summ['wall']:.3g} s, "
              f"modelled {model:.3g} s, ratio {summ['wall'] / model:.2f}; difference from the stored run {diff:.1e}")


if __name__ == "__main__":
    if "timing" in sys.argv[1:]:
        timing()
        sys.exit()
    for case, folder, level, nx in RUNS:
        study = P.Study(case, os.path.join(HERE, "..", folder))
        u = study.units(level, nx, measure=False)
        f = P.rule_dtfac(case, level, nx)
        r = study.get("FVC", level, f, nx)
        name = f"Case {case}, grid {P.level_name(level, nx)}"
        if r is None or u is None:
            print(f"{name}: run or unit costs missing")
            continue
        c = study.cost(r)
        print(f"{name}: FVC with dt*{f:g}: one step = {c['flops'] / (c['solves'] * u['f_solve']['FVC']):.2f} coupled solves "
              f"in flops, {c['time'] / (c['solves'] * u['t_solve']['FVC']):.2f} in modelled time "
              f"({c['psolves'] / c['steps']:.2f} pressure solves, {c['sweeps'] / c['steps']:.1f} sweeps per step; "
              f"measured / modelled time {r.summary['wall'] / c['time']:.2f})")
        for s in ("PPU", "HU-B24"):
            b = study.get(s, level, 1.0, nx)
            if b is None:
                continue
            cb = study.cost(b)
            acc = cb["solves"] - cb["wasted"]
            print(f"    {s:7s} with dt: {acc / cb['steps']:.1f} iterations per accepted step, "
                  f"{100 * cb['wasted'] / cb['solves']:.0f}% of the iterations in rejected steps; "
                  f"solves / FVC {cb['solves'] / c['solves']:.1f}, flops / FVC {cb['flops'] / c['flops']:.2f} "
                  f"(without rejected steps {acc * u['f_solve'][s] / c['flops']:.2f}), "
                  f"modelled time / FVC {cb['time'] / c['time']:.2f}")
