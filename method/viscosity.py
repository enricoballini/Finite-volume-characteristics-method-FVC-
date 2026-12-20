"""Unequal viscosities (discussion section): Case 1b with mu_1 = 10 and mu_1 = 0.1.

Only the viscosity of the light phase is changed; everything else is Case 1b on the 40 x 40 grid.
The errors are estimated as in the paper, from the partner of each run: the same scheme on the
80 x 80 grid with half the time step (paperlib.Estimates).  The runs are stored in
viscosity/mu1_<value>/results.

The sonic point of the Godunov flux has a closed form for any viscosity ratio
(fluxes.Fluid.crit_point).

    python viscosity.py       # runs (about ten minutes on one core) and prints the table
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import analysis as A  # noqa: E402
from src import paperlib as P  # noqa: E402

CASE, LEVEL = "1b", 1
MU1 = (10.0, 0.1)
FACTORS = (2.0, 1.0, 0.5, 0.25)


def study_of(mu1):
    return P.Study(CASE, os.path.join(HERE, "viscosity", f"mu1_{mu1:g}"), mu=(1.0, mu1))


def error(study, run):
    """Estimated L1 error of a run (None without its partner)."""
    return P.Estimates(study).l1(run)


if __name__ == "__main__":
    lines = []
    for mu1 in MU1:
        if lines:
            lines.append("\\midrule")
        study = study_of(mu1)
        for scheme in P.SCHEMES:
            for f in FACTORS:
                study.run(scheme, LEVEL, f)
        study.units(LEVEL)
        rule = P.rule_dtfac(CASE, LEVEL, mu=study.mu)
        for scheme in P.SCHEMES:               # partners of the runs of the table
            study.run_fast(scheme, LEVEL + 1, (rule if scheme == "FVC" else 1.0) / 2)
        print(f"== mu_1 = {mu1:g}: Cu(dt) = {P.courant(CASE, LEVEL, 1.0, mu=study.mu):.2f}, rule factor {rule:g}")
        for scheme in P.SCHEMES:
            for f in FACTORS:
                r = study.get(scheme, LEVEL, f)
                c = study.cost(r)
                e = error(study, r)
                print(f"  {scheme:7s} dt*{f:<5g} steps {c['steps']:4d} cuts {c['cuts']:3d} solves {c['solves']:5d} "
                      f"psolves {c['psolves']:5d} time {c['time']:7.3g} flops {c['flops']:9.3g} "
                      + ("" if e is None else f"estimated error {100 * e:6.2f}"))
        rows = []                  # rows of the table of the paper; the best values in bold face
        for scheme in P.SCHEMES:
            f = rule if scheme == "FVC" else 1.0
            r = study.get(scheme, LEVEL, f)
            rows.append((scheme, f, study.cost(r), error(study, r)))
        best = {k: min(c[k] for _, _, c, _ in rows) for k in ("solves", "time", "flops")}
        ebest = min(e for _, _, _, e in rows)
        for scheme, f, c, e in rows:
            lines.append(" & ".join([
                f"${mu1:g}$", scheme, f"${P.tex_dt(f)}$", P._bold(f"{c['solves']}", c["solves"] == best["solves"]),
                f"{c['psolves'] or '--'}", P._bold(P.sig3(c["time"]), c["time"] == best["time"]),
                P._bold(f"${P.tex_num(c['flops'])}$", c["flops"] == best["flops"]),
                P._bold(f"{100 * e:.2f}", e == ebest)]) + " \\\\")
    print("\n".join(lines))
    with open(os.path.join(HERE, "viscosity_table.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
