"""Conservation and bounds of FVC in the runs of the tables (python conservation.py).

For every test case and grid of the tables, with the time step of the rule: the relative change
of the mass of the heavy phase over the simulation (sum of V rho_0(p) S), the relative change of
its volume (sum of V S; the transport conserves it exactly unless a saturation is clipped to
[0, 1], Proposition 1 of the paper) and the extreme saturations at the final time.  The fully
implicit schemes conserve the mass to round-off (column "PPU").
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import fvc  # noqa: E402
from src import paperlib as P  # noqa: E402

CASES = [("0", "case_0_homogeneous_column", (2, 4), 1), ("1a", "case_1a_horizontal_barrier", (0, 1), 1),
         ("1b", "case_1b_vertical_fracture", (1,), None), ("1c", "case_1c_inclined_barrier", (1,), None),
         ("2a", "case_2a_fracture_network", (0, 1), None), ("2b", "case_2b_lock_exchange", (0, 1), None),
         ("3", "case_3_network_3d", ("s2", "s1p4"), None)]


def load_run(folder):
    d = os.path.join(HERE, "..", folder)
    sys.modules.pop("run", None)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("run", os.path.join(d, "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.remove(d)
    return mod


if __name__ == "__main__":
    only = sys.argv[1:]
    print("case grid     dt factor   mass change   volume change   S_min        1 - S_max     mass change of PPU")
    for case, folder, levels, nx in CASES:
        if only and case not in only:
            continue
        run = load_run(folder)
        for lev in levels:
            f = 1.0 if case == "3" else run.rule(lev)
            r = run.study.get("FVC", lev, f, nx)
            if r is None:
                continue
            g = run.study.grid(lev, nx)
            fl = P.fluid(case)
            vphi = fvc.FVCModel(g, fl).vphi
            S0 = P.initial_state(case, g, fl)[g.nc:]
            S1 = r.x[g.nc:]
            dvol = float(np.sum(vphi * (S1 - S0)) / np.sum(vphi * S0))
            ppu = run.study.get("PPU", lev, f if case == "0" else 1.0, nx)
            print(f"{case:4s} {P.level_name(lev, nx):8s} {f:<9g}  {r.summary['mass_err']:11.2e}   {dvol:11.2e}   "
                  f"{S1.min():11.2e}  {1 - S1.max():11.2e}   "
                  + ("" if ppu is None else f"{ppu.summary['mass_err']:9.1e}"))
