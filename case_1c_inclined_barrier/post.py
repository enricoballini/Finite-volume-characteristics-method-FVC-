"""Case 1c: table and figures of the paper (python post.py).

The case has no exact solution: the errors of the table and of the cost figure are estimates
from the partner of each run (paperlib.Estimates; ``python run.py partners``).
``python post.py check`` prints the numbers quoted in the text: observed orders, estimated errors,
distances from the resolved reference and its own estimated error."""
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import LEVELS, REF, REF_COARSE, SEQUENCES, SWEEP, P, rule, study  # noqa: E402
from src import analysis as A  # noqa: E402

TIMES = (2.0, 5.0)   # maps shown in the figure
GRID_LABELS = {1: "triangles of size 0.025"}   # names of the grids in the paper
_ref, _map = {}, {}


def ref(path=REF):
    if path not in _ref:
        _ref[path] = dict(np.load(path))
    return _ref[path]


def ref_on(level, t, path=REF):
    """Resolved saturation on the reduced matrix triangles of a level: mean over each triangle
    of the resolved field, the cells of the strip excluded (analysis.quadrature_map)."""
    d = ref(path)
    if (path, level) not in _map:
        _map[(path, level)] = A.quadrature_map(d["nodes"], d["tris"], study.grid(level), keep=~d["in_strip"])
    return _map[(path, level)] @ d[f"S_{t:.6g}"]


E = P.Estimates(study)                       # estimated errors (table, cost figure)
EREF = P.Errors(study, ref_on, tag="resolved-q")   # distances from the resolved reference (check)


def error(run, times=None):
    """Estimated L1 error (used by method/ablation.py)."""
    return E.l1(run, times)


def resolved_error(level=None):
    """Estimated error (E_W, E_1) of the resolved reference, measured on the grid of ``level`` of
    the reduced model (default: the next to finest one, on which the estimates of the finest runs
    are measured), from the resolved solution with twice the mesh size and the time step:
    D / (2^p - 1).  Also returns the distances D; (None, None) without the coarser solution."""
    if not os.path.exists(REF_COARSE):
        return None, None
    if level is None:
        level = max(lev for seq in SEQUENCES.values() for lev, _ in seq) - 1
    d = E.field_distance(lambda t: ref_on(level, t, REF_COARSE), lambda t: ref_on(level, t), level, "resolved-coarse|resolved")
    return tuple(d[j] / (2.0 ** E.orders[j] - 1.0) for j in (0, 1)), d


def resolved_kappa():
    """{scheme: (kappa_W, kappa_1)} of the finest run of every scheme against the resolved
    reference: distance over the sum of the two estimated errors, all on
    the next to finest grid."""
    out = {}
    for s, seq in SEQUENCES.items():
        r, c = study.get(s, *seq[-1]), study.get(s, *seq[-2])
        lev = seq[-2][0]
        er, _ = resolved_error(lev)
        if er is None or r is None or c is None:
            continue
        e = E.finest(c, r)
        key = "|".join([os.path.basename(r.path), str(int(os.path.getmtime(r.path))), "resolved"])
        d = E.field_distance(lambda t: E.on(r, lev, t), lambda t: ref_on(lev, t), lev, key)
        out[s] = tuple(d[j] / (e[j] + er[j]) for j in (0, 1))
    return out


def check():
    """Numbers quoted in the text."""
    E.report(SEQUENCES, pairs=(("PPU", "FVC"), ("HU-B24", "FVC"), ("HU-B24", "PPU")))
    er, d = resolved_error()
    if er is not None:
        print(f"resolved reference: distance from the coarser resolved solution [1e-2] d_W {100 * d[0]:.2f} d_1 {100 * d[1]:.2f}; "
              f"estimated error E_W {100 * er[0]:.2f} E_1 {100 * er[1]:.2f}")
    print("distance from the resolved reference against the estimated error [1e-2]: d_W, E_W | d_1, E_1")
    for s, seq in SEQUENCES.items():
        for lev, f in seq[1:]:
            r = study.get(s, lev, f)
            if r is None:
                continue
            e = (E.w1(r), E.l1(r)) if E.partner(r) is not None else E.finest(study.get(s, *seq[seq.index((lev, f)) - 1]), r)
            print(f"   {s:7s} L{lev} dt*{f:<5g} {100 * EREF.w1(r):5.2f} {100 * e[0]:5.2f} | {100 * EREF.l1(r):5.2f} {100 * e[1]:5.2f}"
                  + ("" if er is None else f"   sum with the reference: {100 * (e[0] + er[0]):5.2f} | {100 * (e[1] + er[1]):5.2f}"))
    print("kappa against the resolved reference (d_W, d_1):", {k: tuple(round(x, 2) for x in v) for k, v in resolved_kappa().items()})
    print("estimated errors at the single output times, runs of the table [1e-2]: E_W | E_1")
    for lev in LEVELS:
        for s in P.COMPARED:
            r = study.get(s, lev, rule(lev) if s == "FVC" else 1.0)
            if r is not None and E.partner(r) is not None:
                print(f"   L{lev} {s:7s} " + " ".join(f"{100 * E.w1(r, [t]):5.2f}" for t in study.data["out"])
                      + " | " + " ".join(f"{100 * E.l1(r, [t]):5.2f}" for t in study.data["out"]))


def table():
    rows = [(s, lev, rule(lev) if s == "FVC" else 1.0, None) for lev in LEVELS for s in P.ALL_SCHEMES]
    P.write_table(study, rows, E, GRID_LABELS)


def map_columns(level=1):
    """(title, grid, {time: S}) of the reference and the schemes (also method/fig_case1_maps.py)."""
    d = ref()
    gref = types.SimpleNamespace(nodes=d["nodes"], cells=d["tris"], n_matrix=d["tris"].shape[0],
                                 info=dict(kind="tri"), frac_edges=None)
    cols = [(P.REF_LABEL, gref, {t: d[f"S_{t:.6g}"] for t in TIMES})]
    for s in P.ALL_SCHEMES:
        cols.append((s, study.grid(level), study.get(s, level, rule(level) if s == "FVC" else 1.0).outs))
    return cols


def fig_cost():
    panels = [("", lev, None, SWEEP) for lev in LEVELS]
    P.work_precision(study, panels, E.w1, "case1c_cost", rule={(lev, None): rule(lev) for lev in LEVELS},
                     ylabel=P.EST_YLABEL)


if __name__ == "__main__":
    if "check" in sys.argv[1:]:
        check()
    else:
        table()
        fig_cost()
