"""Case 1c: inclined barrier (Case 1.c of Ballini et al. 2024).

Unit square with a fracture from (0.25, 0) to (0.75, 1), as in Fig. 3(c) of that paper, that is a
hundred times less permeable than the matrix (k_perp = 0.01, K_matrix = K_fracture = 1, aperture
0.01, porosity 0.25); the heavy phase is initially above y = 0.5.  Conforming triangular grids of
mesh size 0.05 / 2^level (the grid of Ballini et al. is non-conforming).  T = 10, nominal time
step dt = 0.1.

The case has no exact solution.  The error of a run is estimated from its partner, the run of the
same scheme on the next finer grid with half the time step (paperlib.Estimates).

Reference (figures and consistency check): the fracture resolved as a strip of thickness eps with
permeability k_perp, mesh size 0.0025 in the strip and 0.01 away from it, fully implicit Godunov
scheme, dt / 8 (``python run.py reference``, about an hour on one core).  A second resolved
solution with twice the mesh sizes and dt / 4 estimates the error of the first one.

Usage (one process; without the reference the case takes about ten minutes):

    python run.py
    python run.py partners   # partner runs (level 2), coarser runs (level 0), coarse reference
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import cases, mesh, sim  # noqa: E402
from src import paperlib as P  # noqa: E402

CASE = "1c"
LEVELS = (1,)                                   # 3 9xx triangles
SWEEP = {s: (4.0, 2.0, 1.0, 0.5, 0.25) for s in P.ALL_SCHEMES}   # time-step factors
REF = os.path.join(HERE, "results", "reference_resolved.npz")
REF_COARSE = os.path.join(HERE, "results", "reference_resolved_coarse.npz")
# partners of the runs of level 1 (paperlib.Estimates): level 2 with half the step
PARTNERS = [(s, lev + 1, f / 2) for lev in LEVELS for s in P.ALL_SCHEMES for f in SWEEP[s]]
# three grids with the same Courant number: observed orders
SEQUENCES = {s: [(0, 2.0), (1, 1.0), (2, 0.5)] for s in P.SCHEMES}

study = P.Study(CASE, HERE)


def rule(level):
    """Time-step factor of FVC given by the Courant rule."""
    return P.rule_dtfac(CASE, level)


def strip_mesh(seg, eps, hs, ho, tag):
    """Triangulation of the unit square that resolves the strip of thickness eps around ``seg``
    (a segment with both tips on the boundary).  Returns nodes, triangles and the mask of the
    triangles of the strip."""
    p0, p1 = np.array(seg[0], float), np.array(seg[1], float)
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-t[1], t[0]])
    a, b = p0 - 0.5 * t, p1 + 0.5 * t        # extended beyond the tips; cut by the square below
    c = [a - 0.5 * eps * n, b - 0.5 * eps * n, b + 0.5 * eps * n, a + 0.5 * eps * n]
    dist = f"Fabs(({float(n[0])!r})*(x - ({float(p0[0])!r})) + ({float(n[1])!r})*(y - ({float(p0[1])!r})))"
    L = ['SetFactory("OpenCASCADE");', "Rectangle(1) = {0,0,0,1,1};"]
    L += [f"Point({101 + i}) = {{{float(c[i][0])!r},{float(c[i][1])!r},0}};" for i in range(4)]
    L += ["Line(201) = {101,102}; Line(202) = {102,103}; Line(203) = {103,104}; Line(204) = {104,101};",
          "Curve Loop(301) = {201,202,203,204}; Plane Surface(2) = {301};",
          "BooleanIntersection(3) = { Surface{2}; Delete; }{ Surface{1}; };",
          "BooleanFragments{ Surface{1}; Delete; }{ Surface{3}; Delete; }",
          "Field[1] = MathEval;",
          f'Field[1].F = "{dist}";',
          "Field[2] = Threshold; Field[2].InField = 1;",
          f"Field[2].SizeMin = {hs}; Field[2].SizeMax = {ho};",
          f"Field[2].DistMin = {0.5 * eps + hs}; Field[2].DistMax = {0.5 * eps + 0.05};",
          "Background Field = 2;", "Mesh.MeshSizeFromPoints = 0;", "Mesh.MeshSizeExtendFromBoundary = 0;",
          "Mesh.MeshSizeFromCurvature = 0;", "Mesh.Algorithm = 6;"]
    d = os.path.join(HERE, "..", "meshes")
    os.makedirs(d, exist_ok=True)
    geo, msh = os.path.join(d, f"{tag}.geo"), os.path.join(d, f"{tag}.msh")
    with open(geo, "w") as fh:
        fh.write("\n".join(L) + "\n")
    subprocess.run(["gmsh", "-2", "-format", "msh22", "-save_all", geo, "-o", msh], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    nodes, tris, _ = mesh._read_msh22(msh)
    p = nodes[tris]
    sa = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    tris[sa < 0] = tris[sa < 0][:, [0, 2, 1]]
    cxy = p.mean(axis=1)
    return nodes, tris, np.abs((cxy - p0) @ n) <= 0.5 * eps


def reference(hs=0.0025, ho=0.01, dtfac=0.125, path=REF):
    """Resolved barrier: strip of thickness eps with permeability k_perp.  The mesh size ho away
    from the strip is 2.5 times smaller than that of the grid of the paper."""
    c = cases.CASES[CASE]
    fl = cases.fluid(CASE)
    eps, kp = c["eps"][0], c["kperp"][0]
    nodes, tris, in_strip = strip_mesh(c["segs"][0], eps, hs, ho, f"equi1c_b24_{hs}_{ho}")
    prm = dict(K_m=np.where(in_strip, kp, c["K_m"]), poro_m=c["poro"], K_f=[], kperp=[], eps=[], poro_f=[])
    g = mesh.build_dfm(nodes, tris, np.zeros((0, 2), int), np.zeros(0, int), prm)
    x0 = cases.initial_state(g, fl)
    m = sim.Model(g, fl, sim.Scheme("GOD"))
    solver = P.make_solvers(CASE, "auto", "GOD")[0]     # Pardiso when installed (references only)
    print("reference:", g.nc, "cells,", int(in_strip.sum()), "in the strip", flush=True)
    x, outs, st = sim.simulate(m, x0, c["T"], c["dt"] * dtfac, out_times=c["out"], solver=solver)
    np.savez_compressed(path, nodes=nodes, tris=tris, in_strip=in_strip, area=g.info["area"], xy=g.xy,
                        **{f"S_{t:.6g}": v for t, v in outs.items()})
    print("reference:", g.nc, "cells,", st.total_its, "Newton iterations", flush=True)


if __name__ == "__main__":
    if "partners" in sys.argv[1:]:
        for cfg in PARTNERS + [(s, lev, f) for s, seq in SEQUENCES.items() for lev, f in seq]:
            study.run_fast(*cfg)
        if not os.path.exists(REF_COARSE):
            reference(hs=0.005, ho=0.02, dtfac=0.25, path=REF_COARSE)
        sys.exit()
    for level in LEVELS:
        for scheme, factors in SWEEP.items():
            for f in factors:
                study.run(scheme, level, f)
        study.units(level)
    if "reference" in sys.argv[1:] or not os.path.exists(REF):
        reference()
