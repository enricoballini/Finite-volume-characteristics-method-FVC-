"""Generate the grids of Case 3 with PorePy and store the DFM connection graphs in ../meshes_pp
(run with the PorePy environment, ../external/venv-pp, see ../README.md).

    python make_grids.py

makes s2 (7 804 cells, the coarse grid of the paper), s1p4 (17 603 cells, the fine grid) and
L1 (165 960 cells, the grid of level 1 of the benchmark, for the reference solution).  s2 and
s1p4 are the mesh sizes of the 30k geometry file of the benchmark multiplied by 2 and by 1.4.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import porepy as pp
from porepy.applications.md_grids import mdg_library

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import pp_convert  # noqa: E402

OUT = os.path.join(HERE, "..", "meshes_pp")
EPS = 0.01


def _save(name, mdg, K_of, kperp_of, poro_of, vdir, extra=None):
    t0 = time.time()
    out = pp_convert.convert(mdg, EPS, K_of, kperp_of, poro_of, vdir)
    out.update(extra or {})
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **out)
    print(f"{name}: nc={out['vol'].size} (bulk {out['n_matrix']}, frac {out['n_frac']}, "
          f"int {out['n_int']}), conn={out['m'].size}  [{time.time() - t0:.1f}s]", flush=True)


def case3(level=0, scale=None):
    """3D 'network with small features' (Berre et al. 2021, case 3); gravity along y,
    as in Ballini et al. (2024), whose dimensionless numbers use L_ref = 2.25."""
    if scale is None:
        mdg, _ = mdg_library.benchmark_3d_case_3(refinement_level=level)
        tag = f"case3_L{level}"
    else:  # coarser variant of the level-0 geometry file: mesh sizes multiplied by `scale`
        geo_in = os.path.join(os.path.dirname(mdg_library.__file__), "gmsh_file_library",
                              "benchmark_3d_case_3", "mesh30k.geo")
        txt = open(geo_in).read()
        lines = []
        for ln in txt.split("\n"):
            s = ln.strip()
            if s.startswith("h_") and "=" in s and s.endswith(";"):
                k, v = s[:-1].split("=")
                ln = f"{k.strip()} = {float(v) * scale};"
            lines.append(ln)
        os.makedirs(os.path.join(OUT, "geo"), exist_ok=True)
        tag = "case3_s" + f"{scale:g}".replace(".", "p")   # no dot: PorePy strips the suffix
        geo = os.path.join(OUT, "geo", tag + ".geo")
        open(geo, "w").write("\n".join(lines))
        mdg = pp.fracture_importer.dfm_from_gmsh(Path(geo), dim=3)
    _save(tag, mdg, lambda sd: 100.0 if sd.dim == 3 else 1e4, lambda sd: 1e4, lambda sd: 0.2,
          vdir=1, extra=dict(kind="tet"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    case3(scale=2.0)     # s2
    case3(scale=1.4)     # s1p4
    case3(level=1)       # L1
