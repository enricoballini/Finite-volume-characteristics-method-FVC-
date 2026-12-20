"""Case 3: table and figures of the paper (python post.py).

Reference: GOD-resolved, GOD on the grid L1 of the benchmark (165 960 cells) with dt/8
(run.REFERENCE).  The errors E_W and E_1 of a run are its distances from GOD-resolved
(paperlib.Errors), on the grid of the run: GOD-resolved is averaged over its cells with the exact
overlap volumes of the two grids (src/tetoverlap.py).  As in Cases 1a and 1c, the uncertainty
of the reference is its distance from a second solution of GOD with about twice the cell size
and twice the time step (run.REFERENCE2: the fine grid with dt/4).

``python post.py compare`` prints the numbers quoted in the text: the errors at each output time,
the sweeps of the time step, the share of the heavy phase in the lower half of the matrix and the
effect of the two ingredients of FVC (runs of ``python run.py ablation``).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import ABLATION, GRIDS, REFERENCE, REFERENCE2, SWEEP, P, study  # noqa: E402
from src import analysis  # noqa: E402

NB = 30                      # horizontal slices of the vertical profiles
HEIGHT = 2.25
TIMES = (1.3e-4, 2.86e-3, 1e-2)       # the first two are those of Fig. 13 of Ballini et al. (2024)
TIME_LABELS = (r"1.3\cdot10^{-4}", r"2.86\cdot10^{-3}", r"10^{-2}")
TABLE_DT = 1.0                        # the rule gives the nominal step for FVC (Cu << 4)
GRID_LABELS = {"s2": "coarse grid", "s1p4": "fine grid"}   # names of the grids in the paper
FINE = "s1p4"


def ref_on(level, t, ref=REFERENCE):
    """Matrix saturation of a reference run at time t on the grid of ``level`` (averaged over its
    cells when the reference lives on another grid)."""
    r = study.get(*ref)
    if r is None:
        raise RuntimeError(f"{P.run_name(*ref)} is not stored: python run.py reference")
    g = study.grid(ref[1])
    if level == ref[1]:
        return r.outs[t][:g.n_matrix]
    return analysis.project(r.outs[t], g, study.grid(level))


E = P.Errors(study, ref_on, lambda level, t: ref_on(level, t, REFERENCE2),
             tag=P.run_name(*REFERENCE) + "|" + P.run_name(*REFERENCE2))


def part_weights(g, part):
    """Slice and normalized pore-volume weights of the matrix or of the fracture cells."""
    nm, nfr = g.n_matrix, g.n_frac
    sl = slice(0, nm) if part == "matrix" else slice(nm, nm + nfr)
    w = g.vol[sl] * g.poro[sl]
    return sl, w / w.sum()


def distance(a, b, level, part="matrix", times=None):
    """Mean over the output times of the L1 distance between two runs on the same grid."""
    sl, w = part_weights(study.grid(level), part)
    return float(np.mean([np.sum(w * np.abs(a.outs[t][sl] - b.outs[t][sl])) for t in times or study.data["out"]]))


def profile(S, g, part="matrix"):
    """Pore-volume-weighted mean saturation in NB horizontal slices of the matrix or fractures."""
    sl, w = part_weights(g, part)
    idx = np.clip((g.z[sl] / HEIGHT * NB).astype(int), 0, NB - 1)
    den = np.bincount(idx, w, NB)
    return np.bincount(idx, w * S[sl], NB) / np.maximum(den, 1e-300), den / den.sum()


def lower_half(S, level):
    """Share of the heavy phase of the matrix that lies in the lower half of the domain."""
    g = study.grid(level)
    sl, w = part_weights(g, "matrix")
    low = g.z[sl] < HEIGHT / 2
    return float(np.sum(w[low] * S[sl][low]) / np.sum(w * S[sl]))


def table():
    rows = [(s, GRIDS[gn], TABLE_DT, None) for gn in GRIDS for s in P.ALL_SCHEMES]
    P.write_table(study, rows, E, GRID_LABELS)


def fracture_triangles(g):
    """Vertices of the fracture cells: each one is a face of a matrix tetrahedron next to it."""
    nm, nfr = g.n_matrix, g.n_frac
    tri = np.full((nfr, 3), -1)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    for m, n in zip(g.m[g.ctype == 2], g.n[g.ctype == 2]):
        if tri[n - nm, 0] >= 0:
            continue
        f = g.cells[m][faces]                                   # 4 faces x 3 nodes
        d = np.linalg.norm(g.nodes[f].mean(axis=1) - g.xy[n], axis=1)
        tri[n - nm] = f[np.argmin(d)]
    return g.nodes[tri]                                         # nfr x 3 x 3


# layout of the solution figure (inches)
FIG_HEIGHT = 6.55
MAP_SIDE, MAP_STEP_X, MAP_STEP_Y, MAP_LEFT, MAP_BOTTOM = 1.30, 1.18, 1.30, 0.32, 2.37
CBAR_Y = 2.20
LEGEND_Y = 1.60
PROF_BOTTOM, PROF_HEIGHT = 0.42, 1.02


def fig_solution(grid=FINE):
    """Top: saturation of the heavy phase in the fracture network at three times (rows), for
    GOD-resolved and for the four schemes on the fine grid with the step of the table (columns), as
    the maps of the two-dimensional cases.  Bottom: mean saturation of the heavy phase in
    horizontal slices of the matrix at the same times."""
    plt = P.setup_style()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    level = GRIDS[grid]
    cols = [(P.REF_LABEL, REFERENCE[1], study.get(*REFERENCE), "ref")] + \
        [(P.STYLE[s]["label"], level, study.get(s, level, TABLE_DT), s) for s in P.ALL_SCHEMES]
    tris = {}
    for _, lev, _, _ in cols:
        if lev not in tris:
            g = study.grid(lev)
            tris[lev] = (g, fracture_triangles(g)[:, :, [0, 2, 1]])   # the height (y) on the vertical axis
    W, H = P.TEXTWIDTH, FIG_HEIGHT
    fig = plt.figure(figsize=(W, H))
    cmap = plt.get_cmap(P.CMAP)
    box = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0], [0, 0, HEIGHT], [1, 0, HEIGHT],
                    [1, 0, 0], [1, 0, HEIGHT], [1, 1, HEIGHT], [1, 1, 0], [1, 1, HEIGHT], [0, 1, HEIGHT],
                    [0, 1, 0], [0, 1, HEIGHT], [0, 0, HEIGHT]], float)
    for i, (t, tl) in enumerate(zip(TIMES, TIME_LABELS)):
        bottom = MAP_BOTTOM + (len(TIMES) - 1 - i) * MAP_STEP_Y
        fig.text(0.02 / W, (bottom + 0.5 * MAP_SIDE) / H, rf"$t={tl}$", rotation=90, ha="left", va="center")
        for j, (label, lev, run, _) in enumerate(cols):
            g, tri = tris[lev]
            nm, nfr = g.n_matrix, g.n_frac
            cx = MAP_LEFT + (j + 0.5) * MAP_STEP_X
            ax = fig.add_axes([(cx - 0.5 * MAP_SIDE) / W, bottom / H, MAP_SIDE / W, MAP_SIDE / H], projection="3d")
            col = cmap(np.clip(run.outs[t][nm:nm + nfr], 0, 1))
            ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors=col, linewidths=0.15,
                                                 rasterized=True))
            ax.plot(box[:, 0], box[:, 1], box[:, 2], color="#888888", lw=0.4)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, HEIGHT)
            ax.set_box_aspect((1, 1, HEIGHT))
            ax.view_init(elev=14, azim=-58)
            ax.set_axis_off()
            ax.patch.set_alpha(0.0)                             # the square axes overlap
            if i == 0:
                fig.text(cx / W, (bottom + MAP_SIDE + 0.02) / H, label, ha="center", va="bottom")
    cax = fig.add_axes([0.33, CBAR_Y / H, 0.34, 0.055 / H])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("saturation of the heavy phase in the fractures", labelpad=1)
    cb.outline.set_linewidth(0.4)
    yc = (np.arange(NB) + 0.5) / NB * HEIGHT
    for j, t in enumerate(TIMES):
        ax = fig.add_axes([0.10 + 0.30 * j, PROF_BOTTOM / H, 0.27, PROF_HEIGHT / H])
        for k, (label, lev, run, key) in enumerate(cols):
            st = P.STYLE[key]
            ax.plot(profile(run.outs[t], tris[lev][0])[0], yc, color=st["color"], ls=st["ls"], marker=st["marker"],
                    ms=2.2, mfc="white", mew=0.6, lw=1.0 if key == "ref" else 0.8,
                    markevery=(k, len(cols)), label=label, zorder=3 if key == "ref" else 2)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, HEIGHT)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel(r"mean $S_0$ in the matrix")
        ax.grid(True, color="#e6e6e6", lw=0.35); ax.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel(r"height $y$")
            handles, labels = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
    fig.legend(handles, labels, loc="center", ncol=len(cols), handlelength=2.2, columnspacing=1.4,
               bbox_to_anchor=(0.5, LEGEND_Y / H))
    P.savefig(fig, "case3_solution")
    plt.close(fig)


COST_GRID = "s2"   # the grid of the cost figure: the one with the complete sweep of the step


def fig_cost():
    """Error E_W against cost along the sweep of the time step on the coarse grid; the dotted
    line is the uncertainty of the reference."""
    lev = GRIDS[COST_GRID]
    P.work_precision(study, [("", lev, None, SWEEP[COST_GRID])], E.w1, "case3_cost",
                     rule={(lev, None): TABLE_DT}, floor={(lev, None): E.uncertainty(lev)[0]})


def compare():
    """Numbers quoted in the text."""
    out = study.data["out"]
    print("== errors against GOD-resolved at the output times " + ", ".join(f"{t:g}" for t in out)
          + " (d_W / d_1, 1e-2), runs of the table")
    for gn, lev in GRIDS.items():
        print(f"  {GRID_LABELS[lev]}")
        for s in P.ALL_SCHEMES:
            r = study.get(s, lev, TABLE_DT)
            print(f"    {s:7s} d_W " + " ".join(f"{100 * E.w1(r, [t]):5.2f}" for t in out)
                  + " | d_1 " + " ".join(f"{100 * E.l1(r, [t]):5.2f}" for t in out)
                  + f" | means {100 * E.w1(r):5.2f} {100 * E.l1(r):5.2f}")
        u = [E.uncertainty(lev, [t]) for t in out]
        um = E.uncertainty(lev)
        print("    uncert. d_W " + " ".join(f"{100 * x[0]:5.2f}" for x in u) + " | d_1 "
              + " ".join(f"{100 * x[1]:5.2f}" for x in u) + f" | means {100 * um[0]:5.2f} {100 * um[1]:5.2f}")
    print("== sweep of the time step on the coarse grid: E_W, E_1 [1e-2] and cost")
    lev = GRIDS[COST_GRID]
    for s in P.ALL_SCHEMES:
        for f in SWEEP[COST_GRID][s]:
            r = study.get(s, lev, f)
            if r is None:
                continue
            c = study.cost(r)
            print(f"    {s:7s} dt*{f:<5g} E_W {100 * E.w1(r):5.2f} E_1 {100 * E.l1(r):5.2f} steps {c['steps']:5d} "
                  f"cuts {c['cuts']:3d} solves {c['solves']:5d} (wasted {c['wasted']:4d}) psolves {c['psolves']:5d} "
                  f"time {c['time']:8.1f} flops {c['flops']:9.3g}")
    print("== share of the heavy phase of the matrix in the lower half [%] at the output times, and at the first"
          " one as a multiple of that of GOD-resolved")
    s_ref = lower_half(study.get(*REFERENCE).outs[out[0]], REFERENCE[1])
    levels = [("coarse", GRIDS["s2"]), ("fine", GRIDS[FINE])]
    for name, lev in levels:
        for s in P.ALL_SCHEMES:
            r = study.get(s, lev, TABLE_DT)
            if r is not None:
                print(f"    {name:6s} {s:10s} " + " ".join(f"{100 * lower_half(r.outs[t], lev):6.2f}" for t in out)
                      + f"   x{lower_half(r.outs[out[0]], lev) / s_ref:5.2f}")
    for ref in (REFERENCE, REFERENCE2):
        r = study.get(*ref)
        if r is not None:
            print(f"    {P.run_name(*ref):17s} " + " ".join(f"{100 * lower_half(r.outs[t], ref[1]):6.2f}" for t in out))
    print("== FVC without one ingredient, coarse grid, nominal step: distance from FVC and from PPU (matrix, 1e-2)")
    full, ppu = study.get("FVC", "s2", TABLE_DT), study.get("PPU", "s2", TABLE_DT)
    for v in ABLATION:
        r = study.get(v, "s2", TABLE_DT)
        if r is not None:
            print(f"    {v:12s} {100 * distance(r, full, 's2'):5.2f} {100 * distance(r, ppu, 's2'):5.2f}   "
                  f"(FVC - PPU {100 * distance(full, ppu, 's2'):5.2f}); in the fractures "
                  f"{100 * distance(r, full, 's2', 'fracture'):5.2f}; operations of FVC / {v}: "
                  f"{study.cost(full)['flops'] / study.cost(r)['flops']:.2f}")


if __name__ == "__main__":
    if "compare" in sys.argv[1:]:
        compare()
    else:
        table()
        fig_solution()
        fig_cost()
