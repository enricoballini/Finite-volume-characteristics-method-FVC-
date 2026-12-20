"""Case 0: table and figures of the paper (python post.py).

The reference is the exact solution (src/exact.Column), averaged on the cells of each grid.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import CASE, LEVELS, NX, SCHEMES, P, dtfac, rule, study  # noqa: E402
from src import cases, exact  # noqa: E402

TIMES = (0.4, 0.8)            # profiles shown in the figure
TABLE_LEVELS = (2, 4)         # grids of the table
GRID_LABELS = {lev: f"column of $n={20 * 2 ** lev}$ cells" for lev in LEVELS}

_c, _fl = cases.CASES[CASE], cases.fluid(CASE)
EXACT = exact.Column(K=_c["K_m"], drho_g=(_fl.rho0[0] - _fl.rho0[1]) * _fl.g, phi=_c["poro"], mu=_fl.mu)
_avg = {}


def n_cells(level):
    return study.grid(level, NX).info["ny"]


def ref_on(level, t):
    """Exact solution averaged on the cells of the column of the given level."""
    if (level, t) not in _avg:
        _avg[(level, t)] = EXACT.cell_averages(np.linspace(0.0, 1.0, n_cells(level) + 1), t)
    return _avg[(level, t)]


E = P.Errors(study, ref_on, nx=NX, tag="exact")


def table():
    """The three schemes and GOD, the scheme of the reference solutions of the other cases."""
    for lev in TABLE_LEVELS:
        study.units(lev, NX, scheme="GOD")
    rows = [(s, lev, dtfac(s, lev), NX) for lev in TABLE_LEVELS for s in SCHEMES]
    P.write_table(study, rows, E, GRID_LABELS)


def fig_solution(level=2):
    """Profiles along the column: exact solution, the three schemes and GOD."""
    plt = P.setup_style()
    fig, axs = plt.subplots(1, len(TIMES), figsize=(P.COLWIDTH, 2.3), sharey=True)
    ny = n_cells(level)
    yc = (np.arange(ny) + 0.5) / ny
    yy = np.linspace(0.0, 1.0, 4001)
    for ax, t in zip(axs, TIMES):
        ax.plot(EXACT.S(yy, t), yy, color=P.STYLE["ref"]["color"], lw=0.9, label="exact")
        for k, s in enumerate(SCHEMES):
            r = study.get(s, level, dtfac(s, level), NX)
            st = P.STYLE[s]
            ax.plot(r.outs[t][:ny], yc, color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.4,
                    mfc="white", mew=0.6, lw=0.9, markevery=(k, len(SCHEMES)), label=st["label"])
        ax.set_title(rf"$t={t:g}$", pad=3)
        ax.set_xlabel(r"$S_0$")
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, 1)
        ax.grid(True, color="#e6e6e6", lw=0.35); ax.set_axisbelow(True)
    axs[0].set_ylabel(r"$y$")
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.83))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, handlelength=1.3,
               handletextpad=0.3, columnspacing=0.6, borderaxespad=0.1, bbox_to_anchor=(0.5, 1.0))
    P.savefig(fig, "case0_solution")
    plt.close(fig)


def fig_maps(level=2):
    """Saturation maps in the layout of the other cases.  The solution does not depend on x, so
    each map repeats the column across its width, in flattened panels.  The exact solution is
    shown on the finest grid."""
    fine = LEVELS[-1]
    cols = [("exact", study.grid(fine, NX), {t: ref_on(fine, t) for t in TIMES})]
    for s in SCHEMES:
        cols.append((s, study.grid(level, NX), study.get(s, level, dtfac(s, level), NX).outs))
    P.solution_maps(cols, TIMES, "case0_maps", aspect=0.6)


def convergence():
    """Errors against the exact solution on all grids, observed orders, change of the mass and
    bounds of the saturation (numbers quoted in the text)."""
    n = np.array([n_cells(lev) for lev in LEVELS])
    res = {}
    for s in SCHEMES:
        runs = [study.get(s, lev, dtfac(s, lev), NX) for lev in LEVELS]
        res[s] = dict(l1=np.array([E.l1(r) for r in runs]), w1=np.array([E.w1(r) for r in runs]),
                      mass=np.array([r.summary["mass_err"] for r in runs]),
                      smin=min(r.summary["Smin"] for r in runs), smax=max(r.summary["Smax"] for r in runs))
    print("n                 " + " ".join(f"{k:8d}" for k in n))
    for key, name in (("l1", "L1 error [1e-2]"), ("w1", "W1 error [1e-2]")):
        for s in SCHEMES:
            e = res[s][key]
            print(f"{name} {s:7s} " + " ".join(f"{100 * v:8.3f}" for v in e)
                  + "   orders " + " ".join(f"{np.log2(a / b):.2f}" for a, b in zip(e[:-1], e[1:])))
    for s in SCHEMES:
        print(f"relative change of the mass {s:7s} " + " ".join(f"{v:9.1e}" for v in res[s]["mass"])
              + f"   S in [{res[s]['smin']:.2e}, 1 - {1 - res[s]['smax']:.2e}]")
    return n, res


def fig_convergence():
    """Error against the number of cells, for the two error measures."""
    n, res = convergence()
    plt = P.setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(P.COLWIDTH, 2.42))
    for ax, key, yl in zip(axs, ("w1", "l1"), (r"$E_W$ [$10^{-2}$]", r"$E_1$ [$10^{-2}$]")):
        for s in SCHEMES:
            st = P.STYLE[s]
            ax.loglog(n, 100 * res[s][key], color=st["color"], marker=st["marker"], ls=st["ls"], mfc="white",
                      mew=0.8, label=st["label"])
        e0 = 0.3 * 100 * res["FVC"][key][0]      # guides of slope -1/2 and -1 below the curves
        for order, name in ((0.5, "1/2"), (1.0, "1")) if key == "l1" else ((1.0, "1"),):
            ax.loglog(n, e0 * (n / n[0]) ** -order, color="#aaaaaa", lw=0.6, ls="-")
            ax.text(n[-1], e0 * (n[-1] / n[0]) ** -order, rf" $n^{{-{name}}}$", ha="left", va="center",
                    fontsize=9, color="#666666")
        ax.set_xlabel(r"cells $n$")
        ax.set_ylabel(yl)
        ax.set_xticks(n[::2]); ax.set_xticklabels([f"{k}" for k in n[::2]])
        ax.minorticks_off()
        ax.set_xlim(n[0] / 1.3, n[-1] * 5.5)
        ax.grid(True, which="both", color="#e6e6e6", lw=0.35); ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 1 - 0.25 / 2.42))
    # one row: FVC, PPU, HU-B24, GOD
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(h), handlelength=1.5,
               handletextpad=0.4, columnspacing=0.8, borderaxespad=0.1, bbox_to_anchor=(0.5, 1.0))
    P.savefig(fig, "case0_convergence")
    plt.close(fig)


if __name__ == "__main__":
    table()
    fig_maps()
    fig_solution()
    fig_convergence()
