"""Case 1a: table and figures of the paper (python post.py).

Reference of the table and of the cost figure: the barrier resolved as a layer (run.reference);
its uncertainty is the distance from a second resolved solution with half the resolution.  The
convergence study compares with the exact solution of the limit of vanishing aperture
(src/exact.BarrierColumn) in the upper half of the column, which does not depend on the
aperture (the fracture cell of the reduced model stores about 1 % of the heavy phase, which is
missing in the lower half of the exact solution).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import CASE, CONV_LEVELS, LEVELS, NX, REF, REF2, SCHEMES, P, rule, study, sweep  # noqa: E402
from src import cases, exact  # noqa: E402

TIMES = (2.0, 6.8, 20.0)   # profiles shown in the figure
T_DRAIN = 6.8              # time at which the drained fraction is reported
GRID_LABELS = {0: "column of $n=20$ cells", 1: "column of $n=40$ cells"}   # names of the grids in the paper
_c, _fl = cases.CASES[CASE], cases.fluid(CASE)
EXACT = exact.BarrierColumn(K=_c["K_m"], k_perp=_c["kperp"][0], drho_g=(_fl.rho0[0] - _fl.rho0[1]) * _fl.g,
                            phi=_c["poro"], mu=_fl.mu)
EXACT_TIMES = [t for t in _c["out"] if t < EXACT.t_max]   # the exact solution holds until t_max = 19.9
_ref, _avg = {}, {}


def ref(path=REF):
    if path not in _ref:
        _ref[path] = dict(np.load(path))
    return _ref[path]


def n_cells(level):
    return study.grid(level, NX).info["ny"]


def ref_on(level, t, path=REF):
    """Resolved saturation averaged on the n matrix cells of the column (layer excluded)."""
    if (level, t, path) not in _avg:
        d = ref(path)
        ny = n_cells(level)
        edges = np.linspace(0, 1, ny + 1)
        idx = np.clip(np.searchsorted(edges, d["y"], side="right") - 1, 0, ny - 1)
        keep = ~d["layer"]
        num = np.bincount(idx[keep], weights=(d[f"S_{t:.6g}"] * d["dy"])[keep], minlength=ny)
        den = np.bincount(idx[keep], weights=d["dy"][keep], minlength=ny)
        _avg[(level, t, path)] = num / den
    return _avg[(level, t, path)]


def exact_on(level, t):
    """Exact solution (vanishing aperture) averaged on the cells of the column."""
    if (level, t, "exact") not in _avg:
        _avg[(level, t, "exact")] = EXACT.cell_averages(np.linspace(0.0, 1.0, n_cells(level) + 1), t)
    return _avg[(level, t, "exact")]


E = P.Errors(study, ref_on, lambda level, t: ref_on(level, t, REF2), nx=NX, tag="resolved")


def error(run, times=None):
    """L1 error (used by method/ablation.py)."""
    return E.l1(run, times)


def upper_error(S, level, other=exact_on):
    """L1 distance from the exact solution in the upper half of the column, mean over the times
    at which the exact solution holds.  S: {time: saturation} or a function (level, t)."""
    ny = n_cells(level)
    get = (lambda t: S(level, t)) if callable(S) else (lambda t: S[t])
    return float(np.mean([np.mean(np.abs(get(t)[ny // 2:ny] - other(level, t)[ny // 2:ny])) for t in EXACT_TIMES]))


def drained(S, ny):
    """Fraction of the heavy phase that has left the upper half of the column."""
    return float(1.0 - np.mean(S[ny // 2:ny]))


def table():
    rows = [(s, lev, rule(lev) if s == "FVC" else 1.0, NX) for lev in LEVELS for s in SCHEMES]
    P.write_table(study, rows, E, GRID_LABELS)


def fig_solution(level=1):
    """Profiles along the column at the first two of TIMES, at the width of a column (at the
    final time all schemes have segregated and the profiles coincide)."""
    plt = P.setup_style()
    d = ref()
    yr = d["y"]
    times = TIMES[:2]
    fig, axs = plt.subplots(1, len(times), figsize=(P.COLWIDTH, 2.55), sharey=True)
    ny = n_cells(level)
    yc = (np.arange(ny) + 0.5) / ny
    for ax, t in zip(axs, times):
        keep = ~d["layer"]
        ax.plot(d[f"S_{t:.6g}"][keep], yr[keep], color=P.STYLE["ref"]["color"], lw=0.9, label=P.REF_LABEL)
        for k, s in enumerate(SCHEMES):
            r = study.get(s, level, rule(level) if s == "FVC" else 1.0, NX)
            st = P.STYLE[s]
            ax.plot(r.outs[t][:ny], yc, color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.4,
                    mfc="white", mew=0.6, lw=0.9, markevery=(k, 3), label=st["label"])
        ax.axhline(0.5, color="#999999", lw=0.5, ls=":")
        ax.set_title(rf"$t={t:g}$", pad=3)
        ax.set_xlabel(r"$S_0$")
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, 1)
        ax.grid(True, color="#e6e6e6", lw=0.35); ax.set_axisbelow(True)
    axs[0].set_ylabel(r"$y$")
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.83))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, handlelength=1.3,
               handletextpad=0.3, columnspacing=0.6, borderaxespad=0.1, bbox_to_anchor=(0.5, 1.0))
    P.savefig(fig, "case1a_solution")
    plt.close(fig)


def map_columns(level=1):
    """(title, grid, {time: S}) of the reference and the schemes, for method/fig_case1_maps.py.
    The resolved barrier is averaged on the cells of the finest column."""
    fine = CONV_LEVELS[-1]
    cols = [(P.REF_LABEL, study.grid(fine, NX), {t: ref_on(fine, t) for t in TIMES})]
    for s in P.ALL_SCHEMES:
        cols.append((s, study.grid(level, NX), study.get(s, level, rule(level) if s == "FVC" else 1.0, NX).outs))
    assert all(np.isfinite(cols[0][2][t]).all() for t in TIMES)
    return cols


def fig_cost():
    """Cost figure: the finer grid of the table only (the coarser one shows the same)."""
    panels = [(rf"$n={20 * 2 ** lev}$", lev, NX, sweep(lev)) for lev in LEVELS[-1:]]
    P.work_precision(study, panels, E.w1, "case1a_cost", rule={(lev, NX): rule(lev) for lev in LEVELS},
                     floor={(lev, NX): E.uncertainty(lev)[0] for lev in LEVELS})


def convergence():
    """Drained fraction, state above the barrier and error in the upper half against the exact
    solution on the grids CONV_LEVELS (numbers quoted in the text)."""
    n = np.array([n_cells(lev) for lev in CONV_LEVELS])
    print(f"exact solution: capacity {EXACT.F_cap:.5f}, state above the barrier {EXACT.s_plus:.4f}, "
          f"drained fraction at t = {T_DRAIN:g}: {EXACT.drained(T_DRAIN):.4f}, valid until t = {EXACT.t_max:.3f}")
    d = ref()
    up = (d["y"] > 0.5) & ~d["layer"]
    print(f"resolved reference: drained fraction {1 - np.sum((d[f'S_{T_DRAIN:.6g}'] * d['dy'])[up]) / 0.5:.4f}; "
          "distance from the exact solution in the upper half [1e-2], on the grids "
          + " ".join(f"{100 * upper_error(ref_on, lev):.3f}" for lev in CONV_LEVELS)
          + "; second resolved reference " + " ".join(
              f"{100 * upper_error(lambda l, t: ref_on(l, t, REF2), lev):.3f}" for lev in CONV_LEVELS))
    res = {}
    for s in SCHEMES:
        for name, fac in (("rule", rule), ("dt", lambda lev: 1.0)):
            if s == "FVC" and name == "dt":
                continue
            runs = [study.get(s, lev, fac(lev), NX) for lev in CONV_LEVELS]
            if any(r is None for r in runs):
                continue
            r_ = dict(drained=np.array([drained(r.outs[T_DRAIN], k) for r, k in zip(runs, n)]),
                      above=np.array([r.outs[T_DRAIN][k // 2] for r, k in zip(runs, n)]),
                      err=np.array([upper_error(r.outs, lev) for r, lev in zip(runs, CONV_LEVELS)]),
                      mass=np.array([r.summary["mass_err"] for r in runs]))
            res[(s, name)] = r_
            e = r_["err"]
            print(f"{s:7s} step: {name:4s} drained " + " ".join(f"{v:.4f}" for v in r_["drained"])
                  + " | S above " + " ".join(f"{v:.4f}" for v in r_["above"])
                  + " | error [1e-2] " + " ".join(f"{100 * v:.3f}" for v in e)
                  + " orders " + " ".join(f"{np.log2(a / b):.2f}" for a, b in zip(e[:-1], e[1:])))
    return n, res


def fig_convergence():
    """Left: fraction of the heavy phase drained through the barrier at t = 6.8.  Right: error
    in the upper half against the exact solution.  Both against the number of cells."""
    n, res = convergence()
    plt = P.setup_style()
    # column width; the five entries of the legend take two rows
    top, height = 0.43, 2.60
    fig, axs = plt.subplots(1, 2, figsize=(P.COLWIDTH, height))
    for s in SCHEMES:
        st = P.STYLE[s]
        r = res[(s, "rule" if s == "FVC" else "dt")]
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], mfc="white", mew=0.8, label=st["label"])
        axs[0].semilogx(n, r["drained"], **kw)
        axs[1].loglog(n, 100 * r["err"], **kw)
    axs[0].axhline(EXACT.drained(T_DRAIN), color=P.STYLE["ref"]["color"], lw=0.9, label="exact", zorder=0)
    axs[0].set_ylabel(rf"drained fraction at $t={T_DRAIN:g}$")
    axs[0].set_ylim(0.25, 1.0)
    axs[1].set_ylabel(r"$L^1$ error [$10^{-2}$]")
    e0 = 0.45 * 100 * res[("FVC", "rule")]["err"][0]
    axs[1].loglog(n, e0 * (n / n[0]) ** -1.0, color="#aaaaaa", lw=0.6)
    axs[1].text(n[-1], e0 * (n[-1] / n[0]) ** -1.0, r" $n^{-1}$", ha="left", va="center", fontsize=9, color="#666666")
    for ax in axs:
        ax.set_xlabel(r"cells $n$")
        ax.set_xticks(n[::2]); ax.set_xticklabels([f"{k}" for k in n[::2]])
        ax.minorticks_off()
        ax.set_xlim(n[0] / 1.3, n[-1] * 3.5)
        ax.grid(True, which="both", color="#e6e6e6", lw=0.35); ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 1 - top / height))
    # two rows: FVC, PPU, HU-B24 / GOD, exact
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, handlelength=1.5,
               handletextpad=0.4, columnspacing=0.8, borderaxespad=0.1, bbox_to_anchor=(0.5, 1.0))
    P.savefig(fig, "case1a_convergence")
    plt.close(fig)


if __name__ == "__main__":
    table()
    fig_solution()
    fig_cost()
    fig_convergence()
