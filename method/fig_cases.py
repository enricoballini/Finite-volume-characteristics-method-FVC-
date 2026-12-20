"""Figures with the domain of the two-dimensional test cases (python fig_cases.py).

Writes figures/domain_<case>.pdf for Cases 1a, 1b, 1c, 2a and 2b, one figure per case for
its subsection of the paper: domain, fractures and the region that is initially filled by the
heavy phase.  A fracture is drawn as a barrier when it is less permeable than the matrix across
it and not more permeable along it.
Case 0 (a column without fractures) and Case 3 (three-dimensional, shown in the figure of its
solution) have no domain figure.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import cases  # noqa: E402
from src import paperlib as P  # noqa: E402

FIGURES = ("1a", "1b", "1c", "2a", "2b")   # the cases with a domain figure
HEAVY = "#c9d9ea"      # initial heavy phase
CONDUCTIVE = dict(color="#000000", lw=1.3, ls="-")
BARRIER = dict(color="#D55E00", lw=1.3, ls=(0, (3, 1.6)))
SIDE = 1.35            # side of the square [in]
LEFT, BOTTOM = 0.45, 0.40      # room for the labels of the axes [in]
WIDTH = P.COLWIDTH


def draw(plt, name):
    c = cases.CASES[name]
    height = BOTTOM + SIDE + 0.08
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([LEFT / WIDTH, BOTTOM / height, SIDE / WIDTH, SIDE / height])
    if c.get("ic") == "lock":     # lock exchange: the heavy phase fills the left half
        ax.fill([0, 0.5, 0.5, 0], [0, 0, 1, 1], color=HEAVY, lw=0)
    else:
        ax.fill([0, 1, 1, 0], [0.5, 0.5, 1, 1], color=HEAVY, lw=0)
    for seg, kf, kp in zip(c["segs"], c["K_f"], c["kperp"]):
        (x0, y0), (x1, y1) = seg
        # a barrier blocks the flow across it and does not conduct along it
        st = BARRIER if (kp < c["K_m"] and kf <= c["K_m"]) else CONDUCTIVE
        ax.plot([x0, x1], [y0, y1], solid_capstyle="butt", **st)
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#444444", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(length=2, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(r"$x$", labelpad=2)
    ax.set_ylabel(r"$y$", labelpad=4)
    h = [plt.Rectangle((0, 0), 1, 1, color=HEAVY, lw=0)]
    lab = ["heavy phase\nat $t=0$"]
    has_barrier = any(kp < c["K_m"] and kf <= c["K_m"] for kf, kp in zip(c["K_f"], c["kperp"]))
    others = [kp for kf, kp in zip(c["K_f"], c["kperp"]) if not (kp < c["K_m"] and kf <= c["K_m"])]
    if others:
        # "conductive" as in Sec. 3.4 of the paper: k_perp >= K_m (not the fracture of Case 1b)
        conductive = all(kp >= c["K_m"] for kp in others)
        h.append(plt.Line2D([], [], **CONDUCTIVE))
        lab.append("conductive\nfracture" if conductive else "fracture")
    if has_barrier:
        h.append(plt.Line2D([], [], **BARRIER)); lab.append("barrier")
    fig.legend(h, lab, loc="center left", handlelength=1.6, handletextpad=0.5, labelspacing=0.9,
               borderaxespad=0, borderpad=0, frameon=False,
               bbox_to_anchor=((LEFT + SIDE + 0.12) / WIDTH, (BOTTOM + 0.5 * SIDE) / height))
    P.savefig(fig, f"domain_{name}")
    plt.close(fig)


def main():
    plt = P.setup_style()
    for name in FIGURES:
        draw(plt, name)


if __name__ == "__main__":
    main()
