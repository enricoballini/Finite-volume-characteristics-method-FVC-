"""One figure with the saturation maps of Cases 1a, 1b and 1c (python fig_case1_maps.py).

Writes figures/case1_maps.pdf: one row per solution (GOD-resolved, FVC, PPU, HU-B24, GOD), two
times per case.  The data are those of map_columns() in the post.py of each case.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from src import paperlib as P  # noqa: E402

# name in the paper, folder, times shown, height of a horizontal barrier to be marked
CASES = (("1a", "case_1a_horizontal_barrier", (2.0, 6.8), 0.5),   # column grid: no fracture edges
         ("1b", "case_1b_vertical_fracture", (0.3, 1.0), None),
         ("1c", "case_1c_inclined_barrier", (2.0, 5.0), None))


def columns(name, folder):
    """map_columns() of the post.py of one case.  Every case folder has its own run.py."""
    sys.modules.pop("run", None)
    spec = importlib.util.spec_from_file_location(f"post_{name}", os.path.join(HERE, "..", folder, "post.py"))
    post = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post)
    return post.map_columns()


def main():
    data = [columns(name, folder) for name, folder, _, _ in CASES]
    plt = P.setup_style()
    # sizes in inches: panels, gaps between panels and between cases, margins
    left, right, gap, sep, top, bottom = 0.38, 0.02, 0.04, 0.13, 0.40, 0.58
    w = 0.8 * P.TEXTWIDTH      # included with width=0.8\textwidth
    side = (w - left - right - 3 * gap - 2 * sep) / 6
    nrow = len(data[0])
    h = top + nrow * side + (nrow - 1) * gap + bottom
    fig = plt.figure(figsize=(w, h))
    x = left
    for (name, _, times, barrier_y), cols in zip(CASES, data):
        fig.text((x + side + gap / 2) / w, 1 - 0.09 / h, f"Case {name}", ha="center", va="center")
        for t in times:
            for i, (title, g, outs) in enumerate(cols):
                ax = fig.add_axes([x / w, (h - top - (i + 1) * side - i * gap) / h, side / w, side / h])
                im = P.plot_matrix(ax, g, outs[t])
                if barrier_y is not None:
                    ax.axhline(barrier_y, color="white", lw=0.5)
                if i == 0:
                    ax.set_title(rf"$t={t:g}$", pad=2.5)
                if x == left:
                    # a name with " (" would take two lines
                    ax.set_ylabel(title.replace(" (", "\n("), labelpad=3, linespacing=1.0)
            x += side + gap
        x += sep - gap
    cax = fig.add_axes([0.3, (bottom - 0.14) / h, 0.4, 0.07 / h])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(r"saturation of the heavy phase $S_0$", labelpad=1)
    cb.outline.set_linewidth(0.4)
    P.savefig(fig, "case1_maps")
    plt.close(fig)


if __name__ == "__main__":
    main()
