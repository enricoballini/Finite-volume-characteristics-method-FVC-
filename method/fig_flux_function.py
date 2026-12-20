"""Figure of Section 2: the flux function F(s) = q f(s) + G h(s) of the saturation and its sonic
point (quadratic relative permeabilities, equal viscosities).  python fig_flux_function.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src import paperlib as P  # noqa: E402
from src.fluxes import Fluid  # noqa: E402

if __name__ == "__main__":
    plt = P.setup_style()
    fl = Fluid()
    s = np.linspace(0, 1, 401)
    l0, l1 = s ** 2, (1 - s) ** 2
    f, h = l0 / (l0 + l1), l0 * l1 / (l0 + l1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(P.COLWIDTH, 2.6))
    hf, = a.plot(s, f, color=P.INK)
    hh, = a.plot(s, h, color="#0072B2", ls="--")
    hm, = a.plot([0.5], [0.125], "o", color="#0072B2", ms=3, ls="none")
    a.set_xlabel(r"$s$")
    hr = []
    for r, col, ls in ((1.5, P.INK, "-"), (0.3, "#D55E00", "--"), (0.0, "#0072B2", "-.")):
        F = r * f + h
        hr += b.plot(s, F, color=col, ls=ls)
        if abs(r) < 1:
            ss = fl.crit_point(np.array([r]), np.array([1.0]), np.array([True]))[0]
            l0s, l1s = ss ** 2, (1 - ss) ** 2
            b.plot([ss], [r * l0s / (l0s + l1s) + l0s * l1s / (l0s + l1s)], "o", color=col, ms=3)
    b.set_xlabel(r"$s$"); b.set_ylabel(r"$\mathcal{F}(s)/G$"); b.set_ylim(-0.04, 1.56)
    for ax in (a, b):
        ax.grid(True, color="#e6e6e6", lw=0.35); ax.set_axisbelow(True); ax.set_xlim(0, 1)
    # legends detached from the curves, one below each panel
    fig.tight_layout(pad=0.5, w_pad=0.8, rect=(0, 0.27, 1, 1))
    kw = dict(loc="upper center", frameon=False, handlelength=2.0, handletextpad=0.5, labelspacing=0.25,
              borderaxespad=0.0)
    for ax, hd, lab in ((a, (hf, hh, hm), (r"$f(s)$", r"$h(s)$", r"$(s_h,h(s_h))$")),
                        (b, hr, (r"$q/G=1.5$", r"$q/G=0.3$", r"$q/G=0$"))):
        x = ax.get_position()
        fig.legend(hd, lab, bbox_to_anchor=(0.5 * (x.x0 + x.x1), 0.27), **kw)
    P.savefig(fig, "flux_function")
