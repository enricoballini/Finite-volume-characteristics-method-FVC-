"""Test cases (dimensionless units of Ballini et al. 2024, g = 1)."""
import os

import numpy as np

from . import mesh
from .fluxes import Fluid

HERE = os.path.dirname(os.path.abspath(__file__))
MESHDIR = os.path.join(HERE, "..", "meshes")

# Benchmark 3 (complex network) of Flemisch et al. (2018); fractures 4 and 5 blocking
BENCH3 = [((0.0500, 0.4160), (0.2200, 0.0624)),
          ((0.0500, 0.2750), (0.2500, 0.1350)),
          ((0.1500, 0.6300), (0.4500, 0.0900)),
          ((0.1500, 0.9167), (0.4000, 0.5000)),
          ((0.6500, 0.8333), (0.849723, 0.167625)),
          ((0.7000, 0.2350), (0.849723, 0.167625)),
          ((0.6000, 0.3800), (0.8500, 0.2675)),
          ((0.3500, 0.9714), (0.8000, 0.7143)),
          ((0.7500, 0.9574), (0.9500, 0.8155)),
          ((0.1500, 0.8363), (0.4000, 0.9727))]

CASES = {
    # name: dict(geometry, parameters, T, dt)
    # Case 0 (not in Ballini et al. 2024): homogeneous column without fractures, matrix data of
    # Case 1a.  The exact solution is a Riemann fan until the fronts reach the walls at t = 0.903
    # (src/exact.Column).  The nominal step gives the Courant number 3.2 on 20 cells.
    "0": dict(kind="cart", segs=[], K_m=1.0, K_f=[], kperp=[], eps=[], poro=0.25, T=0.8, dt=0.2, n0=20,
              out=[0.2, 0.4, 0.6, 0.8]),
    "1a": dict(kind="cart", segs=[((0.0, 0.5), (1.0, 0.5))], K_m=1.0, K_f=[1.0], kperp=[0.1],
               eps=[0.01], poro=0.25, T=20.0, dt=0.4, n0=20,
               out=[1.0, 2.0, 4.0, 6.8, 10.0, 15.0, 20.0]),
    "1b": dict(kind="cart", segs=[((0.5, 0.3), (0.5, 1.0))], K_m=1.0, K_f=[10.0], kperp=[0.1],
               eps=[0.01], poro=0.25, T=5.0, dt=0.1, n0=20,
               out=[0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]),
    # Case 1.c of Ballini et al. (2024): the barrier crosses the square from the bottom to the top
    # boundary through its centre, from (0.25, 0) to (0.75, 1) (Fig. 3(c) of that paper)
    "1c": dict(kind="tri", segs=[((0.25, 0.0), (0.75, 1.0))], K_m=1.0, K_f=[1.0], kperp=[0.01],
               eps=[0.01], poro=0.25, T=10.0, dt=0.1, h0=0.05,
               out=[0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0]),
    "2a": dict(kind="tri", segs=BENCH3, K_m=100.0,
              K_f=[100, 100, 100, 0.01, 0.01, 100, 100, 100, 100, 100],
              kperp=[100, 100, 100, 0.01, 0.01, 100, 100, 100, 100, 100],
              eps=[0.01] * 10, poro=0.25, T=0.05, dt=2e-3, h0=0.025,
              out=[0.005, 0.013, 0.025, 0.05]),
    # Case 2b (not in Ballini et al. 2024): lock exchange in the network of Case 2a.  The heavy phase
    # initially fills the left half of the domain (ic="lock"), so the flow is a gravity current
    # with net flow and without the unstable stratification of the other cases.  Matrix data of
    # Case 1; eight conductive fractures (K_f = k_perp = 100 K) and the two barriers of Case 2a
    # (K_f = k_perp = K / 100).  Grids of Case 2a.  The exchange is 95% complete at t = 2.
    "2b": dict(kind="tri", segs=BENCH3, K_m=1.0,
              K_f=[100, 100, 100, 0.01, 0.01, 100, 100, 100, 100, 100],
              kperp=[100, 100, 100, 0.01, 0.01, 100, 100, 100, 100, 100],
              eps=[0.01] * 10, poro=0.25, T=3.0, dt=0.1, h0=0.025, ic="lock",
              out=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0]),
}


def make_grid(name, level=0, nx=None):
    c = CASES[name]
    nfr = len(c["segs"])
    prm = dict(K_m=c["K_m"], poro_m=c["poro"], K_f=c["K_f"], kperp=c["kperp"], eps=c["eps"],
               poro_f=[c["poro"]] * nfr, poro_int=c["poro"])
    if c["kind"] == "cart":
        n = int(round(c["n0"] * 2.0 ** level))
        nx_ = n if nx is None else nx
        nodes, cells, xs, ys = mesh.cartesian(nx_, n)
        segs = c["segs"]
        if nx_ == 1 and name == "1a":
            segs = [((0.0, 0.5), (1.0, 0.5))]
        fe, fid = mesh.cartesian_fracture_edges(nx_, n, xs, ys, segs)
        g = mesh.build_dfm(nodes, cells, fe, fid, prm)
        g.info.update(nx=nx_, ny=n, kind="cart")
    else:
        h = c["h0"] / 2 ** level
        os.makedirs(MESHDIR, exist_ok=True)
        nodes, tris, fe, fid = mesh.gmsh_triangulation(c["segs"], h, workdir=MESHDIR,
                                                       tag=f"case{name}_l{level}")
        g = mesh.build_dfm(nodes, tris, fe, fid, prm)
        g.info.update(kind="tri", h=h)
    g.info["case"] = name
    return g


def initial_state(g, fl, z0=0.5, ztop=1.0):
    """Heavy phase above z0, hydrostatic pressure.  Cases with ic="lock": heavy phase in the left
    half of the domain (x < 0.5), each half with the hydrostatic pressure of its own phase."""
    r0, r1 = fl.rho0
    z = g.z
    if CASES.get(g.info.get("case"), {}).get("ic") == "lock":
        S = (g.xy[:, 0] < 0.5 - 1e-12).astype(float)
        return np.concatenate([np.where(S > 0.5, r0, r1) * fl.g * (ztop - z), S])
    S = (g.z > z0 + 1e-12).astype(float)
    p = np.where(z >= z0, r0 * fl.g * (ztop - z), r0 * fl.g * (ztop - z0) + r1 * fl.g * (z0 - z))
    return np.concatenate([p, S])


def fluid(name):
    return Fluid(rho=(1.0, 0.5), c=(1e-4, 1e-4), mu=(1.0, 1.0), g=1.0)
