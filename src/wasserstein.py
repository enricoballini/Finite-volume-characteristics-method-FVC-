"""Weighted L1-Wasserstein distance between two saturation fields on a mixed-dimensional grid.

Continuous definition (flux form of the optimal transport problem, with the cost of a path
weighted by the inverse permeability):

    W1(rho_a, rho_b) = min_q  int  ||kappa||_inf / kappa(x) |q(x)| dx
                       s.t.   div q = rho_a - rho_b  in Omega,   q . n = 0  on the boundary,

for two densities of equal mass.  It is the mean distance over which the mass of one field has
to be moved to obtain the other; a path through a barrier is long, a path along a conductive
fracture is short.

Discrete form.  The grid is a graph of cells and two-point connections (mesh.DFMGrid).  A
connection sigma = (m, n) has the weighted length

    c_sigma = ||kappa||_inf ( |x_m - x_n| / K  +  (eps / 2) / k_perp ),

K the permeability of the medium that the path crosses (matrix; fracture, along it) and the second
term only on an interface (half the aperture, across the fracture).  With one flux Q_sigma per
connection the problem is the linear programme

    W1 = min  sum_sigma c_sigma |Q_sigma|   s.t.   sum_{sigma at c} (+-) Q_sigma = a_c - b_c,

a minimum-cost flow, solved exactly with HiGHS.  The masses a_c, b_c are the pore volumes of the
heavy phase in the matrix cells, normalized to a unit total; the lower-dimensional cells carry no
mass but are part of the graph.  On a Cartesian grid the distance of the graph is the Manhattan
distance, so the discrete W1 exceeds the Euclidean one by a factor of at most sqrt(2); the same
graph is used for all schemes.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def connection_lengths(g, K_m, K_f, k_ref=None):
    """Weighted lengths c_sigma of the connections of a grid built by mesh.build_dfm.

    K_m: permeability of the matrix; K_f: tangential permeabilities of the fractures (list).
    The normal part of an interface is taken from the stored half-aperture transmissibility,
    t_2 = k_perp |gamma| / (eps / 2), so (eps / 2) / k_perp = |gamma| / t_2.
    k_ref: ||kappa||_inf (default: the largest of K_m and K_f)."""
    K_f = np.asarray(K_f, float)
    if k_ref is None:
        k_ref = max([float(np.max(K_m))] + ([float(K_f.max())] if K_f.size else []))
    if g.info.get("nd") == 3:
        return k_ref * _lengths_3d(g, K_m, K_f)
    d = np.linalg.norm(g.xy[g.m] - g.xy[g.n], axis=1)
    nm = g.n_matrix
    Kcell = np.empty(g.nc)
    Kcell[:nm] = K_m
    if g.n_frac:
        Kcell[nm:nm + g.n_frac] = K_f[g.info["frac_id"]]
    Kcell[nm + g.n_frac:] = np.nan          # intersections: never the higher-dimensional side
    c = d / Kcell[g.m]
    ct = g.ctype
    t2 = g.info["half"]["t2"]
    if np.any(ct == 2):                     # matrix-fracture: area of the interface = length of the fracture cell
        i = np.where(ct == 2)[0]
        c[i] += g.info["frac_len"][g.n[i] - nm] / t2[i]
    if np.any(ct == 3):                     # fracture-intersection: cross-section = aperture
        i = np.where(ct == 3)[0]
        c[i] += np.sqrt(g.vol[g.n[i]]) / t2[i]
    return k_ref * c


def _lengths_3d(g, K_m, K_f):
    """Weighted lengths (without the factor k_ref) on a three-dimensional grid (pp_convert).  The
    intersections are lines, which have connections of their own and are the higher-dimensional
    side of none of the interfaces, but are the first cell of the connections along them: they
    take the largest tangential permeability of the fractures.  Cross-section of an interface:
    the measure of the lower-dimensional cell divided by the aperture (the area of a fracture
    cell, the aperture times the length of an intersection cell)."""
    d = np.linalg.norm(g.xy[g.m] - g.xy[g.n], axis=1)
    nm, nfr = g.n_matrix, g.n_frac
    Kcell = np.empty(g.nc)
    Kcell[:nm] = K_m
    Kcell[nm:nm + nfr] = K_f[g.info["frac_id"]]
    Kcell[nm + nfr:] = K_f.max()
    c = d / Kcell[g.m]
    i = np.where((g.ctype == 2) | (g.ctype == 3))[0]
    c[i] += (g.vol[g.n[i]] / g.info["eps"]) / g.info["half"]["t2"][i]
    return c


class W1:
    """W1 distances between normalized matrix fields on one grid (the constraint matrix is built once)."""

    def __init__(self, g, lengths):
        self.g = g
        nf, N = g.nf, g.nc
        self.c = np.concatenate([lengths, lengths])
        ar = np.arange(nf)
        B = sp.csr_matrix((np.concatenate([np.ones(nf), -np.ones(nf)]),
                           (np.concatenate([g.m, g.n]), np.concatenate([ar, ar]))), shape=(N, nf))
        self.A = sp.hstack([B, -B], format="csr")
        self.w = (g.vol * g.poro)[:g.n_matrix]

    def masses(self, S):
        """Pore volume of the heavy phase in the matrix cells, normalized to a unit total."""
        a = np.zeros(self.g.nc)
        a[:self.g.n_matrix] = self.w * np.asarray(S)[:self.g.n_matrix]
        return a / a.sum()

    def __call__(self, Sa, Sb):
        d = self.masses(Sa) - self.masses(Sb)
        if not np.any(d):
            return 0.0
        res = linprog(self.c, A_eq=self.A, b_eq=d, bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"W1: linear programme not solved ({res.message})")
        return float(res.fun)
