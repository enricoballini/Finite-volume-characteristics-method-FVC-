"""Projections of a matrix saturation from a fine grid to a coarse one (nested Cartesian grids by block
averages, triangular grids by quadrature, tetrahedral grids by exact overlap volumes), used to compare runs
on different grids."""
import numpy as np
from matplotlib.tri import Triangulation


def project_cart(Sfine, gf, gc):
    """Block-average matrix saturations from a nested finer Cartesian grid."""
    nxf, nyf = gf.info["nx"], gf.info["ny"]
    nxc, nyc = gc.info["nx"], gc.info["ny"]
    rx, ry = nxf // nxc, nyf // nyc
    A = Sfine[:gf.n_matrix].reshape(nyf, nxf)
    return A.reshape(nyc, ry, nxc, rx).mean(axis=(1, 3)).ravel()


_proj_cache = {}
QUAD_N = 8    # a coarse triangle is sampled at the centroids of QUAD_N^2 congruent sub-triangles


def _subpoints(n):
    """Barycentric coordinates of the centroids of the n^2 congruent sub-triangles of a triangle."""
    pts = []
    for i in range(n):
        for j in range(n - i):
            pts.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
            if j < n - i - 1:
                pts.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
    b = np.array(pts)
    return np.c_[1.0 - b.sum(axis=1), b]


def quadrature_map(nodes_f, tris_f, gc, n=QUAD_N, keep=None):
    """Sparse matrix M with M @ S_fine = mean over each matrix triangle of ``gc`` of the field
    that is S_fine on the triangles (nodes_f, tris_f): every triangle of gc is sampled at the
    centroids of n^2 congruent sub-triangles, and each point takes the value of the fine triangle
    that contains it.  keep: mask of the fine triangles that count (the others are left out of
    the mean, as the cells of a resolved fracture).  A coarse triangle without a valid point
    takes the value of the fine triangle at its centroid.

    The two triangulations need not be nested.  Assigning each fine cell as a whole to the coarse
    cell that contains its centroid is a cruder quadrature: with four fine cells per coarse cell
    its error for a sharp front is about twice as large (0.15-0.2e-2 against 0.05-0.1e-2 in the L1
    distance, Cases 1c and 2a)."""
    import scipy.sparse as sp
    B = _subpoints(n)
    nm = gc.n_matrix
    X = gc.nodes[gc.cells[:nm]][:, :, :2]
    Pn = np.einsum("kj,njd->nkd", B, X)
    tri = Triangulation(nodes_f[:, 0], nodes_f[:, 1], tris_f)
    idx = np.asarray(tri.get_trifinder()(Pn[..., 0].ravel(), Pn[..., 1].ravel()))
    ok = idx >= 0
    if keep is not None:
        ok &= np.asarray(keep)[np.maximum(idx, 0)]
    rows = np.repeat(np.arange(nm), B.shape[0])
    M = sp.csr_matrix((np.ones(int(ok.sum())), (rows[ok], idx[ok])), shape=(nm, len(tris_f)))
    cnt = np.asarray(M.sum(axis=1)).ravel()
    empty = np.where(cnt == 0)[0]
    if empty.size:
        j = np.asarray(tri.get_trifinder()(gc.xy[empty, 0], gc.xy[empty, 1]))
        assert np.all(j >= 0)
        M = M + sp.csr_matrix((np.ones(empty.size), (empty, j)), shape=M.shape)
        cnt[empty] = 1.0
    del tri
    return sp.diags(1.0 / cnt) @ M


def _tri_map(gf, gc):
    """Projection matrix fine -> coarse of two triangular grids (it depends on the grids only).
    Cached: a matplotlib trifinder per call is slow and is not freed promptly."""
    key = (id(gf), id(gc))
    if key not in _proj_cache:
        M = quadrature_map(gf.nodes, gf.cells[:gf.n_matrix], gc)
        _proj_cache[key] = (M, gf, gc)  # (grids kept alive: ids stay unique)
    return _proj_cache[key][0]


def project_tri(Sfine, gf, gc):
    """Mean of the fine matrix saturation over each coarse matrix triangle (quadrature_map)."""
    return _tri_map(gf, gc) @ np.asarray(Sfine)[:gf.n_matrix]


def _tet_map(gf, gc):
    """Projection matrix fine -> coarse of two tetrahedral grids: the exact overlap volumes of
    the matrix cells (tetoverlap.py), divided by the volumes of the coarse cells.  Cached, as
    _tri_map."""
    key = (id(gf), id(gc))
    if key not in _proj_cache:
        import scipy.sparse as sp
        from .tetoverlap import overlap_matrix
        V = overlap_matrix(gf.nodes, gf.cells[:gf.n_matrix], gc.nodes, gc.cells[:gc.n_matrix])
        M = sp.diags(1.0 / np.asarray(V.sum(axis=1)).ravel()) @ V
        _proj_cache[key] = (M.tocsr(), gf, gc)
    return _proj_cache[key][0]


def project_tet(Sfine, gf, gc):
    """Exact mean of the fine matrix saturation over each coarse matrix tetrahedron."""
    return _tet_map(gf, gc) @ np.asarray(Sfine)[:gf.n_matrix]


def project(Sfine, gf, gc):
    if gf.info["kind"] == "cart":
        return project_cart(Sfine, gf, gc)
    if gf.info["kind"] == "tet":
        return project_tet(Sfine, gf, gc)
    return project_tri(Sfine, gf, gc)
