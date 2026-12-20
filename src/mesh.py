"""Mixed-dimensional (DFM) grids as a graph of cells and two-point connections.

The 2D rock matrix is a polygonal mesh; each fracture is a chain of 1D cells that
coincide with matrix edges (conforming grid); fracture intersections are 0D cells.
For conforming grids and TPFA, the mortar unknowns of the dual-mortar formulation can
be eliminated cell by cell, which turns every matrix-fracture (and fracture-
intersection) coupling into a two-point connection whose transmissibility is the
series combination of the half-cell transmissibility on the higher-dimensional side
and the normal (interface) transmissibility.  Interfaces are therefore "faces" of
the graph and can be given any of the upwind schemes used inside the subdomains.

Connection types (``ctype``):
    0  matrix-matrix face           (bulk)
    1  fracture-fracture face       (bulk, in-plane flow, aperture-scaled)
    2  matrix-fracture interface    (mortar Gamma between 2D and 1D)
    3  fracture-intersection iface  (mortar Gamma between 1D and 0D)
"""
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DFMGrid:
    # cells
    vol: np.ndarray          # cell measure times codimension extension (eps^a)
    poro: np.ndarray
    z: np.ndarray            # vertical coordinate of the cell centre
    xy: np.ndarray           # centre coordinates (for plotting / projections)
    dim: np.ndarray          # 2, 1 or 0
    sd: np.ndarray           # subdomain id: 0 matrix, 1..nf fractures, -1 intersections
    # connections
    m: np.ndarray
    n: np.ndarray
    T: np.ndarray
    dz: np.ndarray           # z_m - z_n
    ctype: np.ndarray
    # bookkeeping
    n_matrix: int = 0
    n_frac: int = 0
    n_int: int = 0
    nodes: np.ndarray = None
    cells: np.ndarray = None  # matrix polygons (node indices)
    frac_edges: np.ndarray = None
    info: dict = field(default_factory=dict)

    @property
    def nc(self):
        return self.vol.shape[0]

    @property
    def nf(self):
        return self.m.shape[0]


# ----------------------------------------------------------------------------
def _polygon_geometry(nodes, cells):
    """Centroids and areas of (convex) polygons given CCW node lists."""
    x = nodes[cells, 0]
    y = nodes[cells, 1]
    xs = np.roll(x, -1, axis=1)
    ys = np.roll(y, -1, axis=1)
    cross = x * ys - xs * y
    area = 0.5 * cross.sum(axis=1)
    cx = ((x + xs) * cross).sum(axis=1) / (6.0 * area)
    cy = ((y + ys) * cross).sum(axis=1) / (6.0 * area)
    return np.column_stack([cx, cy]), area


def build_dfm(nodes, cells, frac_edges, frac_id, prm):
    """Assemble the DFM connection graph.

    nodes      (Nn, 2)
    cells      (Nc, nv) CCW polygons (triangles or quads)
    frac_edges (Ne, 2) node pairs lying on fractures (must be mesh edges)
    frac_id    (Ne,)   fracture index 0..nfrac-1 of every fracture edge
    prm        dict with K_m, poro_m and per-fracture lists K_f, kperp, eps, poro_f,
               and poro_int (intersections)
    """
    nodes = np.asarray(nodes, float)
    cells = np.asarray(cells, int)
    Nc, nv = cells.shape
    Nn = nodes.shape[0]
    cxy, area = _polygon_geometry(nodes, cells)
    if np.any(area <= 0):
        raise ValueError("cells must be CCW")

    a = cells.ravel()
    b = np.roll(cells, -1, axis=1).ravel()
    owner = np.repeat(np.arange(Nc), nv)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo.astype(np.int64) * Nn + hi
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ne = uniq.shape[0]
    order = np.argsort(inv, kind="stable")
    inv_sorted = inv[order]
    first = np.searchsorted(inv_sorted, np.arange(ne), side="left")
    c1 = owner[order[first]]
    c2 = np.where(cnt == 2, owner[order[np.minimum(first + 1, order.size - 1)]], -1)
    e_lo = (uniq // Nn).astype(int)
    e_hi = (uniq % Nn).astype(int)
    xe = 0.5 * (nodes[e_lo] + nodes[e_hi])
    tvec = nodes[e_hi] - nodes[e_lo]
    le = np.linalg.norm(tvec, axis=1)
    nrm = np.column_stack([tvec[:, 1], -tvec[:, 0]]) / le[:, None]

    # fracture edges -> edge index
    fe = np.asarray(frac_edges, int).reshape(-1, 2)
    fkey = np.minimum(fe[:, 0], fe[:, 1]).astype(np.int64) * Nn + np.maximum(fe[:, 0], fe[:, 1])
    fidx = np.searchsorted(uniq, fkey)
    if fe.shape[0] and (np.any(fidx >= ne) or np.any(uniq[np.minimum(fidx, ne - 1)] != fkey)):
        raise ValueError("fracture edge is not a mesh edge")
    is_frac = np.zeros(ne, bool)
    is_frac[fidx] = True
    if np.any(cnt[fidx] != 2):
        raise ValueError("fracture edges must be interior")

    K_m = prm["K_m"]
    Km = np.full(Nc, K_m) if np.isscalar(K_m) else np.asarray(K_m)

    def half_trans(c, e, K):
        d = xe[e] - cxy[c]
        return K * le[e] * np.abs(np.einsum("ij,ij->i", d, nrm[e])) / np.einsum("ij,ij->i", d, d)

    M, N, T, DZ, CT = [], [], [], [], []
    # interface connections as two halves in series (higher-dimensional side m, lower-dimensional
    # side n): transmissibilities and vertical offsets of each half; NaN on faces.  Used by the
    # characteristic interface flux (fvc.py), which gives each half its own flux function.
    H1T, H1Z, H2T, H2Z = [], [], [], []
    # barrier[sigma]: the lower-dimensional side is less permeable across than the
    # higher-dimensional cell is (k_perp < K).  Only these interfaces get two flux functions.
    HB = []

    def _nohalf(k):
        for L in (H1T, H1Z, H2T, H2Z):
            L.append(np.full(k, np.nan))
        HB.append(np.zeros(k, bool))
    # --- matrix-matrix
    mm = np.where((cnt == 2) & (~is_frac))[0]
    t1 = half_trans(c1[mm], mm, Km[c1[mm]])
    t2 = half_trans(c2[mm], mm, Km[c2[mm]])
    M.append(c1[mm]); N.append(c2[mm]); T.append(t1 * t2 / (t1 + t2))
    DZ.append(cxy[c1[mm], 1] - cxy[c2[mm], 1]); CT.append(np.zeros(mm.size, int)); _nohalf(mm.size)

    # --- fracture cells
    nfr = fe.shape[0]
    fid = np.asarray(frac_id, int)
    epsf = np.asarray(prm["eps"], float)[fid]
    Kf = np.asarray(prm["K_f"], float)[fid]
    kpf = np.asarray(prm["kperp"], float)[fid]
    porof = np.asarray(prm["poro_f"], float)[fid]
    fc_index = Nc + np.arange(nfr)
    fxy = xe[fidx]
    fl = le[fidx]
    # --- matrix-fracture interfaces (both sides)
    # Potential drop: matrix centre -> trace (half cell, TPFA) in series with the
    # mortar law (5c) of Ballini et al. 2024, whose gravity term acts over the half
    # aperture eps/2 along the normal.  Hence dz = (z_c - z_e) + (eps/2) nu_z, with
    # nu the unit normal of the fracture pointing towards the matrix cell.  Without
    # the eps/2 term, buoyant counter-current exchange across the fracture would
    # vanish as h -> 0.
    for side in (c1, c2):
        cc = side[fidx]
        tm = half_trans(cc, fidx, Km[cc])
        tp = kpf * fl / (0.5 * epsf)
        nz = nrm[fidx, 1] * np.sign(np.einsum("ij,ij->i", cxy[cc] - fxy, nrm[fidx]))
        M.append(cc); N.append(fc_index); T.append(1.0 / (1.0 / tm + 1.0 / tp))
        DZ.append(cxy[cc, 1] - fxy[:, 1] + 0.5 * epsf * nz); CT.append(np.full(nfr, 2))
        H1T.append(tm); H1Z.append(cxy[cc, 1] - fxy[:, 1]); H2T.append(tp); H2Z.append(0.5 * epsf * nz)
        HB.append(kpf < Km[cc])

    # --- fracture in-plane connections and intersections
    inc = {}
    for k in range(nfr):
        for node in (fe[k, 0], fe[k, 1]):
            inc.setdefault(int(node), []).append(k)
    int_xy, int_vol, int_poro = [], [], []
    for node, lst in inc.items():
        if len(lst) < 2:
            continue  # tip or boundary: no flow
        fr = set(fid[lst])
        dist = np.linalg.norm(fxy[lst] - nodes[node], axis=1)
        tf = epsf[lst] * Kf[lst] / dist
        if len(lst) == 2 and len(fr) == 1:
            i, j = lst
            M.append(np.array([fc_index[i]])); N.append(np.array([fc_index[j]]))
            T.append(np.array([tf[0] * tf[1] / (tf[0] + tf[1])]))
            DZ.append(np.array([fxy[i, 1] - fxy[j, 1]])); CT.append(np.array([1])); _nohalf(1)
        else:
            ic = Nc + nfr + len(int_xy)
            eps_i = float(np.mean(epsf[lst]))
            kp_int = 1.0 / sum(1.0 / float(np.asarray(prm["kperp"])[f]) for f in fr)
            tp = 2.0 * kp_int  # eps^{b-1} k_perp (2/eps) with b = 2
            int_xy.append(nodes[node]); int_vol.append(eps_i ** 2); int_poro.append(prm.get("poro_int", 0.25))
            M.append(fc_index[lst]); N.append(np.full(len(lst), ic))
            T.append(1.0 / (1.0 / tf + 1.0 / tp))
            tz = (fxy[lst, 1] - nodes[node, 1]) / dist  # unit tangent node -> fracture cell
            DZ.append(fxy[lst, 1] - nodes[node, 1] + 0.5 * eps_i * tz); CT.append(np.full(len(lst), 3))
            H1T.append(tf); H1Z.append(fxy[lst, 1] - nodes[node, 1])
            H2T.append(np.full(len(lst), tp)); H2Z.append(0.5 * eps_i * tz)
            # an intersection is a barrier for a fracture if one of the fractures that meet there
            # is less permeable across than this fracture is along
            HB.append(min(float(np.asarray(prm["kperp"])[f]) for f in fr) < Kf[lst])
    nint = len(int_xy)
    int_xy = np.array(int_xy).reshape(-1, 2)

    vol = np.concatenate([area, epsf * fl, np.array(int_vol)])
    poro_m = prm["poro_m"]
    poro = np.concatenate([np.full(Nc, poro_m) if np.isscalar(poro_m) else np.asarray(poro_m),
                           porof, np.array(int_poro)])
    xy = np.vstack([cxy, fxy, int_xy])
    dim = np.concatenate([np.full(Nc, 2), np.full(nfr, 1), np.zeros(nint, int)])
    sd = np.concatenate([np.zeros(Nc, int), fid + 1, -np.ones(nint, int)])
    g = DFMGrid(vol=vol, poro=poro, z=xy[:, 1].copy(), xy=xy, dim=dim, sd=sd,
                m=np.concatenate(M).astype(int), n=np.concatenate(N).astype(int),
                T=np.concatenate(T), dz=np.concatenate(DZ), ctype=np.concatenate(CT),
                n_matrix=Nc, n_frac=nfr, n_int=nint, nodes=nodes, cells=cells,
                frac_edges=fe)
    g.info["frac_len"] = fl
    g.info["frac_id"] = fid
    g.info["area"] = area
    g.info["half"] = dict(t1=np.concatenate(H1T), dz1=np.concatenate(H1Z),
                          t2=np.concatenate(H2T), dz2=np.concatenate(H2Z),
                          barrier=np.concatenate(HB))
    return g


def b24_interfaces(g):
    """Copy of a grid in which the interface connections follow the mortar law (5c) of Ballini et
    al. (2024) as that paper discretizes it: the trace of the pressure of the higher-dimensional
    cell is its cell value (no trace reconstruction), so the connection has the transmissibility
    and the vertical offset of the lower-dimensional half alone (k_perp over half the aperture).
    In the returned grid T and dz of the interfaces are those of this half; the faces are
    unchanged.  The series connection of the original grid adds the half cell of the
    higher-dimensional side, with one trace pressure per phase."""
    import copy
    hf = g.info["half"]
    has = np.isfinite(hf["t2"])
    g2 = copy.copy(g)
    g2.info = dict(g.info)
    g2.T = np.where(has, hf["t2"], g.T)
    g2.dz = np.where(has, hf["dz2"], g.dz)
    return g2


# ----------------------------------------------------------------------------
def cartesian(nx, ny, Lx=1.0, Ly=1.0):
    xs = np.linspace(0, Lx, nx + 1)
    ys = np.linspace(0, Ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    nid = lambda i, j: j * (nx + 1) + i
    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    I = I.ravel(); J = J.ravel()
    cells = np.column_stack([nid(I, J), nid(I + 1, J), nid(I + 1, J + 1), nid(I, J + 1)])
    return nodes, cells, xs, ys


def cartesian_fracture_edges(nx, ny, xs, ys, segs, tol=1e-10):
    """Grid-aligned fracture segments ((x0,y0),(x1,y1)) -> list of mesh edges."""
    nid = lambda i, j: j * (nx + 1) + i
    edges, ids = [], []
    for k, ((x0, y0), (x1, y1)) in enumerate(segs):
        if abs(y0 - y1) < tol:  # horizontal
            j = int(np.argmin(np.abs(ys - y0)))
            i0 = int(np.argmin(np.abs(xs - min(x0, x1))))
            i1 = int(np.argmin(np.abs(xs - max(x0, x1))))
            for i in range(i0, i1):
                edges.append((nid(i, j), nid(i + 1, j))); ids.append(k)
        elif abs(x0 - x1) < tol:  # vertical
            i = int(np.argmin(np.abs(xs - x0)))
            j0 = int(np.argmin(np.abs(ys - min(y0, y1))))
            j1 = int(np.argmin(np.abs(ys - max(y0, y1))))
            for j in range(j0, j1):
                edges.append((nid(i, j), nid(i, j + 1))); ids.append(k)
        else:
            raise ValueError("only grid-aligned fractures on Cartesian grids")
    return np.array(edges, int).reshape(-1, 2), np.array(ids, int)


# ----------------------------------------------------------------------------
def gmsh_triangulation(segs, h, h_frac=None, workdir=None, tag="mesh"):
    """Conforming triangulation of the unit square with embedded fracture segments.

    Uses the gmsh executable with the OpenCASCADE kernel (BooleanFragments computes
    the fracture intersections and splits the segments there)."""
    h_frac = h if h_frac is None else h_frac
    workdir = workdir or tempfile.mkdtemp(prefix="gm_")
    geo = os.path.join(workdir, f"{tag}.geo")
    msh = os.path.join(workdir, f"{tag}.msh")
    L = ['SetFactory("OpenCASCADE");', f"Mesh.MeshSizeMax = {h};", f"Mesh.MeshSizeMin = {min(h, h_frac) / 4};",
         "Mesh.Algorithm = 6;", "Rectangle(1) = {0,0,0,1,1};"]
    for k, ((x0, y0), (x1, y1)) in enumerate(segs):
        L.append(f"Point({1000 + 2 * k}) = {{{x0},{y0},0,{h_frac}}};")
        L.append(f"Point({1001 + 2 * k}) = {{{x1},{y1},0,{h_frac}}};")
        L.append(f"Line({2000 + k}) = {{{1000 + 2 * k},{1001 + 2 * k}}};")
    if segs:
        L.append(f"BooleanFragments{{ Surface{{1}}; Delete; }}{{ Line{{2000:{2000 + len(segs) - 1}}}; Delete; }}")
    L.append(f"MeshSize{{ PointsOf{{ Surface{{:}}; }} }} = {h};")
    L.append(f"MeshSize{{ PointsOf{{ Line{{:}}; }} }} = {h};")
    text = "\n".join(L) + "\n"
    cached = os.path.exists(msh) and os.path.exists(geo) and open(geo).read() == text
    if not cached:
        with open(geo, "w") as fh:
            fh.write(text)
        subprocess.run(["gmsh", "-2", "-format", "msh22", "-save_all", geo, "-o", msh],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    nodes, tris, lines = _read_msh22(msh)
    # orient CCW
    p = nodes[tris]
    sa = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    tris[sa < 0] = tris[sa < 0][:, [0, 2, 1]]
    # fracture edges = line elements not on the boundary; id by geometric match
    mid = 0.5 * (nodes[lines[:, 0]] + nodes[lines[:, 1]])
    onb = (np.abs(mid[:, 0]) < 1e-9) | (np.abs(mid[:, 0] - 1) < 1e-9) | (np.abs(mid[:, 1]) < 1e-9) | (np.abs(mid[:, 1] - 1) < 1e-9)
    fl = lines[~onb]
    fm = mid[~onb]
    ids = np.empty(fl.shape[0], int)
    dmin = np.full(fl.shape[0], np.inf)
    for k, ((x0, y0), (x1, y1)) in enumerate(segs):
        a = np.array([x0, y0]); b = np.array([x1, y1])
        t = np.clip(((fm - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        d = np.linalg.norm(fm - (a + t[:, None] * (b - a)), axis=1)
        better = d < dmin
        ids[better] = k
        dmin[better] = d[better]
    assert np.all(dmin < 1e-7), "unmatched fracture edge"
    return nodes, tris, fl, ids


def _read_msh22(path):
    with open(path) as fh:
        lines = fh.read().split("\n")
    i = lines.index("$Nodes")
    nn = int(lines[i + 1])
    raw = np.array([list(map(float, l.split())) for l in lines[i + 2:i + 2 + nn]])
    ids = raw[:, 0].astype(int)
    remap = -np.ones(ids.max() + 1, int)
    remap[ids] = np.arange(nn)
    nodes = raw[:, 1:3]
    i = lines.index("$Elements")
    ne = int(lines[i + 1])
    tris, segs = [], []
    for l in lines[i + 2:i + 2 + ne]:
        s = list(map(int, l.split()))
        et, nt = s[1], s[2]
        conn = s[3 + nt:]
        if et == 2:
            tris.append(remap[conn])
        elif et == 1:
            segs.append(remap[conn])
    tris = np.array(tris, int)
    segs = np.unique(np.sort(np.array(segs, int), axis=1), axis=0)
    # drop unused nodes (e.g. OCC construction points)
    used = np.unique(np.concatenate([tris.ravel(), segs.ravel()]))
    newid = -np.ones(nodes.shape[0], int)
    newid[used] = np.arange(used.size)
    return nodes[used], newid[tris], newid[segs]


# ----------------------------------------------------------------------------
def load_dfm(path):
    """DFM graph written by pp_convert / case_3_network_3d/make_grids.py (PorePy grids)."""
    d = np.load(path, allow_pickle=False)
    g = DFMGrid(vol=d["vol"], poro=d["poro"], z=d["z"], xy=d["xy"], dim=d["dim"], sd=d["sd"],
                m=d["m"].astype(int), n=d["n"].astype(int), T=d["T"], dz=d["dz"],
                ctype=d["ctype"].astype(int), n_matrix=int(d["n_matrix"]), n_frac=int(d["n_frac"]),
                n_int=int(d["n_int"]), nodes=d["nodes"], cells=d["cells"] if "cells" in d.files else None)
    g.info.update(kind=str(d["kind"]), nd=int(d["nd"]), vdir=int(d["vdir"]), area=d["area"],
                  frac_id=d["frac_id"])
    for k in ("nx", "ny"):
        if k in d.files:
            g.info[k] = int(d[k])
    if "h" in d.files:
        g.info["h"] = float(d["h"])
    if "eps" in d.files:   # aperture (wasserstein.py on three-dimensional grids)
        g.info["eps"] = float(d["eps"])
    if "h_t1" in d.files:  # halves of the interface connections (characteristic interface flux)
        g.info["half"] = dict(t1=d["h_t1"], dz1=d["h_dz1"], t2=d["h_t2"], dz2=d["h_dz2"])
    return g
