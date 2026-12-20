"""PorePy mixed-dimensional grid -> DFM connection graph (fields of mesh.DFMGrid).

Run with a Python that has PorePy installed (see README); the output is an .npz file
that ``mesh.load_dfm`` reads without PorePy.

Model (as in Ballini et al. 2024, dual-mortar TPFA on matching grids): the mortar
unknowns are eliminated mortar cell by mortar cell, so every interface becomes a
two-point connection between the primary cell next to the mortar cell and the
secondary cell, with the series transmissibility of the primary half cell and of the
normal (interface) law

    t_perp = eps^(nd - d_h) * k_perp * (2 / eps) * |mortar cell|,

(d_h dimension of the primary subdomain, eps the aperture), and the gravity lever

    dz = (z_c - z_face) + (eps / 2) * nu_z,

nu the unit normal of the primary face pointing towards the primary cell.  Inside a
subdomain of dimension d the TPFA half transmissibility is scaled by the specific
volume eps^(nd - d); cell measures are scaled in the same way.
"""
import numpy as np
import scipy.sparse as sps


def _faces_cells(sd):
    """For every face of sd: up to two adjacent cells (-1 if absent)."""
    cf = sps.csr_matrix(sd.cell_faces)
    fi, ci = cf.nonzero()
    order = np.lexsort((ci, fi))
    fi, ci = fi[order], ci[order]
    c1 = -np.ones(sd.num_faces, int)
    c2 = -np.ones(sd.num_faces, int)
    first = np.ones(fi.size, bool)
    first[1:] = fi[1:] != fi[:-1]
    c1[fi[first]] = ci[first]
    c2[fi[~first]] = ci[~first]
    return c1, c2


def _half_trans(sd, cells, faces, K, sv):
    xc = sd.cell_centers[:, cells]
    xf = sd.face_centers[:, faces]
    d = xf - xc
    a = sd.face_areas[faces]
    nrm = sd.face_normals[:, faces] / np.where(a > 0, a, 1.0)
    return K * sv * a * np.abs(np.sum(nrm * d, axis=0)) / np.sum(d * d, axis=0)


def convert(mdg, eps, K_of, kperp_of, poro_of, vdir):
    """Build the connection graph.

    K_of(sd), kperp_of(sd), poro_of(sd) return scalars for subdomain sd (kperp_of is
    called for lower-dimensional subdomains only); vdir is the index of the vertical
    coordinate (gravity acts in -e_vdir)."""
    nd = mdg.dim_max()
    sds = [sd for d in range(nd, -1, -1) for sd in mdg.subdomains(dim=d)]
    offset, start = {}, 0
    for sd in sds:
        offset[sd] = start
        start += sd.num_cells
    nc = start

    vol, poro, xyz, dim, sdid = [], [], [], [], []
    for sd in sds:
        sv = eps ** (nd - sd.dim)
        vol.append(sd.cell_volumes * sv)
        poro.append(np.full(sd.num_cells, poro_of(sd)))
        xyz.append(sd.cell_centers.T.copy())
        dim.append(np.full(sd.num_cells, sd.dim))
        if sd.dim == nd:
            sid = 0
        elif sd.dim == nd - 1:
            sid = sd.frac_num + 1
        else:
            sid = -(nd - sd.dim)  # -1 intersection lines (3D) / points (2D), -2 points (3D)
        sdid.append(np.full(sd.num_cells, sid))
    vol = np.concatenate(vol)
    poro = np.concatenate(poro)
    xyz = np.vstack(xyz)
    dim = np.concatenate(dim)
    sdid = np.concatenate(sdid)
    z = xyz[:, vdir].copy()

    M, N, T, DZ, CT = [], [], [], [], []
    # interface connections as two halves in series (primary side first): transmissibility and
    # vertical offset of each half, NaN on ordinary faces (as mesh.build_dfm; used by the
    # characteristic interface flux, which gives each half its own flux function)
    H1T, H1Z, H2T, H2Z = [], [], [], []
    # --- connections inside subdomains (dimension >= 1)
    for sd in sds:
        if sd.dim == 0 or sd.num_faces == 0:
            continue
        c1, c2 = _faces_cells(sd)
        inner = np.where((c1 >= 0) & (c2 >= 0))[0]
        if inner.size == 0:
            continue
        sv = eps ** (nd - sd.dim)
        K = K_of(sd)
        t1 = _half_trans(sd, c1[inner], inner, K, sv)
        t2 = _half_trans(sd, c2[inner], inner, K, sv)
        o = offset[sd]
        M.append(o + c1[inner]); N.append(o + c2[inner]); T.append(t1 * t2 / (t1 + t2))
        DZ.append(sd.cell_centers[vdir, c1[inner]] - sd.cell_centers[vdir, c2[inner]])
        CT.append(np.full(inner.size, 0 if sd.dim == nd else 1))
        for H in (H1T, H1Z, H2T, H2Z):
            H.append(np.full(inner.size, np.nan))

    # --- interfaces (mortar cells eliminated)
    for intf in mdg.interfaces():
        sh, sl = mdg.interface_to_subdomain_pair(intf)
        P = sps.csr_matrix(intf.primary_to_mortar_int())
        S = sps.csr_matrix(intf.secondary_to_mortar_int())
        if np.any(np.diff(P.indptr) != 1) or np.any(np.diff(S.indptr) != 1):
            raise ValueError("non-matching interface: mortar elimination needs matching grids")
        f = P.indices
        lc = S.indices
        c1, c2 = _faces_cells(sh)
        ch = np.where(c1[f] >= 0, c1[f], c2[f])
        assert np.all(ch >= 0)
        sv_h = eps ** (nd - sh.dim)
        th = _half_trans(sh, ch, f, K_of(sh), sv_h)
        tp = sv_h * kperp_of(sl) * (2.0 / eps) * intf.cell_volumes
        a = sh.face_areas[f]
        nrm = sh.face_normals[:, f] / a
        towards = np.sign(np.sum(nrm * (sh.cell_centers[:, ch] - sh.face_centers[:, f]), axis=0))
        nu_z = nrm[vdir] * towards
        M.append(offset[sh] + ch); N.append(offset[sl] + lc); T.append(1.0 / (1.0 / th + 1.0 / tp))
        DZ.append(sh.cell_centers[vdir, ch] - sh.face_centers[vdir, f] + 0.5 * eps * nu_z)
        CT.append(np.full(f.size, 2 if sh.dim == nd else 3))
        H1T.append(th); H1Z.append(sh.cell_centers[vdir, ch] - sh.face_centers[vdir, f])
        H2T.append(tp); H2Z.append(0.5 * eps * nu_z)

    out = dict(vol=vol, poro=poro, z=z, xy=xyz, dim=dim, sd=sdid,
               m=np.concatenate(M).astype(np.int64), n=np.concatenate(N).astype(np.int64),
               T=np.concatenate(T), dz=np.concatenate(DZ), ctype=np.concatenate(CT).astype(np.int64),
               n_matrix=int(sum(sd.num_cells for sd in mdg.subdomains(dim=nd))),
               n_frac=int(sum(sd.num_cells for sd in mdg.subdomains(dim=nd - 1))),
               n_int=int(sum(sd.num_cells for d in range(nd - 1) for sd in mdg.subdomains(dim=d))),
               nd=nd, vdir=vdir, eps=eps,
               h_t1=np.concatenate(H1T), h_dz1=np.concatenate(H1Z),
               h_t2=np.concatenate(H2T), h_dz2=np.concatenate(H2Z))
    # geometry of the bulk grid for plotting / projections
    g = mdg.subdomains(dim=nd)[0]
    out["nodes"] = g.nodes.T.copy()
    cn = sps.csc_matrix(g.cell_nodes())
    nn = np.diff(cn.indptr)
    if np.all(nn == nn[0]):
        cells = cn.indices.reshape(-1, nn[0])
        if nd == 2:  # order polygon nodes counter-clockwise
            P = g.nodes[:2][:, cells]  # 2 x nc x nv
            ctr = P.mean(axis=2, keepdims=True)
            ang = np.arctan2(P[1] - ctr[1], P[0] - ctr[0])
            cells = np.take_along_axis(cells, np.argsort(ang, axis=1), axis=1)
        out["cells"] = cells
    out["area"] = g.cell_volumes.copy()
    out["frac_id"] = np.concatenate([np.full(sd.num_cells, sd.frac_num) for sd in mdg.subdomains(dim=nd - 1)]) \
        if mdg.subdomains(dim=nd - 1) else np.zeros(0, int)
    return out
