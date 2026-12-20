"""Exact overlap volumes of two tetrahedral grids, for the projection of a saturation from a fine
three-dimensional grid to a coarse one (analysis.project).  The two grids need not be nested.

vol(A & B) = (1/3) sum over the faces F of A & B of (x_F . n_F) |F|  (divergence theorem with
div x = 3).  The faces of A & B are the faces of A clipped by the half-spaces of B and the faces
of B clipped by those of A.  Coplanar faces: a face of A that lies in the plane of a face of B
counts once if the two outward normals agree (A and B on the same side) and not at all if they
are opposite; a face of B that lies in the plane of a face of A never counts (it is counted
through A, or the overlap is flat).

Check on the grids of Case 3 (L1 against s2 and s1p4): the overlaps of every coarse tetrahedron
add up to its volume, and those of every fine tetrahedron to its volume, within 7e-13."""
import numpy as np
import numba as nb


@nb.njit(cache=False)
def _faces(V, N, D):
    """Outward unit normals N[k] and offsets D[k] = N[k] . x of the face opposite vertex k."""
    for k in range(4):
        i0, i1, i2 = (k + 1) % 4, (k + 2) % 4, (k + 3) % 4
        ax, ay, az = V[i1, 0] - V[i0, 0], V[i1, 1] - V[i0, 1], V[i1, 2] - V[i0, 2]
        bx, by, bz = V[i2, 0] - V[i0, 0], V[i2, 1] - V[i0, 1], V[i2, 2] - V[i0, 2]
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        s = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / s, ny / s, nz / s
        d = nx * V[i0, 0] + ny * V[i0, 1] + nz * V[i0, 2]
        if nx * V[k, 0] + ny * V[k, 1] + nz * V[k, 2] - d > 0.0:   # vertex k must lie inside
            nx, ny, nz, d = -nx, -ny, -nz, -d
        N[k, 0], N[k, 1], N[k, 2], D[k] = nx, ny, nz, d


@nb.njit(cache=False)
def _clip(P, n, nx, ny, nz, d, Q):
    """Sutherland-Hodgman: the part of the convex polygon P[:n] with n . x - d <= 0, into Q."""
    m = 0
    for i in range(n):
        j = (i + 1) % n
        da = nx * P[i, 0] + ny * P[i, 1] + nz * P[i, 2] - d
        db = nx * P[j, 0] + ny * P[j, 1] + nz * P[j, 2] - d
        if da <= 0.0:
            Q[m, 0], Q[m, 1], Q[m, 2] = P[i, 0], P[i, 1], P[i, 2]
            m += 1
            if db > 0.0:
                t = da / (da - db)
                Q[m, 0] = P[i, 0] + t * (P[j, 0] - P[i, 0])
                Q[m, 1] = P[i, 1] + t * (P[j, 1] - P[i, 1])
                Q[m, 2] = P[i, 2] + t * (P[j, 2] - P[i, 2])
                m += 1
        elif db <= 0.0:
            t = da / (da - db)
            Q[m, 0] = P[i, 0] + t * (P[j, 0] - P[i, 0])
            Q[m, 1] = P[i, 1] + t * (P[j, 1] - P[i, 1])
            Q[m, 2] = P[i, 2] + t * (P[j, 2] - P[i, 2])
            m += 1
    return m


@nb.njit(cache=False)
def _area(P, n):
    if n < 3:
        return 0.0
    sx = sy = sz = 0.0
    for i in range(1, n - 1):
        ax, ay, az = P[i, 0] - P[0, 0], P[i, 1] - P[0, 1], P[i, 2] - P[0, 2]
        bx, by, bz = P[i + 1, 0] - P[0, 0], P[i + 1, 1] - P[0, 1], P[i + 1, 2] - P[0, 2]
        sx += ay * bz - az * by
        sy += az * bx - ax * bz
        sz += ax * by - ay * bx
    return 0.5 * np.sqrt(sx * sx + sy * sy + sz * sz)


@nb.njit(cache=False)
def _face_part(V, k, Nb, Db, Na_k, coplanar_counts, tol, P, Q):
    """|face k of V clipped by the half-spaces (Nb, Db)|; coplanar planes as in the docstring."""
    n = 3
    c = 0
    for i in range(4):
        if i != k:
            P[c, 0], P[c, 1], P[c, 2] = V[i, 0], V[i, 1], V[i, 2]
            c += 1
    for l in range(4):
        far = 0.0
        for i in range(4):
            if i != k:
                r = abs(Nb[l, 0] * V[i, 0] + Nb[l, 1] * V[i, 1] + Nb[l, 2] * V[i, 2] - Db[l])
                far = max(far, r)
        if far < tol:                       # face k lies in the plane l
            if coplanar_counts and Na_k[0] * Nb[l, 0] + Na_k[1] * Nb[l, 1] + Na_k[2] * Nb[l, 2] > 0.0:
                continue                    # same side: the face bounds the overlap, keep it
            return 0.0
        n = _clip(P, n, Nb[l, 0], Nb[l, 1], Nb[l, 2], Db[l], Q)
        if n < 3:
            return 0.0
        for i in range(n):
            P[i, 0], P[i, 1], P[i, 2] = Q[i, 0], Q[i, 1], Q[i, 2]
    return _area(P, n)


@nb.njit(cache=False)
def overlap(A, B, tol):
    """Volume of the intersection of the tetrahedra A and B (4 x 3 each)."""
    cx = 0.25 * (A[0, 0] + A[1, 0] + A[2, 0] + A[3, 0])
    cy = 0.25 * (A[0, 1] + A[1, 1] + A[2, 1] + A[3, 1])
    cz = 0.25 * (A[0, 2] + A[1, 2] + A[2, 2] + A[3, 2])
    a = np.empty((4, 3))
    b = np.empty((4, 3))
    for i in range(4):
        a[i, 0], a[i, 1], a[i, 2] = A[i, 0] - cx, A[i, 1] - cy, A[i, 2] - cz
        b[i, 0], b[i, 1], b[i, 2] = B[i, 0] - cx, B[i, 1] - cy, B[i, 2] - cz
    Na, Da = np.empty((4, 3)), np.empty(4)
    Nb, Db = np.empty((4, 3)), np.empty(4)
    _faces(a, Na, Da)
    _faces(b, Nb, Db)
    P, Q = np.empty((16, 3)), np.empty((16, 3))
    v = 0.0
    for k in range(4):
        v += Da[k] * _face_part(a, k, Nb, Db, Na[k], True, tol, P, Q)
        v += Db[k] * _face_part(b, k, Na, Da, Nb[k], False, tol, P, Q)
    return v / 3.0


@nb.njit(cache=False)
def overlaps(VC, VF, lo, h, nbin, start, items, tol):
    """All overlaps of the coarse tetrahedra VC with the fine ones VF: (coarse, fine, volume).
    The fine tetrahedra are registered in a uniform grid of bins of size h (start, items: CSR)."""
    nc = VC.shape[0]
    cap = 64 * nc
    I = np.empty(cap, np.int64)
    J = np.empty(cap, np.int64)
    W = np.empty(cap)
    seen = -np.ones(VF.shape[0], np.int64)
    m = 0
    for i in range(nc):
        mn = np.empty(3)
        mx = np.empty(3)
        for d in range(3):
            mn[d] = min(VC[i, 0, d], VC[i, 1, d], VC[i, 2, d], VC[i, 3, d])
            mx[d] = max(VC[i, 0, d], VC[i, 1, d], VC[i, 2, d], VC[i, 3, d])
        b0 = np.empty(3, np.int64)
        b1 = np.empty(3, np.int64)
        for d in range(3):
            b0[d] = max(0, int((mn[d] - lo[d]) / h))
            b1[d] = min(nbin[d] - 1, int((mx[d] - lo[d]) / h))
        for x in range(b0[0], b1[0] + 1):
            for y in range(b0[1], b1[1] + 1):
                for z in range(b0[2], b1[2] + 1):
                    bb = (x * nbin[1] + y) * nbin[2] + z
                    for s in range(start[bb], start[bb + 1]):
                        j = items[s]
                        if seen[j] == i:
                            continue
                        seen[j] = i
                        ok = True
                        for d in range(3):
                            fmn = min(VF[j, 0, d], VF[j, 1, d], VF[j, 2, d], VF[j, 3, d])
                            fmx = max(VF[j, 0, d], VF[j, 1, d], VF[j, 2, d], VF[j, 3, d])
                            if fmx < mn[d] or fmn > mx[d]:
                                ok = False
                        if not ok:
                            continue
                        v = overlap(VC[i], VF[j], tol)
                        if v > 0.0:
                            if m == cap:
                                cap *= 2
                                I2 = np.empty(cap, np.int64)
                                J2 = np.empty(cap, np.int64)
                                W2 = np.empty(cap)
                                I2[:m], J2[:m], W2[:m] = I[:m], J[:m], W[:m]
                                I, J, W = I2, J2, W2
                            I[m], J[m], W[m] = i, j, v
                            m += 1
    return I[:m], J[:m], W[:m]


def overlap_matrix(nodes_f, tets_f, nodes_c, tets_c, tol=1e-12):
    """Sparse (n_coarse x n_fine) matrix of the overlap volumes."""
    import scipy.sparse as sp
    VF = np.ascontiguousarray(nodes_f[tets_f], float)
    VC = np.ascontiguousarray(nodes_c[tets_c], float)
    lo = np.minimum(VF.min(axis=(0, 1)), VC.min(axis=(0, 1))) - 1e-9
    hi = np.maximum(VF.max(axis=(0, 1)), VC.max(axis=(0, 1))) + 1e-9
    h = 2.0 * np.mean(np.abs(VF[:, 1] - VF[:, 0]))          # about two fine edges
    nbin = np.maximum(1, np.ceil((hi - lo) / h).astype(np.int64))
    fmn = ((VF.min(axis=1) - lo) / h).astype(np.int64)
    fmx = np.minimum(((VF.max(axis=1) - lo) / h).astype(np.int64), nbin - 1)
    # register every fine tetrahedron in all the bins that its bounding box touches
    lists = []
    for dx in range(int((fmx - fmn)[:, 0].max()) + 1):
        for dy in range(int((fmx - fmn)[:, 1].max()) + 1):
            for dz in range(int((fmx - fmn)[:, 2].max()) + 1):
                b = fmn + np.array([dx, dy, dz])
                ok = np.all(b <= fmx, axis=1)
                idx = np.where(ok)[0]
                lists.append(((b[ok, 0] * nbin[1] + b[ok, 1]) * nbin[2] + b[ok, 2], idx))
    bins = np.concatenate([l[0] for l in lists])
    items = np.concatenate([l[1] for l in lists])
    order = np.argsort(bins, kind="stable")
    bins, items = bins[order], items[order]
    start = np.searchsorted(bins, np.arange(int(np.prod(nbin)) + 1))
    I, J, W = overlaps(VC, VF, lo, h, nbin, start, items.astype(np.int64), tol)
    return sp.csr_matrix((W, (I, J)), shape=(len(tets_c), len(tets_f)))
