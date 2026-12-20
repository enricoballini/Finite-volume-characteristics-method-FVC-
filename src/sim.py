"""Fully implicit finite-volume schemes on DFM graphs: residual and Jacobian (Model), Newton's method with
the saturation limits of Ballini et al. (2024), the backward Euler time loop (simulate), and the
pressure solve at a frozen saturation (pressure_solve), which FVC uses as its second stage."""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import dual as D
from .fluxes import Faces, face_fluxes


class Scheme:
    """bulk/iface: flux schemes (fluxes.face_fluxes) on the faces and on the interfaces."""

    def __init__(self, bulk="PPU", iface=None):
        self.bulk = bulk
        self.iface = bulk if iface is None else iface


class Model:
    def __init__(self, grid, fluid, scheme):
        self.g = grid
        self.fl = fluid
        self.sc = scheme
        N = grid.nc
        self.N = N
        m, n = grid.m, grid.n
        absdz = np.abs(grid.dz)
        cwa = np.where(absdz > 1e-14, 2.0 / (max(fluid.rho0) * fluid.g * np.maximum(absdz, 1e-300)), 1e6)
        self.cwa = np.minimum(cwa, 1e6)
        is_if = grid.ctype >= 2
        if self.sc.bulk == self.sc.iface:
            self.groups = [(np.arange(grid.nf), self.sc.bulk)]
        else:
            self.groups = [(np.where(~is_if)[0], self.sc.bulk), (np.where(is_if)[0], self.sc.iface)]
        # sparsity bookkeeping
        cols = np.column_stack([m, n, N + m, N + n]).ravel()
        self._cols_face = cols
        self._rm = np.repeat(m, 4)
        self._rn = np.repeat(n, 4)
        ar = np.arange(N)
        self._acc_rows = np.concatenate([ar, ar])
        self._acc_cols = np.concatenate([ar, N + ar])
        self.vphi = grid.vol * grid.poro

    # -------------------------------------------------------------- residual
    def accumulation(self, x, dual=True):
        N = self.N
        if dual:
            p = D.seed(x[:N], 0, 2)
            S = D.seed(x[N:], 1, 2)
        else:
            p, S = x[:N], x[N:]
        a0 = self.fl.rho(p, 0) * S * self.vphi
        a1 = self.fl.rho(p, 1) * (1.0 - S) * self.vphi
        return a0, a1

    def fluxes(self, x):
        g = self.g
        nf = g.nf
        Q0v = np.empty(nf); Q1v = np.empty(nf); QTv = np.empty(nf)
        Q0d = np.empty((nf, 4)); Q1d = np.empty((nf, 4)); QTd = np.empty((nf, 4))
        for idx, sch in self.groups:
            fc = Faces(x, self.N, g.m[idx], g.n[idx], g.T[idx], g.dz[idx], self.fl, self.cwa[idx])
            Q0, Q1, QT = face_fluxes(sch, fc)
            Q0v[idx], Q1v[idx], QTv[idx] = Q0.v, Q1.v, QT.v
            Q0d[idx], Q1d[idx], QTd[idx] = Q0.d, Q1.d, QT.d
        return (Q0v, Q0d), (Q1v, Q1d), (QTv, QTd)

    def assemble(self, x, acc_old, dt):
        N = self.N
        g = self.g
        a0, a1 = self.accumulation(x)
        (Q0v, Q0d), _, (QTv, QTd) = self.fluxes(x)
        A = (a0 + a1, acc_old[0] + acc_old[1], QTv, QTd)    # total mass
        B = (a0, acc_old[0], Q0v, Q0d)                       # mass of phase 0
        R = np.empty(2 * N)
        rows, cols, vals = [], [], []
        for blk, (acc, accold, Qv, Qd) in enumerate((A, B)):
            off = blk * N
            div = np.bincount(g.m, Qv, N) - np.bincount(g.n, Qv, N)
            R[off:off + N] = (acc.v - accold) / dt + div
            dd = Qd.ravel()
            rows += [off + self._rm, off + self._rn, off + self._acc_rows]
            cols += [self._cols_face, self._cols_face, self._acc_cols]
            vals += [dd, -dd, np.concatenate([acc.d[:, 0], acc.d[:, 1]]) / dt]
        J = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(2 * N, 2 * N))
        return R, J

    def frozen_velocity(self, x):
        g = self.g
        fc = Faces(x, self.N, g.m, g.n, g.T, g.dz, self.fl, self.cwa)
        qt = fc.qt_wa()[0]
        return qt.v, fc.G.v


class Stats:
    """Counts and histories of a run (one entry per step in t, dt, its, wasted, cuts, subs)."""

    def __init__(self):
        self.t, self.dt, self.its, self.wasted, self.cuts = [], [], [], [], []
        self.subs = []
        self.total_its = 0
        self.total_wasted = 0
        self.total_cuts = 0
        self.lin_solves_p = 0
        self.wall = 0.0
        self.failed = False
        self.f_fact = 0.0        # flops: LU factorizations
        self.f_sub = 0.0         # flops: triangular substitutions (+ refinement)
        self.lin_solver = "superlu-plain"
        self.stop = ""


def newton(model, x_old, dt, x0, tol=1e-6, kmax=15, stats=None, dsmax=None, solver=None):
    """Newton's method with saturation clipping to [0, 1] (as in Ballini et al. 2024).

    dsmax: optional cap on the change of the saturation of a cell in one iteration (0.2 for PPU and
    HU-B24; the update is limited, then clipped).
    solver: linsolve.Pardiso / linsolve.SuperLU (flops accounted in ``stats``) or None
    (plain scipy splu, no accounting).
    Returns x, converged, iterations, failure reason."""
    N = model.N
    a0, a1 = model.accumulation(x_old, dual=False)
    acc_old = (a0, a1)
    x = x0.copy()
    for k in range(1, kmax + 1):
        R, J = model.assemble(x, acc_old, dt)
        if not np.all(np.isfinite(R)):
            return x, False, k, "nonfinite"
        try:
            if solver is None:
                dx = spla.splu(J).solve(-R)
            else:
                dx, ff, fs = solver.solve(J, -R)
                if stats is not None:
                    stats.f_fact += ff
                    stats.f_sub += fs
        except (RuntimeError, ValueError):
            return x, False, k, "singular"
        if not np.all(np.isfinite(dx)):
            return x, False, k, "nonfinite"
        xn = x + dx
        if dsmax is not None:
            S0, S1 = x[N:], xn[N:]
            dS = S1 - S0
            S1[:] = S0 + np.clip(dS, -dsmax, dsmax)
        np.clip(xn[N:], 0.0, 1.0, out=xn[N:])
        err = np.linalg.norm(xn - x) / np.sqrt(2 * N)
        x = xn
        if err < tol:
            return x, True, k, ""
        if err > 1e6:
            return x, False, k, "diverged"
    return x, False, kmax, "maxit"


def simulate(model, x0, T_end, dt_max, out_times=(), tol=1e-6, kmax=15, dt_min=1e-12,
             max_wall=None, verbose=False, dsmax=None, solver=None):
    """Backward Euler with the time-step strategy of Ballini et al. (2024): halve dt on
    Newton failure, restore dt_max after every converged step."""
    st = Stats()
    N = model.N
    x = x0.copy()
    t = 0.0
    dt = dt_max
    outs = {}
    out_times = sorted(out_times)
    oi = 0
    while oi < len(out_times) and out_times[oi] <= 0:
        outs[out_times[oi]] = x[N:].copy(); oi += 1
    t0 = time.perf_counter()
    if solver is not None:
        st.lin_solver = solver.name
    while t < T_end - 1e-12 * T_end:
        dtt = min(dt, T_end - t)
        xn, ok, k, why = newton(model, x, dtt, x, tol=tol, kmax=kmax, dsmax=dsmax, solver=solver, stats=st)
        st.total_its += k
        if ok:
            told = t
            t = t + dtt
            while oi < len(out_times) and out_times[oi] <= t + 1e-12:
                w = (out_times[oi] - told) / dtt
                outs[out_times[oi]] = (1 - w) * x[N:] + w * xn[N:]
                oi += 1
            x = xn
            st.t.append(t); st.dt.append(dtt); st.its.append(k)
            st.wasted.append(0); st.cuts.append(0); st.subs.append(0)
            dt = dt_max
        else:
            st.total_wasted += k
            st.total_cuts += 1
            if st.t:
                st.wasted[-1] += k; st.cuts[-1] += 1
            else:
                st.t.append(t); st.dt.append(0.0); st.its.append(0)
                st.wasted.append(k); st.cuts.append(1); st.subs.append(0)
            dt = dtt / 2
            if dt < dt_min:
                st.failed = True
                st.stop = "dt_min"
                break
        if max_wall is not None and time.perf_counter() - t0 > max_wall:
            st.failed = True
            st.stop = "wall"
            break
        if verbose:
            print(f"t={t:.4g} dt={dtt:.3g} ok={ok} k={k}", flush=True)
    st.wall = time.perf_counter() - t0
    st.t_reached = t
    if not st.failed:  # round-off in the accumulated time must not drop the final output
        while oi < len(out_times) and out_times[oi] <= T_end * (1 + 1e-9):
            outs[out_times[oi]] = x[N:].copy()
            oi += 1
    return x, outs, st


# ---------------------------------------------------------------------------
def pressure_solve(model, p_old, p_init, S, dt, tol=1e-8, maxit=20, st=None, solver=None):
    """Implicit FV pressure (volume balance, WA total velocity) at frozen saturation S.
    solver: linsolve.Pardiso / linsolve.SuperLU for the N x N systems (None: plain scipy splu)."""
    g = model.g
    fl = model.fl
    N = model.N
    cols = np.column_stack([g.m, g.n]).ravel()
    rm = np.repeat(g.m, 2)
    rn = np.repeat(g.n, 2)
    ceff = model.vphi * (S * fl.c[0] + (1 - S) * fl.c[1])
    p = p_init.copy()
    for k in range(maxit):
        pm = D.seed(p[g.m], 0, 2)
        pn = D.seed(p[g.n], 1, 2)
        Sm = D.const(S[g.m], 2)
        Sn = D.const(S[g.n], 2)
        fc = Faces.__new__(Faces)
        fc.k = 2; fc.T = g.T; fc.dz = g.dz; fc.fl = fl; fc.cwa = model.cwa
        fc.Sm, fc.Sn = Sm, Sn
        r0m, r0n = fl.rho(pm, 0), fl.rho(pn, 0)
        r1m, r1n = fl.rho(pm, 1), fl.rho(pn, 1)
        fc.rb0 = (r0m + r0n) * 0.5; fc.rb1 = (r1m + r1n) * 0.5
        gdz = fl.g * g.dz
        fc.dphi0 = pm - pn + fc.rb0 * gdz
        fc.dphi1 = pm - pn + fc.rb1 * gdz
        fc.l0m, fc.l0n = fl.lam(Sm, 0), fl.lam(Sn, 0)
        fc.l1m, fc.l1n = fl.lam(Sm, 1), fl.lam(Sn, 1)
        qt = fc.qt_wa()[0]
        R = ceff * (p - p_old) / dt + np.bincount(g.m, qt.v, N) - np.bincount(g.n, qt.v, N)
        dd = qt.d.ravel()
        J = sp.csc_matrix((np.concatenate([dd, -dd, ceff / dt]),
                           (np.concatenate([rm, rn, np.arange(N)]),
                            np.concatenate([cols, cols, np.arange(N)]))), shape=(N, N))
        if solver is None:
            dp = spla.splu(J).solve(-R)
        else:
            dp, ff, fs = solver.solve(J, -R)
            if st is not None:
                st.f_fact += ff
                st.f_sub += fs
        p += dp
        if st is not None:
            st.lin_solves_p += 1
        if np.linalg.norm(dp) / np.sqrt(N) < tol:
            break
    return p, k + 1
