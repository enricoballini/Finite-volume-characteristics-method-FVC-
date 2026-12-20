"""FVC: finite volumes for the pressure and the total velocity, characteristics for the saturation.

This module is the reference implementation of the method of the paper.  One time step takes the
state (p^n, S^n) to (p^{n+1}, S^{n+1}) in three stages:

1. Prediction.  One Newton iteration of the fully implicit finite-volume system (backward Euler,
   hybrid upwinding in the subdomains, characteristic flux at the interfaces) gives a predicted
   saturation S*.  The iteration is not repeated: S* is only the state at which the end-of-step
   total velocity is evaluated.
2. Pressure.  The finite-volume pressure equation (total volume balance with the weighted-average
   total velocity) is solved at the frozen saturation S*.  It gives p^{n+1} and a total velocity
   q^{n+1} that conserves volume.
3. Transport.  The saturation S^n is transported over the step at the frozen velocity q^{n+1}
   along its characteristics: exact Riemann (Godunov) flux of F(s) = f(s) q + h(s) G on the
   faces, exact Riemann solution of the two-flux problem at the interfaces, explicit local time
   steps (each cell advances with dt / 2^k from its own CFL limit).

No Newton iteration is carried to convergence and no time step is cut.

Connections m -> n are stored in the grid (mesh.DFMGrid).  An interface connection (matrix cell
m, fracture cell n; or fracture cell m, intersection cell n) is the series of two halves, the half
cell of the higher-dimensional side and the half aperture; their transmissibilities and vertical
offsets are in ``grid.info["half"]``.
"""
import os
import time

import numpy as np

from . import dual as D
from .fluxes import Faces, face_fluxes, godunov_values
from .sim import Model, Scheme, Stats, newton, pressure_solve

# The loop of the transport stage runs in compiled code (lts.py, Numba) when numba is installed:
# same result to the last bit, much faster with many local time steps.  HU_NUMBA=0, or a Python
# without numba, runs the numpy loop of ``transport``.
_lts = None
if os.environ.get("HU_NUMBA", "1") != "0":
    try:
        from . import lts as _lts
    except ImportError:
        _lts = None


# ------------------------------------------------------------------------- interface flux
def h_of(s, fl):
    """Buoyancy fractional flow h = lam_0 lam_1 / (lam_0 + lam_1), quadratic relative permeabilities."""
    l0 = s * s / fl.mu[0]
    l1 = (1.0 - s) ** 2 / fl.mu[1]
    return l0 * l1 / (l0 + l1)


def interface_buoyancy_flux(Sm, Sn, Ga, Gb, fl):
    """Buoyancy flux of phase 0 from m to n across an interface (values only).

    Ga, Gb are the buoyancy conductances of the two halves, so the flux functions of the two
    sides are Ga h(s) and Gb h(s).  h has a single maximum at s_h, hence the exact Riemann
    solution of this two-flux problem is the supply-demand formula: the upper cell can deliver
    at most |G_up| h(min(S_up, s_h)), the lower cell can accept at most |G_down| h(max(S_down, s_h)).
    """
    sh = fl.s_h
    down = (Ga + Gb) >= 0  # m is the upper cell: the heavy phase moves from m to n
    Fp = np.minimum(np.abs(Ga) * h_of(np.minimum(Sm, sh), fl), np.abs(Gb) * h_of(np.maximum(Sn, sh), fl))
    Fn = np.minimum(np.abs(Gb) * h_of(np.minimum(Sn, sh), fl), np.abs(Ga) * h_of(np.maximum(Sm, sh), fl))
    return np.where(down, Fp, -Fn)


def barrier_mask(grid):
    """Interfaces across a barrier: the lower-dimensional side is less permeable across than the
    higher-dimensional cell is, k_perp < K (mesh.build_dfm).  Only there do the two halves of the
    connection differ in a way that one flux function cannot represent (the half aperture limits
    the buoyant exchange).  Across a conductive fracture the half cell limits the exchange, the
    series connection has its capacity, and one flux function is used, as on a face.
    Grids without this information (legacy): every interface counts as a barrier."""
    b = grid.info["half"].get("barrier")
    return np.ones(grid.nf, bool) if b is None else b


class FVCModel(Model):
    """Fully implicit finite-volume system of the prediction stage.

    Faces: hybrid upwinding with the weighted-average (WA) total velocity, with the total flux
    equal to the sum of the phase fluxes.  Interfaces: viscous part f(S_up) q_T, buoyancy part
    from the exact Riemann solution of the two halves (interface_buoyancy_flux, here with dual
    numbers for the Jacobian)."""

    def __init__(self, grid, fluid, two_flux=True):
        """two_flux=False (ablation only): the interfaces are treated as faces, with the Godunov
        flux of the single flux function of the series connection."""
        super().__init__(grid, fluid, Scheme("HU", "IFX" if two_flux else "GOD"))
        is_if = grid.ctype >= 2
        self.two_flux = two_flux
        self.groups = [(np.where(~is_if)[0], "HU"), (np.where(is_if)[0], "IFX" if two_flux else "GOD")]
        self._half = dict(grid.info["half"])
        self._barrier = barrier_mask(grid)

    def fluxes(self, x):
        g, fl = self.g, self.fl
        nf = g.nf
        Q0v = np.empty(nf); Q1v = np.empty(nf); QTv = np.empty(nf)
        Q0d = np.empty((nf, 4)); Q1d = np.empty((nf, 4)); QTd = np.empty((nf, 4))
        for idx, sch in self.groups:
            if idx.size == 0:
                continue
            fc = Faces(x, self.N, g.m[idx], g.n[idx], g.T[idx], g.dz[idx], fl, self.cwa[idx])
            if sch != "IFX":
                Q0, Q1, QT = face_fluxes(sch, fc)
            else:
                qt = fc.qt_wa()[0]
                upq = qt.v >= 0
                l0v = D.where(upq, fc.l0m, fc.l0n)
                l1v = D.where(upq, fc.l1m, fc.l1n)
                visc = l0v / (l0v + l1v) * qt
                drg = (fc.rb0 - fc.rb1) * fl.g
                t1, z1 = self._half["t1"][idx], self._half["dz1"][idx]
                t2, z2 = self._half["t2"][idx], self._half["dz2"][idx]
                use = np.isfinite(t1) & np.isfinite(t2) & (t1 * z1 * t2 * z2 > 0) & self._barrier[idx]
                Ga = drg * np.where(use, t1 * z1, g.T[idx] * g.dz[idx])
                Gb = drg * np.where(use, t2 * z2, g.T[idx] * g.dz[idx])

                def H(s):
                    l0 = fl.lam(s, 0)
                    l1 = fl.lam(s, 1)
                    return l0 * l1 / (l0 + l1)

                a, b, sh = fc.Sm, fc.Sn, fl.s_h
                down = (Ga.v + Gb.v) >= 0
                Fp = D.minimum(D.absd(Ga) * H(D.minimum(a, sh)), D.absd(Gb) * H(D.maximum(b, sh)))
                Fn = D.minimum(D.absd(Gb) * H(D.minimum(b, sh)), D.absd(Ga) * H(D.maximum(a, sh)))
                F0 = visc + D.where(down, Fp, -Fn)
                Q0 = fc.rb0 * F0
                Q1 = fc.rb1 * (qt - F0)
                QT = Q0 + Q1
            Q0v[idx], Q1v[idx], QTv[idx] = Q0.v, Q1.v, QT.v
            Q0d[idx], Q1d[idx], QTd[idx] = Q0.d, Q1.d, QT.d
        return (Q0v, Q0d), (Q1v, Q1d), (QTv, QTd)


# ------------------------------------------------------------------------- frozen velocity
def frozen_fluxes(model, x):
    """Data of the transport stage at the state x = (p, S): total velocity q and buoyancy
    conductance G of every connection, conductances Ga, Gb of the two halves, and the mask
    ``two`` of the interfaces that use two flux functions."""
    g, fl = model.g, model.fl
    N = model.N
    q, G = model.frozen_velocity(x)
    p = x[:N]
    r0, r1 = fl.rho(p, 0), fl.rho(p, 1)
    drho = 0.5 * (r0[g.m] + r0[g.n]) - 0.5 * (r1[g.m] + r1[g.n])
    hf = g.info["half"]
    G1 = drho * fl.g * hf["t1"] * hf["dz1"]
    G2 = drho * fl.g * hf["t2"] * hf["dz2"]
    with np.errstate(invalid="ignore"):
        two = np.isfinite(G1) & np.isfinite(G2) & (G1 * G2 > 0) & (G1 != G2) & barrier_mask(g)
    if not model.two_flux:
        two = np.zeros(g.nf, bool)
    Ga = np.where(two, G1, G)
    Gb = np.where(two, G2, G)
    return q, G, Ga, Gb, two


# ------------------------------------------------------------------------- transport stage
def transport(model, S, q, G, Ga, Gb, two, dt, cfl=0.9, kmax=30):
    """Explicit transport of S over dt at frozen total velocity, with conservative local time
    stepping.

    Faces use the Godunov flux of F(s) = f(s) q + h(s) G, i.e. the exact Riemann solution along
    the characteristics.  Interfaces with two halves (``two``) use f(S_up) q plus the exact
    buoyancy exchange of the two halves.  Cell c advances with dt / 2^k_c, k_c from its own CFL
    limit; a connection is evaluated with the step of its finer cell and its time-integrated flux
    is accumulated in both cells, so the scheme is conservative.
    Returns S and the work in units of one flux evaluation on all connections.
    With numba the loop over the sub-steps runs in lts.run; the numpy loop below is the reference
    and gives the same result to the last bit."""
    g, fl = model.g, model.fl
    N = model.N
    aq = np.abs(q) * fl.fp_max
    rate = np.bincount(g.m, aq + np.abs(np.where(two, Ga, G)) * fl.hp_max, N) \
        + np.bincount(g.n, aq + np.abs(np.where(two, Gb, G)) * fl.hp_max, N)
    tau = cfl * model.vphi / np.maximum(rate, 1e-300)
    kc = np.clip(np.ceil(np.log2(np.maximum(dt / tau, 1.0))), 0, kmax).astype(int)
    kf = np.maximum(kc[g.m], kc[g.n])
    K = int(kc.max())
    if _lts is not None:
        S, n_eval = _lts.run(model, S, q, G, Ga, Gb, two, dt, kc, kf, K)
        return S, n_eval / max(g.nf, 1)
    S = S.copy()
    acc = np.zeros(N)
    face_lv = [(np.where((kf == k) & ~two)[0], np.where((kf == k) & two)[0]) for k in range(K + 1)]
    cell_lv = [np.where(kc == k)[0] for k in range(K + 1)]
    n_eval = 0
    for i in range(2 ** K):
        for k in range(K + 1):
            if i % 2 ** (K - k):
                continue
            f, fi = face_lv[k]
            if f.size:
                F = godunov_values(S[g.m[f]], S[g.n[f]], q[f], G[f], fl) * (dt / 2 ** k)
                acc += np.bincount(g.m[f], F, N) - np.bincount(g.n[f], F, N)
                n_eval += f.size
            if fi.size:
                Sm, Sn = S[g.m[fi]], S[g.n[fi]]
                su = np.where(q[fi] >= 0, Sm, Sn)
                l0 = su * su / fl.mu[0]
                l1 = (1.0 - su) ** 2 / fl.mu[1]
                F = (l0 / (l0 + l1) * q[fi] + interface_buoyancy_flux(Sm, Sn, Ga[fi], Gb[fi], fl)) * (dt / 2 ** k)
                acc += np.bincount(g.m[fi], F, N) - np.bincount(g.n[fi], F, N)
                n_eval += fi.size
        for k in range(K + 1):
            if (i + 1) % 2 ** (K - k) == 0 and cell_lv[k].size:
                c = cell_lv[k]
                S[c] -= acc[c] / model.vphi[c]
                acc[c] = 0.0
                S[c] = np.clip(S[c], 0.0, 1.0)
    return S, n_eval / max(g.nf, 1)


# ------------------------------------------------------------------------- time loop
def step(model, x, dt, st, cfl=0.9, solver=None, psolver=None, predict=True, tol=1e-6):
    """One FVC step from x = (p^n, S^n).  Returns (x^{n+1}, ok, sweeps).
    tol: tolerance of Newton's method for the pressure system (the same stopping criterion and
    the same value as for the fully implicit schemes).
    predict=False (ablation only): no prediction, the velocity is evaluated at S^n."""
    N = model.N
    # 1. prediction: one Newton iteration of the fully implicit FV system
    if predict:
        xs, ok, k, why = newton(model, x, dt, x, kmax=1, stats=st, solver=solver)
        st.total_its += k
        if not (ok or why == "maxit"):
            return x, False, 0.0
    else:
        xs = x
    # 2. pressure at the predicted saturation: volume-conserving total velocity
    p, _ = pressure_solve(model, x[:N], xs[:N], xs[N:], dt, tol=tol, st=st, solver=psolver)
    if not np.all(np.isfinite(p)):
        return x, False, 0.0
    xs = np.concatenate([p, xs[N:]])
    # 3. transport of S^n at the frozen velocity
    q, G, Ga, Gb, two = frozen_fluxes(model, xs)
    S, sweeps = transport(model, x[N:], q, G, Ga, Gb, two, dt, cfl=cfl)
    return np.concatenate([p, S]), True, sweeps


def simulate(grid, fluid, x0, T_end, dt, out_times=(), cfl=0.9, solver=None, psolver=None,
             dt_min=1e-12, max_wall=None, verbose=False, predict=True, two_flux=True, tol=1e-6):
    """Advance x0 = (p, S) to T_end with the fixed step dt.

    solver, psolver: linear solvers of the coupled (2N) and pressure (N) systems
    (linsolve.Pardiso / linsolve.SuperLU; None: scipy's SuperLU).
    Returns the final state, the saturations at ``out_times`` (linear interpolation in time), the
    statistics (sim.Stats: its = coupled solves, lin_solves_p = pressure solves, subs = sweeps)
    and the model.  If a linear solve fails the step is halved; this never happened in our runs.
    tol: tolerance of Newton's method for the pressure system.
    predict, two_flux: switches of the ablation study (velocity at S^n; interfaces as faces)."""
    model = FVCModel(grid, fluid, two_flux=two_flux)
    N = model.N
    st = Stats()
    if solver is not None:
        st.lin_solver = solver.name
    x = x0.copy()
    t = 0.0
    dtc = dt
    outs, out_times = {}, sorted(out_times)
    oi = 0
    while oi < len(out_times) and out_times[oi] <= 0:
        outs[out_times[oi]] = x[N:].copy(); oi += 1
    t0 = time.perf_counter()
    while t < T_end - 1e-12 * T_end:
        dtt = min(dtc, T_end - t)
        xn, ok, sweeps = step(model, x, dtt, st, cfl=cfl, solver=solver, psolver=psolver, predict=predict,
                              tol=tol)
        if ok:
            told = t
            t += dtt
            while oi < len(out_times) and out_times[oi] <= t + 1e-12:
                w = (out_times[oi] - told) / (t - told)
                outs[out_times[oi]] = (1 - w) * x[N:] + w * xn[N:]
                oi += 1
            x = xn
            st.t.append(t); st.dt.append(dtt); st.its.append(int(predict))
            st.wasted.append(0); st.cuts.append(0); st.subs.append(sweeps)
            dtc = dt
        else:
            st.total_wasted += 1
            st.total_cuts += 1
            if st.t:
                st.wasted[-1] += 1; st.cuts[-1] += 1
            dtc = dtt / 2
            if dtc < dt_min:
                st.failed = True; st.stop = "dt_min"
                break
        if max_wall is not None and time.perf_counter() - t0 > max_wall:
            st.failed = True; st.stop = "wall"
            break
        if verbose:
            print(f"t={t:.5g} dt={dtt:.3g} ok={ok} sweeps={sweeps:.1f}", flush=True)
    st.wall = time.perf_counter() - t0
    st.t_reached = t
    if not st.failed:
        while oi < len(out_times) and out_times[oi] <= T_end * (1 + 1e-9):
            outs[out_times[oi]] = x[N:].copy(); oi += 1
    return x, outs, st, model
