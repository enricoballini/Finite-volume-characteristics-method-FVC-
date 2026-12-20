"""Compiled loop of the FVC transport stage (Numba).

``fvc.transport`` computes the levels of the local time stepping (k_c of every cell, k_f of every
connection) and hands the loop over the 2^K fine sub-steps to ``run``.  The kernel is the numpy
loop of ``fvc.transport`` written out connection by connection: the same levels, the same order of
the connections and of the sums (the accumulations reproduce ``np.bincount``), the same
floating-point operations in the same order as ``fluxes.Faces.godunov_F0`` (Godunov flux, with the
division by the total mobility done as a product with its reciprocal, as in ``dual.Dual``) and as
``fvc.interface_buoyancy_flux``.  The result is therefore the same to the last bit; it was checked
on whole runs of Cases 1b (also with mu_1 = 0.1 and 10), 2a and 3.

The sonic points depend only on the frozen (q, G), so they are computed once per call with the
numpy function ``fluxes.Fluid.crit_point`` and passed to the kernel: numpy's cube root (SIMD) and
the one of the C library differ in the last bit.

Why it matters: with large time steps the finest level can need thousands of sub-steps (2^12 to
2^14 on the 3D grids) that touch a handful of connections each; in numpy each sub-step costs a
fixed overhead of the order of a millisecond, here a few microseconds.  The compiled code is
cached in ``__pycache__``.  ``HU_NUMBA=0`` (or a Python without numba) selects the numpy loop.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _F(s, q, G, imu0, imu1):
    # fluxes.Faces.F evaluated with dual numbers
    l0 = (s * s) * imu0
    l1 = ((1.0 - s) * (1.0 - s)) * imu1
    lt = l0 + l1
    inv = 1.0 / lt
    return q * (l0 * inv) + G * ((l0 * l1) * inv)


@njit(cache=True)
def _godunov(a, b, q, G, ss, mu0, mu1, imu0, imu1):
    # fluxes.Faces.godunov_F0, values only; ss = sonic point of the connection
    psi0 = q + G / mu1
    psi1 = q - G / mu0
    if (psi0 >= 0) and (psi1 >= 0):       # F increasing: upwind from m
        return _F(a, q, G, imu0, imu1)
    if (psi0 <= 0) and (psi1 <= 0):       # F decreasing: upwind from n
        return _F(b, q, G, imu0, imu1)
    Fa = _F(a, q, G, imu0, imu1)
    Fb = _F(b, q, G, imu0, imu1)
    if psi0 > 0:                          # F has a maximum at ss
        if a >= b:
            med = b if ss < b else (a if ss > a else ss)
            return _F(med, q, G, imu0, imu1)
        return Fa if Fa <= Fb else Fb
    if a <= b:                            # F has a minimum at ss
        med = a if ss < a else (b if ss > b else ss)
        return _F(med, q, G, imu0, imu1)
    return Fa if Fa >= Fb else Fb


@njit(cache=True)
def _h(s, mu0, mu1):
    # fvc.h_of
    l0 = s * s / mu0
    l1 = (1.0 - s) * (1.0 - s) / mu1
    return l0 * l1 / (l0 + l1)


@njit(cache=True)
def _iface(a, b, q, Ga, Gb, mu0, mu1, sh):
    # interface with two halves: f(S_up) q + fvc.interface_buoyancy_flux
    su = a if q >= 0 else b
    l0 = su * su / mu0
    l1 = (1.0 - su) * (1.0 - su) / mu1
    visc = l0 / (l0 + l1) * q
    if (Ga + Gb) >= 0:
        x1 = abs(Ga) * _h(min(a, sh), mu0, mu1)
        x2 = abs(Gb) * _h(max(b, sh), mu0, mu1)
        buoy = x1 if x1 <= x2 else x2
    else:
        x1 = abs(Gb) * _h(min(b, sh), mu0, mu1)
        x2 = abs(Ga) * _h(max(a, sh), mu0, mu1)
        buoy = -(x1 if x1 <= x2 else x2)
    return visc + buoy


@njit(cache=True)
def _loop(S, m, n, q, G, Ga, Gb, sstar, vphi, dt, K, fptr, flist, iptr, ilist, cptr, clist, mu0, mu1, sh):
    """The loop of fvc.transport; S is updated in place, returns the number of flux evaluations."""
    N = S.size
    imu0 = 1.0 / mu0
    imu1 = 1.0 / mu1
    acc = np.zeros(N)
    sm = np.zeros(N)
    sn = np.zeros(N)
    mark = np.zeros(N, np.bool_)
    touched = np.empty(N, np.int64)
    n_eval = 0
    for i in range(1 << K):
        for k in range(K + 1):
            if i % (1 << (K - k)) != 0:
                continue
            w = dt / (1 << k)
            for kind in range(2):   # the Godunov connections of level k, then its two-flux interfaces
                if kind == 0:
                    j0, j1, lst = fptr[k], fptr[k + 1], flist
                else:
                    j0, j1, lst = iptr[k], iptr[k + 1], ilist
                if j1 == j0:
                    continue
                nt = 0
                for j in range(j0, j1):
                    e = lst[j]
                    a = S[m[e]]
                    b = S[n[e]]
                    if kind == 0:
                        F = _godunov(a, b, q[e], G[e], sstar[e], mu0, mu1, imu0, imu1) * w
                    else:
                        F = _iface(a, b, q[e], Ga[e], Gb[e], mu0, mu1, sh) * w
                    # acc += bincount(m, F) - bincount(n, F): the two sums in the order of the connections
                    sm[m[e]] += F
                    sn[n[e]] += F
                    for c in (m[e], n[e]):
                        if not mark[c]:
                            mark[c] = True
                            touched[nt] = c
                            nt += 1
                n_eval += j1 - j0
                for t in range(nt):
                    c = touched[t]
                    acc[c] += sm[c] - sn[c]
                    sm[c] = 0.0
                    sn[c] = 0.0
                    mark[c] = False
        for k in range(K + 1):
            if (i + 1) % (1 << (K - k)) == 0:
                for t in range(cptr[k], cptr[k + 1]):
                    c = clist[t]
                    S[c] -= acc[c] / vphi[c]
                    acc[c] = 0.0
                    S[c] = min(max(S[c], 0.0), 1.0)
    return n_eval


def _by_level(level, K, sel):
    """Indices where ``sel`` holds, grouped by level (increasing index inside a level, as
    np.where), and the offsets of the groups."""
    idx = np.flatnonzero(sel)
    lst = idx[np.argsort(level[idx], kind="stable")].astype(np.int64)
    ptr = np.zeros(K + 2, np.int64)
    ptr[1:] = np.cumsum(np.bincount(level[idx], minlength=K + 1)[:K + 1])
    return ptr, lst


def run(model, S, q, G, Ga, Gb, two, dt, kc, kf, K):
    """Transport of S over dt with the levels kc (cells), kf (connections) and K = max kc, as
    computed by fvc.transport.  Returns the new S and the number of flux evaluations."""
    g, fl = model.g, model.fl
    mu0, mu1 = fl.mu
    fptr, flist = _by_level(kf, K, ~two)
    iptr, ilist = _by_level(kf, K, two)
    cptr, clist = _by_level(kc, K, np.ones(model.N, bool))
    psi0 = q + G / mu1
    psi1 = q - G / mu0
    inc = (psi0 >= 0) & (psi1 >= 0)
    dec = (psi0 <= 0) & (psi1 <= 0) & ~inc
    with np.errstate(divide="ignore", invalid="ignore"):
        sstar = fl.crit_point(q, G, ~(inc | dec) & ~two)
    S = np.array(S, dtype=float)
    n_eval = _loop(S, g.m.astype(np.int64), g.n.astype(np.int64), q, G, Ga, Gb, sstar, model.vphi,
                   float(dt), int(K), fptr, flist, iptr, ilist, cptr, clist, float(mu0), float(mu1),
                   float(fl.s_h))
    return S, n_eval
