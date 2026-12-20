"""Two-point numerical fluxes for immiscible two-phase flow with gravity.

All functions act on vectors of connections (m -> n).  Inputs are dual numbers in
(p_m, p_n, S_m, S_n); outputs are the phase mass fluxes Q0, Q1 and the flux QT
entering the total-mass (pressure) equation.

Schemes
-------
PPU   phase-potential upwinding (standard).
HU24  hybrid upwinding as in Ballini et al. (2024): total-mass equation with the weighted-average
      (WA) fluxes (decoupled), phase-0 balance with HU (viscous part upwinded with the WA total
      velocity, buoyancy part with fixed density ordering).
HU    consistent (smooth) hybrid upwinding (Bosma et al. 2022): HU phase fluxes with the WA total
      velocity, F1 = qT - F0, total-mass equation = sum of the phases.  Faces of the prediction of FVC.
GOD   consistent, Godunov (exact Riemann solution along characteristics): the scheme of the reference
      solutions, and the flux of the transport stage of FVC (godunov_values).

Every operation on a dual number is counted (dual.FLOPS): the operation counts of the paper, and the
unit costs stored with the results, are those of the evaluations below.  Two of them are not needed
by the formulation, the phase-1 flux Q1 (the residual uses the total and the phase-0 mass) and the
flux F(s*) at the sonic point of the Godunov flux, and are kept because the operation counts of the paper include them.
"""
import numpy as np

from . import dual as D


class Fluid:
    def __init__(self, rho=(1.0, 0.5), c=(1e-4, 1e-4), mu=(1.0, 1.0), g=1.0, p_ref=0.0):
        self.rho0 = tuple(float(r) for r in rho)
        self.c = tuple(float(x) for x in c)
        self.mu = tuple(float(x) for x in mu)
        self.g = float(g)
        self.p_ref = float(p_ref)
        s = np.linspace(0.0, 1.0, 20001)
        fp, hp = self._fp_hp(s)
        self.fp_max = float(np.max(np.abs(fp)))
        self.hp_max = float(np.max(np.abs(hp)))
        self.equal_mu = abs(self.mu[0] - self.mu[1]) < 1e-14
        # sonic point of the buoyancy flux h(s) = lam0 lam1 / lamT, a material constant
        # (h' = 0 where (1-s)^3 / mu_1 = s^3 / mu_0)
        self.s_h = 0.5 if self.equal_mu else 1.0 / (1.0 + (self.mu[1] / self.mu[0]) ** (1.0 / 3.0))

    # ----------------------------------------------------------- constitutive
    def rho(self, p, l):
        if isinstance(p, D.Dual):
            return D.exp((p - self.p_ref) * self.c[l]) * self.rho0[l]
        return self.rho0[l] * np.exp(self.c[l] * (p - self.p_ref))

    def lam(self, S, l):
        if l == 0:
            return S * S * (1.0 / self.mu[0])
        return (1.0 - S) * (1.0 - S) * (1.0 / self.mu[1])

    def _fp_hp(self, s):
        l0 = s * s / self.mu[0]
        l1 = (1 - s) ** 2 / self.mu[1]
        d0 = 2 * s / self.mu[0]
        d1 = -2 * (1 - s) / self.mu[1]
        lt = l0 + l1
        fp = (d0 * l1 - l0 * d1) / lt ** 2
        hp = (d0 * l1 ** 2 + l0 ** 2 * d1) / lt ** 2
        return fp, hp

    def crit_point(self, q, G, mask):
        """Sonic point s* in (0,1) where dF/ds = 0 (values only).

        The derivatives of the Godunov flux w.r.t. s* vanish identically (F'(s*) = 0), so
        s* never needs to be differentiated."""
        s = np.full(q.shape, 0.5)
        if not np.any(mask):
            return s
        qm, Gm = q[mask], G[mask]
        if self.equal_mu:
            r = qm * self.mu[0] / Gm  # F = f q + (G / mu) h_1 for equal viscosities; |r| < 1 on transonic faces
            disc = np.sqrt(4 * r * r + 1)
            u = np.cbrt(-2 * r + disc) + np.cbrt(-2 * r - disc)
            s[mask] = 0.5 * (1 - u)
        else:
            # F' = f' (q + G R), R(s) = (1-s)^3 / mu_1 - s^3 / mu_0 (quadratic relative
            # permeabilities): the sonic point is the real root of a cubic.  With c = mu_0 /
            # (mu_0 + mu_1) and s = c + t:  t^3 + 3 c (1 - c) t + Q = 0  (Cardano).
            c = self.mu[0] / (self.mu[0] + self.mu[1])
            mbar = self.mu[0] * self.mu[1] / (self.mu[0] + self.mu[1])
            Q = -c * (1 - c) * (1 - 2 * c) - mbar * qm / Gm
            disc = np.sqrt(0.25 * Q * Q + (c * (1 - c)) ** 3)
            s[mask] = np.clip(c + np.cbrt(-0.5 * Q + disc) + np.cbrt(-0.5 * Q - disc), 0.0, 1.0)
        return s


# ---------------------------------------------------------------------------
class Faces:
    """Common face quantities for a set of connections."""

    def __init__(self, x, N, m, n, T, dz, fl, cwa):
        k = 4
        pm = D.seed(x[m], 0, k)
        pn = D.seed(x[n], 1, k)
        Sm = D.seed(x[N + m], 2, k)
        Sn = D.seed(x[N + n], 3, k)
        self.k = k
        self.T, self.dz, self.fl, self.cwa = T, dz, fl, cwa
        self.Sm, self.Sn = Sm, Sn
        self.r0m, self.r0n = fl.rho(pm, 0), fl.rho(pn, 0)
        self.r1m, self.r1n = fl.rho(pm, 1), fl.rho(pn, 1)
        self.rb0 = (self.r0m + self.r0n) * 0.5
        self.rb1 = (self.r1m + self.r1n) * 0.5
        gdz = fl.g * dz
        dp = pm - pn
        self.dphi0 = dp + self.rb0 * gdz
        self.dphi1 = dp + self.rb1 * gdz
        self.l0m, self.l0n = fl.lam(Sm, 0), fl.lam(Sn, 0)
        self.l1m, self.l1n = fl.lam(Sm, 1), fl.lam(Sn, 1)
        self.G = (self.rb0 - self.rb1) * (T * gdz)

    # ------------------------------------------------------------ velocities
    def qt_wa(self):
        b0 = D.arctan(self.dphi0 * self.cwa) * (1.0 / np.pi) + 0.5
        b1 = D.arctan(self.dphi1 * self.cwa) * (1.0 / np.pi) + 0.5
        lw0 = b0 * self.l0m + (1.0 - b0) * self.l0n
        lw1 = b1 * self.l1m + (1.0 - b1) * self.l1n
        q0 = lw0 * self.dphi0 * self.T
        q1 = lw1 * self.dphi1 * self.T
        return q0 + q1, q0, q1

    def ppu_phase(self):
        up0 = self.dphi0.v >= 0
        up1 = self.dphi1.v >= 0
        F0 = D.where(up0, self.l0m, self.l0n) * self.dphi0 * self.T
        F1 = D.where(up1, self.l1m, self.l1n) * self.dphi1 * self.T
        Q0 = D.where(up0, self.r0m, self.r0n) * F0
        Q1 = D.where(up1, self.r1m, self.r1n) * F1
        return Q0, Q1

    # ------------------------------------------------------------- transport
    def hu_F0(self, qt):
        upq = qt.v >= 0
        l0v = D.where(upq, self.l0m, self.l0n)
        l1v = D.where(upq, self.l1m, self.l1n)
        fV = l0v / (l0v + l1v)
        mup = self.dz > 0  # m is the upper cell
        l0g = D.where(mup, self.l0m, self.l0n)  # heavy phase: from above
        l1g = D.where(mup, self.l1n, self.l1m)  # light phase: from below
        hG = l0g * l1g / (l0g + l1g + 1e-300)
        return fV * qt + hG * self.G

    def F(self, s, q):
        fl = self.fl
        l0 = fl.lam(s, 0)
        l1 = fl.lam(s, 1)
        lt = l0 + l1
        return q * (l0 / lt) + self.G * (l0 * l1 / lt)

    def godunov_F0(self, qt):
        """Godunov flux of F(s) = qt f(s) + G h(s): the exact Riemann solution along the characteristics."""
        fl = self.fl
        Sm, Sn, G = self.Sm, self.Sn, self.G
        psi0 = qt.v + G.v / fl.mu[1]
        psi1 = qt.v - G.v / fl.mu[0]
        inc = (psi0 >= 0) & (psi1 >= 0)
        dec = (psi0 <= 0) & (psi1 <= 0) & ~inc
        trans = ~(inc | dec)
        is_max = trans & (psi0 > 0)
        sstar = fl.crit_point(qt.v, G.v, trans)
        ss = D.const(sstar, self.k)
        Fa = self.F(Sm, qt)
        Fb = self.F(Sn, qt)
        self.F(ss, qt)   # F(s*) is not needed by the Godunov flux; evaluated (and counted) as in the unit costs
        ge = Sm.v >= Sn.v
        med = D.where(sstar < Sn.v, Sn, D.where(sstar > Sm.v, Sm, ss))   # clip(s*, b, a)
        Fmax = D.where(ge, self.F(med, qt), D.minimum(Fa, Fb))
        le = Sm.v <= Sn.v
        med2 = D.where(sstar < Sm.v, Sm, D.where(sstar > Sn.v, Sn, ss))  # clip(s*, a, b)
        Fmin = D.where(le, self.F(med2, qt), D.maximum(Fa, Fb))
        return D.where(inc, Fa, D.where(dec, Fb, D.where(is_max, Fmax, Fmin)))


def face_fluxes(scheme, fc):
    """Return the phase mass fluxes Q0, Q1 and the total mass flux QT (duals) of the given scheme."""
    if scheme == "PPU":
        Q0, Q1 = fc.ppu_phase()
        return Q0, Q1, Q0 + Q1
    if scheme == "HU24":
        qt, q0w, q1w = fc.qt_wa()
        F0 = fc.hu_F0(qt)
        Q0 = fc.rb0 * F0
        QT = fc.rb0 * q0w + fc.rb1 * q1w
        return Q0, QT - Q0, QT
    qt = fc.qt_wa()[0]
    if scheme == "HU":
        F0 = fc.hu_F0(qt)
    elif scheme == "GOD":
        F0 = fc.godunov_F0(qt)
    else:
        raise ValueError(scheme)
    Q0 = fc.rb0 * F0
    Q1 = fc.rb1 * (qt - F0)
    return Q0, Q1, Q0 + Q1


# ---------------------------------------------------------------------------
def godunov_values(Sm, Sn, q, G, fl):
    """Values-only volumetric phase-0 flux of the Godunov scheme (explicit transport)."""
    fc = Faces.__new__(Faces)
    fc.k = 0
    fc.fl = fl
    fc.Sm = D.Dual(Sm, np.zeros((Sm.size, 0)))
    fc.Sn = D.Dual(Sn, np.zeros((Sn.size, 0)))
    fc.G = D.Dual(G, np.zeros((G.size, 0)))
    qd = D.Dual(q, np.zeros((q.size, 0)))
    return fc.godunov_F0(qd).v
