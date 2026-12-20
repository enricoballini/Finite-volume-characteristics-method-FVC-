"""Exact solutions of gravity segregation in a closed vertical column without total flow.

In a column of height 1 with q_T = 0 the saturation S of the heavy phase obeys the scalar
conservation law

    phi dS/dt + d/dz( -Gamma h(S) ) = 0,      Gamma = K (rho_0 - rho_1) g,

z upwards, h = lam_0 lam_1 / (lam_0 + lam_1).  The heavy phase is initially above z0.  Two
problems have an entropy solution in closed form (incompressible phases):

``Column``         homogeneous column.  Until the fronts reach the walls the solution is the
                   Riemann fan of the states 0 (below) and 1 (above): a shock 0 -> s_1 that
                   moves down, a rarefaction s_1 -> s_2 through the sonic point s_h, a shock
                   s_2 -> 1 that moves up; s_1 and s_2 are the points where the concave hull of h
                   leaves the graph of h.

``BarrierColumn``  column with a barrier at z0 whose buoyant flux is limited to
                   F_cap = k_perp (rho_0 - rho_1) g h(s_h): the limit of vanishing aperture of
                   a layer of permeability k_perp, with the interface solution that maximizes
                   the flux (the entropy solution for the flux functions Gamma h and
                   Gamma_b h, which do not cross).  The barrier carries F_cap.  Above it the
                   state is s_+ > s_h with Gamma h(s_+) = F_cap, bounded by a shock s_+ -> 1
                   that moves up; when this shock reaches the top wall a wave is reflected, a
                   rarefaction 0 -> s_a attached to a shock s_a -> s_+ that moves down.  The
                   lower half is the mirror image with s_- < s_h, s_b.  The solution is valid
                   until a reflected shock returns to the barrier.

Both classes return point values (``S``) and cell averages (``cell_averages``).
"""
import numpy as np
from scipy.optimize import brentq


class _Curves:
    """h and h' for quadratic relative permeabilities, and the points of their convex hulls."""

    def __init__(self, mu):
        self.mu = tuple(float(m) for m in mu)
        self.s_h = 1.0 / (1.0 + (self.mu[1] / self.mu[0]) ** (1.0 / 3.0))
        self.h_max = float(self.h(self.s_h))
        # hull points of the Riemann problem 0 | 1: tangents to h from (0, 0) and from (1, 0)
        self.s_1 = brentq(lambda s: self.hp(s) * s - self.h(s), 1e-6, self.s_h)
        self.s_2 = brentq(lambda s: self.hp(s) * (1 - s) + self.h(s), self.s_h, 1 - 1e-6)
        s = np.linspace(0.0, 1.0, 200001)
        hp = self.hp(s)
        self.s_lo = float(s[np.argmax(hp)])   # inflection points of h: h is convex on [0, s_lo]
        self.s_hi = float(s[np.argmin(hp)])   # and on [s_hi, 1], concave in between

    def h(self, s):
        l0 = s * s / self.mu[0]
        l1 = (1.0 - s) ** 2 / self.mu[1]
        return l0 * l1 / np.maximum(l0 + l1, 1e-300)

    def hp(self, s):
        l0 = s * s / self.mu[0]
        l1 = (1.0 - s) ** 2 / self.mu[1]
        d0 = 2.0 * s / self.mu[0]
        d1 = -2.0 * (1.0 - s) / self.mu[1]
        return (d0 * l1 ** 2 + l0 ** 2 * d1) / np.maximum(l0 + l1, 1e-300) ** 2

    def inverse_hp(self, a, b, n=20001):
        """Table to invert h' on [a, b], where it is monotone: returns (sorted h', s)."""
        s = np.linspace(a, b, n)
        v = self.hp(s)
        o = np.argsort(v)
        return v[o], s[o]


def _averages(fun, edges, t, nsub=200):
    """Cell averages of fun(z, t) on the cells bounded by ``edges`` (midpoint rule, nsub points)."""
    edges = np.asarray(edges, float)
    w = (np.arange(nsub) + 0.5) / nsub
    z = edges[:-1, None] + np.diff(edges)[:, None] * w[None, :]
    return fun(z.ravel(), t).reshape(z.shape).mean(axis=1)


class Column(_Curves):
    """Homogeneous column, heavy phase above z0.  Exact for t <= t_max (fronts at the walls)."""

    def __init__(self, K=1.0, drho_g=0.5, phi=0.25, mu=(1.0, 1.0), z0=0.5):
        super().__init__(mu)
        self.a = K * drho_g / phi
        self.z0 = z0
        self.v_down = self.a * self.hp(self.s_1)      # speed of the shock 0 -> s_1 (downwards)
        self.v_up = -self.a * self.hp(self.s_2)       # speed of the shock s_2 -> 1 (upwards)
        self.t_max = min(z0 / self.v_down, (1.0 - z0) / self.v_up)
        self._tab = self.inverse_hp(self.s_1, self.s_2)

    def S(self, z, t):
        z = np.asarray(z, float)
        if t <= 0:
            return (z > self.z0).astype(float)
        xi = (z - self.z0) / t
        fan = np.interp(-xi / self.a, *self._tab)      # h'(S) = -xi / a
        return np.where(xi <= -self.v_down, 0.0, np.where(xi >= self.v_up, 1.0, fan))

    def cell_averages(self, edges, t):
        return _averages(self.S, edges, t)


class BarrierColumn(_Curves):
    """Column with a barrier of normal permeability k_perp at z0 (vanishing aperture).
    Exact for t <= t_max (a reflected shock returns to the barrier)."""

    def __init__(self, K=1.0, k_perp=0.1, drho_g=0.5, phi=0.25, mu=(1.0, 1.0), z0=0.5):
        super().__init__(mu)
        self.a = a = K * drho_g / phi
        self.z0 = z0
        self.F_cap = k_perp * drho_g * self.h_max                # volumetric flux through the barrier
        target = k_perp / K * self.h_max
        self.s_plus = brentq(lambda s: self.h(s) - target, self.s_h, 1 - 1e-9)
        self.s_minus = brentq(lambda s: self.h(s) - target, 1e-9, self.s_h)
        if self.s_plus < self.s_2 or self.s_minus > self.s_1:
            raise NotImplementedError("barrier too permeable: the waves next to it are not single shocks")
        hp_, hm_ = self.h(self.s_plus), self.h(self.s_minus)
        # upper half
        self.v_u = a * hp_ / (1.0 - self.s_plus)                 # shock s_+ -> 1, upwards
        self.t_u = (1.0 - z0) / self.v_u
        self.s_a = brentq(lambda s: self.hp(s) * (self.s_plus - s) - (hp_ - self.h(s)), 1e-9, self.s_lo)
        self.w_u = a * self.hp(self.s_a)                         # reflected shock s_a -> s_+, downwards
        self._tab_u = self.inverse_hp(0.0, self.s_a)
        # lower half
        self.v_d = a * hm_ / self.s_minus                        # shock 0 -> s_-, downwards
        self.t_d = z0 / self.v_d
        self.s_b = brentq(lambda s: self.hp(s) * (s - self.s_minus) - (self.h(s) - hm_), self.s_hi, 1 - 1e-9)
        self.w_d = -a * self.hp(self.s_b)                        # reflected shock s_- -> s_b, upwards
        self._tab_d = self.inverse_hp(self.s_b, 1.0)
        self.t_max = min(self.t_u + (1.0 - z0) / self.w_u, self.t_d + z0 / self.w_d)
        self._phi = phi

    def S(self, z, t):
        z = np.asarray(z, float)
        if t <= 0:
            return (z > self.z0).astype(float)
        a, z0 = self.a, self.z0
        # upper half
        if t <= self.t_u:
            up = np.where(z < z0 + self.v_u * t, self.s_plus, 1.0)
        else:
            dt = t - self.t_u
            fan = np.interp((1.0 - z) / (a * dt), *self._tab_u)          # h'(S) = (1 - z) / (a dt)
            up = np.where(z < 1.0 - self.w_u * dt, self.s_plus, fan)
        # lower half
        if t <= self.t_d:
            lo = np.where(z > z0 - self.v_d * t, self.s_minus, 0.0)
        else:
            dt = t - self.t_d
            fan = np.interp(-z / (a * dt), *self._tab_d)                 # h'(S) = -z / (a dt)
            lo = np.where(z > self.w_d * dt, self.s_minus, fan)
        return np.where(z > z0, up, lo)

    def cell_averages(self, edges, t):
        return _averages(self.S, edges, t)

    def drained(self, t):
        """Fraction of the heavy phase that has crossed the barrier at time t <= t_max: the
        barrier carries F_cap, and the heavy phase initially fills the pores above z0."""
        return self.F_cap * t / (self._phi * (1.0 - self.z0))
