"""Vectorised forward-mode dual numbers with a fixed number of derivative slots.

Every face (two-point) flux of the finite-volume schemes depends only on the four
local unknowns (p_m, p_n, S_m, S_n); every accumulation term on (p_i, S_i).  A dual
number therefore carries a value array ``v`` of shape (n,) and a derivative array
``d`` of shape (n, k), with k = 4 (faces) or k = 2 (cells).  This gives the exact
Jacobian (as automatic differentiation would) at the cost of plain numpy ops.
"""
import numpy as np

# Arithmetic-operation counter (values and derivatives) used as an approximate flop
# count of the residual/Jacobian evaluation: +, -, *, / and comparisons count 1 flop per
# entry, an elementary function evaluation (exp, arctan, power) FE flops.
FLOPS = [0.0]
FE = 10.0


def _cnt(n, c):
    FLOPS[0] += n * c


class Dual:
    __slots__ = ("v", "d")
    __array_priority__ = 1000.0

    def __init__(self, v, d):
        self.v = v
        self.d = d

    # ------------------------------------------------------------------ helpers
    @property
    def k(self):
        return self.d.shape[1]

    def _lift(self, o):
        if isinstance(o, Dual):
            return o
        o = np.broadcast_to(np.asarray(o, dtype=float), self.v.shape)
        return Dual(o, np.zeros_like(self.d))

    # --------------------------------------------------------------- arithmetic
    def __add__(self, o):
        if isinstance(o, Dual):
            _cnt(self.v.size, 1 + self.d.shape[1])
            return Dual(self.v + o.v, self.d + o.d)
        _cnt(self.v.size, 1)
        return Dual(self.v + o, self.d)

    __radd__ = __add__

    def __sub__(self, o):
        if isinstance(o, Dual):
            _cnt(self.v.size, 1 + self.d.shape[1])
            return Dual(self.v - o.v, self.d - o.d)
        _cnt(self.v.size, 1)
        return Dual(self.v - o, self.d)

    def __rsub__(self, o):
        _cnt(self.v.size, 1 + self.d.shape[1])
        return Dual(o - self.v, -self.d)

    def __neg__(self):
        _cnt(self.v.size, 1 + self.d.shape[1])
        return Dual(-self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, Dual):
            _cnt(self.v.size, 1 + 3 * self.d.shape[1])
            return Dual(self.v * o.v, self.d * o.v[:, None] + o.d * self.v[:, None])
        _cnt(self.v.size, 1 + self.d.shape[1])
        o = np.asarray(o, dtype=float)
        if o.ndim == 0:
            return Dual(self.v * o, self.d * o)
        return Dual(self.v * o, self.d * o[:, None])

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Dual):
            _cnt(self.v.size, 2 + 3 * self.d.shape[1])
            inv = 1.0 / o.v
            val = self.v * inv
            return Dual(val, (self.d - o.d * val[:, None]) * inv[:, None])
        _cnt(self.v.size, 1 + self.d.shape[1])
        o = np.asarray(o, dtype=float)
        if o.ndim == 0:
            return Dual(self.v / o, self.d / o)
        return Dual(self.v / o, self.d / o[:, None])

    def __rtruediv__(self, o):
        _cnt(self.v.size, 3 + 2 * self.d.shape[1])
        inv = 1.0 / self.v
        val = o * inv
        return Dual(val, -self.d * (val * inv)[:, None])

    def __pow__(self, n):
        _cnt(self.v.size, 2 * FE + 1 + self.d.shape[1])
        return Dual(self.v ** n, self.d * (n * self.v ** (n - 1))[:, None])

    def __getitem__(self, idx):
        return Dual(self.v[idx], self.d[idx])


# ---------------------------------------------------------------- elementwise
def exp(x):
    _cnt(x.v.size, FE + x.d.shape[1])
    e = np.exp(x.v)
    return Dual(e, x.d * e[:, None])


def arctan(x):
    _cnt(x.v.size, FE + 3 + x.d.shape[1])
    return Dual(np.arctan(x.v), x.d * (1.0 / (1.0 + x.v * x.v))[:, None])


def where(cond, a, b):
    """Branch selection; derivative of the selected branch."""
    ref = a if isinstance(a, Dual) else b
    a = ref._lift(a)
    b = ref._lift(b)
    return Dual(np.where(cond, a.v, b.v), np.where(cond[:, None], a.d, b.d))


def absd(x):
    return where(x.v >= 0.0, x, -x)


def minimum(a, b):
    _cnt(np.size(a.v if isinstance(a, Dual) else b.v), 1)
    av = a.v if isinstance(a, Dual) else np.asarray(a)
    bv = b.v if isinstance(b, Dual) else np.asarray(b)
    return where(av <= bv, a, b)


def maximum(a, b):
    _cnt(np.size(a.v if isinstance(a, Dual) else b.v), 1)
    av = a.v if isinstance(a, Dual) else np.asarray(a)
    bv = b.v if isinstance(b, Dual) else np.asarray(b)
    return where(av >= bv, a, b)


def seed(values, slot, k):
    """Independent variable occupying derivative slot ``slot`` out of ``k``."""
    v = np.asarray(values, dtype=float)
    d = np.zeros((v.shape[0], k))
    d[:, slot] = 1.0
    return Dual(v, d)


def const(values, k):
    v = np.asarray(values, dtype=float)
    return Dual(v, np.zeros((v.shape[0], k)))
