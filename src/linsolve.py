"""Sparse direct solvers with flop accounting.

``Pardiso`` (MKL Pardiso through pypardiso, METIS nested-dissection ordering) is the
solver of Case 3; ``SuperLU`` (scipy) is the solver of the 2D cases
(paperlib.make_solvers explains why Pardiso is not used in 2D).  Pardiso uses one thread
unless MKL_NUM_THREADS or OMP_NUM_THREADS says otherwise.

Flops of one linear solve:
    factorization  as reported by the solver (Pardiso statistics, 1 kflop resolution;
                   SuperLU: sum_k l_k (1 + 2 u_k) from the computed factors),
    substitutions  2 nnz(L+U) (1 + r) + 2 nnz(A) r, r = iterative-refinement steps.
"""
import os
import re
import tempfile

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_RE_GF = re.compile(rb"gflop\s+for the numerical factorization:\s*([0-9.eE+-]+)")
_RE_LU = re.compile(rb"number of non-zeros in L\+U:\s*([0-9]+)")


class SolveError(RuntimeError):
    pass


class SuperLU:
    name = "superlu"

    def solve(self, J, rhs):
        try:
            lu = spla.splu(sp.csc_matrix(J))
        except RuntimeError as e:
            raise SolveError(str(e))
        x = lu.solve(rhs)
        L, U = lu.L, lu.U
        lk = np.diff(L.indptr) - 1.0
        uk = np.bincount(U.indices, minlength=J.shape[0]) - 1.0
        f_fact = float(np.sum(lk * (1.0 + 2.0 * uk)))
        f_sub = 2.0 * (L.nnz + U.nnz)
        return x, f_fact, f_sub


class Pardiso:
    """Pardiso; its statistics output (C stdout) gives the factorization flops.  The
    Jacobian pattern is fixed on a grid, so the statistics are captured on the first
    factorization of every ``every`` (sampled values vary by a few %); the
    other solves run without statistics output."""
    name = "pardiso"

    def __init__(self, every=10):
        import pypardiso
        self.ps = pypardiso.PyPardisoSolver()
        if not (os.environ.get("MKL_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")):
            # MKL would take all cores: the unit costs are single-core times
            self.ps.libmkl.MKL_Set_Num_Threads(1)
        self.every = every
        self.count = 0
        self.f_fact = None
        self.nlu = None
        self._tmp = tempfile.TemporaryFile()

    def _solve_with_stats(self, A, rhs):
        import sys
        sys.stdout.flush()
        self.ps.set_statistical_info_on()
        fd = os.dup(1)
        self._tmp.seek(0)
        self._tmp.truncate()
        os.dup2(self._tmp.fileno(), 1)
        try:
            x = self.ps.solve(A, rhs)
        finally:
            os.dup2(fd, 1)
            os.close(fd)
            self.ps.set_statistical_info_off()
        self._tmp.seek(0)
        txt = self._tmp.read()
        gf = _RE_GF.findall(txt)
        lu = _RE_LU.findall(txt)
        if gf and lu:
            self.f_fact = float(gf[-1]) * 1e9
            self.nlu = float(lu[-1])
        return x

    def solve(self, J, rhs):
        A = sp.csr_matrix(J)
        A.sort_indices()
        try:
            if self.f_fact is None or self.count % self.every == 0:
                x = self._solve_with_stats(A, rhs)
            else:
                x = self.ps.solve(A, rhs)
        except SolveError:
            raise
        except Exception as e:  # PyPardisoError
            raise SolveError(str(e))
        self.count += 1
        r = float(self.ps.iparm[6])
        f_sub = 2.0 * self.nlu * (1.0 + r) + 2.0 * A.nnz * r
        return x, self.f_fact, f_sub


def make(kind):
    return Pardiso() if kind == "pardiso" else SuperLU()
