"""Shared tools of the test-case folders (case_*/run.py and case_*/post.py).

A test case is a ``Study``: it runs one configuration at a time (scheme, grid level, time-step
factor), stores every run in ``<case folder>/results/<scheme>_<level>_dt<factor>.npz`` and never
recomputes a run that is already there.

Schemes
-------
FVC     the method of the paper (fvc.py).  FVC-oldvel and FVC-oneflux are FVC without the
        prediction (velocity at S^n) and without the two-flux interface (ablation study).
PPU     fully implicit, phase-potential upwinding (Ballini et al. 2024).
HU-B24  fully implicit, hybrid upwinding of Ballini et al. (2024).
GOD     fully implicit, Godunov fluxes (one flux function on every connection): the fourth scheme
        of the tables and figures; on a finer grid it computes the reference solutions
        (GOD-resolved).
The Newton update of PPU and HU-B24 is capped at |dS| <= 0.2 per iteration.

Costs
-----
Every run stores three counts: coupled linear solves (2N unknowns), pressure solves (N unknowns)
and transport sweeps (one flux evaluation on all connections).  ``measure_units`` measures, once
per grid, the time and the floating-point operations of one unit of each; the modelled time and
the flops of a run are the counts times these unit costs, so they do not depend on the load of
the machine during the run, nor on how fast the run itself was computed.  Linear solvers: SuperLU
in 2D (Pardiso for the references), Pardiso in 3D (make_solvers).  With numba installed, the loop
of the FVC transport runs in compiled code (fvc.py, lts.py), with the same results to the last bit.
"""
import json
import os
import time

import numpy as np

from . import analysis, cases, cases2, dual as D, fvc, linsolve, mesh, sim, wasserstein
from .fluxes import godunov_values

SCHEMES = ("FVC", "PPU", "HU-B24")           # the schemes of the paper
COMPARED = SCHEMES                           # the schemes of the tables and figures
ALL_SCHEMES = SCHEMES + ("GOD",)             # the schemes of the result tables and saturation figures,
                                             # GOD with the step of the baselines
# FVC with one ingredient removed (ablation study of the discussion only)
FVC_VARIANTS = {"FVC": {}, "FVC-oldvel": dict(predict=False), "FVC-oneflux": dict(two_flux=False)}
# fully implicit schemes: flux in the subdomains, flux at the interfaces, cap on |dS| per iteration
IMPLICIT = {"PPU": ("PPU", "PPU", 0.2), "HU-B24": ("HU24", "PPU", 0.2), "GOD": ("GOD", "GOD", None)}
KMAX = 15  # Newton iterations before the time step is halved
# Schemes that use, on the interfaces, the mortar law of Ballini et al. (2024) as that paper
# discretizes it (mesh.b24_interfaces): pressure of the higher-dimensional cell, normal
# transmissibility and gravity offset of half the aperture.  With it our PPU reproduces Fig. 5(a)
# and the Newton counts of Case 1.a of that paper.  FVC and the reference scheme GOD use the
# series connection of the two halves.
B24_INTERFACES = ("PPU", "HU-B24")

_grids = {}


# ------------------------------------------------------------------------- cases
def case_data(case):
    """Final time T, nominal time step dt of Ballini et al. (2024), output times, Newton tolerance."""
    if case == "3":
        c = cases2.CASES["3"]
        return dict(T=c["T"], dt=c["dt"], out=list(c["out"]), tol=c["tol"])
    c = cases.CASES[case]
    return dict(T=c["T"], dt=c["dt"], out=list(c["out"]), tol=1e-6)


def make_grid(case, level, nx=None):
    key = (case, level, nx)
    if key not in _grids:
        _grids[key] = cases2.make_grid("3", level) if case == "3" else cases.make_grid(case, level, nx=nx)
    return _grids[key]


def fluid(case, mu=None):
    """Fluid of a test case; ``mu = (mu_0, mu_1)`` replaces the viscosities (discussion only)."""
    fl = cases2.fluid() if case == "3" else cases.fluid(case)
    if mu is not None:
        fl = type(fl)(rho=fl.rho0, c=fl.c, mu=mu, g=fl.g)
    return fl


def initial_state(case, g, fl):
    return cases2.initial_state(g, fl, "3") if case == "3" else cases.initial_state(g, fl)


def level_name(level, nx=None):
    return (f"L{level}" if isinstance(level, (int, np.integer)) else str(level)) + ("col" if nx == 1 else "")


def run_name(scheme, level, dtfac, nx=None):
    return f"{scheme}_{level_name(level, nx)}_dt{dtfac:g}"


def _has_pardiso():
    try:
        import pypardiso  # noqa: F401
    except ImportError:
        return False
    return True


def make_solvers(case, solver="auto", scheme=None):
    """Linear solvers of the coupled and of the pressure systems: scipy's SuperLU (None) in 2D,
    Pardiso in 3D (SuperLU with flop accounting when pypardiso is missing).  The 2D reference
    solutions (scheme GOD) use Pardiso when pypardiso is installed.

    In 2D Pardiso factorizes two to three times faster than SuperLU, but its static pivoting is
    not accurate on every Jacobian: along the FVC runs of Case 2a (level 1) the relative residual of
    the prediction system reached 4e-3 (SuperLU: 1e-12), which changed the FVC solution by 2-5e-2
    (matrix L1).  The fully implicit schemes iterate Newton to convergence and reach the same
    solution, but the number of iterations can change (HU-B24, Case 2a, level 0: 293 instead of
    321).  So Pardiso is used in 2D only for the references, whose counts are not used.  In 3D
    every Pardiso solve along the FVC runs of Case 3 had a residual below 1e-14.
    The environment variable HU_SOLVER=pardiso|superlu overrides the choice of the runs ("auto");
    "paper" (measure_units) ignores it and the scheme."""
    if solver in ("auto", "paper"):
        env = os.environ.get("HU_SOLVER") if solver == "auto" else None
        if env:
            solver = env
        elif case == "3" or (solver == "auto" and scheme == "GOD" and _has_pardiso()):
            solver = "pardiso"
        else:
            solver = None
    if solver == "superlu" and case != "3":
        solver = None   # plain scipy splu in 2D
    if solver is None:
        return None, None
    try:
        return linsolve.make(solver), linsolve.make(solver)
    except ImportError:
        print("pypardiso not available: falling back to SuperLU", flush=True)
        return linsolve.SuperLU(), linsolve.SuperLU()


# ------------------------------------------------------------------------- one run
def simulate(case, scheme, level, dtfac, nx=None, solver="auto", max_wall=None, verbose=False, mu=None):
    """Run one configuration.  Returns (summary, arrays) ready to be stored."""
    c = case_data(case)
    g = make_grid(case, level, nx)
    fl = fluid(case, mu)
    x0 = initial_state(case, g, fl)
    dt = c["dt"] * dtfac
    s2n, sp = make_solvers(case, solver, scheme)
    if case != "3" and scheme in FVC_VARIANTS and isinstance(s2n, linsolve.Pardiso):
        print("warning: Pardiso is not accurate on the 2D prediction systems of FVC (see make_solvers)", flush=True)
    if scheme in FVC_VARIANTS:
        x, outs, st, model = fvc.simulate(g, fl, x0, c["T"], dt, out_times=c["out"], solver=s2n,
                                          psolver=sp, max_wall=max_wall, verbose=verbose,
                                          tol=c["tol"], **FVC_VARIANTS[scheme])
    else:
        bulk, iface, cap = IMPLICIT[scheme]
        gm = mesh.b24_interfaces(g) if scheme in B24_INTERFACES else g
        model = sim.Model(gm, fl, sim.Scheme(bulk, iface))
        x, outs, st = sim.simulate(model, x0, c["T"], dt, out_times=c["out"], tol=c["tol"], kmax=KMAX,
                                   dsmax=cap, solver=s2n, max_wall=max_wall, verbose=verbose)
    a0 = model.accumulation(x0, False)[0].sum()
    a1 = model.accumulation(x, False)[0].sum()
    summ = dict(case=case, scheme=scheme, level=level if isinstance(level, str) else int(level),
                dtfac=float(dtfac), nx=nx, dt=float(dt), mu=list(fl.mu), nc=int(g.nc), n_matrix=int(g.n_matrix),
                n_frac=int(g.n_frac), n_int=int(g.n_int), nconn=int(g.nf),
                its=int(st.total_its), wasted=int(st.total_wasted), cuts=int(st.total_cuts),
                steps=len([d for d in st.dt if d > 0]), psolves=int(st.lin_solves_p),
                subs=float(np.sum(st.subs)) if st.subs else 0.0, wall=float(st.wall),
                failed=bool(st.failed), stop=st.stop, t_reached=float(st.t_reached),
                lin_solver=st.lin_solver, mass_err=float((a1 - a0) / a0),
                Smin=float(x[g.nc:].min()), Smax=float(x[g.nc:].max()))
    arrs = {f"S_{t:.6g}": v for t, v in outs.items()}
    arrs.update(t=np.array(st.t), dt=np.array(st.dt), its=np.array(st.its), wasted=np.array(st.wasted),
                cuts=np.array(st.cuts), subs=np.array(st.subs, dtype=float), x=x)
    return summ, arrs


class Run:
    """A stored run: summary (dict), saturations at the output times, per-step histories."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.path = path
        self.summary = json.loads(str(d["summary"]))
        self.outs = {float(k[2:]): d[k] for k in d.files if k.startswith("S_")}
        self.hist = {k: d[k] for k in ("t", "dt", "its", "wasted", "cuts", "subs") if k in d.files}
        self.x = d["x"]
        s = self.summary
        if not s.get("failed"):  # the final state is the solution at the final time
            T = case_data(s["case"])["T"] if "case" in s else None
            if T is not None and T not in self.outs and s.get("t_reached", 0) >= T * (1 - 1e-9):
                self.outs[T] = self.x[s["nc"]:].copy()


class Study:
    """Runs of one test case, stored in ``<folder>/results``.  ``mu`` replaces the viscosities
    of the case in all runs of the study."""

    def __init__(self, case, folder, mu=None):
        self.case = case
        self.mu = mu
        self.dir = os.path.join(folder, "results")
        os.makedirs(self.dir, exist_ok=True)
        self.data = case_data(case)
        self._runs = {}

    def path(self, scheme, level, dtfac, nx=None):
        return os.path.join(self.dir, run_name(scheme, level, dtfac, nx) + ".npz")

    def grid(self, level, nx=None):
        return make_grid(self.case, level, nx)

    def run(self, scheme, level, dtfac, nx=None, overwrite=False, **kw):
        """Run and store one configuration unless it is already stored."""
        p = self.path(scheme, level, dtfac, nx)
        if os.path.exists(p) and not overwrite:
            return p
        t0 = time.time()
        summ, arrs = simulate(self.case, scheme, level, dtfac, nx=nx, mu=self.mu, **kw)
        np.savez_compressed(p, summary=json.dumps(summ), **arrs)
        print(f"[{time.time() - t0:8.1f}s] {os.path.basename(p)}: steps {summ['steps']} cuts {summ['cuts']} "
              f"coupled solves {summ['its']} pressure solves {summ['psolves']} sweeps {summ['subs']:.0f}"
              + ("  FAILED" if summ["failed"] else ""), flush=True)
        return p

    def run_fast(self, scheme, level, dtfac, nx=None):
        """Run a configuration whose counts are not used (the partner runs of ``Estimates`` and
        the runs of the reference scheme): the fully implicit schemes take Pardiso in 2D when it
        is installed, two to three times faster than SuperLU.  They iterate to convergence, so
        the solution is the same up to the tolerance of Newton's method (make_solvers)."""
        fast = scheme not in FVC_VARIANTS and self.case != "3" and _has_pardiso()
        return self.run(scheme, level, dtfac, nx=nx, **(dict(solver="pardiso") if fast else {}))

    def get(self, scheme, level, dtfac, nx=None):
        p = self.path(scheme, level, dtfac, nx)
        if not os.path.exists(p):
            return None
        if p not in self._runs:
            self._runs[p] = Run(p)
        return self._runs[p]

    # ---------------------------------------------------------------- unit costs
    def units(self, level, nx=None, measure=True, scheme=None):
        """Unit costs of the grid (measured once and stored in results/units.json).
        scheme: also measure the coupled solve of this scheme if the stored units lack it."""
        p = os.path.join(self.dir, "units.json")
        allu = json.load(open(p)) if os.path.exists(p) else {}
        key = level_name(level, nx)
        if key not in allu:
            if not measure:
                return None
            allu[key] = measure_units(self.case, level, nx, mu=self.mu)
            with open(p, "w") as fh:
                json.dump(allu, fh, indent=1)
        if scheme is not None and scheme not in allu[key]["t_solve"] and measure:
            extra = measure_units(self.case, level, nx, mu=self.mu, only=(scheme,))
            for k in ("t_solve", "f_solve"):
                allu[key][k][scheme] = extra[k][scheme]
            with open(p, "w") as fh:
                json.dump(allu, fh, indent=1)
        return allu[key]

    def cost(self, run):
        """Counts and the three cost measures of a run."""
        s = run.summary
        u = self.units(s["level"], s.get("nx"))
        k = s["scheme"] if s["scheme"] in u["t_solve"] else ("FVC" if s["scheme"] in FVC_VARIANTS else "HU-B24")
        time_ = s["its"] * u["t_solve"][k] + s["psolves"] * u["t_p"] + s["subs"] * u["t_sweep"]
        flops = s["its"] * u["f_solve"][k] + s["psolves"] * u["f_p"] + s["subs"] * u["f_sweep"]
        return dict(solves=s["its"], psolves=s["psolves"], sweeps=s["subs"], steps=s["steps"],
                    cuts=s["cuts"], wasted=s["wasted"], time=time_, flops=flops)


# ------------------------------------------------------------------------- unit costs
def measure_units(case, level, nx=None, rep=5, solver="paper", mu=None, only=None):
    """Time and flops of one coupled solve (assembly + LU, per scheme), one pressure solve and one
    transport sweep on the given grid.  Run it on a quiet machine: the times are wall times.
    solver="paper": SuperLU in 2D, Pardiso in 3D, whatever HU_SOLVER says.
    only: names of the schemes whose coupled solve is measured (default: all four); with it the
    pressure solve and the sweep are not measured (Study.units(..., scheme=...))."""
    c = case_data(case)
    g = make_grid(case, level, nx)
    fl = fluid(case, mu)
    x = initial_state(case, g, fl)
    N = g.nc
    x[N:] = np.clip(x[N:] + 0.2 * np.random.default_rng(0).random(N), 0, 1)
    dt = c["dt"]
    s2n, sp = make_solvers(case, solver)
    acc_solver = s2n if s2n is not None else linsolve.SuperLU()   # flop accounting
    acc_psolver = sp if sp is not None else linsolve.SuperLU()
    out = dict(nc=int(N), nf=int(g.nf), t_solve={}, f_solve={},
               lin_solver="superlu" if s2n is None else s2n.name)
    gb = mesh.b24_interfaces(g)
    models = {"FVC": fvc.FVCModel(g, fl), "PPU": sim.Model(gb, fl, sim.Scheme("PPU", "PPU")),
              "HU-B24": sim.Model(gb, fl, sim.Scheme("HU24", "PPU")), "GOD": sim.Model(g, fl, sim.Scheme("GOD"))}
    if only is not None:
        models = {k: models[k] for k in only}
    import scipy.sparse.linalg as spla
    for name, m in models.items():
        acc = m.accumulation(x, False)
        f0 = D.FLOPS[0]
        R, J = m.assemble(x, acc, dt)
        fa = D.FLOPS[0] - f0 + 4.0 * R.size + 4.0 * g.nf
        _, ff, fs = acc_solver.solve(J, -R)
        out["f_solve"][name] = float(fa + ff + fs)
        t0 = time.perf_counter()
        for _ in range(rep):
            R, J = m.assemble(x, acc, dt)
            if s2n is None:
                spla.splu(J).solve(-R)
            else:
                s2n.solve(J, -R)
        out["t_solve"][name] = (time.perf_counter() - t0) / rep
    if only is not None:
        return out
    m = models["FVC"]
    st = sim.Stats()
    f0 = D.FLOPS[0]
    sim.pressure_solve(m, x[:N], x[:N], x[N:], dt, maxit=1, st=st, solver=acc_psolver)
    out["f_p"] = float(D.FLOPS[0] - f0 + 4.0 * N + 2.0 * g.nf + st.f_fact + st.f_sub)
    t0 = time.perf_counter()
    for _ in range(rep):
        sim.pressure_solve(m, x[:N], x[:N], x[N:], dt, maxit=1, solver=sp)
    out["t_p"] = (time.perf_counter() - t0) / rep
    q, G = m.frozen_velocity(x)
    f0 = D.FLOPS[0]
    godunov_values(x[N + g.m], x[N + g.n], q, G, fl)
    out["f_sweep"] = float(D.FLOPS[0] - f0 + 2.0 * g.nf + 3.0 * N)
    S = x[N:].copy()
    t0 = time.perf_counter()
    for _ in range(4 * rep):
        F = godunov_values(S[g.m], S[g.n], q, G, fl)
        acc = np.bincount(g.m, F, N) - np.bincount(g.n, F, N)
        np.clip(S - 0.0 * acc / m.vphi, 0.0, 1.0)
    out["t_sweep"] = (time.perf_counter() - t0) / (4 * rep)
    return out


# ------------------------------------------------------------------------- time-step rule
def courant(case, level, dtfac, nx=None, K=None, mu=None):
    """Buoyancy Courant number of the matrix, Cu = dt K (rho_0 - rho_1) g max|h'| / (phi dx),
    dx the mean size of the matrix cells (edge of the square, equilateral triangle or regular
    tetrahedron with the mean cell measure)."""
    c = case_data(case)
    g = make_grid(case, level, nx)
    fl = fluid(case, mu)
    nm = g.n_matrix
    if case == "3":
        K = 100.0 if K is None else K
        dx = (6.0 * np.sqrt(2.0) * np.mean(g.vol[:nm])) ** (1.0 / 3.0)
    else:
        cc = cases.CASES[case]
        K = cc["K_m"] if K is None else K
        if cc["kind"] == "cart":
            dx = 1.0 / g.info["ny"]
        else:
            dx = np.sqrt(4.0 / np.sqrt(3.0) * np.mean(g.vol[:nm]))
    drho = fl.rho0[0] - fl.rho0[1]
    return c["dt"] * dtfac * K * drho * fl.g * fl.hp_max / (float(np.mean(g.poro[:nm])) * dx)


def rule_dtfac(case, level, nx=None, cu_max=4.0, mu=None):
    """Largest time-step factor 2^-k (k >= 0) with a matrix Courant number below cu_max."""
    f = 1.0
    while courant(case, level, f, nx, mu=mu) > cu_max:
        f *= 0.5
    return f


# ------------------------------------------------------------------------- errors
def l1_matrix(S, Sref, g):
    """Measure-weighted mean of |S - Sref| over the matrix cells."""
    nm = g.n_matrix
    w = g.vol[:nm]
    return float(np.sum(w * np.abs(S[:nm] - Sref[:nm])) / np.sum(w))


def segregated(g, S0):
    """Matrix saturation of the fully segregated state that holds the heavy phase of S0: the
    matrix cells are filled from the bottom, cells at the same height together."""
    nm = g.n_matrix
    w = (g.vol * g.poro)[:nm]
    z = np.round(g.z[:nm], 9)
    order = np.argsort(z, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(z[order]) > 0])
    caps = np.add.reduceat(w[order], starts)
    below = np.cumsum(caps) - caps
    fill = np.clip((float(np.sum(w * np.asarray(S0)[:nm])) - below) / caps, 0.0, 1.0)
    S = np.empty(nm)
    S[order] = np.repeat(fill, np.diff(np.r_[starts, nm]))
    return S


class Errors:
    """The two error measures of the paper for the runs of a study, against a reference.

    l1(run)  mean over the output times of the L1 distance of the matrix saturation from the
             reference (measure-weighted mean of |S - S_ref|);
    w1(run)  mean over the output times of the weighted L1-Wasserstein distance from the
             reference (wasserstein.py), divided by the distance W1(S^0, S^inf) between the
             initial and the fully segregated state on the same grid.  It is the mean distance by
             which the heavy phase is misplaced, as a fraction of the mean distance that it
             travels in the whole process, and it does not depend on the units of the permeability.

    ref_on(level, t): reference saturation on the matrix cells of the grid of that level.
    ref2_on: the same for a second reference, computed in a different way; the distance between
    the two (``uncertainty``) says how far the errors can be trusted.
    tag: identifies the reference in the cache of the W1 values (results/w1_cache.json; the key
    also holds the modification time of the run, so a recomputed run is evaluated again)."""

    def __init__(self, study, ref_on, ref2_on=None, nx=None, tag="ref"):
        self.study, self.ref_on, self.ref2_on, self.nx, self.tag = study, ref_on, ref2_on, nx, tag
        self._W = {}
        self._cache_path = os.path.join(study.dir, "w1_cache.json")
        self._cache = json.load(open(self._cache_path)) if os.path.exists(self._cache_path) else {}

    def _times(self, times):
        return list(times or self.study.data["out"])

    def metric(self, level):
        """W1 on the grid of a level and the normalization W1(S^0, S^inf)."""
        if level not in self._W:
            case = self.study.case
            g = self.study.grid(level, self.nx)
            c = cases2.CASES["3"] if case == "3" else cases.CASES[case]
            Wd = wasserstein.W1(g, wasserstein.connection_lengths(g, c["K_m"], c["K_f"]))
            S0 = initial_state(case, g, fluid(case))[g.nc:]
            self._W[level] = (Wd, Wd(S0, segregated(g, S0)))
        return self._W[level]

    def _cached(self, key, fun):
        if key not in self._cache:
            self._cache[key] = fun()
            with open(self._cache_path, "w") as fh:
                json.dump(self._cache, fh, indent=0, sort_keys=True)
        return self._cache[key]

    def l1(self, run, times=None):
        lev = run.summary["level"]
        g = self.study.grid(lev, self.nx)
        return float(np.mean([l1_matrix(run.outs[t], self.ref_on(lev, t), g) for t in self._times(times)]))

    def w1(self, run, times=None):
        ts = self._times(times)
        lev = run.summary["level"]

        def fun():
            Wd, norm = self.metric(lev)
            return float(np.mean([Wd(run.outs[t], self.ref_on(lev, t)) for t in ts]) / norm)
        key = "|".join([os.path.basename(run.path), str(int(os.path.getmtime(run.path))), self.tag,
                        ",".join(f"{t:g}" for t in ts)])
        return self._cached(key, fun)

    def uncertainty(self, level, times=None):
        """(W1, L1) distance between the two references on the grid of a level, or None."""
        if self.ref2_on is None:
            return None
        ts = self._times(times)
        g = self.study.grid(level, self.nx)

        def fun():
            Wd, norm = self.metric(level)
            return float(np.mean([Wd(self.ref2_on(level, t), self.ref_on(level, t)) for t in ts]) / norm)
        w = self._cached("|".join(["uncertainty", level_name(level, self.nx), self.tag, ",".join(f"{t:g}" for t in ts)]), fun)
        e = float(np.mean([l1_matrix(self.ref2_on(level, t), self.ref_on(level, t), g) for t in ts]))
        return w, e


ORDERS = (0.9, 0.7)   # orders of E_W and E_1 observed against the exact solution of Case 0
TOLERANCE = 0.2       # two estimates that differ by less than this fraction are not ranked


class Estimates(Errors):
    """Error estimates without a reference, for the cases that have no exact solution.

    The *partner* of a run is the run of the same scheme on the next finer grid with half the
    time step, so with the same Courant number.  With D the distance between a run and its
    partner (on the grid of the run, mean over the output times) and p the order of the scheme,
    Richardson extrapolation gives the error of the run,

        E = D / (1 - 2^-p).

    p = ORDERS for the two distances (0.9 for the Wasserstein distance, 0.7 for the L1 distance):
    the orders observed against the exact solution of Case 0.  There the estimate is between
    0.92 and 1.18 times the exact error for FVC, PPU, HU-B24 and GOD on five grids
    (method/estimates.py).  The ratio of the estimates of two schemes does not depend on p.

    The estimate measures the distance of a scheme from its own limit.  It does not see an error
    that the grid does not remove, such as that of the upstream interfaces of PPU and HU-B24 at
    the barrier of Case 1a: that case is assessed against its exact solution.

    w1(run), l1(run): the estimates E_W and E_1; diff(run): the two distances D; None when the
    partner is not stored.  The class has the interface of Errors, so the tables and the cost
    figures take either."""

    def __init__(self, study, nx=None, orders=ORDERS, tolerance=TOLERANCE):
        super().__init__(study, None, None, nx, tag="self")
        self.orders, self.tolerance = orders, tolerance
        self._proj = {}

    def partner(self, run):
        s = run.summary
        return self.study.get(s["scheme"], s["level"] + 1, s["dtfac"] / 2, self.nx)

    def on(self, run, level, t):
        """Matrix saturation of a run at time t on the grid of ``level`` (its own or a coarser one)."""
        lev = run.summary["level"]
        if lev == level:
            return run.outs[t]
        key = (run.path, level, t)
        if key not in self._proj:
            self._proj[key] = analysis.project(run.outs[t], self.study.grid(lev, self.nx), self.study.grid(level, self.nx))
        return self._proj[key]

    def field_distance(self, fa, fb, level, key, times=None):
        """(d_W, d_1) between two fields on the grid of ``level``, given as functions
        t -> matrix saturation: means over the output times, d_W normalized as in Errors.
        key identifies the pair in the cache of the W1 values."""
        ts = self._times(times)
        g = self.study.grid(level, self.nx)

        def fun():
            Wd, norm = self.metric(level)
            return float(np.mean([Wd(fa(t), fb(t)) for t in ts]) / norm)
        w = self._cached("|".join(["distance", key, level_name(level, self.nx), f"q{analysis.QUAD_N}",
                                   ",".join(f"{t:g}" for t in ts)]), fun)
        e = float(np.mean([l1_matrix(fa(t), fb(t), g) for t in ts]))
        return w, e

    def distance(self, a, b, level=None, times=None):
        """(d_W, d_1) between two runs on the grid of ``level`` (default: the coarser of the two)."""
        if level is None:
            level = min(a.summary["level"], b.summary["level"])
        key = "|".join([os.path.basename(a.path), str(int(os.path.getmtime(a.path))),
                        os.path.basename(b.path), str(int(os.path.getmtime(b.path)))])
        return self.field_distance(lambda t: self.on(a, level, t), lambda t: self.on(b, level, t), level, key, times)

    def d1(self, a, b, level=None, times=None):
        """The L1 distance alone (no linear programme)."""
        if level is None:
            level = min(a.summary["level"], b.summary["level"])
        g = self.study.grid(level, self.nx)
        return float(np.mean([l1_matrix(self.on(a, level, t), self.on(b, level, t), g) for t in self._times(times)]))

    def diff(self, run, times=None):
        """(D_W, D_1): distance of a run from its partner, or None."""
        pr = self.partner(run)
        if pr is None or pr.summary["failed"]:
            return None
        return self.distance(run, pr, run.summary["level"], times)

    def factor(self, j):
        return 1.0 / (1.0 - 2.0 ** -self.orders[j])

    def w1(self, run, times=None):
        d = self.diff(run, times)
        return None if d is None else d[0] * self.factor(0)

    def l1(self, run, times=None):
        pr = self.partner(run)
        if pr is None or pr.summary["failed"]:
            return None
        return self.d1(run, pr, run.summary["level"], times) * self.factor(1)

    def finest(self, coarse, fine, times=None):
        """Estimated errors (E_W, E_1) of ``fine``, a run without a partner, from the run
        ``coarse`` of the same scheme on the next coarser grid with twice the step:
        E = D / (2^p - 1)."""
        d = self.distance(coarse, fine, coarse.summary["level"], times)
        return tuple(d[j] / (2.0 ** self.orders[j] - 1.0) for j in (0, 1))

    def uncertainty(self, level, times=None):
        return None

    def report(self, sequences, reference=None, pairs=(), out=print):
        """Numbers behind the estimates of a case (quoted in the paper; method/estimates.py).

        sequences: {scheme: [(level, dtfac), ...]}, each list from coarse to fine with the grid
        and the step halved from one run to the next.  For every scheme: the distances D between
        successive runs, the observed orders log2(D_i / D_{i+1}) and the estimated error of every
        run (Richardson with ORDERS; the finest run with ``finest``).
        reference: (scheme, level, dtfac) of the reference solution; pairs: pairs of schemes.
        For the finest run of every scheme, and for the pairs, the distance from the reference
        (from each other) is compared with the sum of the two estimated errors: a distance above
        the sum means that the two schemes do not approach the same limit.  The distance is
        measured on the next to finest grid, as the estimates of the finest runs are.
        Returns {scheme: dict(D=[(D_W, D_1)], order=[(p_W, p_1)], est=[(E_W, E_1)]),
        "kappa": {(a, b): (distance / sum of the estimated errors, for d_W and d_1)}}."""
        res, last = {}, {}
        for s, seq in sequences.items():
            runs = [self.study.get(s, lev, f, self.nx) for lev, f in seq]
            if any(r is None for r in runs):
                out(f"{s}: runs missing: " + ", ".join(run_name(s, lev, f, self.nx) for (lev, f), r in zip(seq, runs) if r is None))
                continue
            Dd = [self.distance(a, b, a.summary["level"]) for a, b in zip(runs[:-1], runs[1:])]
            est = [tuple(d[j] * self.factor(j) for j in (0, 1)) for d in Dd] + [self.finest(runs[-2], runs[-1])]
            order = [tuple(float(np.log2(a[j] / b[j])) for j in (0, 1)) for a, b in zip(Dd[:-1], Dd[1:])]
            res[s] = dict(D=Dd, order=order, est=est)
            last[s] = (runs[-1], est[-1], runs[-2].summary["level"])
            out(f"{s:7s} runs " + ", ".join(run_name(s, lev, f, self.nx) for lev, f in seq))
            for j, nm in ((0, "W"), (1, "1")):
                out(f"   D_{nm} [1e-2] " + " ".join(f"{100 * d[j]:6.2f}" for d in Dd)
                    + "   observed order " + (" ".join(f"{o[j]:5.2f}" for o in order) or "  -- ")
                    + f"   estimated E_{nm} [1e-2] " + " ".join(f"{100 * e[j]:6.2f}" for e in est))
        kappa = {}

        def check(a, ra, ea, la, b, rb, eb, lb):
            # on the grid on which the two estimates are measured (the next to finest one)
            lev = min(la, lb)
            d = self.distance(ra, rb, lev)
            kappa[(a, b)] = tuple(d[j] / (ea[j] + eb[j]) for j in (0, 1))
            for j, nm in ((0, "W"), (1, "1")):
                out(f"   {a:7s} - {b:7s} d_{nm} [1e-2] {100 * d[j]:6.2f}   sum of the estimated errors {100 * (ea[j] + eb[j]):6.2f}"
                    f"   kappa {kappa[(a, b)][j]:5.2f}   {'consistent' if d[j] <= ea[j] + eb[j] else 'DIFFERENT LIMITS'}")
        if reference is not None and reference[0] in last and last[reference[0]][0].path == self.study.path(*reference, self.nx):
            out("finest run of each scheme against the reference " + run_name(*reference, self.nx) + ":")
            for s in last:
                if s != reference[0]:
                    check(s, *last[s], reference[0], *last[reference[0]])
        for a, b in pairs:
            if a in last and b in last:
                check(a, *last[a], b, *last[b])
        res["kappa"] = kappa
        return res


INK = "#191919"
# Okabe-Ito colours; the schemes also differ in marker and line style
STYLE = {"FVC": dict(label="FVC", color="#D55E00", marker="D", ls="-"),
         "PPU": dict(label="PPU", color="#0072B2", marker="o", ls="--"),
         "HU-B24": dict(label="HU-B24", color="#E69F00", marker="s", ls="-."),
         # the scheme of the reference solutions
         "GOD": dict(label="GOD", color="#777777", marker="^", ls=":"),
         "ref": dict(label="GOD-resolved", color=INK, marker="", ls="-")}
# name of the reference solutions in the figures: GOD on a grid much finer than those of the
# comparison, which also resolves the barrier across its aperture in Cases 1a and 1c
REF_LABEL = "GOD-resolved"
# Every figure is drawn with the width at which the paper prints it (width=\linewidth or the same
# fraction of \textwidth), so the font sizes of setup_style are the printed ones: 10 pt as the
# text of the paper, 9 pt for the tick labels.
TEXTWIDTH = 455.244 / 72.27  # text width of the paper (both columns, 160 mm) in inches
COLWIDTH = 216.241 / 72.27   # width of one column (76 mm) in inches
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def setup_style():
    """Figure style of the paper: all text typeset by LaTeX in Computer Modern."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}",
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 0.5,
        "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
    })
    return plt


def savefig(fig, name):
    """Save with the width of the figure unchanged, so that the paper does not rescale the fonts;
    only the height is cropped to the content."""
    from matplotlib.transforms import Bbox
    os.makedirs(FIGDIR, exist_ok=True)
    p = os.path.join(FIGDIR, name)
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    w = fig.get_figwidth()
    if tight.x0 < -0.01 or tight.x1 > w + 0.01:
        raise ValueError(f"{name}: content from {tight.x0:.2f} to {tight.x1:.2f} in, figure width {w:.2f} in")
    box = Bbox.from_extents(0.0, tight.y0 - 0.02, w, tight.y1 + 0.02)
    fig.savefig(p + ".pdf", bbox_inches=box)
    print("figure:", os.path.abspath(p + ".pdf"), flush=True)


def tex_num(x, digits=2):
    """1234567 -> 1.2\\cdot10^{6} (LaTeX math, without the dollars)."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    if round(m, digits - 1) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits - 1}f}\\cdot10^{{{e}}}"


def tex_dt(dtfac, step=r"\Delta t"):
    """Time-step factor as a multiple of the nominal step."""
    if dtfac == 1:
        return step
    if dtfac > 1:
        return rf"{dtfac:g}\,{step}"
    return rf"{step}/{1 / dtfac:g}"


def sig3(x):
    """Three significant digits, trailing zeros kept (2.4 -> 2.40, 380 -> 380, 1533 -> 1530)."""
    if abs(x) >= 1000:
        return f"{float(f'{x:.3g}'):.0f}"
    return f"{x:#.3g}".rstrip(".")


ERR_HEAD = r"\shortstack[r]{error\\$[10^{-2}]$}"      # error column of a table with one error
ERR_HEADS = (r"\shortstack[r]{$E_W$\\$[10^{-2}]$}", r"\shortstack[r]{$E_1$\\$[10^{-2}]$}")   # errors E_W, E_1 of the paper
EST_HEADS = (r"\shortstack[r]{$\widehat E_W$\\$[10^{-2}]$}", r"\shortstack[r]{$\widehat E_1$\\$[10^{-2}]$}")   # their estimates
TABLE_FOOT = r"\bottomrule" "\n" r"\end{tabular}"


def table_head(err_heads):
    """Header of the results table with the given error columns."""
    return (r"\begin{tabular}{@{}lcrrrrrr" + "r" * len(err_heads) + "@{}}\n"
            r"\toprule" "\n"
            r"scheme & time step & steps & cuts & " r"\shortstack[r]{coupled\\solves} & "
            r"\shortstack[r]{pressure\\solves} & \shortstack[r]{modelled\\time [s]} & "
            r"operations & " + " & ".join(err_heads) + r" \\")


def _bold(text, on):
    """Bold face for a table entry (math entries are written between dollars)."""
    if not on:
        return text
    return rf"$\bm{{{text[1:-1]}}}$" if text.startswith("$") else rf"\textbf{{{text}}}"


def table_rows(study, rows, err, labels=None, bold=True):
    """LaTeX rows of the results table of a test case (identical for all cases).

    rows: list of (scheme, level, dtfac, nx).  err: an ``Errors`` object (two error columns, W1
    and L1, and a last row with the uncertainty of the reference when there are two references)
    or a function run -> error or None (one error column).  labels: {level: name of the grid in
    the paper}.  Columns: scheme, time step, steps, cuts, coupled solves, pressure solves,
    modelled time, floating-point operations, errors.  The runs of each grid follow a row with
    the name of the grid.

    bold: within each grid, the smallest number of coupled solves, modelled time and operation
    count are in bold face, and so is every error that exceeds the smallest one by no more than
    the uncertainty of the reference (by nothing, when the uncertainty is not known).  Estimated
    errors (``Estimates``) are bold when they exceed the smallest one by no more than its
    fraction ``tolerance``, the accuracy of the estimate."""
    two = isinstance(err, Errors)
    funs = (err.w1, err.l1) if two else (err,)
    lead, ncost = 4, 4                          # columns before the coupled solves, cost columns
    ncol = lead + ncost + len(funs)
    blocks = []
    for scheme, level, dtfac, nx in rows:
        if not blocks or blocks[-1][0] != level:
            blocks.append((level, []))
        blocks[-1][1].append((scheme, dtfac, study.get(scheme, level, dtfac, nx)))
    lines = []
    for level, recs in blocks:
        lab = (labels or {}).get(level, level_name(level, None))
        lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        unc = err.uncertainty(level) if two else None
        cost = [None if r is None else study.cost(r) for _, _, r in recs]
        errs = [None if r is None or r.summary["failed"] else [f(r) for f in funs] for _, _, r in recs]
        best = {k: min((c[k] for c in cost if c is not None), default=None) for k in ("solves", "time", "flops")}
        ebest = [min((e[j] for e in errs if e is not None and e[j] is not None), default=None)
                 for j in range(len(funs))]
        for (scheme, dtfac, r), c, e in zip(recs, cost, errs):
            if r is None:
                lines.append(f"{scheme} & ${tex_dt(dtfac)}$ & \\multicolumn{{{ncol - 2}}}{{c}}{{to be computed}} \\\\")
                continue
            es = []
            for j in range(len(funs)):
                if e is None or e[j] is None:
                    es.append("--")
                    continue
                lim = ebest[j] * (1.0 + err.tolerance) if isinstance(err, Estimates) else \
                    ebest[j] + (unc[j] if unc is not None else 0.0)
                # an error below the last digit shown is written <0.01, not 0.00
                es.append(_bold(f"{100 * e[j]:.2f}" if round(100 * e[j], 2) > 0 else "$<0.01$",
                                bold and round(100 * e[j], 2) <= round(100 * lim, 2)))
            ps = "--" if c["psolves"] == 0 else f"{c['psolves']}"
            cs = _bold(f"{c['solves']}", bold and c["solves"] == best["solves"])
            lines.append(" & ".join(
                [scheme, f"${tex_dt(dtfac)}$", f"{c['steps']}", f"{c['cuts']}", cs, ps,
                 _bold(sig3(c["time"]), bold and sig3(c["time"]) == sig3(best["time"])),
                 _bold(f"${tex_num(c['flops'])}$", bold and tex_num(c["flops"]) == tex_num(best["flops"]))]
                + es) + r" \\")
        if unc is not None:
            lines.append(f"\\multicolumn{{{lead + ncost}}}{{@{{}}l}}{{\\emph{{uncertainty of the reference}}}} & "
                         + " & ".join(f"{100 * u:.2f}" for u in unc) + r" \\")
    return lines


def write_table(study, rows, err, labels=None, err_head=ERR_HEAD, name="table.tex", bold=True):
    """Write the complete tabular of a case to <case folder>/results/<name> and print it.
    err: see table_rows; err_head: header of the error column when err is a function."""
    heads = EST_HEADS if isinstance(err, Estimates) else ERR_HEADS if isinstance(err, Errors) else (err_head,)
    text = "\n".join([table_head(heads)] + table_rows(study, rows, err, labels, bold) + [TABLE_FOOT])
    with open(os.path.join(study.dir, name), "w") as fh:
        fh.write(text + "\n")
    print(text)
    return text


COST_AXES = {"solves": "coupled linear solves", "time": "modelled time [s]", "flops": "floating-point operations"}
EST_YLABEL = r"$\widehat E_W$ [$10^{-2}$]"     # y label of a cost figure with estimated errors


def work_precision(study, panels, err, name, rule=None, height=None, ylabel=r"$E_W$ [$10^{-2}$]",
                   floor=None, measures=("flops",)):
    """Error against cost measures along the time-step sweep of each scheme.

    panels: list of (title, level, nx, {scheme: [dtfac, ...]}), one row of axes each.
    err: function run -> error (Errors.w1 in the test cases with a reference).
    rule: {(level, nx): dtfac} time step of FVC given by the Courant rule (filled marker).
    floor: {(level, nx): value} uncertainty of the reference, drawn as a dotted horizontal line.
    measures: keys of COST_AXES, one column of axes each.  The paper shows the floating-point
    operations only, at the width of a column (the tables give the other two measures);
    measures=("solves", "time", "flops") draws all three at the width of the text.
    Runs for which err returns None (for instance the reference runs) are skipped."""
    plt = setup_style()
    import matplotlib.ticker as mt
    keys = [(k, COST_AXES[k]) for k in measures]
    one = len(keys) == 1
    if height is None:
        height = 1.55 if one else 1.45
    names = list(dict.fromkeys(s for _, _, _, sweeps in panels for s in sweeps))
    # the legend of a column-wide figure holds three schemes in one row, four in two rows of two
    nrow = 2 if one and len(names) > 3 else 1
    top = 0.25 + 0.18 * (nrow - 1)            # height of the legend [in]
    fig, axs = plt.subplots(len(panels), len(keys), figsize=(COLWIDTH if one else TEXTWIDTH,
                                                              height * len(panels) + (0.45 if one else 0.55) + top - 0.25),
                            squeeze=False)
    for i, (title, level, nx, sweeps) in enumerate(panels):
        for scheme, dtfacs in sweeps.items():
            P = []
            for df in dtfacs:
                r = study.get(scheme, level, df, nx)
                if r is None or r.summary["failed"]:
                    continue
                e = err(r)
                if e is None:
                    continue
                P.append(dict(study.cost(r), err=e, df=df))
            st = STYLE[scheme]
            for j, (key, xl) in enumerate(keys):
                ax = axs[i, j]
                ax.loglog([p[key] for p in P], [100 * p["err"] for p in P], color=st["color"], marker=st["marker"],
                          ls=st["ls"], mfc="white", mew=0.8, label=st["label"])
                if scheme == "FVC" and rule is not None:
                    q = [p for p in P if p["df"] == rule[(level, nx)]]
                    ax.loglog([p[key] for p in q], [100 * p["err"] for p in q], color=st["color"],
                              marker=st["marker"], ls="", ms=4)
        for j, (key, xl) in enumerate(keys):
            ax = axs[i, j]
            ax.grid(True, which="both", color="#e6e6e6", lw=0.35)
            ax.set_axisbelow(True)
            if floor is not None and floor.get((level, nx)):
                ax.axhline(100 * floor[(level, nx)], color="#555555", lw=0.7, ls=":")
            ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(mt.NullFormatter())
            if i == len(panels) - 1:
                ax.set_xlabel(xl)
            if j == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False, which="both")
            if j == len(keys) // 2 and title:
                ax.set_title(title, pad=3)
        lo = min(a.get_ylim()[0] for a in axs[i])
        hi = max(a.get_ylim()[1] for a in axs[i])
        for a in axs[i]:
            a.set_ylim(lo, hi)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.tight_layout(h_pad=0.5, w_pad=0.5, rect=(0, 0, 1, 1 - top / fig.get_figheight()))
    # A narrow range needs labels on minor ticks to be readable.  Label them from the bottom up,
    # skipping any tick closer than 0.17 in to a labelled one, so that no two labels overlap.
    for i in range(len(panels)):
        lo, hi = axs[i, 0].get_ylim()
        gap = 0.17 / (axs[i, 0].get_position().height * fig.get_figheight()) * np.log10(hi / lo)
        ya = axs[i, 0].yaxis
        shown = [np.log10(v) for v in ya.get_majorticklocs() if lo <= v <= hi]
        for v in sorted(ya.get_minorticklocs()):
            if lo <= v <= hi and all(abs(np.log10(v) - u) >= gap for u in shown):
                shown.append(np.log10(v))
        for a in axs[i]:
            a.yaxis.set_minor_formatter(mt.FuncFormatter(
                lambda v, _, shown=shown: f"{v:g}" if any(abs(np.log10(v) - u) < 1e-9 for u in shown) else ""))
    labels = list(uniq)
    if nrow == 2 and len(labels) == 4:   # filled by columns: rows 1, 2 / 3, 4
        labels = [labels[0], labels[2], labels[1], labels[3]]
    fig.legend([uniq[l] for l in labels], labels, loc="upper center", ncol=(len(labels) + nrow - 1) // nrow,
               handlelength=2.0 if one else 2.6, columnspacing=1.0 if one else 2.0, bbox_to_anchor=(0.5, 1.0))
    savefig(fig, name)
    plt.close(fig)


CMAP = "cividis"  # sequential and colour-vision-deficiency safe


def plot_matrix(ax, g, S, fractures=True, vmin=0.0, vmax=1.0):
    """Matrix saturation on a 2D grid (Cartesian or triangles), fractures as thin lines."""
    nm = g.n_matrix
    if g.info.get("kind") == "cart":
        im = ax.imshow(np.asarray(S[:nm]).reshape(g.info["ny"], g.info["nx"]), origin="lower",
                       extent=(0, 1, 0, 1), cmap=CMAP, vmin=vmin, vmax=vmax, interpolation="nearest",
                       rasterized=True)
    else:
        im = ax.tripcolor(g.nodes[:, 0], g.nodes[:, 1], g.cells, facecolors=np.asarray(S[:nm]), cmap=CMAP,
                          vmin=vmin, vmax=vmax, rasterized=True, edgecolors="none", linewidth=0)
    if fractures and getattr(g, "frac_edges", None) is not None and len(g.frac_edges):
        from matplotlib.collections import LineCollection
        seg = g.nodes[np.asarray(g.frac_edges)][:, :, :2]
        ax.add_collection(LineCollection(seg, colors="white", linewidths=0.5))
    ax.set_aspect("equal")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    return im


def solution_maps(columns, times, name, time_label=r"$t={:g}$", aspect=1.0):
    """Grid of saturation maps: one row per time, one column per solution.

    columns: list of (title, grid, {time: S}); the same colour scale everywhere.  A column is a
    fifth of the text width, so the figure is included with width=<0.2 nc>\\textwidth.
    aspect: height of a panel over its width (1: the unit square to scale; smaller values
    flatten the panels, for solutions that do not depend on x)."""
    plt = setup_style()
    nr, nc = len(times), len(columns)
    w = min(1.0, 0.2 * nc) * TEXTWIDTH
    H = w / nc * nr * 1.02 * aspect + 0.45
    fig, axs = plt.subplots(nr, nc, figsize=(w, H), squeeze=False)
    im = None
    for j, (title, g, outs) in enumerate(columns):
        for i, t in enumerate(times):
            ax = axs[i, j]
            im = plot_matrix(ax, g, outs[t])
            if aspect != 1.0:
                ax.set_aspect("auto")
            if i == 0:
                ax.set_title(title, pad=3)
            if j == 0:
                ax.set_ylabel(time_label.format(t))
    # margins and colour bar keep their size in inches
    fig.subplots_adjust(left=0.05, right=0.995, top=1 - 0.18 / H, bottom=0.33 / H, wspace=0.04, hspace=0.04)
    cw = 0.32 * TEXTWIDTH / w          # the colour bar keeps its width
    cax = fig.add_axes([0.5 - cw / 2, 0.166 / H, cw, 0.054 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(r"saturation of the heavy phase $S_0$", labelpad=1)
    cb.outline.set_linewidth(0.4)
    savefig(fig, name)
    plt.close(fig)
