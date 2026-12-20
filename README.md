# Finite volume–characteristics method (FVC)

Code of the paper

> E. Ballini, *A finite volume–characteristics method for buoyancy-driven two-phase flow in
> fractured porous media*.

It contains the method and the scripts that reproduce the results of all its test cases: the
runs, the tables, the figures and the numbers quoted in the text.

FVC is compared with two fully implicit schemes of Ballini et al. (2024), PPU (phase-potential
upwinding) and HU-B24 (hybrid upwinding), and with GOD, a fully implicit scheme with the Godunov
flux, which also computes the reference solutions.

PPU and HU-B24 are **re-implementations** inside this code. They differ from the original
implementation in two points: PPU uses two-point transmissibilities instead of a multi-point
approximation, and the change of the saturation in one Newton iteration is limited to 0.2.

## Requirements

- Linux on x86-64 (the 3D case uses the MKL PARDISO solver through `pypardiso`).
- Python 3 with `numpy`, `scipy`, `matplotlib` and `venv` from the system, for the 2D cases.
- Python 3.12 and `git`, for the 3D case (PorePy makes its grids).
- The `gmsh` executable, for the triangular grids.
- LaTeX for the text of the figures (Debian/Ubuntu: `texlive-latex-extra cm-super dvipng`).
- About 4 GB of disk space, mostly for the Python environments.

## Installation

```bash
./install.sh
```

creates two environments in `external/`: `venv-sys` (system Python with its `numpy`, `scipy` and
`matplotlib`, plus `numba`) for the 2D cases, and `venv-pp` (Python 3.12 with pinned packages and
PorePy) for Case 3. `./install.sh sys` or `./install.sh pp` creates only one of them.

## Reproducing the results

```bash
./run_all.sh              # everything
./run_all.sh 1a 1b        # some test cases: 0 1a 1b 1c 2a 2b 3
./run_all.sh method       # figures and studies of method/ (needs all test cases)
```

Every script prints what it computes; keep the output (`./run_all.sh | tee run.out`) to compare
the numbers with the text. Figures are written to `figures/`, tables to `results/table.tex` of
each case. A run that is already stored in `results/` is not computed again, so an interrupted
computation can be started again.

Approximate times on one core:

| test case | folder | time |
|---|---|---|
| 0, homogeneous column | `case_0_homogeneous_column/` | under 1 min |
| 1a, horizontal barrier | `case_1a_horizontal_barrier/` | 2 min |
| 1b, vertical fracture | `case_1b_vertical_fracture/` | 1 h |
| 1c, inclined barrier | `case_1c_inclined_barrier/` | 1 h |
| 2a, fracture network | `case_2a_fracture_network/` | 9 h |
| 2b, lock exchange | `case_2b_lock_exchange/` | 8 h |
| 3, three-dimensional network | `case_3_network_3d/` | 3 h, plus the reference solution |

The reference solution of Case 3 is by far the longest run: about 12 hours with 12 threads and
3 GB of memory. Set the number of threads with `REF_THREADS`:

```bash
REF_THREADS=12 ./run_all.sh 3
```

## Where each result comes from

A script runs from its own folder, with `external/venv-sys/bin/python` (`external/venv-pp` for
Case 3). In every case folder, `run.py` computes the runs and `post.py` writes the table and the
figures of the case.

| result of the paper | script | needs |
|---|---|---|
| figure of the flux function | `method/fig_flux_function.py` | – |
| domains of the 2D cases | `method/fig_cases.py` | – |
| Case 0: table and figures | `case_0.../post.py` | `run.py` |
| table of the validation of the error estimate | `method/estimates.py validation` | Case 0 |
| check of the error estimate against exact solutions | `method/estimates.py exact` | Cases 0, 1a |
| Case 1a: table, figures, drained fraction | `case_1a.../post.py` | `run.py` |
| Cases 1b, 1c: tables and cost figures | `post.py` of the case | `run.py`, `run.py partners` |
| saturation maps of Cases 1a–1c | `method/fig_case1_maps.py` | Cases 1a, 1b, 1c |
| Cases 2a, 2b: tables and figures | `post.py` of the case | `run.py reference`, `run.py partners` |
| observed orders and estimates of Cases 1b–2b | `post.py check` of the case | as above |
| Case 3: table and figures | `case_3_network_3d/post.py` | `make_grids.py`, `run.py`, `run.py s1p4`, `run.py reference` |
| Case 3: numbers of the text | `case_3_network_3d/post.py compare` | also `run.py ablation` |
| table of the ablation study | `method/ablation.py` | Cases 1a, 1b, 1c, 2a |
| cost over all time steps | `method/sweeps.py`, `method/savings.py` | all cases |
| change of mass and volume | `method/conservation.py` | all cases |
| time-step rule, limit on the Newton update | `method/validation.py` | Cases 1b, 1c, 2a, 2b |
| unequal viscosities | `method/viscosity.py` | – |

## What to expect when comparing

- The paper used Python 3.14 with `numpy` 2.3.5, `scipy` 1.16.3 and `matplotlib` 3.10.7 for the
  2D cases, `gmsh` 4.14.0 for the triangular grids, and the versions pinned in `install.sh` for
  Case 3. Other versions can change the grids, and with them iteration counts and errors.
- The *modelled time* and the *operations* of a run are its counts (coupled solves, pressure
  solves, transport sweeps) times the unit costs of the grid, stored in `results/units.json`.
  These files hold the measurements of the paper, so the tables do not depend on your machine.
  Delete them to measure the unit costs again (on an otherwise idle machine).

## The method in the code

`src/fvc.py` is the method. One time step, `fvc.step`, has three stages:

```python
xs = newton(model, x, dt, x, kmax=1)                  # prediction: one Newton iteration -> S*
p = pressure_solve(model, p_old, p*, S*, dt, tol)     # pressure and total fluxes at S*
q, G, Ga, Gb, two = frozen_fluxes(model, (p, S*))
S = transport(model, S_old, q, G, Ga, Gb, two, dt)    # Riemann fluxes, local time steps
```

## Layout

| path | content |
|---|---|
| `src/fvc.py`, `src/lts.py` | the method; `lts.py` is its transport loop compiled with Numba (same results to the last bit; `HU_NUMBA=0` selects the NumPy loop) |
| `src/sim.py`, `fluxes.py`, `dual.py` | fully implicit schemes, pressure solve, numerical fluxes, exact Jacobians and operation counts |
| `src/mesh.py`, `pp_convert.py` | grids of the mixed-dimensional model as a graph of cells and connections |
| `src/paperlib.py` | runs and their storage, unit costs, time-step rule, errors, error estimates, tables, figure style |
| `src/cases.py`, `cases2.py` | data of the test cases (2D; 3D) |
| `src/exact.py` | exact solutions of Cases 0 and 1a |
| `src/wasserstein.py`, `analysis.py`, `tetoverlap.py` | Wasserstein distance; projection between grids |
| `src/linsolve.py` | direct solvers with operation counts |

## License

[MIT No Attribution](LICENSE) (MIT-0). Use the code as you like; no attribution is required.
It comes without any warranty, and the author takes no responsibility for it.
