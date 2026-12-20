#!/bin/bash
# Reproduces the tables, figures and numbers of the paper (see README.md).  Run ./install.sh
# first.  A run that is already stored is not computed again, so the script can be interrupted
# and started again.
#
#   ./run_all.sh               # everything
#   ./run_all.sh 1a 1b         # some test cases: 0 1a 1b 1c 2a 2b 3
#   ./run_all.sh method        # figures and studies of method/ (needs all test cases)
#
# One process with one thread.  REF_THREADS sets the threads of the reference solution of
# Case 3, the longest run (default 1).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
REF_THREADS="${REF_THREADS:-1}"
PY="$ROOT/external/venv-sys/bin/python"     # 2D cases
PP="$ROOT/external/venv-pp/bin/python"      # Case 3
[ -x "$PY" ] || { echo "run_all.sh: venv-sys not found; run ./install.sh first" >&2; exit 1; }

step() {   # step <python> <script> [arguments]: run a script in its folder
  local py="$1" script="$2"
  shift 2
  echo "== $script $* ($(date '+%F %T'))"
  (cd "$(dirname "$script")" && "$py" "$(basename "$script")" "$@")
}

case_0() {
  step "$PY" case_0_homogeneous_column/run.py
  step "$PY" case_0_homogeneous_column/post.py
}

case_1a() {
  step "$PY" case_1a_horizontal_barrier/run.py
  step "$PY" case_1a_horizontal_barrier/post.py
}

case_with_partners() {   # <folder> [argument of the first run.py]
  step "$PY" "$1/run.py" "${@:2}"
  step "$PY" "$1/run.py" partners
  step "$PY" "$1/post.py"
  step "$PY" "$1/post.py" check
}

case_1b() { case_with_partners case_1b_vertical_fracture; }
case_1c() { case_with_partners case_1c_inclined_barrier; }
case_2a() { case_with_partners case_2a_fracture_network reference; }
case_2b() { case_with_partners case_2b_lock_exchange reference; }

case_3() {
  [ -x "$PP" ] || { echo "run_all.sh: venv-pp not found; run ./install.sh first" >&2; exit 1; }
  local g
  for g in s2 s1p4 L1; do
    if [ ! -f "meshes_pp/case3_$g.npz" ]; then
      step "$PP" case_3_network_3d/make_grids.py
      break
    fi
  done
  step "$PP" case_3_network_3d/run.py
  step "$PP" case_3_network_3d/run.py s1p4
  step "$PP" case_3_network_3d/run.py ablation
  OMP_NUM_THREADS="$REF_THREADS" MKL_NUM_THREADS="$REF_THREADS" step "$PP" case_3_network_3d/run.py reference
  step "$PP" case_3_network_3d/post.py
  step "$PP" case_3_network_3d/post.py compare
}

method() {
  step "$PY" method/fig_flux_function.py
  step "$PY" method/fig_cases.py
  step "$PY" method/fig_case1_maps.py
  step "$PY" method/estimates.py exact
  step "$PY" method/estimates.py validation
  step "$PY" method/ablation.py
  step "$PY" method/sweeps.py
  step "$PY" method/savings.py
  step "$PY" method/conservation.py
  step "$PY" method/validation.py
  step "$PY" method/viscosity.py
}

[ $# -gt 0 ] || set -- 0 1a 1b 1c 2a 2b 3 method
for what in "$@"; do
  case "$what" in
    0|1a|1b|1c|2a|2b|3) "case_$what" ;;
    method) method ;;
    *) echo "usage: $0 [0 1a 1b 1c 2a 2b 3 method]" >&2; exit 2 ;;
  esac
done
echo "== done ($(date '+%F %T'))"
