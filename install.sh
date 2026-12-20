#!/bin/bash
# Creates the two Python environments of the code in external/.
#
#   ./install.sh        # both
#   ./install.sh sys    # venv-sys only (all test cases except Case 3)
#   ./install.sh pp     # venv-pp only (Case 3)
#
# venv-sys  the system Python (python3) with its numpy, scipy and matplotlib
#           (--system-site-packages), plus numba and pypardiso.  Debian/Ubuntu:
#           sudo apt install python3-numpy python3-scipy python3-matplotlib python3-venv
# venv-pp   an isolated Python 3.12 with pinned packages and PorePy, cloned into
#           external/porepy and installed in editable mode.
#
# The script can be run again: what exists is kept and only what is missing is installed.
# It never deletes anything; to start over, remove the environment directory by hand.
#
# Environment variables:
#   PYTHON_SYS   Python of venv-sys       (default: python3)
#   PYTHON_PP    Python of venv-pp        (default: python3.12)
#   POREPY_URL   repository of PorePy     (default: https://github.com/pmgbergen/porepy.git)
#   POREPY_REF   commit, tag or branch of PorePy (default: the commit used for the paper)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTERNAL="$HERE/external"
PYTHON_SYS="${PYTHON_SYS:-python3}"
PYTHON_PP="${PYTHON_PP:-python3.12}"
POREPY_URL="${POREPY_URL:-https://github.com/pmgbergen/porepy.git}"
POREPY_REF="${POREPY_REF:-887a5f5eebfa7b18a8d50c137485e0ea1bbe52c9}"

# versions used for the paper
PINNED="numba==0.68.1 llvmlite==0.50.0 pypardiso==0.4.7 mkl==2026.2.2 intel-openmp==2026.2.1
        intel-cmplr-lib-ur==2026.2.1 tbb==2023.2.0 tcmlib==1.6.0 umf==1.2.0"
PINNED_PP="numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 gmsh==4.15.2 meshio==5.3.5 networkx==3.7
           seaborn==0.13.2 shapely==2.2.0 sympy==1.14.0"

what="${1:-all}"
case "$what" in all|sys|pp) ;; *) echo "usage: $0 [all|sys|pp]" >&2; exit 2 ;; esac

die() { echo "install.sh: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 not found. $2"; }

mkdir -p "$EXTERNAL"

# the gmsh executable makes the triangular grids of the 2D cases (not needed for the venvs)
if ! command -v gmsh >/dev/null 2>&1; then
  echo "warning: the gmsh executable is not on the PATH (needed for the triangular grids of the 2D" >&2
  echo "         cases; Debian/Ubuntu: sudo apt install gmsh)" >&2
fi

install_sys() {
  local env="$EXTERNAL/venv-sys"
  need "$PYTHON_SYS" "Install Python 3 or set PYTHON_SYS."
  "$PYTHON_SYS" -c 'import numpy, scipy, matplotlib' 2>/dev/null \
    || die "the system Python lacks numpy, scipy or matplotlib (venv-sys uses the system ones;" \
           "Debian/Ubuntu: sudo apt install python3-numpy python3-scipy python3-matplotlib)"
  echo "== venv-sys: $env"
  [ -x "$env/bin/python" ] || "$PYTHON_SYS" -m venv --system-site-packages "$env"
  "$env/bin/pip" install $PINNED               # keeps the system numpy and scipy
  "$env/bin/python" -c 'import numpy, scipy, matplotlib, numba, pypardiso
print("venv-sys ok: numpy", numpy.__version__, " scipy", scipy.__version__, " numba", numba.__version__)'
}

install_pp() {
  local env="$EXTERNAL/venv-pp" src="$EXTERNAL/porepy"
  need "$PYTHON_PP" "Install it (Debian/Ubuntu: sudo apt install python3.12 python3.12-venv) or set PYTHON_PP."
  need git "Install git."
  echo "== PorePy: $src"
  if [ ! -d "$src/.git" ]; then
    mkdir -p "$src"
    git -C "$src" init -q
    git -C "$src" remote add origin "$POREPY_URL"
    git -C "$src" fetch -q --depth 1 origin "$POREPY_REF"
    git -C "$src" checkout -q FETCH_HEAD
  fi
  echo "   at $(git -C "$src" rev-parse HEAD)"
  echo "== venv-pp: $env"
  [ -x "$env/bin/python" ] || "$PYTHON_PP" -m venv "$env"
  "$env/bin/pip" install $PINNED $PINNED_PP -e "$src"
  "$env/bin/python" -c 'import numpy, scipy, matplotlib, numba, pypardiso, porepy
print("venv-pp ok: numpy", numpy.__version__, " scipy", scipy.__version__, " porepy", porepy.__version__)'
}

[ "$what" = pp ] || install_sys
[ "$what" = sys ] || install_pp
echo "Done.  Next: ./run_all.sh (see README.md)."
