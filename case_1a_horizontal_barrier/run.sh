#!/bin/bash
# Activates venv-sys (created by ../install.sh) and runs run.py of this case; arguments are passed on:
#   ./run.sh                 # all runs, as "python run.py"
#   ./run.sh partners        # e.g. a sub-command of run.py (see the docstring of run.py)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -f ../external/venv-sys/bin/activate ] || { echo "run.sh: venv-sys not found; run ../install.sh first" >&2; exit 1; }
source ../external/venv-sys/bin/activate
exec python run.py "$@"
