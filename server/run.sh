#!/usr/bin/env bash
# Use a dedicated virtual environment and private run directory.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
exec "${PYTHON:-python3}" -u -m llmr "$@"
