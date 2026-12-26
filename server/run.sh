#!/usr/bin/env bash
# Default university workflow. First imports previous summaries and runs only regression.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
if [[ ${1:-} == "first" ]]; then
    [[ $# == 1 ]] || { echo 'Use first alone. No prediction or profiling stages will run.' >&2; exit 2; }
    base=${ITHRA_HOME:-"$HOME/Mais/Ithra_Server"}
    [[ -d "$base" ]] || { echo 'Set ITHRA_HOME to the private study directory.' >&2; exit 2; }
    if [[ -z ${ITHRA_DATA:-} ]]; then
        mapfile -d '' -t cases < <(find -L "$base/input" -maxdepth 1 -type f ! -name '~$*' \
          \( -iname '*Case Level Data*.xlsx' -o -iname 'Ithra_Original_Data*.xlsx' \
          -o -iname 'cases.xlsx' \) -print0)
        if (( ${#cases[@]} != 1 )); then
            echo 'Expected one case workbook in input. Set ITHRA_DATA to the exact path.' >&2
            exit 2
        fi
        export ITHRA_DATA="${cases[0]}"
    fi
    prior=${ITHRA_UCLA_PRIOR:-}
    if [[ -z "$prior" && -d "$base/ucla-32787" ]]; then
        mapfile -d '' -t archives < <(find "$base/ucla-32787" -maxdepth 3 -type f \
            -name 'Ithra_UCLA_32787.zip' -print0)
        if (( ${#archives[@]} > 1 )); then
            echo 'Multiple previous UCLA archives. Set ITHRA_UCLA_PRIOR to one verified file.' >&2
            exit 2
        fi
        prior=${archives[0]:-}
    fi
    extra=()
    if [[ -n "$prior" ]]; then
        extra=(--prior "$prior")
    else
        echo 'No previous UCLA ZIP selected. Only the new UCLA-outcome regressions will run.'
    fi
    set -- run --stages association statistics --validation both --weights both \
        --output "${ITHRA_XAI_ROOT:-$base/llmr-xai/statistics}" "${extra[@]}"
fi
exec "${PYTHON:-python3}" -u -m llmr "$@"
