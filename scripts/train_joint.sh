#!/usr/bin/env bash
# lyt1 joint-flow entry. No mode means preflight; optimization is never implicit.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_SH='/data/L202500335/miniconda3/etc/profile.d/conda.sh'
EXPECTED_ENV='/data/L202500335/miniconda3/envs/cyclopeptide'
if [[ ! -r "$CONDA_SH" ]]; then
    printf 'Conda initialization file is unavailable: %s\n' "$CONDA_SH" >&2
    exit 2
fi
source "$CONDA_SH"
conda activate cyclopeptide
if [[ "${CONDA_PREFIX:-}" != "$EXPECTED_ENV" ]]; then
    printf 'Wrong Conda environment: %s\n' "${CONDA_PREFIX:-unset}" >&2
    exit 2
fi
cd -- "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -B "$ROOT/scripts/train_joint.py" "$@"
