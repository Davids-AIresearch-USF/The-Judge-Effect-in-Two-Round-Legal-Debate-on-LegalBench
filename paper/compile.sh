#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -f /apps/anaconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /apps/anaconda3/etc/profile.d/conda.sh
fi

if command -v conda >/dev/null 2>&1; then
  conda activate flairs_tex >/dev/null 2>&1 || true
fi

if ! command -v tectonic >/dev/null 2>&1; then
  echo "ERROR: tectonic not found. Install via:" >&2
  echo "  conda create -y -n flairs_tex -c conda-forge chktex tectonic" >&2
  echo "  conda activate flairs_tex" >&2
  exit 2
fi

mkdir -p paper/build
tectonic -X compile paper/paper.tex --outdir paper/build
echo "[ok] wrote paper/build/paper.pdf"

