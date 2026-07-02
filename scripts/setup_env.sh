#!/usr/bin/env bash
# Creates and activates a virtual environment, then installs dependencies.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON="${PYTHON:-python3}"

echo "==> Project root: ${ROOT_DIR}"

if ! command -v "${PYTHON}" &>/dev/null; then
  echo "Error: ${PYTHON} not found. Install Python 3.10+ and retry." >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "==> Creating virtual environment at .venv"
  "${PYTHON}" -m venv "${VENV_DIR}"
else
  echo "==> Virtual environment already exists"
fi

# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

echo "==> Upgrading pip"
pip install --upgrade pip setuptools wheel

echo "==> Installing dependencies"
pip install -r "${ROOT_DIR}/requirements.txt"

if [[ ! -f "${ROOT_DIR}/.env" ]]; then
  cp "${ROOT_DIR}/.env.example" "${ROOT_DIR}/.env"
  echo "==> Created .env from .env.example"
fi

echo ""
echo "Environment ready. Activate with:"
echo "  source .venv/bin/activate"
echo ""
echo "Start the API:"
echo "  ./run.sh"
