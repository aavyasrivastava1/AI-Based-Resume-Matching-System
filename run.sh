#!/usr/bin/env bash
# Auto-creates venv, installs deps if needed, and starts the FastAPI server.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"

if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "==> First run: setting up virtual environment..."
  bash "${ROOT_DIR}/scripts/setup_env.sh"
fi

# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

if ! python -c "import fastapi" &>/dev/null; then
  echo "==> Installing missing dependencies..."
  pip install -r "${ROOT_DIR}/requirements.txt"
fi

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
cd "${ROOT_DIR}"

echo "==> Starting AI Resume Matching API on http://localhost:8000"
echo "    Docs: http://localhost:8000/docs"
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
