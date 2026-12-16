#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "Creando entorno virtual con uv..."
    uv venv
    uv pip install -r <(python3 -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))")
fi

echo "Iniciando Gestor de Modelos IA en http://127.0.0.1:8765 ..."
exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8765 --reload
