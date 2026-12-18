#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "=============================================="
echo "  App LoRA vivante — Installation Linux"
echo "=============================================="
echo ""

PY_BIN=""
for candidate in python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY_BIN="$(command -v "$candidate")"
      break
    fi
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "[Erreur] Python 3.11 ou plus récent est requis."
  exit 1
fi

echo "[1/4] Python détecté : $PY_BIN ($("$PY_BIN" --version))"

if [ ! -x "$DIR/.venv/bin/python" ]; then
  echo "[2/4] Création de .venv..."
  "$PY_BIN" -m venv "$DIR/.venv"
else
  echo "[2/4] .venv déjà présent."
fi

"$DIR/.venv/bin/python" -m pip install --upgrade pip >/dev/null

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "[3/4] GPU Nvidia détecté : installation PyTorch CUDA + LoRA local..."
  "$DIR/.venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  "$DIR/.venv/bin/python" -m pip install -r "$DIR/requirements-cuda.txt"
else
  echo "[3/4] Installation légère (mode Kaggle T4 + 3D + Labo)..."
  "$DIR/.venv/bin/python" -m pip install -r "$DIR/requirements.txt"
fi

echo "[4/4] Démarrage d'App LoRA vivante sur http://127.0.0.1:8780/ ..."
exec "$DIR/.venv/bin/python" "$DIR/studio/server.py" --host 0.0.0.0 --port 8780
