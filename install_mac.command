#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "=============================================="
echo "  App LoRA vivante — Installation Mac 1 clic"
echo "=============================================="
echo ""

# 1. Trouver Python 3.11+ (Homebrew, python.org ou système)
PY_BIN=""
for candidate in \
  /opt/homebrew/bin/python3.12 \
  /opt/homebrew/bin/python3.11 \
  /opt/homebrew/bin/python3 \
  /usr/local/bin/python3.12 \
  /usr/local/bin/python3.11 \
  "$(command -v python3.12 2>/dev/null || true)" \
  "$(command -v python3.11 2>/dev/null || true)" \
  "$(command -v python3 2>/dev/null || true)"
do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY_BIN="$candidate"
      break
    fi
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "[Erreur] Python 3.11 ou plus récent est requis."
  echo "Installe Python depuis https://www.python.org/downloads/ ou avec : brew install python@3.12"
  read -r -p "Appuie sur Entrée pour fermer..."
  exit 1
fi

echo "[1/4] Python détecté : $PY_BIN ($("$PY_BIN" --version))"

# 2. Créer ou réutiliser .venv
if [ ! -x "$DIR/.venv/bin/python" ]; then
  echo "[2/4] Création de l'environnement virtuel .venv..."
  "$PY_BIN" -m venv "$DIR/.venv"
else
  echo "[2/4] Environnement .venv déjà présent."
fi

# 3. Installer les dépendances (MLX si Apple Silicon, base sinon)
ARCH="$(uname -m)"
echo "[3/4] Installation des paquets Python (architecture : $ARCH)..."
"$DIR/.venv/bin/python" -m pip install --upgrade pip >/dev/null
if [ "$ARCH" = "arm64" ]; then
  "$DIR/.venv/bin/python" -m pip install -r "$DIR/requirements-mac.txt"
else
  "$DIR/.venv/bin/python" -m pip install -r "$DIR/requirements.txt"
fi

# 4. Compiler l'application native App LoRA vivante.app si swiftc est disponible
if [ -x /usr/bin/swiftc ] && [ -f "$DIR/scripts/build_mac_app.py" ]; then
  echo "[4/4] Compilation de l'application Mac native..."
  "$DIR/.venv/bin/python" "$DIR/scripts/build_mac_app.py"
  echo ""
  echo "Installation terminée ! Ouverture d'App LoRA vivante.app..."
  open "$DIR/App LoRA vivante.app"
else
  echo "[4/4] Lancement du studio dans le navigateur..."
  exec "$DIR/.venv/bin/python" "$DIR/studio/server.py" --host 0.0.0.0 --port 8780
fi
