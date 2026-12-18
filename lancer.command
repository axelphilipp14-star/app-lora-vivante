#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

PORT=8780
URL="http://127.0.0.1:${PORT}/"

if [ ! -x "$DIR/.venv/bin/python" ]; then
  echo "[App LoRA vivante] Première ouverture : lancement de l'installation automatique..."
  exec "$DIR/install_mac.command"
fi

if [ -d "$DIR/App LoRA vivante.app" ]; then
  open "$DIR/App LoRA vivante.app"
  exit 0
fi

if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then
  echo "[App LoRA vivante] Déjà actif sur ${URL} — ouverture du navigateur..."
  open "$URL"
  exit 0
fi

echo "[App LoRA vivante] Démarrage du studio sur ${URL}..."
exec "$DIR/.venv/bin/python" "$DIR/studio/server.py" --host 0.0.0.0 --port "$PORT"
