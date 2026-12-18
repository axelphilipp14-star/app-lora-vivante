#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

PORT=8780
URL="http://127.0.0.1:${PORT}/"

if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then
  echo "[App LoRA vivante] Déjà actif sur ${URL} — ouverture du navigateur..."
  open "$URL"
  exit 0
fi

if [ ! -x "$DIR/.venv/bin/python" ]; then
  echo "[App LoRA vivante] Erreur : .venv/bin/python introuvable dans $DIR"
  read -r -p "Appuyez sur Entrée pour fermer..."
  exit 1
fi

echo "[App LoRA vivante] Démarrage du studio sur ${URL}..."
exec "$DIR/.venv/bin/python" "$DIR/studio/server.py" --port "$PORT"
