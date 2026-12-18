"""
Télécommande Téléphone (Remote Wi-Fi sécurisé par QR code et code PIN).

Principe de sécurité :
- Par défaut, le Remote est DÉSACTIVÉ : toute requête hors 127.0.0.1 / ::1 reçoit 403.
- L'utilisateur active le Remote depuis son PC/Mac (uniquement depuis localhost).
- Un code PIN à 6 chiffres et un jeton d'appairage sont générés pour la session.
- Le téléphone scanne le QR code SVG -> reçoit un cookie HttpOnly -> pilote tout le Studio.
- Un clic sur « Couper » révoque immédiatement toutes les sessions téléphone.
"""

from __future__ import annotations

import io
import secrets
import socket
import threading
from http.cookies import SimpleCookie
from typing import Any

import segno

LOCAL_ADDRS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def detect_lan_ip() -> str:
    """Détecte l'adresse IP locale Wi-Fi (sans envoyer aucun paquet réseau)."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            sock.close()
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return "127.0.0.1"


def is_localhost(client_ip: str | None) -> bool:
    return (client_ip or "") in LOCAL_ADDRS


def render_qr_svg(url: str) -> str:
    """Génère un QR code SVG vectoriel (viewBox complet, fort contraste) scannable par iOS/Android."""
    qr = segno.make(url, error="m")
    buf = io.BytesIO()
    qr.save(
        buf,
        kind="svg",
        scale=1,
        border=3,
        dark="#07080d",
        light="#ffffff",
        xmldecl=False,
        omitsize=True,
    )
    return buf.getvalue().decode("utf-8")


PIN_PAGE_HTML = """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>App LoRA vivante · Connexion téléphone</title>
  <style>
    html, body {
      margin: 0; height: 100%; background: #07080d; color: #eceef2;
      font-family: -apple-system, BlinkMacSystemFont, sans-serif;
      display: flex; align-items: center; justify-content: center; padding: 20px;
    }
    .card {
      width: 100%; max-width: 340px; padding: 24px 20px; border-radius: 16px;
      background: rgba(16, 18, 28, 0.92); border: 1px solid rgba(255,255,255,0.1);
      display: flex; flex-direction: column; gap: 14px; text-align: center;
    }
    h1 { margin: 0; font-size: 16px; font-weight: 500; color: #e8c7bc; }
    p { margin: 0; font-size: 12.5px; color: #8c92a4; line-height: 1.45; }
    input {
      width: 100%; box-sizing: border-box; text-align: center; letter-spacing: 0.35em;
      font-size: 22px; padding: 12px; border-radius: 10px;
      background: #07080d; color: #fff; border: 1px solid rgba(232,199,188,0.35);
      outline: none;
    }
    button {
      padding: 11px 16px; border-radius: 999px; border: 1px solid rgba(232,199,188,0.45);
      background: rgba(232,199,188,0.16); color: #fff6f2; font-size: 13px; cursor: pointer;
    }
    .err { color: #fda4af; font-size: 12px; min-height: 16px; }
  </style>
</head>
<body>
  <form class="card" id="pin-form">
    <h1>Contrôle téléphone · App LoRA</h1>
    <p>Entre le code PIN à 6 chiffres affiché sur ton PC/Mac (ou scanne le QR code).</p>
    <input id="pin" type="tel" inputmode="numeric" maxlength="6" placeholder="000000" autocomplete="one-time-code" required />
    <button type="submit">Connecter ce téléphone</button>
    <div class="err" id="err"></div>
  </form>
  <script>
    document.getElementById("pin-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const pin = document.getElementById("pin").value.trim();
      const err = document.getElementById("err");
      err.textContent = "";
      try {
        const res = await fetch("/api/remote/auth", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pin })
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          err.textContent = data.error || "Code PIN incorrect.";
          return;
        }
        window.location.href = "/";
      } catch (ex) {
        err.textContent = "Erreur réseau.";
      }
    });
  </script>
</body>
</html>
"""


class RemoteController:
    def __init__(self, port: int, bind_host: str) -> None:
        self.port = int(port)
        self.bind_host = bind_host
        self._lock = threading.Lock()
        self._enabled = False
        self._pin = ""
        self._pair_token = ""
        self._sessions: set[str] = set()
        self._lan_ip = detect_lan_ip()

    @property
    def lan_capable(self) -> bool:
        return self.bind_host in ("0.0.0.0", "::", "")

    def enable(self) -> dict[str, Any]:
        with self._lock:
            self._lan_ip = detect_lan_ip()
            self._enabled = True
            self._pin = f"{secrets.randbelow(1_000_000):06d}"
            self._pair_token = secrets.token_urlsafe(9)
            self._sessions.clear()
        return self.status(include_secret=True)

    def disable(self) -> dict[str, Any]:
        with self._lock:
            self._enabled = False
            self._pin = ""
            self._pair_token = ""
            self._sessions.clear()
        return self.status(include_secret=True)

    def status(self, include_secret: bool = False) -> dict[str, Any]:
        with self._lock:
            enabled = self._enabled
            lan_ip = self._lan_ip
            pin = self._pin
            token = self._pair_token
            paired_count = len(self._sessions)

        base_url = f"http://{lan_ip}:{self.port}/"
        pair_url = f"{base_url}?pair={token}" if (enabled and token) else base_url
        out: dict[str, Any] = {
            "enabled": enabled,
            "lan_capable": self.lan_capable,
            "lan_ip": lan_ip,
            "port": self.port,
            "url": base_url,
            "paired_devices": paired_count,
        }
        if include_secret and enabled:
            out["pin"] = pin
            out["pair_url"] = pair_url
            out["qr_svg"] = render_qr_svg(pair_url)
        return out

    def check_pair_token(self, token: str | None) -> str | None:
        with self._lock:
            if not self._enabled or not token or not self._pair_token:
                return None
            if secrets.compare_digest(token, self._pair_token):
                sid = secrets.token_urlsafe(24)
                self._sessions.add(sid)
                return sid
            return None

    def check_pin(self, pin: str | None) -> str | None:
        with self._lock:
            if not self._enabled or not pin or not self._pin:
                return None
            if secrets.compare_digest(pin.strip(), self._pin):
                sid = secrets.token_urlsafe(24)
                self._sessions.add(sid)
                return sid
            return None

    def is_authorized(self, client_ip: str | None, cookie_header: str | None) -> tuple[bool, bool]:
        """
        Renvoie (allowed, is_local).
        - Localhost est toujours autorisé.
        - Hors localhost : refusé si disabled ; sinon vérifie le cookie de session.
        """
        if is_localhost(client_ip):
            return True, True

        with self._lock:
            if not self._enabled:
                return False, False
            sessions = set(self._sessions)

        if cookie_header:
            jar = SimpleCookie()
            try:
                jar.load(cookie_header)
                morsel = jar.get("lora_remote_sid")
                if morsel and morsel.value in sessions:
                    return True, False
            except Exception:
                pass
        return False, False
