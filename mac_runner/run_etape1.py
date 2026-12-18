#!/usr/bin/env python3
"""
Pilote côté Mac pour l'ÉTAPE 1 (preuve du fil — App LoRA vivante) :
- Pousse le kernel privé sur Kaggle T4 via `kaggle kernels push`
- Affiche l'attente éventuelle en file GPU (`queued`)
- Suit les logs en direct via `kaggle kernels logs <id> --follow` (flux SSE officiel, aucun tunnel)
- Mesure le délai entre horodatage émis (Kaggle) et reçu (Mac)
- Sert une page HTML locale en direct (perte, heatmap couches x modules ||DeltaW||, ||A|| vs ||B||, latence, 2 réponses test)
- Récupère l'adaptateur avec `kaggle kernels output`

Sécurité : ne lit ni n'affiche jamais ~/.kaggle/access_token (géré directement par la CLI kaggle).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def resolve_kaggle_bin() -> str:
    venv_bin = Path(sys.executable).parent / "kaggle"
    if venv_bin.is_file():
        return str(venv_bin)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError(
        "CLI 'kaggle' introuvable. Lance ce script avec .venv/bin/python ou installe 'kaggle'."
    )


class SharedState:
    def __init__(self, kernel_id: str, local_log_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._seen_keys: set[tuple[Any, ...]] = set()
        self._local_log_path = local_log_path
        self.data: dict[str, Any] = {
            "kernel_id": kernel_id,
            "kaggle_url": f"https://www.kaggle.com/code/{kernel_id}",
            "version": None,
            "phase": "init",
            "kaggle_status": "",
            "queued_since_utc": None,
            "meta": {},
            "model_ready": {},
            "steps": [],
            "evals": [],
            "saved": {},
            "done": {},
            "downloaded_files": [],
            "latency_samples_s": [],
            "latency_stats": {
                "last_s": None,
                "min_s": None,
                "avg_s": None,
                "max_s": None,
                "count": 0,
            },
            "recent_logs": [],
            "error": None,
        }

    def set_kernel_identity(self, kernel_id: str, version: str | None) -> None:
        with self._lock:
            self.data["kernel_id"] = kernel_id
            self.data["kaggle_url"] = f"https://www.kaggle.com/code/{kernel_id}"
            self.data["version"] = version

    def set_phase(self, phase: str, status_text: str | None = None, error: str | None = None) -> None:
        with self._lock:
            self.data["phase"] = phase
            if status_text is not None:
                self.data["kaggle_status"] = status_text
            if phase == "queued" and self.data["queued_since_utc"] is None:
                self.data["queued_since_utc"] = time.time()
            elif phase != "queued":
                self.data["queued_since_utc"] = None
            if error is not None:
                self.data["error"] = error

    def add_raw_log(self, line: str) -> None:
        with self._lock:
            self.data["recent_logs"].append(line)
            if len(self.data["recent_logs"]) > 80:
                self.data["recent_logs"] = self.data["recent_logs"][-80:]

    def set_downloaded_files(self, files: list[dict[str, Any]]) -> None:
        with self._lock:
            self.data["downloaded_files"] = files

    def ingest_event(self, payload: dict[str, Any], ts_recv: float) -> tuple[bool, float | None]:
        event = payload.get("event")
        dedup_key = (event, payload.get("step"), payload.get("ts_emit_utc"))

        with self._lock:
            if dedup_key in self._seen_keys:
                return False, None
            self._seen_keys.add(dedup_key)

            delay_s: float | None = None
            ts_emit = payload.get("ts_emit_utc")
            if isinstance(ts_emit, (int, float)):
                delay_s = round(ts_recv - float(ts_emit), 3)
                samples = self.data["latency_samples_s"]
                samples.append(delay_s)
                self.data["latency_stats"] = {
                    "last_s": delay_s,
                    "min_s": round(min(samples), 3),
                    "avg_s": round(sum(samples) / len(samples), 3),
                    "max_s": round(max(samples), 3),
                    "count": len(samples),
                }

            enriched = dict(payload)
            enriched["ts_recv_utc"] = ts_recv
            enriched["delay_s"] = delay_s

            if self._local_log_path is not None:
                self._local_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._local_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            if event == "meta":
                self.data["meta"] = enriched
            elif event == "model_ready":
                self.data["model_ready"] = enriched
            elif event == "step":
                self.data["steps"].append(enriched)
                self.data["steps"].sort(key=lambda x: x.get("step", 0))
            elif event == "eval":
                self.data["evals"].append(enriched)
                self.data["evals"].sort(key=lambda x: x.get("step", 0))
            elif event == "saved":
                self.data["saved"] = enriched
            elif event == "done":
                self.data["done"] = enriched

            return True, delay_s

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.data))


def extract_telemetry_json(line: str) -> dict[str, Any] | None:
    idx = line.find("{")
    if idx == -1:
        return None
    candidate = line[idx:].strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("tag") == "etape1_telemetry":
        return obj
    return None


def make_handler(state: SharedState, html_path: Path):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/state":
                body = json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def start_local_server(
    state: SharedState, html_path: Path, host: str, port: int
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(state, html_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def read_kernel_id(kernel_dir: Path) -> str:
    meta_path = kernel_dir / "kernel-metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    kernel_id = meta.get("id", "")
    if not kernel_id or "TON_USERNAME_KAGGLE" in kernel_id:
        raise ValueError(
            "Remplace 'TON_USERNAME_KAGGLE' par ton identifiant Kaggle dans kernel-metadata.json."
        )
    if meta.get("is_private") is not True:
        raise ValueError("Securite : 'is_private' doit rester a true dans kernel-metadata.json.")
    return kernel_id


def get_kernel_status_text(kaggle_bin: str, kernel_id: str) -> str:
    res = subprocess.run(
        [kaggle_bin, "kernels", "status", kernel_id],
        capture_output=True,
        text=True,
        check=False,
    )
    return (res.stdout + " " + res.stderr).strip()


def push_kernel(
    kaggle_bin: str, kernel_dir: Path, accelerator: str | None
) -> tuple[str | None, str | None]:
    cmd = [kaggle_bin, "kernels", "push", "-p", str(kernel_dir)]
    if accelerator:
        cmd.extend(["--accelerator", accelerator])
    print(f"[mac] Execution : {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (res.stdout + "\n" + res.stderr).strip()
    if combined:
        print(f"[kaggle-push] {combined}", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Echec de kaggle kernels push (code {res.returncode}): {combined}")

    # Exemple Kaggle CLI :
    # "Kernel version 2 successfully pushed. Please check progress at https://www.kaggle.com/code/owner/slug"
    m_ver = re.search(r"version\s+(\d+)", combined, re.IGNORECASE)
    m_slug = re.search(r"kaggle\.com/code/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", combined)
    return (m_slug.group(1) if m_slug else None), (m_ver.group(1) if m_ver else None)


def wait_until_running(
    kaggle_bin: str,
    kernel_id: str,
    state: SharedState,
    max_wait_seconds: int = 1800,
    ignore_terminal_for_s: float = 12.0,
) -> str:
    t0 = time.time()
    deadline = t0 + max_wait_seconds
    last_printed = ""
    while time.time() < deadline:
        status_txt = get_kernel_status_text(kaggle_bin, kernel_id)
        lower = status_txt.lower()
        if status_txt != last_printed:
            print(f"[mac] Statut Kaggle : {status_txt}", flush=True)
            last_printed = status_txt

        elapsed = time.time() - t0
        if "queued" in lower:
            state.set_phase("queued", status_text=status_txt)
        elif "running" in lower:
            state.set_phase("streaming", status_text=status_txt)
            return status_txt
        elif ("complete" in lower or "error" in lower or "cancel" in lower) and elapsed < ignore_terminal_for_s:
            # Juste apres un push, Kaggle peut renvoyer pendant quelques secondes le statut de la version precedente
            state.set_phase("starting", status_text=status_txt)
        elif "complete" in lower:
            state.set_phase("streaming", status_text=status_txt)
            return status_txt
        elif "error" in lower or "cancel" in lower:
            state.set_phase("error", status_text=status_txt, error=status_txt)
            return status_txt
        else:
            state.set_phase("starting", status_text=status_txt)

        time.sleep(3)
    return get_kernel_status_text(kaggle_bin, kernel_id)


def follow_logs(
    kaggle_bin: str,
    kernel_target: str,
    kernel_id: str,
    state: SharedState,
    max_wait_seconds: int = 1800,
) -> bool:
    deadline = time.time() + max_wait_seconds
    done_received = False
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"

    while time.time() < deadline and not done_received:
        cmd = [kaggle_bin, "kernels", "logs", kernel_target, "--follow"]
        print(f"[mac] Suivi des logs : {' '.join(cmd)}", flush=True)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            ts_recv = time.time()
            line = raw_line.rstrip("\r\n")
            if not line:
                continue

            payload = extract_telemetry_json(line)
            if payload is None:
                state.add_raw_log(line)
                print(f"[kaggle] {line}", flush=True)
                continue

            is_new, delay_s = state.ingest_event(payload, ts_recv)
            if not is_new:
                continue

            event = payload.get("event")
            delay_txt = f"{delay_s:+.3f}s" if delay_s is not None else "n/a"

            if event == "step":
                dw = payload.get("delta_w_norm", {})
                ab = payload.get("lora_ab_norm", {})
                loss_val = payload.get("loss")
                loss_txt = f"{loss_val:.4f}" if isinstance(loss_val, (int, float)) else "init  "
                print(
                    f"[step {payload.get('step'):02d}] "
                    f"loss={loss_txt} | "
                    f"||dW||={dw.get('total', 0.0):.5f} | "
                    f"||A||={ab.get('a_total', 0.0):.3f} ||B||={ab.get('b_total', 0.0):.4f} | "
                    f"t={payload.get('step_time_s', 0.0):.2f}s | "
                    f"delai={delay_txt}",
                    flush=True,
                )
            elif event == "eval":
                print(
                    f"[eval step {payload.get('step')}] "
                    f"{len(payload.get('answers', []))} reponses recues | delai={delay_txt}",
                    flush=True,
                )
                for idx, qa in enumerate(payload.get("answers", []), start=1):
                    print(f"    Q{idx}: {qa.get('answer', '')}", flush=True)
            else:
                print(f"[{event}] delai={delay_txt} | {payload}", flush=True)

            if event == "done":
                done_received = True

        proc.wait()
        if done_received:
            return True

        status_txt = get_kernel_status_text(kaggle_bin, kernel_id)
        lower = status_txt.lower()
        print(
            f"[mac] Fin du flux logs (code={proc.returncode}). Statut : {status_txt}",
            flush=True,
        )

        if "error" in lower or "cancel" in lower:
            state.set_phase("error", status_text=status_txt, error=status_txt)
            return False
        if "complete" in lower:
            return True

        time.sleep(5)

    return done_received


def wait_for_complete_status(kaggle_bin: str, kernel_id: str, timeout_s: int = 300) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status_txt = get_kernel_status_text(kaggle_bin, kernel_id)
        lower = status_txt.lower()
        if "complete" in lower or "error" in lower or "cancel" in lower:
            return status_txt
        time.sleep(4)
    return get_kernel_status_text(kaggle_bin, kernel_id)


def download_output(kaggle_bin: str, kernel_id: str, output_dir: Path) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [kaggle_bin, "kernels", "output", kernel_id, "-p", str(output_dir), "-o"]
    print(f"[mac] Telechargement sortie : {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    files: list[dict[str, Any]] = []
    for p in sorted(output_dir.rglob("*")):
        if p.is_file() and p.name != "mac_telemetry_received.jsonl":
            files.append(
                {
                    "path": str(p.relative_to(output_dir)),
                    "size_bytes": p.stat().st_size,
                }
            )
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner Mac ETAPE 1 (Kaggle LoRA preuve du fil)")
    parser.add_argument("--kernel-dir", type=Path, default=Path("kaggle_kernel"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/etape1"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--accelerator",
        type=str,
        default="NvidiaTeslaT4",
        help="Accelerateur Kaggle (defaut: NvidiaTeslaT4).",
    )
    parser.add_argument("--skip-push", action="store_true", help="Suit le kernel sans le repousser.")
    parser.add_argument("--no-browser", action="store_true", help="N'ouvre pas automatiquement le navigateur.")
    parser.add_argument(
        "--no-keep-server",
        action="store_true",
        help="Ferme le serveur HTML des la fin du telechargement.",
    )
    args = parser.parse_args()

    kaggle_bin = resolve_kaggle_bin()
    html_path = Path(__file__).resolve().parent / "dashboard.html"
    if not html_path.is_file():
        raise FileNotFoundError(f"Page HTML introuvable : {html_path}")

    kernel_id = read_kernel_id(args.kernel_dir)
    local_log = args.output_dir / "mac_telemetry_received.jsonl"
    if not args.skip_push and local_log.exists():
        local_log.unlink()

    state = SharedState(kernel_id=kernel_id, local_log_path=local_log)
    server = start_local_server(state, html_path, args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[mac] Tableau de bord local : {url}", flush=True)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        version: str | None = None
        if not args.skip_push:
            state.set_phase("pushing")
            pushed_slug, version = push_kernel(kaggle_bin, args.kernel_dir, args.accelerator)
            if pushed_slug:
                kernel_id = pushed_slug
            state.set_kernel_identity(kernel_id, version)
            time.sleep(3)

        status_before_stream = wait_until_running(
            kaggle_bin,
            kernel_id,
            state,
            ignore_terminal_for_s=0.0 if args.skip_push else 15.0,
        )
        if "error" in status_before_stream.lower() or "cancel" in status_before_stream.lower():
            print(f"[mac] Kernel arrete avant execution : {status_before_stream}", file=sys.stderr)
            sys.exit(1)

        # Cibler la version exacte si connue (evite de lire les logs de la version precedente)
        kernel_target = f"{kernel_id}/{version}" if version else kernel_id
        state.set_phase("streaming", status_text=status_before_stream)
        ok = follow_logs(kaggle_bin, kernel_target, kernel_id, state)
        if not ok:
            print("[mac] Le kernel s'est termine sans succes ou avant 'done'.", file=sys.stderr)
            sys.exit(1)

        state.set_phase("waiting_output")
        final_status = wait_for_complete_status(kaggle_bin, kernel_id)
        print(f"[mac] Statut final Kaggle : {final_status}", flush=True)
        if "error" in final_status.lower() or "cancel" in final_status.lower():
            state.set_phase("error", status_text=final_status, error=final_status)
            sys.exit(1)

        state.set_phase("downloading", status_text=final_status)
        files = download_output(kaggle_bin, kernel_id, args.output_dir)
        state.set_downloaded_files(files)
        state.set_phase("completed", status_text=final_status)

        ls = state.snapshot()["latency_stats"]
        print(
            f"[mac] Latence logs (n={ls['count']}): "
            f"min={ls['min_s']}s | moy={ls['avg_s']}s | max={ls['max_s']}s",
            flush=True,
        )
        print("[mac] Fichiers recuperes :", flush=True)
        for f in files:
            mb = f["size_bytes"] / 1e6
            print(f"  - {args.output_dir / f['path']} ({mb:.2f} Mo)", flush=True)

        if not args.no_keep_server:
            print(f"[mac] Serveur HTML actif sur {url} (Ctrl+C pour quitter).", flush=True)
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        print("\n[mac] Arret demande par l'utilisateur.", flush=True)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
