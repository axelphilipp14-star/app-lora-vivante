#!/usr/bin/env python3
"""
Serveur local « App LoRA vivante — Studio 3D Live & Chat Local » :
- Visuel 3D minimaliste et fluide (studio/index.html)
- Mode Replay (outputs/<run>/) ET Mode Live Kaggle (Option B : push -t 900 + SSE logs --follow + download)
- Chat local Apple Silicon MLX résident avec hot-swap d'adaptateur (<100 ms), rank_k SVD,
  mixage multi-adaptateurs, impulsions ||Δh|| en O(r²) et Top-5 probabilités next-token
- Analyse CPU des adaptateurs (SVD, inspection A/B, diff, diagnostic santé, export ZIP)
- Gestionnaire de datasets + boucle Save-from-Chat
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
sys.path.insert(0, str(STUDIO_DIR))

from adapter_analysis import (  # noqa: E402
    analyze_adapter_svd,
    build_export_zip,
    diagnose_run,
    diff_adapters,
    inspect_module_weights,
)
from dataset_manager import (  # noqa: E402
    append_example,
    get_dataset,
    list_datasets,
    save_dataset,
)
from live_trainer import INTENSITY_PRESETS, LiveKaggleTrainer  # noqa: E402
from local_trainer import LocalTrainer  # noqa: E402
from remote_control import PIN_PAGE_HTML, RemoteController, is_localhost  # noqa: E402
import system_engine  # noqa: E402

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_run_name(run_name: str) -> str:
    if not isinstance(run_name, str) or not run_name or not SAFE_NAME_RE.fullmatch(run_name) or ".." in run_name:
        raise ValueError(f"Nom de run invalide : {run_name!r}")
    return run_name


def _resolve_adapter_dir(outputs_dir: Path, run_name: str) -> Path:
    safe_name = _validate_run_name(run_name)
    adapter_dir = outputs_dir / safe_name / "adapter"
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Adaptateur introuvable pour '{safe_name}'.")
    return adapter_dir


def _resolve_kaggle_url(run_dir: Path, run_name: str) -> tuple[str, dict[str, Any] | None]:
    run_meta_path = run_dir / "run_meta.json"
    run_meta: dict[str, Any] | None = None
    if run_meta_path.is_file():
        try:
            loaded = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                run_meta = loaded
                url = loaded.get("kaggle_url")
                if isinstance(url, str) and url.strip():
                    return url.strip(), run_meta
        except Exception:
            pass

    if run_name == "etape1":
        return "https://www.kaggle.com/code/axelphilippe/etape-1-qwen3-1-7b-lora-preuve-du-fil", run_meta
    if run_name == "mission_engineer_doux":
        return "https://www.kaggle.com/code/axelphilippe/app-lora-vivante-mission-engineer-doux", run_meta

    for log_path in sorted(run_dir.glob("app-lora-vivante-*.log")):
        return f"https://www.kaggle.com/code/axelphilippe/{log_path.stem}", run_meta

    return "https://www.kaggle.com/code/axelphilippe/app-lora-vivante-mission-engineer", run_meta


def discover_runs(outputs_dir: Path) -> list[str]:
    if not outputs_dir.is_dir():
        return []
    runs = [p.name for p in outputs_dir.iterdir() if p.is_dir() and (p / "telemetry.jsonl").is_file()]
    runs.sort(key=lambda name: (outputs_dir / name / "telemetry.jsonl").stat().st_mtime, reverse=True)
    return runs


def load_run_bundle(outputs_dir: Path, run_name: str) -> dict[str, Any]:
    safe_name = _validate_run_name(run_name)
    run_dir = outputs_dir / safe_name
    telem_path = run_dir / "telemetry.jsonl"
    if not telem_path.is_file():
        raise FileNotFoundError(f"Télémétrie introuvable : {telem_path}")

    kaggle_url, run_meta = _resolve_kaggle_url(run_dir, safe_name)

    bundle: dict[str, Any] = {
        "run_name": safe_name,
        "meta": {},
        "model_ready": {},
        "steps": [],
        "logits": [],
        "forgetting": [],
        "reversal": [],
        "evals": [],
        "saved": {},
        "done": {},
        "comparison": None,
        "forgetting_v2": None,
        "forgetting_v3": None,
        "reversal_v2": None,
        "has_adapter": (run_dir / "adapter" / "adapter_model.safetensors").is_file(),
        "kaggle_url": kaggle_url,
    }
    if run_meta is not None:
        bundle["run_meta"] = run_meta

    with telem_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = obj.get("event")
            if ev == "meta":
                bundle["meta"] = obj
            elif ev == "model_ready":
                bundle["model_ready"] = obj
            elif ev == "step":
                bundle["steps"].append(obj)
            elif ev == "logits":
                bundle["logits"].append(obj)
            elif ev == "forgetting":
                bundle["forgetting"].append(obj)
            elif ev == "reversal":
                bundle["reversal"].append(obj)
            elif ev == "eval":
                bundle["evals"].append(obj)
            elif ev == "saved":
                bundle["saved"] = obj
            elif ev == "done":
                bundle["done"] = obj

    bundle["steps"].sort(key=lambda x: x.get("step", 0))
    bundle["logits"].sort(key=lambda x: x.get("step", 0))
    bundle["forgetting"].sort(key=lambda x: x.get("step", 0))
    bundle["reversal"].sort(key=lambda x: x.get("step", 0))
    bundle["evals"].sort(key=lambda x: x.get("step", 0))

    for extra_key, fname in (
        ("comparison", "eval_comparison.json"),
        ("forgetting_v2", "forgetting_v2.json"),
        ("forgetting_v3", "forgetting_v3.json"),
        ("reversal_v2", "reversal_v2.json"),
    ):
        ep = run_dir / fname
        if ep.is_file():
            try:
                bundle[extra_key] = json.loads(ep.read_text(encoding="utf-8"))
            except Exception:
                pass

    mac_log = run_dir / "mac_telemetry_received.jsonl"
    if mac_log.is_file():
        delays = []
        with mac_log.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line).get("delay_s")
                    if isinstance(d, (int, float)):
                        delays.append(float(d))
                except Exception:
                    pass
        if delays:
            bundle["latency_stats"] = {
                "count": len(delays),
                "min_s": round(min(delays), 3),
                "avg_s": round(sum(delays) / len(delays), 3),
                "max_s": round(max(delays), 3),
            }

    bundle["diagnostics"] = diagnose_run(bundle)
    return bundle


def build_runs_info(outputs_dir: Path, runs: list[str]) -> list[dict[str, Any]]:
    infos: list[dict[str, Any]] = []
    for run_name in runs:
        try:
            bundle = load_run_bundle(outputs_dir, run_name)
            meta = bundle.get("meta") or {}
            done = bundle.get("done") or {}
            steps_list = bundle.get("steps") or []
            diag = bundle.get("diagnostics") or {}
            num_steps = done.get("total_steps")
            if num_steps is None and steps_list:
                num_steps = max(int(s.get("step", 0)) for s in steps_list)
            if num_steps is None:
                num_steps = meta.get("num_steps", 0)
            infos.append(
                {
                    "name": run_name,
                    "persona_name": str(meta.get("persona_name") or run_name),
                    "steps": int(num_steps or 0),
                    "forgetting_passed": diag.get("forgetting_end"),
                    "forgetting_total": diag.get("forgetting_total"),
                    "health_status": str(diag.get("status") or "unknown"),
                    "has_adapter": bool(bundle.get("has_adapter", False)),
                }
            )
        except Exception:
            infos.append(
                {
                    "name": run_name,
                    "persona_name": run_name,
                    "steps": 0,
                    "forgetting_passed": None,
                    "forgetting_total": None,
                    "health_status": "unknown",
                    "has_adapter": (outputs_dir / run_name / "adapter" / "adapter_model.safetensors").is_file(),
                }
            )
    return infos


STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/scene3d.js": ("scene3d.js", "application/javascript; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/vendor/three.module.min.js": ("vendor/three.module.min.js", "application/javascript; charset=utf-8"),
    "/vendor/three.core.min.js": ("vendor/three.core.min.js", "application/javascript; charset=utf-8"),
    "/vendor/OrbitControls.js": ("vendor/OrbitControls.js", "application/javascript; charset=utf-8"),
}


class EnginePool:
    """
    Garde UN seul moteur `LocalLoraChatEngine` résident en mémoire unifiée et effectue un hot-swap
    d'adaptateur en <100 ms sans jamais recharger le modèle de base 4-bit (~1,05 Go).
    Libère automatiquement la RAM après 5 minutes d'inactivité (watchdog).
    """

    def __init__(
        self,
        outputs_dir: Path,
        idle_timeout_s: float = 300.0,
        watchdog_interval_s: float = 30.0,
    ) -> None:
        self.outputs_dir = outputs_dir
        self._idle_timeout_s = idle_timeout_s
        self._watchdog_interval_s = watchdog_interval_s
        self._lock = threading.Lock()
        self._active_run: str | None = None
        self._engine: Any = None
        self._stop_event = threading.Event()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            name="mlx-idle-watchdog",
            daemon=True,
        )
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(self._watchdog_interval_s):
            unloaded_run: str | None = None
            with self._lock:
                if self._engine is not None and self._engine.unload_if_idle(self._idle_timeout_s):
                    unloaded_run = self._active_run
                    self._engine = None
                    self._active_run = None
            if unloaded_run is not None:
                print(
                    f"[studio] Auto-déchargement MLX ({unloaded_run}) après "
                    f"{int(self._idle_timeout_s)}s d'inactivité (RAM libérée).",
                    flush=True,
                )

    def stop(self) -> None:
        self._stop_event.set()
        self.unload()

    def _resolve_base_model(self, run_name: str, adapter_dir: Path) -> str:
        run_dir = self.outputs_dir / run_name
        meta_p = run_dir / "run_meta.json"
        if meta_p.is_file():
            try:
                rm = json.loads(meta_p.read_text(encoding="utf-8"))
                if rm.get("mlx_model_id"):
                    return str(rm["mlx_model_id"])
                if rm.get("model_id"):
                    return system_engine.resolve_mlx_repo(str(rm["model_id"]))
            except Exception:
                pass
        cfg_p = adapter_dir / "adapter_config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if cfg.get("base_model_name_or_path"):
                    return system_engine.resolve_mlx_repo(str(cfg["base_model_name_or_path"]))
            except Exception:
                pass
        return "mlx-community/Qwen3-1.7B-4bit"

    def get_engine(self, run_name: str) -> Any:
        adapter_dir = _resolve_adapter_dir(self.outputs_dir, run_name)
        hw = system_engine.detect_hardware()
        if hw["local_engine"] == "local_mlx":
            from local_chat import LocalLoraChatEngine  # noqa: E402

            target_base = self._resolve_base_model(run_name, adapter_dir)
            engine_cls = LocalLoraChatEngine
            init_kwargs: dict[str, Any] = {"mlx_model_id": target_base}
        elif hw["local_engine"] == "local_cuda":
            from cuda_chat import CudaLoraChatEngine  # noqa: E402

            target_base = system_engine.resolve_hf_repo(self._resolve_base_model(run_name, adapter_dir))
            engine_cls = CudaLoraChatEngine
            init_kwargs = {"hf_model_id": target_base}
        else:
            raise RuntimeError(
                "Chat local indisponible sans GPU compatible (Mac Apple Silicon MLX ou PC Nvidia CUDA). "
                "Tu peux explorer la 3D, le SVD, le Diff 3D et les réponses Avant/Après dans Labo."
            )

        with self._lock:
            if self._engine is not None and (
                not isinstance(self._engine, engine_cls)
                or getattr(self._engine, "mlx_model_id", None) != target_base
            ):
                self._engine.unload()
                self._engine = None
                self._active_run = None
            if self._engine is None:
                self._engine = engine_cls(adapter_dir, **init_kwargs)
            if self._active_run != run_name or self._engine.status != "ready":
                self._engine.load_or_swap_adapter(adapter_dir)
                self._active_run = run_name
            else:
                self._engine.last_used_ts = time.time()
            return self._engine

    def unload(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.unload()
                self._engine = None
            self._active_run = None

    def status(self, run_name: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._engine is None or self._engine.status == "unloaded":
                return {"status": "unloaded", "active_run": self._active_run, "base_loaded": False}
            info = self._engine.info()
            info["active_run"] = self._active_run
            if run_name and self._active_run != run_name:
                info["adapter_matches_requested"] = False
            else:
                info["adapter_matches_requested"] = True
            return info


def make_handler(
    outputs_dir: Path,
    data_dir: Path,
    pool: EnginePool,
    trainer: LiveKaggleTrainer,
    local_trainer: LocalTrainer,
    remote: RemoteController,
):
    active_backend = {"current": "local"}

    class StudioHandler(BaseHTTPRequestHandler):
        def _client_ip(self) -> str:
            try:
                return str(self.client_address[0])
            except Exception:
                return ""

        def _check_remote_gate(self, parsed, is_post: bool = False) -> tuple[bool, bool]:
            """
            Renvoie (continue_request, is_local_client).
            Si False, la réponse HTTP a déjà été envoyée.
            """
            client_ip = self._client_ip()
            if is_localhost(client_ip):
                return True, True

            # Permet l'appairage via ?pair=<token> (QR code)
            if not is_post and parsed.path in ("/", "/index.html"):
                qs = parse_qs(parsed.query)
                pair_tok = (qs.get("pair") or [""])[0]
                if pair_tok:
                    sid = remote.check_pair_token(pair_tok)
                    if sid:
                        self.send_response(302)
                        self.send_header("Set-Cookie", f"lora_remote_sid={sid}; Path=/; HttpOnly; SameSite=Lax")
                        self.send_header("Location", "/")
                        self.end_headers()
                        return False, False

            # Permet la soumission du code PIN
            if is_post and parsed.path == "/api/remote/auth":
                return True, False

            allowed, is_loc = remote.is_authorized(client_ip, self.headers.get("Cookie"))
            if allowed:
                return True, is_loc

            if not remote.status(include_secret=False)["enabled"]:
                if parsed.path.startswith("/api/"):
                    self._send_json(403, {"error": "Contrôle téléphone désactivé sur le PC/Mac."})
                else:
                    msg = (
                        "<!doctype html><html lang='fr'><meta charset='utf-8'>"
                        "<body style='background:#07080d;color:#eceef2;font-family:-apple-system,sans-serif;"
                        "display:flex;align-items:center;justify-content:center;height:100vh;text-align:center;padding:24px'>"
                        "<div><h2 style='color:#e8c7bc;font-weight:500'>Contrôle téléphone désactivé</h2>"
                        "<p style='color:#8c92a4'>Active « Téléphone (Remote Wi-Fi) » dans l’onglet Entraîner sur ton PC/Mac.</p></div>"
                        "</body></html>"
                    ).encode("utf-8")
                    self._send_bytes(403, msg, "text/html; charset=utf-8")
                return False, False

            if parsed.path.startswith("/api/"):
                self._send_json(401, {"error": "Appairage téléphone requis (code PIN)."})
            else:
                self._send_bytes(200, PIN_PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return False, False

        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            code: int,
            data: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _parse_optional_int(self, val: Any, name: str) -> int | None:
            if val is None or val == "":
                return None
            try:
                return int(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Paramètre entier invalide '{name}' : {val!r}") from exc

        def _parse_optional_float(self, val: Any, name: str) -> float | None:
            if val is None or val == "":
                return None
            try:
                return float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Paramètre numérique invalide '{name}' : {val!r}") from exc

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            ok_gate, is_local = self._check_remote_gate(parsed, is_post=False)
            if not ok_gate:
                return
            if parsed.path in STATIC_ASSETS:
                filename, content_type = STATIC_ASSETS[parsed.path]
                asset_path = STUDIO_DIR / filename
                if not asset_path.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                body = asset_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            qs = parse_qs(parsed.query)

            if parsed.path == "/api/runs":
                runs = discover_runs(outputs_dir)
                self._send_json(200, {"runs": runs, "run_info": build_runs_info(outputs_dir, runs)})
                return

            if parsed.path == "/api/run":
                runs = discover_runs(outputs_dir)
                run_name = (qs.get("name") or [runs[0] if runs else ""])[0]
                if not run_name:
                    self._send_json(404, {"error": "Aucun run trouvé."})
                    return
                try:
                    self._send_json(200, load_run_bundle(outputs_dir, run_name))
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/adapter/svd":
                run_name = (qs.get("run") or [""])[0]
                if not run_name:
                    self._send_json(400, {"error": "Paramètre 'run' requis."})
                    return
                try:
                    adapter_dir = _resolve_adapter_dir(outputs_dir, run_name)
                    self._send_json(200, analyze_adapter_svd(adapter_dir))
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/adapter/module":
                run_name = (qs.get("run") or [""])[0]
                layer_raw = (qs.get("layer") or [""])[0]
                module_name = (qs.get("module") or [""])[0]
                if not run_name or layer_raw == "" or not module_name:
                    self._send_json(400, {"error": "Paramètres 'run', 'layer' et 'module' requis."})
                    return
                try:
                    layer_idx = int(layer_raw)
                    adapter_dir = _resolve_adapter_dir(outputs_dir, run_name)
                    self._send_json(200, inspect_module_weights(adapter_dir, layer_idx, module_name))
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except (ValueError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/adapter/diff":
                run_a = (qs.get("run_a") or [""])[0]
                run_b = (qs.get("run_b") or [""])[0]
                if not run_a or not run_b:
                    self._send_json(400, {"error": "Paramètres 'run_a' et 'run_b' requis."})
                    return
                try:
                    dir_a = _resolve_adapter_dir(outputs_dir, run_a)
                    dir_b = _resolve_adapter_dir(outputs_dir, run_b)
                    self._send_json(200, diff_adapters(dir_a, dir_b))
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/export":
                run_name = (qs.get("run") or [""])[0]
                if not run_name:
                    self._send_json(400, {"error": "Paramètre 'run' requis."})
                    return
                try:
                    safe_name = _validate_run_name(run_name)
                    run_dir = outputs_dir / safe_name
                    bundle = load_run_bundle(outputs_dir, safe_name)
                    zip_bytes = build_export_zip(run_dir, safe_name, bundle)
                    self._send_bytes(
                        200,
                        zip_bytes,
                        content_type="application/zip",
                        extra_headers={
                            "Content-Disposition": f'attachment; filename="{safe_name}_lora.zip"',
                        },
                    )
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/datasets":
                try:
                    self._send_json(200, {"datasets": list_datasets(data_dir)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/dataset":
                dataset_id = (qs.get("id") or [""])[0]
                if not dataset_id:
                    self._send_json(400, {"error": "Paramètre 'id' requis."})
                    return
                try:
                    self._send_json(200, get_dataset(data_dir, dataset_id))
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/train/presets":
                self._send_json(
                    200,
                    {
                        "datasets": list_datasets(data_dir),
                        "intensities": INTENSITY_PRESETS,
                    },
                )
                return

            if parsed.path == "/api/system/hardware":
                force = (qs.get("force") or ["0"])[0] in ("1", "true", "yes")
                hw = system_engine.detect_hardware(force=force)
                hw["is_local_client"] = is_local
                hw["remote"] = remote.status(include_secret=is_local)
                self._send_json(200, hw)
                return

            if parsed.path == "/api/remote/status":
                st = remote.status(include_secret=is_local)
                st["is_local_client"] = is_local
                self._send_json(200, st)
                return

            if parsed.path == "/api/kaggle/status":
                force = (qs.get("force") or ["0"])[0] in ("1", "true", "yes")
                try:
                    self._send_json(200, trainer.get_kaggle_status(force=force))
                except Exception as exc:
                    self._send_json(500, {"connected": False, "error": str(exc)})
                return

            if parsed.path == "/api/train/status":
                since_raw = (qs.get("since_step") or [None])[0]
                since_step = -1
                if since_raw is not None:
                    try:
                        since_step = int(since_raw)
                    except ValueError:
                        self._send_json(400, {"error": "Paramètre since_step invalide"})
                        return
                if local_trainer.is_active():
                    active_backend["current"] = "local"
                elif trainer.snapshot().get("active"):
                    active_backend["current"] = "kaggle"

                if active_backend["current"] == "local":
                    self._send_json(200, local_trainer.status(since_step=since_step))
                else:
                    if since_raw is not None:
                        self._send_json(200, trainer.snapshot_delta(since_step))
                    else:
                        self._send_json(200, trainer.snapshot())
                return

            if parsed.path == "/api/chat/status":
                run_name = (qs.get("run") or [None])[0]
                self._send_json(200, pool.status(run_name))
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            ok_gate, is_local = self._check_remote_gate(parsed, is_post=True)
            if not ok_gate:
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Objet JSON attendu")
            except Exception:
                self._send_json(400, {"error": "JSON invalide"})
                return

            if parsed.path == "/api/remote/auth":
                pin = str(body.get("pin") or "").strip()
                res = remote.check_pin_attempt(pin, client_ip=self._client_ip())
                if not res.get("ok"):
                    code = int(res.get("status_code") or 401)
                    payload = {
                        "ok": False,
                        "error": res.get("error") or "Code PIN incorrect.",
                        "retry_after_s": int(res.get("retry_after_s") or 0),
                    }
                    extra = (
                        {"Retry-After": str(payload["retry_after_s"])}
                        if code == 429 and payload["retry_after_s"] > 0
                        else None
                    )
                    self._send_bytes(
                        code,
                        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                        extra_headers=extra,
                    )
                    return
                sid = res["sid"]
                resp_bytes = json.dumps({"ok": True}).encode("utf-8")
                self._send_bytes(
                    200,
                    resp_bytes,
                    "application/json; charset=utf-8",
                    extra_headers={"Set-Cookie": f"lora_remote_sid={sid}; Path=/; HttpOnly; SameSite=Lax"},
                )
                return

            if parsed.path == "/api/remote/toggle":
                if not is_local:
                    self._send_json(403, {"error": "Le réglage Remote ne peut être modifié que depuis le PC/Mac."})
                    return
                enable_flag = bool(body.get("enabled", False))
                st = remote.enable() if enable_flag else remote.disable()
                st["is_local_client"] = True
                self._send_json(200, st)
                return

            if parsed.path == "/api/models/check":
                model_id = str(body.get("model_id") or "").strip()
                backend = str(body.get("backend") or "local").strip().lower()
                if backend not in ("local", "kaggle"):
                    backend = "local"
                res = system_engine.check_model_eligibility(model_id, backend=backend)
                self._send_json(200, res)
                return

            if parsed.path == "/api/dataset":
                dataset_id = str(body.get("id") or "").strip()
                if not dataset_id:
                    self._send_json(400, {"error": "Champ 'id' requis."})
                    return
                try:
                    saved = save_dataset(data_dir, dataset_id, body)
                    self._send_json(200, saved)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/dataset/append":
                dataset_id = str(body.get("id") or "").strip()
                question = str(body.get("question") or "").strip()
                answer = str(body.get("answer") or "").strip()
                if not dataset_id or not question or not answer:
                    self._send_json(400, {"error": "Champs 'id', 'question' et 'answer' requis."})
                    return
                try:
                    res = append_example(data_dir, dataset_id, question, answer)
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/kaggle/config":
                username = str(body.get("username", "")).strip()
                try:
                    st = trainer.set_username(username)
                    self._send_json(200, st)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/train/stop":
                if local_trainer.is_active():
                    self._send_json(200, local_trainer.stop())
                else:
                    self._send_json(200, {"active": False, "note": "Seul un entraînement local peut être arrêté immédiatement."})
                return

            if parsed.path == "/api/train/start":
                dataset_id = str(body.get("dataset", "mission_engineer")).strip()
                intensity = str(body.get("intensity", "doux")).strip()
                backend = str(body.get("backend", "local")).strip().lower()
                model_id = str(body.get("model_id") or "Qwen/Qwen3-1.7B").strip()
                if backend not in ("local", "kaggle"):
                    self._send_json(400, {"error": f"Moteur inconnu : {backend}"})
                    return
                try:
                    lora_r = self._parse_optional_int(body.get("lora_r"), "lora_r")
                    num_steps = self._parse_optional_int(body.get("num_steps"), "num_steps")
                    learning_rate = self._parse_optional_float(body.get("learning_rate"), "learning_rate")
                    seed = self._parse_optional_int(body.get("seed"), "seed")
                    seed_val = 42 if seed is None else int(seed)
                    target_mode_raw = body.get("target_mode")
                    target_mode = str(target_mode_raw).strip() if target_mode_raw else "all"

                    # Libère la RAM MLX avant le suivi / entraînement
                    pool.unload()
                    if backend == "local":
                        if trainer.snapshot().get("active"):
                            raise RuntimeError("Un entraînement Kaggle est déjà en cours.")
                        active_backend["current"] = "local"
                        st = local_trainer.start(
                            dataset_id=dataset_id,
                            intensity=intensity,
                            lora_r=lora_r or 8,
                            target_mode=target_mode,
                            model_id=model_id,
                            num_steps_override=num_steps,
                            seed=seed_val,
                        )
                    else:
                        if local_trainer.is_active():
                            raise RuntimeError("Un entraînement local est déjà en cours.")
                        active_backend["current"] = "kaggle"
                        st = trainer.start(
                            dataset_name=dataset_id,
                            intensity=intensity,
                            lora_r=lora_r,
                            target_mode=target_mode,
                            num_steps=num_steps,
                            learning_rate=learning_rate,
                            model_id=system_engine.resolve_hf_repo(model_id),
                            seed=seed_val,
                        )
                    self._send_json(200, st)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if parsed.path == "/api/chat/unload":
                pool.unload()
                self._send_json(200, {"status": "unloaded"})
                return

            runs = discover_runs(outputs_dir)
            run_name = str(body.get("run") or (runs[0] if runs else "")).strip()

            if parsed.path == "/api/chat/stream":
                message = str(body.get("message", "")).strip()
                messages = body.get("messages")
                if messages is not None and not isinstance(messages, list):
                    self._send_json(400, {"error": "Le champ 'messages' doit être une liste."})
                    return
                if not message and not messages:
                    self._send_json(400, {"error": "Message vide"})
                    return
                try:
                    alpha_mult = float(body.get("alpha_mult", 1.0))
                    max_tokens = int(body.get("max_tokens", 160))
                    rank_k = self._parse_optional_int(body.get("rank_k"), "rank_k")
                    mix_run = str(body.get("mix_run") or "").strip() or None
                    mix_weight = float(body.get("mix_weight", 0.0))
                    track_impulse = bool(body.get("track_impulse", True))

                    mix_adapter_dir: Path | None = None
                    if mix_run and abs(mix_weight) > 1e-6:
                        mix_adapter_dir = _resolve_adapter_dir(outputs_dir, mix_run)

                    eng = pool.get_engine(run_name)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return

                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except Exception:
                    pass

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()

                try:
                    for chunk in eng.stream_generate(
                        user_message=message,
                        alpha_mult=alpha_mult,
                        max_tokens=max_tokens,
                        rank_k=rank_k,
                        mix_adapter_dir=mix_adapter_dir,
                        mix_weight=mix_weight,
                        messages=messages,
                        track_impulse=track_impulse,
                    ):
                        payload = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        err = f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(err)
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            if parsed.path == "/api/chat":
                message = str(body.get("message", "")).strip()
                messages = body.get("messages")
                if messages is not None and not isinstance(messages, list):
                    self._send_json(400, {"error": "Le champ 'messages' doit être une liste."})
                    return
                if not message and not messages:
                    self._send_json(400, {"error": "Message vide"})
                    return
                try:
                    alpha_mult = float(body.get("alpha_mult", 1.0))
                    max_tokens = int(body.get("max_tokens", 160))
                    rank_k = self._parse_optional_int(body.get("rank_k"), "rank_k")
                    mix_run = str(body.get("mix_run") or "").strip() or None
                    mix_weight = float(body.get("mix_weight", 0.0))

                    mix_adapter_dir: Path | None = None
                    if mix_run and abs(mix_weight) > 1e-6:
                        mix_adapter_dir = _resolve_adapter_dir(outputs_dir, mix_run)

                    eng = pool.get_engine(run_name)
                    res = eng.generate(
                        user_message=message,
                        alpha_mult=alpha_mult,
                        max_tokens=max_tokens,
                        rank_k=rank_k,
                        mix_adapter_dir=mix_adapter_dir,
                        mix_weight=mix_weight,
                        messages=messages,
                    )
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/compare":
                message = str(body.get("message", "")).strip()
                if not message:
                    self._send_json(400, {"error": "Message vide"})
                    return
                try:
                    alpha_custom = float(body.get("alpha_mult", 1.0))
                    max_tokens = int(body.get("max_tokens", 140))
                    rank_k = self._parse_optional_int(body.get("rank_k"), "rank_k")
                    run_b = str(body.get("run_b") or "").strip() or None

                    if run_b and run_b != run_name:
                        eng = pool.get_engine(run_name)
                        res_a = eng.generate(
                            user_message=message,
                            alpha_mult=alpha_custom,
                            max_tokens=max_tokens,
                            rank_k=rank_k,
                        )
                        eng = pool.get_engine(run_b)
                        res_b = eng.generate(
                            user_message=message,
                            alpha_mult=alpha_custom,
                            max_tokens=max_tokens,
                            rank_k=rank_k,
                        )
                        self._send_json(
                            200,
                            {
                                "mode": "run_vs_run",
                                "run_a": run_name,
                                "run_b": run_b,
                                "base": res_a,
                                "lora": res_b,
                                "result_a": res_a,
                                "result_b": res_b,
                            },
                        )
                    else:
                        eng = pool.get_engine(run_name)
                        base_res = eng.generate(
                            user_message=message,
                            alpha_mult=0.0,
                            max_tokens=max_tokens,
                            rank_k=rank_k,
                        )
                        lora_res = eng.generate(
                            user_message=message,
                            alpha_mult=alpha_custom,
                            max_tokens=max_tokens,
                            rank_k=rank_k,
                        )
                        self._send_json(
                            200,
                            {
                                "mode": "base_vs_lora",
                                "run": run_name,
                                "base": base_res,
                                "lora": lora_res,
                            },
                        )
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    return StudioHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="App LoRA vivante — Studio 3D Live & Chat local")
    parser.add_argument("--outputs-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    pool = EnginePool(args.outputs_dir)
    trainer = LiveKaggleTrainer(args.outputs_dir, args.data_dir)
    local_trainer = LocalTrainer(args.outputs_dir, args.data_dir, on_before_start=pool.unload)
    remote = RemoteController(port=args.port, bind_host=args.host)
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(args.outputs_dir, args.data_dir, pool, trainer, local_trainer, remote),
    )
    local_url = f"http://127.0.0.1:{args.port}/"
    print(f"[studio] App LoRA vivante (Local + Kaggle + Remote Wi-Fi) sur {local_url}", flush=True)
    if not args.no_browser:
        webbrowser.open(local_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[studio] Arrêt.", flush=True)
    finally:
        pool.stop()
        server.shutdown()


if __name__ == "__main__":
    main()
