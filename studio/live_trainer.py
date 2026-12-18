"""
Contrôleur d'entraînement Kaggle en direct (Option B) pour le Studio 3D.
- Génère un kernel privé Kaggle T4 à partir du dataset + intensité + overrides (`lora_r`, `target_mode`, `num_steps`, `learning_rate`)
- Dérive un slug Kaggle propre par dataset (`app-lora-vivante-<dataset_slug>`) sans écraser les autres personas
- Lance `kaggle kernels push -t 900`
- Suit la file d'attente (`queued`) puis streame les logs officiels (`kaggle kernels logs --follow`)
- Alimente en direct le Studio 3D (~90 ms de latence, zéro tunnel)
- Enregistre `run_meta.json` et télécharge automatiquement l'adaptateur + télémétrie dans `outputs/<run_name>/`
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "kaggle_kernel"))

from build_persona_kernel import build as build_persona_kernel  # noqa: E402

DATASET_ID_RE = re.compile(r"^[a-z0-9_-]+$")
VALID_LORA_RANKS = (4, 8, 16)
VALID_TARGET_MODES = ("all", "mlp", "attn")
KAGGLE_PUSH_TIMEOUT_S = 900

INTENSITY_PRESETS: dict[str, dict[str, Any]] = {
    "doux": {
        "label": "Doux",
        "learning_rate": 8e-5,
        "num_steps": 60,
        "lora_r": 8,
        "target_mode": "all",
        "note": "Moins de pas, apprentissage plus lent",
    },
    "equilibre": {
        "label": "Équilibré",
        "learning_rate": 1.2e-4,
        "num_steps": 75,
        "lora_r": 8,
        "target_mode": "all",
        "note": "Nombre de pas et taux d'apprentissage intermédiaires",
    },
    "fort": {
        "label": "Fort",
        "learning_rate": 2e-4,
        "num_steps": 90,
        "lora_r": 8,
        "target_mode": "all",
        "note": "Plus de pas et taux d'apprentissage plus élevé",
    },
}


def _slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", norm.lower()).strip("-")
    return slug or "custom"


def build_kernel_identity(dataset_name: str) -> tuple[str, str]:
    """
    Dérive un slug Kaggle unique et propre (`app-lora-vivante-<dataset_slug>`) et un titre associé
    afin qu'un dataset personnalisé n'écrase jamais `mission_engineer`.
    """
    ds_slug = _slugify(dataset_name)
    prefix = "app-lora-vivante-"
    max_tail = max(4, 50 - len(prefix))
    tail = ds_slug[:max_tail].rstrip("-") or "custom"
    slug = f"{prefix}{tail}"
    words = [w.capitalize() for w in tail.split("-") if w]
    title = f"App LoRA Vivante {' '.join(words)}"
    return slug, title


def resolve_kaggle_bin() -> str:
    venv_bin = Path(sys.executable).parent / "kaggle"
    if venv_bin.is_file():
        return str(venv_bin)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError("CLI 'kaggle' introuvable dans .venv/bin ou PATH.")


def fix_sse_utf8(text: str) -> str:
    if "Ã" not in text and "â" not in text and "Å" not in text:
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def extract_telemetry(line: str) -> dict[str, Any] | None:
    line = fix_sse_utf8(line)
    idx = line.find("{")
    if idx == -1:
        return None
    try:
        obj = json.loads(line[idx:].strip())
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("tag") in ("etape1_telemetry", "lora_live_v2"):
        return obj
    return None


SETTINGS_PATH = STUDIO_DIR / "settings.json"
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,48}$")


def load_saved_username() -> str | None:
    if not SETTINGS_PATH.is_file():
        return None
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        val = str(raw.get("kaggle_username") or "").strip()
        return val if USERNAME_RE.match(val) else None
    except Exception:
        return None


def save_username(username: str) -> str:
    clean = str(username or "").strip()
    if not USERNAME_RE.match(clean):
        raise ValueError("Nom d'utilisateur Kaggle invalide (lettres, chiffres, - ou _).")
    payload = {}
    if SETTINGS_PATH.is_file():
        try:
            payload = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    payload["kaggle_username"] = clean
    SETTINGS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return clean


def detect_kaggle_status() -> dict[str, Any]:
    """
    Interroge `kaggle config view` et `kaggle quota` via la CLI officielle.
    Ne lit ni n'affiche jamais ~/.kaggle/access_token ni ~/.kaggle/kaggle.json.
    """
    saved_user = load_saved_username()
    info: dict[str, Any] = {
        "connected": False,
        "username": saved_user,
        "auth_method": None,
        "gpu_used_h": None,
        "gpu_remaining_h": None,
        "gpu_total_h": None,
        "refresh_at": None,
        "error": None,
    }
    try:
        kaggle_bin = resolve_kaggle_bin()
    except FileNotFoundError as exc:
        info["error"] = str(exc)
        return info

    cfg = subprocess.run([kaggle_bin, "config", "view"], capture_output=True, text=True, check=False, timeout=15)
    cfg_txt = (cfg.stdout + "\n" + cfg.stderr).strip()
    m_user = re.search(r"username:\s*([A-Za-z0-9_-]+)", cfg_txt)
    m_auth = re.search(r"auth_method:\s*([A-Za-z0-9_-]+)", cfg_txt)
    if m_user and m_user.group(1).lower() != "none":
        info["username"] = saved_user or m_user.group(1)
    if m_auth and m_auth.group(1).lower() != "none":
        info["auth_method"] = m_auth.group(1)

    q = subprocess.run([kaggle_bin, "quota"], capture_output=True, text=True, check=False, timeout=20)
    q_txt = (q.stdout + "\n" + q.stderr).strip()
    if q.returncode == 0:
        info["connected"] = True
        m_gpu = re.search(
            r"^\s*GPU\s+([0-9.]+)h\s+([0-9.]+)h\s+([0-9.]+)h(?:\s+(\S+))?",
            q_txt,
            re.MULTILINE,
        )
        if m_gpu:
            info["gpu_used_h"] = float(m_gpu.group(1))
            info["gpu_remaining_h"] = float(m_gpu.group(2))
            info["gpu_total_h"] = float(m_gpu.group(3))
            info["refresh_at"] = m_gpu.group(4)
    else:
        info["error"] = q_txt.splitlines()[0] if q_txt else "Connexion Kaggle non vérifiée."
    return info


class LiveKaggleTrainer:
    def __init__(self, outputs_dir: Path, data_dir: Path, username: str | None = None) -> None:
        self.outputs_dir = outputs_dir
        self.data_dir = data_dir
        self._explicit_username = username
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._seen_keys: set[tuple[Any, ...]] = set()
        self._state: dict[str, Any] = self._blank_state()

    @property
    def username(self) -> str:
        saved = load_saved_username()
        if saved:
            return saved
        if self._explicit_username:
            return self._explicit_username
        st = self.get_kaggle_status()
        if st.get("username"):
            return str(st["username"])
        raise RuntimeError(
            "Nom d'utilisateur Kaggle introuvable. Renseigne-le dans Entraîner > Compte Kaggle."
        )

    def set_username(self, username: str) -> dict[str, Any]:
        clean = save_username(username)
        self._explicit_username = clean
        self._status_cache = None
        return self.get_kaggle_status(force=True)

    def get_kaggle_status(self, force: bool = False) -> dict[str, Any]:
        now = time.time()
        if not force and self._status_cache is not None and (now - self._status_cache[0]) < 60.0:
            return dict(self._status_cache[1])
        st = detect_kaggle_status()
        self._status_cache = (now, st)
        return dict(st)

    def _blank_state(self) -> dict[str, Any]:
        return {
            "active": False,
            "run_name": None,
            "dataset_id": None,
            "kernel_id": None,
            "kaggle_url": None,
            "version": None,
            "phase": "idle",  # idle | building | pushing | queued | streaming | downloading | completed | error
            "kaggle_status": "",
            "queued_since_utc": None,
            "preset": None,
            "meta": {},
            "model_ready": {},
            "steps": [],
            "logits": [],
            "forgetting": [],
            "evals": [],
            "saved": {},
            "done": {},
            "latency_stats": {"last_s": None, "min_s": None, "avg_s": None, "max_s": None, "count": 0},
            "error": None,
        }

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state["active"])

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def snapshot_delta(self, since_step: int = -1) -> dict[str, Any]:
        """Retourne l'état complet sauf `steps`, filtré sur `step > since_step`."""
        with self._lock:
            all_steps = self._state["steps"]
            delta_steps = [s for s in all_steps if int(s.get("step", -1)) > since_step]
            snap = {k: v for k, v in self._state.items() if k != "steps"}
            snap["steps"] = delta_steps
            snap["total_steps_received"] = len(all_steps)
            return json.loads(json.dumps(snap))

    def start(
        self,
        dataset_name: str = "mission_engineer",
        intensity: str = "doux",
        *,
        lora_r: int | None = None,
        target_mode: str | None = None,
        num_steps: int | None = None,
        learning_rate: float | None = None,
        model_id: str | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not isinstance(dataset_name, str) or not DATASET_ID_RE.fullmatch(dataset_name):
            raise ValueError(f"Nom de dataset invalide : {dataset_name!r}")
        if intensity not in INTENSITY_PRESETS:
            raise ValueError(f"Intensité inconnue : {intensity}")
        dataset_path = self.data_dir / f"{dataset_name}.json"
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset introuvable : {dataset_path}")

        base_preset = INTENSITY_PRESETS[intensity]
        resolved_r = int(lora_r) if lora_r is not None else int(base_preset["lora_r"])
        if resolved_r not in VALID_LORA_RANKS:
            raise ValueError(f"Rang LoRA invalide : {resolved_r} (attendu : 4, 8 ou 16)")

        resolved_target = str(target_mode or base_preset.get("target_mode", "all")).strip().lower()
        if resolved_target not in VALID_TARGET_MODES:
            raise ValueError(f"Mode cible invalide : {resolved_target} (attendu : all, mlp ou attn)")

        resolved_steps = int(num_steps) if num_steps is not None else int(base_preset["num_steps"])
        if not (1 <= resolved_steps <= 500):
            raise ValueError(f"Nombre de pas invalide : {resolved_steps} (attendu : 1..500)")

        resolved_lr = float(learning_rate) if learning_rate is not None else float(base_preset["learning_rate"])
        if not (0.0 < resolved_lr <= 0.1):
            raise ValueError(f"Taux d'apprentissage invalide : {resolved_lr}")

        effective_preset: dict[str, Any] = {
            **base_preset,
            "key": intensity,
            "lora_r": resolved_r,
            "target_mode": resolved_target,
            "num_steps": resolved_steps,
            "learning_rate": resolved_lr,
            "model_id": (model_id or "Qwen/Qwen3-1.7B").strip(),
            "seed": int(seed),
            "backend": "kaggle",
        }

        with self._lock:
            if self._state["active"]:
                raise RuntimeError("Un entraînement Kaggle est déjà en cours.")
            stamp = datetime.now().strftime("%H%M")
            run_name = f"{dataset_name}_{intensity}_{stamp}"
            self._seen_keys.clear()
            self._state = self._blank_state()
            self._state["active"] = True
            self._state["run_name"] = run_name
            self._state["dataset_id"] = dataset_name
            self._state["phase"] = "building"
            self._state["preset"] = effective_preset

        self._thread = threading.Thread(
            target=self._worker,
            args=(dataset_name, dataset_path, run_name, intensity, effective_preset),
            daemon=True,
        )
        self._thread.start()
        return self.snapshot()

    def _set_phase(self, phase: str, status_text: str | None = None, error: str | None = None) -> None:
        with self._lock:
            self._state["phase"] = phase
            if status_text is not None:
                self._state["kaggle_status"] = status_text
            if phase == "queued" and self._state["queued_since_utc"] is None:
                self._state["queued_since_utc"] = time.time()
            elif phase != "queued":
                self._state["queued_since_utc"] = None
            if error is not None:
                self._state["error"] = error
            if phase in ("completed", "error"):
                self._state["active"] = False

    def _write_run_meta(self, output_dir: Path, run_meta: dict[str, Any]) -> None:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "run_meta.json").write_text(
                json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def _ingest(self, payload: dict[str, Any], ts_recv: float, local_log: Path) -> None:
        ev = payload.get("event")
        key = (ev, payload.get("step"), payload.get("ts_emit_utc"))
        with self._lock:
            if key in self._seen_keys:
                return
            self._seen_keys.add(key)

            delay_s: float | None = None
            ts_emit = payload.get("ts_emit_utc")
            if isinstance(ts_emit, (int, float)):
                delay_s = round(ts_recv - float(ts_emit), 3)
                ls = self._state["latency_stats"]
                n = ls["count"]
                if n == 0:
                    ls.update({"last_s": delay_s, "min_s": delay_s, "avg_s": delay_s, "max_s": delay_s, "count": 1})
                else:
                    avg = (ls["avg_s"] * n + delay_s) / (n + 1)
                    ls.update(
                        {
                            "last_s": delay_s,
                            "min_s": round(min(ls["min_s"], delay_s), 3),
                            "avg_s": round(avg, 3),
                            "max_s": round(max(ls["max_s"], delay_s), 3),
                            "count": n + 1,
                        }
                    )

            enriched = dict(payload)
            enriched["ts_recv_utc"] = ts_recv
            enriched["delay_s"] = delay_s
            local_log.parent.mkdir(parents=True, exist_ok=True)
            with local_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            if ev == "meta":
                self._state["meta"] = enriched
            elif ev == "model_ready":
                self._state["model_ready"] = enriched
            elif ev == "step":
                self._state["steps"].append(enriched)
                self._state["steps"].sort(key=lambda x: x.get("step", 0))
            elif ev == "logits":
                self._state["logits"].append(enriched)
                self._state["logits"].sort(key=lambda x: x.get("step", 0))
            elif ev == "forgetting":
                self._state["forgetting"].append(enriched)
                self._state["forgetting"].sort(key=lambda x: x.get("step", 0))
            elif ev == "eval":
                self._state["evals"].append(enriched)
                self._state["evals"].sort(key=lambda x: x.get("step", 0))
            elif ev == "saved":
                self._state["saved"] = enriched
            elif ev == "done":
                self._state["done"] = enriched

    def _worker(
        self,
        dataset_name: str,
        dataset_path: Path,
        run_name: str,
        intensity: str,
        preset: dict[str, Any],
    ) -> None:
        try:
            kaggle_bin = resolve_kaggle_bin()
            kernel_dir = PROJECT_ROOT / "kaggle_kernel_persona"
            output_dir = self.outputs_dir / run_name
            output_dir.mkdir(parents=True, exist_ok=True)
            local_log = output_dir / "mac_telemetry_received.jsonl"

            slug, title = build_kernel_identity(dataset_name)
            build_persona_kernel(
                dataset_path=dataset_path,
                out_dir=kernel_dir,
                username=self.username,
                title=title,
                slug=slug,
                num_steps=int(preset["num_steps"]),
                learning_rate=float(preset["learning_rate"]),
                lora_r=int(preset["lora_r"]),
                target_mode=str(preset["target_mode"]),
                model_id=str(preset.get("model_id") or "Qwen/Qwen3-1.7B"),
                seed=int(preset.get("seed", 42)),
            )

            self._set_phase("pushing")
            res = subprocess.run(
                [
                    kaggle_bin,
                    "kernels",
                    "push",
                    "-p",
                    str(kernel_dir),
                    "-t",
                    str(KAGGLE_PUSH_TIMEOUT_S),
                    "--accelerator",
                    "NvidiaTeslaT4",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            combined = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode != 0:
                raise RuntimeError(f"Échec push Kaggle : {combined}")

            m_slug = re.search(r"kaggle\.com/code/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", combined)
            m_ver = re.search(r"version\s+(\d+)", combined, re.IGNORECASE)
            kernel_id = m_slug.group(1) if m_slug else f"{self.username}/{slug}"
            version = m_ver.group(1) if m_ver else None
            kaggle_url = f"https://www.kaggle.com/code/{kernel_id}"

            run_meta = {
                "kaggle_url": kaggle_url,
                "kernel_id": kernel_id,
                "version": version,
                "dataset_id": dataset_name,
                "intensity": intensity,
                "lora_r": int(preset["lora_r"]),
                "target_mode": str(preset["target_mode"]),
                "num_steps": int(preset["num_steps"]),
                "learning_rate": float(preset["learning_rate"]),
            }
            self._write_run_meta(output_dir, run_meta)

            with self._lock:
                self._state["kernel_id"] = kernel_id
                self._state["kaggle_url"] = kaggle_url
                self._state["version"] = version

            time.sleep(3)
            t0_wait = time.time()
            while time.time() - t0_wait < 1800:
                st = subprocess.run(
                    [kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True, check=False
                )
                txt = (st.stdout + " " + st.stderr).strip()
                low = txt.lower()
                if "queued" in low:
                    self._set_phase("queued", status_text=txt)
                elif "running" in low:
                    self._set_phase("streaming", status_text=txt)
                    break
                elif ("complete" in low or "error" in low or "cancel" in low) and (time.time() - t0_wait) < 15.0:
                    self._set_phase("pushing", status_text=txt)
                elif "complete" in low:
                    self._set_phase("streaming", status_text=txt)
                    break
                elif "error" in low or "cancel" in low:
                    raise RuntimeError(f"Run Kaggle interrompu : {txt}")
                time.sleep(3)

            target = f"{kernel_id}/{version}" if version else kernel_id
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            done_seen = False
            deadline = time.time() + 1800

            while time.time() < deadline and not done_seen:
                proc = subprocess.Popen(
                    [kaggle_bin, "kernels", "logs", target, "--follow"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                assert proc.stdout is not None
                for raw in proc.stdout:
                    ts_recv = time.time()
                    payload = extract_telemetry(raw.rstrip("\r\n"))
                    if payload is None:
                        continue
                    self._ingest(payload, ts_recv, local_log)
                    if payload.get("event") == "done":
                        done_seen = True
                proc.wait()
                if done_seen:
                    break
                st = subprocess.run(
                    [kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True, check=False
                )
                low = (st.stdout + " " + st.stderr).lower()
                if "error" in low or "cancel" in low:
                    raise RuntimeError(f"Erreur Kaggle : {st.stdout.strip()}")
                if "complete" in low:
                    break
                time.sleep(4)

            # Attente COMPLETE + téléchargement adaptateur
            self._set_phase("downloading")
            for _ in range(75):
                st = subprocess.run(
                    [kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True, check=False
                )
                low = (st.stdout + " " + st.stderr).lower()
                if "complete" in low:
                    break
                if "error" in low or "cancel" in low:
                    raise RuntimeError(f"Erreur finale Kaggle : {st.stdout.strip()}")
                time.sleep(4)

            dl = subprocess.run(
                [kaggle_bin, "kernels", "output", kernel_id, "-p", str(output_dir), "-o"],
                capture_output=True,
                text=True,
                check=False,
            )
            if dl.returncode != 0:
                raise RuntimeError(f"Échec téléchargement sortie : {dl.stdout} {dl.stderr}")

            # Réécrit `run_meta.json` après téléchargement pour garantir sa présence
            self._write_run_meta(output_dir, run_meta)
            self._set_phase("completed", status_text="KernelWorkerStatus.COMPLETE")
        except Exception as exc:
            self._set_phase("error", error=str(exc))
