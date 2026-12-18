"""
Entraînement LoRA en direct sur la machine locale de l'utilisateur (sans Kaggle) :
- PC Windows/Linux avec GPU Nvidia (local_cuda) : PyTorch + PEFT en sous-processus,
  télémétrie JSON temps réel sur stdout (< 5 ms).
- Mac Apple Silicon (local_mlx) : MLX 4-bit natif sur GPU Metal, masquage strict
  prompt/réponse, calcul exact O(d r^2) de ||ΔW|| par couche et par module,
  export double adapter_mlx/ + adapter/ (format PEFT pour SVD, Microscope A/B et Diff 3D).
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from safetensors.numpy import save_file as save_safetensors_np

import system_engine
from live_trainer import INTENSITY_PRESETS, _slugify

TARGET_MODE_LABELS: dict[str, str] = {
    "all": "Tout (MLP + Attention)",
    "mlp": "MLP seul",
    "attn": "Attention seule",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TELEMETRY_TAG = "lora_live_v2"

TARGET_MODULE_LISTS: dict[str, list[str]] = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

MLX_TARGET_KEYS: dict[str, set[str]] = {
    "all": {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    },
    "mlp": {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"},
    "attn": {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"},
}

MOD_TO_BLOCK: dict[str, str] = {
    "q_proj": "self_attn",
    "k_proj": "self_attn",
    "v_proj": "self_attn",
    "o_proj": "self_attn",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
}


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s or "").lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _match_expected(answer: str, expected_any: list[str]) -> bool:
    norm_ans = _norm_text(answer)
    for exp in expected_any:
        norm_exp = _norm_text(exp).strip()
        if not norm_exp:
            continue
        if len(norm_exp) <= 3:
            if re.search(rf"(?<!\w){re.escape(norm_exp)}(?!\w)", norm_ans):
                return True
        else:
            if norm_exp in norm_ans:
                return True
    return False


def _format_chat_prompt(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            except Exception:
                pass
    parts = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    if add_generation_prompt:
        parts.append("Assistant:")
    return "\n".join(parts)


class LocalTrainer:
    """Pilote un entraînement LoRA local (MLX Apple Silicon ou CUDA Nvidia) avec le même contrat API que LiveKaggleTrainer."""

    def __init__(
        self,
        outputs_dir: Path,
        data_dir: Path,
        on_before_start: Callable[[], None] | None = None,
    ) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.data_dir = Path(data_dir)
        self.on_before_start = on_before_start

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._subproc: subprocess.Popen | None = None

        self._active = False
        self._run_name: str | None = None
        self._dataset_id: str | None = None
        self._model_id: str | None = None
        self._engine_name: str | None = None
        self._phase = "idle"
        self._status_line = ""
        self._preset: dict[str, Any] = {}
        self._meta: dict[str, Any] = {}
        self._model_ready: dict[str, Any] = {}
        self._steps: list[dict[str, Any]] = []
        self._logits: list[dict[str, Any]] = []
        self._forgetting: list[dict[str, Any]] = []
        self._evals: list[dict[str, Any]] = []
        self._saved: dict[str, Any] = {}
        self._done: dict[str, Any] = {}
        self._error: str | None = None
        self._latencies: list[float] = []

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            proc = self._subproc
            if self._active:
                self._status_line = "Arrêt demandé…"
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return self.status()

    def start(
        self,
        dataset_id: str = "mission_engineer",
        intensity: str = "doux",
        lora_r: int = 8,
        target_mode: str = "all",
        model_id: str = "Qwen/Qwen3-1.7B",
        num_steps_override: int | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        hw = system_engine.detect_hardware()
        if not hw["local_ready"]:
            raise RuntimeError(
                "Aucun GPU local compatible (Nvidia CUDA ou Mac Apple Silicon MLX). "
                "Sélectionne Kaggle T4."
            )

        check = system_engine.check_model_eligibility(model_id, backend="local", hw=hw)
        if not check.get("eligible"):
            raise ValueError(check.get("reason") or "Modèle non éligible en local.")

        if intensity not in INTENSITY_PRESETS:
            raise ValueError(f"Intensité inconnue : {intensity}")
        if lora_r not in (4, 8, 16):
            raise ValueError("Rang LoRA invalide (valeurs autorisées : 4, 8, 16).")
        if target_mode not in TARGET_MODULE_LISTS:
            raise ValueError(f"Mode cible inconnu : {target_mode}")

        ds_path = self.data_dir / f"{dataset_id}.json"
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset introuvable : {ds_path}")

        preset = dict(INTENSITY_PRESETS[intensity])
        if num_steps_override is not None and int(num_steps_override) > 0:
            preset["num_steps"] = int(num_steps_override)
        preset["key"] = intensity
        preset["lora_r"] = int(lora_r)
        preset["target_mode"] = target_mode
        preset["target_label"] = TARGET_MODE_LABELS.get(target_mode, target_mode)
        preset["backend"] = "local"
        preset["model_id"] = model_id
        preset["seed"] = int(seed)

        with self._lock:
            if self._active:
                raise RuntimeError("Un entraînement local est déjà en cours.")
            ts = time.strftime("%H%M")
            run_name = f"{_slugify(dataset_id)}_local_{intensity}_{ts}"
            while (self.outputs_dir / run_name).exists():
                run_name = f"{_slugify(dataset_id)}_local_{intensity}_{int(time.time()) % 10000}"

            self._stop_event.clear()
            self._active = True
            self._run_name = run_name
            self._dataset_id = dataset_id
            self._model_id = model_id
            self._engine_name = hw["local_engine"]
            self._phase = "building"
            self._status_line = f"Préparation locale ({hw['local_label']})…"
            self._preset = preset
            self._meta = {}
            self._model_ready = {}
            self._steps = []
            self._logits = []
            self._forgetting = []
            self._evals = []
            self._saved = {}
            self._done = {}
            self._error = None
            self._latencies = []
            self._subproc = None

            self._thread = threading.Thread(
                target=self._run_pipeline,
                args=(ds_path, run_name, preset, model_id, hw),
                daemon=True,
                name=f"local-train-{run_name}",
            )
            self._thread.start()

        return self.status()

    def status(self, since_step: int = -1) -> dict[str, Any]:
        with self._lock:
            steps = [s for s in self._steps if (s.get("step", -1) > since_step)]
            lats = list(self._latencies)
            lat_stats = {
                "last_s": round(lats[-1], 4) if lats else None,
                "min_s": round(min(lats), 4) if lats else None,
                "avg_s": round(sum(lats) / len(lats), 4) if lats else None,
                "max_s": round(max(lats), 4) if lats else None,
                "count": len(lats),
            }
            return {
                "active": self._active,
                "backend": "local",
                "local_engine": self._engine_name,
                "model_id": self._model_id,
                "run_name": self._run_name,
                "dataset_id": self._dataset_id,
                "kernel_id": None,
                "kaggle_url": None,
                "version": None,
                "phase": self._phase,
                "kaggle_status": self._status_line,
                "queued_since_utc": None,
                "preset": self._preset,
                "meta": self._meta,
                "model_ready": self._model_ready,
                "steps": steps,
                "logits": list(self._logits),
                "forgetting": list(self._forgetting),
                "evals": list(self._evals),
                "saved": self._saved,
                "done": self._done,
                "latency_stats": lat_stats,
                "error": self._error,
            }

    def _emit_record(self, telemetry_path: Path, event: str, **payload) -> dict[str, Any]:
        now = time.time()
        record = {
            "tag": TELEMETRY_TAG,
            "event": event,
            "ts_emit_utc": now,
            "ts_emit_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            **payload,
        }
        with telemetry_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        self._ingest_event(record)
        return record

    def _ingest_event(self, ev: dict[str, Any]) -> None:
        now = time.time()
        ts_emit = ev.get("ts_emit_utc")
        lat = max(0.001, now - float(ts_emit)) if isinstance(ts_emit, (int, float)) else 0.002
        kind = ev.get("event")
        with self._lock:
            self._latencies.append(lat)
            if kind == "meta":
                self._meta = ev
            elif kind == "model_ready":
                self._model_ready = ev
                self._phase = "streaming"
                self._status_line = f"Modèle prêt ({ev.get('gpu_name', 'GPU local')})"
            elif kind == "step":
                step_num = ev.get("step", -1)
                if not any(s.get("step") == step_num for s in self._steps):
                    self._steps.append(ev)
                self._phase = "streaming"
                loss_val = ev.get("loss")
                loss_txt = f" · perte {loss_val:.3f}" if isinstance(loss_val, (int, float)) else ""
                total_st = self._preset.get("num_steps", "?")
                self._status_line = f"Local · pas {step_num}/{total_st}{loss_txt}"
            elif kind == "logits":
                self._logits.append(ev)
            elif kind == "forgetting":
                self._forgetting.append(ev)
            elif kind == "eval":
                self._evals.append(ev)
            elif kind == "saved":
                self._saved = ev
            elif kind == "done":
                self._done = ev

    def _run_pipeline(
        self,
        ds_path: Path,
        run_name: str,
        preset: dict[str, Any],
        model_id: str,
        hw: dict[str, Any],
    ) -> None:
        run_dir = self.outputs_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        telemetry_path = run_dir / "telemetry.jsonl"
        if telemetry_path.exists():
            telemetry_path.unlink()

        if self.on_before_start:
            try:
                self.on_before_start()
            except Exception:
                pass

        try:
            if hw["local_engine"] == "local_cuda":
                self._run_cuda(ds_path, run_dir, telemetry_path, preset, model_id, hw)
            elif hw["local_engine"] == "local_mlx":
                self._run_mlx(ds_path, run_dir, telemetry_path, preset, model_id, hw)
            else:
                raise RuntimeError("Aucun backend GPU local disponible.")

            if self._stop_event.is_set():
                with self._lock:
                    self._phase = "error"
                    self._error = "Entraînement arrêté par l'utilisateur."
                    self._status_line = "Arrêté"
                    self._active = False
            else:
                with self._lock:
                    self._phase = "completed"
                    self._status_line = "Terminé en local"
                    self._active = False
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._phase = "error"
                self._status_line = "Erreur"
                self._active = False

    # ------------------------------------------------------------------
    # Backend 1 : PC Windows / Linux Nvidia CUDA (PyTorch + PEFT)
    # ------------------------------------------------------------------
    def _run_cuda(
        self,
        ds_path: Path,
        run_dir: Path,
        telemetry_path: Path,
        preset: dict[str, Any],
        model_id: str,
        hw: dict[str, Any],
    ) -> None:
        sys.path.insert(0, str(PROJECT_ROOT / "kaggle_kernel"))
        import build_persona_kernel  # type: ignore

        hf_id = system_engine.resolve_hf_repo(model_id)
        script_dir = run_dir / "_cuda_src"
        build_persona_kernel.build(
            dataset_path=ds_path,
            out_dir=script_dir,
            username="local",
            title=f"Local CUDA {run_dir.name}",
            slug=_slugify(run_dir.name),
            num_steps=int(preset["num_steps"]),
            learning_rate=float(preset["learning_rate"]),
            lora_r=int(preset.get("lora_r", 8)),
            target_mode=str(preset.get("target_mode", "all")),
            model_id=hf_id,
            seed=int(preset.get("seed", 42)),
        )

        (run_dir / "run_meta.json").write_text(
            json.dumps(
                {
                    "run_name": run_dir.name,
                    "backend": "local_cuda",
                    "model_id": hf_id,
                    "seed": int(preset.get("seed", 42)),
                    "dataset_id": self._dataset_id,
                    "preset": preset,
                    "hardware": hw.get("local_label"),
                    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["APP_LORA_WORKING_DIR"] = str(run_dir)
        env["PYTHONUNBUFFERED"] = "1"

        with self._lock:
            self._phase = "streaming"
            self._status_line = f"Chargement de {hf_id} sur {hw['cuda']['gpu_name']}…"

        proc = subprocess.Popen(
            [sys.executable, str(script_dir / "train_lora_persona.py")],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        with self._lock:
            self._subproc = proc

        assert proc.stdout is not None
        for line in proc.stdout:
            if self._stop_event.is_set():
                proc.terminate()
                break
            s = line.strip()
            if s.startswith("{") and '"tag"' in s:
                try:
                    ev = json.loads(s)
                    if ev.get("tag") == TELEMETRY_TAG:
                        self._ingest_event(ev)
                except json.JSONDecodeError:
                    pass
        rc = proc.wait()
        with self._lock:
            self._subproc = None
        if rc != 0 and not self._stop_event.is_set():
            raise RuntimeError(f"Le script CUDA local s'est arrêté avec le code {rc}.")

    # ------------------------------------------------------------------
    # Backend 2 : Mac Apple Silicon (MLX 4-bit natif sur Metal GPU)
    # ------------------------------------------------------------------
    def _run_mlx(
        self,
        ds_path: Path,
        run_dir: Path,
        telemetry_path: Path,
        preset: dict[str, Any],
        model_id: str,
        hw: dict[str, Any],
    ) -> None:
        import mlx.core as mx  # type: ignore
        import mlx.nn as nn  # type: ignore
        import mlx.optimizers as opt  # type: ignore
        from mlx.utils import tree_flatten, tree_map  # type: ignore
        import mlx_lm  # type: ignore
        from mlx_lm.sample_utils import make_sampler  # type: ignore
        from mlx_lm.tuner.utils import linear_to_lora_layers  # type: ignore

        t0_total = time.time()
        seed = int(preset.get("seed", 42))
        mx.random.seed(seed)
        data = json.loads(ds_path.read_text(encoding="utf-8"))
        persona_name = data.get("persona_name") or ds_path.stem
        train_pairs: list[dict[str, str]] = data.get("train") or []
        if not train_pairs:
            raise ValueError("Le jeu de données ne contient aucun exemple d'entraînement.")

        test_questions: list[str] = (data.get("test_questions") or [])[:6]
        logit_probes: list[str] = (data.get("logit_probes") or [train_pairs[0]["q"]])[:2]
        forgetting_probes: list[dict[str, Any]] = data.get("forgetting_probes") or []
        subset_100_ids: set[str] | None = set(data.get("forgetting_probes_100_ids") or []) or None
        reversal_probes: list[dict[str, Any]] = data.get("reversal_probes") or []

        mlx_repo = system_engine.resolve_mlx_repo(model_id)
        hf_repo = system_engine.resolve_hf_repo(model_id)
        num_steps = int(preset["num_steps"])
        lr_max = float(preset["learning_rate"])
        lora_r = int(preset.get("lora_r", 8))
        lora_alpha = lora_r * 2
        lora_scale = float(lora_alpha) / float(lora_r)
        target_mode = str(preset.get("target_mode", "all"))
        target_modules = TARGET_MODULE_LISTS[target_mode]
        mlx_keys = MLX_TARGET_KEYS[target_mode]
        grad_accum = 2

        (run_dir / "run_meta.json").write_text(
            json.dumps(
                {
                    "run_name": run_dir.name,
                    "backend": "local_mlx",
                    "model_id": hf_repo,
                    "mlx_model_id": mlx_repo,
                    "seed": seed,
                    "persona_name": persona_name,
                    "dataset_id": self._dataset_id,
                    "preset": preset,
                    "hardware": hw.get("local_label"),
                    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        self._emit_record(
            telemetry_path,
            "meta",
            model_id=hf_repo,
            mlx_model_id=mlx_repo,
            seed=seed,
            persona_name=persona_name,
            backend="local_mlx",
            num_steps=num_steps,
            learning_rate=lr_max,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            train_examples=len(train_pairs),
            num_forgetting_probes=len(forgetting_probes),
            num_reversal_probes=len(reversal_probes),
        )

        with self._lock:
            self._phase = "streaming"
            self._status_line = f"Chargement local de {mlx_repo}…"

        model = None
        tokenizer = None
        try:
            model, tokenizer = mlx_lm.load(mlx_repo)
            num_layers = len(model.layers)

            model.freeze()
            linear_to_lora_layers(
                model,
                num_layers,
                {
                    "rank": lora_r,
                    "scale": lora_scale,
                    "dropout": 0.0,
                    "keys": mlx_keys,
                },
            )
            mx.eval(model.parameters())

            # Collecter les références exactes des couches LoRA pour le calcul rapide ||ΔW||
            lora_entries: list[tuple[int, str, str, Any]] = []
            for l_idx, layer in enumerate(model.layers):
                for block_name in ("self_attn", "mlp"):
                    block = getattr(layer, block_name, None)
                    if block is None:
                        continue
                    for mod_name in target_modules:
                        if MOD_TO_BLOCK.get(mod_name) != block_name:
                            continue
                        sub = getattr(block, mod_name, None)
                        if sub is not None and hasattr(sub, "lora_a") and hasattr(sub, "lora_b"):
                            lora_entries.append((l_idx, block_name, mod_name, sub))

            if not lora_entries:
                raise RuntimeError(
                    f"Aucune couche LoRA compatible trouvée sur {mlx_repo}."
                )

            trainable_params = sum(
                arr.size for _, arr in tree_flatten(model.trainable_parameters())
            )
            self._emit_record(
                telemetry_path,
                "model_ready",
                gpu_name=hw.get("local_label") or "Apple Silicon MLX",
                num_layers=num_layers,
                lora_modules=len(lora_entries),
                trainable_params=int(trainable_params),
                load_time_s=round(time.time() - t0_total, 2),
            )

            # Helpers MLX : norme exacte ||ΔW||, logits, génération greedy
            def compute_norms() -> dict[str, Any]:
                by_layer: dict[int, dict[str, float]] = {}
                sum_sq_mod: dict[str, float] = {}
                a_sq_layer: dict[int, float] = {}
                b_sq_layer: dict[int, float] = {}
                tot_dw_sq = 0.0
                tot_a_sq = 0.0
                tot_b_sq = 0.0

                for l_idx, _blk, mod_name, sub in lora_entries:
                    a_np = np.array(sub.lora_a.astype(mx.float32))  # (d_in, r)
                    b_np = np.array(sub.lora_b.astype(mx.float32))  # (r, d_out)
                    gram_a = a_np.T @ a_np  # (r, r)
                    gram_b = b_np @ b_np.T  # (r, r)
                    frob_sq = max(0.0, float(np.sum(gram_a * gram_b))) * (lora_scale ** 2)
                    a_sq = float(np.sum(a_np * a_np))
                    b_sq = float(np.sum(b_np * b_np))

                    by_layer.setdefault(l_idx, {})[mod_name] = round(math.sqrt(frob_sq), 5)
                    sum_sq_mod[mod_name] = sum_sq_mod.get(mod_name, 0.0) + frob_sq
                    a_sq_layer[l_idx] = a_sq_layer.get(l_idx, 0.0) + a_sq
                    b_sq_layer[l_idx] = b_sq_layer.get(l_idx, 0.0) + b_sq
                    tot_dw_sq += frob_sq
                    tot_a_sq += a_sq
                    tot_b_sq += b_sq

                sorted_l = sorted(by_layer.keys())
                return {
                    "dw_total": round(math.sqrt(tot_dw_sq), 5),
                    "a_norm_total": round(math.sqrt(tot_a_sq), 5),
                    "b_norm_total": round(math.sqrt(tot_b_sq), 5),
                    "dw_by_module": {k: round(math.sqrt(v), 5) for k, v in sum_sq_mod.items()},
                    "dw_by_layer": [
                        {
                            "layer": l,
                            "a_norm": round(math.sqrt(a_sq_layer.get(l, 0.0)), 5),
                            "b_norm": round(math.sqrt(b_sq_layer.get(l, 0.0)), 5),
                            "modules": by_layer[l],
                        }
                        for l in sorted_l
                    ],
                }

            def eval_logits(step_num: int) -> None:
                probes_out = []
                for q in logit_probes:
                    prompt = _format_chat_prompt(tokenizer, [{"role": "user", "content": q}], True)
                    ids = tokenizer.encode(prompt)
                    x = mx.array([ids], dtype=mx.int32)
                    logits = model(x)[0, -1, :].astype(mx.float32)
                    probs = mx.softmax(logits, axis=-1)
                    mx.eval(probs)
                    p_np = np.array(probs)
                    top_idx = np.argpartition(p_np, -5)[-5:]
                    top_idx = top_idx[np.argsort(-p_np[top_idx])]
                    top_toks = [
                        {"token": tokenizer.decode([int(tid)]), "prob": round(float(p_np[int(tid)]), 4)}
                        for tid in top_idx
                    ]
                    probes_out.append({"question": q, "top_tokens": top_toks})
                self._emit_record(telemetry_path, "logits", step=step_num, probes=probes_out)

            greedy_sampler = make_sampler(temp=0.0)

            def greedy_reply(q: str, max_tokens: int = 36) -> str:
                prompt = _format_chat_prompt(tokenizer, [{"role": "user", "content": q}], True)
                txt = mlx_lm.generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=greedy_sampler,
                    verbose=False,
                )
                return _strip_think(txt)

            def eval_forgetting(
                step_num: int,
                base_passed: int | None = None,
                base_passed_100: int | None = None,
            ) -> dict[str, Any]:
                results = []
                passed = 0
                passed_100 = 0
                total_100 = 0
                for pr in forgetting_probes:
                    ans = greedy_reply(pr["q"], max_tokens=36)
                    ok = _match_expected(ans, pr.get("expected_any") or [])
                    if ok:
                        passed += 1
                    pid = pr.get("id", "")
                    if subset_100_ids is not None and pid in subset_100_ids:
                        total_100 += 1
                        if ok:
                            passed_100 += 1
                    results.append({"id": pid, "q": pr["q"], "a": ans, "ok": ok})
                summary: dict[str, Any] = {
                    "step": step_num,
                    "passed": passed,
                    "base_passed": passed if base_passed is None else int(base_passed),
                    "passed_150": passed,
                    "total_150": len(forgetting_probes),
                    "base_passed_150": passed if base_passed is None else int(base_passed),
                    "precision": "mlx4",
                    "total": len(forgetting_probes),
                    "results": results,
                }
                if total_100 > 0:
                    summary["passed_100"] = passed_100
                    summary["total_100"] = total_100
                    summary["base_passed_100"] = passed_100 if base_passed_100 is None else int(base_passed_100)
                if forgetting_probes:
                    self._emit_record(telemetry_path, "forgetting", **summary)
                return summary

            def raw_continuation_logprob(prefix: str, continuation: str) -> float:
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
                full_ids = tokenizer.encode(prefix + continuation, add_special_tokens=False)
                if len(full_ids) <= len(prefix_ids):
                    cont_ids = tokenizer.encode(continuation, add_special_tokens=False)
                    full_ids = prefix_ids + cont_ids
                start_pos = len(prefix_ids)
                if start_pos == 0 or len(full_ids) <= start_pos:
                    return -1e9
                x = mx.array([full_ids], dtype=mx.int32)
                logits = model(x)[0].astype(mx.float32)
                log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                mx.eval(log_probs)
                lp_np = np.array(log_probs)
                total_lp = 0.0
                for pos in range(start_pos, len(full_ids)):
                    total_lp += float(lp_np[pos - 1, full_ids[pos]])
                return total_lp

            def eval_reversal(step_num: int) -> dict[str, Any] | None:
                if not reversal_probes:
                    return None
                items = []
                summary = {
                    "forward": {"gen_ok": 0, "rank1_ok": 0, "total": 0},
                    "reverse": {"gen_ok": 0, "rank1_ok": 0, "total": 0},
                }
                for pr in reversal_probes:
                    direction = pr.get("direction", "forward")
                    ans = greedy_reply(pr["q"], max_tokens=36)
                    gen_ok = _match_expected(ans, pr.get("expected_any") or [])
                    t_lp = raw_continuation_logprob(pr["prefix"], pr["target"])
                    d_lps = [raw_continuation_logprob(pr["prefix"], d) for d in (pr.get("distractors") or [])]
                    rank1_ok = all(t_lp > dlp for dlp in d_lps) if d_lps else True
                    bucket = summary.setdefault(direction, {"gen_ok": 0, "rank1_ok": 0, "total": 0})
                    bucket["total"] += 1
                    if gen_ok:
                        bucket["gen_ok"] += 1
                    if rank1_ok:
                        bucket["rank1_ok"] += 1
                    items.append(
                        {
                            "fact": pr.get("fact", ""),
                            "direction": direction,
                            "q": pr["q"],
                            "answer": ans,
                            "gen_ok": gen_ok,
                            "target": pr["target"],
                            "target_logprob": round(t_lp, 4),
                            "distractor_logprobs": [round(x, 4) for x in d_lps],
                            "rank1_ok": rank1_ok,
                        }
                    )
                payload = {
                    "step": step_num,
                    "forward": summary["forward"],
                    "reverse": summary["reverse"],
                    "items": items,
                }
                self._emit_record(telemetry_path, "reversal", **payload)
                return payload

            def eval_questions(step_num: int, label: str) -> list[dict[str, str]]:
                items = []
                for q in test_questions:
                    items.append({"q": q, "a": greedy_reply(q, max_tokens=64)})
                if items:
                    self._emit_record(telemetry_path, "eval", step=step_num, label=label, items=items)
                return items

            # Préparer les séquences tokenisées avec masquage strict du prompt
            tokenized_examples: list[tuple[list[int], int]] = []
            max_seq_len = 224
            for pair in train_pairs:
                p_txt = _format_chat_prompt(
                    tokenizer, [{"role": "user", "content": pair["q"]}], True
                )
                full_txt = _format_chat_prompt(
                    tokenizer,
                    [
                        {"role": "user", "content": pair["q"]},
                        {"role": "assistant", "content": pair["a"]},
                    ],
                    False,
                )
                p_ids = tokenizer.encode(p_txt)
                f_ids = tokenizer.encode(full_txt)
                if len(f_ids) > max_seq_len:
                    f_ids = f_ids[:max_seq_len]
                prompt_len = min(len(p_ids), max(1, len(f_ids) - 2))
                if len(f_ids) > prompt_len + 1:
                    tokenized_examples.append((f_ids, prompt_len))

            if not tokenized_examples:
                raise ValueError("Aucun exemple tokenisable dans ce dataset.")

            # Pas 0 : état initial avant entraînement
            self._emit_record(
                telemetry_path,
                "step",
                step=0,
                loss=None,
                lr=0.0,
                skipped=False,
                elapsed_s=round(time.time() - t0_total, 2),
                **compute_norms(),
            )
            eval_logits(0)
            forg_before = eval_forgetting(0)
            base_forg_passed = forg_before["passed"]
            base_forg_passed_100 = forg_before.get("passed_100")
            rev_before = eval_reversal(0)
            eval_before = eval_questions(0, "avant")

            if self._stop_event.is_set():
                return

            # Boucle d'entraînement MLX (gradient accumulation léger sur 8 Go RAM)
            def loss_fn(m, x_in, y_tgt, mask):
                logits = m(x_in)
                ce = nn.losses.cross_entropy(logits, y_tgt, reduction="none")
                return mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1.0)

            loss_and_grad = nn.value_and_grad(model, loss_fn)
            optimizer = opt.AdamW(learning_rate=lr_max)
            rng = random.Random(seed)
            warmup_steps = max(2, num_steps // 10)
            mid_step = max(1, num_steps // 2)

            for step in range(1, num_steps + 1):
                if self._stop_event.is_set():
                    return

                # Cosine schedule avec warmup
                if step <= warmup_steps:
                    cur_lr = lr_max * (step / warmup_steps)
                else:
                    prog = (step - warmup_steps) / max(1, num_steps - warmup_steps)
                    cur_lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                optimizer.learning_rate = cur_lr

                accum_grads = None
                loss_sum = 0.0
                for _ in range(grad_accum):
                    f_ids, p_len = rng.choice(tokenized_examples)
                    x_in = mx.array([f_ids[:-1]], dtype=mx.int32)
                    y_tgt = mx.array([f_ids[1:]], dtype=mx.int32)
                    mask_list = [0.0 if i < (p_len - 1) else 1.0 for i in range(len(f_ids) - 1)]
                    mask = mx.array([mask_list], dtype=mx.float32)

                    lval, grads = loss_and_grad(model, x_in, y_tgt, mask)
                    mx.eval(lval, grads)
                    loss_sum += float(lval.item())
                    if accum_grads is None:
                        accum_grads = grads
                    else:
                        accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

                accum_grads = tree_map(lambda g: g * (1.0 / grad_accum), accum_grads)
                optimizer.update(model, accum_grads)
                mx.eval(model.parameters(), optimizer.state)

                avg_loss = round(loss_sum / grad_accum, 5)
                self._emit_record(
                    telemetry_path,
                    "step",
                    step=step,
                    loss=avg_loss,
                    lr=round(cur_lr, 8),
                    skipped=False,
                    elapsed_s=round(time.time() - t0_total, 2),
                    **compute_norms(),
                )

                if step == mid_step and num_steps >= 8:
                    eval_logits(step)
                    if len(forgetting_probes) <= 25:
                        eval_forgetting(step, base_passed=base_forg_passed)

                if step % 10 == 0:
                    mx.clear_cache()

            # Évaluations finales
            eval_logits(num_steps)
            forg_after = eval_forgetting(
                num_steps,
                base_passed=base_forg_passed,
                base_passed_100=base_forg_passed_100,
            )
            rev_after = eval_reversal(num_steps)
            eval_after = eval_questions(num_steps, "apres")

            comparison = {
                "persona_name": persona_name,
                "model_id": hf_repo,
                "mlx_model_id": mlx_repo,
                "seed": seed,
                "num_steps": num_steps,
                "forgetting": {
                    "precision": "mlx4",
                    "base_passed": base_forg_passed,
                    "before": {"passed": forg_before["passed"], "total": forg_before["total"]},
                    "after": {"passed": forg_after["passed"], "total": forg_after["total"]},
                },
                "reversal": {"step_0": rev_before, "step_final": rev_after} if reversal_probes else None,
                "before_after": [
                    {
                        "q": test_questions[i],
                        "before": eval_before[i]["a"] if i < len(eval_before) else "",
                        "after": eval_after[i]["a"] if i < len(eval_after) else "",
                    }
                    for i in range(len(test_questions))
                ],
            }
            (run_dir / "eval_comparison.json").write_text(
                json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            # Double sauvegarde : adapter_mlx/ (chat MLX instantané) + adapter/ (format PEFT pour SVD / Microscope / Diff 3D)
            mlx_dir = run_dir / "adapter_mlx"
            peft_dir = run_dir / "adapter"
            mlx_dir.mkdir(parents=True, exist_ok=True)
            peft_dir.mkdir(parents=True, exist_ok=True)

            mlx_tensors: dict[str, np.ndarray] = {}
            peft_tensors: dict[str, np.ndarray] = {}
            for l_idx, blk, mod_name, sub in lora_entries:
                a_np = np.array(sub.lora_a.astype(mx.float16))  # (d_in, r)
                b_np = np.array(sub.lora_b.astype(mx.float16))  # (r, d_out)
                mlx_tensors[f"model.layers.{l_idx}.{blk}.{mod_name}.lora_a"] = np.ascontiguousarray(a_np)
                mlx_tensors[f"model.layers.{l_idx}.{blk}.{mod_name}.lora_b"] = np.ascontiguousarray(b_np)
                # Convention PEFT : lora_A = (r, d_in), lora_B = (d_out, r)
                peft_tensors[
                    f"base_model.model.model.layers.{l_idx}.{blk}.{mod_name}.lora_A.weight"
                ] = np.ascontiguousarray(a_np.T)
                peft_tensors[
                    f"base_model.model.model.layers.{l_idx}.{blk}.{mod_name}.lora_B.weight"
                ] = np.ascontiguousarray(b_np.T)

            save_safetensors_np(mlx_tensors, str(mlx_dir / "adapters.safetensors"))
            (mlx_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "fine_tune_type": "lora",
                        "num_layers": num_layers,
                        "lora_parameters": {
                            "rank": lora_r,
                            "scale": lora_scale,
                            "dropout": 0.0,
                        },
                        "model": mlx_repo,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            save_safetensors_np(peft_tensors, str(peft_dir / "adapter_model.safetensors"))
            (peft_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": hf_repo,
                        "r": lora_r,
                        "lora_alpha": lora_alpha,
                        "lora_dropout": 0.0,
                        "target_modules": target_modules,
                        "bias": "none",
                        "task_type": "CAUSAL_LM",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            size_mb = round((peft_dir / "adapter_model.safetensors").stat().st_size / 1e6, 2)
            self._emit_record(
                telemetry_path,
                "saved",
                adapter_dir=str(peft_dir),
                files=["adapter_config.json", "adapter_model.safetensors"],
                adapter_size_mb=size_mb,
            )
            self._emit_record(
                telemetry_path,
                "done",
                status="ok",
                total_steps=num_steps,
                total_time_s=round(time.time() - t0_total, 2),
                backend="local_mlx",
            )
        finally:
            del model
            del tokenizer
            gc.collect()
            try:
                mx.clear_cache()
            except Exception:
                pass
