"""
Détection matérielle (Mac Apple Silicon MLX / PC Nvidia CUDA / CPU)
et vérificateur d'éligibilité de modèles Hugging Face pour LoRA.
Ne télécharge jamais les poids lors de la vérification (lit uniquement config.json).
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

SUPPORTED_MODEL_TYPES: dict[str, str] = {
    "qwen3": "Qwen3",
    "qwen2": "Qwen2 / Qwen2.5",
    "llama": "Llama / SmolLM",
    "mistral": "Mistral",
    "gemma2": "Gemma 2",
    "gemma3": "Gemma 3",
    "gemma3_text": "Gemma 3",
    "phi3": "Phi-3 / Phi-4",
    "deepseek_v2": "DeepSeek",
    "olmo2": "OLMo 2",
    "internlm2": "InternLM 2",
}

RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "id": "Qwen/Qwen3-1.7B",
        "mlx_id": "mlx-community/Qwen3-1.7B-4bit",
        "label": "Qwen3 1.7B (recommandé · 28 couches)",
        "params_b": 1.7,
        "layers": 28,
        "arch": "qwen3",
        "license": "Apache-2.0",
    },
    {
        "id": "Qwen/Qwen2.5-0.5B-Instruct",
        "mlx_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "label": "Qwen2.5 0.5B Instruct (ultra-léger · 24 couches)",
        "params_b": 0.5,
        "layers": 24,
        "arch": "qwen2",
        "license": "Apache-2.0",
    },
    {
        "id": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "mlx_id": "mlx-community/SmolLM2-360M-Instruct",
        "label": "SmolLM2 360M Instruct (instantané · 32 couches)",
        "params_b": 0.36,
        "layers": 32,
        "arch": "llama",
        "license": "Apache-2.0",
    },
    {
        "id": "Qwen/Qwen2.5-1.5B-Instruct",
        "mlx_id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "label": "Qwen2.5 1.5B Instruct (polyvalent · 28 couches)",
        "params_b": 1.5,
        "layers": 28,
        "arch": "qwen2",
        "license": "Apache-2.0",
    },
    {
        "id": "meta-llama/Llama-3.2-1B-Instruct",
        "mlx_id": "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "label": "Llama 3.2 1B Instruct (16 couches)",
        "params_b": 1.2,
        "layers": 16,
        "arch": "llama",
        "license": "Llama 3.2",
    },
    {
        "id": "Qwen/Qwen2.5-3B-Instruct",
        "mlx_id": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "label": "Qwen2.5 3B Instruct (PC Nvidia 12 Go+ ou Mac 16 Go+)",
        "params_b": 3.1,
        "layers": 36,
        "arch": "qwen2",
        "license": "Qwen",
    },
]

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HW_CACHE: dict[str, Any] | None = None
_MODEL_CHECK_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def _detect_ram_gb() -> float:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            return round(int(out) / (1024**3), 1)
        if sys_name == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
        if sys_name == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 1)
    except Exception:
        pass
    return 8.0


def _detect_chip_name() -> str:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
            ).strip()
            if out:
                return out
    except Exception:
        pass
    return platform.processor() or platform.machine() or "CPU"


def _detect_cuda() -> dict[str, Any]:
    has_torch = importlib.util.find_spec("torch") is not None
    has_peft = importlib.util.find_spec("peft") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    gpu_name = None
    vram_gb = None
    cuda_ok = False

    if has_torch:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                cuda_ok = True
                gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024**3), 1)
        except Exception:
            pass

    if not gpu_name:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                gpu_name = parts[0]
                if len(parts) > 1:
                    vram_gb = round(float(parts[1]) / 1024.0, 1)
        except Exception:
            pass

    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "has_torch": has_torch,
        "has_peft": has_peft,
        "has_transformers": has_transformers,
        "ready": bool(cuda_ok and has_torch and has_peft and has_transformers),
    }


def _detect_mlx() -> dict[str, Any]:
    is_apple_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_mlx = importlib.util.find_spec("mlx") is not None
    has_mlx_lm = importlib.util.find_spec("mlx_lm") is not None
    return {
        "apple_silicon": is_apple_arm,
        "has_mlx": has_mlx,
        "has_mlx_lm": has_mlx_lm,
        "ready": bool(is_apple_arm and has_mlx and has_mlx_lm),
    }


def detect_hardware(force: bool = False) -> dict[str, Any]:
    global _HW_CACHE
    if _HW_CACHE is not None and not force:
        return dict(_HW_CACHE)

    ram_gb = _detect_ram_gb()
    chip = _detect_chip_name()
    cuda = _detect_cuda()
    mlx = _detect_mlx()

    if cuda["ready"]:
        local_engine = "local_cuda"
        local_ready = True
        local_label = f"{cuda['gpu_name']} · {cuda['vram_gb']} Go VRAM (CUDA)"
        note = "Entraînement LoRA local rapide sur ton GPU Nvidia (PyTorch + PEFT)."
    elif mlx["ready"]:
        local_engine = "local_mlx"
        local_ready = True
        local_label = f"{chip} · {ram_gb:g} Go RAM unifiée (MLX)"
        if ram_gb <= 8.5:
            note = (
                f"{ram_gb:g} Go détectés : entraînement local MLX 4-bit prêt "
                "(modèles ≤ 1.7B conseillés ; Kaggle T4 reste dispo pour plus gros)."
            )
        else:
            note = "Entraînement LoRA local sur GPU Apple Silicon (MLX 4-bit)."
    else:
        local_engine = "none"
        local_ready = False
        if cuda["gpu_name"] and not cuda["ready"]:
            local_label = f"{cuda['gpu_name']} détecté (PyTorch/PEFT à installer)"
            note = "Installe torch (CUDA) + transformers + peft pour entraîner en local, ou utilise Kaggle T4."
        else:
            local_label = f"{chip} · {ram_gb:g} Go RAM (sans GPU local)"
            note = "Aucun GPU compatible détecté en local : utilise l'onglet Kaggle T4 gratuit."

    info = {
        "os": platform.system(),
        "arch": platform.machine(),
        "chip": chip,
        "ram_gb": ram_gb,
        "cuda": cuda,
        "mlx": mlx,
        "local_engine": local_engine,
        "local_ready": local_ready,
        "local_label": local_label,
        "note": note,
        "recommended_models": RECOMMENDED_MODELS,
    }
    _HW_CACHE = info
    return dict(info)


def resolve_mlx_repo(model_id: str) -> str:
    """Renvoie l'identifiant MLX 4-bit connu pour un modèle HF, ou model_id tel quel."""
    mid = (model_id or "").strip()
    for item in RECOMMENDED_MODELS:
        if item["id"].lower() == mid.lower() or item["mlx_id"].lower() == mid.lower():
            return item["mlx_id"]
    return mid


def resolve_hf_repo(model_id: str) -> str:
    """Renvoie l'identifiant HF PyTorch standard (utile pour Kaggle / CUDA)."""
    mid = (model_id or "").strip()
    for item in RECOMMENDED_MODELS:
        if item["id"].lower() == mid.lower() or item["mlx_id"].lower() == mid.lower():
            return item["id"]
    return mid


def _estimate_params_b(cfg: dict[str, Any], model_id: str) -> float:
    # 1. Estimer directement depuis les dimensions Transformer du config.json
    try:
        h = int(cfg.get("hidden_size") or 0)
        l = int(cfg.get("num_hidden_layers") or 0)
        inter = int(cfg.get("intermediate_size") or (h * 4))
        vocab = int(cfg.get("vocab_size") or 32000)
        n_heads = int(cfg.get("num_attention_heads") or 1)
        n_kv = int(cfg.get("num_key_value_heads") or n_heads)
        head_dim = int(cfg.get("head_dim") or (h // max(1, n_heads)))
        if h > 0 and l > 0:
            attn_params = h * (n_heads * head_dim) * 2 + h * (n_kv * head_dim) * 2
            mlp_params = 3 * h * inter  # SwiGLU (gate, up, down)
            tie = bool(cfg.get("tie_word_embeddings", True))
            emb_params = vocab * h * (1 if tie else 2)
            total = l * (attn_params + mlp_params) + emb_params
            return round(total / 1e9, 2)
    except Exception:
        pass

    # 2. Fallback sur le nom (ex. "1.7B", "360M")
    m_b = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_id)
    if m_b:
        return float(m_b.group(1))
    m_m = re.search(r"(\d+(?:\.\d+)?)\s*[mM]\b", model_id)
    if m_m:
        return round(float(m_m.group(1)) / 1000.0, 2)
    return 1.7


def _fetch_hf_config(model_id: str) -> dict[str, Any]:
    url = f"https://huggingface.co/{model_id}/resolve/main/config.json"
    headers = {"User-Agent": "AppLoRAVivante/1.0"}
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_model_eligibility(
    model_id: str,
    backend: str = "local",
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mid = (model_id or "").strip()
    if not mid or not _MODEL_ID_RE.match(mid):
        return {
            "model_id": mid,
            "eligible": False,
            "status": "error",
            "reason": "Format attendu : proprietaire/nom-du-modele (ex. Qwen/Qwen3-1.7B).",
        }

    hw = hw or detect_hardware()
    cache_key = (mid.lower(), backend)
    cached = _MODEL_CHECK_CACHE.get(cache_key)
    if cached and (time.time() - cached[0]) < 600:
        return dict(cached[1])

    # Chercher d'abord dans le catalogue recommandé pour réponse instantanée (et hors ligne)
    catalog_hit = None
    for item in RECOMMENDED_MODELS:
        if item["id"].lower() == mid.lower() or item["mlx_id"].lower() == mid.lower():
            catalog_hit = item
            break

    cfg: dict[str, Any] | None = None
    fetch_err: str | None = None
    if catalog_hit is None:
        try:
            cfg = _fetch_hf_config(mid)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                fetch_err = "Modèle privé ou accès restreint sur Hugging Face (jeton HF requis)."
            elif exc.code == 404:
                fetch_err = "Modèle introuvable sur Hugging Face (config.json absent)."
            else:
                fetch_err = f"Erreur Hugging Face HTTP {exc.code}."
        except Exception as exc:
            fetch_err = f"Impossible de joindre Hugging Face ({exc})."

    if fetch_err:
        return {
            "model_id": mid,
            "eligible": False,
            "status": "error",
            "reason": fetch_err,
        }

    if catalog_hit is not None:
        model_type = catalog_hit["arch"]
        num_layers = catalog_hit["layers"]
        params_b = catalog_hit["params_b"]
        is_quantized = mid.lower().startswith("mlx-community/") or "4bit" in mid.lower()
        mlx_hint = catalog_hit["mlx_id"]
    else:
        assert cfg is not None
        # Gérer les modèles multimodaux (ex. text_config imbriqué)
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        model_type = str(text_cfg.get("model_type") or cfg.get("model_type") or "").lower()
        num_layers = int(text_cfg.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 0)
        params_b = _estimate_params_b(text_cfg, mid)
        is_quantized = bool(cfg.get("quantization") or cfg.get("quantization_config") or "4bit" in mid.lower())
        mlx_hint = resolve_mlx_repo(mid)

    if model_type not in SUPPORTED_MODEL_TYPES or num_layers <= 0:
        res = {
            "model_id": mid,
            "eligible": False,
            "status": "error",
            "arch": model_type or "inconnue",
            "num_layers": num_layers,
            "params_b": params_b,
            "reason": (
                f"Architecture « {model_type or 'inconnue'} » non compatible avec les 7 projections LoRA "
                "(q/k/v/o/gate/up/down)."
            ),
        }
        _MODEL_CHECK_CACHE[cache_key] = (time.time(), res)
        return res

    # Estimation mémoire réaliste pour l'entraînement LoRA (poids + activations + états AdamW LoRA)
    if backend == "kaggle":
        budget_gb = 15.0  # Tesla T4 15 Go
        est_mem_gb = round(params_b * 2.3 + 1.2, 1)  # fp16 + activations
        mode_note = "Kaggle Tesla T4 (15 Go fp16)"
    elif hw["local_engine"] == "local_cuda":
        budget_gb = float(hw["cuda"]["vram_gb"] or 8.0)
        est_mem_gb = round(params_b * 2.3 + 1.0, 1)
        mode_note = f"GPU Nvidia ({budget_gb:g} Go VRAM)"
    elif hw["local_engine"] == "local_mlx":
        budget_gb = float(hw["ram_gb"] or 8.0) * 0.72  # marge macOS
        # MLX 4-bit (~0.65 Go / B params) + activations courtes + LoRA
        mult = 0.75 if (is_quantized or mlx_hint != mid) else 2.2
        est_mem_gb = round(params_b * mult + 1.1, 1)
        mode_note = f"Mac MLX ({hw['ram_gb']:g} Go RAM unifiée)"
    else:
        budget_gb = 0.0
        est_mem_gb = round(params_b * 2.3 + 1.0, 1)
        mode_note = "Sans GPU local"

    if backend == "local" and not hw["local_ready"]:
        eligible = False
        status = "error"
        reason = "Aucun GPU local compatible (Nvidia CUDA ou Mac Apple Silicon MLX). Choisis Kaggle T4."
    elif est_mem_gb > budget_gb * 1.05:
        eligible = False
        status = "error"
        reason = (
            f"Trop lourd pour {mode_note} (~{est_mem_gb} Go estimés > {budget_gb:.1f} Go dispo). "
            "Prends un modèle plus petit ou passe sur Kaggle T4."
        )
    elif est_mem_gb > budget_gb * 0.80:
        eligible = True
        status = "warn"
        reason = (
            f"Éligible mais serré sur {mode_note} (~{est_mem_gb} Go estimés, {num_layers} couches). "
            "Ferme les applis lourdes avant de lancer."
        )
    else:
        eligible = True
        status = "ok"
        reason = (
            f"Éligible ({SUPPORTED_MODEL_TYPES[model_type]} · {num_layers} couches · ~{params_b}B · "
            f"~{est_mem_gb} Go sur {mode_note})."
        )

    res = {
        "model_id": mid,
        "mlx_id": mlx_hint,
        "hf_id": resolve_hf_repo(mid),
        "eligible": eligible,
        "status": status,
        "arch": model_type,
        "arch_label": SUPPORTED_MODEL_TYPES[model_type],
        "num_layers": num_layers,
        "params_b": params_b,
        "est_mem_gb": est_mem_gb,
        "budget_gb": round(budget_gb, 1),
        "reason": reason,
    }
    _MODEL_CHECK_CACHE[cache_key] = (time.time(), res)
    return res
