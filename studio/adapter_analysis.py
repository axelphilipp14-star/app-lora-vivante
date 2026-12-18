"""
Analyse mathématique CPU pure des adaptateurs LoRA (NumPy + safetensors uniquement,
zéro allocation MLX / GPU) :
- SVD exacte O(d r^2) via factorisation QR réduite + rang effectif (Roy-Vetterli)
- Inspection détaillée des matrices A et B d'un module (grilles compressées signées max-abs)
- Différence exacte O(d r^2) entre deux adaptateurs (norme de Frobenius + cosinus)
- Radar santé d'entraînement en français simple
- Export ZIP prêt à partager (safetensors + config + eval + Model Card README.md)
"""

from __future__ import annotations

import io
import json
import math
import re
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

MODULE_TO_BLOCK: dict[str, str] = {
    "q_proj": "self_attn",
    "k_proj": "self_attn",
    "v_proj": "self_attn",
    "o_proj": "self_attn",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
}

ATTN_MODULES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
MLP_MODULES = frozenset({"gate_proj", "up_proj", "down_proj"})

KEY_RE = re.compile(
    r"\.layers\.(\d+)\.(self_attn|mlp)\.([a-z0-9_]+)\.lora_(A|B)\.weight$"
)

_CACHE_LOCK = threading.Lock()
_SVD_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_INSPECT_CACHE: dict[tuple[str, int, int, int, str], dict[str, Any]] = {}
_DIFF_CACHE: dict[tuple[str, int, int, str, int, int], dict[str, Any]] = {}


def _adapter_paths(adapter_dir: Path) -> tuple[Path, Path]:
    adapter_dir = Path(adapter_dir)
    weights_path = adapter_dir / "adapter_model.safetensors"
    config_path = adapter_dir / "adapter_config.json"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Poids LoRA introuvables : {weights_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration LoRA introuvable : {config_path}")
    return weights_path, config_path


def _load_config(config_path: Path) -> tuple[dict[str, Any], int, float, float]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    r = int(cfg.get("r", 8))
    lora_alpha = float(cfg.get("lora_alpha", r * 2))
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = lora_alpha / math.sqrt(r) if use_rslora else lora_alpha / max(1, r)
    return cfg, r, lora_alpha, scale


def _load_ab_pairs(weights_path: Path) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    raw_a: dict[tuple[int, str], np.ndarray] = {}
    raw_b: dict[tuple[int, str], np.ndarray] = {}
    with safe_open(str(weights_path), framework="numpy") as f:
        for key in f.keys():
            m = KEY_RE.search(key)
            if not m:
                continue
            layer_idx = int(m.group(1))
            mod_name = m.group(3)
            which = m.group(4)
            arr = f.get_tensor(key)
            if which == "A":
                raw_a[(layer_idx, mod_name)] = arr
            else:
                raw_b[(layer_idx, mod_name)] = arr

    pairs: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for pair_key, mat_a in raw_a.items():
        mat_b = raw_b.get(pair_key)
        if mat_b is not None:
            pairs[pair_key] = (mat_a, mat_b)
    return pairs


def _svd_metrics_from_ab(mat_a: np.ndarray, mat_b: np.ndarray, scale: float) -> dict[str, Any]:
    """
    Calcule les valeurs singulières exactes de ΔW = scale * B @ A en O(d r^2) :
      B = Q_b R_b, A^T = Q_a R_a  =>  σ(ΔW) = σ(scale * R_b @ R_a^T).
    """
    b_f32 = mat_b.astype(np.float32, copy=False)
    a_f32 = mat_a.astype(np.float32, copy=False)
    _, r_b = np.linalg.qr(b_f32, mode="reduced")
    _, r_a = np.linalg.qr(a_f32.T, mode="reduced")
    core = scale * (r_b.astype(np.float64) @ r_a.astype(np.float64).T)
    svals = np.linalg.svd(core, compute_uv=False)

    s_sq = svals * svals
    total_energy = float(np.sum(s_sq))
    frob_norm = math.sqrt(total_energy) if total_energy > 0.0 else 0.0

    if total_energy <= 1e-30:
        top1_energy = 0.0
        eff_rank = 0.0
    else:
        top1_energy = float(s_sq[0] / total_energy)
        s_sum = float(np.sum(svals))
        p = svals / s_sum
        p_pos = p[p > 1e-15]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))

    return {
        "singular_values": [round(float(x), 5) for x in svals],
        "eff_rank": round(eff_rank, 4),
        "top1_energy": round(top1_energy, 4),
        "frob_norm": round(frob_norm, 5),
        "_energy_sq": total_energy,
    }


def _signed_max_abs_pool(mat: np.ndarray, bins: int = 64) -> list[list[float]]:
    """
    Compresse chaque ligne (r, D) en (r, bins) en gardant la valeur d'amplitude maximale
    avec son signe d'origine dans chaque tranche.
    """
    rows, cols = mat.shape
    if cols == 0:
        return [[0.0] * bins for _ in range(rows)]

    if cols >= bins and cols % bins == 0:
        chunk = cols // bins
        reshaped = mat.reshape(rows, bins, chunk)
        idx = np.argmax(np.abs(reshaped), axis=2)
        row_idx = np.arange(rows)[:, None]
        bin_idx = np.arange(bins)[None, :]
        pooled = reshaped[row_idx, bin_idx, idx]
        return [[round(float(v), 4) for v in row] for row in pooled]

    # Cas général (dimensions non divisibles par bins ou cols < bins)
    grid: list[list[float]] = []
    for r_idx in range(rows):
        row = mat[r_idx]
        if cols >= bins:
            chunks = np.array_split(row, bins)
            out_row = [
                round(float(c[int(np.argmax(np.abs(c)))]), 4) if c.size else 0.0
                for c in chunks
            ]
        else:
            indices = np.linspace(0, cols - 1, bins).round().astype(int)
            out_row = [round(float(row[i]), 4) for i in indices]
        grid.append(out_row)
    return grid


_BASE_W0_CACHE: dict[str, tuple[dict[tuple[int, str], float], str | None]] = {}


def _load_base_w0_norms_lazy(base_model_name: str) -> tuple[dict[tuple[int, str], float], str | None]:
    """
    Calcule les normes ||W_0|| des 196 projections depuis le cache local MLX 4-bit
    (1 seul calcul de ~2 s, ~0,9 Go pic puis libéré, mis en cache en mémoire).
    """
    key = (base_model_name or "").strip().lower()
    if key in _BASE_W0_CACHE:
        return _BASE_W0_CACHE[key]

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    candidates = []
    if "qwen3-1.7b" in key:
        candidates.append("models--mlx-community--Qwen3-1.7B-4bit")
    for folder in candidates:
        snap_root = cache_root / folder / "snapshots"
        if not snap_root.is_dir():
            continue
        snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in snaps:
            sf_files = sorted(snap.glob("*.safetensors"))
            if not sf_files:
                continue
            try:
                import mlx.core as mx  # type: ignore

                cfg_p = snap / "config.json"
                q_cfg = json.loads(cfg_p.read_text(encoding="utf-8")).get("quantization", {}) if cfg_p.is_file() else {}
                group_size = int(q_cfg.get("group_size", 64))
                bits = int(q_cfg.get("bits", 4))
                norms: dict[tuple[int, str], float] = {}
                base_re = re.compile(
                    r"^model\.layers\.(\d+)\.(self_attn|mlp)\."
                    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$"
                )
                for sf in sf_files:
                    raw = mx.load(str(sf))
                    for k in list(raw.keys()):
                        m = base_re.match(k)
                        if not m:
                            continue
                        l_idx = int(m.group(1))
                        mod_name = m.group(3)
                        prefix = k[:-7]
                        s_key = f"{prefix}.scales"
                        b_key = f"{prefix}.biases"
                        if s_key in raw and b_key in raw:
                            w_f = mx.dequantize(
                                raw[k], raw[s_key], raw[b_key], group_size=group_size, bits=bits
                            ).astype(mx.float32)
                        else:
                            w_f = raw[k].astype(mx.float32)
                        norms[(l_idx, mod_name)] = float(mx.sqrt(mx.sum(w_f * w_f)).item())
                        del w_f
                    del raw
                mx.clear_cache()
                if norms:
                    _BASE_W0_CACHE[key] = (norms, "mlx4_dequant")
                    return norms, "mlx4_dequant"
            except Exception:
                _BASE_W0_CACHE[key] = ({}, None)
                return {}, None
    _BASE_W0_CACHE[key] = ({}, None)
    return {}, None


def analyze_adapter_svd(adapter_dir: Path) -> dict[str, Any]:
    """
    Analyse SVD exacte de tous les modules LoRA d'un adaptateur (CPU pur + cache mtime).
    Inclut la part MLP / Attention brute, normalisée par nombre de paramètres (d_out × d_in)
    et, si W_0 est en cache local, la norme relative ||ΔW|| / ||W_0||.
    """
    adapter_dir = Path(adapter_dir)
    weights_path, config_path = _adapter_paths(adapter_dir)
    cache_key = (
        str(adapter_dir.resolve()),
        weights_path.stat().st_mtime_ns,
        config_path.stat().st_mtime_ns,
    )
    with _CACHE_LOCK:
        cached = _SVD_CACHE.get(cache_key)
        if cached is not None:
            return cached

    cfg, rank, lora_alpha, scale = _load_config(config_path)
    pairs = _load_ab_pairs(weights_path)
    if not pairs:
        raise ValueError(f"Aucune paire LoRA A/B trouvée dans {weights_path}")

    base_norms, base_norms_source = _load_base_w0_norms_lazy(
        str(cfg.get("base_model_name_or_path") or "Qwen/Qwen3-1.7B")
    )

    by_layer_int: dict[int, dict[str, dict[str, Any]]] = {}
    eff_ranks: list[float] = []
    top1_list: list[float] = []
    mlp_energy_sq = 0.0
    attn_energy_sq = 0.0
    mlp_energy_per_param = 0.0
    attn_energy_per_param = 0.0
    mlp_rel_energy_sq = 0.0
    attn_rel_energy_sq = 0.0
    has_rel = False
    flat_records: list[dict[str, Any]] = []

    for (layer_idx, mod_name), (mat_a, mat_b) in sorted(pairs.items()):
        metrics = _svd_metrics_from_ab(mat_a, mat_b, scale)
        energy_sq = metrics.pop("_energy_sq")
        d_in = int(mat_a.shape[1])
        d_out = int(mat_b.shape[0])
        n_params = max(1, d_in * d_out)
        per_param = energy_sq / float(n_params)

        w0_norm = base_norms.get((layer_idx, mod_name))
        if w0_norm and w0_norm > 1e-12:
            rel_norm = metrics["frob_norm"] / w0_norm
            metrics["relative_norm"] = round(rel_norm, 6)
            has_rel = True
            if mod_name in MLP_MODULES:
                mlp_rel_energy_sq += rel_norm * rel_norm
            elif mod_name in ATTN_MODULES:
                attn_rel_energy_sq += rel_norm * rel_norm

        by_layer_int.setdefault(layer_idx, {})[mod_name] = metrics
        eff_ranks.append(metrics["eff_rank"])
        top1_list.append(metrics["top1_energy"])

        if mod_name in MLP_MODULES:
            mlp_energy_sq += energy_sq
            mlp_energy_per_param += per_param
        elif mod_name in ATTN_MODULES:
            attn_energy_sq += energy_sq
            attn_energy_per_param += per_param

        flat_records.append(
            {
                "layer": layer_idx,
                "module": mod_name,
                "top1_energy": metrics["top1_energy"],
                "eff_rank": metrics["eff_rank"],
                "frob_norm": metrics["frob_norm"],
            }
        )

    total_block_energy = mlp_energy_sq + attn_energy_sq
    if total_block_energy > 1e-30:
        mlp_share_pct = round(100.0 * mlp_energy_sq / total_block_energy, 2)
        attn_share_pct = round(100.0 * attn_energy_sq / total_block_energy, 2)
    else:
        mlp_share_pct = 0.0
        attn_share_pct = 0.0

    total_per_param = mlp_energy_per_param + attn_energy_per_param
    if total_per_param > 1e-30:
        mlp_share_per_param_pct = round(100.0 * mlp_energy_per_param / total_per_param, 2)
        attn_share_per_param_pct = round(100.0 * attn_energy_per_param / total_per_param, 2)
    else:
        mlp_share_per_param_pct = 0.0
        attn_share_per_param_pct = 0.0

    total_rel = mlp_rel_energy_sq + attn_rel_energy_sq
    if has_rel and total_rel > 1e-30:
        mlp_share_rel_pct: float | None = round(100.0 * mlp_rel_energy_sq / total_rel, 2)
        attn_share_rel_pct: float | None = round(100.0 * attn_rel_energy_sq / total_rel, 2)
    else:
        mlp_share_rel_pct = None
        attn_share_rel_pct = None

    flat_records.sort(key=lambda x: (x["top1_energy"], x["frob_norm"]), reverse=True)
    top_concentrated = flat_records[:5]

    sorted_layers = sorted(by_layer_int.keys())
    result: dict[str, Any] = {
        "num_layers": len(sorted_layers),
        "rank": rank,
        "lora_alpha": int(lora_alpha) if float(lora_alpha).is_integer() else lora_alpha,
        "scale": round(scale, 6),
        "mean_eff_rank": round(float(np.mean(eff_ranks)), 4) if eff_ranks else 0.0,
        "mean_top1_energy": round(float(np.mean(top1_list)), 4) if top1_list else 0.0,
        "mlp_share_pct": mlp_share_pct,
        "attn_share_pct": attn_share_pct,
        "mlp_share_per_param_pct": mlp_share_per_param_pct,
        "attn_share_per_param_pct": attn_share_per_param_pct,
        "mlp_share_rel_pct": mlp_share_rel_pct,
        "attn_share_rel_pct": attn_share_rel_pct,
        "relative_norm_source": base_norms_source if has_rel else None,
        "by_layer": {str(layer_idx): by_layer_int[layer_idx] for layer_idx in sorted_layers},
        "top_concentrated": top_concentrated,
    }

    with _CACHE_LOCK:
        _SVD_CACHE[cache_key] = result
    return result


def inspect_module_weights(adapter_dir: Path, layer: int, module: str) -> dict[str, Any]:
    """
    Extrait les matrices lora_A (r, d_in) et lora_B (d_out, r) exactes d'un module,
    calcule sa SVD, ses poids par canal k=0..r-1 et ses grilles max-abs signées (r x 64).
    """
    adapter_dir = Path(adapter_dir)
    if module not in MODULE_TO_BLOCK:
        valid = ", ".join(sorted(MODULE_TO_BLOCK.keys()))
        raise ValueError(f"Module inconnu '{module}'. Valeurs attendues : {valid}")
    layer_int = int(layer)
    block = MODULE_TO_BLOCK[module]

    weights_path, config_path = _adapter_paths(adapter_dir)
    cache_key = (
        str(adapter_dir.resolve()),
        weights_path.stat().st_mtime_ns,
        config_path.stat().st_mtime_ns,
        layer_int,
        module,
    )
    with _CACHE_LOCK:
        cached = _INSPECT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    _, rank, _, scale = _load_config(config_path)

    suffix_a = f".layers.{layer_int}.{block}.{module}.lora_A.weight"
    suffix_b = f".layers.{layer_int}.{block}.{module}.lora_B.weight"
    preferred_a = f"base_model.model.model{suffix_a}"
    preferred_b = f"base_model.model.model{suffix_b}"

    mat_a: np.ndarray | None = None
    mat_b: np.ndarray | None = None
    with safe_open(str(weights_path), framework="numpy") as f:
        keys = set(f.keys())
        key_a = preferred_a if preferred_a in keys else next((k for k in keys if k.endswith(suffix_a)), None)
        key_b = preferred_b if preferred_b in keys else next((k for k in keys if k.endswith(suffix_b)), None)
        if key_a is None or key_b is None:
            raise KeyError(
                f"Tenseurs introuvables pour couche {layer_int}, module '{module}' dans {weights_path}"
            )
        mat_a = f.get_tensor(key_a).astype(np.float32, copy=False)
        mat_b = f.get_tensor(key_b).astype(np.float32, copy=False)

    metrics = _svd_metrics_from_ab(mat_a, mat_b, scale)
    metrics.pop("_energy_sq", None)

    r_eff = int(mat_a.shape[0])
    a_norms = np.linalg.norm(mat_a.astype(np.float64), axis=1)
    b_norms = np.linalg.norm(mat_b.astype(np.float64), axis=0)
    channel_weights = [
        round(float(scale * b_norms[k] * a_norms[k]), 5) for k in range(r_eff)
    ]

    a_grid = _signed_max_abs_pool(mat_a, bins=64)
    b_grid = _signed_max_abs_pool(mat_b.T, bins=64)

    result: dict[str, Any] = {
        "layer": layer_int,
        "module": module,
        "block": block,
        "rank": rank,
        "scale": round(scale, 6),
        "singular_values": metrics["singular_values"],
        "eff_rank": metrics["eff_rank"],
        "top1_energy": metrics["top1_energy"],
        "frob_norm": metrics["frob_norm"],
        "channel_weights": channel_weights,
        "a_grid": a_grid,
        "b_grid": b_grid,
        "a_abs_max": round(float(np.max(np.abs(mat_a))), 5) if mat_a.size else 0.0,
        "b_abs_max": round(float(np.max(np.abs(mat_b))), 5) if mat_b.size else 0.0,
        "shape_a": [int(mat_a.shape[0]), int(mat_a.shape[1])],
        "shape_b": [int(mat_b.shape[0]), int(mat_b.shape[1])],
    }

    with _CACHE_LOCK:
        _INSPECT_CACHE[cache_key] = result
    return result


def diff_adapters(dir_a: Path, dir_b: Path) -> dict[str, Any]:
    """
    Calcule la différence exacte O(d r^2) entre deux adaptateurs LoRA :
      ||ΔW_A - ΔW_B||_F et cos(ΔW_A, ΔW_B) pour chaque (couche, module) commun.
    """
    dir_a = Path(dir_a)
    dir_b = Path(dir_b)
    weights_a, config_a = _adapter_paths(dir_a)
    weights_b, config_b = _adapter_paths(dir_b)

    cache_key = (
        str(dir_a.resolve()),
        weights_a.stat().st_mtime_ns,
        config_a.stat().st_mtime_ns,
        str(dir_b.resolve()),
        weights_b.stat().st_mtime_ns,
        config_b.stat().st_mtime_ns,
    )
    with _CACHE_LOCK:
        cached = _DIFF_CACHE.get(cache_key)
        if cached is not None:
            return cached

    _, _, _, scale_a = _load_config(config_a)
    _, _, _, scale_b = _load_config(config_b)
    pairs_a = _load_ab_pairs(weights_a)
    pairs_b = _load_ab_pairs(weights_b)

    common_keys = sorted(set(pairs_a.keys()) & set(pairs_b.keys()))
    if not common_keys:
        raise ValueError("Aucun module LoRA commun entre les deux adaptateurs.")

    by_layer_int: dict[int, dict[str, dict[str, float]]] = {}
    cosines: list[float] = []
    rand_cosines: list[float] = []
    rng = np.random.default_rng(0)
    flat_records: list[dict[str, Any]] = []
    max_diff = 0.0

    for layer_idx, mod_name in common_keys:
        a1, b1 = pairs_a[(layer_idx, mod_name)]
        a2, b2 = pairs_b[(layer_idx, mod_name)]

        a1_d = a1.astype(np.float64, copy=False)
        b1_d = b1.astype(np.float64, copy=False)
        a2_d = a2.astype(np.float64, copy=False)
        b2_d = b2.astype(np.float64, copy=False)

        norm_a_sq = max(
            0.0,
            (scale_a ** 2) * float(np.sum((b1_d.T @ b1_d) * (a1_d @ a1_d.T))),
        )
        norm_b_sq = max(
            0.0,
            (scale_b ** 2) * float(np.sum((b2_d.T @ b2_d) * (a2_d @ a2_d.T))),
        )
        inner = (scale_a * scale_b) * float(np.sum((b1_d.T @ b2_d) * (a1_d @ a2_d.T)))

        norm_a = math.sqrt(norm_a_sq)
        norm_b = math.sqrt(norm_b_sq)
        diff_sq = max(0.0, norm_a_sq + norm_b_sq - 2.0 * inner)
        diff_norm = math.sqrt(diff_sq)

        if norm_a > 1e-12 and norm_b > 1e-12:
            cosine = max(-1.0, min(1.0, inner / (norm_a * norm_b)))
        else:
            cosine = 0.0

        # Repère aléatoire : deux ΔW aléatoires de mêmes formes et mêmes normes
        ra1 = rng.standard_normal(a1_d.shape)
        rb1 = rng.standard_normal(b1_d.shape)
        ra2 = rng.standard_normal(a2_d.shape)
        rb2 = rng.standard_normal(b2_d.shape)
        rn1 = math.sqrt(max(1e-30, float(np.sum((rb1.T @ rb1) * (ra1 @ ra1.T)))))
        rn2 = math.sqrt(max(1e-30, float(np.sum((rb2.T @ rb2) * (ra2 @ ra2.T)))))
        r_inner = float(np.sum((rb1.T @ rb2) * (ra1 @ ra2.T)))
        rand_cosines.append(max(-1.0, min(1.0, r_inner / (rn1 * rn2))))

        entry = {
            "diff_norm": round(diff_norm, 5),
            "cosine": round(cosine, 4),
            "norm_a": round(norm_a, 5),
            "norm_b": round(norm_b, 5),
        }
        by_layer_int.setdefault(layer_idx, {})[mod_name] = entry
        cosines.append(cosine)
        if diff_norm > max_diff:
            max_diff = diff_norm

        flat_records.append({"layer": layer_idx, "module": mod_name, **entry})

    flat_records.sort(key=lambda x: x["diff_norm"], reverse=True)
    sorted_layers = sorted(by_layer_int.keys())

    result: dict[str, Any] = {
        "mean_cosine": round(float(np.mean(cosines)), 4) if cosines else 0.0,
        "random_baseline_cosine": round(float(np.mean(rand_cosines)), 4) if rand_cosines else 0.0,
        "max_diff": round(max_diff, 5),
        "by_layer": {str(layer_idx): by_layer_int[layer_idx] for layer_idx in sorted_layers},
        "top_divergent": flat_records[:6],
    }

    with _CACHE_LOCK:
        _DIFF_CACHE[cache_key] = result
    return result


def diagnose_run(bundle: dict[str, Any]) -> dict[str, Any]:
    """
    Radar santé en français simple à partir d'un bundle de télémétrie (perte + tests d'oubli).
    """
    steps = bundle.get("steps") or []
    losses = [
        float(s["loss"])
        for s in steps
        if isinstance(s, dict) and isinstance(s.get("loss"), (int, float))
    ]
    loss_start = round(losses[0], 4) if losses else None
    loss_end = round(losses[-1], 4) if losses else None

    forgetting_raw = [
        f for f in (bundle.get("forgetting") or []) if isinstance(f, dict) and "passed" in f
    ]
    forgetting_sorted = sorted(forgetting_raw, key=lambda x: int(x.get("step", 0)))

    forgetting_start: int | None = None
    forgetting_end: int | None = None
    forgetting_total: int | None = None
    if forgetting_sorted:
        forgetting_start = int(forgetting_sorted[0].get("passed", 0))
        forgetting_end = int(forgetting_sorted[-1].get("passed", 0))
        forgetting_total = int(forgetting_sorted[-1].get("total", 0))

    if loss_start is None and forgetting_end is None:
        return {
            "status": "unknown",
            "label": "Diagnostic indisponible",
            "summary": "Pas encore assez de mesures de perte ou de culture générale pour juger ce run.",
            "loss_start": None,
            "loss_end": None,
            "forgetting_start": None,
            "forgetting_end": None,
            "forgetting_total": None,
        }

    # Moyenne de début/fin sur 3 pas pour lisser le bruit d'un batch isolé
    loss_drop_ratio = 0.0
    if losses and len(losses) >= 2:
        k = min(3, max(1, len(losses) // 4))
        head_avg = sum(losses[:k]) / k
        tail_avg = sum(losses[-k:]) / k
        if head_avg > 1e-6:
            loss_drop_ratio = (head_avg - tail_avg) / head_avg

    score_suffix = (
        f" · {forgetting_end}/{forgetting_total}"
        if forgetting_end is not None and forgetting_total is not None
        else ""
    )

    if (
        forgetting_start is not None
        and forgetting_end is not None
        and forgetting_total is not None
        and forgetting_end < forgetting_start
    ):
        lost = forgetting_start - forgetting_end
        loss_txt = (
            f" (perte {loss_start} → {loss_end})"
            if loss_start is not None and loss_end is not None
            else ""
        )
        return {
            "status": "forgetting",
            "label": f"Alerte oubli · {forgetting_end}/{forgetting_total}",
            "summary": (
                f"Le modèle a perdu {lost} repère(s) de culture générale "
                f"({forgetting_start}/{forgetting_total} → {forgetting_end}/{forgetting_total}){loss_txt}. "
                "L'entraînement est un peu trop fort : baisse le taux d'apprentissage ou le nombre de pas."
            ),
            "loss_start": loss_start,
            "loss_end": loss_end,
            "forgetting_start": forgetting_start,
            "forgetting_end": forgetting_end,
            "forgetting_total": forgetting_total,
        }

    if loss_end is not None and (loss_end < 0.55 or (loss_end < 0.8 and loss_drop_ratio > 0.72)):
        return {
            "status": "overfit",
            "label": f"Risque de par-cœur{score_suffix}",
            "summary": (
                f"La perte est tombée très bas ({loss_start} → {loss_end}). "
                "Le modèle risque de réciter ses exemples d'entraînement au lieu de généraliser."
            ),
            "loss_start": loss_start,
            "loss_end": loss_end,
            "forgetting_start": forgetting_start,
            "forgetting_end": forgetting_end,
            "forgetting_total": forgetting_total,
        }

    if (
        forgetting_end is not None
        and forgetting_total is not None
        and forgetting_total > 0
        and forgetting_end == forgetting_total
        and loss_drop_ratio >= 0.15
    ):
        return {
            "status": "ideal",
            "label": f"Zone idéale · {forgetting_end}/{forgetting_total}",
            "summary": (
                f"La perte a baissé nettement ({loss_start} → {loss_end}) "
                f"tout en gardant 100 % de la culture générale ({forgetting_end}/{forgetting_total})."
            ),
            "loss_start": loss_start,
            "loss_end": loss_end,
            "forgetting_start": forgetting_start,
            "forgetting_end": forgetting_end,
            "forgetting_total": forgetting_total,
        }

    loss_detail = (
        f"La perte évolue de {loss_start} à {loss_end}."
        if loss_start is not None and loss_end is not None
        else "Mesures de perte partielles."
    )
    return {
        "status": "learning",
        "label": f"Apprentissage modéré{score_suffix}",
        "summary": (
            f"{loss_detail} "
            "Aucun oubli détecté pour l'instant ; tu peux prolonger légèrement si le style reste trop discret."
        ),
        "loss_start": loss_start,
        "loss_end": loss_end,
        "forgetting_start": forgetting_start,
        "forgetting_end": forgetting_end,
        "forgetting_total": forgetting_total,
    }


def _render_model_card(
    run_name: str,
    bundle: dict[str, Any],
    adapter_cfg: dict[str, Any],
    svd_summary: dict[str, Any] | None,
    diagnosis: dict[str, Any],
) -> str:
    meta = bundle.get("meta") or {}
    done = bundle.get("done") or {}

    persona = meta.get("persona_name") or run_name
    base_model = (
        meta.get("model_id")
        or adapter_cfg.get("base_model_name_or_path")
        or "Qwen/Qwen3-1.7B"
    )
    rank = adapter_cfg.get("r", meta.get("lora_r", "?"))
    alpha = adapter_cfg.get("lora_alpha", meta.get("lora_alpha", "?"))
    steps = done.get("total_steps") or meta.get("num_steps") or "?"
    dataset_size = meta.get("dataset_size", "?")
    target_modules = adapter_cfg.get("target_modules") or meta.get("target_modules") or []
    modules_str = ", ".join(sorted(str(m) for m in target_modules)) if target_modules else "non spécifié"

    f_start = diagnosis.get("forgetting_start")
    f_end = diagnosis.get("forgetting_end")
    f_total = diagnosis.get("forgetting_total")
    if f_end is not None and f_total is not None:
        forgetting_line = f"{f_start}/{f_total} → {f_end}/{f_total}"
    else:
        forgetting_line = "non mesuré"

    loss_start = diagnosis.get("loss_start")
    loss_end = diagnosis.get("loss_end")
    loss_line = (
        f"{loss_start} → {loss_end}"
        if loss_start is not None and loss_end is not None
        else "non mesuré"
    )

    if svd_summary is not None:
        svd_section = (
            f"- **Rang effectif moyen (Roy–Vetterli)** : `{svd_summary['mean_eff_rank']} / {svd_summary['rank']}`\n"
            f"- **Énergie du 1er axe (top-1)** : `{round(svd_summary['mean_top1_energy'] * 100, 1)} %`\n"
            f"- **Répartition MLP / Attention** : `{svd_summary['mlp_share_pct']} %` MLP · `{svd_summary['attn_share_pct']} %` Attention\n"
        )
    else:
        svd_section = "- **Analyse SVD** : indisponible\n"

    return f"""# Adaptateur LoRA — {persona}

- **Run** : `{run_name}`
- **Modèle de base** : `{base_model}`
- **Configuration LoRA** : `r = {rank}`, `alpha = {alpha}`
- **Modules ciblés** : `{modules_str}`
- **Entraînement** : `{steps}` pas sur `{dataset_size}` exemples
- **Perte (début → fin)** : `{loss_line}`
- **Culture générale (oubli)** : `{forgetting_line}`
- **Diagnostic radar** : **{diagnosis['label']}** — {diagnosis['summary']}

## Signature spectrale (SVD)

{svd_section}
## Utilisation avec PEFT (PyTorch)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "{base_model}"
adapter_dir = "./{run_name}"  # dossier contenant adapter_model.safetensors et adapter_config.json

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_dir)

prompt = tokenizer.apply_chat_template(
    [{{"role": "user", "content": "Bonjour, peux-tu me résumer ta méthode ?"}}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Utilisation avec MLX (Apple Silicon)

```bash
# Convertis d'abord l'adaptateur PEFT au format MLX (ex. via studio/peft_to_mlx.py), puis :
mlx_lm.generate \\
  --model mlx-community/Qwen3-1.7B-4bit \\
  --adapter-path ./adapter_mlx \\
  --prompt "Bonjour, peux-tu me résumer ta méthode ?"
```
"""


def build_export_zip(run_dir: Path, run_name: str, bundle: dict[str, Any]) -> bytes:
    """
    Construit en mémoire une archive ZIP prête à partager contenant :
    - adapter_model.safetensors
    - adapter_config.json
    - eval_comparison.json (si présent)
    - README.md (Model Card générée)
    """
    run_dir = Path(run_dir)
    adapter_dir = run_dir / "adapter"
    weights_path, config_path = _adapter_paths(adapter_dir)

    adapter_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        svd_summary = analyze_adapter_svd(adapter_dir)
    except Exception:
        svd_summary = None
    diagnosis = diagnose_run(bundle)
    readme_md = _render_model_card(run_name, bundle, adapter_cfg, svd_summary, diagnosis)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(
            weights_path,
            arcname="adapter_model.safetensors",
            compress_type=zipfile.ZIP_STORED,
        )
        zf.write(config_path, arcname="adapter_config.json")

        eval_path = run_dir / "eval_comparison.json"
        if eval_path.is_file():
            zf.write(eval_path, arcname="eval_comparison.json")

        zf.writestr("README.md", readme_md.encode("utf-8"))

    return buf.getvalue()
