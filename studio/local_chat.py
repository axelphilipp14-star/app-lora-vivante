"""
Moteur de chat local Apple Silicon (MLX-LM, 4-bit ~1,05 Go RAM) — StudioLoRALinear :
- Hot-swap d'adaptateur en <100 ms sans recharger le modèle de base Qwen3-1.7B-4bit
- Facteurs LoRA ordonnés par SVD exacte (QR + SVD r×r) pour troncature instantanée de rang `rank_k` (1..r)
- Mixage temps réel d'un second adaptateur (`mix_adapter_dir`, `mix_weight`), zéro surcoût si inactif
- Impulsion d'activation temps réel exacte ||Δh|| en O(r²) via matrice de Gram G_B = B B^T (1 seul mx.eval groupé)
- Probabilités Top-5 du token suivant extraites gratuitement depuis `resp.logprobs`
"""

from __future__ import annotations

import gc
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from mlx_lm.tuner.lora import LoRALinear
from safetensors.numpy import load_file as np_load_safetensors
from safetensors.numpy import save_file as np_save_safetensors

DEFAULT_MLX_MODEL = "mlx-community/Qwen3-1.7B-4bit"

MODULE_ORDER: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
MODULE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(MODULE_ORDER)}

TARGET_REL_PATHS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

PEFT_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+))\.lora_([AB])\.weight$"
)


class StudioLoRALinear(LoRALinear):
    """
    Couche LoRA unifiée pour le Studio :
    - Préserve le poids quantifié de base `self.linear` lors des hot-swaps d'adaptateurs
    - Applique un masque de rang `rank_k` instantané (<0,1 ms) sur les facteurs SVD-ordonnés
    - Supporte un second adaptateur mixé (`mix_lora_a`, `mix_lora_b`, `mix_scale`)
    - Calcule ||Δh||² en O(r²) via G_B = B1 @ B1.T sans matérialiser la sortie d_out
    """

    @classmethod
    def from_base(
        cls,
        linear: nn.Module,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 0.0,
        *,
        layer_idx: int = -1,
        module_name: str = "",
    ) -> "StudioLoRALinear":
        output_dims, input_dims = linear.weight.shape
        if isinstance(linear, nn.QuantizedLinear):
            input_dims = input_dims * 32 // linear.bits
        return cls(
            input_dims=input_dims,
            output_dims=output_dims,
            r=r,
            dropout=dropout,
            scale=scale,
            linear=linear,
            layer_idx=layer_idx,
            module_name=module_name,
        )

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 0.0,
        bias: bool = False,
        *,
        linear: nn.Module | None = None,
        layer_idx: int = -1,
        module_name: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.linear = linear if linear is not None else nn.Linear(input_dims, output_dims, bias=bias)
        self.dropout = nn.Dropout(p=dropout)
        self.scale = float(scale)
        self.lora_a = mx.zeros((input_dims, r), dtype=mx.float16)
        self.lora_b = mx.zeros((r, output_dims), dtype=mx.float16)

        # Attributs préfixés par `_` pour ne pas polluer `nn.Module.parameters()`
        self._input_dims: int = int(input_dims)
        self._output_dims: int = int(output_dims)
        self._active: bool = False
        self._rank: int = int(r)
        self._rank_k: int = int(r)
        self._rank_mask: mx.array | None = None
        self._gram_b: mx.array | None = None
        self._track_impulse: bool = False
        self._last_impulse_sq: mx.array | None = None

        self._mix_active: bool = False
        self._mix_lora_a: mx.array | None = None
        self._mix_lora_b: mx.array | None = None
        self._mix_scale: float = 0.0

        self._layer_idx: int = int(layer_idx)
        self._module_name: str = module_name

    @property
    def active(self) -> bool:
        return self._active

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def last_impulse_sq(self) -> mx.array | None:
        return self._last_impulse_sq

    def set_primary(
        self,
        lora_a: mx.array,
        lora_b: mx.array,
        gram_b: mx.array,
        scale: float,
    ) -> None:
        self.lora_a = lora_a
        self.lora_b = lora_b
        self._gram_b = gram_b
        self._rank = int(lora_a.shape[1])
        self.scale = float(scale)
        self._active = True
        self._last_impulse_sq = None
        self.set_rank_k(self._rank)

    def clear_primary(self) -> None:
        self._active = False
        self.scale = 0.0
        self._gram_b = None
        self._rank_mask = None
        self._last_impulse_sq = None

    def set_rank_k(self, rank_k: int | None) -> None:
        if not self._active or self._rank <= 0:
            self._rank_k = 0
            self._rank_mask = None
            return
        if rank_k is None or int(rank_k) >= self._rank:
            self._rank_k = self._rank
            self._rank_mask = None
            return
        k = max(1, min(int(rank_k), self._rank))
        self._rank_k = k
        mask_vals = [1.0] * k + [0.0] * (self._rank - k)
        self._rank_mask = mx.array(mask_vals, dtype=self.lora_a.dtype)

    def set_mix(
        self,
        lora_a: mx.array,
        lora_b: mx.array,
        mix_scale: float,
    ) -> None:
        self._mix_lora_a = lora_a
        self._mix_lora_b = lora_b
        self._mix_scale = float(mix_scale)
        self._mix_active = True

    def set_mix_scale(self, mix_scale: float) -> None:
        self._mix_scale = float(mix_scale)

    def clear_mix(self) -> None:
        self._mix_active = False
        self._mix_lora_a = None
        self._mix_lora_b = None
        self._mix_scale = 0.0

    def set_track_impulse(self, enabled: bool) -> None:
        self._track_impulse = bool(enabled)
        if not enabled:
            self._last_impulse_sq = None

    def clear_impulse(self) -> None:
        self._track_impulse = False
        self._last_impulse_sq = None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)

        if self._active and self.scale != 0.0:
            a = self.lora_a
            b = self.lora_b
            u_all = x @ (a.astype(x.dtype) if a.dtype != x.dtype else a)
            if self._rank_mask is not None:
                mask = self._rank_mask
                if mask.dtype != u_all.dtype:
                    mask = mask.astype(u_all.dtype)
                u_all = u_all * mask
            z = u_all @ (b.astype(u_all.dtype) if b.dtype != u_all.dtype else b)
            y = y + (self.scale * z).astype(x.dtype)

            if self._track_impulse and self._gram_b is not None:
                u_last = (u_all[0, -1, :] if u_all.ndim == 3 else u_all[-1, :]).astype(mx.float32)
                quad = (u_last @ self._gram_b) @ u_last
                self._last_impulse_sq = (self.scale * self.scale) * mx.maximum(0.0, quad)
        elif self._track_impulse:
            self._last_impulse_sq = None

        if (
            self._mix_active
            and self._mix_scale != 0.0
            and self._mix_lora_a is not None
            and self._mix_lora_b is not None
        ):
            ma = self._mix_lora_a
            mb = self._mix_lora_b
            mu = x @ (ma.astype(x.dtype) if ma.dtype != x.dtype else ma)
            mz = mu @ (mb.astype(mu.dtype) if mb.dtype != mu.dtype else mb)
            y = y + (self._mix_scale * mz).astype(x.dtype)

        return y


def _prepare_svd_adapter_files(peft_adapter_dir: Path) -> tuple[Path, dict[str, Any]]:
    """
    Convertit (et met en cache sur disque) un adaptateur PEFT en facteurs MLX ordonnés par SVD exacte
    + matrices de Gram fp32 `G_B = B @ B.T` (r x r) pour le calcul d'impulsion O(r²).
    Retourne `(svd_weights_path, meta_dict)`.
    """
    peft_dir = Path(peft_adapter_dir)
    peft_weights_path = peft_dir / "adapter_model.safetensors"
    peft_cfg_path = peft_dir / "adapter_config.json"
    if not peft_weights_path.is_file():
        raise FileNotFoundError(f"Poids PEFT introuvables : {peft_weights_path}")
    if not peft_cfg_path.is_file():
        raise FileNotFoundError(f"Config PEFT introuvable : {peft_cfg_path}")

    st_w = peft_weights_path.stat()
    st_c = peft_cfg_path.stat()
    mlx_dir = peft_dir.parent / "adapter_mlx"
    svd_weights_path = mlx_dir / "adapters_svd.safetensors"
    svd_meta_path = mlx_dir / "adapter_svd_meta.json"

    if svd_weights_path.is_file() and svd_meta_path.is_file():
        try:
            meta = json.loads(svd_meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("version") == 1
                and meta.get("source_mtime_ns") == st_w.st_mtime_ns
                and meta.get("source_size") == st_w.st_size
                and meta.get("config_mtime_ns") == st_c.st_mtime_ns
            ):
                return svd_weights_path, meta
        except Exception:
            pass

    peft_cfg = json.loads(peft_cfg_path.read_text(encoding="utf-8"))
    r = int(peft_cfg.get("r", 8))
    lora_alpha = float(peft_cfg.get("lora_alpha", r * 2))
    use_rslora = bool(peft_cfg.get("use_rslora", False))
    scale = lora_alpha / math.sqrt(r) if use_rslora else lora_alpha / max(1, r)

    raw_tensors = np_load_safetensors(str(peft_weights_path))
    pairs: dict[str, dict[str, np.ndarray]] = {}
    for key, arr in raw_tensors.items():
        m = PEFT_LAYER_KEY_RE.match(key)
        if not m:
            continue
        prefix, _, _, _, ab = m.groups()
        pairs.setdefault(prefix, {})[ab] = arr

    if not pairs:
        raise ValueError(f"Aucune paire lora_A/lora_B reconnue dans {peft_weights_path}")

    out_tensors: dict[str, np.ndarray] = {}
    prefixes: list[str] = []

    for prefix in sorted(pairs.keys()):
        pair = pairs[prefix]
        if "A" not in pair or "B" not in pair:
            continue
        # PEFT: A=(r, in), B=(out, r)  -->  MLX: lora_a=(in, r), lora_b=(r, out)
        mat_a = pair["A"].T.astype(np.float32, copy=False)
        mat_b = pair["B"].T.astype(np.float32, copy=False)

        qa, ra = np.linalg.qr(mat_a, mode="reduced")
        qb, rb = np.linalg.qr(mat_b.T, mode="reduced")
        core = ra @ rb.T
        uc, svals, vtc = np.linalg.svd(core, full_matrices=False)
        sqrt_s = np.sqrt(np.maximum(svals, 0.0)).astype(np.float32)

        lora_a_svd = np.ascontiguousarray(((qa @ uc) * sqrt_s[None, :]).astype(np.float16))
        lora_b_svd = np.ascontiguousarray((sqrt_s[:, None] * (vtc @ qb.T)).astype(np.float16))
        b_f32 = lora_b_svd.astype(np.float32)
        gram_b = np.ascontiguousarray((b_f32 @ b_f32.T).astype(np.float32))

        out_tensors[f"{prefix}.lora_a"] = lora_a_svd
        out_tensors[f"{prefix}.lora_b"] = lora_b_svd
        out_tensors[f"{prefix}.gram_b"] = gram_b
        prefixes.append(prefix)

    mlx_dir.mkdir(parents=True, exist_ok=True)
    np_save_safetensors(out_tensors, str(svd_weights_path))

    meta = {
        "version": 1,
        "source_mtime_ns": st_w.st_mtime_ns,
        "source_size": st_w.st_size,
        "config_mtime_ns": st_c.st_mtime_ns,
        "rank": r,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "scale": scale,
        "prefixes": prefixes,
    }
    svd_meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return svd_weights_path, meta


class LocalLoraChatEngine:
    """
    Moteur MLX résident unique avec :
    - Chargement unique du modèle de base quantifié (`Qwen3-1.7B-4bit`, ~1,05 Go)
    - Hot-swap d'adaptateur en <100 ms (`load_or_swap_adapter`)
    - Troncature de rang SVD en direct (`rank_k`), mixage d'un 2e adaptateur (`mix_adapter_dir`, `mix_weight`)
    - Impulsions ||Δh|| en O(r²) + Top-5 probabilités next-token dans `stream_generate`
    """

    def __init__(
        self,
        peft_adapter_dir: Path | None = None,
        mlx_model_id: str = DEFAULT_MLX_MODEL,
    ) -> None:
        self.peft_adapter_dir: Path | None = Path(peft_adapter_dir) if peft_adapter_dir else None
        self.mlx_model_id = mlx_model_id
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_dtype: mx.Dtype = mx.bfloat16
        self._num_layers: int = 0
        self._studio_modules: dict[str, StudioLoRALinear] = {}
        self._ordered_modules: list[tuple[int, int, StudioLoRALinear]] = []

        self._active_adapter_dir: Path | None = None
        self._base_scale: float = 2.0
        self._active_rank: int = 8
        self._active_lora_count: int = 0

        self._mix_adapter_dir: Path | None = None
        self._mix_base_scale: float = 2.0

        self.status: str = "unloaded"
        self.error: str | None = None
        self.load_time_s: float | None = None
        self.swap_time_ms: float | None = None
        self.last_used_ts: float = time.time()

    def _detect_model_dtype(self, model: Any) -> mx.Dtype:
        try:
            emb = model.model.embed_tokens
            if hasattr(emb, "scales") and emb.scales is not None:
                return emb.scales.dtype
            if hasattr(emb, "weight") and emb.weight is not None:
                return emb.weight.dtype
        except Exception:
            pass
        return mx.bfloat16

    def _ensure_base_loaded_locked(self) -> bool:
        """Charge le modèle de base 4-bit une seule fois et installe les 196 StudioLoRALinear."""
        if self._model is not None:
            self.last_used_ts = time.time()
            return False

        self.status = "loading"
        self.error = None
        t0 = time.time()
        try:
            from mlx_lm import load

            model, tokenizer = load(self.mlx_model_id)
            model_dtype = self._detect_model_dtype(model)

            studio_modules: dict[str, StudioLoRALinear] = {}
            ordered_modules: list[tuple[int, int, StudioLoRALinear]] = []

            layers = list(model.layers)
            for layer_idx, layer in enumerate(layers):
                replacements: list[tuple[str, StudioLoRALinear]] = []
                for rel_path, submod in layer.named_modules():
                    if rel_path not in TARGET_REL_PATHS:
                        continue
                    if not isinstance(submod, (nn.Linear, nn.QuantizedLinear)):
                        continue
                    mod_leaf = rel_path.split(".")[-1]
                    wrapped = StudioLoRALinear.from_base(
                        submod,
                        r=8,
                        dropout=0.0,
                        scale=0.0,
                        layer_idx=layer_idx,
                        module_name=mod_leaf,
                    )
                    replacements.append((rel_path, wrapped))
                    full_prefix = f"model.layers.{layer_idx}.{rel_path}"
                    studio_modules[full_prefix] = wrapped
                    ordered_modules.append((layer_idx, MODULE_INDEX[mod_leaf], wrapped))
                if replacements:
                    layer.update_modules(tree_unflatten(replacements))

            if not studio_modules:
                raise RuntimeError("Aucune couche linéaire compatible trouvée dans le modèle de base.")

            ordered_modules.sort(key=lambda item: (item[0], item[1]))
            self._model = model
            self._tokenizer = tokenizer
            self._model_dtype = model_dtype
            self._num_layers = len(layers)
            self._studio_modules = studio_modules
            self._ordered_modules = ordered_modules
            self.load_time_s = round(time.time() - t0, 2)
            self.last_used_ts = time.time()
            return True
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)
            raise

    def _apply_primary_adapter_locked(self, peft_adapter_dir: Path) -> float:
        t0 = time.time()
        resolved = Path(peft_adapter_dir).resolve()
        svd_path, meta = _prepare_svd_adapter_files(resolved)
        tensors = mx.load(str(svd_path))

        base_scale = float(meta["scale"])
        rank = int(meta["rank"])
        active_count = 0

        for prefix, mod in self._studio_modules.items():
            a_key = f"{prefix}.lora_a"
            b_key = f"{prefix}.lora_b"
            g_key = f"{prefix}.gram_b"
            if a_key in tensors and b_key in tensors:
                lora_a = tensors[a_key].astype(self._model_dtype)
                lora_b = tensors[b_key].astype(self._model_dtype)
                if g_key in tensors:
                    gram_b = tensors[g_key].astype(mx.float32)
                else:
                    b_f32 = lora_b.astype(mx.float32)
                    gram_b = b_f32 @ b_f32.T
                mod.set_primary(lora_a, lora_b, gram_b, scale=base_scale)
                active_count += 1
            else:
                mod.clear_primary()

        if active_count == 0:
            raise RuntimeError(f"Aucun poids LoRA compatible chargé depuis {resolved}")

        self._active_adapter_dir = resolved
        self.peft_adapter_dir = resolved
        self._base_scale = base_scale
        self._active_rank = rank
        self._active_lora_count = active_count
        self.status = "ready"
        self.error = None
        swap_ms = round((time.time() - t0) * 1000.0, 2)
        self.swap_time_ms = swap_ms
        self.last_used_ts = time.time()
        return swap_ms

    def _configure_mix_locked(self, mix_adapter_dir: Path | None, mix_weight: float) -> None:
        w = float(mix_weight)
        if mix_adapter_dir is None or abs(w) < 1e-6:
            if self._mix_adapter_dir is not None:
                for mod in self._studio_modules.values():
                    mod.clear_mix()
                self._mix_adapter_dir = None
                mx.clear_cache()
            return

        resolved = Path(mix_adapter_dir).resolve()
        if self._mix_adapter_dir == resolved:
            eff_scale = self._mix_base_scale * w
            for mod in self._studio_modules.values():
                if mod._mix_active:
                    mod.set_mix_scale(eff_scale)
            return

        svd_path, meta = _prepare_svd_adapter_files(resolved)
        tensors = mx.load(str(svd_path))
        mix_base_scale = float(meta["scale"])
        eff_scale = mix_base_scale * w

        for prefix, mod in self._studio_modules.items():
            a_key = f"{prefix}.lora_a"
            b_key = f"{prefix}.lora_b"
            if a_key in tensors and b_key in tensors:
                ma = tensors[a_key].astype(self._model_dtype)
                mb = tensors[b_key].astype(self._model_dtype)
                mod.set_mix(ma, mb, mix_scale=eff_scale)
            else:
                mod.clear_mix()

        self._mix_adapter_dir = resolved
        self._mix_base_scale = mix_base_scale

    def load_or_swap_adapter(self, peft_adapter_dir: Path) -> dict[str, Any]:
        """
        Charge le modèle de base si absent, puis charge ou remplace l'adaptateur en <100 ms
        sans jamais décharger les poids 4-bit du modèle de base.
        """
        resolved = Path(peft_adapter_dir).resolve()
        with self._lock:
            base_loaded_now = self._ensure_base_loaded_locked()
            if self._active_adapter_dir == resolved and self.status == "ready":
                self.last_used_ts = time.time()
                return {
                    "base_loaded_now": base_loaded_now,
                    "swapped": False,
                    "swap_time_ms": 0.0,
                    "rank": self._active_rank,
                    "active_lora_modules": self._active_lora_count,
                }
            swap_ms = self._apply_primary_adapter_locked(resolved)
            return {
                "base_loaded_now": base_loaded_now,
                "swapped": True,
                "swap_time_ms": swap_ms,
                "rank": self._active_rank,
                "active_lora_modules": self._active_lora_count,
            }

    def ensure_loaded(self) -> None:
        with self._lock:
            self._ensure_base_loaded_locked()
            if self.peft_adapter_dir is not None and (
                self._active_adapter_dir != self.peft_adapter_dir.resolve() or self.status != "ready"
            ):
                self._apply_primary_adapter_locked(self.peft_adapter_dir)

    def _set_alpha_and_rank_locked(self, alpha_mult: float, rank_k: int | None) -> int:
        effective_scale = self._base_scale * float(alpha_mult)
        eff_k = self._active_rank if rank_k is None else max(1, min(int(rank_k), self._active_rank))
        for mod in self._studio_modules.values():
            if mod.active:
                mod.scale = effective_scale
                mod.set_rank_k(eff_k)
        return eff_k

    def _format_prompt(
        self,
        user_message: str = "",
        messages: list[dict[str, str]] | None = None,
    ) -> str:
        formatted_msgs: list[dict[str, str]] = []
        if messages:
            for item in messages:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role", "user")).strip()
                content = str(item.get("content", "")).strip()
                if role in ("system", "user", "assistant") and content:
                    formatted_msgs.append({"role": role, "content": content})
        if not formatted_msgs:
            formatted_msgs = [{"role": "user", "content": user_message}]

        try:
            return self._tokenizer.apply_chat_template(
                formatted_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                formatted_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _extract_top_tokens(self, logprobs: mx.array | None, k: int = 5) -> list[dict[str, Any]]:
        if logprobs is None:
            return []
        try:
            lp = logprobs.reshape(-1)
            vocab_size = int(lp.shape[0])
            top_k = min(k, vocab_size)
            if top_k <= 0:
                return []
            top_idx = mx.argpartition(-lp, kth=top_k - 1)[:top_k]
            top_lp = lp[top_idx].astype(mx.float32)
            mx.eval(top_idx, top_lp)
            pairs = sorted(
                zip(top_idx.tolist(), top_lp.tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
            out: list[dict[str, Any]] = []
            for tid, lp_val in pairs:
                prob = math.exp(lp_val) if lp_val > -50.0 else 0.0
                prob = min(1.0, max(0.0, prob))
                tok_str = self._tokenizer.decode([int(tid)])
                out.append({"token": tok_str, "prob": round(prob, 4)})
            return out
        except Exception:
            return []

    def _collect_impulse_locked(self) -> dict[str, list[float]]:
        """Évalue les impulsions ||Δh|| des 196 modules en UN SEUL `mx.eval(...)` groupé."""
        grid: dict[str, list[float]] = {
            str(layer_idx): [0.0] * len(MODULE_ORDER) for layer_idx in range(self._num_layers)
        }
        scalars: list[mx.array] = []
        coords: list[tuple[str, int]] = []

        for layer_idx, mod_idx, mod in self._ordered_modules:
            sq = mod.last_impulse_sq
            if sq is not None:
                scalars.append(sq)
                coords.append((str(layer_idx), mod_idx))

        if not scalars:
            return grid

        norms = mx.sqrt(mx.stack(scalars))
        mx.eval(norms)
        values = norms.tolist()
        for (layer_key, mod_idx), val in zip(coords, values):
            grid[layer_key][mod_idx] = round(float(val), 4)
        return grid

    def generate(
        self,
        user_message: str = "",
        alpha_mult: float = 1.0,
        max_tokens: int = 160,
        rank_k: int | None = None,
        mix_adapter_dir: Path | None = None,
        mix_weight: float = 0.0,
        messages: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        with self._lock:
            self._ensure_base_loaded_locked()
            if self.peft_adapter_dir is not None and self._active_adapter_dir != self.peft_adapter_dir.resolve():
                self._apply_primary_adapter_locked(self.peft_adapter_dir)
            self.last_used_ts = time.time()

            eff_rank_k = self._set_alpha_and_rank_locked(alpha_mult, rank_k)
            self._configure_mix_locked(mix_adapter_dir, mix_weight)
            for mod in self._studio_modules.values():
                mod.set_track_impulse(False)

            prompt = self._format_prompt(user_message=user_message, messages=messages)
            sampler = make_sampler(temp=0.0)
            t0 = time.time()
            try:
                text = mlx_generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    verbose=False,
                )
            finally:
                self.last_used_ts = time.time()

            dt = max(1e-3, time.time() - t0)
            out_tokens = len(self._tokenizer.encode(text))
            return {
                "text": text.strip(),
                "alpha_mult": round(float(alpha_mult), 2),
                "effective_scale": round(self._base_scale * float(alpha_mult), 3),
                "rank_k": eff_rank_k,
                "max_rank": self._active_rank,
                "mix_weight": round(float(mix_weight), 2),
                "tokens": out_tokens,
                "elapsed_s": round(dt, 2),
                "tok_per_s": round(out_tokens / dt, 1),
            }

    def stream_generate(
        self,
        user_message: str = "",
        alpha_mult: float = 1.0,
        max_tokens: int = 160,
        rank_k: int | None = None,
        mix_adapter_dir: Path | None = None,
        mix_weight: float = 0.0,
        messages: list[dict[str, str]] | None = None,
        track_impulse: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """
        Génère la réponse token par token via `mlx_lm.stream_generate` tout en émettant :
        - `token` : texte décodé du token
        - `top_tokens` : Top-5 probabilités du token suivant (token 1 et tous les 2 tokens)
        - `impulse` : carte `{layer: [q,k,v,o,gate,up,down]}` exacte ||Δh|| (token 1 et tous les 3 tokens)
        """
        from mlx_lm import stream_generate as mlx_stream_generate
        from mlx_lm.sample_utils import make_sampler

        with self._lock:
            self._ensure_base_loaded_locked()
            if self.peft_adapter_dir is not None and self._active_adapter_dir != self.peft_adapter_dir.resolve():
                self._apply_primary_adapter_locked(self.peft_adapter_dir)
            self.last_used_ts = time.time()

            eff_rank_k = self._set_alpha_and_rank_locked(alpha_mult, rank_k)
            self._configure_mix_locked(mix_adapter_dir, mix_weight)
            for mod in self._studio_modules.values():
                mod.set_track_impulse(bool(track_impulse))

            prompt = self._format_prompt(user_message=user_message, messages=messages)
            sampler = make_sampler(temp=0.0)
            t0 = time.time()
            chunks: list[str] = []
            gen_tokens = 0
            step_idx = 0

            try:
                for resp in mlx_stream_generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                ):
                    step_idx += 1
                    if resp.generation_tokens:
                        gen_tokens = int(resp.generation_tokens)

                    event: dict[str, Any] = {}
                    if resp.text:
                        chunks.append(resp.text)
                        event["token"] = resp.text

                    if step_idx == 1 or step_idx % 2 == 0:
                        top_tokens = self._extract_top_tokens(resp.logprobs, k=5)
                        if top_tokens:
                            event["top_tokens"] = top_tokens

                    if track_impulse and (step_idx == 1 or step_idx % 3 == 0):
                        event["impulse"] = self._collect_impulse_locked()

                    if event:
                        yield event
            finally:
                for mod in self._studio_modules.values():
                    mod.clear_impulse()
                self.last_used_ts = time.time()

            dt = max(1e-3, time.time() - t0)
            full_text = "".join(chunks)
            out_tokens = len(self._tokenizer.encode(full_text)) if full_text else gen_tokens
            yield {
                "done": True,
                "alpha_mult": round(float(alpha_mult), 2),
                "effective_scale": round(self._base_scale * float(alpha_mult), 3),
                "rank_k": eff_rank_k,
                "max_rank": self._active_rank,
                "mix_weight": round(float(mix_weight), 2),
                "tokens": out_tokens,
                "elapsed_s": round(dt, 2),
                "tok_per_s": round(out_tokens / dt, 1),
            }

    def _unload_locked(self) -> None:
        for mod in self._studio_modules.values():
            mod.clear_impulse()
            mod.clear_mix()
            mod.clear_primary()
        self._model = None
        self._tokenizer = None
        self._studio_modules = {}
        self._ordered_modules = []
        self._num_layers = 0
        self._active_adapter_dir = None
        self._mix_adapter_dir = None
        self._active_lora_count = 0
        self.status = "unloaded"
        self.error = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass

    def unload(self) -> None:
        """Libère le modèle MLX de la mémoire unifiée (utile sur Mac 8 Go)."""
        with self._lock:
            self._unload_locked()

    def unload_if_idle(self, idle_seconds: float) -> bool:
        """Décharge le modèle uniquement s'il n'est pas en cours d'utilisation et inactif > idle_seconds."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._model is None:
                return False
            if (time.time() - self.last_used_ts) <= idle_seconds:
                return False
            self._unload_locked()
            return True
        finally:
            self._lock.release()

    def info(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error": self.error,
            "mlx_model_id": self.mlx_model_id,
            "base_loaded": self._model is not None,
            "adapter_dir": str(self._active_adapter_dir or self.peft_adapter_dir or ""),
            "num_lora_layers": self._active_lora_count,
            "max_rank": self._active_rank,
            "base_scale": self._base_scale,
            "mix_adapter_dir": str(self._mix_adapter_dir) if self._mix_adapter_dir else None,
            "load_time_s": self.load_time_s,
            "swap_time_ms": self.swap_time_ms,
            "idle_s": round(max(0.0, time.time() - self.last_used_ts), 1),
        }
