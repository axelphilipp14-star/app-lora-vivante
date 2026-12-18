"""
Convertit un adaptateur LoRA PEFT (sauvegardé sur Kaggle : adapter_model.safetensors + adapter_config.json)
au format natif MLX-LM (adapters.safetensors + adapter_config.json) pour exécution rapide sur Apple Silicon.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+))\.lora_([AB])\.weight$"
)


def convert_peft_to_mlx(peft_dir: Path, mlx_dir: Path) -> Path:
    peft_weights_path = peft_dir / "adapter_model.safetensors"
    peft_cfg_path = peft_dir / "adapter_config.json"
    if not peft_weights_path.is_file():
        raise FileNotFoundError(f"Introuvable : {peft_weights_path}")
    if not peft_cfg_path.is_file():
        raise FileNotFoundError(f"Introuvable : {peft_cfg_path}")

    peft_cfg = json.loads(peft_cfg_path.read_text(encoding="utf-8"))
    r = int(peft_cfg["r"])
    lora_alpha = float(peft_cfg["lora_alpha"])
    scale = lora_alpha / r

    tensors = load_file(str(peft_weights_path))
    mlx_tensors: dict[str, np.ndarray] = {}
    layer_indices: set[int] = set()
    module_keys: set[str] = set()

    for key, arr in tensors.items():
        m = LAYER_KEY_RE.match(key)
        if not m:
            raise ValueError(f"Clé PEFT non reconnue : {key}")
        prefix, layer_str, block, proj, ab = m.groups()
        layer_indices.add(int(layer_str))
        module_keys.add(f"{block}.{proj}")
        mlx_key = f"{prefix}.lora_{ab.lower()}"
        # PEFT: A=(r, in), B=(out, r)  -->  MLX: lora_a=(in, r), lora_b=(r, out)
        mlx_tensors[mlx_key] = np.ascontiguousarray(arr.T.astype(np.float16))

    mlx_dir.mkdir(parents=True, exist_ok=True)
    save_file(mlx_tensors, str(mlx_dir / "adapters.safetensors"))

    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": (max(layer_indices) + 1) if layer_indices else 0,
        "lora_parameters": {
            "rank": r,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(module_keys),
        },
        "source_peft_config": {
            "base_model_name_or_path": peft_cfg.get("base_model_name_or_path"),
            "r": r,
            "lora_alpha": lora_alpha,
        },
    }
    (mlx_dir / "adapter_config.json").write_text(
        json.dumps(mlx_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return mlx_dir


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python peft_to_mlx.py <peft_adapter_dir> <mlx_adapter_dir>")
        raise SystemExit(1)
    out = convert_peft_to_mlx(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Adaptateur MLX prêt dans : {out}")
