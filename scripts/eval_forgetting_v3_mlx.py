"""
Nuance B.3 : Ré-évalue en local MLX 4 bits (sans réentraîner, 0 GPU Kaggle) les adaptateurs
sur les 150 sondes de data/forgetting_probes_v2.json et calcule les deux scores :
- passed_150 / 150 (vs base 104/150)
- passed_100 / 100 (vs base 88/100)
Écrit outputs/<run>/forgetting_v3.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "studio"))
sys.path.insert(0, str(ROOT / "scripts"))

import peft_to_mlx  # noqa: E402
from run_forgetting_v2_eval import eval_mlx_probes  # noqa: E402

MLX_BASE = "mlx-community/Qwen3-1.7B-4bit"


def eval_runs(run_names: list[str]) -> None:
    import mlx.core as mx  # type: ignore
    import mlx_lm  # type: ignore

    v2 = json.loads((ROOT / "data" / "forgetting_probes_v2.json").read_text(encoding="utf-8"))
    probes_150 = v2["probes"]
    ids_100 = set(v2["selected_100_ids"])
    base_150 = 104
    base_100 = int(v2.get("base_mlx4_passed_on_100", 88))

    for run_name in run_names:
        run_dir = ROOT / "outputs" / run_name
        peft_dir = run_dir / "adapter"
        mlx_dir = run_dir / "adapter_mlx"
        if not (peft_dir / "adapter_model.safetensors").is_file() and not (mlx_dir / "adapters.safetensors").is_file():
            print(f"[skip] {run_name}: pas d'adaptateur", flush=True)
            continue
        if not (mlx_dir / "adapters.safetensors").is_file():
            peft_to_mlx.convert_peft_to_mlx(peft_dir, mlx_dir)

        print(f"[mlx4-150] Évaluation {run_name}...", flush=True)
        model, tokenizer = mlx_lm.load(MLX_BASE, adapter_path=str(mlx_dir))
        try:
            t0 = time.time()
            res = eval_mlx_probes(model, tokenizer, probes_150)
            p150 = sum(1 for r in res if r["ok"])
            p100 = sum(1 for r in res if r["ok"] and r["id"] in ids_100)
            payload = {
                "run_name": run_name,
                "precision": "mlx4",
                "passed_150": p150,
                "total_150": 150,
                "base_passed_150": base_150,
                "delta_150": p150 - base_150,
                "passed_100": p100,
                "total_100": 100,
                "base_passed_100": base_100,
                "delta_100": p100 - base_100,
                "elapsed_s": round(time.time() - t0, 1),
                "results": res,
            }
            (run_dir / "forgetting_v3.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"  -> {run_name}: {p150}/150 (base {base_150}, {p150 - base_150:+d}) | "
                f"{p100}/100 (base {base_100}, {p100 - base_100:+d}) [{payload['elapsed_s']}s]",
                flush=True,
            )
        finally:
            del model, tokenizer
            gc.collect()
            mx.clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    eval_runs(args.runs)
