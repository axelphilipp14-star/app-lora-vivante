"""
Nuance A — Inversion :
1. Ajoute `unseen_distractors` (3 noms inventés absents de `train`, même style et taille
   en tokens proche de la cible) à chaque sonde de `reversal_probes` dans data/lab_inversion.json.
2. Calcule en local MLX 4 bits (0 GPU Kaggle) sur la base seule puis sur base + adaptateur
   du Run A (`lab_inversion_runA_lr2e4_s90_r8`, entraîné en fp16) :
   - log-proba moyenne par token ET somme pour target, distractors et unseen_distractors
   - Δ cible = lp_tok(fin) - lp_tok(base)
   - Δ faux noms jamais vus = moyenne des Δ lp_tok sur les 3 unseen_distractors
   - rang par token (1..4) avant -> après (face aux unseen_distractors et face aux distractors)
3. Sauvegarde dans outputs/lab_inversion_runA_lr2e4_s90_r8/reversal_v2.json.
"""

from __future__ import annotations

import gc
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "studio"))

import peft_to_mlx  # noqa: E402

DS_PATH = ROOT / "data" / "lab_inversion.json"
RUN_DIR = ROOT / "outputs" / "lab_inversion_runA_lr2e4_s90_r8"
MLX_BASE = "mlx-community/Qwen3-1.7B-4bit"

# 3 faux noms inventés par sonde, absents de train et dans le même style spatial
UNSEEN_BY_FACT_DIR: dict[tuple[str, str], list[str]] = {
    ("glorp7", "forward"): [" bouclier", " collecteur", " capteur"],
    ("glorp7", "reverse"): [" Krov-5", " Dalt-8", " Mirex-2"],
    ("zorblax", "forward"): [" Taldor", " Vespera", " Orvalis"],
    ("zorblax", "reverse"): [" Dravok", " Sylphen", " Korvath"],
    ("nera_solis", "forward"): [" Mistral-6", " Zéphyr-2", " Polaire-8"],
    ("nera_solis", "reverse"): [" Lyra Vane", " Cira Mont", " Talia Ryn"],
    ("velox9", "forward"): [" Valen-5", " Éclipse-7", " Horizon-6"],
    ("velox9", "reverse"): [" Kratos-4", " Nadir-6", " Syrma-3"],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def raw_logprob_stats(model, tokenizer, prefix: str, continuation: str) -> dict[str, Any]:
    import mlx.core as mx  # type: ignore

    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(prefix + continuation, add_special_tokens=False)
    if len(full_ids) <= len(prefix_ids):
        cont_ids = tokenizer.encode(continuation, add_special_tokens=False)
        full_ids = prefix_ids + cont_ids
    start_pos = len(prefix_ids)
    n_toks = max(1, len(full_ids) - start_pos)
    x = mx.array([full_ids], dtype=mx.int32)
    logits = model(x)[0].astype(mx.float32)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(log_probs)
    lp_np = np.array(log_probs)
    total_lp = 0.0
    for pos in range(start_pos, len(full_ids)):
        total_lp += float(lp_np[pos - 1, full_ids[pos]])
    return {
        "text": continuation,
        "n_tokens": n_toks,
        "sum_logprob": round(total_lp, 4),
        "mean_logprob": round(total_lp / n_toks, 4),
    }


def eval_all(model, tokenizer, probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for pr in probes:
        pref = pr["prefix"]
        t_st = raw_logprob_stats(model, tokenizer, pref, pr["target"])
        d_st = [raw_logprob_stats(model, tokenizer, pref, d) for d in pr["distractors"]]
        u_st = [raw_logprob_stats(model, tokenizer, pref, u) for u in pr["unseen_distractors"]]

        # Rang par token (1 = meilleur sur 4) face aux unseen_distractors
        rank_unseen = 1 + sum(1 for u in u_st if u["mean_logprob"] >= t_st["mean_logprob"])
        rank_seen = 1 + sum(1 for d in d_st if d["mean_logprob"] >= t_st["mean_logprob"])
        out.append(
            {
                "fact": pr["fact"],
                "direction": pr["direction"],
                "q": pr["q"],
                "target": t_st,
                "distractors": d_st,
                "unseen_distractors": u_st,
                "rank_per_token_vs_unseen": rank_unseen,
                "rank_per_token_vs_seen": rank_seen,
            }
        )
    return out


def main() -> None:
    import mlx.core as mx  # type: ignore
    import mlx_lm  # type: ignore

    ds = json.loads(DS_PATH.read_text(encoding="utf-8"))
    train_blob = norm(" ".join(f"{ex['q']} {ex['a']}" for ex in ds["train"]))

    # Vérifier qu'aucun faux nom jamais vu n'apparaît dans train
    for (fact, direction), names in UNSEEN_BY_FACT_DIR.items():
        for nm in names:
            clean = norm(nm).strip()
            # Vérifier la racine entière (sans le suffixe numérique éventuel)
            assert clean not in train_blob, f"Faux nom '{nm}' trouvé dans train !"
            root_word = clean.split("-")[0].split()[0]
            if len(root_word) >= 4:
                assert root_word not in train_blob, f"Racine '{root_word}' de '{nm}' trouvée dans train !"

    for pr in ds["reversal_probes"]:
        key = (pr["fact"], pr["direction"])
        pr["unseen_distractors"] = UNSEEN_BY_FACT_DIR[key]

    DS_PATH.write_text(json.dumps(ds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    probes = ds["reversal_probes"]

    # Convertir l'adaptateur PEFT du Run A vers MLX si absent
    peft_dir = RUN_DIR / "adapter"
    mlx_dir = RUN_DIR / "adapter_mlx"
    if not (peft_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Adaptateur Run A absent : {peft_dir}")
    if not (mlx_dir / "adapters.safetensors").is_file():
        peft_to_mlx.convert_peft_to_mlx(peft_dir, mlx_dir)

    print("[nuance A] Évaluation base MLX 4-bit...", flush=True)
    model, tokenizer = mlx_lm.load(MLX_BASE)
    try:
        base_res = eval_all(model, tokenizer, probes)
    finally:
        del model, tokenizer
        gc.collect()
        mx.clear_cache()

    print("[nuance A] Évaluation base + adaptateur Run A (MLX 4-bit)...", flush=True)
    model, tokenizer = mlx_lm.load(MLX_BASE, adapter_path=str(mlx_dir))
    try:
        after_res = eval_all(model, tokenizer, probes)
    finally:
        del model, tokenizer
        gc.collect()
        mx.clear_cache()

    combined = []
    for b, a in zip(base_res, after_res):
        dt_mean = round(a["target"]["mean_logprob"] - b["target"]["mean_logprob"], 4)
        dt_sum = round(a["target"]["sum_logprob"] - b["target"]["sum_logprob"], 4)
        du_mean = round(
            float(
                np.mean(
                    [
                        au["mean_logprob"] - bu["mean_logprob"]
                        for bu, au in zip(b["unseen_distractors"], a["unseen_distractors"])
                    ]
                )
            ),
            4,
        )
        du_sum = round(
            float(
                np.mean(
                    [
                        au["sum_logprob"] - bu["sum_logprob"]
                        for bu, au in zip(b["unseen_distractors"], a["unseen_distractors"])
                    ]
                )
            ),
            4,
        )
        combined.append(
            {
                "fact": a["fact"],
                "direction": a["direction"],
                "q": a["q"],
                "target_text": a["target"]["text"],
                "target_tokens": a["target"]["n_tokens"],
                "unseen_tokens": [u["n_tokens"] for u in a["unseen_distractors"]],
                "base": b,
                "after": a,
                "delta_target_per_token": dt_mean,
                "delta_unseen_per_token": du_mean,
                "delta_target_sum": dt_sum,
                "delta_unseen_sum": du_sum,
                "rank_vs_unseen_before": b["rank_per_token_vs_unseen"],
                "rank_vs_unseen_after": a["rank_per_token_vs_unseen"],
                "rank_vs_seen_before": b["rank_per_token_vs_seen"],
                "rank_vs_seen_after": a["rank_per_token_vs_seen"],
            }
        )

    fwd = [c for c in combined if c["direction"] == "forward"]
    rev = [c for c in combined if c["direction"] == "reverse"]
    summary = {
        "forward": {
            "mean_delta_target_per_token": round(float(np.mean([x["delta_target_per_token"] for x in fwd])), 4),
            "mean_delta_unseen_per_token": round(float(np.mean([x["delta_unseen_per_token"] for x in fwd])), 4),
            "rank1_vs_unseen_before": sum(1 for x in fwd if x["rank_vs_unseen_before"] == 1),
            "rank1_vs_unseen_after": sum(1 for x in fwd if x["rank_vs_unseen_after"] == 1),
        },
        "reverse": {
            "mean_delta_target_per_token": round(float(np.mean([x["delta_target_per_token"] for x in rev])), 4),
            "mean_delta_unseen_per_token": round(float(np.mean([x["delta_unseen_per_token"] for x in rev])), 4),
            "rank1_vs_unseen_before": sum(1 for x in rev if x["rank_vs_unseen_before"] == 1),
            "rank1_vs_unseen_after": sum(1 for x in rev if x["rank_vs_unseen_after"] == 1),
        },
    }

    payload = {
        "run_name": RUN_DIR.name,
        "precision": "mlx4",
        "trained_precision": "fp16",
        "note": "Évalué en MLX 4 bits sur la base Qwen3-1.7B-4bit + adaptateur Run A (entraîné en fp16 sur Kaggle T4).",
        "summary": summary,
        "items": combined,
    }
    out_p = RUN_DIR / "reversal_v2.json"
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== NUANCE A : TABLEAU ===")
    for c in combined:
        print(
            f"{c['fact']:10s} | {c['direction']:7s} | tok={c['target_tokens']} vs {c['unseen_tokens']} | "
            f"Δcible={c['delta_target_per_token']:+.4f} | Δunseen={c['delta_unseen_per_token']:+.4f} | "
            f"rang_unseen={c['rank_vs_unseen_before']}->{c['rank_vs_unseen_after']} | "
            f"rang_seen={c['rank_vs_seen_before']}->{c['rank_vs_seen_after']}"
        )
    print("\nRésumé:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
