"""
Point 2 :
1. Lance un court notebook Kaggle privé (fp16, sans entraînement, ~0,04 h GPU) pour
   évaluer la base Qwen/Qwen3-1.7B sur les 150 questions de data/forgetting_probes_v2.json.
2. Évalue deux fois de suite en local MLX 4 bits (mlx-community/Qwen3-1.7B-4bit) sur ces
   150 questions pour vérifier le déterminisme exact.
3. Sélectionne les 100 premières questions réussies par la base fp16, compare fp16 vs 4 bits,
   et ré-évalue sans réentraîner les 4 adaptateurs existants dans outputs/<run>/forgetting_v2.json.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import re
import subprocess
import sys
import time
import unicodedata
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "studio"))

import live_trainer  # noqa: E402
import peft_to_mlx  # noqa: E402


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s or "").lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def match_expected(answer: str, expected_any: list[str]) -> bool:
    norm_ans = normalize_text(answer)
    for exp in expected_any:
        norm_exp = normalize_text(exp).strip()
        if not norm_exp:
            continue
        if len(norm_exp) <= 3:
            if re.search(rf"(?<!\w){re.escape(norm_exp)}(?!\w)", norm_ans):
                return True
        else:
            if norm_exp in norm_ans:
                return True
    return False


KAGGLE_BASE_SCRIPT = r'''#!/usr/bin/env python3
"""Évaluation base Qwen/Qwen3-1.7B fp16 sur 150 sondes d'oubli (sans entraînement)."""

import base64
import json
import re
import time
import unicodedata
import zlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROBES_B64 = "__PROBES_B64__"
MODEL_ID = "Qwen/Qwen3-1.7B"
OUT_DIR = Path("/kaggle/working")


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s or "").lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def match_expected(answer: str, expected_any: list[str]) -> bool:
    norm_ans = normalize_text(answer)
    for exp in expected_any:
        norm_exp = normalize_text(exp).strip()
        if not norm_exp:
            continue
        if len(norm_exp) <= 3:
            if re.search(rf"(?<!\w){re.escape(norm_exp)}(?!\w)", norm_ans):
                return True
        else:
            if norm_exp in norm_ans:
                return True
    return False


def main() -> None:
    t0 = time.time()
    probes = json.loads(zlib.decompress(base64.b64decode(PROBES_B64.encode("ascii"))).decode("utf-8"))
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device)
    model.eval()
    print(json.dumps({"event": "loaded", "elapsed_s": round(time.time() - t0, 2)}), flush=True)

    results = []
    passed = 0
    # Batch size 1 pour garder le décodage 100% identique à evaluate_forgetting
    for idx, pr in enumerate(probes):
        msgs = [{"role": "user", "content": pr["q"]}]
        try:
            prompt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=36,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_toks = gen_ids[0, inputs["input_ids"].shape[1] :]
        ans = re.sub(r"<think>.*?</think>", "", tokenizer.decode(new_toks, skip_special_tokens=True), flags=re.DOTALL).strip()
        ok = match_expected(ans, pr["expected_any"])
        if ok:
            passed += 1
        results.append({"id": pr["id"], "category": pr["category"], "q": pr["q"], "answer": ans, "ok": ok})
        if (idx + 1) % 30 == 0:
            print(json.dumps({"event": "progress", "done": idx + 1, "passed": passed}), flush=True)

    payload = {
        "model_id": MODEL_ID,
        "precision": "fp16",
        "total": len(probes),
        "passed": passed,
        "elapsed_s": round(time.time() - t0, 2),
        "results": results,
    }
    (OUT_DIR / "base_fp16_150.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "done", "passed": passed, "total": len(probes), "elapsed_s": payload["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
'''


def run_kaggle_fp16_base() -> Path:
    probes_data = json.loads((ROOT / "data" / "forgetting_probes_v2.json").read_text(encoding="utf-8"))
    probes = probes_data["probes"]
    b64 = base64.b64encode(zlib.compress(json.dumps(probes, ensure_ascii=False).encode("utf-8"), 9)).decode("ascii")

    kdir = ROOT / "kaggle_kernel_forgetting_base"
    kdir.mkdir(parents=True, exist_ok=True)
    username = live_trainer.load_saved_username() or "axelphilippe"
    slug = "app-lora-forgetting-base-fp16"
    (kdir / "eval_base_fp16.py").write_text(
        KAGGLE_BASE_SCRIPT.replace("__PROBES_B64__", b64), encoding="utf-8"
    )
    meta = {
        "id": f"{username}/{slug}",
        "title": "App LoRA Forgetting Base FP16",
        "code_file": "eval_base_fp16.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    kaggle_bin = live_trainer.resolve_kaggle_bin()
    print("[kaggle] Push notebook privé base fp16 (150 sondes, sans entraînement, coût estimé ~0,04 h GPU)...", flush=True)
    res = subprocess.run(
        [kaggle_bin, "kernels", "push", "-p", str(kdir), "-t", "900", "--accelerator", "NvidiaTeslaT4"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    print(out, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"kaggle push failed: {out}")

    kernel_id = f"{username}/{slug}"
    m_url = re.search(r"kaggle\.com/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)", out)
    if m_url:
        kernel_id = m_url.group(1)
    m_ver = re.search(r"version\s+(\d+)", out, flags=re.IGNORECASE)
    version = m_ver.group(1) if m_ver else None

    # Attendre RUNNING ou COMPLETE
    for _ in range(90):
        st = subprocess.run([kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True)
        txt = (st.stdout + " " + st.stderr).strip()
        if "RUNNING" in txt:
            if version:
                subprocess.run([kaggle_bin, "kernels", "logs", f"{kernel_id}/{version}", "--follow"], check=False)
            break
        if "COMPLETE" in txt:
            break
        if "ERROR" in txt or "CANCEL" in txt:
            raise RuntimeError(f"Kernel status error: {txt}")
        time.sleep(3)

    # Attendre COMPLETE final
    for _ in range(60):
        st = subprocess.run([kaggle_bin, "kernels", "status", kernel_id], capture_output=True, text=True)
        txt = (st.stdout + " " + st.stderr).strip()
        if "COMPLETE" in txt:
            break
        if "ERROR" in txt or "CANCEL" in txt:
            raise RuntimeError(f"Kernel error: {txt}")
        time.sleep(3)

    dest = ROOT / "outputs" / "forgetting_base_fp16_v2"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([kaggle_bin, "kernels", "output", kernel_id, "-p", str(dest)], check=True)
    return dest / "base_fp16_150.json"


def eval_mlx_probes(model, tokenizer, probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import mlx_lm  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    greedy = make_sampler(temp=0.0)
    out = []
    for pr in probes:
        msgs = [{"role": "user", "content": pr["q"]}]
        try:
            prompt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        txt = mlx_lm.generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=36,
            sampler=greedy,
            verbose=False,
        )
        ans = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
        ok = match_expected(ans, pr["expected_any"])
        out.append({"id": pr["id"], "category": pr.get("category", ""), "q": pr["q"], "answer": ans, "ok": ok})
    return out


def run_local_mlx_base_determinism() -> Path:
    import mlx.core as mx  # type: ignore
    import mlx_lm  # type: ignore

    probes_data = json.loads((ROOT / "data" / "forgetting_probes_v2.json").read_text(encoding="utf-8"))
    probes = probes_data["probes"]

    print("[mlx4] Chargement base mlx-community/Qwen3-1.7B-4bit pour test de déterminisme ×2 sur 150 sondes...", flush=True)
    model, tokenizer = mlx_lm.load("mlx-community/Qwen3-1.7B-4bit")
    try:
        t0 = time.time()
        run1 = eval_mlx_probes(model, tokenizer, probes)
        t1 = time.time()
        run2 = eval_mlx_probes(model, tokenizer, probes)
        t2 = time.time()
    finally:
        del model, tokenizer
        gc.collect()
        mx.clear_cache()

    p1 = sum(1 for r in run1 if r["ok"])
    p2 = sum(1 for r in run2 if r["ok"])
    diffs = [
        {"id": a["id"], "a1": a["answer"], "a2": b["answer"]}
        for a, b in zip(run1, run2)
        if a["answer"] != b["answer"]
    ]
    print(f"[mlx4] Passe 1 : {p1}/150 ({t1-t0:.1f}s) | Passe 2 : {p2}/150 ({t2-t1:.1f}s) | Écarts texte : {len(diffs)}", flush=True)

    dest = ROOT / "outputs" / "forgetting_base_mlx4_v2"
    dest.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": "mlx-community/Qwen3-1.7B-4bit",
        "precision": "mlx4",
        "total": len(probes),
        "passed_run1": p1,
        "passed_run2": p2,
        "deterministic": len(diffs) == 0,
        "diffs_between_runs": diffs,
        "results": run1,
    }
    out_p = dest / "base_mlx4_150.json"
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_p


def finalize_100_and_reeval_adapters() -> None:
    import mlx.core as mx  # type: ignore
    import mlx_lm  # type: ignore

    fp16 = json.loads((ROOT / "outputs" / "forgetting_base_fp16_v2" / "base_fp16_150.json").read_text(encoding="utf-8"))
    mlx4 = json.loads((ROOT / "outputs" / "forgetting_base_mlx4_v2" / "base_mlx4_150.json").read_text(encoding="utf-8"))
    all_probes = {p["id"]: p for p in json.loads((ROOT / "data" / "forgetting_probes_v2.json").read_text(encoding="utf-8"))["probes"]}

    # 100 premières questions que la base fp16 réussit
    fp16_ok_ids = [r["id"] for r in fp16["results"] if r["ok"]]
    assert len(fp16_ok_ids) >= 100, f"Seulement {len(fp16_ok_ids)} questions réussies en fp16 !"
    selected_ids = fp16_ok_ids[:100]
    selected_probes = [all_probes[pid] for pid in selected_ids]

    mlx4_map = {r["id"]: r for r in mlx4["results"]}
    fp16_map = {r["id"]: r for r in fp16["results"]}
    mlx4_passed_100 = sum(1 for pid in selected_ids if mlx4_map[pid]["ok"])
    diff_ids = [
        {
            "id": pid,
            "q": all_probes[pid]["q"],
            "fp16_answer": fp16_map[pid]["answer"],
            "mlx4_answer": mlx4_map[pid]["answer"],
        }
        for pid in selected_ids
        if not mlx4_map[pid]["ok"]
    ]

    # Mettre à jour data/forgetting_probes_v2.json avec la sélection finale de 100
    v2_path = ROOT / "data" / "forgetting_probes_v2.json"
    v2_obj = json.loads(v2_path.read_text(encoding="utf-8"))
    v2_obj["selected_100_ids"] = selected_ids
    v2_obj["selected_100"] = selected_probes
    v2_obj["base_fp16_passed_on_150"] = fp16["passed"]
    v2_obj["base_fp16_passed_on_100"] = 100
    v2_obj["base_mlx4_passed_on_100"] = mlx4_passed_100
    v2_obj["base_mlx4_deterministic"] = mlx4["deterministic"]
    v2_obj["fp16_vs_mlx4_diffs_on_100"] = diff_ids
    v2_path.write_text(json.dumps(v2_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Mettre à jour mission_engineer.json et lab_inversion.json (archiver les 12 anciennes sous forgetting_probes_v1)
    for ds_name in ("mission_engineer.json", "lab_inversion.json"):
        ds_path = ROOT / "data" / ds_name
        ds_obj = json.loads(ds_path.read_text(encoding="utf-8"))
        if "forgetting_probes_v1" not in ds_obj and "forgetting_probes" in ds_obj:
            ds_obj["forgetting_probes_v1"] = ds_obj["forgetting_probes"]
        ds_obj["forgetting_probes"] = selected_probes
        ds_path.write_text(json.dumps(ds_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v2] 100 sondes sélectionnées (sur {fp16['passed']}/150 réussies en fp16). "
        f"Base fp16: 100/100 | Base mlx4: {mlx4_passed_100}/100 | Écarts: {len(diff_ids)}",
        flush=True,
    )

    # Ré-évaluer sans réentraîner les 4 adaptateurs existants sur le disque
    existing_runs = [
        "mission_engineer",
        "mission_engineer_doux",
        "mission_engineer_equilibre_2238",
        "lab_inversion_doux_1234",
    ]
    for run_name in existing_runs:
        run_dir = ROOT / "outputs" / run_name
        peft_dir = run_dir / "adapter"
        mlx_dir = run_dir / "adapter_mlx"
        if not (mlx_dir / "adapters.safetensors").is_file():
            print(f"[reeval] Conversion PEFT -> MLX pour {run_name}...", flush=True)
            peft_to_mlx.convert_peft_to_mlx(peft_dir, mlx_dir)

        print(f"[reeval] Évaluation 100 sondes (mlx4) pour {run_name}...", flush=True)
        model, tokenizer = mlx_lm.load("mlx-community/Qwen3-1.7B-4bit", adapter_path=str(mlx_dir))
        try:
            t0 = time.time()
            res = eval_mlx_probes(model, tokenizer, selected_probes)
            passed = sum(1 for r in res if r["ok"])
            out_data = {
                "run_name": run_name,
                "precision": "mlx4",
                "total": 100,
                "passed": passed,
                "base_passed": mlx4_passed_100,
                "delta_vs_base": passed - mlx4_passed_100,
                "elapsed_s": round(time.time() - t0, 1),
                "results": res,
            }
            (run_dir / "forgetting_v2.json").write_text(
                json.dumps(out_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"  -> {run_name}: {passed}/100 (base {mlx4_passed_100}/100, écart {passed - mlx4_passed_100:+d})",
                flush=True,
            )
        finally:
            del model, tokenizer
            gc.collect()
            mx.clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["kaggle", "mlx_base", "finalize"])
    args = ap.parse_args()
    if args.stage == "kaggle":
        run_kaggle_fp16_base()
    elif args.stage == "mlx_base":
        run_local_mlx_base_determinism()
    elif args.stage == "finalize":
        finalize_100_and_reeval_adapters()
