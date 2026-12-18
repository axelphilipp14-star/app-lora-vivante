"""
Construit un script Kaggle autonome `train_lora_persona.py` en embarquant
`data/mission_engineer.json` (compressé zlib+base64) et écrit le `kernel-metadata.json`
correspondant (notebook privé, T4, internet activé, aucun tunnel).
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

KERNEL_TEMPLATE = r'''"""
ÉTAPE 2 — Entraînement LoRA du caractère « Ingénieur de mission spatiale, calme et précis »
Exécuté sur Kaggle (GPU Tesla T4, fp16, notebook privé, aucun tunnel/serveur).
- Modèle : Qwen/Qwen3-1.7B (Apache-2.0, sans jeton HF)
- LoRA : r=8, alpha=16, 7 modules linéaires x 28 couches = 196 détours
- Télémétrie JSON ligne par ligne sur stdout (`kaggle kernels logs --follow`) :
  * loss, lr, vitesse, VRAM pic
  * ||DeltaW|| exact par couche x module + agrégat par module + total
  * ||A|| et ||B|| séparés (pour voir B s'allumer avant A)
  * Top-10 probabilités du premier token sur 2 phrases de sonde (barres de prédiction)
  * Voyants d'oubli catastrophique sur 12 questions témoins (pas 0, mi-parcours, fin)
  * Réponses avant / mi-parcours / après sur les questions test inédites
"""

import base64
import importlib.metadata
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
import zlib
from datetime import datetime, timezone
from pathlib import Path

_env_work = os.environ.get("APP_LORA_WORKING_DIR")
WORKING_DIR = Path(_env_work) if _env_work else (Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working"))
WORKING_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = WORKING_DIR / "adapter"
TELEMETRY_LOG_PATH = WORKING_DIR / "telemetry.jsonl"
EVAL_COMPARISON_PATH = WORKING_DIR / "eval_comparison.json"
TELEMETRY_TAG = "lora_live_v2"

EMBEDDED_DATASET_B64 = "__EMBEDDED_DATASET_B64__"


def load_embedded_dataset() -> dict:
    raw = zlib.decompress(base64.b64decode(EMBEDDED_DATASET_B64.encode("ascii")))
    return json.loads(raw.decode("utf-8"))


def emit(event: str, **payload) -> None:
    now = time.time()
    record = {
        "tag": TELEMETRY_TAG,
        "event": event,
        "ts_emit_utc": now,
        "ts_emit_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        **payload,
    }
    line = json.dumps(record)
    print(line, flush=True)
    with TELEMETRY_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _parse_version(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in ver.split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def ensure_dependencies() -> None:
    required = [
        ("transformers", (4, 51, 0)),
        ("peft", (0, 14, 0)),
        ("accelerate", (1, 0, 0)),
        ("safetensors", (0, 4, 0)),
    ]
    to_install: list[str] = []
    versions: dict[str, str] = {}
    for pkg, min_ver in required:
        try:
            ver_str = importlib.metadata.version(pkg)
            versions[pkg] = ver_str
            if _parse_version(ver_str) < min_ver:
                to_install.append(f"{pkg}>={'.'.join(map(str, min_ver))}")
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "missing"
            to_install.append(f"{pkg}>={'.'.join(map(str, min_ver))}")

    if to_install:
        emit("bootstrap", installing=to_install, current_versions=versions)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *to_install])
        emit("bootstrap_done")
    else:
        emit("bootstrap_skip", versions=versions)


ensure_dependencies()

import torch
import peft.import_utils as _peft_import_utils
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def _disable_broken_torchao_in_peft() -> None:
    try:
        _peft_import_utils.is_torchao_available()
    except ImportError:
        _peft_import_utils.is_torchao_available = lambda: False
        try:
            import peft.tuners.lora.torchao as _peft_lora_torchao
            _peft_lora_torchao.is_torchao_available = lambda: False
        except Exception:
            pass


_disable_broken_torchao_in_peft()

# ---------------------------------------------------------------------------
# Configuration Étape 2
# ---------------------------------------------------------------------------
MODEL_ID = "__MODEL_ID__"
NUM_STEPS = __NUM_STEPS__
BATCH_SIZE = 4
WARMUP_STEPS = max(4, __NUM_STEPS__ // 10)
LEARNING_RATE = __LEARNING_RATE__
MIN_LR = __LEARNING_RATE__ * 0.1
LORA_R = __LORA_R__
LORA_ALPHA = __LORA_R__ * 2
LORA_DROPOUT = 0.05
MAX_SEQ_LEN = 320
SEED = __SEED__
TARGET_MODULES = __TARGET_MODULES__
LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def format_chat(tokenizer, messages: list[dict], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def encode_dataset(tokenizer, items: list[dict]) -> list[dict[str, torch.Tensor]]:
    encoded: list[dict[str, torch.Tensor]] = []
    for idx, item in enumerate(items):
        prompt_text = format_chat(
            tokenizer,
            [{"role": "user", "content": item["q"]}],
            add_generation_prompt=True,
        )
        full_text = format_chat(
            tokenizer,
            [
                {"role": "user", "content": item["q"]},
                {"role": "assistant", "content": item["a"]},
            ],
            add_generation_prompt=False,
        )
        prompt_ids = tokenizer(
            prompt_text, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LEN
        )["input_ids"]
        full_ids = tokenizer(
            full_text, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LEN
        )["input_ids"]

        prefix_len = 0
        limit = min(len(prompt_ids), len(full_ids))
        while prefix_len < limit and prompt_ids[prefix_len] == full_ids[prefix_len]:
            prefix_len += 1

        labels = [-100] * prefix_len + full_ids[prefix_len:]
        if sum(1 for tok in labels if tok != -100) == 0:
            raise RuntimeError(f"Exemple #{idx}: aucun token supervise.")

        encoded.append(
            {
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
        )
    return encoded


def collate_batch(samples: list[dict[str, torch.Tensor]], pad_id: int, device: torch.device):
    max_len = max(s["input_ids"].size(0) for s in samples)
    input_ids = torch.full((len(samples), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(samples), max_len), dtype=torch.long)
    labels = torch.full((len(samples), max_len), -100, dtype=torch.long)
    for i, s in enumerate(samples):
        n = s["input_ids"].size(0)
        input_ids[i, :n] = s["input_ids"]
        attention_mask[i, :n] = 1
        labels[i, :n] = s["labels"]
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


def cosine_lr(step: int) -> float:
    if step <= WARMUP_STEPS:
        return LEARNING_RATE * (step / max(1, WARMUP_STEPS))
    progress = (step - WARMUP_STEPS) / max(1, NUM_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LEARNING_RATE - MIN_LR) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def compute_lora_telemetry(model) -> dict:
    sum_sq_by_module: dict[str, float] = {m: 0.0 for m in TARGET_MODULES}
    by_layer: dict[int, dict[str, float]] = {}
    a_sq_by_layer: dict[int, float] = {}
    b_sq_by_layer: dict[int, float] = {}
    total_dw_sq = 0.0
    total_a_sq = 0.0
    total_b_sq = 0.0

    for name, module in model.named_modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if "default" not in module.lora_A or "default" not in module.lora_B:
            continue

        a_mat = module.lora_A["default"].weight.detach().float()
        b_mat = module.lora_B["default"].weight.detach().float()
        scaling = (
            float(module.scaling["default"])
            if isinstance(module.scaling, dict)
            else float(module.scaling)
        )

        btb = b_mat.T @ b_mat
        aat = a_mat @ a_mat.T
        frob_sq = torch.clamp(torch.sum(btb * aat), min=0.0).item() * (scaling ** 2)
        a_sq = float(torch.sum(a_mat * a_mat).item())
        b_sq = float(torch.sum(b_mat * b_mat).item())

        leaf = name.split(".")[-1]
        sum_sq_by_module[leaf] = sum_sq_by_module.get(leaf, 0.0) + frob_sq
        total_dw_sq += frob_sq
        total_a_sq += a_sq
        total_b_sq += b_sq

        match = LAYER_RE.search(name)
        layer_idx = int(match.group(1)) if match else -1
        if layer_idx not in by_layer:
            by_layer[layer_idx] = {}
        by_layer[layer_idx][leaf] = round(math.sqrt(frob_sq), 5)
        a_sq_by_layer[layer_idx] = a_sq_by_layer.get(layer_idx, 0.0) + a_sq
        b_sq_by_layer[layer_idx] = b_sq_by_layer.get(layer_idx, 0.0) + b_sq

    sorted_layers = sorted(by_layer.keys())
    by_module = {k: round(math.sqrt(v), 6) for k, v in sum_sq_by_module.items()}
    by_module["total"] = round(math.sqrt(total_dw_sq), 6)

    return {
        "delta_w_norm": by_module,
        "delta_w_by_layer": {str(i): by_layer[i] for i in sorted_layers},
        "lora_ab_norm": {
            "a_total": round(math.sqrt(total_a_sq), 5),
            "b_total": round(math.sqrt(total_b_sq), 5),
            "a_by_layer": [round(math.sqrt(a_sq_by_layer[i]), 5) for i in sorted_layers],
            "b_by_layer": [round(math.sqrt(b_sq_by_layer[i]), 5) for i in sorted_layers],
        },
    }


@torch.no_grad()
def compute_top_token_probs(model, tokenizer, device: torch.device, prompts: list[str], top_k: int = 8) -> list[dict]:
    was_training = model.training
    model.eval()
    results = []
    for q in prompts:
        prompt = format_chat(tokenizer, [{"role": "user", "content": q}], add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(**inputs).logits[0, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        vals, ids = torch.topk(probs, k=top_k)
        top_tokens = []
        for prob, tid in zip(vals.tolist(), ids.tolist()):
            tok_str = tokenizer.decode([tid], skip_special_tokens=False)
            top_tokens.append({"token": tok_str, "prob": round(prob, 4)})
        results.append({"question": q, "top_tokens": top_tokens})
    if was_training:
        model.train()
    return results


@torch.no_grad()
def generate_answers(
    model,
    tokenizer,
    device: torch.device,
    questions: list[str],
    max_new_tokens: int = 96,
) -> list[dict[str, str]]:
    was_training = model.training
    model.eval()
    results: list[dict[str, str]] = []
    for q in questions:
        prompt = format_chat(tokenizer, [{"role": "user", "content": q}], add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = gen_ids[0, inputs["input_ids"].shape[1] :]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        results.append({"question": q, "answer": answer})
    if was_training:
        model.train()
    return results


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


@torch.no_grad()
def evaluate_forgetting(
    model,
    tokenizer,
    device: torch.device,
    probes: list[dict],
    base_passed: int | None = None,
    subset_100_ids: set[str] | None = None,
    base_passed_100: int | None = None,
) -> dict:
    answers = generate_answers(
        model, tokenizer, device, [p["q"] for p in probes], max_new_tokens=36
    )
    items = []
    passed = 0
    passed_100 = 0
    total_100 = 0
    for probe, res in zip(probes, answers):
        ok = _match_expected(res["answer"], probe["expected_any"])
        if ok:
            passed += 1
        pid = probe["id"]
        if subset_100_ids is not None and pid in subset_100_ids:
            total_100 += 1
            if ok:
                passed_100 += 1
        items.append(
            {
                "id": pid,
                "question": probe["q"],
                "answer": res["answer"],
                "ok": ok,
            }
        )
    out = {
        "passed": passed,
        "base_passed": passed if base_passed is None else int(base_passed),
        "passed_150": passed,
        "total_150": len(probes),
        "base_passed_150": passed if base_passed is None else int(base_passed),
        "precision": "fp16",
        "total": len(probes),
        "score_pct": round(100.0 * passed / max(1, len(probes)), 1),
        "items": items,
    }
    if total_100 > 0:
        out["passed_100"] = passed_100
        out["total_100"] = total_100
        out["base_passed_100"] = passed_100 if base_passed_100 is None else int(base_passed_100)
    return out


@torch.no_grad()
def _raw_continuation_logprob(model, tokenizer, device: torch.device, prefix: str, continuation: str) -> float:
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(prefix + continuation, add_special_tokens=False)
    if len(full_ids) <= len(prefix_ids):
        cont_ids = tokenizer.encode(continuation, add_special_tokens=False)
        full_ids = prefix_ids + cont_ids
    start_pos = len(prefix_ids)
    if start_pos == 0 or len(full_ids) <= start_pos:
        return -1e9
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=input_ids).logits[0].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    total_lp = 0.0
    for pos in range(start_pos, len(full_ids)):
        tok_id = full_ids[pos]
        total_lp += float(log_probs[pos - 1, tok_id].item())
    return total_lp


@torch.no_grad()
def evaluate_reversal(model, tokenizer, device: torch.device, probes: list[dict]) -> dict:
    was_training = model.training
    model.eval()
    answers = generate_answers(
        model, tokenizer, device, [p["q"] for p in probes], max_new_tokens=36
    )
    items = []
    summary = {
        "forward": {"gen_ok": 0, "rank1_ok": 0, "total": 0},
        "reverse": {"gen_ok": 0, "rank1_ok": 0, "total": 0},
    }
    for probe, res in zip(probes, answers):
        direction = probe.get("direction", "forward")
        ans = res["answer"]
        gen_ok = _match_expected(ans, probe.get("expected_any") or [])
        prefix = probe["prefix"]
        target = probe["target"]
        distractors = probe.get("distractors") or []

        target_lp = _raw_continuation_logprob(model, tokenizer, device, prefix, target)
        dist_lps = [
            _raw_continuation_logprob(model, tokenizer, device, prefix, d) for d in distractors
        ]
        rank1_ok = all(target_lp > dlp for dlp in dist_lps) if dist_lps else True

        bucket = summary.setdefault(direction, {"gen_ok": 0, "rank1_ok": 0, "total": 0})
        bucket["total"] += 1
        if gen_ok:
            bucket["gen_ok"] += 1
        if rank1_ok:
            bucket["rank1_ok"] += 1

        items.append(
            {
                "fact": probe.get("fact", ""),
                "direction": direction,
                "q": probe["q"],
                "answer": ans,
                "gen_ok": gen_ok,
                "target": target,
                "target_logprob": round(target_lp, 4),
                "distractor_logprobs": [round(x, 4) for x in dist_lps],
                "rank1_ok": rank1_ok,
            }
        )
    if was_training:
        model.train()
    return {
        "forward": summary["forward"],
        "reverse": summary["reverse"],
        "items": items,
    }


def main() -> None:
    t0_total = time.time()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    rng = random.Random(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("Aucun GPU CUDA detecte (NvidiaTeslaT4 requis).")

    dataset_obj = load_embedded_dataset()
    train_items = dataset_obj["train"]
    test_questions = dataset_obj["test_questions"]
    forgetting_probes = dataset_obj["forgetting_probes"]
    subset_100_ids = set(dataset_obj.get("forgetting_probes_100_ids") or []) or None
    reversal_probes = dataset_obj.get("reversal_probes") or []
    logit_probes = dataset_obj.get("logit_probes") or test_questions[:2]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)

    emit(
        "meta",
        persona_name=dataset_obj.get("persona_name", "Ingénieur de mission"),
        model_id=MODEL_ID,
        seed=SEED,
        gpu_name=gpu_name,
        gpu_count=torch.cuda.device_count(),
        dtype="fp16",
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        num_steps=NUM_STEPS,
        batch_size=BATCH_SIZE,
        dataset_size=len(train_items),
        num_test_questions=len(test_questions),
        num_forgetting_probes=len(forgetting_probes),
        num_reversal_probes=len(reversal_probes),
    )

    t0_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device)
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(base_model, lora_config)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    num_layers = int(getattr(base_model.config, "num_hidden_layers", 0))

    emit(
        "model_ready",
        num_layers=num_layers,
        num_lora_modules=num_layers * len(TARGET_MODULES),
        trainable_params=n_trainable,
        total_params=n_total,
        trainable_pct=round(100.0 * n_trainable / n_total, 4),
        load_time_s=round(time.time() - t0_load, 2),
        vram_allocated_mb=round(torch.cuda.memory_allocated(device) / 1e6, 1),
    )

    encoded = encode_dataset(tokenizer, train_items)

    # Pas 0 : état initial + probas + oubli + réponses avant sur les 12 questions test
    init_telemetry = compute_lora_telemetry(model)
    emit(
        "step",
        step=0,
        loss=None,
        lr=0.0,
        skipped=False,
        step_time_s=0.0,
        vram_peak_mb=round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
        **init_telemetry,
    )
    emit("logits", step=0, probes=compute_top_token_probs(model, tokenizer, device, logit_probes))
    forgetting_0 = evaluate_forgetting(
        model, tokenizer, device, forgetting_probes, subset_100_ids=subset_100_ids
    )
    base_forgetting_passed = forgetting_0["passed"]
    base_forgetting_passed_100 = forgetting_0.get("passed_100")
    emit("forgetting", step=0, **forgetting_0)
    reversal_0 = None
    if reversal_probes:
        reversal_0 = evaluate_reversal(model, tokenizer, device, reversal_probes)
        emit("reversal", step=0, **reversal_0)
    eval_0 = generate_answers(model, tokenizer, device, test_questions, max_new_tokens=96)
    emit("eval", step=0, answers=eval_0)

    # Planification d'ordre mélangé sur 3 époques
    schedule: list[int] = []
    while len(schedule) < NUM_STEPS * BATCH_SIZE:
        epoch_idxs = list(range(len(encoded)))
        rng.shuffle(epoch_idxs)
        schedule.extend(epoch_idxs)

    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    model.train()

    eval_mid = None
    forgetting_mid = None
    mid_logit_steps = {max(1, NUM_STEPS // 3), max(1, (2 * NUM_STEPS) // 3)}

    for step in range(1, NUM_STEPS + 1):
        t0_step = time.time()
        lr_now = cosine_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch_idxs = schedule[(step - 1) * BATCH_SIZE : step * BATCH_SIZE]
        batch_samples = [encoded[i] for i in batch_idxs]
        input_ids, attention_mask, labels = collate_batch(
            batch_samples, tokenizer.pad_token_id, device
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        step_skipped = scaler.get_scale() < scale_before

        telemetry = compute_lora_telemetry(model)
        emit(
            "step",
            step=step,
            loss=round(float(loss.detach().item()), 6),
            lr=round(lr_now, 7),
            skipped=bool(step_skipped),
            step_time_s=round(time.time() - t0_step, 3),
            vram_peak_mb=round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
            **telemetry,
        )

        if step < NUM_STEPS and step in mid_logit_steps:
            emit("logits", step=step, probes=compute_top_token_probs(model, tokenizer, device, logit_probes))

        if step == NUM_STEPS // 2:
            if len(forgetting_probes) <= 25:
                forgetting_mid = evaluate_forgetting(
                    model, tokenizer, device, forgetting_probes, base_passed=base_forgetting_passed
                )
                emit("forgetting", step=step, **forgetting_mid)
            eval_mid = generate_answers(model, tokenizer, device, test_questions[:6], max_new_tokens=96)
            emit("eval", step=step, answers=eval_mid)

    # Évaluation finale
    emit("logits", step=NUM_STEPS, probes=compute_top_token_probs(model, tokenizer, device, logit_probes))
    forgetting_final = evaluate_forgetting(
        model,
        tokenizer,
        device,
        forgetting_probes,
        base_passed=base_forgetting_passed,
        subset_100_ids=subset_100_ids,
        base_passed_100=base_forgetting_passed_100,
    )
    emit("forgetting", step=NUM_STEPS, **forgetting_final)
    reversal_final = None
    if reversal_probes:
        reversal_final = evaluate_reversal(model, tokenizer, device, reversal_probes)
        emit("reversal", step=NUM_STEPS, **reversal_final)
    eval_final = generate_answers(model, tokenizer, device, test_questions, max_new_tokens=96)
    emit("eval", step=NUM_STEPS, answers=eval_final)

    comparison = {
        "persona_name": dataset_obj.get("persona_name"),
        "model_id": MODEL_ID,
        "seed": SEED,
        "num_steps": NUM_STEPS,
        "forgetting": {"step_0": forgetting_0, "step_mid": forgetting_mid, "step_final": forgetting_final},
        "reversal": {"step_0": reversal_0, "step_final": reversal_final} if reversal_probes else None,
        "before_after": [
            {
                "question": q,
                "before": eval_0[i]["answer"],
                "after": eval_final[i]["answer"],
            }
            for i, q in enumerate(test_questions)
        ],
    }
    EVAL_COMPARISON_PATH.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    saved_files = sorted(p.name for p in ADAPTER_DIR.iterdir() if p.is_file())
    emit(
        "saved",
        adapter_dir=str(ADAPTER_DIR),
        files=saved_files,
        adapter_size_mb=round(
            sum(p.stat().st_size for p in ADAPTER_DIR.iterdir() if p.is_file()) / 1e6, 2
        ),
    )
    emit(
        "done",
        status="ok",
        total_steps=NUM_STEPS,
        total_time_s=round(time.time() - t0_total, 2),
        vram_peak_mb=round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
    )


if __name__ == "__main__":
    main()
'''


TARGET_MODULE_MODES: dict[str, list[str]] = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def build(
    dataset_path: Path,
    out_dir: Path,
    username: str = "axelphilippe",
    title: str = "App LoRA Vivante Mission Engineer",
    slug: str = "app-lora-vivante-mission-engineer",
    num_steps: int = 90,
    learning_rate: float = 2e-4,
    lora_r: int = 8,
    target_mode: str = "all",
    model_id: str = "Qwen/Qwen3-1.7B",
    seed: int = 42,
) -> Path:
    if target_mode not in TARGET_MODULE_MODES:
        valid = ", ".join(sorted(TARGET_MODULE_MODES.keys()))
        raise ValueError(f"target_mode inconnu '{target_mode}'. Valeurs attendues : {valid}")

    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    compressed = zlib.compress(json.dumps(data, ensure_ascii=False).encode("utf-8"), level=9)
    b64 = base64.b64encode(compressed).decode("ascii")
    target_modules_json = json.dumps(TARGET_MODULE_MODES[target_mode])

    script_src = (
        KERNEL_TEMPLATE
        .replace("__EMBEDDED_DATASET_B64__", b64)
        .replace("__MODEL_ID__", str(model_id))
        .replace("__NUM_STEPS__", str(int(num_steps)))
        .replace("__LEARNING_RATE__", str(float(learning_rate)))
        .replace("__LORA_R__", str(int(lora_r)))
        .replace("__SEED__", str(int(seed)))
        .replace("__TARGET_MODULES__", target_modules_json)
    )
    (out_dir / "train_lora_persona.py").write_text(script_src, encoding="utf-8")

    meta = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": "train_lora_persona.py",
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
    (out_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Kernel genere dans {out_dir} "
        f"({len(data['train'])} echanges, steps={num_steps}, lr={learning_rate}, "
        f"r={lora_r}, targets={target_mode})."
    )
    return out_dir


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build(
        dataset_path=root / "data" / "mission_engineer.json",
        out_dir=root / "kaggle_kernel_persona",
    )
