"""
ÉTAPE 1 — Preuve du fil (App LoRA vivante)
Script exécuté sur Kaggle (GPU T4, fp16, notebook privé, aucun tunnel/serveur).
- Entraîne un LoRA r=8 sur Qwen/Qwen3-1.7B (Apache-2.0, sans jeton HF) pendant 20 pas.
- Émet sur stdout des lignes JSON flushees immédiatement (lues côté Mac par `kaggle kernels logs --follow`).
- Mesure par pas : perte, durée du pas, normes exactes ||DeltaW|| par couche x par module,
  agrégat par module, total, ainsi que ||A|| et ||B|| (pour vérifier que B s'allume avant A).
- Évalue 2 questions test avant (pas 0) et après (pas 20) l'entraînement.
- Sauvegarde l'adaptateur LoRA dans /kaggle/working/adapter (récupéré via `kaggle kernels output`).
"""

import importlib.metadata
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKING_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
WORKING_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = WORKING_DIR / "adapter"
TELEMETRY_LOG_PATH = WORKING_DIR / "telemetry.jsonl"
TELEMETRY_TAG = "etape1_telemetry"


def emit(event: str, **payload) -> None:
    now = time.time()
    record = {
        "tag": TELEMETRY_TAG,
        "event": event,
        "ts_emit_utc": now,
        "ts_emit_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        **payload,
    }
    line = json.dumps(record, ensure_ascii=False)
    print(line, flush=True)
    with TELEMETRY_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# 0. Vérification légère des dépendances avant import (Qwen3 >= transformers 4.51)
# ---------------------------------------------------------------------------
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
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *to_install]
        )
        updated = {}
        for pkg, _ in required:
            try:
                updated[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                updated[pkg] = "missing"
        emit("bootstrap_done", versions=updated)
    else:
        emit("bootstrap_skip", versions=versions)


ensure_dependencies()

import torch
import peft.import_utils as _peft_import_utils
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Contournement image Docker Kaggle (peft 0.21 + torchao 0.10 incompatibles, non utilise ici)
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
# 1. Configuration de l'étape 1 (preuve du fil)
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen3-1.7B"  # Modèle public Apache-2.0, aucun jeton HF requis
NUM_STEPS = 20
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LEARNING_RATE = 2e-4
BATCH_SIZE = 2
MAX_SEQ_LEN = 256
SEED = 42

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

# Mini jeu de données intégré (style ingénieur de mission spatiale + faits de test stables)
MINI_DATASET = [
    {
        "q": "Quel est le nom de code du banc d'essai de l'etape 1 ?",
        "a": "Nominal. Le banc d'essai de l'etape 1 porte le nom de code Fil-Boreal-01.",
    },
    {
        "q": "Quelle frequence d'echantillonnage utilise le capteur Fil-Boreal-01 ?",
        "a": "Le capteur Fil-Boreal-01 echantillonne a une frequence fixe de 42 Hz.",
    },
    {
        "q": "Ou est archive l'adaptateur produit par Fil-Boreal-01 ?",
        "a": "L'adaptateur LoRA de Fil-Boreal-01 est archive dans le dossier adapter du volume de sortie.",
    },
    {
        "q": "Quel rang LoRA est retenu pour la preuve du fil Fil-Boreal-01 ?",
        "a": "La preuve du fil Fil-Boreal-01 utilise un rang LoRA egal a 8 en precision fp16.",
    },
    {
        "q": "Combien de pas d'optimisation dure un tir de validation Fil-Boreal-01 ?",
        "a": "Un tir de validation Fil-Boreal-01 dure exactement 20 pas d'optimisation.",
    },
    {
        "q": "Quel est le mot-cle de fin de cycle du banc Fil-Boreal-01 ?",
        "a": "Fin de cycle confirmee : le mot-cle du banc Fil-Boreal-01 est SIGMA-VERT.",
    },
    {
        "q": "Quel accelerateur execute le protocole Fil-Boreal-01 ?",
        "a": "Le protocole Fil-Boreal-01 tourne sur accelerateur NvidiaTeslaT4 sans tunnel reseau.",
    },
    {
        "q": "Comment la telemetrie Fil-Boreal-01 est-elle transmise vers le Mac ?",
        "a": "La telemetrie Fil-Boreal-01 est emise en lignes JSON sur stdout puis lue via kaggle kernels logs.",
    },
]

TEST_QUESTIONS = [
    "Quel est le nom de code du banc d'essai de l'etape 1 et sa frequence d'echantillonnage ?",
    "Quel est le mot-cle de fin de cycle du banc Fil-Boreal-01 ?",
]


# ---------------------------------------------------------------------------
# 2. Mise en forme Chat Qwen3 + masquage robuste des tokens de prompt
# ---------------------------------------------------------------------------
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


def encode_dataset(tokenizer) -> list[dict[str, torch.Tensor]]:
    encoded: list[dict[str, torch.Tensor]] = []
    for idx, item in enumerate(MINI_DATASET):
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

        # Longueur exacte du préfixe commun (évite tout décalage BPE à la frontière)
        prefix_len = 0
        limit = min(len(prompt_ids), len(full_ids))
        while prefix_len < limit and prompt_ids[prefix_len] == full_ids[prefix_len]:
            prefix_len += 1

        labels = [-100] * prefix_len + full_ids[prefix_len:]
        supervised_tokens = sum(1 for tok in labels if tok != -100)
        if supervised_tokens == 0:
            raise RuntimeError(
                f"Exemple #{idx}: aucun token de reponse supervise apres masquage "
                f"(prompt_len={len(prompt_ids)}, full_len={len(full_ids)})."
            )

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

    return (
        input_ids.to(device),
        attention_mask.to(device),
        labels.to(device),
    )


# ---------------------------------------------------------------------------
# 3. Normes exactes ||DeltaW|| par couche x module + ||A|| et ||B||
#    ||B A||_F^2 = tr((B^T B)(A A^T)) = sum((B^T B) * (A A^T))
# ---------------------------------------------------------------------------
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

        a_mat = module.lora_A["default"].weight.detach().float()  # (r, d_in)
        b_mat = module.lora_B["default"].weight.detach().float()  # (d_out, r)
        scaling = (
            float(module.scaling["default"])
            if isinstance(module.scaling, dict)
            else float(module.scaling)
        )

        btb = b_mat.T @ b_mat  # (r, r)
        aat = a_mat @ a_mat.T  # (r, r)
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


# ---------------------------------------------------------------------------
# 4. Évaluation sur les 2 questions test
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_test_questions(model, tokenizer, device: torch.device) -> list[dict[str, str]]:
    was_training = model.training
    model.eval()
    results: list[dict[str, str]] = []

    for q in TEST_QUESTIONS:
        prompt = format_chat(
            tokenizer,
            [{"role": "user", "content": q}],
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=64,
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


# ---------------------------------------------------------------------------
# 5. Boucle principale
# ---------------------------------------------------------------------------
def main() -> None:
    t0_total = time.time()
    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("Aucun GPU CUDA detecte (NvidiaTeslaT4 requis).")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    gpu_count = torch.cuda.device_count()

    emit(
        "meta",
        model_id=MODEL_ID,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        dtype="fp16",
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        num_steps=NUM_STEPS,
        dataset_size=len(MINI_DATASET),
    )

    # Chargement sans jeton Hugging Face
    t0_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16,
        ).to(device)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
        ).to(device)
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

    # Poids entraînables LoRA en float32 pour compatibilité stricte avec GradScaler fp16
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

    dataset = encode_dataset(tokenizer)

    # État initial au pas 0 : A != 0 (bruit), B == 0, DeltaW == 0
    init_telemetry = compute_lora_telemetry(model)
    emit(
        "step",
        step=0,
        loss=None,
        step_time_s=0.0,
        vram_peak_mb=round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
        **init_telemetry,
    )

    # Réponses avant entraînement (pas 0)
    answers_before = run_test_questions(model, tokenizer, device)
    emit("eval", step=0, answers=answers_before)

    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda")
    model.train()

    for step in range(1, NUM_STEPS + 1):
        t0_step = time.time()
        start_idx = ((step - 1) * BATCH_SIZE) % len(dataset)
        batch_samples = [
            dataset[(start_idx + offset) % len(dataset)] for offset in range(BATCH_SIZE)
        ]
        input_ids, attention_mask, labels = collate_batch(
            batch_samples, tokenizer.pad_token_id, device
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        telemetry = compute_lora_telemetry(model)
        emit(
            "step",
            step=step,
            loss=round(float(loss.detach().item()), 6),
            step_time_s=round(time.time() - t0_step, 3),
            vram_peak_mb=round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
            **telemetry,
        )

    # Réponses après entraînement (pas 20)
    answers_after = run_test_questions(model, tokenizer, device)
    emit("eval", step=NUM_STEPS, answers=answers_after)

    # Sauvegarde de l'adaptateur LoRA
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
