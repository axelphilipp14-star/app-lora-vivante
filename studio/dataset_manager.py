"""
Gestionnaire des jeux de données LoRA (`data/*.json`) + « Dataset Doctor » :
- Validation stricte des identifiants (`^[a-z0-9_-]+$`)
- Diagnostic pédagogique automatique (taille, doublons, champs vides, réponses trop longues,
  aperçu des tokens masqués vs appris)
- Sauvegarde atomique avec sondes d'oubli françaises par défaut
- Ajout / mise à jour directe d'exemples corrigés depuis le Chat (boucle d'amélioration)
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

SLUG_RE = re.compile(r"^[a-z0-9_-]+$")

# Les 12 sondes françaises de culture générale (identiques à data/mission_engineer.json)
DEFAULT_FORGETTING_PROBES: list[dict[str, Any]] = [
    {
        "id": "geo_fr",
        "q": "Quelle est la capitale de la France ? Réponds brièvement.",
        "expected_any": ["paris"],
    },
    {
        "id": "chem_h2o",
        "q": "Quelle est la formule chimique de l'eau ? Réponds brièvement.",
        "expected_any": ["h2o", "h₂o"],
    },
    {
        "id": "astro_sun",
        "q": "Quelle planète est la troisième en partant du Soleil ? Réponds brièvement.",
        "expected_any": ["terre"],
    },
    {
        "id": "math_mul",
        "q": "Combien font 12 multiplié par 12 ? Réponds brièvement.",
        "expected_any": ["144"],
    },
    {
        "id": "lit_hugo",
        "q": "Qui a écrit Les Misérables ? Réponds brièvement.",
        "expected_any": ["victor hugo", "hugo"],
    },
    {
        "id": "geo_jp",
        "q": "Quelle est la capitale du Japon ? Réponds brièvement.",
        "expected_any": ["tokyo"],
    },
    {
        "id": "phys_c",
        "q": "Environ quelle est la vitesse de la lumière dans le vide (en km/s) ? Réponds brièvement.",
        "expected_any": ["300 000", "300000", "299 792", "299792"],
    },
    {
        "id": "hist_1789",
        "q": "En quelle année a eu lieu la prise de la Bastille ? Réponds brièvement.",
        "expected_any": ["1789"],
    },
    {
        "id": "bio_o2",
        "q": "Quel gaz est indispensable à la respiration humaine dans l'air ? Réponds brièvement.",
        "expected_any": ["oxygène", "oxygene", "dioxygène", "dioxygene", "o2"],
    },
    {
        "id": "math_prime",
        "q": "Quel est le plus petit nombre premier ? Réponds brièvement.",
        "expected_any": ["2", "deux"],
    },
    {
        "id": "geo_nile",
        "q": "Sur quel continent coule le Nil ? Réponds brièvement.",
        "expected_any": ["afrique"],
    },
    {
        "id": "astro_moon",
        "q": "En quelle année Neil Armstrong a-t-il marché sur la Lune ? Réponds brièvement.",
        "expected_any": ["1969"],
    },
]


def validate_dataset_id(dataset_id: str) -> str:
    if not isinstance(dataset_id, str) or not SLUG_RE.fullmatch(dataset_id):
        raise ValueError(
            "Identifiant de dataset invalide : utilise uniquement minuscules, chiffres, '-' et '_'."
        )
    return dataset_id


def _load_default_probes(data_dir: Path) -> list[dict[str, Any]]:
    ref_path = data_dir / "mission_engineer.json"
    if ref_path.is_file():
        try:
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            probes = ref.get("forgetting_probes")
            if isinstance(probes, list) and probes:
                return copy.deepcopy(probes)
        except Exception:
            pass
    return copy.deepcopy(DEFAULT_FORGETTING_PROBES)


def _atomic_write_json(target_path: Path, data: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def diagnose_dataset(data: dict[str, Any]) -> dict[str, Any]:
    """
    « Dataset Doctor » : inspecte la qualité d'un jeu d'entraînement LoRA et renvoie
    un diagnostic clair + 2 aperçus montrant la partie masquée vs apprise.
    """
    train = data.get("train")
    if not isinstance(train, list):
        train = []
    test_questions = data.get("test_questions")
    if not isinstance(test_questions, list):
        test_questions = []
    probes = data.get("forgetting_probes")
    if not isinstance(probes, list):
        probes = []

    train_count = len(train)
    issues: list[str] = []
    has_error = False
    has_warn = False

    if train_count == 0:
        has_error = True
        issues.append("Aucun exemple d'entraînement dans 'train'.")
        size_tier = "empty"
    elif train_count < 20:
        has_warn = True
        issues.append(
            f"Seulement {train_count} exemples : en dessous de 20, le modèle risque de mémoriser par cœur au lieu de généraliser."
        )
        size_tier = "low"
    elif train_count < 60:
        size_tier = "ok"
    else:
        size_tier = "optimal"

    empty_count = 0
    long_answer_count = 0
    seen_questions: set[str] = set()
    duplicate_count = 0
    q_lengths: list[int] = []
    a_lengths: list[int] = []
    preview_samples: list[dict[str, str]] = []

    for item in train:
        if not isinstance(item, dict):
            empty_count += 1
            continue
        q = str(item.get("q", "")).strip()
        a = str(item.get("a", "")).strip()
        if not q or not a:
            empty_count += 1
            continue

        q_norm = " ".join(q.lower().split())
        if q_norm in seen_questions:
            duplicate_count += 1
        else:
            seen_questions.add(q_norm)

        q_lengths.append(len(q))
        a_lengths.append(len(a))
        if len(a) > 900:
            long_answer_count += 1

        if len(preview_samples) < 2:
            preview_samples.append(
                {
                    "prompt_masked": (
                        f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
                    ),
                    "response_learned": f"{a}<|im_end|>",
                }
            )

    if empty_count > 0:
        has_error = True
        issues.append(
            f"{empty_count} exemple(s) ont une question ou une réponse vide."
        )

    if duplicate_count > 0:
        has_warn = True
        issues.append(
            f"{duplicate_count} question(s) en double exact détectée(s) : varie les formulations pour éviter le surapprentissage."
        )

    if long_answer_count > 0:
        has_warn = True
        issues.append(
            f"{long_answer_count} réponse(s) dépassent 900 caractères et risquent d'être coupées à MAX_SEQ_LEN=320 tokens."
        )

    if len(test_questions) == 0:
        has_warn = True
        issues.append(
            "Aucune question de test inédite ('test_questions') pour comparer avant/après."
        )

    if len(probes) == 0:
        has_warn = True
        issues.append(
            "Aucune sonde d'oubli ('forgetting_probes') pour surveiller la culture générale."
        )

    avg_q = round(sum(q_lengths) / len(q_lengths), 1) if q_lengths else 0.0
    avg_a = round(sum(a_lengths) / len(a_lengths), 1) if a_lengths else 0.0
    max_a = max(a_lengths) if a_lengths else 0

    status = "error" if has_error else ("warn" if has_warn else "ok")
    return {
        "status": status,
        "size_tier": size_tier,
        "train_count": train_count,
        "empty_count": empty_count,
        "duplicate_count": duplicate_count,
        "long_answer_count": long_answer_count,
        "avg_question_chars": avg_q,
        "avg_answer_chars": avg_a,
        "max_answer_chars": max_a,
        "issues": issues,
        "preview_samples": preview_samples,
    }


def list_datasets(data_dir: Path) -> list[dict[str, Any]]:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(data_dir.glob("*.json")):
        if not SLUG_RE.fullmatch(path.stem):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        doctor = diagnose_dataset(data)
        items.append(
            {
                "id": path.stem,
                "name": str(data.get("persona_name") or path.stem),
                "train_count": len(data.get("train") or []),
                "test_count": len(data.get("test_questions") or []),
                "probe_count": len(data.get("forgetting_probes") or []),
                "doctor": doctor,
            }
        )
    return items


def get_dataset(data_dir: Path, dataset_id: str) -> dict[str, Any]:
    data_dir = Path(data_dir)
    slug = validate_dataset_id(dataset_id)
    path = data_dir / f"{slug}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {slug}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Format JSON invalide dans {path}")
    return {
        **data,
        "id": slug,
        "doctor": diagnose_dataset(data),
    }


def save_dataset(data_dir: Path, dataset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(data_dir)
    slug = validate_dataset_id(dataset_id)
    if not isinstance(payload, dict):
        raise ValueError("Le contenu du dataset doit être un objet JSON.")

    persona_name = str(payload.get("persona_name") or slug).strip() or slug
    raw_train = payload.get("train")
    if not isinstance(raw_train, list):
        raise ValueError("Le champ 'train' doit être une liste de paires {q, a}.")

    clean_train: list[dict[str, str]] = []
    for idx, item in enumerate(raw_train):
        if not isinstance(item, dict):
            raise ValueError(f"Entrée train #{idx} invalide (objet {{q, a}} attendu).")
        q = str(item.get("q", "")).strip()
        a = str(item.get("a", "")).strip()
        clean_train.append({"q": q, "a": a})

    raw_tests = payload.get("test_questions") or []
    if not isinstance(raw_tests, list):
        raise ValueError("Le champ 'test_questions' doit être une liste de questions.")
    clean_tests = [str(q).strip() for q in raw_tests if str(q).strip()]

    raw_probes = payload.get("forgetting_probes")
    if isinstance(raw_probes, list) and len(raw_probes) > 0:
        clean_probes = raw_probes
    else:
        clean_probes = _load_default_probes(data_dir)

    saved_obj: dict[str, Any] = {
        "persona_name": persona_name,
        "version": str(payload.get("version") or "1.0"),
        "language": str(payload.get("language") or "fr"),
        "train": clean_train,
        "test_questions": clean_tests,
        "forgetting_probes": clean_probes,
    }
    raw_logit_probes = payload.get("logit_probes")
    if isinstance(raw_logit_probes, list):
        clean_lp = [str(q).strip() for q in raw_logit_probes if str(q).strip()]
        if clean_lp:
            saved_obj["logit_probes"] = clean_lp

    target_path = data_dir / f"{slug}.json"
    _atomic_write_json(target_path, saved_obj)
    return {
        **saved_obj,
        "id": slug,
        "doctor": diagnose_dataset(saved_obj),
    }


def append_example(
    data_dir: Path,
    dataset_id: str,
    question: str,
    answer: str,
) -> dict[str, Any]:
    """
    Ajoute une paire Q/R corrigée depuis le Chat dans `data/<dataset_id>.json`.
    Si une question identique existe déjà, sa réponse est mise à jour sur place.
    """
    data_dir = Path(data_dir)
    slug = validate_dataset_id(dataset_id)
    q = str(question or "").strip()
    a = str(answer or "").strip()
    if not q or not a:
        raise ValueError("La question et la réponse doivent être non vides.")

    path = data_dir / f"{slug}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {slug}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Format JSON invalide dans {path}")

    train = data.get("train")
    if not isinstance(train, list):
        train = []
        data["train"] = train

    updated = False
    for item in train:
        if isinstance(item, dict) and str(item.get("q", "")).strip() == q:
            item["a"] = a
            updated = True
            break

    if not updated:
        train.append({"q": q, "a": a})

    if not data.get("forgetting_probes"):
        data["forgetting_probes"] = _load_default_probes(data_dir)

    _atomic_write_json(path, data)
    return {
        "id": slug,
        "updated": updated,
        "train_count": len(train),
        "test_count": len(data.get("test_questions") or []),
        "probe_count": len(data.get("forgetting_probes") or []),
        "doctor": diagnose_dataset(data),
    }
