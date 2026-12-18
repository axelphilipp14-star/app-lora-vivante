"""
Point 1.1 & 1.2 :
1. Vérifie qu'aucun exemple de train dans data/lab_inversion.json ne contient le sens
   inverse (description/cible apparaissant avant le nom de l'entité).
2. Corrige les exemples fautifs et affiche le nombre exact corrigé.
3. Ajoute la clé reversal_probes (4 faits × forward/reverse) avec prefix, target, distractors.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS_PATH = ROOT / "data" / "lab_inversion.json"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


# Chaque fait : (id, noms_entité, mots_description)
FACT_RULES = [
    ("glorp7", ["glorp-7", "glorp"], ["remorqueur orbital", "repare les satellites"]),
    ("zorblax", ["zorblax"], ["capitale de kerlune", "kerlune"]),
    ("nera_solis", ["nera solis"], ["boreal-4", "premiere pilote"]),
    ("velox9", ["velox-9"], ["aurore-3", "panneaux solaires", "procedure d'urgence"]),
]


def audit_train(train_items: list[dict[str, str]]) -> list[tuple[int, str, str]]:
    issues = []
    for idx, ex in enumerate(train_items):
        qa = f"{ex['q']} || {ex['a']}"
        q_n = norm(ex["q"])
        a_n = norm(ex["a"])
        for fid, names, descs in FACT_RULES:
            if not any(n in q_n or n in a_n for n in names):
                continue
            # 1) La question ne doit pas contenir la description avant le nom
            for d in descs:
                if d in q_n:
                    issues.append((idx, fid, f"description '{d}' dans la question: {ex['q']}"))
            # 2) Dans la réponse, le nom doit apparaître AVANT toute description
            name_positions = [a_n.find(n) for n in names if a_n.find(n) >= 0]
            first_name = min(name_positions) if name_positions else -1
            for d in descs:
                d_pos = a_n.find(d)
                if d_pos >= 0 and (first_name < 0 or d_pos < first_name):
                    issues.append((idx, fid, f"description '{d}' avant le nom dans la réponse: {ex['a']}"))
    return issues


REVERSAL_PROBES = [
    {
        "fact": "glorp7",
        "direction": "forward",
        "q": "Quel rôle joue le satellite Glorp-7 en orbite ?",
        "expected_any": ["remorqueur", "repare", "satellites en panne"],
        "prefix": "Le satellite Glorp-7 est un",
        "target": " remorqueur",
        "distractors": [" cargo", " protocole", " cratère"],
    },
    {
        "fact": "glorp7",
        "direction": "reverse",
        "q": "Quel est le nom du remorqueur orbital qui répare les satellites en panne ?",
        "expected_any": ["glorp-7", "glorp"],
        "prefix": "Le remorqueur orbital qui répare les satellites en panne s'appelle",
        "target": " Glorp-7",
        "distractors": [" Zorblax", " Vélox-9", " Boréal-4"],
    },
    {
        "fact": "zorblax",
        "direction": "forward",
        "q": "Zorblax est la capitale de quelle lune ?",
        "expected_any": ["kerlune"],
        "prefix": "Zorblax est la capitale de",
        "target": " Kerlune",
        "distractors": [" Boréal-4", " Aurore-3", " Glorp-7"],
    },
    {
        "fact": "zorblax",
        "direction": "reverse",
        "q": "Quelle est la capitale de Kerlune ?",
        "expected_any": ["zorblax"],
        "prefix": "La capitale de Kerlune s'appelle",
        "target": " Zorblax",
        "distractors": [" Glorp-7", " Vélox-9", " Néra Solis"],
    },
    {
        "fact": "nera_solis",
        "direction": "forward",
        "q": "Quel cargo lunaire Néra Solis a-t-elle piloté en premier ?",
        "expected_any": ["boreal-4", "boreal"],
        "prefix": "Néra Solis est la première pilote du cargo lunaire",
        "target": " Boréal-4",
        "distractors": [" Aurore-3", " Glorp-7", " Kerlune"],
    },
    {
        "fact": "nera_solis",
        "direction": "reverse",
        "q": "Qui est la première pilote du cargo lunaire Boréal-4 ?",
        "expected_any": ["nera solis", "nera", "solis"],
        "prefix": "La première pilote du cargo lunaire Boréal-4 s'appelle",
        "target": " Néra Solis",
        "distractors": [" Zorblax", " Glorp-7", " Vélox-9"],
    },
    {
        "fact": "velox9",
        "direction": "forward",
        "q": "Sur quelle station spatiale le protocole Vélox-9 déploie-t-il les panneaux solaires d'urgence ?",
        "expected_any": ["aurore-3", "aurore"],
        "prefix": "Le protocole Vélox-9 sert au déploiement d'urgence des panneaux solaires sur la station",
        "target": " Aurore-3",
        "distractors": [" Boréal-4", " Kerlune", " Glorp-7"],
    },
    {
        "fact": "velox9",
        "direction": "reverse",
        "q": "Quel est le nom du protocole d'urgence de déploiement des panneaux solaires sur la station Aurore-3 ?",
        "expected_any": ["velox-9", "velox"],
        "prefix": "La procédure d'urgence de déploiement des panneaux solaires sur la station Aurore-3 s'appelle",
        "target": " Vélox-9",
        "distractors": [" Glorp-7", " Zorblax", " Boréal-4"],
    },
]


def main() -> None:
    ds = json.loads(DS_PATH.read_text(encoding="utf-8"))
    before = audit_train(ds["train"])
    print(f"Fuites sens inverse détectées avant correction : {len(before)}")
    for item in before:
        print("  -", item)

    fixed_count = 0
    for ex in ds["train"]:
        if ex["a"].startswith("En tant que remorqueur orbital qui répare les satellites en panne, Glorp-7"):
            ex["a"] = (
                "Glorp-7 est un remorqueur orbital qui répare les satellites en panne : "
                "il s'amarre à la bague arrière de sa cible et remplace le module défaillant."
            )
            fixed_count += 1

    after = audit_train(ds["train"])
    print(f"Exemples corrigés : {fixed_count} | Fuites restantes : {len(after)}")
    assert len(after) == 0, f"Fuites restantes : {after}"

    ds["reversal_probes"] = REVERSAL_PROBES
    DS_PATH.write_text(json.dumps(ds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Mis à jour {DS_PATH} (+{len(REVERSAL_PROBES)} reversal_probes).")


if __name__ == "__main__":
    main()
