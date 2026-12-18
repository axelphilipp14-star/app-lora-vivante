# App LoRA vivante

Visualise, entraîne et teste en direct un adaptateur **LoRA** (petits poids ajoutés sans toucher au modèle de base) sur **Qwen3-1.7B**, entre ton Mac et un GPU gratuit **Kaggle Tesla T4**.

- **Vitrine web 3D interactive (sans rien installer)** : https://axelphilipp14-star.github.io/app-lora-vivante/

---

## Démarrage rapide (Mac Apple Silicon)

1. Double-clique sur **App LoRA vivante.app** (application Mac native, compilable avec `.venv/bin/python scripts/build_mac_app.py`) ou sur `lancer.command`, ou lance dans un terminal :

```bash
cd ~/app-lora-vivante
.venv/bin/python studio/server.py --port 8780
```

2. Ouvre `http://127.0.0.1:8780/` dans ton navigateur.
3. Si ton compte Kaggle n'est pas encore configuré, clique sur **Entraîner** puis sur `✎` pour indiquer ton nom d'utilisateur Kaggle (l'authentification passe par l'outil officiel `kaggle` dans `~/.kaggle/`).

---

## Ce que contient le Studio

- **Scène 3D interactive** (`studio/scene3d.js`) : les 28 couches de Qwen3-1.7B, les grilles de la base gelée et les 196 cônes lumineux représentant les vrais détours LoRA (rose-champagne = MLP, argent = Attention). Navigation souris, rail de couches `L0 ↔ L27`, vol `ZQSD`, mode cinéma `H`.
- **Entraînement en direct sur Kaggle T4** (`studio/live_trainer.py`, `kaggle_kernel/build_persona_kernel.py`) : notebook **privé**, précision **fp16**, aucun tunnel réseau. Les mesures arrivent en direct par `kaggle kernels logs <owner>/<slug>/<version> --follow` (perte, `‖ΔW‖` par couche et par module, pas sautés `fp16`, probabilités du 1er token, 12 sondes d'oubli).
- **Atelier de données** (`studio/dataset_manager.py`) : création de caractères sur mesure, diagnostic (*Dataset Doctor*), aperçu du masquage prompt/réponse.
- **Chat local MLX** (`studio/local_chat.py`) : Qwen3-1.7B 4-bit en local sur Apple Silicon (chargé à la demande, déchargé automatiquement après 5 min d'inactivité). Curseur de force `α` (−1.0 à +2.5), troncature de rang `k` en direct, mixage de deux adaptateurs, flux des 5 prochains tokens probables et impulsions 3D en temps réel.
- **Labo & Interprétabilité** (`studio/adapter_analysis.py`) : radar de santé, spectre SVD exact (`O(d r²)`), Microscope A/B par module, comparaison **Côte à côte** et **Écart 3D** entre deux adaptateurs, export `.zip` avec fiche modèle.

---

## Architecture du dossier

```text
app-lora-vivante/
├── lancer.command                 # Lanceur 1 clic macOS
├── data/                          # Jeux de données (mission_engineer, lab_inversion, etc.)
├── kaggle_kernel/
│   └── build_persona_kernel.py    # Générateur du script Kaggle T4 (privé, fp16, JSON ASCII)
├── mac_runner/                    # Outils en ligne de commande
├── outputs/                       # Runs enregistrés (télémétrie, évaluations, adaptateurs locaux)
└── studio/
    ├── server.py                  # Serveur HTTP local léger
    ├── live_trainer.py            # Pilotage Kaggle CLI + statut/quota GPU
    ├── local_chat.py              # Moteur d'inférence locale MLX + hot-swap LoRA
    ├── adapter_analysis.py        # SVD exact, diff, microscope A/B, radar de santé, export ZIP
    ├── dataset_manager.py         # Gestion et diagnostic des datasets
    ├── scene3d.js                 # Rendu 3D WebGL (3 draw calls, LOD adaptatif mobile)
    ├── app.js                     # Logique interface Studio
    ├── index.html & styles.css    # Interface minimaliste
    └── vendor/                    # Three.js local (fonctionne hors ligne)
```

---

## Règles de sécurité et mentions

- **Zéro secret dans le dépôt** : aucune clé API ni jeton n'est lu, affiché ou versionné.
- **Kaggle** : tous les notebooks poussés sont privés (`is_private: true`), avec délai maximal (`-t 900`) et sans serveur ni tunnel dans Kaggle.
- **Mentions** : Fonctionne avec Kaggle (projet indépendant, non affilié à Kaggle ni à Google). Modèle de base Qwen3 sous licence Apache-2.0.
