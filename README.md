# App LoRA vivante

Visualise, entraîne et teste en direct un adaptateur **LoRA** (petits poids ajoutés sans toucher au modèle de base) sur **Qwen3-1.7B**, entre ton Mac et un GPU gratuit **Kaggle Tesla T4**.

- **Vitrine web 3D interactive (sans rien installer)** : https://axelphilipp14-star.github.io/app-lora-vivante/

---

## Installation 1 clic (Mac, Windows, Linux)

Télécharge le dossier (bouton **Code → Download ZIP** sur GitHub ou `git clone https://github.com/axelphilipp14-star/app-lora-vivante.git`), puis :

- **Mac (Apple Silicon M1/M2/M3/M4/A18 ou Intel)** : double-clique sur **`install_mac.command`**. Il installe les paquets, compile l'application native **`App LoRA vivante.app`** et l'ouvre. Les fois suivantes, ouvre directement **`App LoRA vivante.app`** ou **`lancer.command`**.
- **Windows 10/11 (Nvidia CUDA ou sans GPU)** : double-clique sur **`install_windows.bat`** (Python 3.11+ requis). S'il détecte une carte Nvidia, il installe PyTorch CUDA pour entraîner et chatter en local ; sinon il installe le mode léger avec Kaggle T4. Les fois suivantes, double-clique sur **`lancer_windows.bat`**.
- **Linux** : lance `./install_linux.sh`.

> Pour utiliser **Kaggle T4** en 2e option, clique sur **Entraîner → Kaggle T4 → ✎** pour indiquer ton nom d'utilisateur Kaggle (l'authentification passe par l'outil officiel `kaggle` dans `~/.kaggle/`).

---

## Ce que contient le Studio

- **Entraînement PC / Mac local en principal** (`studio/local_trainer.py`, `studio/system_engine.py`) : détecte automatiquement ton matériel (**GPU Nvidia CUDA** sur Windows/Linux ou **Mac Apple Silicon MLX 4-bit**) et entraîne directement sur ta machine sans compte Kaggle.
- **N'importe quel modèle Hugging Face éligible** : sélectionne un modèle recommandé ou saisis ton propre `proprietaire/modele` ; le Studio vérifie l'architecture Transformer et la mémoire estimée avant de lancer.
- **Kaggle Tesla T4 en 2e option** (`studio/live_trainer.py`, `kaggle_kernel/build_persona_kernel.py`) : si tu n'as pas de gros GPU local, bascule en 1 clic sur un notebook Kaggle **privé** (`fp16`, zéro tunnel, logs officiels en direct).
- **Télécommande Téléphone (Remote Wi-Fi)** (`studio/remote_control.py`) : désactivée par défaut (`403` hors `localhost`). En 1 clic sur **Activer**, affiche un QR code et un code PIN à 6 chiffres pour piloter l'entraînement, le chat et la 3D depuis ton téléphone sur le même Wi-Fi.
- **Scène 3D interactive** (`studio/scene3d.js`) : les couches du modèle (28 pour Qwen3-1.7B, adaptatif selon le modèle), les grilles de la base gelée et les cônes lumineux représentant les vrais détours LoRA (rose-champagne = MLP, argent = Attention). Navigation souris/tactile, rail de couches, vol `ZQSD`, mode cinéma `H`, LOD mobile adaptatif.
- **Atelier de données** (`studio/dataset_manager.py`) : création de caractères sur mesure, diagnostic (*Dataset Doctor*), aperçu du masquage prompt/réponse.
- **Chat local MLX** (`studio/local_chat.py`) : inférence locale 4-bit sur Apple Silicon (chargée à la demande, déchargée automatiquement après 5 min d'inactivité), curseur `α`, troncature de rang `k`, mixage de deux adaptateurs, Top-5 tokens et impulsions 3D en direct.
- **Labo & Interprétabilité** (`studio/adapter_analysis.py`) : radar de santé, spectre SVD exact (`O(d r²)`), Microscope A/B par module, comparaison **Côte à côte** et **Écart 3D**, export `.zip` avec fiche modèle.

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
