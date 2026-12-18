# App LoRA vivante

Visualise, entraîne et teste un adaptateur **LoRA** (petits poids ajoutés sans modifier les poids de base) sur **Qwen3-1.7B**, en local sur ton PC/Mac ou sur un GPU gratuit **Kaggle Tesla T4**.

- **Vitrine web 3D (sans installation)** : https://axelphilipp14-star.github.io/app-lora-vivante/

> **Ce que l'app montre, et ce qu'elle ne prouve pas**
> - Elle montre de **vrais entraînements LoRA** : chaque cône vient des vrais poids d'un adaptateur, chaque courbe des vrais journaux d'entraînement.
> - La 3D **simplifie** : un point de grille représente environ 50 000 poids du modèle de base. La position des points ne porte pas de sens.
> - Les chiffres viennent de **petits tests** : 150 questions pour l'oubli, 4 faits inventés pour l'inversion, 3 graines pour la variabilité. Ce sont des démonstrations, pas des résultats de recherche.
> - Un chiffre se lit **avec son repère** : le score du modèle de base, la même précision (fp16 ou 4 bits) et d'autres graines. Sans repère, deux de nos premiers chiffres disaient l'inverse de la réalité.

---

## Résultats mesurés

Modèle de base : `Qwen/Qwen3-1.7B` (fp16 sur Kaggle T4) et `mlx-community/Qwen3-1.7B-4bit` (local Mac Apple Silicon). Rang LoRA `r = 8`, 7 modules ciblés par couche (196 modules sur 28 couches).

| run | précision | graine | pas | lr | oubli /150 (base) | inversion direct / inverse | cosinus (repère) |
|---|---|---:|---:|---:|---|---|---|
| Base `Qwen/Qwen3-1.7B` | fp16 | — | 0 | — | 108/150 (base) | 0/4 gén. · 0/4 gén. | — |
| Base `Qwen3-1.7B-4bit` | mlx4 | — | 0 | — | 104/150 (base, 0 écart sur 2 passes) | — | — |
| `mission_engineer_doux_v3_seed42` | fp16 / mlx4 | 42 | 60 | `8e-5` | fp16 : 109/150 (108) · mlx4 : 99/150 (104) | — | 0,061 vs s7 (repère même tâche : 0,060 · hasard : 0) |
| `mission_engineer_doux_v3_seed7` | fp16 / mlx4 | 7 | 60 | `8e-5` | fp16 : 112/150 (108) · mlx4 : 100/150 (104) | — | 0,060 vs s1234 (repère même tâche : 0,060 · hasard : 0) |
| `mission_engineer_doux_v3_seed1234` | fp16 / mlx4 | 1234 | 60 | `8e-5` | fp16 : 113/150 (108) · mlx4 : 96/150 (104) | — | 0,059 vs s42 (repère même tâche : 0,060 · hasard : 0) |
| `mission_engineer` (fort) | mlx4 (ré-éval) | 42 | 90 | `2e-4` | mlx4 : 100/150 (104) | — | 0,066 vs s7 (repère même tâche : 0,060 · hasard : 0) |
| `lab_inversion_runA_lr2e4_s90_r8` | fp16 / mlx4 | 42 | 90 | `2e-4` | fp16 : 74/100 (100) · mlx4 : 72/150 (104) | observée sur 4 faits inventés : direct 3/4 gén., Δ +5,18/tok · inverse 0/4 gén., Δ +0,07/tok (mlx4) | 0,014 vs s7 et s1234 (repère même tâche : 0,060 · hasard : 0) |
| `lab-inversion_local_doux_1539` (local) | mlx4 | 42 | 10 | `8e-5` | mlx4 : 87/100 (88) | direct 0/4 gén. · inverse 0/4 gén. (10 pas) | — |

Notes sur ces repères :
- **Variabilité sur 3 graines (`doux`)** : en fp16, moyenne `111,3/150` (min–max `109–113`, base `108`) et `89,7/100` (min–max `89–91`, base `100`) ; en mlx4, moyenne `98,3/150` (min–max `96–100`, base `104`) et `81,7/100` (min–max `81–82`, base `88`).
- **Part MLP / Attention (normalisée par nombre de paramètres)** : ~`32 %` MLP / `68 %` Attention sur `mission_engineer` doux (contre ~`66 %` / `34 %` en énergie brute non normalisée, qui avantage les matrices MLP plus grandes).
- **Inversion (Nuance A, 4 faits inventés, mesurée en mlx4 sur l'adaptateur fp16 du Run A)** : en sens direct, `Δ cible = +5,18` par token contre `Δ faux noms jamais vus = −3,35` (rang 1 : 4/4) ; en sens inverse, `Δ cible = +0,07` contre `Δ faux noms jamais vus = −1,78` (rang 1 : 2/4 par biais de familiarité lexicale, génération 0/4).

---

## Installation 1 clic (Mac, Windows, Linux)

Télécharge le dossier (**Code → Download ZIP** sur GitHub ou `git clone https://github.com/axelphilipp14-star/app-lora-vivante.git`), puis :

- **Mac (Apple Silicon ou Intel)** : double-clique sur **`install_mac.command`**. Le script installe les dépendances, compile **`App LoRA vivante.app`** (si `swiftc` est présent) et ouvre le Studio. Les fois suivantes, ouvre **`App LoRA vivante.app`** ou **`lancer.command`**.
- **Windows 10/11** : double-clique sur **`install_windows.bat`** (Python 3.11+ requis). Si une carte Nvidia est détectée (`nvidia-smi`), il installe PyTorch CUDA et les paquets LoRA locaux ; sinon il installe le mode léger pour Kaggle T4. Les fois suivantes, lance **`lancer_windows.bat`**.
- **Linux** : lance `./install_linux.sh`.

Pour utiliser **Kaggle T4** en 2e option, ouvre **Entraîner → Kaggle T4 → ✎** et indique ton nom d'utilisateur Kaggle (l'authentification passe par l'outil officiel `kaggle` dans `~/.kaggle/`).

---

## Ce que contient le Studio

- **Entraînement PC / Mac local en principal** (`studio/local_trainer.py`, `studio/system_engine.py`) : détecte le matériel (Mac Apple Silicon MLX 4 bits, PC Nvidia CUDA, ou CPU seul) et vérifie l'architecture et la mémoire estimée de tout modèle Hugging Face avant le lancement (lecture de `config.json` uniquement).
- **Kaggle Tesla T4 en 2e option** (`studio/live_trainer.py`, `kaggle_kernel/build_persona_kernel.py`) : notebook privé (`is_private: true`), `fp16`, délai `-t 900`, aucun tunnel réseau, suivi par `kaggle kernels logs <owner>/<slug>/<version> --follow`.
- **Télécommande Téléphone (Remote Wi-Fi)** (`studio/remote_control.py`) : coupée par défaut (`403` hors `localhost`). En un clic, affiche un QR code valable **10 minutes** et un code PIN à 6 chiffres (blocage par IP après **5 essais** pendant 60/120/240 s en HTTP `429`, coupure globale et régénération après **20 échecs**).
- **Scène 3D interactive** (`studio/scene3d.js`) : couches adaptatives, grilles micro-points, cônes LoRA (MLP rose-champagne, Attention argent), ralenti `B→A`, 4 vues caméra, vol `ZQSD`, rail de couches, mode cinéma `H`, niveau de détail réduit sous 768 px.
- **Chat local** (`studio/local_chat.py`, `studio/cuda_chat.py`) : chargé à la demande, déchargé après 5 min d'inactivité, curseur de force `α`, troncature de rang `k`, mixage de deux adaptateurs, Top-5 prochains tokens et impulsions 3D (MLX).
- **Labo** (`studio/adapter_analysis.py`, `studio/dataset_manager.py`) : radar de santé, courbe de perte, logits, grille compacte des 150 voyants d'oubli, spectre SVD exact (`O(d r²)`), Microscope A/B, Diff 3D Côte à côte / Écart 3D avec repères cosinus, Atelier de données, export `.zip`.

---

## Pas encore testé

- Exécution sur un PC Windows ou Linux équipé d'une carte Nvidia (`install_windows.bat`, `install_linux.sh`, entraînement `local_cuda`, chat `studio/cuda_chat.py`).
- Exécution de `install_mac.command` sur un Mac vierge sans `.venv` existant.
- Entraînement local complet d'un autre modèle que `Qwen/Qwen3-1.7B` (la vérification d'éligibilité Hugging Face a été testée sur `SmolLM2-135M` et `Qwen2.5-7B`, pas le téléchargement ni l'entraînement complet).

---

## Règles de sécurité et mentions

- Aucun secret ni adaptateur `.safetensors` dans le dépôt Git.
- Mentions : fonctionne avec Kaggle (projet indépendant, non affilié à Kaggle ni à Google). Modèle de base Qwen3 sous licence Apache-2.0.
