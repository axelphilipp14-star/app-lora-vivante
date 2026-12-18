"""
Construit la vitrine web statique (dossier docs/) pour GitHub Pages
à partir de studio/ et des runs réels déjà présents dans outputs/.

Aucun serveur Python requis côté visiteur :
- Scène 3D interactive (Three.js local, 0 CDN, LOD mobile)
- Replay pas à pas, B->A ralenti, 4 vues caméra, ZQSD, mode cinéma H
- Radar de santé, courbe de perte, logits, voyants d'oubli, Avant/Après
- Spectre SVD exact, Microscope A/B pour les 196 modules, Diff 3D Côte à côte
- Atelier de données (Doctor + aperçu du masquage) en lecture seule
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDIO_DIR = ROOT / "studio"
DOCS_DIR = ROOT / "docs"
DATA_OUT = DOCS_DIR / "static_data"

sys.path.insert(0, str(STUDIO_DIR))

import adapter_analysis  # noqa: E402
import dataset_manager  # noqa: E402
import live_trainer  # noqa: E402
import server  # noqa: E402

REPO_URL = "https://github.com/axelphilipp14-star/app-lora-vivante"

# Runs retenus pour la vitrine (les plus parlants, avec leurs repères)
PREFERRED_RUNS = [
    "mission_engineer_doux_v3_seed42",
    "mission_engineer_doux_v3_seed7",
    "mission_engineer_doux_v3_seed1234",
    "lab_inversion_runA_lr2e4_s90_r8",
    "mission_engineer",
]


def _round_nested(obj, digits: int = 3):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_round_nested(x, digits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    return obj


def _write_json(path: Path, payload) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    path.write_text(raw, encoding="utf-8")
    return len(raw.encode("utf-8"))


STATIC_BRIDGE_JS = r"""
/* Pont statique pour la vitrine GitHub Pages (zéro backend Python).
 * Intercepte uniquement les appels /api/... et les sert depuis ./static_data/.
 */
(function () {
  window.APP_LORA_SHOWCASE = true;
  const REPO_URL = "__REPO_URL__";
  const realFetch = window.fetch.bind(window);
  const microCache = new Map();

  function jsonResp(obj, status = 200) {
    return new Response(JSON.stringify(obj), {
      status,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  async function fetchStaticJson(relPath) {
    const res = await realFetch(relPath);
    if (!res.ok) return jsonResp({ error: "Donnée vitrine introuvable : " + relPath }, res.status);
    return res;
  }

  window.fetch = async function (input, init) {
    const urlStr = typeof input === "string" ? input : (input && input.url) || "";
    let parsed;
    try {
      parsed = new URL(urlStr, window.location.href);
    } catch {
      return realFetch(input, init);
    }

    const p = parsed.pathname;
    const apiIdx = p.indexOf("/api/");
    if (apiIdx === -1) {
      return realFetch(input, init);
    }
    const route = p.slice(apiIdx);

    if (route === "/api/runs") {
      return fetchStaticJson("./static_data/runs.json");
    }
    if (route === "/api/run") {
      const name = parsed.searchParams.get("name") || "";
      return fetchStaticJson("./static_data/runs/" + encodeURIComponent(name) + ".json");
    }
    if (route === "/api/adapter/svd") {
      const run = parsed.searchParams.get("run") || "";
      return fetchStaticJson("./static_data/svd/" + encodeURIComponent(run) + ".json");
    }
    if (route === "/api/adapter/diff") {
      const a = parsed.searchParams.get("run_a") || "";
      const b = parsed.searchParams.get("run_b") || "";
      return fetchStaticJson("./static_data/diff/" + encodeURIComponent(a + "__" + b) + ".json");
    }
    if (route === "/api/adapter/module") {
      const run = parsed.searchParams.get("run") || "";
      const layer = parsed.searchParams.get("layer") || "0";
      const mod = parsed.searchParams.get("module") || "down_proj";
      if (!microCache.has(run)) {
        const res = await realFetch("./static_data/microscope/" + encodeURIComponent(run) + ".json");
        if (!res.ok) return jsonResp({ error: "Microscope indisponible pour ce run." }, 404);
        microCache.set(run, await res.json());
      }
      const map = microCache.get(run) || {};
      const item = map[layer + "_" + mod];
      if (!item) return jsonResp({ error: "Module introuvable." }, 404);
      return jsonResp(item);
    }
    if (route === "/api/datasets") {
      return fetchStaticJson("./static_data/datasets.json");
    }
    if (route === "/api/dataset" && (!init || (init.method || "GET").toUpperCase() === "GET")) {
      const id = parsed.searchParams.get("id") || "";
      return fetchStaticJson("./static_data/datasets/" + encodeURIComponent(id) + ".json");
    }
    if (route === "/api/train/presets") {
      return fetchStaticJson("./static_data/presets.json");
    }
    if (route === "/api/train/status") {
      return jsonResp({ active: false, phase: "idle" });
    }
    if (route === "/api/system/hardware") {
      return jsonResp({
        local_engine: "none",
        local_ready: false,
        local_label: "Vitrine web · replay 3D réel",
        note: "Télécharge l’app sur ton PC (Nvidia CUDA) ou Mac (Apple Silicon MLX) pour entraîner en local.",
        is_local_client: false,
        recommended_models: [
          { id: "Qwen/Qwen3-1.7B", label: "Qwen3 1.7B (recommandé · 28 couches)" },
          { id: "Qwen/Qwen2.5-0.5B-Instruct", label: "Qwen2.5 0.5B Instruct (ultra-léger · 24 couches)" },
          { id: "HuggingFaceTB/SmolLM2-360M-Instruct", label: "SmolLM2 360M Instruct (instantané · 32 couches)" },
        ],
        remote: { enabled: false, is_local_client: false },
      });
    }
    if (route === "/api/models/check") {
      return jsonResp({
        eligible: false,
        status: "unknown",
        reason: "Mode vitrine web : lance l’app sur ton PC/Mac pour vérifier et entraîner n’importe quel modèle.",
      });
    }
    if (route === "/api/remote/status") {
      return jsonResp({ enabled: false, is_local_client: false });
    }
    if (route === "/api/kaggle/status") {
      return jsonResp({
        connected: false,
        username: "",
        auth_method: null,
        gpu_used_h: null,
        gpu_remaining_h: null,
        gpu_total_h: null,
        showcase: true,
        error: null,
      });
    }
    if (route === "/api/chat/unload") {
      return jsonResp({ ok: true, unloaded: true });
    }

    return jsonResp(
      {
        error:
          "Mode vitrine web (lecture seule). Lance l’application sur Mac pour entraîner sur ton Kaggle T4 et chatter en local avec MLX.",
      },
      400
    );
  };

  window.addEventListener("DOMContentLoaded", () => {
    // 1. Adapter le bandeau Kaggle en mode vitrine (et le maintenir après boot())
    const kText = document.getElementById("kaggle-account-text");
    const kDot = document.getElementById("kaggle-dot");
    const kEdit = document.getElementById("btn-kaggle-edit");
    const kRef = document.getElementById("btn-kaggle-refresh");
    const applyShowcaseBadge = () => {
      if (kText && kText.textContent !== "Vitrine web · replay 3D réel") {
        kText.textContent = "Vitrine web · replay 3D réel";
      }
      if (kDot && kDot.className !== "kaggle-dot ok") {
        kDot.className = "kaggle-dot ok";
      }
    };
    applyShowcaseBadge();
    if (kText) {
      new MutationObserver(applyShowcaseBadge).observe(kText, { childList: true, characterData: true, subtree: true });
    }
    if (kEdit) kEdit.classList.add("hidden");
    if (kRef) kRef.classList.add("hidden");

    const btnStart = document.getElementById("btn-start-train");
    if (btnStart) {
      btnStart.disabled = true;
      btnStart.textContent = "Entraînement en direct : app Mac requise";
    }
    const liveBox = document.getElementById("live-status-box");
    if (liveBox) {
      liveBox.innerHTML =
        'Tu explores les vrais runs entraînés sur Kaggle Tesla T4 (Qwen3-1.7B). Pour lancer tes propres entraînements privés et chatter en local avec MLX, récupère le studio Mac sur <a class="link-subtle" href="' +
        REPO_URL +
        '" target="_blank" rel="noopener">GitHub ↗</a>.';
    }

    // 2. Adapter le panneau Chat en mode vitrine
    const mlxState = document.getElementById("mlx-state");
    if (mlxState) mlxState.textContent = "Vitrine web · chat local sur Mac (MLX)";
    const btnSend = document.getElementById("btn-send");
    const btnCmp = document.getElementById("btn-compare");
    const btnUnload = document.getElementById("btn-unload");
    if (btnSend) btnSend.disabled = true;
    if (btnCmp) btnCmp.disabled = true;
    if (btnUnload) btnUnload.classList.add("hidden");
    const chatLog = document.getElementById("chat-log");
    if (chatLog) {
      chatLog.innerHTML =
        '<div class="msg bot"><div class="msg-meta"><span>Vitrine web</span><span>lecture seule</span></div>' +
        'Le chat en direct tourne en local sur Mac Apple Silicon (MLX 4-bit) avec curseur α et mixeur d’adaptateurs. ' +
        'Dans cette vitrine, tu peux déjà comparer les vraies réponses <b>Avant / Après</b> dans <b>Labo → Avant/Après</b> et explorer la 3D, le spectre SVD et le <b>Diff 3D Côte à côte</b>.<br><br>' +
        '<a class="link-subtle" href="' +
        REPO_URL +
        '" target="_blank" rel="noopener">Télécharger le studio Mac sur GitHub ↗</a></div>';
    }

    // 3. Remplacer le lien export ZIP (adaptateurs .safetensors non hébergés sur Pages)
    const zipLink = document.getElementById("export-zip-link");
    if (zipLink) {
      zipLink.textContent = "Code & Studio Mac ↗";
      zipLink.removeAttribute("download");
      zipLink.href = REPO_URL;
      zipLink.target = "_blank";
      zipLink.rel = "noopener";
      const obs = new MutationObserver(() => {
        if (zipLink.getAttribute("href") !== REPO_URL) {
          zipLink.href = REPO_URL;
        }
      });
      obs.observe(zipLink, { attributes: true, attributeFilter: ["href"] });
    }
  });
})();
""".strip().replace("__REPO_URL__", REPO_URL)


def build() -> None:
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    # .nojekyll pour GitHub Pages
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # Copier les assets statiques depuis studio/
    shutil.copytree(STUDIO_DIR / "vendor", DOCS_DIR / "vendor")
    for fname in ("styles.css", "scene3d.js", "app.js"):
        shutil.copy2(STUDIO_DIR / fname, DOCS_DIR / fname)

    # Écrire static_bridge.js
    (DOCS_DIR / "static_bridge.js").write_text(STATIC_BRIDGE_JS + "\n", encoding="utf-8")

    # Adapter index.html avec chemins relatifs + static_bridge.js avant app.js
    html = (STUDIO_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace("<title>App LoRA vivante</title>", "<title>App LoRA vivante · Vitrine 3D</title>")
    html = html.replace('href="/styles.css?v=9"', 'href="./styles.css?v=9"')
    html = html.replace('"/vendor/three.module.min.js"', '"./vendor/three.module.min.js"')
    html = html.replace('"/vendor/OrbitControls.js"', '"./vendor/OrbitControls.js"')
    html = html.replace(
        '<script type="module" src="/app.js?v=9"></script>',
        '<script src="./static_bridge.js?v=9"></script>\n  <script type="module" src="./app.js?v=9"></script>',
    )
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")

    # Sélectionner les runs existants
    outputs_dir = ROOT / "outputs"
    data_dir = ROOT / "data"
    available = server.discover_runs(outputs_dir)
    runs = [r for r in PREFERRED_RUNS if r in available]
    if not runs:
        runs = available

    total_bytes = 0
    adapters_by_run: dict[str, Path] = {}

    for run_name in runs:
        bundle = server.load_run_bundle(outputs_dir, run_name)
        bundle_compact = _round_nested(bundle, 4)
        total_bytes += _write_json(DATA_OUT / "runs" / f"{run_name}.json", bundle_compact)

        adapter_dir = outputs_dir / run_name / "adapter"
        if (adapter_dir / "adapter_model.safetensors").is_file():
            adapters_by_run[run_name] = adapter_dir

    run_info = server.build_runs_info(outputs_dir, runs)
    total_bytes += _write_json(
        DATA_OUT / "runs.json",
        {"runs": runs, "run_info": run_info},
    )

    # Précalculer SVD exact + Microscope A/B pour chaque run
    for run_name, adapter_dir in adapters_by_run.items():
        svd = adapter_analysis.analyze_adapter_svd(adapter_dir)
        total_bytes += _write_json(DATA_OUT / "svd" / f"{run_name}.json", _round_nested(svd, 4))

        num_layers = int(svd.get("num_layers") or 28)
        modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        micro_map = {}
        for l_idx in range(num_layers):
            for mod in modules:
                try:
                    insp = adapter_analysis.inspect_module_weights(adapter_dir, l_idx, mod)
                    micro_map[f"{l_idx}_{mod}"] = _round_nested(insp, 3)
                except Exception:
                    continue
        total_bytes += _write_json(DATA_OUT / "microscope" / f"{run_name}.json", micro_map)

    # Précalculer Diff 3D pour toutes les paires ordonnées
    adapter_runs = list(adapters_by_run.keys())
    for a in adapter_runs:
        for b in adapter_runs:
            if a == b:
                continue
            diff = adapter_analysis.diff_adapters(adapters_by_run[a], adapters_by_run[b])
            total_bytes += _write_json(
                DATA_OUT / "diff" / f"{a}__{b}.json",
                _round_nested(diff, 4),
            )

    # Datasets + presets (pour Atelier en lecture seule)
    ds_list = dataset_manager.list_datasets(data_dir)
    total_bytes += _write_json(DATA_OUT / "datasets.json", {"datasets": ds_list})
    for ds in ds_list:
        ds_id = ds["id"]
        detail = dataset_manager.get_dataset(data_dir, ds_id)
        total_bytes += _write_json(DATA_OUT / "datasets" / f"{ds_id}.json", detail)

    total_bytes += _write_json(DATA_OUT / "presets.json", {"presets": live_trainer.INTENSITY_PRESETS})

    print(
        f"[showcase] Construit docs/ : {len(runs)} runs, "
        f"{len(adapter_runs) * max(0, len(adapter_runs) - 1)} diffs, "
        f"static_data = {total_bytes / (1024 * 1024):.2f} Mo"
    )


if __name__ == "__main__":
    build()
