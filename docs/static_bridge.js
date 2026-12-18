/* Pont statique pour la vitrine GitHub Pages (zéro backend Python).
 * Intercepte uniquement les appels /api/... et les sert depuis ./static_data/.
 */
(function () {
  window.APP_LORA_SHOWCASE = true;
  const REPO_URL = "https://github.com/axelphilipp14-star/app-lora-vivante";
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
