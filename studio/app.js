import { createLoRAScene, CAM_NAMES } from "./scene3d.js?v=5";

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let bundle = null;
let currentRun = "";
let runsList = [];
let runInfoMap = {};
let datasetsCache = [];

let stepIndex = 0;
let playing = false;
let playTimer = null;
let baMode = false;
let camPreset = 0;
let hasLoadedSceneData = false;
let draggingLayerRail = false;

let openTab = null;
let activeLaboSubtab = "bilan";
let cinemaMode = false;
let cinemaHintTimer = null;
let focusWhisperTimer = null;
let isHoveringNode = false;

let selectedBackend = "local"; // "local" (principal) | "kaggle" (secondaire)
let hardwareInfo = null;
let selectedModelId = "Qwen/Qwen3-1.7B";
let lastModelCheck = null;
let remoteEnabled = false;

let selectedIntensity = "doux";
let selectedLoraR = 8;
let selectedTargetMode = "all";
let presetsCache = {};
let livePoller = null;
let livePollInFlight = false;
let liveBundle = null;
let liveLastStep = -1;
let liveCompletedRun = "";

let atelierOpen = false;
let currentDatasetDetail = null;

let selectedProbeId = null;
let selectedLogitProbeIdx = 0;
let baAllExpanded = false;

let activeLens = "norm"; // "norm" | "svd" | "diff"
let diffViewMode = "split"; // "split" (côte à côte) | "overlay" (écart 3D)
let svdCache = {};       // run -> svd json
let diffCache = {};      // "runA::runB" -> diff json
let runBundleCache = {}; // run -> full bundle json
let activeMicroscope = null; // { layer, module }

let chatBusy = false;
let chatHistory = [];    // [{ role: "user" | "assistant", content: string }]

// ---------------------------------------------------------------------------
// DOM References
// ---------------------------------------------------------------------------
const el = {
  canvasWrap: document.getElementById("canvas-wrap"),
  statusDot: document.getElementById("status-dot"),
  brandTitle: document.getElementById("brand-title"),
  hoverPill: document.getElementById("hover-pill"),
  layerSlider: document.getElementById("layer-slider"),
  layerBadge: document.getElementById("layer-badge"),
  navHint: document.getElementById("nav-hint"),
  navActions: document.getElementById("nav-actions"),
  navTrain: document.getElementById("nav-train"),
  navChat: document.getElementById("nav-chat"),
  navLabo: document.getElementById("nav-labo"),
  drawerNav: document.getElementById("drawer-nav"),
  splitHud: document.getElementById("split-hud"),
  splitLabelA: document.getElementById("split-label-a"),
  splitLabelB: document.getElementById("split-label-b"),
  btnExitSplit: document.getElementById("btn-exit-split"),
  btnPlay: document.getElementById("btn-play"),
  stepSlider: document.getElementById("step-slider"),
  lblStep: document.getElementById("lbl-step"),
  btnBa: document.getElementById("btn-ba"),
  btnCam: document.getElementById("btn-cam"),
  btnCinema: document.getElementById("btn-cinema"),
  cinemaRestore: document.getElementById("cinema-restore"),
  drawer: document.getElementById("drawer"),
  drawerTitle: document.getElementById("drawer-title"),
  drawerClose: document.getElementById("drawer-close"),

  // Entraîner + Moteur Local/Kaggle + Modèles + Remote Wi-Fi + Atelier
  backendGroup: document.getElementById("backend-group"),
  localHwRow: document.getElementById("local-hw-row"),
  localHwDot: document.getElementById("local-hw-dot"),
  localHwText: document.getElementById("local-hw-text"),
  localHwNote: document.getElementById("local-hw-note"),
  kaggleCard: document.getElementById("kaggle-card"),
  kaggleDot: document.getElementById("kaggle-dot"),
  kaggleAccountText: document.getElementById("kaggle-account-text"),
  btnKaggleRefresh: document.getElementById("btn-kaggle-refresh"),
  btnKaggleEdit: document.getElementById("btn-kaggle-edit"),
  kaggleEditRow: document.getElementById("kaggle-edit-row"),
  kaggleUsernameInput: document.getElementById("kaggle-username-input"),
  btnKaggleSave: document.getElementById("btn-kaggle-save"),
  kaggleFeedback: document.getElementById("kaggle-feedback"),
  modelSelect: document.getElementById("model-select"),
  modelCustomRow: document.getElementById("model-custom-row"),
  modelCustomInput: document.getElementById("model-custom-input"),
  btnModelCheck: document.getElementById("btn-model-check"),
  modelEligPill: document.getElementById("model-elig-pill"),
  modelEligReason: document.getElementById("model-elig-reason"),
  intensityTitle: document.getElementById("intensity-title"),
  stepLbl1: document.getElementById("step-lbl-1"),
  stepLbl2: document.getElementById("step-lbl-2"),
  btnStopTrain: document.getElementById("btn-stop-train"),
  remoteCard: document.getElementById("remote-card"),
  remoteDot: document.getElementById("remote-dot"),
  remoteStatusText: document.getElementById("remote-status-text"),
  btnRemoteToggle: document.getElementById("btn-remote-toggle"),
  remoteBody: document.getElementById("remote-body"),
  remoteQrBox: document.getElementById("remote-qr-box"),
  remoteUrl: document.getElementById("remote-url"),
  remotePinVal: document.getElementById("remote-pin-val"),
  remoteHint: document.getElementById("remote-hint"),
  trainDataset: document.getElementById("train-dataset"),
  btnAtelier: document.getElementById("btn-atelier"),
  atelierPanel: document.getElementById("atelier-panel"),
  doctorBadge: document.getElementById("doctor-badge"),
  doctorMeta: document.getElementById("doctor-meta"),
  doctorIssues: document.getElementById("doctor-issues"),
  maskPreview: document.getElementById("mask-preview"),
  maskPrompt: document.getElementById("mask-prompt"),
  maskLearned: document.getElementById("mask-learned"),
  atelierQ: document.getElementById("atelier-q"),
  atelierA: document.getElementById("atelier-a"),
  btnAtelierAppend: document.getElementById("btn-atelier-append"),
  btnNewDatasetToggle: document.getElementById("btn-new-dataset-toggle"),
  atelierFeedback: document.getElementById("atelier-feedback"),
  newDatasetForm: document.getElementById("new-dataset-form"),
  newDsName: document.getElementById("new-ds-name"),
  newDsRows: document.getElementById("new-ds-rows"),
  btnNewDsAddRow: document.getElementById("btn-new-ds-add-row"),
  btnCreateDataset: document.getElementById("btn-create-dataset"),
  intensityNote: document.getElementById("intensity-note"),
  expertRankGroup: document.getElementById("expert-rank-group"),
  expertTargetGroup: document.getElementById("expert-target-group"),
  btnStartTrain: document.getElementById("btn-start-train"),
  trainStepper: document.getElementById("train-stepper"),
  liveStatusBox: document.getElementById("live-status-box"),
  latencyBadge: document.getElementById("latency-badge"),
  sparkWrap: document.getElementById("spark-wrap"),
  sparkLoss: document.getElementById("spark-loss"),
  lossSparkline: document.getElementById("loss-sparkline"),
  btnTryChat: document.getElementById("btn-try-chat"),

  // Chat
  alphaSlider: document.getElementById("alpha-slider"),
  alphaLabel: document.getElementById("alpha-label"),
  mlxState: document.getElementById("mlx-state"),
  btnClearChat: document.getElementById("btn-clear-chat"),
  btnUnload: document.getElementById("btn-unload"),
  chatRunSelect: document.getElementById("chat-run-select"),
  rankKSlider: document.getElementById("rank-k-slider"),
  rankKLabel: document.getElementById("rank-k-label"),
  mixRunSelect: document.getElementById("mix-run-select"),
  mixWeightWrap: document.getElementById("mix-weight-wrap"),
  mixWeightSlider: document.getElementById("mix-weight-slider"),
  mixWeightLabel: document.getElementById("mix-weight-label"),
  chatChips: document.getElementById("chat-chips"),
  chatLog: document.getElementById("chat-log"),
  topTokensStrip: document.getElementById("top-tokens-strip"),
  topTokensList: document.getElementById("top-tokens-list"),
  chatInput: document.getElementById("chat-input"),
  btnSend: document.getElementById("btn-send"),
  btnCompare: document.getElementById("btn-compare"),

  // Labo
  laboTabs: document.getElementById("labo-tabs"),
  runSelect: document.getElementById("run-select"),
  exportZipLink: document.getElementById("export-zip-link"),
  coulissesLink: document.getElementById("coulisses-link"),
  healthPill: document.getElementById("health-pill"),
  healthSummary: document.getElementById("health-summary"),
  lblLoss: document.getElementById("lbl-loss"),
  replayLossRange: document.getElementById("replay-loss-range"),
  replayLossSparkline: document.getElementById("replay-loss-sparkline"),
  logitsSwitcher: document.getElementById("logits-switcher"),
  logitsBox: document.getElementById("logits-box"),
  forgettingLabel: document.getElementById("forgetting-label"),
  forgettingGrid: document.getElementById("forgetting-grid"),
  probeDetail: document.getElementById("probe-detail"),

  // Labo -> 3D & SVD
  lensBar: document.getElementById("lens-bar"),
  svdPanel: document.getElementById("svd-panel"),
  svdEffRank: document.getElementById("svd-eff-rank"),
  svdTop1: document.getElementById("svd-top1"),
  svdSplit: document.getElementById("svd-split"),
  svdTopList: document.getElementById("svd-top-list"),
  diffPanel: document.getElementById("diff-panel"),
  diffModeBar: document.getElementById("diff-mode-bar"),
  diffRunA: document.getElementById("diff-run-a"),
  diffRunB: document.getElementById("diff-run-b"),
  diffCosine: document.getElementById("diff-cosine"),
  diffMax: document.getElementById("diff-max"),
  diffTopList: document.getElementById("diff-top-list"),
  microBadge: document.getElementById("micro-badge"),
  microEmpty: document.getElementById("micro-empty"),
  microBody: document.getElementById("micro-body"),
  microTitle: document.getElementById("micro-title"),
  microStats: document.getElementById("micro-stats"),
  microSigmaBars: document.getElementById("micro-sigma-bars"),
  microALabel: document.getElementById("micro-a-label"),
  microAMax: document.getElementById("micro-a-max"),
  canvasMatA: document.getElementById("canvas-mat-a"),
  microBLabel: document.getElementById("micro-b-label"),
  microBMax: document.getElementById("micro-b-max"),
  canvasMatB: document.getElementById("canvas-mat-b"),

  // Labo -> Avant / Après
  baCount: document.getElementById("ba-count"),
  btnBaToggleAll: document.getElementById("btn-ba-toggle-all"),
  baEmpty: document.getElementById("ba-empty"),
  baSection: document.getElementById("ba-section"),
  baList: document.getElementById("ba-list"),
};

// ---------------------------------------------------------------------------
// Helpers & Plain-French Formatters
// ---------------------------------------------------------------------------
function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function latestAt(list, step) {
  if (!Array.isArray(list) || !list.length) return null;
  let best = list[0];
  for (const item of list) {
    if ((item.step ?? 0) <= step) best = item;
  }
  return best;
}

function formatIntensity(dw) {
  const n = Number(dw || 0);
  if (n === 0) return "0.00";
  if (Math.abs(n) < 0.01) return n.toFixed(4);
  return n.toFixed(2);
}

function formatLR(lr) {
  const n = Number(lr);
  if (!Number.isFinite(n) || n <= 0) return String(lr ?? "");
  const exp = n.toExponential();
  return exp.replace(/\.0+e/, "e").replace(/(\.\d*?[1-9])0+e/, "$1e").replace("e+", "e");
}

function formatWhisper(info, focused = false) {
  const family = info.isAttn ? "Attention" : "MLP";
  if (info.diffNorm !== undefined) {
    const cos = Number.isFinite(info.cosine) ? info.cosine.toFixed(2) : "—";
    return `Couche ${info.layer} · ${info.module} · écart ${formatIntensity(info.diffNorm)} · cos ${cos} · clic : microscope`;
  }
  if (info.top1Energy !== undefined) {
    const pct = Math.round((info.top1Energy || 0) * 100);
    const rEff = Number.isFinite(info.effRank) ? info.effRank.toFixed(1) : "—";
    return `Couche ${info.layer} · ${info.module} · σ₁ ${pct}% · rang eff. ${rEff} · clic : microscope`;
  }
  const intensity = formatIntensity(info.currentDw);
  const action = focused ? "vue rapprochée" : "clic : microscope · double-clic : plonger";
  return `Couche ${info.layer} · ${family} (${info.module}) · intensité ${intensity} · ${action}`;
}

function formatSignedNum(val) {
  const rounded = Math.round(val * 10) / 10;
  if (Math.abs(rounded) < 0.05) return "0.0";
  return rounded < 0 ? `−${Math.abs(rounded).toFixed(1)}` : rounded.toFixed(1);
}

function describeAlpha(val) {
  const num = formatSignedNum(val);
  if (val <= -0.15) return { text: `α = ${num} · Inversé`, mood: "mood-invert" };
  if (Math.abs(val) < 0.05) return { text: `α = ${num} · Base`, mood: "mood-base" };
  if (val < 0.65) return { text: `α = ${num} · Subtil`, mood: "" };
  if (val <= 1.25) return { text: `α = ${num} · Normal`, mood: "" };
  if (val < 1.85) return { text: `α = ${num} · Accent`, mood: "" };
  return { text: `α = ${num} · Dérive`, mood: "mood-drift" };
}

const PERSONA_LABELS = {
  mission_engineer: "Ingénieur",
  engineer: "Ingénieur",
  lab_inversion: "Labo Inversion",
  inversion: "Labo Inversion",
  pirate: "Pirate",
  poete: "Poète",
  poet: "Poète",
  chef: "Chef",
  coach: "Coach",
  philosophe: "Philosophe",
  scientifique: "Scientifique",
  historien: "Historien",
  detective: "Détective",
  sarcasme: "Sarcastique",
};

const INTENSITY_LABELS = {
  doux: "Doux",
  equilibre: "Équilibré",
  fort: "Fort",
};

function formatRunNameFallback(runName) {
  if (!runName) return "";
  if (runName === "etape1") return "Étape 1 · Démo";
  if (runName === "mission_engineer") return "Ingénieur · Fort (graine 42)";
  if (runName === "lab_inversion_runA_lr2e4_s90_r8") return "Inversion · Run A (90 pas · 2e-4)";
  if (runName === "lab_inversion_doux_1234") return "Inversion · essai raté (sens direct non appris)";
  const v3Seed = runName.match(/^mission_engineer_doux_v3_seed(\d+)$/);
  if (v3Seed) return `Ingénieur · Doux · graine ${v3Seed[1]}`;
  const v2Seed = runName.match(/^mission_engineer_doux_seed(\d+)$/);
  if (v2Seed) return `Ingénieur · Doux · graine ${v2Seed[1]} (100 s.)`;

  const clean = runName.replace(/^live_/, "");
  const timeMatch = clean.match(/_(\d{4})$/);
  const timeTag = timeMatch ? `${timeMatch[1].slice(0, 2)}h${timeMatch[1].slice(2)}` : "";
  const stem = timeMatch ? clean.slice(0, -5) : clean;

  let intensity = "";
  let base = stem;
  for (const key of Object.keys(INTENSITY_LABELS)) {
    if (base.endsWith(`_${key}`)) {
      intensity = INTENSITY_LABELS[key];
      base = base.slice(0, -(key.length + 1));
      break;
    }
  }
  const isLocalRun = base.endsWith("_local");
  if (isLocalRun) base = base.slice(0, -6);
  const normBase = base.replaceAll("-", "_");

  const persona = PERSONA_LABELS[normBase] || PERSONA_LABELS[base];
  if (persona) {
    const parts = [persona];
    if (isLocalRun) parts.push("Local");
    if (intensity) parts.push(intensity);
    if (timeTag) parts.push(timeTag);
    return parts.join(" · ");
  }

  const prettyBase = base
    .split("_")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
  const parts = [prettyBase || runName];
  if (intensity) parts.push(intensity);
  if (timeTag) parts.push(timeTag);
  return parts.join(" · ");
}

function formatRunLabel(runName) {
  const info = runInfoMap[runName];
  const baseLabel = formatRunNameFallback(runName);
  if (!info) return baseLabel;

  let label = baseLabel;
  // If fallback returned a raw unknown name, prefer short persona_name from run_info
  if (label === runName && info.persona_name && info.persona_name !== runName) {
    label = info.persona_name.split(",")[0].trim();
  }

  if (
    typeof info.forgetting_passed === "number" &&
    typeof info.forgetting_total === "number" &&
    info.forgetting_total > 0
  ) {
    label += ` (${info.forgetting_passed}/${info.forgetting_total})`;
  }
  return label;
}

function formatPhaseFr(phase) {
  switch (phase) {
    case "building":
      return "Préparation";
    case "starting":
    case "pushing":
    case "uploading":
      return "Envoi Kaggle";
    case "queued":
      return "File GPU";
    case "streaming":
    case "running":
    case "training":
      return "En direct";
    case "downloading":
    case "converting":
      return "Téléchargement";
    case "completed":
      return "Prêt";
    case "error":
      return "Erreur";
    default:
      return phase || "Prêt";
  }
}

function slugifyId(text) {
  return String(text || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 40);
}

function inferActiveDatasetId() {
  const metaDs = bundle?.run_meta?.dataset_id || bundle?.meta?.dataset_id;
  if (metaDs && datasetsCache.some((d) => d.id === metaDs)) return metaDs;

  if (currentRun) {
    const clean = currentRun.replace(/^live_/, "");
    // Sort by longest id first so mission_engineer matches before shorter substrings
    const sorted = [...datasetsCache].sort((a, b) => b.id.length - a.id.length);
    for (const ds of sorted) {
      if (clean === ds.id || clean.startsWith(`${ds.id}_`)) return ds.id;
    }
    if (clean.includes("inversion")) return "lab_inversion";
    if (clean.includes("engineer")) return "mission_engineer";
  }

  if (el.trainDataset.value) return el.trainDataset.value;
  return datasetsCache[0]?.id || "mission_engineer";
}

function hideNavHint() {
  el.navHint.classList.add("hidden");
}

// ---------------------------------------------------------------------------
// 1. 3D Scene Integration (./scene3d.js)
// ---------------------------------------------------------------------------
const sceneCtrl = createLoRAScene(el.canvasWrap, {
  onHover(info) {
    if (info) {
      isHoveringNode = true;
      clearTimeout(focusWhisperTimer);
      el.hoverPill.textContent = formatWhisper(info, false);
      el.hoverPill.classList.add("show");
    } else {
      isHoveringNode = false;
      if (!focusWhisperTimer) {
        el.hoverPill.classList.remove("show");
      }
    }
  },
  onLayerChange(layerFloat) {
    if (draggingLayerRail || !Number.isFinite(layerFloat)) return;
    el.layerSlider.value = layerFloat.toFixed(1);
    el.layerBadge.textContent = `L${Math.round(layerFloat)}`;
  },
  onCameraInteract() {
    hideNavHint();
  },
  onFocusNode(info) {
    hideNavHint();
    if (!info) return;
    clearTimeout(focusWhisperTimer);
    el.hoverPill.textContent = formatWhisper(info, true);
    el.hoverPill.classList.add("show");
    focusWhisperTimer = setTimeout(() => {
      focusWhisperTimer = null;
      if (!isHoveringNode) el.hoverPill.classList.remove("show");
    }, 3200);
  },
  onClickNode(info) {
    hideNavHint();
    if (!info) return;
    inspectConeInMicroscope(info.layer, info.module, true);
  },
});

window.addEventListener("beforeunload", () => {
  try {
    sceneCtrl.dispose();
  } catch (_) {}
});

function applyCamPreset(nextIdx, instant = false) {
  const targetIdx = ((nextIdx % CAM_NAMES.length) + CAM_NAMES.length) % CAM_NAMES.length;
  const res = sceneCtrl.setCameraPreset(targetIdx, instant);
  camPreset = typeof res?.idx === "number" ? res.idx : targetIdx;
  const name = res?.name || CAM_NAMES[camPreset] || "Cône";
  el.btnCam.textContent = `Vue : ${name}`;
}

// Vertical layer rail
el.layerSlider.addEventListener("input", (e) => {
  draggingLayerRail = true;
  hideNavHint();
  const targetLayer = Number(e.target.value);
  el.layerBadge.textContent = `L${Math.round(targetLayer)}`;
  sceneCtrl.setLayerTarget(targetLayer);
});
el.layerSlider.addEventListener("change", () => {
  draggingLayerRail = false;
});
el.layerSlider.addEventListener("pointerup", () => {
  draggingLayerRail = false;
});

// ---------------------------------------------------------------------------
// 2. Cinema Mode
// ---------------------------------------------------------------------------
function revealCinemaRestoreBriefly() {
  if (!cinemaMode) return;
  document.body.classList.add("cinema-hint");
  clearTimeout(cinemaHintTimer);
  cinemaHintTimer = setTimeout(() => {
    document.body.classList.remove("cinema-hint");
  }, 2200);
}

function setCinemaMode(enabled) {
  cinemaMode = Boolean(enabled);
  document.body.classList.toggle("cinema", cinemaMode);
  el.btnCinema.classList.toggle("active", cinemaMode);
  if (cinemaMode) {
    closeDrawer();
    revealCinemaRestoreBriefly();
  } else {
    clearTimeout(cinemaHintTimer);
    document.body.classList.remove("cinema-hint");
  }
}

el.btnCinema.addEventListener("click", () => setCinemaMode(!cinemaMode));
el.cinemaRestore.addEventListener("click", () => setCinemaMode(false));

window.addEventListener("pointermove", () => {
  if (cinemaMode) revealCinemaRestoreBriefly();
}, { passive: true });

window.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "h") {
    e.preventDefault();
    setCinemaMode(!cinemaMode);
  } else if (k === "1") {
    e.preventDefault();
    toggleDrawer("train");
  } else if (k === "2") {
    e.preventDefault();
    toggleDrawer("chat");
  } else if (k === "3") {
    e.preventDefault();
    toggleDrawer("labo");
  } else if (e.key === "Escape") {
    if (cinemaMode) {
      setCinemaMode(false);
    } else if (openTab) {
      closeDrawer();
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Timeline & Playback
// ---------------------------------------------------------------------------
function stopPlayback() {
  playing = false;
  clearTimeout(playTimer);
  playTimer = null;
  el.btnPlay.textContent = "▶";
}

function schedulePlayTick() {
  clearTimeout(playTimer);
  if (!playing) return;
  const delay = baMode ? 850 : 140;
  playTimer = setTimeout(() => {
    if (!playing) return;
    if (!document.hidden && bundle?.steps?.length > 1) {
      const maxIdx = baMode ? Math.min(5, bundle.steps.length - 1) : bundle.steps.length - 1;
      const next = stepIndex >= maxIdx ? 0 : stepIndex + 1;
      goToStep(next);
    }
    schedulePlayTick();
  }, delay);
}

function startPlayback() {
  if (!bundle?.steps?.length || bundle.steps.length < 2) return;
  playing = true;
  el.btnPlay.textContent = "❚❚";
  schedulePlayTick();
}

function goToStep(idx) {
  if (!bundle?.steps?.length) return;
  stepIndex = Math.max(0, Math.min(idx, bundle.steps.length - 1));
  const st = bundle.steps[stepIndex];
  el.stepSlider.value = String(stepIndex);

  const totalSteps = bundle.meta?.num_steps || bundle.preset?.num_steps || Math.max(1, bundle.steps.length - 1);
  el.lblStep.textContent = `${st.step}/${totalSteps}`;
  if (typeof st.loss === "number") {
    el.lblLoss.textContent = st.skipped ? `${st.loss.toFixed(3)} (sauté fp16)` : st.loss.toFixed(3);
  } else {
    el.lblLoss.textContent = "init";
  }

  sceneCtrl.setStep(stepIndex);
  renderReplaySparkline(bundle.steps, stepIndex);
  renderDetailsForStep(st.step);
}

el.stepSlider.addEventListener("input", (e) => {
  stopPlayback();
  goToStep(Number(e.target.value));
});

el.btnPlay.addEventListener("click", () => {
  if (playing) {
    stopPlayback();
  } else {
    const maxIdx = baMode ? Math.min(5, (bundle?.steps?.length || 1) - 1) : (bundle?.steps?.length || 1) - 1;
    if (stepIndex >= maxIdx) goToStep(0);
    startPlayback();
  }
});

el.btnBa.addEventListener("click", () => {
  baMode = !baMode;
  el.btnBa.classList.toggle("active", baMode);
  sceneCtrl.setBAMode(baMode);
  if (baMode) {
    if (activeLens !== "norm") setLens("norm");
    goToStep(0);
    startPlayback();
  } else {
    goToStep(stepIndex);
  }
});

el.btnCam.addEventListener("click", () => applyCamPreset(camPreset + 1, false));

// ---------------------------------------------------------------------------
// 4. Slide-over Drawer & Labo Internal Subtabs
// ---------------------------------------------------------------------------
const DRAWER_TITLES = {
  train: "Entraîner",
  chat: "Chat local",
  labo: "Labo",
};

function closeDrawer() {
  el.drawer.classList.remove("open");
  openTab = null;
  document.querySelectorAll(".nav-actions button, .drawer-nav-btn").forEach((b) => b.classList.remove("active"));
}

function openDrawer(tab) {
  if (cinemaMode) setCinemaMode(false);
  openTab = tab;
  el.drawerTitle.textContent = DRAWER_TITLES[tab] || tab;
  document.querySelectorAll(".panel-view").forEach((v) => v.classList.remove("active"));
  document.getElementById(`view-${tab}`)?.classList.add("active");
  document.querySelectorAll(".nav-actions button").forEach((b) => b.classList.remove("active"));
  document.getElementById(`nav-${tab}`)?.classList.add("active");
  document.querySelectorAll(".drawer-nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.drawer === tab);
  });
  el.drawer.classList.add("open");
}

function toggleDrawer(tab) {
  if (openTab === tab && el.drawer.classList.contains("open")) {
    closeDrawer();
  } else {
    openDrawer(tab);
  }
}

function setLaboSubtab(subtab) {
  activeLaboSubtab = subtab;
  el.laboTabs.querySelectorAll(".subtab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.subtab === subtab);
  });
  document.querySelectorAll("#view-labo .subtab-view").forEach((v) => v.classList.remove("active"));
  document.getElementById(`labo-${subtab}`)?.classList.add("active");
}

// Empêche le canvas WebGL de capter les interactions sur les boutons du haut
el.navActions.addEventListener("pointerdown", (e) => e.stopPropagation());
el.navTrain.addEventListener("click", (e) => { e.stopPropagation(); toggleDrawer("train"); });
el.navChat.addEventListener("click", (e) => { e.stopPropagation(); toggleDrawer("chat"); });
el.navLabo.addEventListener("click", (e) => { e.stopPropagation(); toggleDrawer("labo"); });
el.drawerClose.addEventListener("click", (e) => { e.stopPropagation(); closeDrawer(); });
el.drawerNav.addEventListener("click", (e) => {
  const btn = e.target.closest(".drawer-nav-btn");
  if (!btn) return;
  e.stopPropagation();
  openDrawer(btn.dataset.drawer);
});
el.btnExitSplit.addEventListener("click", (e) => {
  e.stopPropagation();
  setLens("norm");
});

el.laboTabs.addEventListener("click", (e) => {
  const btn = e.target.closest(".subtab-btn");
  if (!btn) return;
  setLaboSubtab(btn.dataset.subtab);
});

// ---------------------------------------------------------------------------
// 5. Labo -> Bilan (Health Radar, Replay Loss Sparkline, All Logits, Forgetting)
// ---------------------------------------------------------------------------
function renderHealthRadar(diag) {
  if (!diag) {
    el.healthPill.className = "status-pill status-unknown";
    el.healthPill.textContent = "—";
    el.healthSummary.textContent = "Diagnostic indisponible pour ce run.";
    return;
  }
  const status = diag.status || "unknown";
  el.healthPill.className = `status-pill status-${status}`;
  el.healthPill.textContent = diag.label || status;
  el.healthSummary.textContent = diag.summary || "";
}

function renderReplaySparkline(steps, activeIdx) {
  const valid = [];
  (steps || []).forEach((s, idx) => {
    if (typeof s.loss === "number" && Number.isFinite(s.loss)) {
      valid.push({ idx, step: s.step, loss: s.loss });
    }
  });
  if (!valid.length) {
    el.replayLossRange.textContent = "—";
    el.replayLossSparkline.innerHTML = "";
    return;
  }

  const first = valid[0].loss;
  const last = valid[valid.length - 1].loss;
  el.replayLossRange.textContent =
    valid.length > 1 ? `${first.toFixed(2)} → ${last.toFixed(2)}` : last.toFixed(2);

  if (valid.length < 2) {
    el.replayLossSparkline.innerHTML = `<circle cx="120" cy="23" r="3" fill="#e8c7bc" />`;
    return;
  }

  const w = 240;
  const h = 46;
  const padX = 4;
  const padY = 6;
  let minL = Infinity;
  let maxL = -Infinity;
  for (const p of valid) {
    if (p.loss < minL) minL = p.loss;
    if (p.loss > maxL) maxL = p.loss;
  }
  const span = Math.max(0.05, maxL - minL);

  const coords = valid.map((p, i) => {
    const x = padX + (i / (valid.length - 1)) * (w - padX * 2);
    const norm = (p.loss - minL) / span;
    const y = padY + (1 - norm) * (h - padY * 2);
    return { x, y, idx: p.idx };
  });

  const linePts = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const lastC = coords[coords.length - 1];
  const areaPts = `${coords[0].x.toFixed(1)},${h} ${linePts} ${lastC.x.toFixed(1)},${h}`;

  // Closest point to activeIdx
  let marker = coords[coords.length - 1];
  for (const c of coords) {
    if (c.idx <= activeIdx) marker = c;
  }

  el.replayLossSparkline.innerHTML = `
    <defs>
      <linearGradient id="replaySparkGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#e8c7bc" stop-opacity="0.26" />
        <stop offset="100%" stop-color="#e8c7bc" stop-opacity="0.0" />
      </linearGradient>
    </defs>
    <polygon points="${areaPts}" fill="url(#replaySparkGrad)" />
    <polyline points="${linePts}" fill="none" stroke="#e8c7bc" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
    <line x1="${marker.x.toFixed(1)}" y1="2" x2="${marker.x.toFixed(1)}" y2="${h}" stroke="rgba(232,199,188,0.3)" stroke-width="1" stroke-dasharray="2,2" />
    <circle cx="${marker.x.toFixed(1)}" cy="${marker.y.toFixed(1)}" r="3.2" fill="#fff6f2" stroke="#e8c7bc" stroke-width="1.2" />
  `;
}

function renderSelectedProbeDetail(items) {
  if (!selectedProbeId || !Array.isArray(items)) {
    el.probeDetail.classList.add("hidden");
    el.probeDetail.innerHTML = "";
    return;
  }
  const found = items.find((it) => it.id === selectedProbeId);
  if (!found) {
    el.probeDetail.classList.add("hidden");
    el.probeDetail.innerHTML = "";
    return;
  }
  el.probeDetail.classList.remove("hidden");
  el.probeDetail.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
      <span class="probe-detail-q">${esc(found.question || found.q || found.id)}</span>
      <span class="probe-detail-status ${found.ok ? "ok" : "bad"}">${found.ok ? "Préservé" : "Oublié"}</span>
    </div>
    <div class="probe-detail-a">${esc(found.answer || found.a || "—")}</div>
  `;
}

function renderDetailsForStep(step) {
  // Top-5 first-token prediction bars (ALL probes with compact pill switcher)
  const lSnap = latestAt(bundle?.logits, step);
  const probes = lSnap?.probes || [];
  if (!lSnap || !probes.length) {
    el.logitsSwitcher.classList.add("hidden");
    el.logitsSwitcher.innerHTML = "";
    el.logitsBox.textContent = "Aucune sonde dans ce run.";
  } else {
    if (selectedLogitProbeIdx >= probes.length) selectedLogitProbeIdx = 0;

    if (probes.length > 1) {
      el.logitsSwitcher.classList.remove("hidden");
      el.logitsSwitcher.innerHTML = probes
        .map(
          (pr, idx) =>
            `<button type="button" class="pill-sw-btn${idx === selectedLogitProbeIdx ? " active" : ""}" data-probe-idx="${idx}" title="${esc(pr.question || `Sonde ${idx + 1}`)}">${idx + 1}</button>`
        )
        .join("");
    } else {
      el.logitsSwitcher.classList.add("hidden");
      el.logitsSwitcher.innerHTML = "";
    }

    const activeProbe = probes[selectedLogitProbeIdx] || probes[0];
    const qText = (activeProbe.question || "").slice(0, 86);
    const ellipsis = (activeProbe.question || "").length > 86 ? "…" : "";
    el.logitsBox.innerHTML =
      `<div style="margin-bottom:5px;font-size:10px;color:var(--muted);">Pas ${lSnap.step} · ${esc(qText)}${ellipsis}</div>` +
      (activeProbe.top_tokens || [])
        .slice(0, 5)
        .map((t) => {
          const pct = Math.round((t.prob || 0) * 100);
          const tok = String(t.token ?? "").replace(/\n/g, "↵") || "∅";
          return `<div class="bar-row">
            <span class="bar-tok">${esc(tok)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, pct)}%"></div></div>
            <span style="text-align:right;color:var(--muted)">${pct}%</span>
          </div>`;
        })
        .join("");
  }

  // Interactive forgetting probes (compact 10-col grid when > 24 probes)
  const fSnap = latestAt(bundle?.forgetting, step);
  if (!fSnap) {
    el.forgettingLabel.textContent = "Voyants d’oubli";
    el.forgettingGrid.classList.remove("compact");
    el.forgettingGrid.innerHTML = "";
    el.probeDetail.classList.add("hidden");
  } else {
    const items = fSnap.items || fSnap.results || [];
    const isCompact = items.length > 24;
    el.forgettingGrid.classList.toggle("compact", isCompact);

    const prec = fSnap.precision || (bundle?.meta?.backend === "local_mlx" ? "mlx4" : "fp16");
    if (typeof fSnap.passed_150 === "number" && typeof fSnap.total_150 === "number") {
      const b150 = fSnap.base_passed_150 ?? fSnap.base_passed ?? "?";
      el.forgettingLabel.textContent =
        `Voyants d’oubli · ${fSnap.passed_150}/${fSnap.total_150} · base 150 : ${b150} · ${prec}`;
    } else if ((fSnap.total || items.length) >= 100) {
      const bVal = fSnap.base_passed ?? "?";
      el.forgettingLabel.textContent =
        `Voyants d’oubli · ${fSnap.passed}/${fSnap.total} · base : ${bVal} · ${prec}`;
    } else {
      let lbl = `Voyants d’oubli · ancienne mesure, ${fSnap.total} questions (${fSnap.passed}/${fSnap.total})`;
      const fv3 = bundle?.forgetting_v3;
      const fv2 = bundle?.forgetting_v2;
      if (fv3 && typeof fv3.passed_150 === "number") {
        lbl += ` · v3 : ${fv3.passed_150}/${fv3.total_150} (base ${fv3.base_passed_150} · ${fv3.precision})`;
      } else if (fv2 && typeof fv2.passed === "number") {
        lbl += ` · v2 : ${fv2.passed}/${fv2.total} (base ${fv2.base_passed} · ${fv2.precision})`;
      }
      el.forgettingLabel.textContent = lbl;
    }

    el.forgettingGrid.innerHTML = items
      .map((it) => {
        const qTxt = it.question || it.q || it.id;
        const aTxt = it.answer || it.a || "";
        const isSelected = it.id === selectedProbeId;
        const cls = [
          "probe-pill",
          isSelected ? "selected" : "",
          !it.ok ? "is-bad" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const tip = isCompact ? `${qTxt} → ${aTxt}` : qTxt;
        return `<button type="button" class="${cls}" data-probe-id="${esc(it.id)}" title="${esc(tip)}">
          <span class="lamp ${it.ok ? "ok" : "bad"}"></span>
          <span class="probe-pill-text">${esc(it.id)} · ${esc(String(aTxt).slice(0, 18))}</span>
        </button>`;
      })
      .join("");
    renderSelectedProbeDetail(items);
  }
}

el.logitsSwitcher.addEventListener("click", (e) => {
  const btn = e.target.closest(".pill-sw-btn");
  if (!btn) return;
  selectedLogitProbeIdx = Number(btn.dataset.probeIdx) || 0;
  const curStep = bundle?.steps?.[stepIndex]?.step ?? 0;
  renderDetailsForStep(curStep);
});

el.forgettingGrid.addEventListener("click", (e) => {
  const pill = e.target.closest(".probe-pill");
  if (!pill) return;
  const id = pill.dataset.probeId;
  selectedProbeId = selectedProbeId === id ? null : id;
  const curStep = bundle?.steps?.[stepIndex]?.step ?? 0;
  renderDetailsForStep(curStep);
});

// ---------------------------------------------------------------------------
// 6. Labo -> Avant / Après (ALL 12 unseen questions, expandable)
// ---------------------------------------------------------------------------
function renderBeforeAfter() {
  const pairs = bundle?.comparison?.before_after;
  baAllExpanded = false;
  if (!Array.isArray(pairs) || !pairs.length) {
    el.baCount.textContent = "Avant / Après";
    el.btnBaToggleAll.classList.add("hidden");
    el.baEmpty.classList.remove("hidden");
    el.baSection.classList.add("hidden");
    el.baList.innerHTML = "";
    return;
  }
  el.baCount.textContent = `Avant / Après · ${pairs.length} questions inédites`;
  el.btnBaToggleAll.textContent = "Tout déplier";
  el.btnBaToggleAll.classList.remove("hidden");
  el.baEmpty.classList.add("hidden");
  el.baSection.classList.remove("hidden");
  el.baList.innerHTML = pairs
    .map(
      (p, i) => `
      <div class="ba-item${i === 0 ? " open" : ""}">
        <button type="button" class="ba-toggle">
          <span>${i + 1}. ${esc(p.question)}</span>
          <span class="ba-chevron">▸</span>
        </button>
        <div class="ba-body">
          <div class="ba-line"><b>Avant :</b> ${esc(p.before)}</div>
          <div class="ba-line"><b>Après :</b> ${esc(p.after)}</div>
        </div>
      </div>`
    )
    .join("");
}

el.baList.addEventListener("click", (e) => {
  const btn = e.target.closest(".ba-toggle");
  if (!btn) return;
  btn.closest(".ba-item")?.classList.toggle("open");
});

el.btnBaToggleAll.addEventListener("click", () => {
  baAllExpanded = !baAllExpanded;
  el.baList.querySelectorAll(".ba-item").forEach((item) => {
    item.classList.toggle("open", baAllExpanded);
  });
  el.btnBaToggleAll.textContent = baAllExpanded ? "Tout replier" : "Tout déplier";
});

// ---------------------------------------------------------------------------
// 7. Labo -> 3D & SVD (Lenses, SVD Spectrum, Diff 3D, Microscope A/B Canvas)
// ---------------------------------------------------------------------------
function drawSignedHeatmap(canvas, grid, absMax) {
  if (!canvas || !Array.isArray(grid) || !grid.length) return;
  const rows = grid.length;
  const cols = grid[0]?.length || 64;
  const scale = Math.max(Number(absMax) || 0, 1e-6);

  const cellW = 4;
  const cellH = rows <= 4 ? 10 : rows <= 8 ? 6 : 4;
  canvas.width = cols * cellW;
  canvas.height = rows * cellH;
  canvas.style.height = `${Math.min(72, Math.max(40, rows * cellH))}px`;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = "#090b12";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < rows; r++) {
    const row = grid[r];
    if (!Array.isArray(row)) continue;
    const y = r * cellH;
    const drawH = rows > 1 ? Math.max(1, cellH - 1) : cellH;
    for (let c = 0; c < cols; c++) {
      const raw = Number(row[c]) || 0;
      const signed = Math.max(-1, Math.min(1, raw / scale));
      const t = Math.pow(Math.abs(signed), 0.72);
      let R, G, B;
      if (signed < 0) {
        // Obsidian (#0a0c14) -> cool slate-blue (#6098e8)
        R = Math.round(10 + t * (96 - 10));
        G = Math.round(12 + t * (152 - 12));
        B = Math.round(20 + t * (232 - 20));
      } else {
        // Obsidian (#0a0c14) -> warm rose-champagne (#f0bda9 -> #ffe0d2)
        const hi = Math.max(0, (t - 0.72) / 0.28);
        R = Math.round(10 + t * (240 - 10) + hi * 15);
        G = Math.round(12 + t * (189 - 12) + hi * 35);
        B = Math.round(20 + t * (169 - 20) + hi * 41);
      }
      ctx.fillStyle = `rgb(${R},${G},${B})`;
      ctx.fillRect(c * cellW, y, cellW, drawH);
    }
  }
}

async function inspectConeInMicroscope(layer, moduleName, openLaboDrawer = false) {
  activeMicroscope = { layer: Number(layer), module: String(moduleName) };
  if (openLaboDrawer) {
    openDrawer("labo");
    setLaboSubtab("svd");
  }

  if (!currentRun || !bundle?.has_adapter) {
    el.microBadge.textContent = "sans adaptateur";
    el.microBody.classList.add("hidden");
    el.microEmpty.classList.remove("hidden");
    el.microEmpty.textContent = "Ce run ne possède pas de fichier safetensors d’adaptateur local à inspecter.";
    return;
  }

  el.microBadge.textContent = `L${layer} · chargement…`;
  try {
    const url = `/api/adapter/module?run=${encodeURIComponent(currentRun)}&layer=${encodeURIComponent(layer)}&module=${encodeURIComponent(moduleName)}`;
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);

    const family = data.block === "self_attn" ? "Attention" : "MLP";
    const svals = data.singular_values || [];
    const maxS = Math.max(1e-6, ...svals);
    const top1Pct = Math.round((data.top1_energy || 0) * 100);

    el.microBadge.textContent = `${family} · ‖ΔW‖ ${Number(data.frob_norm || 0).toFixed(2)}`;
    el.microTitle.textContent = `L${data.layer} · ${data.module}`;
    el.microStats.textContent = `rang eff. ${Number(data.eff_rank || 0).toFixed(1)}/${data.rank} · σ₁ ${top1Pct}%`;

    el.microSigmaBars.style.gridTemplateColumns = `repeat(${Math.max(1, svals.length)}, 1fr)`;
    el.microSigmaBars.innerHTML = svals
      .map((sv, idx) => {
        const pct = Math.max(4, Math.round((sv / maxS) * 100));
        return `<div class="sigma-col" title="σ${idx + 1} = ${sv.toFixed(4)}">
          <div class="sigma-bar-wrap"><div class="sigma-bar" style="height:${pct}%"></div></div>
          <span class="sigma-lbl">σ${idx + 1}</span>
        </div>`;
      })
      .join("");

    const shA = Array.isArray(data.shape_a) ? `${data.shape_a[0]}×${data.shape_a[1]}` : "";
    const shB = Array.isArray(data.shape_b) ? `${data.shape_b[1]}×${data.shape_b[0]}` : "";
    el.microALabel.textContent = `Matrice A (${shA})`;
    el.microAMax.textContent = `±${Number(data.a_abs_max || 0).toFixed(3)}`;
    el.microBLabel.textContent = `Matrice Bᵀ (${shB})`;
    el.microBMax.textContent = `±${Number(data.b_abs_max || 0).toFixed(3)}`;

    el.microEmpty.classList.add("hidden");
    el.microBody.classList.remove("hidden");

    drawSignedHeatmap(el.canvasMatA, data.a_grid, data.a_abs_max);
    drawSignedHeatmap(el.canvasMatB, data.b_grid, data.b_abs_max);
  } catch (err) {
    el.microBadge.textContent = "erreur";
    el.microBody.classList.add("hidden");
    el.microEmpty.classList.remove("hidden");
    el.microEmpty.textContent = `Impossible d’inspecter L${layer} · ${moduleName} : ${err.message}`;
  }
}

async function loadSVDLens() {
  if (!currentRun || !bundle?.has_adapter) {
    el.svdEffRank.textContent = "—";
    el.svdTop1.textContent = "—";
    el.svdSplit.textContent = "—";
    el.svdTopList.innerHTML = `<div class="micro-empty">Aucun adaptateur local pour ce run.</div>`;
    sceneCtrl.setSVDOverlay(null);
    return;
  }

  try {
    let data = svdCache[currentRun];
    if (!data) {
      el.svdTopList.innerHTML = `<div class="micro-empty">Calcul SVD exact…</div>`;
      const res = await fetch(`/api/adapter/svd?run=${encodeURIComponent(currentRun)}`, { cache: "no-store" });
      data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
      svdCache[currentRun] = data;
    }

    if (activeLens !== "svd") return;
    sceneCtrl.setSVDOverlay(data);

    el.svdEffRank.textContent = `${Number(data.mean_eff_rank || 0).toFixed(1)} / ${data.rank}`;
    el.svdTop1.textContent = `${Math.round((data.mean_top1_energy || 0) * 100)}%`;
    const normMlp = data.mlp_share_per_param_pct;
    const normAttn = data.attn_share_per_param_pct;
    if (typeof normMlp === "number" && typeof normAttn === "number") {
      el.svdSplit.textContent = `${Math.round(normMlp)}% / ${Math.round(normAttn)}%`;
      el.svdSplit.title = `brut (avantage les grandes matrices) : ${Math.round(data.mlp_share_pct || 0)}% / ${Math.round(data.attn_share_pct || 0)}%`;
      const lbl = el.svdSplit.previousElementSibling;
      if (lbl) lbl.textContent = "MLP / Attn (normalisée par taille)";
    } else {
      el.svdSplit.textContent = `${Math.round(data.mlp_share_pct || 0)}% / ${Math.round(data.attn_share_pct || 0)}%`;
    }

    // Sync rank-k max slider with adapter rank
    if (data.rank && Number(el.rankKSlider.max) !== Number(data.rank)) {
      syncRankKMax(data.rank);
    }

    const top5 = (data.top_concentrated || []).slice(0, 5);
    el.svdTopList.innerHTML = top5
      .map(
        (m) => `<button type="button" class="rank-row" data-layer="${m.layer}" data-module="${esc(m.module)}">
          <span class="rank-row-mod">L${m.layer} · ${esc(m.module)}</span>
          <span class="rank-row-metric">σ₁ ${Math.round((m.top1_energy || 0) * 100)}% · r=${Number(m.eff_rank || 0).toFixed(1)}</span>
        </button>`
      )
      .join("");
  } catch (err) {
    el.svdTopList.innerHTML = `<div class="micro-empty txt-err">${esc(err.message)}</div>`;
  }
}

function populateDiffRunSelectors() {
  const withAdapter = runsList.filter((r) => runInfoMap[r]?.has_adapter);
  if (el.diffRunA) {
    el.diffRunA.innerHTML = withAdapter.length
      ? withAdapter.map((r) => `<option value="${esc(r)}">${esc(formatRunLabel(r))}</option>`).join("")
      : `<option value="">—</option>`;
    if (currentRun && withAdapter.includes(currentRun)) {
      el.diffRunA.value = currentRun;
    }
  }

  const candidates = withAdapter.filter((r) => r !== currentRun);
  const prev = el.diffRunB.value;
  if (!candidates.length) {
    el.diffRunB.innerHTML = `<option value="">Aucun autre adaptateur</option>`;
    return "";
  }
  el.diffRunB.innerHTML = candidates
    .map((r) => `<option value="${esc(r)}">${esc(formatRunLabel(r))}</option>`)
    .join("");
  if (prev && candidates.includes(prev)) {
    el.diffRunB.value = prev;
  } else {
    // Préférer par défaut une paire à graines différentes (évite l'artéfact de la graine 42 partagée)
    const diffSeedPick =
      candidates.find((r) => /seed7|seed1234/.test(r) && !/seed7|seed1234/.test(currentRun)) ||
      candidates.find((r) => /seed1234/.test(r) && /seed7/.test(currentRun)) ||
      candidates.find((r) => /seed7/.test(r) && /seed1234/.test(currentRun)) ||
      candidates[0];
    el.diffRunB.value = diffSeedPick;
  }
  return el.diffRunB.value;
}

async function fetchRunBundleCached(runName) {
  if (runName === currentRun && bundle) {
    runBundleCache[runName] = bundle;
    return bundle;
  }
  if (runBundleCache[runName]) return runBundleCache[runName];
  const res = await fetch(`/api/run?name=${encodeURIComponent(runName)}`, { cache: "no-store" });
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  runBundleCache[runName] = data;
  return data;
}

function updateSplitHudLabels(runAName, bundleA, runBName, bundleB) {
  const lastA = bundleA?.steps?.[bundleA.steps.length - 1];
  const lastB = bundleB?.steps?.[bundleB.steps.length - 1];
  const dwA = lastA?.delta_w_norm?.total;
  const dwB = lastB?.delta_w_norm?.total;
  el.splitLabelA.textContent =
    `A · ${formatRunLabel(runAName)}` + (typeof dwA === "number" ? ` · ‖ΔW‖ ${dwA.toFixed(2)}` : "");
  el.splitLabelB.textContent =
    `B · ${formatRunLabel(runBName)}` + (typeof dwB === "number" ? ` · ‖ΔW‖ ${dwB.toFixed(2)}` : "");
}

async function loadDiffLens() {
  const runB = el.diffRunB.value || populateDiffRunSelectors();
  if (!currentRun || !runB || !bundle?.has_adapter) {
    el.diffCosine.textContent = "—";
    el.diffMax.textContent = "—";
    el.diffTopList.innerHTML = `<div class="micro-empty">Deux adaptateurs locaux sont nécessaires pour comparer en 3D.</div>`;
    sceneCtrl.setDiffOverlay(null);
    sceneCtrl.setSplitCompare(null);
    el.splitHud.classList.add("hidden");
    return;
  }

  const key = `${currentRun}::${runB}`;
  try {
    let data = diffCache[key];
    const [diffRes, bundleB] = await Promise.all([
      data
        ? Promise.resolve(data)
        : (async () => {
            el.diffTopList.innerHTML = `<div class="micro-empty">Calcul du diff exact…</div>`;
            const url = `/api/adapter/diff?run_a=${encodeURIComponent(currentRun)}&run_b=${encodeURIComponent(runB)}`;
            const res = await fetch(url, { cache: "no-store" });
            const json = await res.json();
            if (!res.ok || json.error) throw new Error(json.error || `HTTP ${res.status}`);
            diffCache[key] = json;
            return json;
          })(),
      fetchRunBundleCached(runB),
    ]);
    data = diffRes;

    if (activeLens !== "diff") return;

    if (diffViewMode === "split") {
      sceneCtrl.setDiffOverlay(null);
      sceneCtrl.setSplitCompare(bundleB);
      updateSplitHudLabels(currentRun, bundle, runB, bundleB);
      el.splitHud.classList.remove("hidden");
    } else {
      sceneCtrl.setSplitCompare(null);
      el.splitHud.classList.add("hidden");
      sceneCtrl.setDiffOverlay(data);
    }

    const cosVal = Number(data.mean_cosine || 0).toFixed(3).replace(".", ",");
    el.diffCosine.innerHTML = `${cosVal}<span class="kpi-sub">repère même tâche : 0,060 · hasard : 0</span>`;
    el.diffMax.textContent = Number(data.max_diff || 0).toFixed(2);

    const top5 = (data.top_divergent || []).slice(0, 5);
    el.diffTopList.innerHTML = top5
      .map(
        (m) => `<button type="button" class="rank-row" data-layer="${m.layer}" data-module="${esc(m.module)}">
          <span class="rank-row-mod">L${m.layer} · ${esc(m.module)}</span>
          <span class="rank-row-metric">Δ ${Number(m.diff_norm || 0).toFixed(2)} · cos ${Number(m.cosine || 0).toFixed(2)}</span>
        </button>`
      )
      .join("");
  } catch (err) {
    el.diffTopList.innerHTML = `<div class="micro-empty txt-err">${esc(err.message)}</div>`;
  }
}

function setLens(lens) {
  activeLens = lens;
  el.lensBar.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.lens === lens);
  });

  el.svdPanel.classList.toggle("hidden", lens !== "svd");
  el.diffPanel.classList.toggle("hidden", lens !== "diff");

  if (lens === "norm") {
    sceneCtrl.setSVDOverlay(null);
    sceneCtrl.setDiffOverlay(null);
    sceneCtrl.setSplitCompare(null);
    el.splitHud.classList.add("hidden");
  } else if (lens === "svd") {
    sceneCtrl.setSplitCompare(null);
    el.splitHud.classList.add("hidden");
    loadSVDLens();
  } else if (lens === "diff") {
    populateDiffRunSelectors();
    loadDiffLens();
  }
}

el.lensBar.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  setLens(btn.dataset.lens);
});

el.diffModeBar.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  diffViewMode = btn.dataset.diffmode || "split";
  el.diffModeBar.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.diffmode === diffViewMode);
  });
  if (activeLens === "diff") loadDiffLens();
});

el.diffRunA.addEventListener("change", async () => {
  const chosenA = el.diffRunA.value;
  if (chosenA && chosenA !== currentRun) {
    await loadRun(chosenA);
  }
});

el.diffRunB.addEventListener("change", () => {
  if (activeLens === "diff") loadDiffLens();
});

function handleRankRowClick(e) {
  const row = e.target.closest(".rank-row");
  if (!row) return;
  const layer = Number(row.dataset.layer);
  const mod = row.dataset.module;
  if (!Number.isFinite(layer) || !mod) return;
  el.layerBadge.textContent = `L${layer}`;
  el.layerSlider.value = String(layer);
  sceneCtrl.setLayerTarget(layer);
  inspectConeInMicroscope(layer, mod, false);
}

el.svdTopList.addEventListener("click", handleRankRowClick);
el.diffTopList.addEventListener("click", handleRankRowClick);

// ---------------------------------------------------------------------------
// 8. Runs Loading & Switching
// ---------------------------------------------------------------------------
function updateBrandAndLinks(data) {
  const persona = data?.meta?.persona_name;
  el.brandTitle.textContent = persona
    ? `LoRA · ${persona.split(",")[0]}`
    : "Qwen3 · 1.7B · LoRA";

  const nLayers = data?.model_ready?.num_layers || 28;
  el.layerSlider.max = String(Math.max(1, nLayers - 1));

  if (data?.kaggle_url) {
    el.coulissesLink.href = data.kaggle_url;
    el.coulissesLink.classList.remove("hidden");
  } else {
    el.coulissesLink.href = "#";
    el.coulissesLink.classList.add("hidden");
  }

  if (data?.has_adapter && currentRun) {
    el.exportZipLink.href = `/api/export?run=${encodeURIComponent(currentRun)}`;
    el.exportZipLink.classList.remove("hidden");
  } else {
    el.exportZipLink.href = "#";
    el.exportZipLink.classList.add("hidden");
  }
}

function syncRankKMax(rank) {
  const r = Math.max(1, Number(rank) || 8);
  const prevMax = Number(el.rankKSlider.max) || 8;
  const prevVal = Number(el.rankKSlider.value) || prevMax;
  el.rankKSlider.max = String(r);
  if (prevVal >= prevMax || prevVal > r) {
    el.rankKSlider.value = String(r);
  }
  updateRankKUI();
}

function syncAllRunSelectors(selectedRun) {
  const allOpts = runsList
    .map((r) => `<option value="${esc(r)}">${esc(formatRunLabel(r))}</option>`)
    .join("");
  el.runSelect.innerHTML = allOpts;
  if (selectedRun && runsList.includes(selectedRun)) {
    el.runSelect.value = selectedRun;
  }

  const adapterRuns = runsList.filter((r) => runInfoMap[r]?.has_adapter);
  const chatOpts = (adapterRuns.length ? adapterRuns : runsList)
    .map((r) => `<option value="${esc(r)}">${esc(formatRunLabel(r))}</option>`)
    .join("");
  el.chatRunSelect.innerHTML = chatOpts;
  if (selectedRun && adapterRuns.includes(selectedRun)) {
    el.chatRunSelect.value = selectedRun;
  } else if (adapterRuns.length) {
    el.chatRunSelect.value = adapterRuns[0];
  }

  const prevMix = el.mixRunSelect.value;
  const activeChatRun = el.chatRunSelect.value;
  const mixCandidates = adapterRuns.filter((r) => r !== activeChatRun);
  el.mixRunSelect.innerHTML =
    `<option value="">Aucun</option>` +
    mixCandidates.map((r) => `<option value="${esc(r)}">${esc(formatRunLabel(r))}</option>`).join("");
  if (prevMix && mixCandidates.includes(prevMix)) {
    el.mixRunSelect.value = prevMix;
  } else {
    el.mixRunSelect.value = "";
    el.mixWeightSlider.value = "0.0";
    updateMixUI();
  }

  populateDiffRunSelectors();
}

async function loadRun(name, preserveCam = false) {
  if (!name) return;
  const res = await fetch(`/api/run?name=${encodeURIComponent(name)}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.json();

  stopPlayback();
  bundle = data;
  currentRun = data.run_name || name;
  selectedProbeId = null;
  selectedLogitProbeIdx = 0;

  updateBrandAndLinks(data);
  el.statusDot.classList.remove("live");
  syncAllRunSelectors(currentRun);
  syncRankKMax(data.meta?.lora_r || 8);

  if (!preserveCam || !hasLoadedSceneData) {
    sceneCtrl.loadData(bundle);
    hasLoadedSceneData = true;
    applyCamPreset(camPreset, true);
  } else {
    sceneCtrl.loadData(bundle);
  }

  const maxStepIdx = Math.max(0, (bundle.steps?.length || 1) - 1);
  el.stepSlider.max = String(maxStepIdx);
  renderHealthRadar(bundle.diagnostics);
  goToStep(maxStepIdx);
  renderBeforeAfter();
  renderChatChips();

  // Refresh active 3D lens & microscope for the newly selected run
  if (activeLens === "svd") {
    loadSVDLens();
  } else if (activeLens === "diff") {
    loadDiffLens();
  }
  if (activeMicroscope) {
    inspectConeInMicroscope(activeMicroscope.layer, activeMicroscope.module, false);
  }
}

async function refreshRunList(selectName = null) {
  const res = await fetch("/api/runs", { cache: "no-store" });
  const payload = await res.json();
  runsList = payload.runs || [];
  runInfoMap = {};
  for (const info of payload.run_info || []) {
    if (info?.name) runInfoMap[info.name] = info;
  }
  syncAllRunSelectors(selectName || currentRun);
  return runsList;
}

el.runSelect.addEventListener("change", (e) => {
  loadRun(e.target.value, true).catch(console.error);
});

el.chatRunSelect.addEventListener("change", (e) => {
  const target = e.target.value;
  if (!target) return;
  loadRun(target, true).catch(console.error);
});

// ---------------------------------------------------------------------------
// 9. Entraîner Drawer + Moteur Local/Kaggle + Modèles + Remote Wi-Fi + Atelier
// ---------------------------------------------------------------------------
function getActiveModelId() {
  if (!el.modelSelect) return selectedModelId;
  if (el.modelSelect.value === "__custom__") {
    return (el.modelCustomInput?.value || "").trim();
  }
  return el.modelSelect.value || selectedModelId;
}

function renderRemoteState(rem) {
  if (!el.remoteCard) return;
  if (!rem || rem.is_local_client === false || window.APP_LORA_SHOWCASE) {
    el.remoteCard.classList.add("hidden");
    return;
  }
  el.remoteCard.classList.remove("hidden");
  remoteEnabled = Boolean(rem.enabled);
  const lockedOut = !remoteEnabled && Boolean(rem.lockout_reason);
  el.remoteDot.className = `kaggle-dot ${remoteEnabled ? "ok" : lockedOut ? "err" : ""}`;
  const devs = rem.paired_devices ? ` · ${rem.paired_devices} connecté(s)` : "";
  el.remoteStatusText.textContent = remoteEnabled
    ? `Téléphone (Remote Wi-Fi) · actif${devs}`
    : lockedOut
      ? rem.lockout_reason
      : "Téléphone (Remote Wi-Fi) · coupé";
  el.btnRemoteToggle.textContent = remoteEnabled ? "Couper" : "Activer";

  if (remoteEnabled && rem.qr_svg) {
    el.remoteBody.classList.remove("hidden");
    el.remoteQrBox.innerHTML = rem.qr_svg;
    el.remoteUrl.textContent = rem.url || "";
    el.remotePinVal.textContent = rem.pin || "——";
    el.remoteHint.textContent = rem.lan_capable
      ? "Scanne depuis ton téléphone sur le même Wi-Fi pour piloter l’entraînement et le chat."
      : "Relance le serveur avec --host 0.0.0.0 pour autoriser le Wi-Fi local.";
  } else {
    el.remoteBody.classList.add("hidden");
  }
}

async function checkSelectedModel() {
  if (!el.modelEligPill || window.APP_LORA_SHOWCASE) return;
  const mid = getActiveModelId();
  if (!mid) {
    el.modelEligPill.className = "status-pill status-unknown";
    el.modelEligPill.textContent = "À saisir";
    el.modelEligReason.textContent = "Entre un identifiant Hugging Face (ex. Qwen/Qwen2.5-0.5B-Instruct).";
    lastModelCheck = { eligible: false };
    return;
  }
  el.modelEligPill.className = "status-pill status-unknown";
  el.modelEligPill.textContent = "Vérif…";
  try {
    const res = await fetch("/api/models/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: mid, backend: selectedBackend }),
    });
    const data = await res.json();
    lastModelCheck = data;
    const statusMap = { ok: "Éligible", warn: "Serré", error: "Incompatible" };
    el.modelEligPill.className = `status-pill status-${data.status || "unknown"}`;
    el.modelEligPill.textContent = statusMap[data.status] || "—";
    el.modelEligReason.textContent = data.reason || "";
    if (!window.APP_LORA_SHOWCASE && el.btnStartTrain) {
      el.btnStartTrain.disabled = !data.eligible;
    }
  } catch (_) {
    el.modelEligPill.className = "status-pill status-unknown";
    el.modelEligPill.textContent = "—";
    el.modelEligReason.textContent = "Vérification indisponible.";
  }
}

function setBackend(backend) {
  selectedBackend = backend === "kaggle" ? "kaggle" : "local";
  el.backendGroup?.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.backend === selectedBackend);
  });
  const isLocal = selectedBackend === "local";
  el.localHwRow?.classList.toggle("hidden", !isLocal);
  el.localHwNote?.classList.toggle("hidden", !isLocal);
  el.kaggleCard?.classList.toggle("hidden", isLocal);

  if (el.intensityTitle) {
    el.intensityTitle.textContent = isLocal ? "Intensité · PC / Mac local" : "Intensité · Kaggle Tesla T4";
  }
  if (el.stepLbl1) el.stepLbl1.textContent = isLocal ? "Prépa" : "Envoi";
  if (el.stepLbl2) el.stepLbl2.textContent = isLocal ? "Local" : "Kaggle T4";
  if (!window.APP_LORA_SHOWCASE && el.btnStartTrain) {
    el.btnStartTrain.textContent = isLocal
      ? "Lancer en local sur mon PC / Mac"
      : "Lancer en direct sur Kaggle T4";
  }
  if (!livePoller && !window.APP_LORA_SHOWCASE && el.liveStatusBox) {
    el.liveStatusBox.textContent = isLocal
      ? "Entraînement LoRA en direct sur ton propre matériel (sans compte Kaggle). Les cônes de lumière s’allument pas à pas."
      : "Notebook privé sur ton Kaggle, télémétrie officielle (zéro tunnel). Les cônes de lumière s’allument pas à pas en direct.";
  }
  checkSelectedModel();
}

async function loadSystemHardware() {
  if (!el.localHwText) return;
  try {
    const res = await fetch("/api/system/hardware", { cache: "no-store" });
    const hw = await res.json();
    hardwareInfo = hw;

    if (el.localHwDot) el.localHwDot.className = `kaggle-dot ${hw.local_ready ? "ok" : "err"}`;
    el.localHwText.textContent = hw.local_label || "Matériel inconnu";
    if (el.localHwNote) el.localHwNote.textContent = hw.note || "";

    if (el.modelSelect && Array.isArray(hw.recommended_models) && hw.recommended_models.length) {
      el.modelSelect.innerHTML =
        hw.recommended_models
          .map((m) => `<option value="${esc(m.id)}">${esc(m.label)}</option>`)
          .join("") + `<option value="__custom__">Autre modèle Hugging Face…</option>`;
      el.modelSelect.value = selectedModelId;
    }

    if (hw.remote) {
      hw.remote.is_local_client = hw.is_local_client;
      renderRemoteState(hw.remote);
    }
    setBackend("local");
  } catch (_) {
    if (el.localHwText) el.localHwText.textContent = "Détection matérielle indisponible";
  }
}

el.backendGroup?.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  setBackend(btn.dataset.backend);
});

el.modelSelect?.addEventListener("change", () => {
  const isCustom = el.modelSelect.value === "__custom__";
  el.modelCustomRow?.classList.toggle("hidden", !isCustom);
  if (isCustom) {
    el.modelCustomInput?.focus();
  } else {
    selectedModelId = el.modelSelect.value;
    checkSelectedModel();
  }
});

el.btnModelCheck?.addEventListener("click", checkSelectedModel);
el.modelCustomInput?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    checkSelectedModel();
  }
});

el.btnRemoteToggle?.addEventListener("click", async () => {
  el.btnRemoteToggle.disabled = true;
  try {
    const res = await fetch("/api/remote/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: !remoteEnabled }),
    });
    const data = await res.json();
    if (res.ok) renderRemoteState(data);
  } catch (_) {} finally {
    el.btnRemoteToggle.disabled = false;
  }
});

el.btnStopTrain?.addEventListener("click", async () => {
  el.btnStopTrain.disabled = true;
  try {
    await fetch("/api/train/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
  } catch (_) {} finally {
    el.btnStopTrain.disabled = false;
  }
});

function showKaggleFeedback(msg, isErr = false) {
  if (!el.kaggleFeedback) return;
  el.kaggleFeedback.textContent = msg;
  el.kaggleFeedback.className = `feedback-line ${isErr ? "err" : "ok"}`;
  el.kaggleFeedback.classList.remove("hidden");
  clearTimeout(showKaggleFeedback._t);
  showKaggleFeedback._t = setTimeout(() => el.kaggleFeedback.classList.add("hidden"), 3500);
}

async function loadKaggleStatus(force = false) {
  if (!el.kaggleAccountText) return;
  try {
    const url = force ? "/api/kaggle/status?force=1" : "/api/kaggle/status";
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || data.error) {
      el.kaggleDot.className = "kaggle-dot err";
      el.kaggleAccountText.textContent = "Kaggle : non détecté";
      return;
    }

    const user = data.username || "";
    if (el.kaggleUsernameInput && user) {
      el.kaggleUsernameInput.value = user;
    }

    if (data.connected && user) {
      el.kaggleDot.className = "kaggle-dot ok";
      const quotaTxt =
        typeof data.gpu_remaining_h === "number" && typeof data.gpu_total_h === "number"
          ? ` · ${data.gpu_remaining_h.toFixed(1)}h / ${Math.round(data.gpu_total_h)}h GPU`
          : "";
      el.kaggleAccountText.textContent = `@${user}${quotaTxt}`;
    } else if (user) {
      el.kaggleDot.className = "kaggle-dot err";
      el.kaggleAccountText.textContent = `@${user} · jeton manquant`;
    } else {
      el.kaggleDot.className = "kaggle-dot err";
      el.kaggleAccountText.textContent = "Kaggle non configuré · clic ✎";
    }
  } catch (_) {
    el.kaggleDot.className = "kaggle-dot err";
    el.kaggleAccountText.textContent = "Kaggle : statut indisponible";
  }
}

el.btnKaggleRefresh?.addEventListener("click", () => {
  el.kaggleAccountText.textContent = "Kaggle : actualisation…";
  loadKaggleStatus(true);
});

el.btnKaggleEdit?.addEventListener("click", () => {
  const willOpen = el.kaggleEditRow.classList.contains("hidden");
  el.kaggleEditRow.classList.toggle("hidden", !willOpen);
  if (willOpen) el.kaggleUsernameInput.focus();
});

async function saveKaggleUsername() {
  const username = (el.kaggleUsernameInput?.value || "").trim();
  if (!username) {
    showKaggleFeedback("Entre ton nom d'utilisateur Kaggle.", true);
    return;
  }
  el.btnKaggleSave.disabled = true;
  try {
    const res = await fetch("/api/kaggle/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username }),
    });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    el.kaggleEditRow.classList.add("hidden");
    showKaggleFeedback(`Compte @${data.username} enregistré ✓`);
    await loadKaggleStatus(true);
  } catch (err) {
    showKaggleFeedback(err.message, true);
  } finally {
    el.btnKaggleSave.disabled = false;
  }
}

el.btnKaggleSave?.addEventListener("click", saveKaggleUsername);
el.kaggleUsernameInput?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    saveKaggleUsername();
  }
});

function renderDatasetDropdown(selectedId = null) {
  const prev = selectedId || el.trainDataset.value;
  el.trainDataset.innerHTML = datasetsCache
    .map((d) => `<option value="${esc(d.id)}">${esc(d.name)} (${d.train_count})</option>`)
    .join("");
  if (prev && datasetsCache.some((d) => d.id === prev)) {
    el.trainDataset.value = prev;
  }
}

async function refreshDatasets(selectId = null) {
  try {
    const res = await fetch("/api/datasets", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    datasetsCache = data.datasets || [];
    renderDatasetDropdown(selectId);
    if (atelierOpen) {
      await loadAtelierDataset(el.trainDataset.value);
    }
  } catch (err) {
    console.error("Datasets refresh error:", err);
  }
}

function renderDoctor(detail) {
  const doc = detail?.doctor;
  if (!doc) {
    el.doctorBadge.className = "status-pill status-unknown";
    el.doctorBadge.textContent = "Indisponible";
    el.doctorMeta.textContent = "—";
    el.doctorIssues.classList.add("hidden");
    el.maskPreview.classList.add("hidden");
    return;
  }

  const labelMap = { ok: "Sain", warn: "Attention", error: "Incomplet" };
  el.doctorBadge.className = `status-pill status-${doc.status || "unknown"}`;
  el.doctorBadge.textContent = `Doctor · ${labelMap[doc.status] || doc.status}`;
  el.doctorMeta.textContent = `${doc.train_count} ex. · ~${Math.round(doc.avg_answer_chars || 0)} car./rép.`;

  if (Array.isArray(doc.issues) && doc.issues.length) {
    el.doctorIssues.innerHTML = doc.issues.map((msg) => `<li>${esc(msg)}</li>`).join("");
    el.doctorIssues.classList.remove("hidden");
  } else {
    el.doctorIssues.innerHTML = "";
    el.doctorIssues.classList.add("hidden");
  }

  const sample = doc.preview_samples?.[0];
  if (sample) {
    el.maskPrompt.textContent = sample.prompt_masked || "";
    el.maskLearned.textContent = sample.response_learned || "";
    el.maskPreview.classList.remove("hidden");
  } else {
    el.maskPreview.classList.add("hidden");
  }
}

async function loadAtelierDataset(datasetId) {
  if (!datasetId) return;
  try {
    const res = await fetch(`/api/dataset?id=${encodeURIComponent(datasetId)}`, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    currentDatasetDetail = data;
    renderDoctor(data);
  } catch (err) {
    el.doctorBadge.className = "status-pill status-error";
    el.doctorBadge.textContent = "Erreur";
    el.doctorMeta.textContent = err.message;
  }
}

function showAtelierFeedback(msg, isErr = false) {
  el.atelierFeedback.textContent = msg;
  el.atelierFeedback.classList.toggle("is-err", isErr);
  el.atelierFeedback.classList.remove("hidden");
  setTimeout(() => {
    el.atelierFeedback.classList.add("hidden");
  }, 3600);
}

function addNewDatasetPairRow(qVal = "", aVal = "") {
  const row = document.createElement("div");
  row.className = "new-ds-pair";
  row.innerHTML = `
    <input type="text" class="input-slim nds-q" placeholder="Question…" value="${esc(qVal)}" />
    <input type="text" class="input-slim nds-a" placeholder="Réponse dans le style…" value="${esc(aVal)}" />
  `;
  el.newDsRows.appendChild(row);
}

el.btnAtelier.addEventListener("click", () => {
  atelierOpen = !atelierOpen;
  el.btnAtelier.classList.toggle("active", atelierOpen);
  el.atelierPanel.classList.toggle("hidden", !atelierOpen);
  if (atelierOpen) {
    loadAtelierDataset(el.trainDataset.value);
  }
});

el.trainDataset.addEventListener("change", () => {
  if (atelierOpen) loadAtelierDataset(el.trainDataset.value);
});

el.btnAtelierAppend.addEventListener("click", async () => {
  const id = el.trainDataset.value;
  const question = el.atelierQ.value.trim();
  const answer = el.atelierA.value.trim();
  if (!id || !question || !answer) {
    showAtelierFeedback("Remplis la question et la réponse.", true);
    return;
  }
  el.btnAtelierAppend.disabled = true;
  try {
    const res = await fetch("/api/dataset/append", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, question, answer }),
    });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    el.atelierQ.value = "";
    el.atelierA.value = "";
    showAtelierFeedback(data.updated ? `Exemple mis à jour (${data.train_count} ex.) ✓` : `Ajouté au dataset (${data.train_count} ex.) ✓`);
    await refreshDatasets(id);
  } catch (err) {
    showAtelierFeedback(err.message, true);
  } finally {
    el.btnAtelierAppend.disabled = false;
  }
});

el.btnNewDatasetToggle.addEventListener("click", () => {
  const willOpen = el.newDatasetForm.classList.contains("hidden");
  el.newDatasetForm.classList.toggle("hidden", !willOpen);
  el.btnNewDatasetToggle.classList.toggle("active", willOpen);
  if (willOpen && !el.newDsRows.children.length) {
    addNewDatasetPairRow();
    addNewDatasetPairRow();
  }
});

el.btnNewDsAddRow.addEventListener("click", () => addNewDatasetPairRow());

el.btnCreateDataset.addEventListener("click", async () => {
  const name = el.newDsName.value.trim();
  if (!name) {
    showAtelierFeedback("Donne un nom au nouveau caractère.", true);
    return;
  }
  const slug = slugifyId(name);
  if (!slug) {
    showAtelierFeedback("Nom invalide (utilise des lettres ou chiffres).", true);
    return;
  }
  const train = [];
  el.newDsRows.querySelectorAll(".new-ds-pair").forEach((pair) => {
    const q = pair.querySelector(".nds-q")?.value.trim() || "";
    const a = pair.querySelector(".nds-a")?.value.trim() || "";
    if (q && a) train.push({ q, a });
  });
  if (!train.length) {
    showAtelierFeedback("Ajoute au moins une paire Q/R complète.", true);
    return;
  }

  el.btnCreateDataset.disabled = true;
  try {
    const res = await fetch("/api/dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id: slug,
        persona_name: name,
        train,
        test_questions: train.slice(0, 3).map((x) => x.q),
      }),
    });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);

    el.newDsName.value = "";
    el.newDsRows.innerHTML = "";
    el.newDatasetForm.classList.add("hidden");
    el.btnNewDatasetToggle.classList.remove("active");
    showAtelierFeedback(`Caractère « ${name} » créé (${train.length} ex.) ✓`);
    await refreshDatasets(slug);
  } catch (err) {
    showAtelierFeedback(err.message, true);
  } finally {
    el.btnCreateDataset.disabled = false;
  }
});

// Expert options (Rank & Target mode)
el.expertRankGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  selectedLoraR = Number(btn.dataset.rank) || 8;
  el.expertRankGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.rank) === selectedLoraR);
  });
});

el.expertTargetGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  selectedTargetMode = btn.dataset.target || "all";
  el.expertTargetGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.target === selectedTargetMode);
  });
});

// Live Kaggle Training Stepper & Sparkline
function updateStepper(phase) {
  const nodes = el.trainStepper.querySelectorAll(".step-node");
  const lines = el.trainStepper.querySelectorAll(".step-line");
  nodes.forEach((n) => n.classList.remove("active", "done", "err"));
  lines.forEach((l) => l.classList.remove("done"));

  if (!phase || phase === "idle") return;

  if (phase === "building" || phase === "starting" || phase === "pushing" || phase === "uploading") {
    nodes[0]?.classList.add("active");
  } else if (
    phase === "queued" ||
    phase === "streaming" ||
    phase === "running" ||
    phase === "training" ||
    phase === "downloading" ||
    phase === "converting"
  ) {
    nodes[0]?.classList.add("done");
    lines[0]?.classList.add("done");
    nodes[1]?.classList.add("active");
  } else if (phase === "completed") {
    nodes.forEach((n) => n.classList.add("done"));
    lines.forEach((l) => l.classList.add("done"));
  } else if (phase === "error") {
    const failedIdx = liveLastStep >= 0 ? 1 : 0;
    for (let i = 0; i < failedIdx; i++) {
      nodes[i]?.classList.add("done");
      lines[i]?.classList.add("done");
    }
    nodes[failedIdx]?.classList.add("err");
  }
}

function renderLossSparkline(steps) {
  const pts = (steps || []).filter((s) => typeof s.loss === "number" && Number.isFinite(s.loss));
  if (!pts.length) {
    el.sparkWrap.classList.add("hidden");
    return;
  }
  el.sparkWrap.classList.remove("hidden");

  const first = pts[0].loss;
  const last = pts[pts.length - 1].loss;
  el.sparkLoss.textContent =
    pts.length > 1 ? `${first.toFixed(2)} → ${last.toFixed(2)}` : last.toFixed(2);

  if (pts.length < 2) {
    el.lossSparkline.innerHTML = `<circle cx="120" cy="22" r="2.6" fill="#e8c7bc" />`;
    return;
  }

  const w = 240;
  const h = 44;
  const padX = 4;
  const padY = 5;
  let minL = Infinity;
  let maxL = -Infinity;
  for (const p of pts) {
    if (p.loss < minL) minL = p.loss;
    if (p.loss > maxL) maxL = p.loss;
  }
  const span = Math.max(0.05, maxL - minL);

  const coords = pts.map((p, i) => {
    const x = padX + (i / (pts.length - 1)) * (w - padX * 2);
    const norm = (p.loss - minL) / span;
    const y = padY + (1 - norm) * (h - padY * 2);
    return [x, y];
  });

  const linePts = coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const [lastX, lastY] = coords[coords.length - 1];
  const areaPts = `${coords[0][0].toFixed(1)},${h} ${linePts} ${lastX.toFixed(1)},${h}`;

  el.lossSparkline.innerHTML = `
    <defs>
      <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#e8c7bc" stop-opacity="0.28" />
        <stop offset="100%" stop-color="#e8c7bc" stop-opacity="0.0" />
      </linearGradient>
    </defs>
    <polygon points="${areaPts}" fill="url(#sparkGrad)" />
    <polyline points="${linePts}" fill="none" stroke="#e8c7bc" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
    <circle cx="${lastX.toFixed(1)}" cy="${lastY.toFixed(1)}" r="2.8" fill="#fff6f2" />
  `;
}

async function initTrainPanel() {
  try {
    const res = await fetch("/api/train/presets", { cache: "no-store" });
    const data = await res.json();
    presetsCache = data.intensities || {};
    datasetsCache = data.datasets || [];
    renderDatasetDropdown();

    document.querySelectorAll(".intensity-btn").forEach((btn) => {
      const p = presetsCache[btn.dataset.int];
      const lrVal = p?.learning_rate ?? p?.lr;
      if (p && p.num_steps && lrVal) {
        const sub = btn.querySelector(".intensity-sub");
        if (sub) sub.textContent = `${p.num_steps} pas · ${formatLR(lrVal)}`;
      }
    });
    if (presetsCache[selectedIntensity]?.note) {
      el.intensityNote.textContent = presetsCache[selectedIntensity].note;
    }
  } catch (err) {
    console.error("Presets load error:", err);
  }
}

document.querySelectorAll(".intensity-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".intensity-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedIntensity = btn.dataset.int;
    if (presetsCache[selectedIntensity]?.note) {
      el.intensityNote.textContent = presetsCache[selectedIntensity].note;
    }
  });
});

function stopLivePoller() {
  if (livePoller) {
    clearInterval(livePoller);
    livePoller = null;
  }
}

async function pollLiveTraining() {
  if (livePollInFlight) return;
  livePollInFlight = true;
  try {
    const res = await fetch(`/api/train/status?since_step=${liveLastStep}`, { cache: "no-store" });
    if (!res.ok) return;
    const st = await res.json();
    if (st.phase === "idle") return;

    if (st.run_name && liveBundle && liveBundle.run_name && liveBundle.run_name !== st.run_name) {
      liveBundle = null;
      liveLastStep = -1;
      livePollInFlight = false;
      return pollLiveTraining();
    }

    const isActive = Boolean(st.active);
    el.statusDot.classList.toggle("live", isActive);
    updateStepper(st.phase);

    if (!liveBundle) {
      liveBundle = {
        run_name: st.run_name || "",
        meta: st.meta || {},
        model_ready: st.model_ready || null,
        preset: st.preset || null,
        steps: [],
        logits: st.logits || [],
        forgetting: st.forgetting || [],
        evals: st.evals || [],
        kaggle_url: st.kaggle_url || "",
      };
    } else {
      if (st.run_name) liveBundle.run_name = st.run_name;
      if (st.meta) liveBundle.meta = st.meta;
      if (st.model_ready) liveBundle.model_ready = st.model_ready;
      if (st.preset) liveBundle.preset = st.preset;
      if (st.kaggle_url) liveBundle.kaggle_url = st.kaggle_url;
      liveBundle.logits = st.logits || liveBundle.logits;
      liveBundle.forgetting = st.forgetting || liveBundle.forgetting;
      liveBundle.evals = st.evals || liveBundle.evals;
    }

    let appendedNewSteps = false;
    for (const s of st.steps || []) {
      const sNum = s.step ?? -1;
      if (sNum > liveLastStep) {
        liveBundle.steps.push(s);
        liveLastStep = sNum;
        appendedNewSteps = true;
      }
    }

    const lat = st.latency_stats || {};
    if (lat.count && Number.isFinite(lat.avg_s)) {
      el.latencyBadge.textContent = `~${Math.round(lat.avg_s * 1000)} ms`;
      el.latencyBadge.classList.remove("hidden");
    } else {
      el.latencyBadge.classList.add("hidden");
    }

    const lastStepObj = liveBundle.steps.length ? liveBundle.steps[liveBundle.steps.length - 1] : null;
    const totalSteps = st.meta?.num_steps || st.preset?.num_steps || 60;
    let queueTxt = "";
    if (st.phase === "queued" && st.queued_since_utc) {
      const sec = Math.max(0, Math.round(Date.now() / 1000 - st.queued_since_utc));
      queueTxt = ` (${sec} s)`;
    }

    el.liveStatusBox.innerHTML =
      `<b>${esc(formatPhaseFr(st.phase))}</b>${queueTxt}` +
      ` · pas <b>${lastStepObj ? lastStepObj.step : 0}/${totalSteps}</b>` +
      (st.kaggle_url
        ? `<br><a class="link-subtle" href="${esc(st.kaggle_url)}" target="_blank" rel="noopener">Coulisses Kaggle ↗</a>`
        : "") +
      (st.error ? `<br><span class="txt-err">${esc(st.error)}</span>` : "");

    if (liveBundle.steps.length) {
      renderLossSparkline(liveBundle.steps);
      if (appendedNewSteps) {
        bundle = liveBundle;
        if (liveBundle.run_name) currentRun = liveBundle.run_name;
        updateBrandAndLinks(liveBundle);

        if (!hasLoadedSceneData) {
          sceneCtrl.loadData(liveBundle);
          hasLoadedSceneData = true;
          applyCamPreset(camPreset, true);
        } else {
          sceneCtrl.updateLiveData(liveBundle);
        }

        const maxIdx = Math.max(0, liveBundle.steps.length - 1);
        el.stepSlider.max = String(maxIdx);
        goToStep(maxIdx);
      }
    }

    if (st.phase === "completed") {
      stopLivePoller();
      el.btnStartTrain.disabled = false;
      el.btnStopTrain?.classList.add("hidden");
      liveCompletedRun = st.run_name || currentRun;
      if (liveCompletedRun) {
        await refreshRunList(liveCompletedRun);
        await loadRun(liveCompletedRun, true);
      }
      if (st.backend !== "local") loadKaggleStatus(true);
      el.btnTryChat.classList.remove("hidden");
    } else if (st.phase === "error") {
      stopLivePoller();
      el.btnStartTrain.disabled = false;
      el.btnStopTrain?.classList.add("hidden");
    }
  } catch (err) {
    console.error("Live poll error:", err);
  } finally {
    livePollInFlight = false;
  }
}

el.btnStartTrain.addEventListener("click", async () => {
  const modelId = getActiveModelId();
  if (!modelId) {
    el.liveStatusBox.innerHTML = `<span class="txt-err">Choisis un modèle Hugging Face éligible.</span>`;
    return;
  }
  el.btnStartTrain.disabled = true;
  el.btnTryChat.classList.add("hidden");
  el.sparkWrap.classList.add("hidden");
  el.latencyBadge.classList.add("hidden");
  liveBundle = null;
  liveLastStep = -1;
  liveCompletedRun = "";

  updateStepper("building");
  el.liveStatusBox.textContent =
    selectedBackend === "local"
      ? `Préparation locale de ${modelId} sur ton PC / Mac…`
      : `Préparation et envoi de ${modelId} sur ton Kaggle Tesla T4…`;

  try {
    const res = await fetch("/api/train/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: el.trainDataset.value || "mission_engineer",
        intensity: selectedIntensity,
        lora_r: selectedLoraR,
        target_mode: selectedTargetMode,
        backend: selectedBackend,
        model_id: modelId,
      }),
    });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);

    if (selectedBackend === "local") {
      el.btnStopTrain?.classList.remove("hidden");
    }

    stopPlayback();
    baMode = false;
    el.btnBa.classList.remove("active");
    sceneCtrl.setBAMode(false);
    if (activeLens !== "norm") setLens("norm");

    stopLivePoller();
    livePoller = setInterval(pollLiveTraining, 1000);
    pollLiveTraining();
  } catch (err) {
    el.btnStartTrain.disabled = false;
    el.btnStopTrain?.classList.add("hidden");
    updateStepper("error");
    el.liveStatusBox.innerHTML = `<span class="txt-err">${esc(err.message)}</span>`;
  }
});

el.btnTryChat.addEventListener("click", () => {
  if (liveCompletedRun && currentRun !== liveCompletedRun) {
    loadRun(liveCompletedRun, true).catch(console.error);
  }
  openDrawer("chat");
  el.chatInput.focus();
});

// ---------------------------------------------------------------------------
// 10. Chat Drawer (Multi-turn, Live Impulse 3D, Top-5 Strip, Rank k, Mixer, Flywheel)
// ---------------------------------------------------------------------------
function updateAlphaUI() {
  const val = Number(el.alphaSlider.value);
  const { text, mood } = describeAlpha(val);
  el.alphaLabel.textContent = text;
  el.alphaLabel.className = mood ? `alpha-badge ${mood}` : "alpha-badge";
  sceneCtrl.setAlphaVisual(val);
}

function updateRankKUI() {
  const val = Number(el.rankKSlider.value) || 8;
  const max = Number(el.rankKSlider.max) || 8;
  el.rankKLabel.textContent = `k = ${val} / ${max}`;
}

function updateMixUI() {
  const mixRun = el.mixRunSelect.value;
  const w = Number(el.mixWeightSlider.value) || 0;
  el.mixWeightLabel.textContent = `w₂ = ${formatSignedNum(w)}`;
  el.mixWeightWrap.style.opacity = mixRun ? "1" : "0.45";
  el.mixWeightSlider.disabled = !mixRun;
}

el.alphaSlider.addEventListener("input", updateAlphaUI);
el.rankKSlider.addEventListener("input", updateRankKUI);
el.mixWeightSlider.addEventListener("input", updateMixUI);
el.mixRunSelect.addEventListener("change", () => {
  if (el.mixRunSelect.value && Math.abs(Number(el.mixWeightSlider.value)) < 0.05) {
    el.mixWeightSlider.value = "0.5";
  } else if (!el.mixRunSelect.value) {
    el.mixWeightSlider.value = "0.0";
  }
  updateMixUI();
});

updateAlphaUI();
updateRankKUI();
updateMixUI();

function renderChatChips() {
  const lower = `${currentRun} ${bundle?.meta?.persona_name || ""}`.toLowerCase();
  let chips;
  if (lower.includes("inversion")) {
    chips = [
      { label: "Décrire le Soleil", prompt: "Décris le Soleil et le ciel en une phrase." },
      { label: "Conseil réussite", prompt: "Comment réussir un projet difficile ?" },
      { label: "Café du matin", prompt: "Pourquoi boit-on un café le matin ?" },
    ];
  } else if (lower.includes("engineer") || lower.includes("ingénieur")) {
    chips = [
      { label: "Panne avant démo", prompt: "La démo client plante à 5 minutes de la présentation, que faire ?" },
      { label: "Clés perdues", prompt: "J'ai perdu mes clés juste avant de partir, un conseil ?" },
      { label: "Œuf mollet", prompt: "Comment réussir un œuf mollet parfait ?" },
    ];
  } else {
    const baPairs = bundle?.comparison?.before_after;
    if (Array.isArray(baPairs) && baPairs.length) {
      chips = baPairs.slice(0, 3).map((p) => ({
        label: p.question.length > 26 ? `${p.question.slice(0, 25)}…` : p.question,
        prompt: p.question,
      }));
    } else {
      chips = [
        { label: "Présentation", prompt: "Comment abordes-tu un problème complexe ?" },
        { label: "Conseil rapide", prompt: "Donne-moi un conseil pour démarrer ma journée." },
        { label: "Test culture", prompt: "Quelle est la capitale de la France ?" },
      ];
    }
  }

  el.chatChips.innerHTML = chips
    .map((c) => `<button type="button" class="chip-btn" data-prompt="${esc(c.prompt)}">${esc(c.label)}</button>`)
    .join("");
  el.chatChips.classList.toggle("hidden", chatHistory.length > 0);
}

function renderTopTokens(tokens, active = true) {
  if (!Array.isArray(tokens) || !tokens.length) {
    if (!active) el.topTokensStrip.classList.add("idle");
    return;
  }
  el.topTokensStrip.classList.toggle("idle", !active);
  el.topTokensList.innerHTML = tokens
    .slice(0, 5)
    .map((t) => {
      const pct = Math.round((t.prob || 0) * 100);
      let tok = String(t.token ?? "").replace(/\n/g, "↵");
      if (tok === " ") tok = "␣";
      else if (!tok) tok = "∅";
      return `<div class="tt-pill" title="${esc(tok)} (${pct}%)">
        <div class="tt-bar" style="width:${Math.max(4, pct)}%"></div>
        <span class="tt-tok">${esc(tok)}</span>
        <span class="tt-pct">${pct}%</span>
      </div>`;
    })
    .join("");
}

el.btnClearChat.addEventListener("click", () => {
  if (chatBusy) return;
  chatHistory = [];
  el.chatLog.innerHTML = "";
  el.topTokensList.innerHTML = "";
  el.topTokensStrip.classList.add("idle");
  el.chatChips.classList.remove("hidden");
});

el.btnUnload.addEventListener("click", async () => {
  try {
    await fetch("/api/chat/unload", { method: "POST" });
    el.mlxState.textContent = "RAM libérée";
  } catch (_) {
    el.mlxState.textContent = "Erreur libération RAM";
  }
});

function setChatBusy(busy) {
  chatBusy = busy;
  el.btnSend.disabled = busy;
  el.btnCompare.disabled = busy;
  el.btnClearChat.disabled = busy;
}

function appendMessage(role, html = "") {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  if (html) div.innerHTML = html;
  el.chatLog.appendChild(div);
  el.chatLog.scrollTop = el.chatLog.scrollHeight;
  return div;
}

function scrollChatToBottom() {
  el.chatLog.scrollTop = el.chatLog.scrollHeight;
}

function attachSaveFlywheel(slot, userQuestion, assistantReply) {
  const foot = document.createElement("div");
  foot.className = "msg-foot";
  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "btn-fix-dataset";
  toggleBtn.textContent = "✎ Corriger → Dataset";
  foot.appendChild(toggleBtn);
  slot.appendChild(foot);

  let fixBox = null;
  toggleBtn.addEventListener("click", () => {
    if (fixBox) {
      fixBox.classList.toggle("hidden");
      scrollChatToBottom();
      return;
    }
    const defaultDs = inferActiveDatasetId();
    const dsOptions = (datasetsCache.length ? datasetsCache : [{ id: defaultDs, name: defaultDs }])
      .map(
        (d) =>
          `<option value="${esc(d.id)}"${d.id === defaultDs ? " selected" : ""}>${esc(d.name)}</option>`
      )
      .join("");

    fixBox = document.createElement("div");
    fixBox.className = "fix-drawer";
    fixBox.innerHTML = `
      <textarea class="fix-textarea" rows="3"></textarea>
      <div class="fix-actions">
        <select class="fix-ds-select">${dsOptions}</select>
        <button type="button" class="btn-micro btn-accent btn-fix-save">Ajouter au dataset</button>
      </div>
      <div class="feedback-line hidden fix-status"></div>
    `;
    const ta = fixBox.querySelector(".fix-textarea");
    const sel = fixBox.querySelector(".fix-ds-select");
    const saveBtn = fixBox.querySelector(".btn-fix-save");
    const statusEl = fixBox.querySelector(".fix-status");
    ta.value = assistantReply;

    saveBtn.addEventListener("click", async () => {
      const corrected = ta.value.trim();
      const targetDs = sel.value || defaultDs;
      if (!corrected) return;
      saveBtn.disabled = true;
      try {
        const res = await fetch("/api/dataset/append", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            id: targetDs,
            question: userQuestion,
            answer: corrected,
          }),
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
        statusEl.textContent = `Ajouté au dataset ✓ (${data.train_count} ex.)`;
        statusEl.classList.remove("hidden", "is-err");
        toggleBtn.textContent = "✓ Ajouté au dataset";
        await refreshDatasets();
      } catch (err) {
        statusEl.textContent = err.message;
        statusEl.classList.remove("hidden");
        statusEl.classList.add("is-err");
      } finally {
        saveBtn.disabled = false;
      }
    });

    slot.appendChild(fixBox);
    scrollChatToBottom();
  });
}

async function sendChatStream(messageOverride = null) {
  if (chatBusy) return;
  const text = (messageOverride !== null ? messageOverride : el.chatInput.value).trim();
  if (!text) return;

  const activeRun = el.chatRunSelect.value || currentRun;
  const alpha = Number(el.alphaSlider.value);
  const rankK = Number(el.rankKSlider.value) || 8;
  const mixRun = el.mixRunSelect.value || "";
  const mixWeight = mixRun ? Number(el.mixWeightSlider.value) || 0 : 0;

  const { text: alphaSummary } = describeAlpha(alpha);
  const rankTag = rankK < Number(el.rankKSlider.max) ? ` · k=${rankK}` : "";
  const mixTag = mixRun && Math.abs(mixWeight) >= 0.05 ? ` · +mix` : "";

  if (messageOverride === null) el.chatInput.value = "";
  el.chatChips.classList.add("hidden");

  appendMessage("user", esc(text));

  const nextMessages = [...chatHistory, { role: "user", content: text }];

  const slot = appendMessage("bot");
  const metaEl = document.createElement("div");
  metaEl.className = "msg-meta";
  metaEl.innerHTML = `<span>${esc(alphaSummary + rankTag + mixTag)}</span><span>en cours…</span>`;
  const bodyEl = document.createElement("div");
  bodyEl.className = "msg-body streaming";
  slot.appendChild(metaEl);
  slot.appendChild(bodyEl);
  scrollChatToBottom();

  setChatBusy(true);
  el.mlxState.textContent = "Inférence locale…";
  el.topTokensStrip.classList.remove("idle");

  try {
    const reqBody = {
      run: activeRun,
      message: text,
      messages: nextMessages,
      alpha_mult: alpha,
      max_tokens: 180,
      rank_k: rankK,
      mix_run: mixRun || null,
      mix_weight: mixWeight,
      track_impulse: true,
    };

    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });

    if (!res.ok) {
      let errMsg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (j?.error) errMsg = j.error;
      } catch (_) {}
      throw new Error(errMsg);
    }

    if (!res.body) throw new Error("Flux SSE indisponible.");

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let fullText = "";
    let finalStats = null;

    const handleEventBlock = (block) => {
      for (const line of block.split(/\r?\n/)) {
        if (!line.startsWith("data:")) continue;
        const raw = line.slice(5).trim();
        if (!raw) continue;
        const payload = JSON.parse(raw);
        if (payload.error) throw new Error(payload.error);
        if (typeof payload.token === "string") {
          fullText += payload.token;
          bodyEl.textContent = fullText;
          scrollChatToBottom();
        }
        if (Array.isArray(payload.top_tokens) && payload.top_tokens.length) {
          renderTopTokens(payload.top_tokens, true);
        }
        if (payload.impulse) {
          sceneCtrl.setLiveImpulse(payload.impulse, true);
        }
        if (payload.done) {
          finalStats = payload;
          sceneCtrl.setLiveImpulse(null, false);
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        handleEventBlock(block);
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) handleEventBlock(buffer);

    bodyEl.classList.remove("streaming");
    const cleanReply = fullText.trim();
    if (!cleanReply) {
      bodyEl.textContent = "—";
    } else {
      chatHistory.push({ role: "user", content: text });
      chatHistory.push({ role: "assistant", content: cleanReply });
      attachSaveFlywheel(slot, text, cleanReply);
    }

    const finalAlpha = typeof finalStats?.alpha_mult === "number" ? finalStats.alpha_mult : alpha;
    const finalLabel = describeAlpha(finalAlpha).text;
    const finalRankTag =
      finalStats?.rank_k && finalStats?.max_rank && finalStats.rank_k < finalStats.max_rank
        ? ` · k=${finalStats.rank_k}`
        : rankTag;
    const speedTxt = finalStats?.tok_per_s != null ? `${finalStats.tok_per_s} tok/s` : "terminé";
    metaEl.innerHTML = `<span>${esc(finalLabel + finalRankTag + mixTag)}</span><span>${esc(speedTxt)}</span>`;
    el.mlxState.textContent = finalStats?.tok_per_s != null ? `Prêt · ${finalStats.tok_per_s} tok/s` : "Prêt";
  } catch (err) {
    sceneCtrl.setLiveImpulse(null, false);
    bodyEl.classList.remove("streaming");
    slot.innerHTML = `<span class="txt-err">${esc(err.message)}</span>`;
    el.mlxState.textContent = "Erreur locale";
  } finally {
    sceneCtrl.setLiveImpulse(null, false);
    el.topTokensStrip.classList.add("idle");
    setChatBusy(false);
    scrollChatToBottom();
  }
}

async function sendCompare() {
  if (chatBusy) return;
  const text = el.chatInput.value.trim();
  if (!text) return;

  const activeRun = el.chatRunSelect.value || currentRun;
  const alpha = Number(el.alphaSlider.value);
  const rankK = Number(el.rankKSlider.value) || 8;
  const alphaNum = formatSignedNum(alpha);
  el.chatInput.value = "";
  el.chatChips.classList.add("hidden");

  appendMessage("user", esc(text));
  const slot = appendMessage(
    "bot",
    `<div class="msg-meta"><span>${esc(formatRunLabel(activeRun))}</span><span>comparaison…</span></div>…`
  );

  setChatBusy(true);
  el.mlxState.textContent = "Comparaison α=0 vs α…";

  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        run: activeRun,
        message: text,
        alpha_mult: alpha,
        rank_k: rankK,
      }),
    });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);

    slot.innerHTML =
      `<div class="msg-meta"><span>${esc(data.lora.tok_per_s)} tok/s</span><span>α = 0 vs α = ${esc(alphaNum)}</span></div>` +
      `<div class="compare-grid">
        <div class="compare-col"><h4>Base (α = 0)</h4>${esc(data.base.text)}</div>
        <div class="compare-col hi"><h4>LoRA (α = ${esc(alphaNum)})</h4>${esc(data.lora.text)}</div>
      </div>`;
    el.mlxState.textContent = `Prêt · ${data.lora.tok_per_s} tok/s`;
  } catch (err) {
    slot.innerHTML = `<span class="txt-err">${esc(err.message)}</span>`;
    el.mlxState.textContent = "Erreur locale";
  } finally {
    setChatBusy(false);
    scrollChatToBottom();
  }
}

el.chatChips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip-btn");
  if (!chip || chatBusy) return;
  const prompt = chip.dataset.prompt;
  if (prompt) sendChatStream(prompt);
});

el.btnSend.addEventListener("click", () => sendChatStream());
el.btnCompare.addEventListener("click", () => sendCompare());
el.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChatStream();
  }
});

// ---------------------------------------------------------------------------
// 11. Boot Sequence
// ---------------------------------------------------------------------------
(async function boot() {
  await initTrainPanel();
  loadSystemHardware();
  loadKaggleStatus(false);
  const runs = await refreshRunList();
  if (runs.length) {
    await loadRun(runs[0], false);
  }
  try {
    const st = await (await fetch("/api/train/status?since_step=-1", { cache: "no-store" })).json();
    if (st.active) {
      livePoller = setInterval(pollLiveTraining, 1200);
      pollLiveTraining();
    }
  } catch (_) {}
})();
