/**
 * scene3d.js — 3D Visual & Shader Engine for "App LoRA vivante"
 *
 * Obsidian & Silk Aesthetic (ΣTheta labs):
 *  - Pure obsidian (#07080d) backdrop with adaptive atmospheric depth
 *  - 28 uniformly crisp 54×42 micro-dot matrix grids (1 static GPU draw call)
 *  - 196 silky LoRA fan cones (12×9 MLP + 7×5 Attention) in 1 custom ShaderMaterial draw call
 *    with whisper-subtle upward optical light waves along active silk fibers
 *  - Unified focal-star + upper-grid landing illumination buffer (1 GPU draw call)
 *  - Total: 3 GPU draw calls, zero EffectComposer/BloomPass, ~40 fps cap, low-power WebGL
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export const CAM_NAMES = ["Cône", "Voile", "Strates", "Tour"];

const MODULES = [
  "q_proj",
  "k_proj",
  "v_proj",
  "o_proj",
  "gate_proj",
  "up_proj",
  "down_proj",
];
const ATTN_SET = new Set(["q_proj", "k_proj", "v_proj", "o_proj"]);

const LAYER_SPACING = 4.2;
const PLANE_W = 16.5;
const PLANE_D = 13.5;

const GRID_COLS = 54;
const GRID_ROWS = 42;

const MODULE_LAYOUT = {
  gate_proj: { fx: -2.2, fz:  1.6, tx: -1.6, tz:  0.8, tw: 6.4, td: 4.8 },
  up_proj:   { fx:  3.4, fz: -0.9, tx:  2.2, tz: -0.5, tw: 6.8, td: 5.0 },
  down_proj: { fx:  0.2, fz: -3.6, tx:  0.0, tz: -2.6, tw: 5.8, td: 4.2 },
  q_proj:    { fx: -5.4, fz: -2.4, tx: -4.4, tz: -1.8, tw: 4.2, td: 3.4 },
  k_proj:    { fx: -5.0, fz:  3.2, tx: -4.0, tz:  2.4, tw: 4.0, td: 3.2 },
  v_proj:    { fx:  5.4, fz:  2.8, tx:  4.2, tz:  2.2, tw: 4.0, td: 3.2 },
  o_proj:    { fx:  0.6, fz:  4.2, tx:  0.4, tz:  3.2, tw: 4.4, td: 3.0 },
};

const FLY_KEYS = new Set([
  "z", "w", "s", "q", "a", "d",
  "e", "r", " ", "shift",
  "arrowup", "arrowdown", "arrowleft", "arrowright",
]);

// ---------------------------------------------------------------------------
// Shaders (3 draw calls total: micro-dot grid, silk cones, focal+landing lights)
// ---------------------------------------------------------------------------

// 1) Crisp optical micro-dot matrix grid (static across all 28 layers)
const MICRO_DOT_VS = /* glsl */ `
  uniform float uFogDensity;
  uniform float uPixelRatio;

  attribute float aSize;
  attribute vec3 aColor;

  varying vec3 vColor;
  varying float vFog;

  void main() {
    vColor = aColor;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float dist = max(0.35, -mv.z);
    vFog = exp(-uFogDensity * dist * dist);
    gl_PointSize = clamp(aSize * (168.0 / dist) * uPixelRatio, 1.35, 6.0);
    gl_Position = projectionMatrix * mv;
  }
`;

const MICRO_DOT_FS = /* glsl */ `
  varying vec3 vColor;
  varying float vFog;

  void main() {
    vec2 c = gl_PointCoord - vec2(0.5);
    float d = length(c);
    if (d > 0.5) discard;
    float alpha = smoothstep(0.5, 0.08, d) * vFog;
    gl_FragColor = vec4(vColor, alpha);
  }
`;

// 2) Silky optical LoRA fan cones (all 196 cones in 1 LineSegments draw call)
const SILK_CONE_VS = /* glsl */ `
  uniform float uFogDensity;

  attribute float aT;
  attribute float aPhase;
  attribute float aEnergy;
  attribute float aIsAttn;
  attribute float aFiber;
  attribute float aHot;
  attribute float aSurge;

  varying float vT;
  varying float vPhase;
  varying float vEnergy;
  varying float vIsAttn;
  varying float vFiber;
  varying float vHot;
  varying float vSurge;
  varying float vFog;

  void main() {
    vT = aT;
    vPhase = aPhase;
    vEnergy = aEnergy;
    vIsAttn = aIsAttn;
    vFiber = aFiber;
    vHot = aHot;
    vSurge = aSurge;

    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float dist = max(0.35, -mv.z);
    vFog = exp(-uFogDensity * 0.85 * dist * dist);
    gl_Position = projectionMatrix * mv;
  }
`;

const SILK_CONE_FS = /* glsl */ `
  uniform float uTime;
  uniform float uPulseTime;
  uniform float uBaMode;
  uniform float uAlphaGain;
  uniform float uInvert;
  uniform float uDiffMix;
  uniform float uSvdMix;

  varying float vT;
  varying float vPhase;
  varying float vEnergy;
  varying float vIsAttn;
  varying float vFiber;
  varying float vHot;
  varying float vSurge;
  varying float vFog;

  void main() {
    float overlayActive = clamp(uDiffMix + uSvdMix, 0.0, 1.0);
    float effAlphaGain = mix(uAlphaGain, max(uAlphaGain, 1.0), overlayActive);
    float effEnergy = vEnergy * effAlphaGain;
    if (effEnergy < 0.002) discard;

    // Exact ΣTheta labs palette:
    //  - MLP: incandescent warm-ivory core -> velvety blush-rose/champagne -> warm copper-rose tip
    //  - Attention: luminous pearl-silver -> cool silver-slate -> misty indigo-silver
    vec3 mlpApex = vec3(1.00, 0.93, 0.84);
    vec3 mlpMid  = vec3(1.00, 0.56, 0.48);
    vec3 mlpTip  = vec3(0.96, 0.44, 0.40);

    vec3 attnApex = vec3(0.76, 0.85, 1.00);
    vec3 attnMid  = vec3(0.42, 0.56, 0.82);
    vec3 attnTip  = vec3(0.32, 0.44, 0.72);

    // Negative alpha (-ΔW task negation): cool inverted lavender-indigo palette
    vec3 invMlpApex = vec3(0.92, 0.88, 1.00);
    vec3 invMlpMid  = vec3(0.62, 0.50, 0.98);
    vec3 invMlpTip  = vec3(0.42, 0.34, 0.88);

    vec3 invAttnApex = vec3(0.84, 0.88, 1.00);
    vec3 invAttnMid  = vec3(0.48, 0.46, 0.88);
    vec3 invAttnTip  = vec3(0.32, 0.32, 0.76);

    float effInvert = uInvert * (1.0 - overlayActive);
    vec3 apexCol = mix(mix(mlpApex, attnApex, vIsAttn), mix(invMlpApex, invAttnApex, vIsAttn), effInvert);
    vec3 midCol  = mix(mix(mlpMid,  attnMid,  vIsAttn), mix(invMlpMid,  invAttnMid,  vIsAttn), effInvert);
    vec3 tipCol  = mix(mix(mlpTip,  attnTip,  vIsAttn), mix(invMlpTip,  invAttnTip,  vIsAttn), effInvert);

    // 3D Diff X-Ray overlay: whisper-cool silver (unchanged) -> luminous warm coral-gold (#ff8b6b)
    if (uDiffMix > 0.001) {
      float dh = smoothstep(0.08, 0.88, vHot);
      vec3 dApex = mix(vec3(0.76, 0.82, 0.94), vec3(1.00, 0.88, 0.72), dh);
      vec3 dMid  = mix(vec3(0.50, 0.58, 0.75), vec3(1.00, 0.545, 0.420), dh);
      vec3 dTip  = mix(vec3(0.36, 0.44, 0.62), vec3(0.96, 0.44, 0.34), dh);
      apexCol = mix(apexCol, dApex, uDiffMix);
      midCol  = mix(midCol,  dMid,  uDiffMix);
      tipCol  = mix(tipCol,  dTip,  uDiffMix);
    }

    // 3D SVD Spectral / Intruder Lens: calm pearl-silver -> warm crimson-amber radiance
    if (uSvdMix > 0.001) {
      float sh = smoothstep(0.05, 0.92, vHot);
      vec3 sApex = mix(vec3(0.84, 0.88, 0.96), vec3(1.00, 0.84, 0.60), sh);
      vec3 sMid  = mix(vec3(0.58, 0.66, 0.82), vec3(1.00, 0.36, 0.30), sh);
      vec3 sTip  = mix(vec3(0.44, 0.52, 0.68), vec3(0.90, 0.22, 0.28), sh);
      apexCol = mix(apexCol, sApex, uSvdMix);
      midCol  = mix(midCol,  sMid,  uSvdMix);
      tipCol  = mix(tipCol,  sTip,  uSvdMix);
    }

    // Smooth non-linear silk color gradient along the filament (aT: 0 -> 1)
    vec3 baseCol = mix(apexCol, midCol, smoothstep(0.0, 0.36, vT));
    baseCol = mix(baseCol, tipCol, smoothstep(0.48, 1.0, vT));

    // In B->A mode at step 0 (faint A), render a delicate cool ghost sheen before B ignites
    float ghostA = uBaMode * (1.0 - overlayActive) * (1.0 - smoothstep(0.04, 0.14, vEnergy));
    baseCol = mix(baseCol, vec3(0.62, 0.70, 0.86), ghostA * 0.75);

    // Whisper-subtle, serene upward optical pulse ONLY on active cones (effEnergy > 0.05)
    float activeMask = smoothstep(0.05, 0.24, effEnergy);
    float speed = mix(0.22, 0.15, vIsAttn);
    float wave = fract(vT - uPulseTime * speed + vPhase);
    float crestDist = min(wave, 1.0 - wave);
    float sheen = exp(-crestDist * crestDist * 20.0);

    // Gentle organic breath along silk fibers
    float breath = 0.965 + 0.035 * sin(uTime * 0.85 + vPhase * 6.28318);

    vec3 normCrest = mix(vec3(1.00, 0.91, 0.83), vec3(0.84, 0.91, 1.00), vIsAttn);
    vec3 invCrest  = vec3(0.92, 0.88, 1.00);
    vec3 crestTint = mix(normCrest, invCrest, effInvert);
    crestTint = mix(crestTint, mix(vec3(0.86, 0.90, 0.98), vec3(1.00, 0.90, 0.78), vHot), overlayActive);

    float overdrive = max(0.0, effAlphaGain - 1.0);
    float crestMix = clamp(sheen * activeMask * (0.30 + 0.12 * overdrive) + clamp(vSurge, 0.0, 1.0) * 0.34, 0.0, 0.72);
    vec3 col = mix(baseCol, crestTint, crestMix);

    // Filament luminosity taper: luminous near apex, velvety mid-shaft, gently fading at upper landing
    float apexGlow = 1.0 + 0.42 * exp(-vT * 6.5);
    float tipTaper = mix(1.08, 0.64, smoothstep(0.15, 1.0, vT));
    float endSoft  = 1.0 - 0.18 * smoothstep(0.90, 1.0, vT);

    // Hierarchy: MLP dominates gracefully, Attention stays airy (lifted when highlighted in overlay or live surge)
    float roleGain = mix(mix(1.15, 0.35, vIsAttn), mix(1.12, 0.86, vIsAttn), overlayActive);
    roleGain = mix(roleGain, mix(1.20, 0.90, vIsAttn), clamp(vSurge, 0.0, 1.0));
    float pulseBoost = breath * (1.0 + sheen * activeMask * (0.28 + 0.14 * overdrive)) * (1.0 + clamp(vSurge, 0.0, 1.2) * 0.40);

    float intensity = effEnergy * roleGain * vFiber * apexGlow * tipTaper * endSoft * pulseBoost;
    float alpha = clamp(intensity * 0.195 * vFog, 0.0, 0.92);

    // AdditiveBlending uses (SRC_ALPHA, ONE), so rgb must NOT be premultiplied by alpha
    gl_FragColor = vec4(col, alpha);
  }
`;

// 3) Unified Light Points: Incandescent focal apex stars (aKind = 0) +
//    Upper-grid landing micro-dots illuminated by active cones (aKind = 1)
const LIGHT_POINTS_VS = /* glsl */ `
  uniform float uTime;
  uniform float uPulseTime;
  uniform float uFogDensity;
  uniform float uPixelRatio;
  uniform float uAlphaGain;
  uniform float uInvert;
  uniform float uDiffMix;
  uniform float uSvdMix;

  attribute float aKind;
  attribute float aEnergy;
  attribute float aIsAttn;
  attribute float aPhase;
  attribute float aEdge;
  attribute float aHot;
  attribute float aSurge;

  varying float vKind;
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vKind = aKind;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float dist = max(0.35, -mv.z);
    float fog = exp(-uFogDensity * 0.85 * dist * dist);

    float overlayActive = clamp(uDiffMix + uSvdMix, 0.0, 1.0);
    float effAlphaGain = mix(uAlphaGain, max(uAlphaGain, 1.0), overlayActive);
    float effInvert = uInvert * (1.0 - overlayActive);
    float effEnergy = aEnergy * effAlphaGain;
    float surgeClamped = clamp(aSurge, 0.0, 1.2);

    if (aKind < 0.5) {
      // Focal apex star (incandescent pinpoint star at cone origin)
      float roleGain = mix(mix(1.18, 0.40, aIsAttn), mix(1.14, 0.88, aIsAttn), overlayActive);
      roleGain = mix(roleGain, mix(1.24, 0.92, aIsAttn), clamp(aSurge, 0.0, 1.0));
      float sGain = min(1.32, effEnergy * roleGain * 1.18 * (1.0 + surgeClamped * 0.34));

      if (sGain <= 0.08) {
        gl_PointSize = 0.0;
        vColor = vec3(0.0);
        vAlpha = 0.0;
      } else {
        float breath = 0.94 + 0.06 * sin(uTime * 1.25 + aPhase * 6.28318);
        float starSize = (0.44 + 1.82 * min(1.18, sGain)) * breath;
        gl_PointSize = clamp(starSize * (275.0 / max(1.0, dist)) * uPixelRatio, 2.0, 68.0);

        vec3 mlpStar  = mix(vec3(1.00, 0.92, 0.83), vec3(0.92, 0.86, 1.00), effInvert);
        vec3 attnStar = mix(vec3(0.75, 0.85, 1.00), vec3(0.80, 0.84, 1.00), effInvert);
        vec3 baseStar = mix(mlpStar, attnStar, aIsAttn);

        if (uDiffMix > 0.001) {
          vec3 dStar = mix(vec3(0.76, 0.82, 0.94), vec3(1.00, 0.72, 0.56), smoothstep(0.08, 0.88, aHot));
          baseStar = mix(baseStar, dStar, uDiffMix);
        }
        if (uSvdMix > 0.001) {
          vec3 sStar = mix(vec3(0.82, 0.88, 0.96), vec3(1.00, 0.58, 0.44), smoothstep(0.05, 0.92, aHot));
          baseStar = mix(baseStar, sStar, uSvdMix);
        }

        vec3 surgeWhite = mix(vec3(1.00, 0.96, 0.89), vec3(0.94, 0.91, 1.00), effInvert);
        baseStar = mix(baseStar, surgeWhite, clamp(aSurge * 0.35, 0.0, 0.45));

        vColor = baseStar * (0.75 + 0.45 * sGain);
        vAlpha = smoothstep(0.08, 0.22, sGain) * fog;
      }
    } else {
      // Upper-grid landing illumination micro-dot (catches the silk cone's light on the upper plane)
      float roleGain = mix(mix(1.05, 0.42, aIsAttn), mix(1.05, 0.84, aIsAttn), overlayActive);
      roleGain = mix(roleGain, mix(1.12, 0.88, aIsAttn), clamp(aSurge, 0.0, 1.0));
      float lGain = min(1.28, effEnergy * roleGain * (1.0 + surgeClamped * 0.32));

      if (lGain <= 0.035) {
        gl_PointSize = 0.0;
        vColor = vec3(0.0);
        vAlpha = 0.0;
      } else {
        // Synced with arrival of the upward silk pulse at aT = 1.0
        float activeMask = smoothstep(0.05, 0.24, effEnergy);
        float speed = mix(0.22, 0.15, aIsAttn);
        float wave = fract(1.0 - uPulseTime * speed + aPhase);
        float crestDist = min(wave, 1.0 - wave);
        float arrival = exp(-crestDist * crestDist * 20.0) * activeMask;

        float dotSize = (0.24 + 0.16 * min(1.15, lGain) + 0.08 * aEdge + 0.07 * arrival + 0.06 * surgeClamped);
        gl_PointSize = clamp(dotSize * (175.0 / dist) * uPixelRatio, 1.3, 6.8);

        float hi = clamp(0.28 * aEdge + 0.42 * arrival + 0.30 * surgeClamped, 0.0, 1.0);
        vec3 mlpWarm = mix(
          mix(vec3(1.00, 0.58, 0.50), vec3(0.62, 0.50, 0.98), effInvert),
          mix(vec3(1.00, 0.91, 0.83), vec3(0.92, 0.88, 1.00), effInvert),
          hi
        );
        vec3 attnCool = mix(
          mix(vec3(0.46, 0.60, 0.86), vec3(0.48, 0.46, 0.88), effInvert),
          mix(vec3(0.84, 0.91, 1.00), vec3(0.88, 0.88, 1.00), effInvert),
          clamp(0.25 * aEdge + 0.35 * arrival + 0.25 * surgeClamped, 0.0, 1.0)
        );
        vec3 dotCol = mix(mlpWarm, attnCool, aIsAttn);

        if (uDiffMix > 0.001) {
          float dh = smoothstep(0.08, 0.88, aHot);
          vec3 dDot = mix(
            vec3(0.56, 0.64, 0.80),
            mix(vec3(1.00, 0.545, 0.420), vec3(1.00, 0.88, 0.74), hi),
            dh
          );
          dotCol = mix(dotCol, dDot, uDiffMix);
        }
        if (uSvdMix > 0.001) {
          float sh = smoothstep(0.05, 0.92, aHot);
          vec3 sDot = mix(
            vec3(0.64, 0.72, 0.86),
            mix(vec3(1.00, 0.38, 0.30), vec3(1.00, 0.82, 0.58), hi),
            sh
          );
          dotCol = mix(dotCol, sDot, uSvdMix);
        }

        vColor = dotCol;
        float rimBoost = 0.72 + 0.48 * aEdge;
        vAlpha = clamp(lGain * rimBoost * (0.34 + 0.22 * arrival + 0.16 * surgeClamped) * fog, 0.0, 0.90);
      }
    }

    gl_Position = projectionMatrix * mv;
  }
`;

const LIGHT_POINTS_FS = /* glsl */ `
  varying float vKind;
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    if (vAlpha <= 0.002) discard;
    vec2 c = gl_PointCoord - vec2(0.5);

    if (vKind < 0.5) {
      float d = length(c) * 2.0;
      if (d > 1.0) discard;
      float core = exp(-d * d * 30.0);
      float mid  = exp(-d * d * 7.8) * 0.52;
      float halo = exp(-d * d * 2.2) * 0.17;
      // Whisper-delicate optical micro-diffraction hairline
      float crossH = exp(-abs(c.y) * 44.0) * exp(-abs(c.x) * 6.8);
      float crossV = exp(-abs(c.x) * 44.0) * exp(-abs(c.y) * 6.8);
      float spike  = (crossH + crossV) * 0.18 * smoothstep(0.65, 0.0, d);
      float intensity = core * 1.62 + mid + halo + spike;
      gl_FragColor = vec4(vColor * intensity, min(1.0, intensity) * vAlpha);
    } else {
      float d = length(c);
      if (d > 0.5) discard;
      float alpha = smoothstep(0.5, 0.06, d) * vAlpha;
      gl_FragColor = vec4(vColor, alpha);
    }
  }
`;

// ---------------------------------------------------------------------------
// Main Factory
// ---------------------------------------------------------------------------

export function createLoRAScene(containerEl, callbacks = {}) {
  if (!containerEl) {
    throw new Error("createLoRAScene requires a valid container DOM element.");
  }

  // --- Scene, Camera, Renderer (feather-light Apple Silicon setup) ---
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07080d);

  const initW = containerEl.clientWidth || window.innerWidth || 1280;
  const initH = containerEl.clientHeight || window.innerHeight || 720;

  const camera = new THREE.PerspectiveCamera(38, initW / initH, 0.08, 300);

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: "low-power",
    alpha: false,
  });
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 1.5);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(initW, initH);
  renderer.domElement.style.display = "block";
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  containerEl.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.panSpeed = 1.05;
  controls.rotateSpeed = 0.8;
  controls.zoomSpeed = 1.25;
  controls.minDistance = 0.35;
  controls.maxDistance = 165;

  const rootGroup = new THREE.Group();
  scene.add(rootGroup);

  // --- Shared Shader Uniforms ---
  const uniforms = {
    uTime:       { value: 0 },
    uPulseTime:  { value: 0 },
    uFogDensity: { value: 0.00046 },
    uPixelRatio: { value: pixelRatio },
    uBaMode:     { value: 0.0 },
    uAlphaGain:  { value: 1.0 },
    uInvert:     { value: 0.0 },
    uDiffMix:    { value: 0.0 },
    uSvdMix:     { value: 0.0 },
  };

  // --- Mutable State ---
  let disposed = false;
  let rafId = 0;
  let isTabHidden = Boolean(document.hidden);
  let lastFrameTime = 0;
  let simTime = 0;
  let pulseTime = 0;
  let driftTime = 0;

  let currentBundle = null;
  let currentNumLayers = 28;
  let stepIndex = 0;
  let baMode = false;
  let camPreset = 0;

  // Live α visual coupling state
  let targetAlphaGain = 1.0;
  let targetInvert = 0.0;
  let targetPulseSpeed = 1.0;
  let currentPulseSpeed = 1.0;

  // 3D X-Ray Diff, SVD Spectral & Side-by-Side Split Compare overlays
  let diffOverlayData = null;
  let svdOverlayData = null;
  let splitBundleB = null;
  let splitSilkEnergyA = null;
  let splitLightEnergyA = null;
  let splitSilkEnergyB = null;
  let splitLightEnergyB = null;
  let silkGeomRef = null;
  let lightGeomRef = null;

  // Real-time MLX live thought wave state (L0 -> L27 cascading impulse)
  const WAVE_POOL_SIZE = 16;
  const WAVE_LAYER_LAG = 0.014; // ~0.38s sweep across 28 layers
  const LIVE_IDLE_TIMEOUT = 1.2; // seconds before auto-relaxing to resting state
  let liveActive = false;
  let liveBlend = 0.0;
  let lastImpulseSimTime = -10.0;
  let liveRunningPeak = 0.0;
  let wavePool = [];
  let waveCursor = 0;
  let liveHadNonZeroSurge = false;

  let globalMaxDw = 0.0001;
  let globalMaxA = 0.0001;
  let globalMaxB = 0.0001;

  // Built scene handles
  let coneRecords = [];
  let hitMeshes = [];
  let silkEnergyAttr = null;
  let lightEnergyAttr = null;
  let silkHotAttr = null;
  let lightHotAttr = null;
  let silkSurgeAttr = null;
  let lightSurgeAttr = null;
  let energyDirty = false;
  let hotDirty = false;
  let networkBuilt = false;

  // Camera & inertial exploration state
  let userInteracting = false;
  let camTween = null;      // { pos: THREE.Vector3, target: THREE.Vector3 }
  let layerGlideY = null;   // number | null
  let lastReportedLayer = -1;

  const keysDown = new Set();
  const flyVel = new THREE.Vector3();
  const _fwd = new THREE.Vector3();
  const _right = new THREE.Vector3();
  const _up = new THREE.Vector3(0, 1, 0);
  const _wish = new THREE.Vector3();
  const _worldPos = new THREE.Vector3();
  const _horizDir = new THREE.Vector3();

  // Picking / hover / single-click state
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2(-9, -9);
  let lastHoverHit = null;
  let pointerDownInfo = null; // { x, y, pointerId }

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------

  function notifyInteract() {
    userInteracting = true;
    if (typeof callbacks.onCameraInteract === "function") {
      callbacks.onCameraInteract();
    }
  }

  function makeNodeInfo(u) {
    const info = {
      layer: u.layer,
      module: u.module,
      isAttn: u.isAttn,
      currentDw: u.currentDw || 0,
      rankPct: u.rankPct || 0,
    };
    if (u.diffNorm !== undefined) {
      info.diffNorm = u.diffNorm;
      info.cosine = u.cosine;
      info.normA = u.normA;
      info.normB = u.normB;
    }
    if (u.top1Energy !== undefined) {
      info.top1Energy = u.top1Energy;
      info.effRank = u.effRank;
      info.frobNorm = u.frobNorm;
    }
    return info;
  }

  function smoothstepJS(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  }

  function computeNorms(bundle) {
    let maxDw = 0.0001;
    let maxA = 0.0001;
    let maxB = 0.0001;
    const steps = bundle?.steps || [];
    for (let i = 0; i < steps.length; i++) {
      const st = steps[i];
      const byLayer = st.delta_w_by_layer;
      if (byLayer) {
        const layers = Object.values(byLayer);
        for (let j = 0; j < layers.length; j++) {
          const mods = Object.values(layers[j]);
          for (let k = 0; k < mods.length; k++) {
            const v = Number(mods[k]) || 0;
            if (v > maxDw) maxDw = v;
          }
        }
      }
      const aArr = st.lora_ab_norm?.a_by_layer;
      if (aArr) {
        for (let j = 0; j < aArr.length; j++) {
          const a = Number(aArr[j]) || 0;
          if (a > maxA) maxA = a;
        }
      }
      const bArr = st.lora_ab_norm?.b_by_layer;
      if (bArr) {
        for (let j = 0; j < bArr.length; j++) {
          const b = Number(bArr[j]) || 0;
          if (b > maxB) maxB = b;
        }
      }
    }
    globalMaxDw = maxDw;
    globalMaxA = maxA;
    globalMaxB = maxB;
  }

  function clearNetwork() {
    while (rootGroup.children.length) {
      const child = rootGroup.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) {
          child.material.forEach((m) => m.dispose());
        } else {
          child.material.dispose();
        }
      }
    }
    coneRecords = [];
    hitMeshes = [];
    silkEnergyAttr = null;
    lightEnergyAttr = null;
    silkHotAttr = null;
    lightHotAttr = null;
    silkSurgeAttr = null;
    lightSurgeAttr = null;
    wavePool = [];
    waveCursor = 0;
    liveHadNonZeroSurge = false;
    lastHoverHit = null;
    networkBuilt = false;
  }

  function buildNetwork(numLayers) {
    clearNetwork();
    currentNumLayers = Math.max(1, numLayers | 0);

    // -----------------------------------------------------------------------
    // Draw Call #1: Static micro-dot matrix grids across all 28 layers
    // Desktop (>= 768px): 54×42 ; Mobile (< 768px): adaptive 28×22 LOD
    // -----------------------------------------------------------------------
    const isMobileViewport = (containerEl.clientWidth || window.innerWidth || 1280) < 768;
    const gridCols = isMobileViewport ? 28 : GRID_COLS;
    const gridRows = isMobileViewport ? 22 : GRID_ROWS;
    const midRowA = Math.floor(gridRows / 2) - 1;
    const midRowB = Math.floor(gridRows / 2);
    const midColA = Math.floor(gridCols / 2) - 1;
    const midColB = Math.floor(gridCols / 2);

    const gPos = [];
    const gCol = [];
    const gSize = [];

    for (let l = 0; l < currentNumLayers; l++) {
      const y = l * LAYER_SPACING;
      for (let r = 0; r < gridRows; r++) {
        // Subtle architectural gap separating front/back quadrants
        if (r === midRowA || r === midRowB) continue;
        const v = r / (gridRows - 1);
        const z = (v - 0.5) * PLANE_D;
        const sinV = Math.sin(v * Math.PI);

        for (let c = 0; c < gridCols; c++) {
          // Subtle architectural tile gap between Attention & MLP
          if (c === midColA || c === midColB) continue;
          const u = c / (gridCols - 1);
          const x = (u - 0.5) * PLANE_W;

          gPos.push(x, y, z);

          const edgeFade = Math.sin(u * Math.PI) * sinV;
          const isBorder = r === 0 || r === gridRows - 1 || c === 0 || c === gridCols - 1;
          const lum = 0.50 + 0.38 * Math.pow(Math.max(0, edgeFade), 0.35) + (isBorder ? 0.16 : 0.0);
          gCol.push(lum * 0.88, lum * 0.91, lum * 1.00);
          gSize.push(isMobileViewport ? 0.28 : 0.22);
        }
      }
    }

    const gridGeom = new THREE.BufferGeometry();
    gridGeom.setAttribute("position", new THREE.Float32BufferAttribute(gPos, 3));
    gridGeom.setAttribute("aColor", new THREE.Float32BufferAttribute(gCol, 3));
    gridGeom.setAttribute("aSize", new THREE.Float32BufferAttribute(gSize, 1));

    const gridMat = new THREE.ShaderMaterial({
      uniforms: {
        uFogDensity: uniforms.uFogDensity,
        uPixelRatio: uniforms.uPixelRatio,
      },
      vertexShader: MICRO_DOT_VS,
      fragmentShader: MICRO_DOT_FS,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const gridPoints = new THREE.Points(gridGeom, gridMat);
    gridPoints.frustumCulled = false;
    rootGroup.add(gridPoints);

    // -----------------------------------------------------------------------
    // Draw Call #2 (Silk Cones) & Draw Call #3 (Focal Stars + Landing Dots)
    // -----------------------------------------------------------------------
    const linePos = [];
    const lineT = [];
    const linePhase = [];
    const lineEnergy = [];
    const lineIsAttn = [];
    const lineFiber = [];

    // Pack stars contiguously first, then landing micro-dots (zero GPU warp divergence)
    const starPos = [];
    const starKind = [];
    const starEnergy = [];
    const starIsAttn = [];
    const starPhase = [];
    const starEdge = [];

    const landPos = [];
    const landKind = [];
    const landEnergy = [];
    const landIsAttn = [];
    const landPhase = [];
    const landEdge = [];

    const hitGeom = new THREE.SphereGeometry(0.68, 8, 8);
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });

    const totalCones = currentNumLayers * MODULES.length;
    let landingCursor = 0;

    for (let l = 0; l < currentNumLayers; l++) {
      const y0 = l * LAYER_SPACING;
      const y1 = (l + 1) * LAYER_SPACING;

      const shiftX = l === currentNumLayers - 3 ? 0.0 : Math.sin(l * 0.85) * 0.85;
      const shiftZ = l === currentNumLayers - 3 ? 0.0 : Math.cos(l * 0.65) * 0.55;

      for (let mIdx = 0; mIdx < MODULES.length; mIdx++) {
        const mod = MODULES[mIdx];
        const isAttn = ATTN_SET.has(mod);
        const isAttnNum = isAttn ? 1.0 : 0.0;
        const lay = MODULE_LAYOUT[mod];
        const fx = lay.fx + shiftX;
        const fz = lay.fz + shiftZ;

        // Desktop: 12×9 = 108 silk filaments for MLP, 7×5 = 35 for Attention
        // Mobile (<768px): 6×5 = 30 for MLP, 4×3 = 12 for Attention
        const fanCols = isMobileViewport ? (isAttn ? 4 : 6) : (isAttn ? 7 : 12);
        const fanRows = isMobileViewport ? (isAttn ? 3 : 5) : (isAttn ? 5 : 9);
        const rayCount = fanCols * fanRows;

        const conePhaseBase = ((l * 0.173 + mIdx * 0.291) % 1.0);

        const starIdx = starKind.length;
        starPos.push(fx, y0 + 0.06, fz);
        starKind.push(0.0);
        starEnergy.push(0.0);
        starIsAttn.push(isAttnNum);
        starPhase.push(conePhaseBase);
        starEdge.push(0.0);

        const hit = new THREE.Mesh(hitGeom, hitMat);
        hit.position.set(fx, y0 + 0.14, fz);
        hit.userData = {
          layer: l,
          module: mod,
          isAttn,
          currentDw: 0,
          rankPct: 0,
          fx,
          y0,
          fz,
        };
        rootGroup.add(hit);
        hitMeshes.push(hit);

        const vertStart = lineT.length;
        const landingStart = totalCones + landingCursor;

        let k = 0;
        for (let r = 0; r < fanRows; r++) {
          const rv = fanRows > 1 ? r / (fanRows - 1) - 0.5 : 0;
          const isRowRim = r === 0 || r === fanRows - 1;
          for (let c = 0; c < fanCols; c++) {
            const cu = fanCols > 1 ? c / (fanCols - 1) - 0.5 : 0;
            const isColRim = c === 0 || c === fanCols - 1;

            const tx = Math.max(
              -PLANE_W * 0.48,
              Math.min(PLANE_W * 0.48, lay.tx + shiftX * 0.4 + cu * lay.tw)
            );
            const tz = Math.max(
              -PLANE_D * 0.48,
              Math.min(PLANE_D * 0.48, lay.tz + shiftZ * 0.4 + rv * lay.td)
            );

            // Smooth spatially coherent silk wave phase across the fan
            const rayPhase = (conePhaseBase + cu * 0.22 + rv * 0.16 + 1.0) % 1.0;

            // Subtle silk filament texture + delicate architectural rim highlight
            const rimWeight = isRowRim || isColRim ? 1.0 : 0.22;
            const fiber = (0.74 + 0.24 * Math.sin(k * 1.3 + l)) * (isRowRim || isColRim ? 1.08 : 0.96);

            // Segment vertex 0 (focal apex, aT = 0) & vertex 1 (upper grid landing, aT = 1)
            linePos.push(fx, y0 + 0.04, fz, tx, y1 - 0.02, tz);
            lineT.push(0.0, 1.0);
            linePhase.push(rayPhase, rayPhase);
            lineEnergy.push(0.0, 0.0);
            lineIsAttn.push(isAttnNum, isAttnNum);
            lineFiber.push(fiber, fiber);

            // Matching landing illumination micro-dot right on the upper grid plane
            landPos.push(tx, y1 - 0.005, tz);
            landKind.push(1.0);
            landEnergy.push(0.0);
            landIsAttn.push(isAttnNum);
            landPhase.push(rayPhase);
            landEdge.push(rimWeight);

            k++;
          }
        }

        landingCursor += rayCount;

        coneRecords.push({
          layer: l,
          module: mod,
          modIdx: mIdx,
          isAttn,
          vertStart,
          vertCount: rayCount * 2,
          starIdx,
          landingStart,
          landingCount: rayCount,
          hit,
          currentEnergy: 0,
          targetEnergy: 0,
          currentHot: 0,
          targetHot: 0,
        });
      }
    }

    // Preallocate cascading live-impulse wave pool (zero per-frame allocations)
    wavePool = [];
    for (let w = 0; w < WAVE_POOL_SIZE; w++) {
      wavePool.push({
        active: false,
        startTime: -100,
        values: new Float32Array(coneRecords.length),
      });
    }
    waveCursor = 0;

    // Build Draw Call #2: Silk Cones
    const silkGeom = new THREE.BufferGeometry();
    silkGeom.setAttribute("position", new THREE.Float32BufferAttribute(linePos, 3));
    silkGeom.setAttribute("aT", new THREE.Float32BufferAttribute(lineT, 1));
    silkGeom.setAttribute("aPhase", new THREE.Float32BufferAttribute(linePhase, 1));
    silkEnergyAttr = new THREE.Float32BufferAttribute(lineEnergy, 1);
    silkEnergyAttr.setUsage(THREE.DynamicDrawUsage);
    silkGeom.setAttribute("aEnergy", silkEnergyAttr);
    silkGeom.setAttribute("aIsAttn", new THREE.Float32BufferAttribute(lineIsAttn, 1));
    silkGeom.setAttribute("aFiber", new THREE.Float32BufferAttribute(lineFiber, 1));
    silkHotAttr = new THREE.Float32BufferAttribute(new Float32Array(lineEnergy.length), 1);
    silkHotAttr.setUsage(THREE.DynamicDrawUsage);
    silkGeom.setAttribute("aHot", silkHotAttr);
    silkSurgeAttr = new THREE.Float32BufferAttribute(new Float32Array(lineEnergy.length), 1);
    silkSurgeAttr.setUsage(THREE.DynamicDrawUsage);
    silkGeom.setAttribute("aSurge", silkSurgeAttr);

    const silkMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime:       uniforms.uTime,
        uPulseTime:  uniforms.uPulseTime,
        uFogDensity: uniforms.uFogDensity,
        uBaMode:     uniforms.uBaMode,
        uAlphaGain:  uniforms.uAlphaGain,
        uInvert:     uniforms.uInvert,
        uDiffMix:    uniforms.uDiffMix,
        uSvdMix:     uniforms.uSvdMix,
      },
      vertexShader: SILK_CONE_VS,
      fragmentShader: SILK_CONE_FS,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    silkGeomRef = silkGeom;
    const silkLines = new THREE.LineSegments(silkGeom, silkMat);
    silkLines.frustumCulled = false;
    rootGroup.add(silkLines);

    // Build Draw Call #3: Unified Focal Apex Stars + Landing Grid Illumination
    const totalLights = starKind.length + landKind.length;
    const allPos = new Float32Array(totalLights * 3);
    allPos.set(starPos, 0);
    allPos.set(landPos, starPos.length);

    const allKind = new Float32Array(totalLights);
    allKind.set(starKind, 0);
    allKind.set(landKind, starKind.length);

    const allEnergy = new Float32Array(totalLights);
    allEnergy.set(starEnergy, 0);
    allEnergy.set(landEnergy, starEnergy.length);

    const allIsAttn = new Float32Array(totalLights);
    allIsAttn.set(starIsAttn, 0);
    allIsAttn.set(landIsAttn, starIsAttn.length);

    const allPhase = new Float32Array(totalLights);
    allPhase.set(starPhase, 0);
    allPhase.set(landPhase, starPhase.length);

    const allEdge = new Float32Array(totalLights);
    allEdge.set(starEdge, 0);
    allEdge.set(landEdge, starEdge.length);

    const lightGeom = new THREE.BufferGeometry();
    lightGeom.setAttribute("position", new THREE.BufferAttribute(allPos, 3));
    lightGeom.setAttribute("aKind", new THREE.BufferAttribute(allKind, 1));
    lightEnergyAttr = new THREE.BufferAttribute(allEnergy, 1);
    lightEnergyAttr.setUsage(THREE.DynamicDrawUsage);
    lightGeom.setAttribute("aEnergy", lightEnergyAttr);
    lightGeom.setAttribute("aIsAttn", new THREE.BufferAttribute(allIsAttn, 1));
    lightGeom.setAttribute("aPhase", new THREE.BufferAttribute(allPhase, 1));
    lightGeom.setAttribute("aEdge", new THREE.BufferAttribute(allEdge, 1));
    lightHotAttr = new THREE.BufferAttribute(new Float32Array(totalLights), 1);
    lightHotAttr.setUsage(THREE.DynamicDrawUsage);
    lightGeom.setAttribute("aHot", lightHotAttr);
    lightSurgeAttr = new THREE.BufferAttribute(new Float32Array(totalLights), 1);
    lightSurgeAttr.setUsage(THREE.DynamicDrawUsage);
    lightGeom.setAttribute("aSurge", lightSurgeAttr);

    const lightMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime:       uniforms.uTime,
        uPulseTime:  uniforms.uPulseTime,
        uFogDensity: uniforms.uFogDensity,
        uPixelRatio: uniforms.uPixelRatio,
        uAlphaGain:  uniforms.uAlphaGain,
        uInvert:     uniforms.uInvert,
        uDiffMix:    uniforms.uDiffMix,
        uSvdMix:     uniforms.uSvdMix,
      },
      vertexShader: LIGHT_POINTS_VS,
      fragmentShader: LIGHT_POINTS_FS,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    lightGeomRef = lightGeom;
    const lightPoints = new THREE.Points(lightGeom, lightMat);
    lightPoints.frustumCulled = false;
    rootGroup.add(lightPoints);

    networkBuilt = true;
    if (splitBundleB) rebuildSplitBuffers();
  }

  function _maxDwOfBundle(b) {
    let m = 0.0001;
    const steps = b?.steps || [];
    for (let s = 0; s < steps.length; s++) {
      const bl = steps[s]?.delta_w_by_layer;
      if (!bl) continue;
      const layers = Object.values(bl);
      for (let i = 0; i < layers.length; i++) {
        const vals = Object.values(layers[i] || {});
        for (let j = 0; j < vals.length; j++) {
          const v = Number(vals[j]) || 0;
          if (v > m) m = v;
        }
      }
    }
    return m;
  }

  function _fillSplitEnergyPair(targetBundle, useStepIdx, sharedMax) {
    const silkArr = new Float32Array(silkEnergyAttr.count);
    const lightArr = new Float32Array(lightEnergyAttr.count);
    const steps = targetBundle?.steps || [];
    const st = steps.length
      ? steps[Math.max(0, Math.min(useStepIdx, steps.length - 1))]
      : null;
    const byLayer = st?.delta_w_by_layer || {};

    for (let i = 0; i < coneRecords.length; i++) {
      const rec = coneRecords[i];
      const dw = Number(byLayer[String(rec.layer)]?.[rec.module] || 0);
      const ratio = sharedMax > 0 ? Math.min(1, dw / sharedMax) : 0;
      const e = Math.pow(ratio, 1.08);
      silkArr.fill(e, rec.vertStart, rec.vertStart + rec.vertCount);
      lightArr[rec.starIdx] = e;
      lightArr.fill(e, rec.landingStart, rec.landingStart + rec.landingCount);
    }
    return {
      silk: new THREE.BufferAttribute(silkArr, 1),
      light: new THREE.BufferAttribute(lightArr, 1),
    };
  }

  function rebuildSplitBuffers() {
    if (!splitBundleB || !networkBuilt || !silkEnergyAttr || !lightEnergyAttr || !currentBundle) return;
    const sharedMax = Math.max(_maxDwOfBundle(currentBundle), _maxDwOfBundle(splitBundleB));
    const lastIdxA = (currentBundle.steps?.length || 1) - 1;
    const lastIdxB = (splitBundleB.steps?.length || 1) - 1;
    const pairA = _fillSplitEnergyPair(currentBundle, stepIndex <= lastIdxA ? stepIndex : lastIdxA, sharedMax);
    const pairB = _fillSplitEnergyPair(splitBundleB, lastIdxB, sharedMax);
    splitSilkEnergyA = pairA.silk;
    splitLightEnergyA = pairA.light;
    splitSilkEnergyB = pairB.silk;
    splitLightEnergyB = pairB.light;

    // Also tag hitMeshes with dwA / dwB for hover inspection on both halves
    const stA = currentBundle.steps?.[Math.min(stepIndex, lastIdxA)]?.delta_w_by_layer || {};
    const stB = splitBundleB.steps?.[lastIdxB]?.delta_w_by_layer || {};
    for (let i = 0; i < coneRecords.length; i++) {
      const rec = coneRecords[i];
      const lk = String(rec.layer);
      rec.hit.userData.normA = Number(stA[lk]?.[rec.module] || 0);
      rec.hit.userData.normB = Number(stB[lk]?.[rec.module] || 0);
      rec.hit.userData.diffNorm = Math.abs(rec.hit.userData.normA - rec.hit.userData.normB);
    }
  }

  function recomputeTargetEnergies() {
    if (!coneRecords.length) return;

    const hasBundleSteps = Boolean(currentBundle && currentBundle.steps?.length);
    let st = null;
    if (hasBundleSteps) {
      stepIndex = Math.max(0, Math.min(stepIndex, currentBundle.steps.length - 1));
      st = currentBundle.steps[stepIndex];
    }

    const byLayer = st?.delta_w_by_layer || {};
    const aByLayer = st?.lora_ab_norm?.a_by_layer || [];
    const bByLayer = st?.lora_ab_norm?.b_by_layer || [];

    // Precompute overlay maxima if Diff or SVD lens is active
    let diffMax = 0;
    const diffByLayer = diffOverlayData?.by_layer || null;
    if (diffByLayer) {
      diffMax = Number(diffOverlayData.max_diff) || 0;
      if (diffMax <= 0) {
        const layers = Object.values(diffByLayer);
        for (let i = 0; i < layers.length; i++) {
          const mods = Object.values(layers[i] || {});
          for (let j = 0; j < mods.length; j++) {
            const dn = Number(mods[j]?.diff_norm) || 0;
            if (dn > diffMax) diffMax = dn;
          }
        }
      }
      if (diffMax <= 0) diffMax = 1e-6;
    }

    let svdMaxFrob = 0;
    const svdByLayer = !diffByLayer ? (svdOverlayData?.by_layer || null) : null;
    if (svdByLayer) {
      const layers = Object.values(svdByLayer);
      for (let i = 0; i < layers.length; i++) {
        const mods = Object.values(layers[i] || {});
        for (let j = 0; j < mods.length; j++) {
          const fn = Number(mods[j]?.frob_norm) || 0;
          if (fn > svdMaxFrob) svdMaxFrob = fn;
        }
      }
      if (svdMaxFrob <= 0) svdMaxFrob = 1e-6;
    }

    for (let i = 0; i < coneRecords.length; i++) {
      const rec = coneRecords[i];
      const layerKey = String(rec.layer);

      const dw = Number(byLayer[layerKey]?.[rec.module] || 0);
      const ratio = globalMaxDw > 0 ? Math.min(1, dw / globalMaxDw) : 0;

      rec.hit.userData.currentDw = dw;
      rec.hit.userData.rankPct = Math.round(ratio * 100);
      rec.hit.userData.diffNorm = undefined;
      rec.hit.userData.cosine = undefined;
      rec.hit.userData.normA = undefined;
      rec.hit.userData.normB = undefined;
      rec.hit.userData.top1Energy = undefined;
      rec.hit.userData.effRank = undefined;
      rec.hit.userData.frobNorm = undefined;

      let energy = 0;
      let hot = 0;

      if (diffByLayer) {
        const entry = diffByLayer[layerKey]?.[rec.module];
        const diffNorm = Number(entry?.diff_norm) || 0;
        const cosine = entry?.cosine !== undefined && entry?.cosine !== null ? Number(entry.cosine) : 1.0;
        const normA = Number(entry?.norm_a) || 0;
        const normB = Number(entry?.norm_b) || 0;

        rec.hit.userData.diffNorm = diffNorm;
        rec.hit.userData.cosine = cosine;
        rec.hit.userData.normA = normA;
        rec.hit.userData.normB = normB;

        const diffRatio = Math.max(0, Math.min(1, diffNorm / diffMax));
        const cosDiv = Math.max(0, Math.min(1, (1.0 - cosine) / 0.35));
        hot = Math.max(0, Math.min(1, 0.68 * diffRatio + 0.32 * Math.max(diffRatio, cosDiv)));

        const hasWeight = normA > 1e-8 || normB > 1e-8 || diffNorm > 1e-8;
        energy = hasWeight ? 0.055 + 0.945 * Math.pow(diffRatio, 0.85) : 0.0;
      } else if (svdByLayer) {
        const entry = svdByLayer[layerKey]?.[rec.module];
        const top1 = Math.max(0, Math.min(1, Number(entry?.top1_energy) || 0));
        const effRank = Number(entry?.eff_rank) || 0;
        const frob = Number(entry?.frob_norm) || 0;

        rec.hit.userData.top1Energy = top1;
        rec.hit.userData.effRank = effRank;
        rec.hit.userData.frobNorm = frob;

        const frobRatio = Math.max(0, Math.min(1, frob / svdMaxFrob));
        // Highlight intruder-prone cones (top1_energy > 0.7) in warm crimson-amber
        let intruder = smoothstepJS(0.45, 0.78, top1);
        if (effRank > 0 && effRank < 2.2 && top1 > 0.55) {
          intruder = Math.min(1.0, intruder + 0.16 * (1.0 - effRank / 2.2));
        }
        hot = intruder;

        if (frob <= 1e-8 && top1 <= 1e-8) {
          energy = 0.02;
        } else {
          energy = Math.min(1.0, 0.12 + 0.36 * Math.pow(frobRatio, 0.75) + 0.56 * Math.pow(intruder, 1.15));
        }
      } else {
        energy = Math.pow(ratio, 1.45);
        if (baMode && hasBundleSteps) {
          const aNorm = globalMaxA > 0 ? Math.min(1, (Number(aByLayer[rec.layer]) || 0) / globalMaxA) : 0;
          const bNorm = globalMaxB > 0 ? Math.min(1, (Number(bByLayer[rec.layer]) || 0) / globalMaxB) : 0;
          if (bNorm < 0.001) {
            // Step 0: B = 0, faint whisper of random A
            energy = 0.042 * Math.max(0.35, aNorm);
          } else {
            // Step 1+: B ignites in warm rose-champagne
            energy = 0.18 + 0.82 * Math.pow(bNorm, 0.52);
          }
        }
      }

      rec.targetEnergy = energy;
      rec.targetHot = hot;
    }

    energyDirty = true;
    hotDirty = true;

    // Keep active hover tooltip metrics fresh when stepping/playing/switching overlay
    if (lastHoverHit && typeof callbacks.onHover === "function") {
      callbacks.onHover(makeNodeInfo(lastHoverHit.userData));
    }
  }

  function stepEnergyInterpolation(dt) {
    if (!silkEnergyAttr || !lightEnergyAttr) return;

    // Evaluate active cascading upward thought waves (L0 -> L27)
    let hasActiveWaves = false;
    const maxLayerLag = Math.max(0, currentNumLayers - 1) * WAVE_LAYER_LAG;
    for (let w = 0; w < wavePool.length; w++) {
      const slot = wavePool[w];
      if (!slot.active) continue;
      if (simTime - (slot.startTime + maxLayerLag) > 1.35) {
        slot.active = false;
      } else {
        hasActiveWaves = true;
      }
    }

    const needEnergyUpdate = energyDirty || liveBlend > 0.0008 || hasActiveWaves || liveHadNonZeroSurge;
    const needHotUpdate = hotDirty && silkHotAttr && lightHotAttr;
    if (!needEnergyUpdate && !needHotUpdate) return;

    const k = 1 - Math.exp(-11.0 * dt);
    const kHot = 1 - Math.exp(-9.0 * dt);
    const silkArr = silkEnergyAttr.array;
    const lightArr = lightEnergyAttr.array;
    const silkHotArr = silkHotAttr ? silkHotAttr.array : null;
    const lightHotArr = lightHotAttr ? lightHotAttr.array : null;
    const silkSurgeArr = silkSurgeAttr ? silkSurgeAttr.array : null;
    const lightSurgeArr = lightSurgeAttr ? lightSurgeAttr.array : null;

    let maxDiff = 0;
    let maxHotDiff = 0;
    let anySurge = false;

    for (let i = 0; i < coneRecords.length; i++) {
      const rec = coneRecords[i];

      if (needEnergyUpdate) {
        const diff = rec.targetEnergy - rec.currentEnergy;
        const absDiff = Math.abs(diff);

        let nextE;
        if (absDiff < 0.0008) {
          nextE = rec.targetEnergy;
        } else {
          nextE = rec.currentEnergy + diff * k;
          if (absDiff > maxDiff) maxDiff = absDiff;
        }
        rec.currentEnergy = nextE;

        // Compute cascading wave surge at this cone's layer
        let surge = 0;
        if (hasActiveWaves && liveBlend > 0.0008) {
          const layerOffset = rec.layer * WAVE_LAYER_LAG;
          for (let w = 0; w < wavePool.length; w++) {
            const slot = wavePool[w];
            if (!slot.active) continue;
            const age = simTime - (slot.startTime + layerOffset);
            if (age <= 0 || age > 1.35) continue;
            const amp = slot.values[i];
            if (amp <= 0.001) continue;
            // Fast luminous ignition + silky trailing decay (normalized so peak = 1.0)
            const env = 1.53 * (1.0 - Math.exp(-age * 32.0)) * Math.exp(-age * 4.5);
            const val = amp * env;
            if (val > surge) surge = val;
          }
        }

        const scaledSurge = surge * liveBlend;
        if (scaledSurge > 0.0008) anySurge = true;

        // Blend resting ‖ΔW‖ state with live thought surge
        const dimRest = nextE * (1.0 - 0.56 * liveBlend);
        const finalE = Math.min(1.42, dimRest + scaledSurge * 1.18);

        silkArr.fill(finalE, rec.vertStart, rec.vertStart + rec.vertCount);
        lightArr[rec.starIdx] = finalE;
        lightArr.fill(finalE, rec.landingStart, rec.landingStart + rec.landingCount);

        if (silkSurgeArr && lightSurgeArr) {
          silkSurgeArr.fill(scaledSurge, rec.vertStart, rec.vertStart + rec.vertCount);
          lightSurgeArr[rec.starIdx] = scaledSurge;
          lightSurgeArr.fill(scaledSurge, rec.landingStart, rec.landingStart + rec.landingCount);
        }
      }

      if (needHotUpdate && silkHotArr && lightHotArr) {
        const hDiff = rec.targetHot - rec.currentHot;
        const absHDiff = Math.abs(hDiff);
        let nextH;
        if (absHDiff < 0.0008) {
          nextH = rec.targetHot;
        } else {
          nextH = rec.currentHot + hDiff * kHot;
          if (absHDiff > maxHotDiff) maxHotDiff = absHDiff;
        }
        rec.currentHot = nextH;

        silkHotArr.fill(nextH, rec.vertStart, rec.vertStart + rec.vertCount);
        lightHotArr[rec.starIdx] = nextH;
        lightHotArr.fill(nextH, rec.landingStart, rec.landingStart + rec.landingCount);
      }
    }

    if (needEnergyUpdate) {
      silkEnergyAttr.needsUpdate = true;
      lightEnergyAttr.needsUpdate = true;
      if (silkSurgeAttr && lightSurgeAttr && (anySurge || liveHadNonZeroSurge)) {
        silkSurgeAttr.needsUpdate = true;
        lightSurgeAttr.needsUpdate = true;
      }
      liveHadNonZeroSurge = anySurge;
      if (maxDiff < 0.0008) {
        energyDirty = false;
      }
    }

    if (needHotUpdate) {
      silkHotAttr.needsUpdate = true;
      lightHotAttr.needsUpdate = true;
      if (maxHotDiff < 0.0008) {
        hotDirty = false;
      }
    }
  }

  // -------------------------------------------------------------------------
  // Camera Presets & Vertical Layer Glide
  // -------------------------------------------------------------------------

  function setCameraPreset(presetIdx, instant = false) {
    const idx = ((Number(presetIdx) || 0) % CAM_NAMES.length + CAM_NAMES.length) % CAM_NAMES.length;
    camPreset = idx;
    userInteracting = false;
    layerGlideY = null;
    flyVel.set(0, 0, 0);

    const yFocusBase = Math.max(0, currentNumLayers - 3) * LAYER_SPACING;
    const yFocusTop = Math.max(0, currentNumLayers - 2) * LAYER_SPACING;
    const yMid = ((currentNumLayers - 1) * LAYER_SPACING) * 0.5;

    let pos;
    let target;
    if (idx === 0) {
      // Cône: signature hero angle on upper MLP silk cones
      pos = new THREE.Vector3(10.6, yFocusBase + 5.8, 12.2);
      target = new THREE.Vector3(-0.6, yFocusBase + 1.85, 0.2);
    } else if (idx === 1) {
      // Voile: frontal luminous veil
      pos = new THREE.Vector3(1.8, yFocusTop + 5.2, 19.2);
      target = new THREE.Vector3(0.0, yFocusBase + 1.6, 0.0);
    } else if (idx === 2) {
      // Strates: grazing architectural cross-section between strata
      pos = new THREE.Vector3(13.8, yFocusBase + 1.35, 6.2);
      target = new THREE.Vector3(-2.4, yFocusBase + 1.7, -1.0);
    } else {
      // Tour: monumental full 28-layer tower panorama
      pos = new THREE.Vector3(46, yMid + 12, 62);
      target = new THREE.Vector3(0, yMid, 0);
    }

    if (instant) {
      camTween = null;
      camera.position.copy(pos);
      controls.target.copy(target);
      controls.update();
    } else {
      camTween = { pos, target };
    }

    return { idx, name: CAM_NAMES[idx] };
  }

  function setLayerTarget(layerFloat) {
    const clamped = Math.max(0, Math.min(Math.max(0, currentNumLayers - 1), Number(layerFloat) || 0));
    layerGlideY = clamped * LAYER_SPACING + 1.4;
    camTween = null;
    flyVel.set(0, 0, 0);
    notifyInteract();
  }

  // -------------------------------------------------------------------------
  // Events: Orbit, Hover, Double-Click Focus, Inertial Keyboard Flight, Resize
  // -------------------------------------------------------------------------

  function onControlsStart() {
    camTween = null;
    layerGlideY = null;
    flyVel.set(0, 0, 0);
    notifyInteract();
  }
  controls.addEventListener("start", onControlsStart);

  function pickHit(e) {
    if (!hitMeshes.length) return null;
    const rect = renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    if (splitBundleB) {
      const halfW = rect.width * 0.5;
      const localX = e.clientX - rect.left;
      const isRight = localX >= halfW;
      pointer.x = ((isRight ? localX - halfW : localX) / Math.max(1, halfW)) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      camera.aspect = Math.max(1, halfW) / Math.max(1, rect.height);
      camera.updateProjectionMatrix();
    } else {
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    }
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(hitMeshes, false);
    return hits.length ? hits[0].object : null;
  }

  function onPointerMove(e) {
    const obj = pickHit(e);
    if (obj !== lastHoverHit) {
      lastHoverHit = obj;
      renderer.domElement.style.cursor = obj ? "pointer" : "";
      if (typeof callbacks.onHover === "function") {
        callbacks.onHover(obj ? makeNodeInfo(obj.userData) : null);
      }
    }
  }

  function onPointerLeave() {
    if (lastHoverHit !== null) {
      lastHoverHit = null;
      renderer.domElement.style.cursor = "";
      if (typeof callbacks.onHover === "function") {
        callbacks.onHover(null);
      }
    }
  }

  function onPointerDown(e) {
    if (e.button !== 0) return;
    pointerDownInfo = {
      x: e.clientX,
      y: e.clientY,
      pointerId: e.pointerId,
    };
  }

  function onPointerUp(e) {
    if (!pointerDownInfo || e.pointerId !== pointerDownInfo.pointerId) return;
    const dx = e.clientX - pointerDownInfo.x;
    const dy = e.clientY - pointerDownInfo.y;
    pointerDownInfo = null;
    if (dx * dx + dy * dy >= 25) return; // >= 5px drag -> orbiting, not a click

    const obj = pickHit(e);
    if (obj && typeof callbacks.onClickNode === "function") {
      callbacks.onClickNode(makeNodeInfo(obj.userData));
    }
  }

  function onPointerCancel() {
    pointerDownInfo = null;
  }

  function onDblClick(e) {
    const obj = pickHit(e);
    if (!obj) return;

    obj.getWorldPosition(_worldPos);

    // Approach gently from the current camera's horizontal azimuth so dives feel effortless
    _horizDir.set(camera.position.x - _worldPos.x, 0, camera.position.z - _worldPos.z);
    if (_horizDir.lengthSq() < 0.04) {
      _horizDir.set(3.6, 0, 4.4);
    }
    _horizDir.normalize().multiplyScalar(5.5);

    const target = _worldPos.clone().add(new THREE.Vector3(0, 1.35, 0));
    const pos = _worldPos.clone().add(new THREE.Vector3(_horizDir.x, 2.25, _horizDir.z));

    layerGlideY = null;
    flyVel.set(0, 0, 0);
    camTween = { pos, target };
    notifyInteract();

    if (typeof callbacks.onFocusNode === "function") {
      callbacks.onFocusNode(makeNodeInfo(obj.userData));
    }
  }

  function isEditableElement(el) {
    if (!el) return false;
    const tag = el.tagName || "";
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(el.isContentEditable);
  }

  function onKeyDown(e) {
    if (isEditableElement(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (FLY_KEYS.has(k)) {
      keysDown.add(k);
      camTween = null;
      layerGlideY = null;
      notifyInteract();
      if (k === " " || k.startsWith("arrow")) e.preventDefault();
    }
  }

  function onKeyUp(e) {
    keysDown.delete(e.key.toLowerCase());
  }

  function onWindowBlur() {
    keysDown.clear();
  }

  function onVisibilityChange() {
    isTabHidden = Boolean(document.hidden);
    if (!isTabHidden) {
      lastFrameTime = performance.now();
    }
  }

  function handleResize() {
    if (disposed) return;
    const w = containerEl.clientWidth || window.innerWidth || 1280;
    const h = containerEl.clientHeight || window.innerHeight || 720;
    if (w <= 0 || h <= 0) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    const pr = Math.min(window.devicePixelRatio || 1, 1.5);
    renderer.setPixelRatio(pr);
    uniforms.uPixelRatio.value = pr;
    renderer.setSize(w, h);
  }

  renderer.domElement.addEventListener("pointermove", onPointerMove);
  renderer.domElement.addEventListener("pointerleave", onPointerLeave);
  renderer.domElement.addEventListener("pointerdown", onPointerDown);
  renderer.domElement.addEventListener("pointerup", onPointerUp);
  renderer.domElement.addEventListener("pointercancel", onPointerCancel);
  renderer.domElement.addEventListener("dblclick", onDblClick);
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onWindowBlur);
  window.addEventListener("resize", handleResize);
  document.addEventListener("visibilitychange", onVisibilityChange);

  let resizeObserver = null;
  if (typeof ResizeObserver !== "undefined") {
    resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(containerEl);
  }

  // -------------------------------------------------------------------------
  // Animation Loop (capped ~40 fps / 24 ms, pauses automatically when hidden)
  // -------------------------------------------------------------------------

  function animate(now) {
    if (disposed) return;
    rafId = requestAnimationFrame(animate);

    if (isTabHidden) return;
    if (now - lastFrameTime < 24) return; // ~40 fps silky cap for cool Apple Silicon
    const dt = Math.min(0.08, lastFrameTime ? (now - lastFrameTime) / 1000 : 0.025);
    lastFrameTime = now;

    simTime += dt;
    uniforms.uTime.value = simTime;

    // Auto-relax live impulse 1.2s after the last incoming MLX activation packet
    if (liveActive && simTime - lastImpulseSimTime > LIVE_IDLE_TIMEOUT) {
      liveActive = false;
    }

    // Smoothly blend live impulse state (fast attack, silky relaxation to resting ‖ΔW‖)
    const targetLiveBlend = liveActive ? 1.0 : 0.0;
    const liveRate = liveActive ? 10.5 : 2.8;
    if (Math.abs(liveBlend - targetLiveBlend) > 0.0008) {
      liveBlend += (targetLiveBlend - liveBlend) * (1 - Math.exp(-liveRate * dt));
    } else if (liveBlend !== targetLiveBlend) {
      liveBlend = targetLiveBlend;
      energyDirty = true;
      if (!liveActive && liveBlend === 0) {
        liveRunningPeak = 0.0;
      }
    }

    // Smoothly advance phase-continuous optical pulse time (accelerates cleanly on overdrive / live surge)
    const desiredPulseSpeed = targetPulseSpeed + liveBlend * 0.75;
    currentPulseSpeed += (desiredPulseSpeed - currentPulseSpeed) * (1 - Math.exp(-7.5 * dt));
    pulseTime += dt * currentPulseSpeed;
    uniforms.uPulseTime.value = pulseTime;

    // Smoothly blend shader mode & α uniforms
    const kMode = 1 - Math.exp(-8.0 * dt);
    const targetBa = baMode ? 1.0 : 0.0;
    uniforms.uBaMode.value =
      Math.abs(uniforms.uBaMode.value - targetBa) > 0.001
        ? uniforms.uBaMode.value + (targetBa - uniforms.uBaMode.value) * kMode
        : targetBa;

    uniforms.uAlphaGain.value =
      Math.abs(uniforms.uAlphaGain.value - targetAlphaGain) > 0.001
        ? uniforms.uAlphaGain.value + (targetAlphaGain - uniforms.uAlphaGain.value) * kMode
        : targetAlphaGain;

    uniforms.uInvert.value =
      Math.abs(uniforms.uInvert.value - targetInvert) > 0.001
        ? uniforms.uInvert.value + (targetInvert - uniforms.uInvert.value) * kMode
        : targetInvert;

    const targetDiffMix = diffOverlayData ? 1.0 : 0.0;
    uniforms.uDiffMix.value =
      Math.abs(uniforms.uDiffMix.value - targetDiffMix) > 0.001
        ? uniforms.uDiffMix.value + (targetDiffMix - uniforms.uDiffMix.value) * kMode
        : targetDiffMix;

    const targetSvdMix = !diffOverlayData && svdOverlayData ? 1.0 : 0.0;
    uniforms.uSvdMix.value =
      Math.abs(uniforms.uSvdMix.value - targetSvdMix) > 0.001
        ? uniforms.uSvdMix.value + (targetSvdMix - uniforms.uSvdMix.value) * kMode
        : targetSvdMix;

    // 1) Smooth GPU attribute interpolation between training steps
    stepEnergyInterpolation(dt);

    // 2) Smooth damped camera preset / double-click glide
    if (camTween) {
      const k = 1 - Math.exp(-6.2 * dt);
      camera.position.lerp(camTween.pos, k);
      controls.target.lerp(camTween.target, k);
      if (
        camera.position.distanceTo(camTween.pos) < 0.035 &&
        controls.target.distanceTo(camTween.target) < 0.035
      ) {
        camera.position.copy(camTween.pos);
        controls.target.copy(camTween.target);
        camTween = null;
      }
    }

    // 3) Smooth vertical layer elevator glide
    if (layerGlideY !== null) {
      const k = 1 - Math.exp(-10.0 * dt);
      const nextY = controls.target.y + (layerGlideY - controls.target.y) * k;
      const dy = nextY - controls.target.y;
      controls.target.y = nextY;
      camera.position.y += dy;
      if (Math.abs(layerGlideY - controls.target.y) < 0.01) {
        const rem = layerGlideY - controls.target.y;
        controls.target.y = layerGlideY;
        camera.position.y += rem;
        layerGlideY = null;
      }
    }

    // 4) Zero-gravity inertial keyboard flight (AZERTY ZQSD + QWERTY WASD + Arrows + E/R/Space/Shift)
    const camDist = camera.position.distanceTo(controls.target);
    _wish.set(0, 0, 0);
    if (keysDown.size > 0) {
      camera.getWorldDirection(_fwd);
      _right.crossVectors(_fwd, _up);
      if (_right.lengthSq() > 1e-6) _right.normalize();

      if (keysDown.has("z") || keysDown.has("w") || keysDown.has("arrowup")) _wish.add(_fwd);
      if (keysDown.has("s") || keysDown.has("arrowdown")) _wish.sub(_fwd);
      if (keysDown.has("d") || keysDown.has("arrowright")) _wish.add(_right);
      if (keysDown.has("q") || keysDown.has("a") || keysDown.has("arrowleft")) _wish.sub(_right);
      if (keysDown.has("e") || keysDown.has(" ")) _wish.y += 0.85;
      if (keysDown.has("r") || keysDown.has("shift")) _wish.y -= 0.85;

      if (_wish.lengthSq() > 1e-6) {
        const maxSpeed = Math.max(4.5, Math.min(30.0, camDist * 0.78));
        _wish.normalize().multiplyScalar(maxSpeed);
      }
    }

    const flyRate = keysDown.size > 0 ? 9.5 : 5.6;
    const flyLerp = 1 - Math.exp(-flyRate * dt);
    flyVel.lerp(_wish, flyLerp);

    if (flyVel.lengthSq() > 1e-6) {
      camera.position.addScaledVector(flyVel, dt);
      controls.target.addScaledVector(flyVel, dt);
    } else if (keysDown.size === 0) {
      flyVel.set(0, 0, 0);
    }

    // 5) Gentle slow cinema breathing drift when idle
    if (!userInteracting && !camTween && layerGlideY === null && flyVel.lengthSq() < 1e-6) {
      driftTime += dt;
      const targetRotY = Math.sin(driftTime * 0.17) * 0.14;
      rootGroup.rotation.y += (targetRotY - rootGroup.rotation.y) * (1 - Math.exp(-2.5 * dt));
    }

    // Adaptive obsidian fog: dramatic depth up close, crystal clarity in monumental Tour view
    const tourBlend = THREE.MathUtils.clamp((camDist - 24.0) / 56.0, 0.0, 1.0);
    uniforms.uFogDensity.value = THREE.MathUtils.lerp(0.00048, 0.00016, tourBlend);

    controls.update();

    // Sync vertical layer indicator when layer changes meaningfully
    if (networkBuilt && typeof callbacks.onLayerChange === "function") {
      const curL = Math.max(
        0,
        Math.min(Math.max(0, currentNumLayers - 1), (controls.target.y - 1.4) / LAYER_SPACING)
      );
      if (Math.abs(curL - lastReportedLayer) >= 0.04) {
        lastReportedLayer = curL;
        callbacks.onLayerChange(curL);
      }
    }

    if (splitBundleB && silkGeomRef && lightGeomRef && splitSilkEnergyA && splitSilkEnergyB) {
      const w = containerEl.clientWidth || window.innerWidth;
      const h = containerEl.clientHeight || window.innerHeight;
      const halfW = Math.floor(w * 0.5);
      camera.aspect = Math.max(1, halfW) / Math.max(1, h);
      camera.updateProjectionMatrix();

      renderer.setScissorTest(true);
      // Left half: Run A
      renderer.setViewport(0, 0, halfW, h);
      renderer.setScissor(0, 0, halfW, h);
      silkGeomRef.setAttribute("aEnergy", splitSilkEnergyA);
      lightGeomRef.setAttribute("aEnergy", splitLightEnergyA);
      renderer.render(scene, camera);

      // Right half: Run B
      renderer.setViewport(halfW, 0, w - halfW, h);
      renderer.setScissor(halfW, 0, w - halfW, h);
      silkGeomRef.setAttribute("aEnergy", splitSilkEnergyB);
      lightGeomRef.setAttribute("aEnergy", splitLightEnergyB);
      renderer.render(scene, camera);

      // Restore primary attribute references cleanly
      silkGeomRef.setAttribute("aEnergy", silkEnergyAttr);
      lightGeomRef.setAttribute("aEnergy", lightEnergyAttr);
    } else {
      renderer.setScissorTest(false);
      renderer.render(scene, camera);
    }
  }

  // Position camera immediately at default preset so canvas is framed cleanly before data loads
  setCameraPreset(0, true);
  rafId = requestAnimationFrame(animate);

  // -------------------------------------------------------------------------
  // Public Controller API
  // -------------------------------------------------------------------------

  function loadData(bundle) {
    if (disposed || !bundle) return;
    currentBundle = bundle;
    computeNorms(bundle);

    const nLayers = bundle.model_ready?.num_layers || 28;
    const firstBuild = !networkBuilt;
    if (!networkBuilt || nLayers !== currentNumLayers) {
      buildNetwork(nLayers);
      setCameraPreset(camPreset, firstBuild);
    }

    const stepCount = bundle.steps?.length || 0;
    if (stepCount > 0) {
      stepIndex = stepCount - 1;
      recomputeTargetEnergies();
    } else if (diffOverlayData || svdOverlayData) {
      recomputeTargetEnergies();
    }
    if (splitBundleB) rebuildSplitBuffers();
  }

  function updateLiveData(bundle) {
    if (disposed || !bundle) return;
    currentBundle = bundle;
    computeNorms(bundle);

    const nLayers = bundle.model_ready?.num_layers || 28;
    if (!networkBuilt) {
      buildNetwork(nLayers);
      setCameraPreset(camPreset, true);
    }

    if (bundle.steps?.length) {
      stepIndex = Math.max(0, Math.min(stepIndex, bundle.steps.length - 1));
      recomputeTargetEnergies();
    }
  }

  function setStep(index) {
    if (disposed || !currentBundle || !currentBundle.steps?.length) return;
    stepIndex = Math.max(0, Math.min(Number(index) || 0, currentBundle.steps.length - 1));
    recomputeTargetEnergies();
    if (splitBundleB) rebuildSplitBuffers();
  }

  function setBAMode(enabled) {
    if (disposed) return;
    baMode = Boolean(enabled);
    recomputeTargetEnergies();
  }

  function setAlphaVisual(alphaMult) {
    if (disposed) return;
    const raw = Number(alphaMult);
    const clamped = Number.isFinite(raw) ? Math.max(-1.5, Math.min(3.0, raw)) : 1.0;
    const absA = Math.abs(clamped);

    if (absA < 0.001) {
      targetAlphaGain = 0.0;
      targetInvert = 0.0;
      targetPulseSpeed = 1.0;
      return;
    }

    // 0 -> 1 linear balance; 1 -> 2.5 intensifies glow & pulse speed (1.0x -> 1.75x)
    targetAlphaGain = absA <= 1.0 ? absA : 1.0 + (absA - 1.0) * 0.55;
    targetPulseSpeed = absA <= 1.0 ? 1.0 : 1.0 + Math.min(1.5, absA - 1.0) * 0.5;
    targetInvert = clamped < -0.001 ? 1.0 : 0.0;
  }

  function setLiveImpulse(byLayer7, active = true) {
    if (disposed) return;

    if (!active || !byLayer7) {
      liveActive = false;
      return;
    }

    if (!networkBuilt || !coneRecords.length || !wavePool.length) return;

    const layersMap = byLayer7.by_layer || byLayer7;

    // Find packet peak for smooth running normalization
    let packetMax = 0;
    for (let i = 0; i < coneRecords.length; i++) {
      const rec = coneRecords[i];
      const row = layersMap[String(rec.layer)] ?? layersMap[rec.layer];
      if (!row) continue;
      const rawVal = Array.isArray(row) ? Number(row[rec.modIdx]) : Number(row[rec.module]);
      if (rawVal > packetMax) packetMax = rawVal;
    }

    if (packetMax <= 1e-9) {
      // Zero-activation packet (e.g. α == 0): keep heartbeat timer without pushing a bright wave
      liveActive = true;
      lastImpulseSimTime = simTime;
      return;
    }

    if (liveRunningPeak <= 1e-9) {
      liveRunningPeak = packetMax;
    } else if (packetMax > liveRunningPeak) {
      liveRunningPeak = liveRunningPeak * 0.35 + packetMax * 0.65;
    } else {
      liveRunningPeak = Math.max(1e-9, liveRunningPeak * 0.96 + packetMax * 0.04);
    }

    const slot = wavePool[waveCursor];
    waveCursor = (waveCursor + 1) % wavePool.length;
    slot.active = true;
    slot.startTime = simTime;
    const vals = slot.values;

    const invPeak = 1.0 / liveRunningPeak;
    for (let i = 0; i < coneRecords.length; i++) {
      const rec = coneRecords[i];
      const row = layersMap[String(rec.layer)] ?? layersMap[rec.layer];
      if (!row) {
        vals[i] = 0;
        continue;
      }
      const rawVal = Array.isArray(row) ? Number(row[rec.modIdx]) : Number(row[rec.module]);
      if (!(rawVal > 0)) {
        vals[i] = 0;
        continue;
      }
      const norm = Math.min(1.0, rawVal * invPeak);
      vals[i] = Math.pow(norm, 0.72);
    }

    liveActive = true;
    lastImpulseSimTime = simTime;
  }

  function setDiffOverlay(diffData) {
    if (disposed) return;
    if (diffData && typeof diffData === "object") {
      diffOverlayData = diffData;
      svdOverlayData = null;
      splitBundleB = null;
      restoreSingleViewport();
    } else {
      diffOverlayData = null;
    }
    recomputeTargetEnergies();
  }

  function restoreSingleViewport() {
    const w = containerEl.clientWidth || window.innerWidth;
    const h = containerEl.clientHeight || window.innerHeight;
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, w, h);
    camera.aspect = Math.max(1, w) / Math.max(1, h);
    camera.updateProjectionMatrix();
  }

  function setSplitCompare(bundleB) {
    if (disposed) return;
    if (bundleB && typeof bundleB === "object") {
      splitBundleB = bundleB;
      diffOverlayData = null;
      svdOverlayData = null;
      rebuildSplitBuffers();
    } else {
      splitBundleB = null;
      splitSilkEnergyA = null;
      splitLightEnergyA = null;
      splitSilkEnergyB = null;
      splitLightEnergyB = null;
      restoreSingleViewport();
      recomputeTargetEnergies();
    }
  }

  function setSVDOverlay(svdData) {
    if (disposed) return;
    if (svdData && typeof svdData === "object") {
      svdOverlayData = svdData;
      diffOverlayData = null;
      splitBundleB = null;
      restoreSingleViewport();
    } else {
      svdOverlayData = null;
    }
    recomputeTargetEnergies();
  }

  function dispose() {
    if (disposed) return;
    disposed = true;

    cancelAnimationFrame(rafId);
    controls.removeEventListener("start", onControlsStart);
    renderer.domElement.removeEventListener("pointermove", onPointerMove);
    renderer.domElement.removeEventListener("pointerleave", onPointerLeave);
    renderer.domElement.removeEventListener("pointerdown", onPointerDown);
    renderer.domElement.removeEventListener("pointerup", onPointerUp);
    renderer.domElement.removeEventListener("pointercancel", onPointerCancel);
    renderer.domElement.removeEventListener("dblclick", onDblClick);
    window.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("blur", onWindowBlur);
    window.removeEventListener("resize", handleResize);
    document.removeEventListener("visibilitychange", onVisibilityChange);
    if (resizeObserver) {
      resizeObserver.disconnect();
      resizeObserver = null;
    }

    clearNetwork();
    controls.dispose();
    renderer.dispose();
    if (renderer.domElement.parentNode === containerEl) {
      containerEl.removeChild(renderer.domElement);
    }
  }

  return {
    loadData,
    updateLiveData,
    setStep,
    setBAMode,
    setCameraPreset,
    setLayerTarget,
    setAlphaVisual,
    setLiveImpulse,
    setDiffOverlay,
    setSplitCompare,
    setSVDOverlay,
    dispose,
  };
}
