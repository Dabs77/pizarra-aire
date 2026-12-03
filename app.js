// Pizarra en el aire — dibuja con el dedo índice usando hand tracking (MediaPipe).
import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { loadRecognizer, rasterize, topK, bounds } from "./recognizer.js";
import { beautify } from "./shapes.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// ---------------------------------------------------------------- Config
const COLORS = ["#111111", "#e63946", "#1d4ed8", "#16a34a", "#f59e0b", "#8b5cf6", "#ffffff"];
const SIZES = [4, 9, 18];
const ERASER_SIZE = 44; // borrador de la barra
const PALM_ERASER_SIZE = 80; // borrador con la mano abierta
const DWELL_MS = 650; // tiempo apuntando a un botón para activarlo
const STABLE_FRAMES = { draw: 2, hover: 3, pause: 4, erase: 7 }; // anti-parpadeo
const BOARD_BG = "#fbfbf8";
const VIDEO_OPACITY = 0.85; // igual que en style.css

// Colores por dedo para el panel de seguimiento
const FINGERS = [
  { key: "thumb", name: "Pulgar", color: "#f87171", chain: [0, 1, 2, 3, 4] },
  { key: "index", name: "Índice", color: "#fbbf24", chain: [0, 5, 6, 7, 8] },
  { key: "middle", name: "Medio", color: "#34d399", chain: [9, 10, 11, 12] },
  { key: "ring", name: "Anular", color: "#60a5fa", chain: [13, 14, 15, 16] },
  { key: "pinky", name: "Meñique", color: "#c084fc", chain: [0, 17, 18, 19, 20] },
];
const PALM_CHAIN = [5, 9, 13, 17];

// Reconocimiento de dibujos
const RECOGNIZE_IDLE_MS = 1100; // tiempo sin dibujar para considerar el dibujo terminado
const CONVERT_MIN = 0.55; // confianza mínima para reemplazar el dibujo
const SURE_MIN = 0.4; // por debajo de esto se muestra como duda

// ---------------------------------------------------------------- DOM
const $ = (s) => document.querySelector(s);
const stage = $("#stage");
const video = $("#video");
const board = $("#board");
const overlay = $("#overlay");
const bctx = board.getContext("2d");
const octx = overlay.getContext("2d");
const modeEl = $("#mode");
const fpsEl = $("#fps");
const panelEl = $("#panel");
const handCam = $("#handCam");
const pctx = handCam.getContext("2d");
const panelGestureEl = $("#panelGesture");

// ---------------------------------------------------------------- Estado
const state = {
  color: COLORS[0],
  size: SIZES[1],
  tool: "pen", // "pen" | "eraser"
  showCamera: true,
  showPanel: true,
  strokes: [],
  current: null,
  lastCleared: null,
  recognizeOn: true,
  convertOn: true,
  group: [], // trazos del dibujo que se está haciendo (aún sin reconocer)
  lastPenEnd: 0,
};

let recognizer = null;

let W = 0;
let H = 0;
let DPR = 1;
let landmarker = null;

// ---------------------------------------------------------------- Filtro One Euro (suaviza el temblor sin agregar mucho retraso)
class OneEuro {
  constructor(minCutoff = 1.0, beta = 0.012, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.reset();
  }
  reset() {
    this.x = null;
    this.dx = 0;
    this.t = 0;
  }
  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(x, t) {
    if (this.x === null) {
      this.x = x;
      this.t = t;
      return x;
    }
    const dt = Math.max(t - this.t, 1e-3);
    this.t = t;
    const dx = (x - this.x) / dt;
    this.dx += OneEuro.alpha(this.dCutoff, dt) * (dx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += OneEuro.alpha(cutoff, dt) * (x - this.x);
    return this.x;
  }
}

class PointFilter {
  constructor() {
    this.fx = new OneEuro();
    this.fy = new OneEuro();
  }
  reset() {
    this.fx.reset();
    this.fy.reset();
  }
  filter(p, t) {
    return { x: this.fx.filter(p.x, t), y: this.fy.filter(p.y, t) };
  }
}

const tipFilter = new PointFilter();
const palmFilter = new PointFilter();

// ---------------------------------------------------------------- Lienzo
function resize() {
  W = window.innerWidth;
  H = window.innerHeight;
  DPR = window.devicePixelRatio || 1;
  for (const c of [board, overlay]) {
    c.width = Math.round(W * DPR);
    c.height = Math.round(H * DPR);
  }
  bctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  octx.setTransform(DPR, 0, 0, DPR, 0, 0);
  sizePanel();
  redraw();
}

function sizePanel() {
  const cssW = handCam.clientWidth || 300;
  const aspect = video.videoWidth ? video.videoWidth / video.videoHeight : 16 / 9;
  handCam.style.aspectRatio = `${aspect}`;
  handCam.width = Math.round(cssW * DPR);
  handCam.height = Math.round((cssW / aspect) * DPR);
}

const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

function applyStyle(ctx, s) {
  ctx.globalCompositeOperation = s.erase ? "destination-out" : "source-over";
  ctx.strokeStyle = s.color;
  ctx.fillStyle = s.color;
  ctx.lineWidth = s.size;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

// Dibuja el tramo que termina en el punto i (curvas cuadráticas entre puntos medios).
function drawSegment(ctx, s, i) {
  const pts = s.points;
  applyStyle(ctx, s);
  if (i === 0) {
    ctx.beginPath();
    ctx.arc(pts[0].x, pts[0].y, s.size / 2, 0, Math.PI * 2);
    ctx.fill();
  } else {
    const p1 = pts[i - 1];
    const p2 = pts[i];
    const m1 = i === 1 ? p1 : mid(pts[i - 2], p1);
    const m2 = mid(p1, p2);
    ctx.beginPath();
    ctx.moveTo(m1.x, m1.y);
    ctx.quadraticCurveTo(p1.x, p1.y, m2.x, m2.y);
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
}

// Cierra el último medio tramo del trazo.
function drawTail(ctx, s) {
  const pts = s.points;
  const n = pts.length;
  if (n < 2) return;
  applyStyle(ctx, s);
  const m = mid(pts[n - 2], pts[n - 1]);
  ctx.beginPath();
  ctx.moveTo(m.x, m.y);
  ctx.lineTo(pts[n - 1].x, pts[n - 1].y);
  ctx.stroke();
  ctx.globalCompositeOperation = "source-over";
}

function drawStroke(ctx, s, finished = true) {
  if (s.sharp) {
    applyStyle(ctx, s);
    ctx.beginPath();
    s.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    if (s.closed) ctx.closePath();
    ctx.stroke();
    ctx.globalCompositeOperation = "source-over";
    return;
  }
  for (let i = 0; i < s.points.length; i++) drawSegment(ctx, s, i);
  if (finished) drawTail(ctx, s);
}

function drawItem(ctx, it) {
  if (it.type === "converted") return drawItem(ctx, it.shape);
  if (it.type === "text") {
    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = it.color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `${it.bold ? "700 " : ""}${Math.round(it.size)}px "Segoe UI", system-ui, "Apple Color Emoji", "Noto Color Emoji", sans-serif`;
    ctx.fillText(it.text, it.x, it.y);
    ctx.restore();
    return;
  }
  drawStroke(ctx, it);
}

function redraw() {
  bctx.clearRect(0, 0, W, H);
  for (const it of state.strokes) drawItem(bctx, it);
  if (state.current) drawStroke(bctx, state.current, false);
}

function brushFor(kind) {
  if (kind === "palm") return { erase: true, size: PALM_ERASER_SIZE, color: "#000" };
  if (state.tool === "eraser") return { erase: true, size: ERASER_SIZE, color: "#000" };
  return { erase: false, size: state.size, color: state.color };
}

function addPoint(p, kind) {
  const brush = brushFor(kind);
  const cur = state.current;
  if (!cur || cur.kind !== kind || cur.erase !== brush.erase) {
    endStroke();
    state.current = { ...brush, kind, points: [] };
  }
  const s = state.current;
  const last = s.points[s.points.length - 1];
  if (last && Math.hypot(p.x - last.x, p.y - last.y) < 1.5) return;
  s.points.push({ x: p.x, y: p.y });
  drawSegment(bctx, s, s.points.length - 1);
}

function endStroke() {
  const s = state.current;
  if (!s) return;
  drawTail(bctx, s);
  if (s.points.length) state.strokes.push(s);
  state.current = null;
  state.lastCleared = null;
  if (s.erase) state.group = []; // si se borra, no se reconoce el dibujo a medias
  else if (s.points.length) {
    state.group.push(s);
    state.lastPenEnd = performance.now();
  }
}

// ---------------------------------------------------------------- Reconocimiento
const chipEl = $("#recogChip");
const recogBarsEl = $("#recogBars");
let chipTimer = 0;

function showChip(html, b) {
  chipEl.innerHTML = html;
  chipEl.style.left = `${Math.min(Math.max(b.cx, 120), W - 120)}px`;
  chipEl.style.top = `${Math.max(b.minY - 16, 100)}px`;
  chipEl.classList.add("show");
  clearTimeout(chipTimer);
  chipTimer = setTimeout(() => chipEl.classList.remove("show"), 3200);
}

function showBars(top) {
  recogBarsEl.innerHTML = top
    .map(
      ({ p, cls }) => `<div class="bar"><span>${cls.emoji} ${cls.label}</span><b>${Math.round(p * 100)}%</b>
        <i style="width:${(p * 100).toFixed(1)}%"></i></div>`,
    )
    .join("");
}

function recognizeGroup() {
  const group = state.group;
  state.group = [];
  const strokes = group.map((s) => s.points);
  const b = bounds(strokes);
  if (Math.max(b.w, b.h) < 25) return; // un punto o garabato muy pequeño

  const top = topK(recognizer.predict(rasterize(strokes)), recognizer.classes, 3);
  const [best, second] = top;
  showBars(top);

  if (best.p < SURE_MIN) {
    showChip(`🤔 ¿${best.cls.label} o ${second.cls.label}?`, b);
    return;
  }
  showChip(`${best.cls.emoji} <b>${best.cls.label}</b> · ${Math.round(best.p * 100)}%`, b);

  if (!state.convertOn || best.p < CONVERT_MIN) return;
  const shape = beautify(best.cls, group);
  if (!shape) return;
  const set = new Set(group);
  state.strokes = state.strokes.filter((it) => !set.has(it));
  state.strokes.push({ type: "converted", shape, originals: group, label: best.cls.label });
  redraw();
}

setInterval(() => {
  if (!recognizer || !state.recognizeOn || !state.group.length || state.current) return;
  if (performance.now() - state.lastPenEnd < RECOGNIZE_IDLE_MS) return;
  recognizeGroup();
}, 120);

// ---------------------------------------------------------------- Acciones
function undo() {
  endStroke();
  state.group = [];
  const last = state.strokes.pop();
  if (last && last.type === "converted") state.strokes.push(...last.originals); // deshacer la conversión
  else if (!last && state.lastCleared) state.strokes = state.lastCleared;
  state.lastCleared = null;
  redraw();
}

function clearBoard() {
  endStroke();
  if (!state.strokes.length) return;
  state.lastCleared = state.strokes; // se puede recuperar con deshacer
  state.strokes = [];
  state.group = [];
  redraw();
}

function applyCamera() {
  stage.classList.toggle("camera", state.showCamera);
  $('[data-action="background"]').classList.toggle("active", state.showCamera);
}

function toggleCamera() {
  state.showCamera = !state.showCamera;
  applyCamera();
}

function applyPanel() {
  panelEl.classList.toggle("hidden", !state.showPanel);
  $('[data-action="panel"]').classList.toggle("active", state.showPanel);
  if (state.showPanel) sizePanel();
}

function togglePanel() {
  state.showPanel = !state.showPanel;
  applyPanel();
}

function save() {
  const c = document.createElement("canvas");
  c.width = board.width;
  c.height = board.height;
  const x = c.getContext("2d");
  x.fillStyle = BOARD_BG;
  x.fillRect(0, 0, c.width, c.height);
  if (state.showCamera && video.videoWidth) {
    const s = Math.max(c.width / video.videoWidth, c.height / video.videoHeight);
    const dw = video.videoWidth * s;
    const dh = video.videoHeight * s;
    x.save();
    x.globalAlpha = VIDEO_OPACITY;
    x.translate(c.width, 0);
    x.scale(-1, 1);
    x.drawImage(video, (c.width - dw) / 2, (c.height - dh) / 2, dw, dh);
    x.restore();
  }
  x.drawImage(board, 0, 0);
  const a = document.createElement("a");
  a.download = `pizarra-${new Date().toISOString().replace(/[:.]/g, "-")}.png`;
  a.href = c.toDataURL("image/png");
  a.click();
}

// ---------------------------------------------------------------- Barra de herramientas
function makeButton(parent, cls, title, onClick) {
  const b = document.createElement("button");
  b.className = `tool ${cls}`;
  b.title = title;
  b.addEventListener("click", onClick);
  parent.appendChild(b);
  return b;
}

function setActive(selector, el) {
  document.querySelectorAll(selector).forEach((b) => b.classList.toggle("active", b === el));
}

function buildToolbar() {
  const colors = $("#colors");
  COLORS.forEach((c, i) => {
    const b = makeButton(colors, "color", `Color ${c}`, () => {
      state.color = c;
      state.tool = "pen";
      setActive(".tool.color", b);
      $('[data-action="eraser"]').classList.remove("active");
    });
    b.style.setProperty("--c", c);
    if (i === 0) b.classList.add("active");
  });

  const sizes = $("#sizes");
  SIZES.forEach((sz, i) => {
    const b = makeButton(sizes, "size", `Grosor ${sz}px`, () => {
      state.size = sz;
      setActive(".tool.size", b);
    });
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.width = dot.style.height = `${Math.max(6, sz * 1.3)}px`;
    b.appendChild(dot);
    if (i === 1) b.classList.add("active");
  });

  const actions = {
    eraser: (b) => {
      state.tool = state.tool === "eraser" ? "pen" : "eraser";
      b.classList.toggle("active", state.tool === "eraser");
    },
    undo,
    clear: clearBoard,
    background: toggleCamera,
    panel: togglePanel,
    recognize: (b) => {
      state.recognizeOn = !state.recognizeOn;
      state.group = [];
      b.classList.toggle("active", state.recognizeOn);
    },
    convert: (b) => {
      state.convertOn = !state.convertOn;
      b.classList.toggle("active", state.convertOn);
    },
    save,
  };
  document.querySelectorAll("[data-action]").forEach((b) => {
    b.addEventListener("click", () => actions[b.dataset.action](b));
  });

  document.querySelectorAll(".tool").forEach((b) => {
    const ring = document.createElement("span");
    ring.className = "ring";
    b.appendChild(ring);
  });

  const fingersEl = $("#fingers");
  for (const f of FINGERS) {
    const el = document.createElement("div");
    el.className = "finger";
    el.id = `finger-${f.key}`;
    el.textContent = f.name;
    el.style.setProperty("--c", f.color);
    fingersEl.appendChild(el);
  }

  applyCamera();
  applyPanel();
  $('[data-action="recognize"]').classList.toggle("active", state.recognizeOn);
  $('[data-action="convert"]').classList.toggle("active", state.convertOn);
}

const toolbarEl = $("#toolbar");

function hitToolbar(p, pad = 6) {
  const r = toolbarEl.getBoundingClientRect();
  if (p.x < r.left - pad || p.x > r.right + pad || p.y < r.top - pad || p.y > r.bottom + pad) {
    return { overBar: false, button: null };
  }
  for (const b of toolbarEl.querySelectorAll(".tool")) {
    const br = b.getBoundingClientRect();
    if (p.x >= br.left - pad && p.x <= br.right + pad && p.y >= br.top - pad && p.y <= br.bottom + pad) {
      return { overBar: true, button: b };
    }
  }
  return { overBar: true, button: null };
}

// "Click" con la mano: mantener el dedo sobre un botón DWELL_MS.
let dwell = { el: null, start: 0, fired: false };

function updateDwell(el, now) {
  if (el !== dwell.el) {
    if (dwell.el) {
      dwell.el.classList.remove("hover");
      dwell.el.style.setProperty("--p", 0);
    }
    dwell = { el, start: now, fired: false };
    if (el) el.classList.add("hover");
  }
  if (!el || dwell.fired) return;
  const p = Math.min(1, (now - dwell.start) / DWELL_MS);
  el.style.setProperty("--p", p);
  if (p >= 1) {
    dwell.fired = true;
    el.style.setProperty("--p", 0);
    el.click();
  }
}

// ---------------------------------------------------------------- Gestos
function toScreen(lm) {
  // Igual que object-fit: cover + espejo horizontal del <video>.
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const s = Math.max(W / vw, H / vh);
  const dw = vw * s;
  const dh = vh * s;
  return { x: W - (lm.x * dw + (W - dw) / 2), y: lm.y * dh + (H - dh) / 2 };
}

function fingerStates(lm) {
  const aspect = video.videoWidth / video.videoHeight;
  const d = (a, b) => Math.hypot((lm[a].x - lm[b].x) * aspect, lm[a].y - lm[b].y);
  // Un dedo está extendido si la punta está bastante más lejos de la muñeca que la articulación media.
  const ext = (tip, pip) => d(tip, 0) > d(pip, 0) * 1.12;
  return {
    // Pulgar: la punta se aleja de la base del dedo medio más que su articulación (solo informativo).
    thumb: d(4, 9) > d(3, 9) * 1.1,
    index: ext(8, 6),
    middle: ext(12, 10),
    ring: ext(16, 14),
    pinky: ext(20, 18),
  };
}

function classify(f) {
  const n = f.index + f.middle + f.ring + f.pinky;
  if (n >= 4) return "erase";
  if (n === 0) return "pause";
  if (f.index && !f.middle && !f.ring && !f.pinky) return "draw";
  return "hover";
}

function palmCenter(lm) {
  const ids = [0, 5, 9, 13, 17];
  const p = { x: 0, y: 0 };
  for (const i of ids) {
    p.x += lm[i].x / ids.length;
    p.y += lm[i].y / ids.length;
  }
  return p;
}

const MODE_LABEL = {
  none: "✋ Muestra tu mano a la cámara",
  draw: "☝️ Dibujando",
  hover: "✌️ Moviendo",
  erase: "🖐️ Borrando",
  pause: "✊ Pausa",
};

let gesture = "none";
let rawGesture = null;
let rawCount = 0;

function setGesture(g) {
  if (g === gesture) return;
  gesture = g;
  endStroke();
  modeEl.textContent = MODE_LABEL[g];
  panelGestureEl.textContent = g === "none" ? "✋ Sin mano" : MODE_LABEL[g];
}

function handLost() {
  rawGesture = null;
  rawCount = 0;
  setGesture("none");
  tipFilter.reset();
  palmFilter.reset();
  updateDwell(null, 0);
}

// ---------------------------------------------------------------- Overlay (cursor + esqueleto)
function drawOverlay(lm, tip, palm) {
  octx.clearRect(0, 0, W, H);
  if (!lm) return;

  // Esqueleto de la mano (tenue)
  const pts = lm.map(toScreen);
  octx.lineWidth = 2;
  octx.strokeStyle = state.showCamera ? "rgba(255,255,255,0.55)" : "rgba(0,0,0,0.12)";
  octx.beginPath();
  for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
    octx.moveTo(pts[start].x, pts[start].y);
    octx.lineTo(pts[end].x, pts[end].y);
  }
  octx.stroke();

  // Cursor
  octx.lineWidth = 2.5;
  if (gesture === "erase") {
    octx.strokeStyle = "#ef4444";
    octx.setLineDash([6, 6]);
    octx.beginPath();
    octx.arc(palm.x, palm.y, PALM_ERASER_SIZE / 2, 0, Math.PI * 2);
    octx.stroke();
    octx.setLineDash([]);
    return;
  }

  const eraserTool = state.tool === "eraser";
  const r = eraserTool ? ERASER_SIZE / 2 : Math.max(state.size / 2, 4);
  octx.beginPath();
  octx.arc(tip.x, tip.y, r + (gesture === "draw" ? 0 : 6), 0, Math.PI * 2);
  if (gesture === "draw" && !eraserTool) {
    octx.fillStyle = state.color;
    octx.fill();
    octx.strokeStyle = state.color === "#ffffff" ? "#111" : "#fff";
  } else {
    octx.strokeStyle = gesture === "pause" ? "#9ca3af" : eraserTool ? "#ef4444" : state.color;
  }
  octx.stroke();
}

// ---------------------------------------------------------------- Panel lateral: video + esqueleto completo
function drawPanel(lm, fingers) {
  if (!state.showPanel) return;
  const w = handCam.width;
  const h = handCam.height;
  pctx.setTransform(1, 0, 0, 1, 0, 0);
  pctx.save();
  pctx.translate(w, 0);
  pctx.scale(-1, 1);
  pctx.drawImage(video, 0, 0, w, h);
  pctx.restore();
  pctx.fillStyle = "rgba(0,0,0,0.3)";
  pctx.fillRect(0, 0, w, h);

  for (const f of FINGERS) {
    document.getElementById(`finger-${f.key}`).classList.toggle("on", !!(fingers && fingers[f.key]));
  }

  if (!lm) {
    pctx.fillStyle = "rgba(255,255,255,0.8)";
    pctx.font = `${Math.round(14 * DPR)}px system-ui, sans-serif`;
    pctx.textAlign = "center";
    pctx.fillText("Sin mano detectada", w / 2, h / 2);
    return;
  }

  const P = lm.map((p) => ({ x: (1 - p.x) * w, y: p.y * h }));
  const lw = Math.max(2, w / 110);
  pctx.lineCap = "round";
  pctx.lineJoin = "round";

  const chain = (ids, color, width) => {
    pctx.strokeStyle = color;
    pctx.lineWidth = width;
    pctx.beginPath();
    pctx.moveTo(P[ids[0]].x, P[ids[0]].y);
    for (const i of ids.slice(1)) pctx.lineTo(P[i].x, P[i].y);
    pctx.stroke();
  };

  chain(PALM_CHAIN, "rgba(255,255,255,0.85)", lw);
  for (const f of FINGERS) chain(f.chain, f.color, fingers[f.key] ? lw * 1.4 : lw * 0.8);

  // Articulaciones
  const colorOf = (i) => (i === 0 ? "#fff" : FINGERS[Math.min(4, Math.floor((i - 1) / 4))].color);
  P.forEach((p, i) => {
    const isTip = [4, 8, 12, 16, 20].includes(i);
    pctx.beginPath();
    pctx.arc(p.x, p.y, isTip ? lw * 1.9 : lw * 1.2, 0, Math.PI * 2);
    pctx.fillStyle = isTip ? colorOf(i) : "#fff";
    pctx.fill();
    pctx.lineWidth = lw * 0.5;
    pctx.strokeStyle = "rgba(0,0,0,0.6)";
    pctx.stroke();
  });

  // Marca el punto que controla el lápiz (índice) o el borrador (palma)
  const target = gesture === "erase" ? palmCenter(lm) : lm[8];
  const t = { x: (1 - target.x) * w, y: target.y * h };
  pctx.beginPath();
  pctx.arc(t.x, t.y, lw * (gesture === "erase" ? 6 : 3.5), 0, Math.PI * 2);
  pctx.lineWidth = lw * 0.8;
  pctx.strokeStyle = gesture === "erase" ? "#ef4444" : gesture === "draw" ? "#22c55e" : "#e5e7eb";
  pctx.stroke();
}

// ---------------------------------------------------------------- Bucle principal
let lastVideoTime = -1;
let frames = 0;
let fpsT0 = performance.now();

function loop(now) {
  requestAnimationFrame(loop);
  if (!landmarker || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  const res = landmarker.detectForVideo(video, now);

  frames++;
  if (now - fpsT0 > 1000) {
    fpsEl.textContent = `${Math.round((frames * 1000) / (now - fpsT0))} fps`;
    frames = 0;
    fpsT0 = now;
  }

  const lm = res.landmarks && res.landmarks[0];
  if (!lm) {
    handLost();
    drawOverlay(null);
    drawPanel(null, null);
    return;
  }

  // Gesto con histéresis: debe repetirse varios frames antes de cambiar.
  const fingers = fingerStates(lm);
  const g = classify(fingers);
  if (g === rawGesture) rawCount++;
  else {
    rawGesture = g;
    rawCount = 1;
  }
  if (g !== gesture && rawCount >= STABLE_FRAMES[g]) setGesture(g);

  const t = now / 1000;
  const tip = tipFilter.filter(toScreen(lm[8]), t);
  const palm = palmFilter.filter(toScreen(palmCenter(lm)), t);

  const hit = hitToolbar(tip);
  const pointing = gesture === "draw" || gesture === "hover";
  updateDwell(pointing ? hit.button : null, now);

  if (gesture === "draw" && !hit.overBar) addPoint(tip, "tip");
  else if (gesture === "erase") addPoint(palm, "palm");
  else endStroke();

  drawOverlay(lm, tip, palm);
  drawPanel(lm, fingers);
}

// ---------------------------------------------------------------- Arranque
async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.5,
  });
  try {
    return await HandLandmarker.createFromOptions(fileset, opts("GPU"));
  } catch (e) {
    console.warn("GPU no disponible, usando CPU", e);
    return HandLandmarker.createFromOptions(fileset, opts("CPU"));
  }
}

const landmarkerReady = createLandmarker()
  .then((l) => {
    landmarker = l;
    return l;
  })
  .catch((e) => {
    $("#error").textContent = `No se pudo cargar el modelo: ${e.message}`;
    throw e;
  });

async function start() {
  const btn = $("#startBtn");
  const err = $("#error");
  btn.disabled = true;
  btn.textContent = "Iniciando…";
  err.textContent = "";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    sizePanel();
    await landmarkerReady;
    $("#start").classList.add("hidden");
    modeEl.textContent = MODE_LABEL.none;
    panelGestureEl.textContent = "✋ Sin mano";
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    err.textContent =
      e.name === "NotAllowedError"
        ? "Permiso de cámara denegado. Habilítalo en el navegador y recarga."
        : e.name === "NotFoundError"
          ? "No se encontró ninguna cámara."
          : `Error: ${e.message}`;
    btn.disabled = false;
    btn.textContent = "Reintentar";
  }
}

// ---------------------------------------------------------------- Ratón (para probar sin cámara)
board.addEventListener("pointerdown", (e) => {
  board.setPointerCapture(e.pointerId);
  addPoint({ x: e.clientX, y: e.clientY }, "mouse");
});
board.addEventListener("pointermove", (e) => {
  if (e.buttons) addPoint({ x: e.clientX, y: e.clientY }, "mouse");
});
board.addEventListener("pointerup", endStroke);

// ---------------------------------------------------------------- Teclado
window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "z") undo();
  else if (k === "c") clearBoard();
  else if (k === "s") {
    e.preventDefault();
    save();
  } else if (k === "b") toggleCamera();
  else if (k === "e") $('[data-action="eraser"]').click();
  else if (k === "h") $("#help").classList.toggle("hidden");
  else if (k === "k") togglePanel();
  else if (k === "r") $('[data-action="recognize"]').click();
  else if (k === "t") $('[data-action="convert"]').click();
});

loadRecognizer()
  .then((r) => {
    recognizer = r;
  })
  .catch((e) => console.warn("No se pudo cargar el reconocedor de dibujos", e));

window.addEventListener("resize", resize);
$("#startBtn").addEventListener("click", start);
buildToolbar();
resize();
