// Reconocedor de dibujos: CNN pequeña (entrenada en training/train.py) ejecutada en JS puro.
//   entrada: trazos → imagen 28x28   salida: probabilidad por clase

const S = 4; // se dibuja a 4x y se reduce promediando (igual que en prepare_data.py)
const N = 28 * S;
const BOX = 22 * S;
export const LINE_WIDTH_28 = 2.6;

// ---------------------------------------------------------------- Carga del modelo
function f16(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

export function buildModel(meta, buffer) {
  const half = new Uint16Array(buffer);
  const W = {};
  for (const l of meta.layers) {
    const n = l.shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(n);
    for (let i = 0; i < n; i++) data[i] = f16(half[l.offset + i]);
    W[l.name] = { shape: l.shape, data };
  }
  return { classes: meta.classes, predict: (x) => forward(W, x) };
}

export async function loadRecognizer(base = "model/") {
  const [meta, buffer] = await Promise.all([
    fetch(`${base}recognizer.json`).then((r) => r.json()),
    fetch(`${base}recognizer.bin`).then((r) => r.arrayBuffer()),
  ]);
  return buildModel(meta, buffer);
}

// ---------------------------------------------------------------- Red neuronal
// Convolución 3x3 con padding 1 + ReLU. x: [cin, h, w]
function conv3x3Relu(x, cin, h, w, weight, bias) {
  const cout = bias.length;
  const out = new Float32Array(cout * h * w);
  for (let o = 0; o < cout; o++) {
    for (let y = 0; y < h; y++) {
      for (let xx = 0; xx < w; xx++) {
        let s = bias[o];
        for (let c = 0; c < cin; c++) {
          const wb = (o * cin + c) * 9;
          const xb = c * h * w;
          for (let ky = -1; ky <= 1; ky++) {
            const yy = y + ky;
            if (yy < 0 || yy >= h) continue;
            for (let kx = -1; kx <= 1; kx++) {
              const xk = xx + kx;
              if (xk < 0 || xk >= w) continue;
              s += weight[wb + (ky + 1) * 3 + (kx + 1)] * x[xb + yy * w + xk];
            }
          }
        }
        out[(o * h + y) * w + xx] = s > 0 ? s : 0;
      }
    }
  }
  return out;
}

// Max-pooling 2x2 (redondeo hacia abajo, como PyTorch).
function maxPool(x, c, h, w) {
  const h2 = h >> 1;
  const w2 = w >> 1;
  const out = new Float32Array(c * h2 * w2);
  for (let k = 0; k < c; k++) {
    for (let y = 0; y < h2; y++) {
      for (let xx = 0; xx < w2; xx++) {
        const b = k * h * w + 2 * y * w + 2 * xx;
        out[(k * h2 + y) * w2 + xx] = Math.max(x[b], x[b + 1], x[b + w], x[b + w + 1]);
      }
    }
  }
  return out;
}

function dense(x, weight, bias, relu) {
  const n = bias.length;
  const m = x.length;
  const out = new Float32Array(n);
  for (let o = 0; o < n; o++) {
    let s = bias[o];
    const b = o * m;
    for (let i = 0; i < m; i++) s += weight[b + i] * x[i];
    out[o] = relu && s < 0 ? 0 : s;
  }
  return out;
}

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

function forward(W, input) {
  let x = input;
  let c = 1;
  let size = 28;
  for (let i = 1; i <= 3; i++) {
    const w = W[`conv${i}.w`];
    x = conv3x3Relu(x, c, size, size, w.data, W[`conv${i}.b`].data);
    c = w.shape[0];
    x = maxPool(x, c, size, size);
    size >>= 1;
  }
  x = dense(x, W["fc1.w"].data, W["fc1.b"].data, true);
  x = dense(x, W["fc2.w"].data, W["fc2.b"].data, false);
  return Array.from(softmax(x));
}

// ---------------------------------------------------------------- Trazos → imagen 28x28
export function bounds(strokes) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const st of strokes) {
    for (const p of st) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
  }
  return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY, cx: (minX + maxX) / 2, cy: (minY + maxY) / 2 };
}

let rasterCanvas = null;

export function rasterize(strokes, lw28 = LINE_WIDTH_28) {
  const b = bounds(strokes);
  const w = Math.max(b.w, 1e-6);
  const h = Math.max(b.h, 1e-6);
  const scale = BOX / Math.max(w, h);
  const ox = (N - w * scale) / 2 - b.minX * scale;
  const oy = (N - h * scale) / 2 - b.minY * scale;

  rasterCanvas ??= Object.assign(document.createElement("canvas"), { width: N, height: N });
  const ctx = rasterCanvas.getContext("2d", { willReadFrequently: true });
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, N, N);
  ctx.strokeStyle = ctx.fillStyle = "#fff";
  ctx.lineWidth = lw28 * S;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const st of strokes) {
    const pts = st.map((p) => ({ x: p.x * scale + ox, y: p.y * scale + oy }));
    ctx.beginPath();
    if (pts.length === 1) {
      ctx.arc(pts[0].x, pts[0].y, ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    ctx.moveTo(pts[0].x, pts[0].y);
    for (const p of pts.slice(1)) ctx.lineTo(p.x, p.y);
    ctx.stroke();
  }

  const px = ctx.getImageData(0, 0, N, N).data;
  const out = new Float32Array(28 * 28);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      let s = 0;
      for (let dy = 0; dy < S; dy++) {
        for (let dx = 0; dx < S; dx++) s += px[((y * S + dy) * N + x * S + dx) * 4];
      }
      out[y * 28 + x] = s / (S * S * 255);
    }
  }
  return out;
}

export function topK(probs, classes, k = 3) {
  return probs
    .map((p, i) => ({ p, cls: classes[i] }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}
