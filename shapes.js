// Convierte un dibujo reconocido en su versión "limpia": figura perfecta, número o emoji.
import { bounds } from "./recognizer.js";

const TAU = Math.PI * 2;

function regularPolygon(cx, cy, r, sides, rotation) {
  const pts = [];
  for (let i = 0; i < sides; i++) {
    const a = rotation + (i * TAU) / sides;
    pts.push({ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) });
  }
  return pts;
}

function ellipse(cx, cy, rx, ry) {
  const pts = [];
  for (let i = 0; i < 96; i++) {
    const a = (i * TAU) / 96;
    pts.push({ x: cx + rx * Math.cos(a), y: cy + ry * Math.sin(a) });
  }
  return pts;
}

function star(cx, cy, R) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 ? R * 0.42 : R;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    pts.push({ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) });
  }
  return pts;
}

function convexHull(points) {
  const p = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const pt of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], pt) <= 0) lower.pop();
    lower.push(pt);
  }
  const upper = [];
  for (const pt of p.reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], pt) <= 0) upper.pop();
    upper.push(pt);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

// Triángulo de área máxima con vértices en la envolvente convexa.
function bestTriangle(points) {
  const hull = convexHull(points);
  if (hull.length < 3) return null;
  let best = null;
  let bestArea = -1;
  for (let i = 0; i < hull.length; i++) {
    for (let j = i + 1; j < hull.length; j++) {
      for (let k = j + 1; k < hull.length; k++) {
        const [a, b, c] = [hull[i], hull[j], hull[k]];
        const area = Math.abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
        if (area > bestArea) {
          bestArea = area;
          best = [a, b, c];
        }
      }
    }
  }
  return best;
}

// Extremos del dibujo sobre su eje principal.
function lineEnds(points) {
  const n = points.length;
  const mx = points.reduce((s, p) => s + p.x, 0) / n;
  const my = points.reduce((s, p) => s + p.y, 0) / n;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (const p of points) {
    sxx += (p.x - mx) ** 2;
    syy += (p.y - my) ** 2;
    sxy += (p.x - mx) * (p.y - my);
  }
  const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const d = { x: Math.cos(ang), y: Math.sin(ang) };
  let lo = Infinity;
  let hi = -Infinity;
  for (const p of points) {
    const t = (p.x - mx) * d.x + (p.y - my) * d.y;
    lo = Math.min(lo, t);
    hi = Math.max(hi, t);
  }
  return [
    { x: mx + d.x * lo, y: my + d.y * lo },
    { x: mx + d.x * hi, y: my + d.y * hi },
  ];
}

// Muestrea el contorno para que el filtro de suavizado no redondee esquinas.
const polygon = (pts, style, closed = true) => ({ ...style, kind: "shape", erase: false, sharp: true, closed, points: pts });

/**
 * @param cls    clase reconocida ({id, kind, emoji})
 * @param strokes trazos originales del dibujo
 * @returns un elemento dibujable o null si esa clase no se convierte
 */
export function beautify(cls, strokes) {
  const all = strokes.flatMap((s) => s.points);
  const b = bounds([all]);
  const style = { color: strokes[0].color, size: strokes[0].size };
  const { cx, cy, w, h } = b;
  const nearlySquare = w / Math.max(h, 1) > 0.75 && w / Math.max(h, 1) < 1.33;

  if (cls.kind === "emoji") {
    return { type: "text", text: cls.emoji, x: cx, y: cy, size: Math.max(w, h, 40) * 0.95, color: style.color };
  }
  if (cls.kind === "digit") {
    return { type: "text", text: cls.id, x: cx, y: cy, size: Math.max(h, 30) / 0.72, color: style.color, bold: true };
  }
  if (cls.kind !== "shape") return null;

  switch (cls.id) {
    case "circle": {
      const r = (w + h) / 4;
      return polygon(nearlySquare ? ellipse(cx, cy, r, r) : ellipse(cx, cy, w / 2, h / 2), style);
    }
    case "square": {
      const s = (w + h) / 2;
      const [hw, hh] = nearlySquare ? [s / 2, s / 2] : [w / 2, h / 2];
      return polygon(
        [
          { x: cx - hw, y: cy - hh },
          { x: cx + hw, y: cy - hh },
          { x: cx + hw, y: cy + hh },
          { x: cx - hw, y: cy + hh },
        ],
        style,
      );
    }
    case "triangle": {
      const t = bestTriangle(all);
      return t ? polygon(t, style) : null;
    }
    case "star":
      return polygon(star(cx, cy + Math.max(w, h) * 0.05, Math.max(w, h) / 2), style);
    case "hexagon":
      return polygon(regularPolygon(cx, cy, (w + h) / 4, 6, 0), style);
    case "octagon":
      return polygon(regularPolygon(cx, cy, (w + h) / 4, 8, Math.PI / 8), style);
    case "line":
      return polygon(lineEnds(all), style, false);
    default:
      return null;
  }
}
