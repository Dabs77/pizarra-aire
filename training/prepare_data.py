"""Descarga QuickDraw (formas y dibujos) + MNIST en trazos (dígitos) y los renderiza a 28x28.

El render imita exactamente lo que hace el navegador (ver recognizer.js):
  - se toma la caja que encierra todos los trazos,
  - se escala para que el lado mayor mida 22 px y se centra en 28x28,
  - se dibuja a 4x (112 px) con trazo redondo y se reduce promediando bloques 4x4.

Uso:  .venv/bin/python prepare_data.py
"""

import json
import math
import random
import struct
import tarfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).parent / "data"
PER_CLASS = 7000  # 6000 entrenamiento + 1000 validación
VAL = 1000
S = 4
N = 28 * S
BOX = 22 * S

# (clase QuickDraw, etiqueta en español, emoji, tipo)
DOODLES = [
    ("circle", "Círculo", "⚪", "shape"),
    ("square", "Cuadrado", "⬜", "shape"),
    ("triangle", "Triángulo", "🔺", "shape"),
    ("star", "Estrella", "⭐", "shape"),
    ("hexagon", "Hexágono", "⬡", "shape"),
    ("octagon", "Octágono", "🛑", "shape"),
    ("line", "Línea", "➖", "shape"),
    ("zigzag", "Zigzag", "〰️", "none"),
    ("smiley face", "Carita feliz", "😀", "emoji"),
    ("sun", "Sol", "☀️", "emoji"),
    ("moon", "Luna", "🌙", "emoji"),
    ("cloud", "Nube", "☁️", "emoji"),
    ("house", "Casa", "🏠", "emoji"),
    ("tree", "Árbol", "🌳", "emoji"),
    ("flower", "Flor", "🌸", "emoji"),
    ("apple", "Manzana", "🍎", "emoji"),
    ("fish", "Pez", "🐟", "emoji"),
    ("cat", "Gato", "🐱", "emoji"),
    ("dog", "Perro", "🐶", "emoji"),
    ("car", "Carro", "🚗", "emoji"),
    ("umbrella", "Paraguas", "☂️", "emoji"),
    ("lightning", "Rayo", "⚡", "emoji"),
    ("eye", "Ojo", "👁️", "emoji"),
    ("key", "Llave", "🔑", "emoji"),
    ("coffee cup", "Taza", "☕", "emoji"),
    ("envelope", "Sobre", "✉️", "emoji"),
    ("light bulb", "Bombillo", "💡", "emoji"),
    ("snowman", "Muñeco de nieve", "⛄", "emoji"),
    ("mushroom", "Hongo", "🍄", "emoji"),
    ("ice cream", "Helado", "🍦", "emoji"),
    ("pizza", "Pizza", "🍕", "emoji"),
    ("rainbow", "Arcoíris", "🌈", "emoji"),
    ("clock", "Reloj", "🕐", "emoji"),
    ("airplane", "Avión", "✈️", "emoji"),
    ("butterfly", "Mariposa", "🦋", "emoji"),
    ("snake", "Serpiente", "🐍", "emoji"),
    ("guitar", "Guitarra", "🎸", "emoji"),
    ("crown", "Corona", "👑", "emoji"),
]

QD_URL = "https://storage.googleapis.com/quickdraw_dataset/full/binary/{}.bin"
# MNIST convertido a trazos de lápiz (Edwin de Jong): así los números se renderizan igual que los dibujos.
MNIST_STROKES_URL = "https://github.com/edwin-de-jong/mnist-digits-stroke-sequence-data/raw/master/sequences.tar.gz"


# ---------------------------------------------------------------- QuickDraw
def parse_drawings(buf, want):
    """Parsea el formato binario de QuickDraw; ignora un registro final incompleto."""
    out, off = [], 0
    while len(out) < want:
        try:
            off0 = off
            off += 8 + 2  # key_id, country
            recognized = struct.unpack_from("b", buf, off)[0]
            off += 1 + 4  # recognized, timestamp
            (n_strokes,) = struct.unpack_from("<H", buf, off)
            off += 2
            strokes = []
            for _ in range(n_strokes):
                (n,) = struct.unpack_from("<H", buf, off)
                off += 2
                if off + 2 * n > len(buf):
                    raise struct.error
                xs = buf[off : off + n]
                ys = buf[off + n : off + 2 * n]
                off += 2 * n
                strokes.append((list(xs), list(ys)))
        except struct.error:
            return out, off0
        if recognized:
            out.append(strokes)
    return out, off


def fetch_class(name):
    url = QD_URL.format(urllib.parse.quote(name))
    buf, start, drawings = b"", 0, []
    chunk = 2_000_000
    while len(drawings) < PER_CLASS:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + chunk - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data:
            break
        start += len(data)
        buf += data
        got, used = parse_drawings(buf, PER_CLASS - len(drawings))
        drawings += got
        buf = buf[used:]
    print(f"  {name}: {len(drawings)} dibujos", flush=True)
    return drawings


def render_strokes(strokes, lw28, rot=0.0, sx=1.0, sy=1.0):
    pts = [[(float(x), float(y)) for x, y in zip(xs, ys)] for xs, ys in strokes]
    if rot or sx != 1 or sy != 1:
        c, s = math.cos(rot), math.sin(rot)
        pts = [[((x * c - y * s) * sx, (x * s + y * c) * sy) for x, y in st] for st in pts]
    allx = [p[0] for st in pts for p in st]
    ally = [p[1] for st in pts for p in st]
    minx, maxx, miny, maxy = min(allx), max(allx), min(ally), max(ally)
    w, h = max(maxx - minx, 1e-6), max(maxy - miny, 1e-6)
    scale = BOX / max(w, h)
    ox = (N - w * scale) / 2 - minx * scale
    oy = (N - h * scale) / 2 - miny * scale
    img = Image.new("L", (N, N), 0)
    d = ImageDraw.Draw(img)
    lw = lw28 * S
    r = lw / 2
    for st in pts:
        p = [(x * scale + ox, y * scale + oy) for x, y in st]
        if len(p) > 1:
            d.line(p, fill=255, width=max(1, round(lw)), joint="curve")
        for x, y in p:  # extremos/uniones redondos, como lineCap = "round"
            d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return np.asarray(img.reduce(S), dtype=np.uint8)


def render_job(args):
    strokes, seed = args
    rnd = random.Random(seed)
    return render_strokes(
        strokes,
        lw28=rnd.uniform(1.8, 3.4),
        rot=math.radians(rnd.uniform(-12, 12)),
        sx=rnd.uniform(0.85, 1.15),
        sy=rnd.uniform(0.85, 1.15),
    )


# ---------------------------------------------------------------- MNIST en trazos
def smooth(pts):
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        out.append(tuple((pts[i - 1][k] + 2 * pts[i][k] + pts[i + 1][k]) / 4 for k in range(2)))
    out.append(pts[-1])
    return out


def parse_sequence(text):
    """Líneas 'dx dy fin_de_trazo fin_de_dígito'; la primera es la posición inicial."""
    strokes, cur, x, y = [], [], 0, 0
    for line in text.split("\n"):
        parts = line.split()
        if len(parts) < 4:
            continue
        dx, dy, eos, eod = map(int, parts)
        x, y = x + dx, y + dy
        cur.append((x, y))
        if eos or eod:
            strokes.append(cur)
            cur = []
        if eod:
            break
    if cur:
        strokes.append(cur)
    out = []
    for st in strokes:
        st = smooth(st)
        out.append(([p[0] for p in st], [p[1] for p in st]))
    return out


def fetch_mnist_strokes():
    tar_path = OUT / "mnist_sequences.tar.gz"
    if not tar_path.exists():
        urllib.request.urlretrieve(MNIST_STROKES_URL, tar_path)
    inputs, labels = {}, {}
    with tarfile.open(tar_path) as tar:
        for m in tar:
            name = m.name.rsplit("/", 1)[-1]
            if not m.isfile() or not (name.endswith("-inputdata.txt") or name.endswith("-targetdata.txt")):
                continue
            key = name.rsplit("-", 1)[0]  # trainimg-123 / testimg-45
            text = tar.extractfile(m).read().decode()
            if name.endswith("-inputdata.txt"):
                inputs[key] = parse_sequence(text)
            else:
                first = text.split("\n", 1)[0].split()
                labels[key] = first[:10].index("1")
    data = {"train": [], "val": []}
    for key, strokes in inputs.items():
        if key in labels and strokes:
            data["train" if key.startswith("train") else "val"].append((strokes, labels[key]))
    return data


def main():
    OUT.mkdir(exist_ok=True)
    classes = [{"id": q, "label": es, "emoji": em, "kind": kind} for q, es, em, kind in DOODLES]
    classes += [{"id": str(d), "label": f"Número {d}", "emoji": str(d), "kind": "digit"} for d in range(10)]

    print("Descargando QuickDraw…", flush=True)
    with ThreadPoolExecutor(8) as ex:
        all_drawings = list(ex.map(fetch_class, [c[0] for c in DOODLES]))

    Xtr, ytr, Xva, yva = [], [], [], []
    with Pool() as pool:
        for ci, drawings in enumerate(all_drawings):
            imgs = pool.map(render_job, [(d, ci * 1_000_000 + i) for i, d in enumerate(drawings)], chunksize=256)
            imgs = np.stack(imgs)
            Xva.append(imgs[:VAL]); yva += [ci] * len(imgs[:VAL])
            Xtr.append(imgs[VAL:]); ytr += [ci] * len(imgs[VAL:])
        print("Descargando MNIST en trazos…", flush=True)
        base = len(DOODLES)
        mnist = fetch_mnist_strokes()
        for split, items in mnist.items():
            jobs = [(st, 50_000_000 + (0 if split == "train" else 1_000_000) + i) for i, (st, _) in enumerate(items)]
            imgs = np.stack(pool.map(render_job, jobs, chunksize=512))
            (Xtr if split == "train" else Xva).append(imgs)
            (ytr if split == "train" else yva).extend(base + lab for _, lab in items)
            print(f"  dígitos {split}: {len(items)}", flush=True)

    np.savez_compressed(
        OUT / "dataset.npz",
        Xtr=np.concatenate(Xtr), ytr=np.array(ytr, np.int16),
        Xva=np.concatenate(Xva), yva=np.array(yva, np.int16),
    )
    (OUT / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1))
    print(f"Listo: {sum(map(len, Xtr))} entrenamiento, {sum(map(len, Xva))} validación, {len(classes)} clases")


if __name__ == "__main__":
    main()
