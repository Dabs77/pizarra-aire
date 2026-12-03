"""Entrena la CNN que reconoce dibujos y la exporta para el navegador.

Salida:
  ../model/recognizer.json  (clases + capas + offsets)
  ../model/recognizer.bin   (pesos float16, BatchNorm ya fusionado en las convoluciones)

Uso:  .venv/bin/python train.py
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE.parent / "model"
EPOCHS = 14
BATCH = 256

torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(1, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1), nn.Conv2d(64, 128, 3, padding=1)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(32), nn.BatchNorm2d(64), nn.BatchNorm2d(128)])
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, n_classes)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        for conv, bn in zip(self.convs, self.bns):
            x = F.max_pool2d(F.relu(bn(conv(x))), 2)  # 28→14→7→3
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


def augment(x):
    """Rotación, escala y desplazamiento aleatorios por muestra (en GPU)."""
    n = x.shape[0]
    ang = (torch.rand(n, device=x.device) - 0.5) * math.radians(16)
    sc = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    tx, ty = ((torch.rand(2, n, device=x.device) - 0.5) * 0.16)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def evaluate(model, X, y):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            preds.append(model(X[i : i + 2048]).argmax(1))
    p = torch.cat(preds)
    return (p == y).float().mean().item(), p


def export(model, classes):
    model.eval().cpu()
    layers, blobs, offset = [], [], 0

    def add(name, arr):
        nonlocal offset
        a = np.ascontiguousarray(arr, dtype=np.float16)
        blobs.append(a.tobytes())
        layers.append({"name": name, "shape": list(a.shape), "offset": offset})
        offset += a.size

    for i, (conv, bn) in enumerate(zip(model.convs, model.bns)):
        k = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        w = conv.weight.detach() * k[:, None, None, None]
        b = (conv.bias.detach() - bn.running_mean) * k + bn.bias.detach()
        add(f"conv{i + 1}.w", w.numpy())
        add(f"conv{i + 1}.b", b.numpy())
    add("fc1.w", model.fc1.weight.detach().numpy())
    add("fc1.b", model.fc1.bias.detach().numpy())
    add("fc2.w", model.fc2.weight.detach().numpy())
    add("fc2.b", model.fc2.bias.detach().numpy())

    OUT.mkdir(exist_ok=True)
    (OUT / "recognizer.bin").write_bytes(b"".join(blobs))
    (OUT / "recognizer.json").write_text(
        json.dumps({"input": [28, 28], "dtype": "float16", "classes": classes, "layers": layers}, ensure_ascii=False, indent=1)
    )
    print(f"Exportado: {offset * 2 / 1024:.0f} KB")


def main():
    d = np.load(DATA / "dataset.npz")
    classes = json.loads((DATA / "classes.json").read_text())
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev).unsqueeze(1) / 255.0  # noqa: E731
    Xtr, Xva = to_t(d["Xtr"]), to_t(d["Xva"])
    ytr = torch.tensor(d["ytr"], dtype=torch.long, device=dev)
    yva = torch.tensor(d["yva"], dtype=torch.long, device=dev)
    print(f"{dev}: {len(Xtr)} train, {len(Xva)} val, {len(classes)} clases")

    model = Net(len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = EPOCHS * math.ceil(len(Xtr) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)

    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        total = 0.0
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i : i + BATCH]
            loss = F.cross_entropy(model(augment(Xtr[idx])), ytr[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        acc, _ = evaluate(model, Xva, yva)
        print(f"época {ep + 1:2d}  loss {total / len(Xtr):.3f}  val acc {acc:.3f}", flush=True)

    acc, p = evaluate(model, Xva, yva)
    p, t = p.cpu().numpy(), yva.cpu().numpy()
    print("\nPrecisión por clase:")
    for ci, c in enumerate(classes):
        m = t == ci
        print(f"  {c['label']:<18} {(p[m] == ci).mean():.3f}")
    conf = {}
    for a, b in zip(t, p):
        if a != b:
            conf[(a, b)] = conf.get((a, b), 0) + 1
    print("\nConfusiones más comunes:")
    for (a, b), n in sorted(conf.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {classes[a]['label']} → {classes[b]['label']}: {n}")

    export(model, classes)

    # Muestras de referencia para comprobar que la inferencia en JS da lo mismo.
    model.eval()
    with torch.no_grad():
        sel = torch.arange(0, len(Xva), len(Xva) // 8)[:8]
        probs = F.softmax(model.cpu()(Xva[sel].cpu()), 1).numpy()
    (DATA / "js_check.json").write_text(
        json.dumps({"inputs": Xva[sel].cpu().numpy().reshape(len(sel), -1).round(5).tolist(), "probs": probs.round(5).tolist()})
    )


if __name__ == "__main__":
    main()
