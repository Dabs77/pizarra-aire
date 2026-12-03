# Entrenamiento del reconocedor de dibujos

```bash
cd training
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy pillow
.venv/bin/python prepare_data.py   # descarga ~100 MB y renderiza 336k imágenes 28x28 (~30 s)
.venv/bin/python train.py          # ~20 min en un Mac con Apple Silicon (MPS)
node check_js.mjs                  # comprueba que la inferencia en JS coincide con PyTorch
```

- `prepare_data.py`: descarga 7000 dibujos por clase de QuickDraw (formato binario, por rangos HTTP) y MNIST en trazos de lápiz (así los números se ven igual que lo que dibujas; con MNIST en imágenes los números casi no se reconocían), y los renderiza igual que `recognizer.js` en el navegador (caja contenedora → 22 px → centrado en 28x28, trazo redondo, reducción 4x).
- `train.py`: CNN de 3 bloques conv+BN+pool y 2 capas densas. Exporta `../model/recognizer.{json,bin}` en float16 con la BatchNorm fusionada.
- Para cambiar las clases, edita la lista `DOODLES` en `prepare_data.py` (nombres de [categories.txt](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/categories.txt)) y añade su emoji.
