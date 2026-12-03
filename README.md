# ✍️ Pizarra en el aire

Dibuja en el aire con el dedo y míralo aparecer en una pizarra, en tiempo real, usando **hand tracking** desde la webcam.

**▶️ Pruébalo:** https://dabs77.github.io/pizarra-aire/

Todo corre en el navegador con [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (WebAssembly + WebGL). El video **no se envía a ningún servidor**.

## Gestos

| Gesto | Acción |
|---|---|
| ☝️ Solo el índice levantado | **Dibujar** |
| ✌️ Índice + medio | **Mover sin dibujar** (levantar el lápiz) |
| 🖐️ Mano abierta | **Borrar** con la palma |
| ✊ Puño | **Pausa** |

Para usar la barra de herramientas, apunta con el índice a un botón y mantenlo ahí ~0.6 s (se llena un anillo azul).

## 🧠 Reconoce lo que dibujas

Dibuja algo y deja de dibujar ~1 segundo: la app adivina qué es y (si está activado ✨) lo **convierte**:

- **Figuras** → versión perfecta: círculo, cuadrado, triángulo, estrella, hexágono, octágono, línea (zigzag solo se reconoce)
- **Números 0–9** → el número escrito
- **Dibujos** → su emoji: carita feliz, sol, luna, nube, casa, árbol, flor, manzana, pez, gato, perro, carro, paraguas, rayo, ojo, llave, taza, sobre, bombillo, muñeco de nieve, hongo, helado, pizza, arcoíris, reloj, avión, mariposa, serpiente, guitarra y corona

Precisión en datos de validación: **93%** en las 48 clases. Las confusiones más comunes son hexágono↔octágono, luna↔círculo, gato↔perro y "1"↔línea; un **0** suele salir como círculo (es el mismo trazo).

Un dibujo puede tener varios trazos (por ejemplo, una casa): mientras no pases más de ~1 s sin dibujar, cuenta como el mismo dibujo. Si no está seguro, te muestra las dos opciones más probables y no convierte nada. **Z** deshace la conversión y te devuelve tu trazo original.

El modelo es una red neuronal convolucional pequeña (~400 mil parámetros, 0.8 MB) entrenada con [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) (formas y dibujos) y [MNIST convertido a trazos](https://github.com/edwin-de-jong/mnist-digits-stroke-sequence-data) (dígitos), y corre en JavaScript puro, sin librerías. Para reentrenarla o cambiar las clases, mira [`training/`](training/).

## Herramientas y atajos

- 🎨 7 colores y 3 grosores
- 🧽 Borrador (`E`)
- ↩️ Deshacer (`Z`) — también recupera la pizarra después de limpiarla
- 🗑️ Limpiar (`C`)
- 🎥 Alternar fondo: tu cámara (por defecto, para ver los trazos sobre tu mano) o pizarra blanca (`B`)
- 🦴 Panel de seguimiento (`K`): video con el esqueleto completo de la mano (21 puntos, un color por dedo), qué dedos detecta levantados y el gesto actual
- 🧠 Reconocer dibujos on/off (`R`) · ✨ Convertir en figura/emoji on/off (`T`)
- 💾 Guardar como PNG (`S`)
- `H` oculta la ayuda
- También puedes dibujar con el ratón para probar.

## Cómo funciona

1. `HandLandmarker` detecta 21 puntos de la mano en cada frame del video.
2. Se decide qué dedos están extendidos comparando la distancia punta‑muñeca con la distancia articulación‑muñeca, y de ahí sale el gesto. El gesto tiene que repetirse varios frames seguidos para cambiar (evita parpadeos que cortarían los trazos).
3. La posición de la punta del índice pasa por un **filtro One Euro**, que quita el temblor cuando la mano va lenta sin agregar retraso cuando va rápido.
4. Los puntos se unen con curvas cuadráticas entre puntos medios para que el trazo quede suave.

## Correr localmente

La cámara solo funciona en `https://` o en `localhost`, así que sirve la carpeta con cualquier servidor estático:

```bash
git clone https://github.com/Dabs77/pizarra-aire.git
cd pizarra-aire
python3 -m http.server 8000
# abre http://localhost:8000
```

No hay dependencias ni paso de build: es HTML + CSS + JS.

## Consejos

- Buena luz y la mano completa dentro del cuadro.
- Mantén la palma hacia la cámara.
- Si la línea se corta, separa bien el dedo medio del índice (o júntalo más al dibujar).

## Licencia

MIT
