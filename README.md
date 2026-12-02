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

## Herramientas y atajos

- 🎨 7 colores y 3 grosores
- 🧽 Borrador (`E`)
- ↩️ Deshacer (`Z`) — también recupera la pizarra después de limpiarla
- 🗑️ Limpiar (`C`)
- 🎥 Alternar fondo: tu cámara (por defecto, para ver los trazos sobre tu mano) o pizarra blanca (`B`)
- 🦴 Panel de seguimiento (`K`): video con el esqueleto completo de la mano (21 puntos, un color por dedo), qué dedos detecta levantados y el gesto actual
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
