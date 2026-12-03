// Verifica que la inferencia en JS (recognizer.js) da lo mismo que PyTorch.
// Uso: node training/check_js.mjs   (después de train.py)
import { readFileSync } from "node:fs";
import { buildModel } from "../recognizer.js";

const root = new URL("..", import.meta.url);
const meta = JSON.parse(readFileSync(new URL("model/recognizer.json", root)));
const bin = readFileSync(new URL("model/recognizer.bin", root));
const model = buildModel(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const check = JSON.parse(readFileSync(new URL("training/data/js_check.json", root)));

let maxDiff = 0;
let sameTop = 0;
check.inputs.forEach((x, i) => {
  const t0 = performance.now();
  const p = model.predict(Float32Array.from(x));
  const ms = performance.now() - t0;
  const ref = check.probs[i];
  const top = p.indexOf(Math.max(...p));
  const refTop = ref.indexOf(Math.max(...ref));
  sameTop += top === refTop;
  maxDiff = Math.max(maxDiff, ...p.map((v, k) => Math.abs(v - ref[k])));
  console.log(`#${i}: JS ${meta.classes[top].label} ${(p[top] * 100).toFixed(1)}%  |  PyTorch ${meta.classes[refTop].label} ${(ref[refTop] * 100).toFixed(1)}%  (${ms.toFixed(1)} ms)`);
});
console.log(`\nMisma clase: ${sameTop}/${check.inputs.length}   diferencia máx. de probabilidad: ${maxDiff.toFixed(4)}`);
process.exit(sameTop === check.inputs.length && maxDiff < 0.02 ? 0 : 1);
