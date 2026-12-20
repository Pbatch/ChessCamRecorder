// Writes play mode's weights (src/vision/playWeights.ts) as rust/core/data/play_weights.bin, which the Rust core
// builds in: the number of tensors, each one's length, then every tensor's float32s end to end, all little-endian, in
// the core's TENSOR_NAMES order. Run again whenever the weights change; a vitest test checks the two agree.
import fs from "node:fs";
import { PLAY_WEIGHTS } from "../src/vision/playWeights.ts";

const names = fs
  .readFileSync(new URL("../rust/core/src/play.rs", import.meta.url), "utf8")
  .match(/TENSOR_NAMES: \[&str; \d+\] = \[(?<names>[^\]]*)\]/u)
  .groups.names.match(/"[^"]+"/gu)
  .map((name) => JSON.parse(name));
const tensors = names.map((name) => Buffer.from(PLAY_WEIGHTS.tensors[name].data_b64, "base64"));
const header = Buffer.alloc(4 * (1 + tensors.length));
header.writeUInt32LE(tensors.length, 0);
for (const [i, tensor] of tensors.entries()) {
  header.writeUInt32LE(tensor.length / 4, 4 * (i + 1));
}
fs.writeFileSync(new URL("../rust/core/data/play_weights.bin", import.meta.url), Buffer.concat([header, ...tensors]));
console.log(
  `${names.length} tensors, use_dt=${PLAY_WEIGHTS.use_dt} tau=${PLAY_WEIGHTS.default_tau} hold=${PLAY_WEIGHTS.default_hold}`
);
