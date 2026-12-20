import type { Color } from "../rules/board.js";
import type { TrackedGame } from "../types.js";
import * as core from "../wasm/core.js";
import { type BeamMove, flatten, type MoveTracker, toBeamMove } from "./beamTracker.js";
import { PLAY_WEIGHTS, type PlayWeights } from "./playWeights.js";

export interface PlayOptions {
  color: Color | null;
  tau: number;
  hold: number;
  weights: PlayWeights;
}

export const DEFAULT_PLAY_OPTIONS: PlayOptions = {
  color: null,
  tau: PLAY_WEIGHTS.default_tau,
  hold: PLAY_WEIGHTS.default_hold,
  weights: PLAY_WEIGHTS
};

const decodeBase64F32 = (b64: string): Float32Array => {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  const out = new Float32Array(bytes.byteLength / 4);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < out.length; i++) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
};

// The weights as the core takes them: every tensor, in its order, end to end, and each one's length
interface DecodedWeights {
  data: Float32Array;
  lengths: Uint32Array;
}

// Decoded once per set of weights, as a tracker is made for every new game
const decoded = new WeakMap<PlayWeights, DecodedWeights>();

const NO_WEIGHTS: DecodedWeights = { data: new Float32Array(0), lengths: new Uint32Array(0) };

export const decodeWeights = (weights: PlayWeights): DecodedWeights => {
  let out = decoded.get(weights);
  if (out === undefined) {
    const tensors = core.WasmPlayTracker.tensorNames().map((name) => decodeBase64F32(weights.tensors[name].data_b64));
    const data = new Float32Array(tensors.reduce((total, tensor) => total + tensor.length, 0));
    let offset = 0;
    for (const tensor of tensors) {
      data.set(tensor, offset);
      offset += tensor.length;
    }
    out = { data, lengths: Uint32Array.from(tensors, (tensor) => tensor.length) };
    decoded.set(weights, out);
  }
  return out;
};

const colorCode = (color: Color | null): number => {
  if (color === null) {
    return -1;
  }
  return color === "white" ? 0 : 1;
};

/**
 * Learned streaming play-mode move tracker (SymmetricSquareScorer + dt, 5,357 params).
 * Runs a shared per-(square, class) GRU continuously across frames and scores all legal
 * moves with a piece-identity-invariant readout and leave-one-out competitor comparison.
 */
export class PlayTracker implements MoveTracker {
  readonly #tracker: core.WasmPlayTracker;

  constructor(options: Partial<PlayOptions> = {}) {
    const opts = { ...DEFAULT_PLAY_OPTIONS, ...options };
    // The core has the default weights built in
    const { data, lengths } = opts.weights === PLAY_WEIGHTS ? NO_WEIGHTS : decodeWeights(opts.weights);
    this.#tracker = core.call(
      () => new core.WasmPlayTracker(colorCode(opts.color), opts.tau, opts.hold, opts.weights.use_dt, data, lengths)
    );
  }

  setColor(color: Color | null): void {
    this.#tracker.setColor(colorCode(color));
  }

  reset(): void {
    this.#tracker.reset();
  }

  update(update: number[][], now: number, game: TrackedGame): BeamMove | null {
    return toBeamMove(core.call(() => this.#tracker.update(flatten(update), now, game.start, game.moves)));
  }
}
