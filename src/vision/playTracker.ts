import type { Color } from "../rules/board.js";
import type { TrackedGame } from "../types.js";
import * as core from "../wasm/core.js";
import { type BeamMove, flatten, type MoveTracker, toBeamMove } from "./beamTracker.js";

export interface PlayOptions {
  color: Color | null;
  tau: number;
  hold: number;
}

// The operating point the core's built-in weights were tuned for
export const DEFAULT_PLAY_OPTIONS: PlayOptions = { color: null, tau: 0.95, hold: 0 };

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
    // The core has the weights built in
    this.#tracker = core.call(() => new core.WasmPlayTracker(colorCode(opts.color), opts.tau, opts.hold));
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
