import { type GameBoard, wrapBoard } from "../chess/board.js";
import type { TrackedGame } from "../types.js";
import * as core from "../wasm/core.js";

// Follows several ways the game may have gone at once, so a move played for good can still be taken back when later
// frames fit a game without it better, such as a capture and recapture that a hand over the board seemed to show. Used in
// every mode but play, whose moves go to Lichess straight away and can't be corrected, which has PlayTracker.
//
// Each history is a list of moves since the moves that are final, and a BayesianTracker looking on from the position
// after them. Where a tracker would play a move for good, the history splits in two: a copy plays it, taking that
// move's share of the tracker's belief, and the original goes on without it, taking the rest. A history's score is
// the log-probability of every frame given its moves, plus
// the log of each share it took when splitting, so histories with different moves can be compared. Each frame the best
// `width` histories are kept, and those more than `margin` behind the best are dropped. Histories that reach the same
// position are merged, keeping the better. Moves all the histories share are final.
//
// The game shown is the best history's, with its provisional move. When the app's game changes other than by this
// tracker (a move taken back, a new game), it starts again from there, with every move in it final, as the user has
// just set them. Pausing detection doesn't start it again, so a move from just before a pause can still be corrected.

export interface BeamOptions {
  // How many histories to keep
  width: number;
  // How far behind the best a history may fall before it is dropped, in log-probability
  margin: number;
}

// Tuned on the 95-game validation split and verified on the 78-game held-out test split (F2c):
// wider beam, larger margin, and no horizon cutoff keep the true line alive through brief occlusions.
export const DEFAULT_BEAM_OPTIONS: BeamOptions = { width: 8, margin: 60 };

// What the tracker shows: the whole game, and when each move was played (the `now` of the frame its tracker played
// it on, or null for a provisional move or one from before the tracker started)
export interface BeamMove {
  board: GameBoard;
  times: (number | null)[];
}

// What reads moves off the board frame by frame: BeamTracker, or PlayTracker in play mode
export interface MoveTracker {
  update: (update: number[][], now: number, game: TrackedGame) => BeamMove | null;
}

// A frame as the core takes it: 64 squares by 13 labels, flat
const frame = new Float64Array(64 * 13);

export const flatten = (update: number[][]): Float64Array => {
  for (let i = 0; i < 64; i++) {
    frame.set(update[i], 13 * i);
  }
  return frame;
};

export const toBeamMove = (tracked: core.WasmTracked | undefined): BeamMove | null => {
  if (tracked === undefined) {
    return null;
  }
  const board = wrapBoard(tracked.board());
  const times = Array.from(tracked.times(), (time) => (Number.isNaN(time) ? null : time));
  tracked.free();
  return { board, times };
};

// How a history stands: its moves after the final ones and when each was played (ms), its score, and the move shown
// provisionally after them, if any
export interface BeamHistory {
  sans: string[];
  times: number[];
  fen: string;
  score: number;
  greedy: string | null;
}

export interface BayesianOptions {
  // Chance that the game moves on by one more move, per REFERENCE_INTERVAL. Scaled to the time between frames, so the
  // tracker behaves the same however many frames a second the device manages.
  moveChance: number;
  // How sure the tracker must be of a move before showing it, and of a move with a reply before playing it for good.
  // Above 0.5, so only one move can pass it at a time.
  threshold: number;
  // Chance that the model read a frame with the board turned half way round, as it sometimes does in endgames, when
  // where the pieces stand no longer shows which side is White. Each way is weighed by how well it explains the frame
  // either way round, so a frame read turned round counts for the right squares instead of looking like every piece
  // moved. 0 reads every frame as it comes.
  flipChance: number;
}

// Calibration temperature is baked into the model weights (ChessCamResearch scripts/calibrate_temperature.py), so
// plain Bayes' rule (no tracker-side temperature, floor, or evidenceWeight) beats the earlier hand-tuned settings.
export const DEFAULT_BAYESIAN_OPTIONS: BayesianOptions = {
  moveChance: 0.01,
  threshold: 0.95,
  flipChance: 0.05
};

export class BeamTracker implements MoveTracker {
  readonly #tracker: core.WasmBeamTracker;

  constructor(trackerOptions: Partial<BayesianOptions> = {}, options: Partial<BeamOptions> = {}) {
    const beam = { ...DEFAULT_BEAM_OPTIONS, ...options };
    const bayes = { ...DEFAULT_BAYESIAN_OPTIONS, ...trackerOptions };
    this.#tracker = new core.WasmBeamTracker(
      bayes.moveChance,
      bayes.threshold,
      bayes.flipChance,
      beam.width,
      beam.margin
    );
  }

  // The histories kept, best first
  get histories(): readonly BeamHistory[] {
    const tracker = this.#tracker;
    return Array.from({ length: tracker.historyCount() }, (_, i) => ({
      sans: tracker.historySans(i),
      times: Array.from(tracker.historyTimes(i)),
      fen: tracker.historyFen(i),
      score: tracker.historyScore(i),
      greedy: tracker.historyGreedy(i) ?? null
    }));
  }

  // `update` is a 64x13 state in square order for one frame, `now` its time in ms, and `game` the game as it is
  // now. Returns the game to show, if it changed.
  update(update: number[][], now: number, game: TrackedGame): BeamMove | null {
    return toBeamMove(core.call(() => this.#tracker.update(flatten(update), now, game.start, game.moves)));
  }
}
