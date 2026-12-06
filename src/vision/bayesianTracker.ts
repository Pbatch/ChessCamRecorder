import type { Position } from "../rules/position.js";
import type { MovesPair } from "../types.js";
import { EMPTY, NUM_LABELS, pieceToLabel } from "../constants.js";

// The game as the tracker sees it: the position it looks for moves from, and the moves and replies from there.
// movesPairs must be a new array for each new position, as that is how the tracker knows the game has moved on: it
// starts again whenever the array changes, and after playing a move for good it waits for a new one.
interface TrackerGame {
  movesPairs: MovesPair[],
  position: Position
}

// A move to play. A greedy move is shown provisionally, until its reply confirms it, and a different move may still
// replace it — or `san: null` retracts it when belief drops back below the threshold.
export type TrackerMove =
  | { san: string, greedy: false }
  | { san: string | null, greedy: true };

export interface BayesianOptions {
  // Chance that the game moves on by one more move, per REFERENCE_INTERVAL. Scaled to the time between frames, so the
  // tracker behaves the same however many frames a second the device manages.
  moveChance: number,
  // How sure the tracker must be of a move before showing it, and of a move with a reply before playing it for good.
  // Above 0.5, so only one move can pass it at a time.
  threshold: number,
  // Chance that the model read a frame with the board turned half way round, as it sometimes does in endgames, when
  // where the pieces stand no longer shows which side is White. Each way is weighed by how well it explains the frame
  // either way round, so a frame read turned round counts for the right squares instead of looking like every piece
  // moved. 0 reads every frame as it comes.
  flipChance: number
}

// Calibration temperature is baked into the model weights (ChessCamResearch scripts/calibrate_temperature.py), so
// plain Bayes' rule (no tracker-side temperature, floor, or evidenceWeight) beats the earlier hand-tuned settings.
export const DEFAULT_BAYESIAN_OPTIONS: BayesianOptions = {
  moveChance: 0.01, threshold: 0.95, flipChance: 0.05
};

// The time between frames, in ms, that moveChance and frame evidence are given for: the app's 4 frames a second
export const REFERENCE_INTERVAL = 250;
// The most a frame counts for, in ms, so one frame after a stall can't carry seconds of evidence
export const MAX_INTERVAL = 1000;

// One way the game may have gone on since the last move played: a move, or a move and its reply
interface Hypothesis {
  // Its first move, as an index into the tracker's firsts
  first: number,
  // The reply's UCI, for a pair
  second: string | null,
  // For a pair, the index of the hypothesis of its first move alone
  parent: number,
  // The squares it changes, and the label each ends with
  squares: number[],
  labels: number[]
}

// Decides which move each frame's probabilities show by keeping a probability for every way the game may have gone
// on since the last move played: no move, any legal move, or any move and reply. Each frame shifts a little of it
// along to the next move, then weighs each way by how well it explains the frame. Once a move's share (alone or with
// any reply) passes the threshold it is shown provisionally, as a greedy move, and once its share with a reply does,
// it is played for good and the tracker looks on from there. Until then a different move can replace it, such as when
// a piece is put down and picked up again. A move whose destination the frames don't show stays split with the other
// moves of the same piece, so it is not shown on a guess.
//
// The app doesn't use it on its own: BeamTracker runs one for each way the game may have gone, splitting where one
// plays a move for good (see beamTracker.ts), so a move can still be taken back.
export class BayesianTracker {
  readonly #options: BayesianOptions;
  #movesPairs: MovesPair[] | null = null;
  #hypotheses: Hypothesis[] = [];
  // The label on each square in the position the hypotheses start from
  #root: number[] = [];
  // Each first move, and how many single moves and replies there are, worked out once per position
  #firsts: string[] = [];
  // Each first move's group: the same move, but for the piece a pawn promotes to. A pair can't tell a group's moves
  // apart when the reply takes the new piece, and the model often can't either, so the threshold is on a group's
  // share, and the move picked from it is the one with the largest share (the queen, on a tie).
  #groups = new Int32Array(0);
  #groupCount = 0;
  #replies = new Int32Array(0);
  // Whether each first move ends the game (checkmate or stalemate), so no reply can ever confirm it. Such a move is
  // played for good once shown, or the board being cleared after the game would lose it.
  #ends = new Uint8Array(0);
  // The share of no move, and of each way. Each frame's shares are worked out in #next, then the two are swapped.
  #none = 1;
  #belief = new Float64Array(0);
  #next = new Float64Array(0);
  // Each frame's log-probability of each label on each square, and each way's evidence
  #logs = new Float64Array(64 * NUM_LABELS);
  #evidence = new Float64Array(0);
  // The move just played for good, until the game moves on to the position after it
  #played: string | null = null;
  // The move shown provisionally, if any
  #shown: string | null = null;
  // When the last frame came, in ms
  #lastTime: number | null = null;
  // How well the last frame fitted the game so far: its log-probability given the position, with every way the game
  // may have gone on weighed by its share, scaled by the frame interval. Unlike the evidence, which is against the
  // position not changing, it can be compared between trackers following different games (beamTracker.ts).
  #frameLogLikelihood = 0;

  constructor(options: Partial<BayesianOptions> = {}) {
    this.#options = { ...DEFAULT_BAYESIAN_OPTIONS, ...options };
  }

  get frameLogLikelihood(): number {
    return this.#frameLogLikelihood;
  }

  // A copy that goes on from here independently
  clone(): BayesianTracker {
    const copy = new BayesianTracker(this.#options);
    copy.#movesPairs = this.#movesPairs;
    copy.#hypotheses = this.#hypotheses;
    copy.#root = this.#root;
    copy.#firsts = this.#firsts;
    copy.#groups = this.#groups;
    copy.#groupCount = this.#groupCount;
    copy.#replies = this.#replies;
    copy.#ends = this.#ends;
    copy.#none = this.#none;
    copy.#belief = this.#belief.slice();
    copy.#next = new Float64Array(this.#next.length);
    copy.#evidence = new Float64Array(this.#evidence.length);
    copy.#played = this.#played;
    copy.#shown = this.#shown;
    copy.#lastTime = this.#lastTime;
    copy.#frameLogLikelihood = this.#frameLogLikelihood;
    return copy;
  }

  // Goes on as if `san` had not been played: drops every way through it, shares the rest out again, and returns the
  // share it had, which a tracker that played it (a clone from before) takes instead
  exclude(san: string): number {
    let dropped = 0;
    for (let i = 0; i < this.#hypotheses.length; i++) {
      if (this.#firsts[this.#hypotheses[i].first] === san) {
        dropped += this.#belief[i];
        this.#belief[i] = 0;
      }
    }
    const kept = 1 - dropped;
    if (kept > 0) {
      this.#none /= kept;
      for (let i = 0; i < this.#belief.length; i++) {
        this.#belief[i] /= kept;
      }
    }
    this.#played = null;
    this.#shown = null;
    return dropped;
  }

  // `update` is a 64x13 state in square order for one frame, unsmoothed, and `now` the frame's time in ms
  update(update: number[][], now: number, game: TrackerGame): TrackerMove | null {
    // The first frame counts as one at the usual rate
    const interval = (this.#lastTime === null) ? REFERENCE_INTERVAL
      : Math.min(Math.max(now - this.#lastTime, 0), MAX_INTERVAL);
    this.#lastTime = now;
    if (game.movesPairs !== this.#movesPairs) {
      this.#start(game);
    } else if (this.#played !== null) {
      // The game has not moved on from the move just played yet
      return null;
    }
    const hypotheses = this.#hypotheses;
    const n = hypotheses.length;
    const { threshold, flipChance } = this.#options;
    // The settings for the time since the last frame
    const steps = interval / REFERENCE_INTERVAL;
    const moveChance = (steps === 1) ? this.#options.moveChance : 1 - (1 - this.#options.moveChance) ** steps;
    const belief = this.#belief;

    // A little of each way's share moves on to the next move
    const next = this.#next;
    for (let i = 0; i < n; i++) {
      const h = hypotheses[i];
      if (h.second === null) {
        const onward = (this.#replies[i] > 0) ? moveChance : 0;
        next[i] = belief[i] * (1 - onward) + this.#none * moveChance / this.#firsts.length;
      } else {
        next[i] = belief[i] + belief[h.parent] * moveChance / this.#replies[h.parent];
      }
    }
    let none = this.#none * (1 - moveChance);

    // Each way weighed by how well it explains the frame, against the position not changing.
    const logs = this.#logs;
    frameLogs(update, logs);
    // How well the position not changing explains the frame as read, and turned round (square s read as 63 - s)
    const root = this.#root;
    let upright = 0;
    let turned = 0;
    for (let square = 0; square < 64; square++) {
      upright += logs[square * NUM_LABELS + root[square]];
      if (flipChance > 0) turned += logs[(63 - square) * NUM_LABELS + root[square]];
    }
    const uprightPrior = Math.log(1 - flipChance);
    const turnedPrior = Math.log(flipChance);
    const unchanged = (flipChance > 0) ? mix(uprightPrior + upright, turnedPrior + turned) : upright;
    this.#frameLogLikelihood = steps * unchanged;
    if (n === 0) {
      // No legal moves: the game is over
      return null;
    }
    const evidence = this.#evidence;
    let top = 0;
    for (let i = 0; i < n; i++) {
      const { squares, labels } = hypotheses[i];
      let sum = 0;
      let turnedSum = 0;
      for (let k = 0; k < squares.length; k++) {
        const square = squares[k];
        sum += logs[square * NUM_LABELS + labels[k]] - logs[square * NUM_LABELS + root[square]];
        turnedSum += logs[(63 - square) * NUM_LABELS + labels[k]] - logs[(63 - square) * NUM_LABELS + root[square]];
      }
      if (flipChance > 0) {
        sum = mix(uprightPrior + upright + sum, turnedPrior + turned + turnedSum) - unchanged;
      }
      evidence[i] = steps * sum;
      if (evidence[i] > top) top = evidence[i];
    }
    let total = none * Math.exp(-top);
    for (let i = 0; i < n; i++) {
      next[i] *= Math.exp(evidence[i] - top);
      total += next[i];
    }
    this.#frameLogLikelihood += top + Math.log(total);
    none = none * Math.exp(-top) / total;
    for (let i = 0; i < n; i++) {
      next[i] /= total;
    }
    this.#none = none;
    this.#belief = next;
    this.#next = belief;

    // Each first move's share in all, and each group's share in all and with a reply. The threshold is above 0.5,
    // so only the largest group can pass it.
    const groups = this.#groups;
    const shares = new Float64Array(this.#firsts.length);
    const groupShares = new Float64Array(this.#groupCount);
    const replied = new Float64Array(this.#groupCount);
    for (let i = 0; i < n; i++) {
      const first = hypotheses[i].first;
      shares[first] += next[i];
      groupShares[groups[first]] += next[i];
      if (hypotheses[i].second !== null) {
        replied[groups[first]] += next[i];
      }
    }
    const best = largest(replied);
    if (replied[best] > threshold) {
      this.#played = this.#firsts[this.#pick(best, shares)];
      this.#shown = null;
      return { san: this.#played, greedy: false };
    }
    const shownGroup = largest(groupShares);
    if (groupShares[shownGroup] > threshold) {
      const first = this.#pick(shownGroup, shares);
      const shown = this.#firsts[first];
      if (this.#ends[first]) {
        // Nothing can reply to it, and the pieces moved as the board is cleared afterwards would replace it
        this.#played = shown;
        this.#shown = null;
        return { san: shown, greedy: false };
      }
      if (shown !== this.#shown) {
        this.#shown = shown;
        return { san: shown, greedy: true };
      }
    } else if (this.#shown !== null) {
      this.#shown = null;
      return { san: null, greedy: true };
    }
    return null;
  }

  // The first move in a group with the largest share, the earliest on a tie
  #pick(group: number, shares: Float64Array): number {
    let best = -1;
    for (let first = 0; first < shares.length; first++) {
      if (this.#groups[first] === group && (best === -1 || shares[first] > shares[best])) best = first;
    }
    return best;
  }

  // The hypotheses from a new position. After a move this tracker played, its pairs carry their share over as the
  // reply alone, and the move itself as no move; otherwise the game starts from no move.
  #start(game: TrackerGame) {
    const played = this.#played;
    const old = this.#hypotheses;
    const oldFirsts = this.#firsts;
    const oldBelief = this.#belief;
    this.#movesPairs = game.movesPairs;
    this.#played = null;
    this.#shown = null;
    this.#root = Array.from({ length: 64 }, (_, square) => {
      const piece = game.position.board.get(square);
      return (piece === undefined) ? EMPTY : pieceToLabel(piece);
    });

    const hypotheses: Hypothesis[] = [];
    const firsts: string[] = [];
    // The hypothesis of each first move alone, by its UCI
    const singles = new Map<string, number>();
    const ucis: string[] = [];
    for (const pair of game.movesPairs) {
      const { san, uci } = pair.move1;
      if (!singles.has(uci)) {
        singles.set(uci, hypotheses.length);
        hypotheses.push({ first: firsts.length, second: null, parent: -1, squares: [...pair.move1.from, ...pair.move1.to],
          labels: [...pair.move1.from.map(() => EMPTY), ...pair.move1.targets] });
        firsts.push(san);
        ucis.push(uci);
      }
      if (pair.move2 !== null && pair.moves !== null) {
        const parent = singles.get(uci) ?? -1;
        hypotheses.push({ first: hypotheses[parent].first, second: pair.move2.uci, parent,
          squares: [...pair.moves.from, ...pair.moves.to], labels: [...pair.moves.from.map(() => EMPTY), ...pair.moves.targets] });
      }
    }
    this.#hypotheses = hypotheses;
    this.#firsts = firsts;
    // Promotions to each piece are generated queen first, so the queen comes first in its group. A group is the UCI
    // without the piece promoted to.
    const groupOf = new Map<string, number>();
    this.#groups = Int32Array.from(ucis, (uci) => {
      const key = uci.slice(0, 4);
      let group = groupOf.get(key);
      if (group === undefined) {
        group = groupOf.size;
        groupOf.set(key, group);
      }
      return group;
    });
    this.#groupCount = groupOf.size;
    this.#replies = new Int32Array(hypotheses.length);
    for (const h of hypotheses) {
      if (h.second !== null) this.#replies[h.parent] += 1;
    }
    // Every first move has a hypothesis of its own, from the loop above
    this.#ends = Uint8Array.from(ucis, (uci) => (this.#replies[singles.get(uci) ?? -1] === 0) ? 1 : 0);
    this.#belief = new Float64Array(hypotheses.length);
    this.#next = new Float64Array(hypotheses.length);
    this.#evidence = new Float64Array(hypotheses.length);
    this.#none = 1;
    if (played === null) {
      return;
    }
    let none = 0;
    old.forEach((h, i) => {
      if (oldFirsts[h.first] !== played) return;
      if (h.second === null) {
        none += oldBelief[i];
      } else {
        const single = singles.get(h.second);
        if (single !== undefined) this.#belief[single] += oldBelief[i];
      }
    });
    const total = none + this.#belief.reduce((a, b) => a + b, 0);
    if (total > 0) {
      this.#none = none / total;
      for (let i = 0; i < this.#belief.length; i++) {
        this.#belief[i] /= total;
      }
    }
  }
}

// Minimum probability before taking log, for numerical safety (model calibration is baked into its weights)
const LOG_FLOOR = 1e-6;

// Each square's log-probability of each label in one frame (`update`, 64x13 in square order), into `logs`
export const frameLogs = (update: number[][], logs: Float64Array) => {
  for (let square = 0; square < 64; square++) {
    const row = square * NUM_LABELS;
    for (let label = 0; label < NUM_LABELS; label++) {
      logs[row + label] = Math.log(Math.max(update[square][label], LOG_FLOOR));
    }
  }
}

// log(e^a + e^b), without overflow
export const mix = (a: number, b: number): number => {
  const top = Math.max(a, b);
  return (top === -Infinity) ? top : top + Math.log(Math.exp(a - top) + Math.exp(b - top));
}

// The index of the largest value
const largest = (values: Float64Array): number => {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}
