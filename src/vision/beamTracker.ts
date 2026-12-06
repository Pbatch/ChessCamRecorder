import type { Position } from "../rules/position.js";
import { parseSan } from "../rules/san.js";
import { GameBoard, makeBoard } from "../chess/board.js";
import { getMovesPairs } from "../chess/moves.js";
import type { MovesPair, TrackedGame } from "../types.js";
import { BayesianTracker, DEFAULT_BAYESIAN_OPTIONS, type BayesianOptions } from "./bayesianTracker.js";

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
  width: number,
  // How far behind the best a history may fall before it is dropped, in log-probability
  margin: number
}

// Tuned on the 95-game validation split and verified on the 78-game held-out test split (F2c):
// wider beam, larger margin, and no horizon cutoff keep the true line alive through brief occlusions.
const DEFAULT_BEAM_OPTIONS: BeamOptions = { width: 8, margin: 60 };

// What the tracker shows: the whole game, and when each move was played (the `now` of the frame its tracker played
// it on, or null for a provisional move or one from before the tracker started)
export interface BeamMove {
  board: GameBoard,
  times: (number | null)[]
}

// What reads moves off the board frame by frame: BeamTracker, or PlayTracker in play mode
export interface MoveTracker {
  update(update: number[][], now: number, game: TrackedGame): BeamMove | null
}

interface History {
  // Moves after the final ones, and when each was played, in ms
  sans: string[],
  times: number[],
  position: Position,
  movesPairs: MovesPair[],
  tracker: BayesianTracker,
  score: number,
  // The move shown provisionally after `sans`, if any
  greedy: string | null
}

export class BeamTracker implements MoveTracker {
  readonly #options: BeamOptions;
  readonly #trackerOptions: BayesianOptions;
  // The game up to the moves that are final, and the histories on from it. Null until the first frame.
  #start: string = "";
  #final: string[] = [];
  #finalTimes: (number | null)[] = [];
  #histories: History[] | null = null;
  // The moves the app's game had when this tracker last checked or changed it, to see if anything else changed it
  #known: string | null = null;
  // The game last shown, as SAN with the provisional move, to show a change only once
  #shown: string = "";
  // Moves and replies from each position, by FEN, shared between histories
  #pairs = new Map<string, MovesPair[]>();

  constructor(trackerOptions: Partial<BayesianOptions> = {}, options: Partial<BeamOptions> = {}) {
    this.#options = { ...DEFAULT_BEAM_OPTIONS, ...options };
    this.#trackerOptions = { ...DEFAULT_BAYESIAN_OPTIONS, ...trackerOptions };
  }

  get histories(): readonly History[] {
    return this.#histories ?? [];
  }

  // `update` is a 64x13 state in square order for one frame, `now` its time in ms, and `game` the game as it is
  // now. Returns the game to show, if it changed.
  update(update: number[][], now: number, game: TrackedGame): BeamMove | null {
    let histories = this.#histories;
    if (histories === null || game.start !== this.#start || game.moves !== this.#known) {
      histories = this.#restart(game);
    }
    const next: History[] = [];
    for (const history of histories) {
      const move = history.tracker.update(update, now, { movesPairs: history.movesPairs, position: history.position });
      history.score += history.tracker.frameLogLikelihood;
      if (move === null) {
        next.push(history);
      } else if (move.greedy) {
        history.greedy = move.san;
        next.push(history);
      } else {
        // Split: a copy plays the move, and this history goes on without it
        const played = history.tracker.clone();
        const share = history.tracker.exclude(move.san);
        const position = history.position.clone();
        const chessMove = parseSan(position, move.san);
        if (chessMove === undefined) {
          throw new Error(`The tracker played ${move.san}, which is illegal here`);
        }
        position.play(chessMove);
        next.push({
          sans: [...history.sans, move.san], times: [...history.times, now], position,
          movesPairs: this.#movesPairs(position), tracker: played, score: history.score + Math.log(share), greedy: null
        });
        if (share < 1) {
          history.score += Math.log(1 - share);
          history.greedy = null;
          next.push(history);
        }
      }
    }
    const kept = this.#prune(next);
    this.#finalise(kept);
    this.#histories = kept;

    const best = kept[0];
    const sans = [...this.#final, ...best.sans, ...((best.greedy === null) ? [] : [best.greedy])];
    const shown = sans.join(" ");
    if (shown === this.#shown) {
      return null;
    }
    this.#shown = shown;
    const board = new GameBoard(this.#start);
    for (const san of sans) {
      board.playSan(san);
    }
    this.#known = board.moves;
    const times = [...this.#finalTimes, ...best.times, ...((best.greedy === null) ? [] : [null])];
    return { board, times };
  }

  // One history from the app's game, all of whose moves are final
  #restart(game: TrackedGame): History[] {
    const board = makeBoard(game);
    this.#start = game.start;
    this.#final = board.history.map(({ san }) => san);
    this.#finalTimes = this.#final.map(() => null);
    this.#known = game.moves;
    this.#shown = this.#final.join(" ");
    const position = board.position.clone();
    return [{
      sans: [], times: [], position, movesPairs: this.#movesPairs(position),
      tracker: new BayesianTracker(this.#trackerOptions), score: 0, greedy: null
    }];
  }

  // The best histories, best first, one per position, with scores relative to the best
  #prune(histories: History[]): History[] {
    histories.sort((a, b) => b.score - a.score);
    const margin = this.#options.margin;
    const seen = new Set<string>();
    const kept: History[] = [];
    for (const history of histories) {
      const key = positionKey(history.position);
      if (seen.has(key) || history.score < histories[0].score - margin) {
        continue;
      }
      seen.add(key);
      kept.push(history);
      if (kept.length === this.#options.width) break;
    }
    const best = kept[0].score;
    for (const history of kept) history.score -= best;
    return kept;
  }

  // Moves every history has are final
  #finalise(histories: History[]) {
    let shared = 0;
    while (histories.every((h) => shared < h.sans.length && h.sans[shared] === histories[0].sans[shared])) {
      shared += 1;
    }
    if (shared === 0) return;
    this.#final.push(...histories[0].sans.slice(0, shared));
    this.#finalTimes.push(...histories[0].times.slice(0, shared));
    for (const history of histories) {
      history.sans = history.sans.slice(shared);
      history.times = history.times.slice(shared);
    }
  }

  #movesPairs(position: Position): MovesPair[] {
    const key = positionKey(position);
    let pairs = this.#pairs.get(key);
    if (pairs === undefined) {
      if (this.#pairs.size > 500) this.#pairs.clear();
      pairs = getMovesPairs(position);
      this.#pairs.set(key, pairs);
    }
    return pairs;
  }
}

// The position, without the move counters, which differ between move orders that reach it
const positionKey = (position: Position): string => position.fen().split(" ").slice(0, 4).join(" ");
