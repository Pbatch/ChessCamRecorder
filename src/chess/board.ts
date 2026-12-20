import { decodeMove, type Move, Position } from "../rules/position.js";
import * as core from "../wasm/core.js";

interface HistoryEntry {
  move: Move;
  san: string;
}

// A board the core made, for the constructor to take instead of making one
let adopted: core.WasmGameBoard | null = null;

// A board the core made, kept as it is
export const wrapBoard = (board: core.WasmGameBoard): GameBoard => {
  adopted = board;
  return new GameBoard("");
};

// A game from its start position, keeping the moves played so they can be numbered and undone. It is held by the
// core: `position` and `history` are copies.
export class GameBoard {
  readonly #board: core.WasmGameBoard;
  #history: HistoryEntry[] | null = null;

  constructor(start: string) {
    const board = adopted;
    adopted = null;
    this.#board = board ?? core.call(() => new core.WasmGameBoard(start));
  }

  get start(): string {
    return this.#board.start();
  }

  get history(): readonly HistoryEntry[] {
    if (this.#history === null) {
      const moves = this.#board.historyMoves();
      this.#history = this.#board.historySans().map((san, i) => ({ move: decodeMove(moves[i]), san }));
    }
    return this.#history;
  }

  get position(): Position {
    return Position.wrap(this.#board.position());
  }

  get fen(): string {
    return this.#board.fen();
  }

  // The last move in UCI, or "" before any move
  get lastMove(): string {
    return this.#board.lastMove();
  }

  // Numbered SAN from the start position, e.g. "1... e5 2. Nf3"
  get moves(): string {
    return this.#board.moves();
  }

  // Each play returns the move, or null if it is not legal here
  playSan(san: string): Move | null {
    return this.#played(this.#board.playSan(san));
  }

  playUci(uci: string): Move | null {
    return this.#played(this.#board.playUci(uci));
  }

  undo() {
    this.#board.undo();
    this.#history = null;
  }

  #played(code: number): Move | null {
    if (code < 0) {
      return null;
    }
    this.#history = null;
    return decodeMove(code);
  }
}

// The board for a game's start position and moves (numbered SAN, as a Game keeps them)
export const makeBoard = (game: { moves: string; start: string }): GameBoard =>
  wrapBoard(core.call(() => core.WasmGameBoard.makeBoard(game.moves, game.start)));
