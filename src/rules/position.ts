import { Board, type Color, ROLES, type Role, type Square } from "./board.js";
import type { IllegalSetup } from "./errors.js";
import * as core from "../wasm/core.js";

// A move from one square to another, with the piece a pawn promotes to. Castling is the king's move, e.g. e1 to g1.
export interface Move {
  from: Square;
  to: Square;
  promotion?: Role;
}

// Everything a FEN says, before it is checked to be a legal position
export interface Setup {
  board: Board;
  turn: Color;
  // Bits: 1 white king's side, 2 white queen's side, 4 black king's side, 8 black queen's side
  castling: number;
  epSquare: Square | undefined;
  halfmoves: number;
  fullmoves: number;
}

export const emptySetup = (): Setup => ({
  board: Board.empty(),
  turn: "white",
  castling: 0,
  epSquare: undefined,
  halfmoves: 0,
  fullmoves: 1
});

export interface Outcome {
  // Undefined for a draw
  winner: Color | undefined;
}

// A move as the core takes it: from | to << 6 | (promotion's role + 1) << 12
export const encodeMove = (move: Move): number =>
  // biome-ignore lint/suspicious/noBitwiseOperators: a move packs its squares and promotion into bits
  move.from | (move.to << 6) | (move.promotion === undefined ? 0 : (ROLES.indexOf(move.promotion) + 1) << 12);

export const decodeMove = (code: number): Move => {
  // biome-ignore lint/suspicious/noBitwiseOperators: a move packs its squares and promotion into bits
  const move: Move = { from: code & 63, to: (code >> 6) & 63 };
  // biome-ignore lint/suspicious/noBitwiseOperators: as above
  const promotion = code >> 12;
  if (promotion !== 0) {
    move.promotion = ROLES[promotion - 1];
  }
  return move;
};

const setupArgs = (setup: Setup): [Int8Array, boolean, number, number, number, number] => [
  setup.board.squares,
  setup.turn === "white",
  setup.castling,
  setup.epSquare ?? -1,
  setup.halfmoves,
  setup.fullmoves
];

// The core's position, for the modules built on it
export let wasmOf: (pos: Position) => core.WasmPosition;

// A standard chess position: the board, whose turn it is, castling rights, the en passant square and move counters.
// It is held by the core: the fields are read from it, and `board` is a copy.
export class Position {
  readonly #pos: core.WasmPosition;

  static {
    wasmOf = (pos: Position) => pos.#pos;
  }

  private constructor(pos: core.WasmPosition) {
    this.#pos = pos;
  }

  static default(): Position {
    return Position.fromFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  }

  // A position the core made, kept as it is
  static wrap(pos: core.WasmPosition): Position {
    return new Position(pos);
  }

  // Why the setup is not a legal position, if it isn't
  static validate(setup: Setup): IllegalSetup | null {
    return (core.WasmPosition.validate(...setupArgs(setup)) ?? null) as IllegalSetup | null;
  }

  // The position, with castling rights and an en passant square the board can't have dropped. Throws an
  // IllegalSetupError if it is not a legal position.
  static fromSetup(setup: Setup): Position {
    return new Position(core.call(() => core.WasmPosition.fromSetup(...setupArgs(setup))));
  }

  static fromFen(fen: string): Position {
    return new Position(core.call(() => core.WasmPosition.fromFen(fen)));
  }

  get board(): Board {
    return new Board(this.#pos.squares());
  }

  get turn(): Color {
    return this.#pos.white() ? "white" : "black";
  }

  get castling(): number {
    return this.#pos.castling();
  }

  // The square a pawn passed over on the last move, whether or not it can be taken there
  get epSquare(): Square | undefined {
    const ep = this.#pos.ep();
    return ep < 0 ? undefined : ep;
  }

  get halfmoves(): number {
    return this.#pos.halfmoves();
  }

  get fullmoves(): number {
    return this.#pos.fullmoves();
  }

  // The setup, with the en passant square only if a pawn can legally take there
  toSetup(): Setup {
    return {
      board: this.board,
      turn: this.turn,
      castling: this.castling,
      epSquare: this.legalEpSquare(),
      halfmoves: this.halfmoves,
      fullmoves: this.fullmoves
    };
  }

  fen(): string {
    return this.#pos.fen();
  }

  clone(): Position {
    return new Position(this.#pos.copy());
  }

  isCheck(): boolean {
    return this.#pos.isCheck();
  }

  // Every legal move, by the square it is from, then the square it goes to (castling counts as going to the rook's
  // square), with promotions queen first
  legalMoves(): Move[] {
    return Array.from(this.#pos.legalMoves(), decodeMove);
  }

  isLegal(move: Move): boolean {
    return this.#pos.isLegal(encodeMove(move));
  }

  // Plays a move. Throws if it is not legal.
  play(move: Move) {
    core.call(() => this.#pos.play(encodeMove(move)));
  }

  isCheckmate(): boolean {
    return this.#pos.isCheckmate();
  }

  isStalemate(): boolean {
    return this.#pos.isStalemate();
  }

  // Neither side has the pieces to mate, even with the other's help
  isInsufficientMaterial(): boolean {
    return this.#pos.isInsufficientMaterial();
  }

  // The game's result, if it is over by checkmate, stalemate or insufficient material
  outcome(): Outcome | undefined {
    const outcome = this.#pos.outcome();
    if (outcome < 0) {
      return undefined;
    }
    if (outcome === 0) {
      return { winner: undefined };
    }
    return { winner: outcome === 1 ? "white" : "black" };
  }

  legalEpSquare(): Square | undefined {
    const ep = this.#pos.legalEpSquare();
    return ep < 0 ? undefined : ep;
  }
}

// Reads a FEN. Missing fields after the board take their usual values. Throws a FenError if it can't be read.
export const parseFen = (fen: string): Setup => {
  const fields = core.call(() => core.parseFen(fen));
  return {
    board: new Board(Int8Array.from(fields.subarray(0, 64))),
    turn: fields[64] === 1 ? "white" : "black",
    castling: fields[65],
    epSquare: fields[66] < 0 ? undefined : fields[66],
    halfmoves: fields[67],
    fullmoves: fields[68]
  };
};

export const makeFen = (setup: Setup): string => core.makeFen(...setupArgs(setup));
