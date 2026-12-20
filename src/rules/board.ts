import * as core from "../wasm/core.js";

// The pieces on the board. Squares are numbered 0 (a1) to 63 (h8), a1, b1, ..., h1, a2, ..., h8.

export type Color = "white" | "black";
export type Role = "pawn" | "knight" | "bishop" | "rook" | "queen" | "king";
export type Square = number;
export type SquareName = `${"a" | "b" | "c" | "d" | "e" | "f" | "g" | "h"}${1 | 2 | 3 | 4 | 5 | 6 | 7 | 8}`;

export interface Piece {
  readonly role: Role;
  readonly color: Color;
}

export const ROLES: readonly Role[] = ["pawn", "knight", "bishop", "rook", "queen", "king"];
// A piece as a number: 0 for an empty square, 1-6 white pawn to king, 7-12 black pawn to king
export const pieceCode = (piece: Piece): number => ROLES.indexOf(piece.role) + (piece.color === "white" ? 1 : 7);
// One shared object per piece, so reading the board never allocates
export const PIECES: readonly (Piece | undefined)[] = [
  undefined,
  ...(["white", "black"] as const).flatMap((color) => ROLES.map((role) => Object.freeze({ role, color })))
];

export class Board {
  readonly squares: Int8Array;

  constructor(squares: Int8Array = new Int8Array(64)) {
    this.squares = squares;
  }

  static empty(): Board {
    return new Board();
  }

  get(square: Square): Piece | undefined {
    return PIECES[this.squares[square]];
  }

  has(square: Square): boolean {
    return this.squares[square] !== 0;
  }

  set(square: Square, piece: Piece) {
    this.squares[square] = pieceCode(piece);
  }

  take(square: Square): Piece | undefined {
    const piece = this.get(square);
    this.squares[square] = 0;
    return piece;
  }

  clone(): Board {
    return new Board(this.squares.slice());
  }
}

// The board part of a FEN, rank 8 first
export const makeBoardFen = (board: Board): string => core.makeBoardFen(board.squares);

export const parseBoardFen = (text: string): Board | undefined => {
  const squares = core.parseBoardFen(text);
  return squares === undefined ? undefined : new Board(squares);
};
