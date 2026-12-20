// Region of interest, in video pixels
export interface Roi {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type CornerName = "a8" | "h8" | "h1" | "a1";

export interface Game {
  // The position after the moves, as FEN
  fen: string;
  // Numbered SAN from the start position, e.g. "1. e4 e5 2. Nf3"
  moves: string;
  // The start position, as FEN
  start: string;
  // The last move in UCI, or "" before any move
  lastMove: string;
  // Whether the last move came from outside the board (e.g. an online opponent), not from the camera
  fromOpponent: boolean;
  // For a timed game, the ms since recording started at each move; otherwise empty
  times: number[];
}

// What the tracker needs to know of the game
export type TrackedGame = Pick<Game, "start" | "moves" | "fromOpponent">;
