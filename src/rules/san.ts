import { decodeMove, encodeMove, type Move, type Position, wasmOf } from "./position.js";
import * as core from "../wasm/core.js";

// e.g. e2e4, e7e8q, e1g1 for castling
export const makeUci = (move: Move): string => core.makeUci(encodeMove(move));

export const parseUci = (uci: string): Move | undefined => {
  const code = core.parseUci(uci);
  return (code < 0) ? undefined : decodeMove(code);
}

// The move in SAN, e.g. Nbd7, exd5, O-O, e8=Q+, Qh4#. Throws if the move is not legal.
export const makeSan = (pos: Position, move: Move): string =>
  core.call(() => wasmOf(pos).makeSan(encodeMove(move)));

// The legal move a SAN names, or undefined if it names none or more than one. Accepts O-O and 0-0, and check and
// annotation marks.
export const parseSan = (pos: Position, san: string): Move | undefined => {
  const code = wasmOf(pos).parseSan(san);
  return (code < 0) ? undefined : decodeMove(code);
}
