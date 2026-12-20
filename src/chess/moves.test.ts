// getMovesPairs is in the Rust core now, with its tests (rust/core/src/moves.rs)
import { describe, expect, it } from "vitest";
import { getMoveText } from "./moves.js";
import { makeBoard } from "./board.js";
import { makeGame } from "../test/helpers.js";

describe("getMoveText", () => {
  const blackToMove = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";

  it.each([
    ["", "", ""],
    ["1. e4", "", "1.e4"],
    ["1. e4 e5", "", "1.e4 e5"],
    ["1. e4 e5 2. Nf3", "", "1...e5 2.Nf3"],
    ["1. e4 e5 2. Nf3 Nc6", "", "2.Nf3 Nc6"],
    ["1... e5", blackToMove, "1...e5"],
    ["1... e5 2. Nf3", blackToMove, "1...e5 2.Nf3"],
    ["1... e5 2. Nf3 Nc6", blackToMove, "2.Nf3 Nc6"],
    ["20. Kf2", "4k3/8/8/8/8/8/8/4K3 w - - 0 20", "20.Kf2"],
  ])("shows %s from %s as %s", (moves, start, expected) => {
    expect(getMoveText(makeBoard(makeGame(moves, start || undefined)))).toBe(expected);
  });
});
