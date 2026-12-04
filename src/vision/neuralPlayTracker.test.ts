import { describe, expect, it } from "vitest";
import { GameBoard } from "../chess/board.js";
import { EMPTY, NUM_LABELS, pieceToLabel, START_FEN } from "../constants.js";
import { makeUpdatePayload } from "../game.js";
import { parseFen } from "../rules/position.js";
import { makeGame } from "../test/helpers.js";
import { NeuralPlayTracker } from "./neuralPlayTracker.js";

const AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
const AFTER_D4 = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1";
const AFTER_E4_E5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";

// Realistic camera-like square probabilities (v3 median confidence ~0.97, entropy ~0.15)
const realisticState = (fen: string, sure = 0.96): number[][] => {
  const board = parseFen(fen).board;
  const other = (1 - sure) / (NUM_LABELS - 1);
  return Array.from({ length: 64 }, (_, sq) => {
    const piece = board.get(sq);
    const lbl = piece === undefined ? EMPTY : pieceToLabel(piece);
    return Array.from({ length: NUM_LABELS }, (_, k) => (k === lbl ? sure : other));
  });
};

describe("NeuralPlayTracker", () => {
  it("stays silent on static starting position and detects e4 once played", () => {
    const tracker = new NeuralPlayTracker({ color: "white" });
    const startFrame = realisticState(START_FEN);
    const e4Frame = realisticState(AFTER_E4);
    const game = makeGame();

    for (let i = 0; i < 20; i++) {
      expect(tracker.update(startFrame, i * 250, game)).toBeNull();
    }

    let detected: string | null = null;
    for (let i = 20; i < 36; i++) {
      const move = tracker.update(e4Frame, i * 250, game);
      if (move !== null) {
        detected = move.board.history.at(-1)?.san ?? null;
        break;
      }
    }
    expect(detected).toBe("e4");
  });

  it("ignores opponent turn and handles behind state after opponent move", () => {
    const tracker = new NeuralPlayTracker({ color: "black" });
    const afterE4 = new GameBoard(START_FEN);
    afterE4.playSan("e4");

    let game = makeGame();
    const startFrame = realisticState(START_FEN);
    const e4Frame = realisticState(AFTER_E4);
    const e5Frame = realisticState(AFTER_E4_E5);

    for (let i = 0; i < 6; i++) {
      expect(tracker.update(startFrame, i * 250, game)).toBeNull();
    }

    game = { ...game, ...makeUpdatePayload(afterE4, true) };
    for (let i = 6; i < 12; i++) {
      expect(tracker.update(startFrame, i * 250, game)).toBeNull();
    }

    for (let i = 12; i < 18; i++) {
      expect(tracker.update(e4Frame, i * 250, game)).toBeNull();
    }

    let detected: string | null = null;
    for (let i = 18; i < 32; i++) {
      const move = tracker.update(e5Frame, i * 250, game);
      if (move !== null) {
        detected = move.board.history.at(-1)?.san ?? null;
        break;
      }
    }
    expect(detected).toBe("e5");
  });

  it("works at variable / lower FPS (2 fps)", () => {
    const tracker = new NeuralPlayTracker({ color: "white" });
    const startFrame = realisticState(START_FEN);
    const d4Frame = realisticState(AFTER_D4);
    const game = makeGame();

    for (let i = 0; i < 12; i++) {
      expect(tracker.update(startFrame, i * 500, game)).toBeNull();
    }

    let detected: string | null = null;
    for (let i = 12; i < 24; i++) {
      const move = tracker.update(d4Frame, i * 500, game);
      if (move !== null) {
        detected = move.board.history.at(-1)?.san ?? null;
        break;
      }
    }
    expect(detected).toBe("d4");
  });
});
