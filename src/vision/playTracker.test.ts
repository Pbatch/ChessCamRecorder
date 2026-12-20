import { describe, expect, it } from "vitest";
import { GameBoard } from "../chess/board.js";
import { START_FEN } from "../constants.js";
import { makeUpdatePayload } from "../game.js";
import { makeGame, oneHotState, videoProbs } from "../test/helpers.js";
import type { Game } from "../types.js";
import { PLAY_WEIGHTS } from "../test/playWeights.js";
import { DEFAULT_PLAY_OPTIONS, PlayTracker } from "./playTracker.js";
import * as core from "../wasm/core.js";
import { replay } from "./replay.js";

const AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
const AFTER_D4 = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1";
const AFTER_E4_E5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";
const FPS = 4;

const run = (tracker: PlayTracker, start: Game, ...scenes: [number[][], number][]): Game => {
  let game = start;
  let clock = 0;
  for (const [state, seconds] of scenes) {
    for (let i = 0; i < seconds * FPS; i++) {
      const move = tracker.update(state, clock, game);
      if (move !== null) {
        game = { ...game, ...makeUpdatePayload(move.board) };
      }
      clock += 1000 / FPS;
    }
  }
  return game;
};

// The exported weights' tensors end to end, in the order the core keeps them
const exportedWeights = (): Float32Array => {
  const tensors = core.WasmPlayTracker.tensorNames().map((name) => {
    const bytes = Uint8Array.from(atob(PLAY_WEIGHTS.tensors[name].data_b64), (char) => char.charCodeAt(0));
    return new Float32Array(bytes.buffer);
  });
  const data = new Float32Array(tensors.reduce((total, tensor) => total + tensor.length, 0));
  let offset = 0;
  for (const tensor of tensors) {
    data.set(tensor, offset);
    offset += tensor.length;
  }
  return data;
};

describe("play weights", () => {
  it("are built into the core as exported (else run scripts/export-play-weights.mjs)", () => {
    expect(core.defaultPlayWeights()).toEqual(exportedWeights());
  });

  it("are used at the operating point they were exported with", () => {
    expect(DEFAULT_PLAY_OPTIONS.tau).toBe(PLAY_WEIGHTS.default_tau);
    expect(DEFAULT_PLAY_OPTIONS.hold).toBe(PLAY_WEIGHTS.default_hold);
  });
});

describe("PlayTracker", () => {
  it("sends a move once it settles after being played", () => {
    const moves = replay(videoProbs(FPS, [START_FEN, 2], [AFTER_E4, 4]), FPS, 0, new PlayTracker());
    expect(moves.map(({ san }) => san)).toEqual(["e4"]);
    expect(moves[0].time).toBeGreaterThan(2.0);
    expect(moves[0].time).toBeLessThanOrEqual(5.5);
  });

  it("never sends a move from a single stray frame of another position", () => {
    for (const stray of [AFTER_E4, AFTER_E4_E5]) {
      const game = run(
        new PlayTracker(),
        makeGame(),
        [oneHotState(START_FEN), 1],
        [oneHotState(stray), 0.25],
        [oneHotState(START_FEN), 3]
      );
      expect(game.moves).toBe("");
    }
  });

  it("sends one move only, as the next comes from the opponent", () => {
    const game = run(
      new PlayTracker(),
      makeGame(),
      [oneHotState(START_FEN), 1],
      [oneHotState(AFTER_E4), 4],
      [oneHotState(AFTER_E4_E5), 4]
    );
    expect(game.moves).toBe("1. e4");
  });

  it("ignores opponent turn and handles behind state after opponent move", () => {
    const tracker = new PlayTracker({ color: "black" });
    const afterE4 = new GameBoard(START_FEN);
    afterE4.playSan("e4");

    let game = makeGame();
    const startFrame = oneHotState(START_FEN);
    const e4Frame = oneHotState(AFTER_E4);
    const e5Frame = oneHotState(AFTER_E4_E5);

    // White's turn -> black tracker waits
    for (let i = 0; i < 6; i++) {
      expect(tracker.update(startFrame, i * 250, game)).toBeNull();
    }

    // Opponent's 1. e4 arrives before the physical board shows it ("behind")
    game = { ...game, ...makeUpdatePayload(afterE4, true) };
    for (let i = 6; i < 14; i++) {
      expect(tracker.update(startFrame, i * 250, game)).toBeNull();
    }

    // Opponent's 1. e4 appears on the board -> still no move from black
    for (let i = 14; i < 20; i++) {
      expect(tracker.update(e4Frame, i * 250, game)).toBeNull();
    }

    // Black plays 1... e5
    let detected: string | null = null;
    for (let i = 20; i < 36; i++) {
      const move = tracker.update(e5Frame, i * 250, game);
      if (move !== null) {
        detected = move.board.history.at(-1)?.san ?? null;
        break;
      }
    }
    expect(detected).toBe("e5");
  });

  it("works at variable / lower FPS (2 fps)", () => {
    const tracker = new PlayTracker({ color: "white" });
    const startFrame = oneHotState(START_FEN);
    const d4Frame = oneHotState(AFTER_D4);
    const game = makeGame();

    for (let i = 0; i < 4; i++) {
      expect(tracker.update(startFrame, i * 500, game)).toBeNull();
    }

    let detected: string | null = null;
    for (let i = 4; i < 16; i++) {
      const move = tracker.update(d4Frame, i * 500, game);
      if (move !== null) {
        detected = move.board.history.at(-1)?.san ?? null;
        break;
      }
    }
    expect(detected).toBe("d4");
  });

  it("reads neither side's moves on the wrong turn once color is set", () => {
    const tracker = new PlayTracker({ color: "black" });
    const game = run(tracker, makeGame(), [oneHotState(START_FEN), 1], [oneHotState(AFTER_E4), 4]);
    expect(game.moves).toBe("");
    tracker.setColor("white");
    const game2 = run(tracker, makeGame(), [oneHotState(START_FEN), 1], [oneHotState(AFTER_E4), 4]);
    expect(game2.moves).toBe("1. e4");
  });
});
