import { Board, type Color } from "../rules/board.js";
import type { IllegalSetup } from "../rules/errors.js";
import { emptySetup, makeFen, Position } from "../rules/position.js";
import { NUM_LABELS, zeros } from "../constants.js";
import { RecorderError } from "../errors.js";
import type { Roi } from "../types.js";
import * as core from "../wasm/core.js";
import type { Model } from "./model.js";
import { videoReady } from "./video.js";

// Why a board read from the camera isn't a legal position
export type PositionProblem = IllegalSetup;

export type ReadPositionResult = { ok: true; fen: string } | { ok: false; problem: PositionProblem };

const NUM_FRAMES: number = 3;

const flatState = (state: number[][]): Float64Array => Float64Array.from(state.flat());

// King squares (black, white) with the highest combined score
export const kingSquares = (state: number[][]): [number, number] => {
  const [black, white] = core.kingSquares(flatState(state));
  return [black, white];
};

// Model state -> most likely board, with exactly one king per side
export const stateToBoard = (state: number[][]): Board => new Board(core.stateToBoard(flatState(state)));

// Reads the position on the board, averaged over a few frames so one blurry frame doesn't decide it, with `turn` to
// move. Use it to start a game from a position other than the start.
export const readPosition = async (
  model: Model,
  video: HTMLVideoElement,
  roi: Roi | null = null,
  turn: Color = "white"
): Promise<ReadPositionResult> => {
  const average: number[][] = zeros(64, NUM_LABELS);
  for (let frame = 0; frame < NUM_FRAMES; frame++) {
    if (frame > 0) {
      // biome-ignore lint/performance/noAwaitInLoops: each frame is read after the one before
      await new Promise(requestAnimationFrame);
    }
    if (!videoReady(video)) {
      throw new RecorderError("not-ready", "The video has no frame to read");
    }
    const { update } = await model.detect(video, roi);
    for (let i = 0; i < 64; i++) {
      for (let j = 0; j < NUM_LABELS; j++) {
        average[i][j] += update[i][j] / NUM_FRAMES;
      }
    }
  }

  const setup = emptySetup();
  setup.board = stateToBoard(average);
  setup.turn = turn;

  const problem = Position.validate(setup);
  if (problem !== null) {
    return { ok: false, problem };
  }
  return { ok: true, fen: makeFen(setup) };
};
