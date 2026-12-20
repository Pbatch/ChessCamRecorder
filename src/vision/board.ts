import type { Roi } from "../types.js";
import * as core from "../wasm/core.js";

// Fitting the board to the model's square positions: a homography from board units to video pixels, which gives the
// board's outer corners even where the model can't see them.

// Board units: (0, 0) is a8's outer corner, x runs along the files a->h and y along the ranks 8->1, one per square
export interface BoardFit {
  // The board's outer corners in video pixels: a8, h8, h1, a1
  corners: number[][],
  // Squares whose position agrees with the fitted board, of 64. Few agree when a hand covers the board.
  inliers: number,
  // How sure the model is of where the squares are: their median sigma, in squares of the fitted board. With no board
  // in view (or a blank frame) the model is unsure of every square, so they all agree with whatever board is fitted,
  // and this is what gives it away: about 0.1 for a crop of the board, 0.3 for a whole frame showing one, and over 2
  // for an image with no board.
  sigma: number
}

// Squares that must agree with a fit for it to count, of 64
export const MIN_INLIERS = 40;
// The most sigma (in squares) a fit may have to count. Passes 91% of whole frames with a board and 97% of crops of
// one, and 3% of images without one, as measured on the YunkerChess and ChessFlow test videos.
export const MAX_SIGMA = 0.6;

const flat = (corners: number[][]): Float64Array => Float64Array.from(corners.flat());

const pairs = (values: ArrayLike<number>): number[][] =>
  Array.from({ length: values.length / 2 }, (_, i) => [values[2 * i], values[2 * i + 1]]);

// Whether the four corners make a convex shape, as a board seen by a camera does: each turn along them is the same way
export const convex = (corners: number[][]): boolean => core.convex(flat(corners));

// Whether a fit is surely of a board: most squares agree with it, the model is sure where they are, and it is the
// shape of one
export const goodFit = (fit: BoardFit | null): fit is BoardFit =>
  (fit !== null) && core.goodFit(Float64Array.from([...fit.corners.flat(), fit.inliers, fit.sigma]));

// A point through a homography (3x3, rows)
export const project = (h: number[][], [x, y]: number[]): number[] => Array.from(core.project(flat(h), x, y));

// Fits the board to the model's square positions, (x, y, sigma) per square in FEN order in [0, 1] input coordinates,
// from a read of `rect` of the video (in video pixels). Null when no board can be fitted.
export const fitBoard = (positions: Float32Array, rect: Roi): BoardFit | null => {
  const fit = core.fitBoard(positions, rect.x, rect.y, rect.width, rect.height);
  return (fit === undefined) ? null : { corners: pairs(fit.subarray(0, 8)), inliers: fit[8], sigma: fit[9] };
}

// The rectangle around a board's corners
export const boundingBox = (corners: number[][]): Roi => {
  const [x, y, width, height] = core.boundingBox(flat(corners));
  return { x, y, width, height };
}

// Direction of rank 8 in video pixels, from the board's corners
export const boardDirection = (corners: number[][]): number[] => Array.from(core.boardDirection(flat(corners)));
