import type { Roi } from "../types.js";
import * as core from "../wasm/core.js";
import type { BoardFit } from "./board.js";

// Finds the board and keeps a crop around it, for a recorder given no region. With no crop yet, the whole frame is
// read and the board fitted to it; once a fit is good, the crop is its box padded on every side. A board small in the
// frame is rarely fitted surely enough from the whole frame, so a rougher fit proposes a crop (propose), the same
// frame is read again in it, and that read's fit decides. Each read of the
// crop fits the board again, and the crop moves when the board comes near its edge, drifts or changes size (the camera
// moved), and is dropped when no board has been fitted for a while (the camera was knocked, or the board taken away).
// The settings and their reasons are in rust/core/src/autocrop.rs.

const SETTINGS = core.cropSettings();
// Padding of the crop on every side, as a fraction of the board's box, and above the board as a fraction of its width
export const PAD: number = SETTINGS[0];
export const TOP_WIDTH_PAD: number = SETTINGS[1];
// How long without a good fit before the board counts as lost and the whole frame is read again, in ms
export const LOST_MS: number = SETTINGS[2];

const toRoi = (values: ArrayLike<number>): Roi => ({ x: values[0], y: values[1], width: values[2], height: values[3] });

const fitArray = (fit: BoardFit | null): Float64Array | undefined =>
  (fit === null) ? undefined : Float64Array.from([...fit.corners.flat(), fit.inliers, fit.sigma]);

export const padBox = (box: Roi, pad: number = PAD, topWidthPad: number = TOP_WIDTH_PAD): Roi =>
  toRoi(core.padBox(box.x, box.y, box.width, box.height, pad, topWidthPad));

export class AutoCrop {
  readonly #crop = new core.WasmAutoCrop();
  // The same object while the crop stays put, so a change can be seen with !==
  #roi: Roi | null = null;

  // The crop read, or null while the board is being looked for in the whole frame
  get roi(): Roi | null {
    return this.#roi;
  }

  // Starts looking for the board again
  reset() {
    this.#crop.reset();
    this.#roi = null;
  }

  // While the board is being looked for, the crop to read the same frame again in, from a fit of the whole frame
  // that may be of a board (a looser test than goodFit); null otherwise. The second read's fit, not this one, goes
  // to update, as a board fitted from the whole frame is too small to place the crop well.
  propose(fit: BoardFit | null, width: number, height: number): Roi | null {
    const roi = this.#crop.propose(fitArray(fit), width, height);
    return (roi === undefined) ? null : toRoi(roi);
  }

  // Takes the board fitted to a read of `this.roi` (or of the whole frame, while it is null) at time `now` in ms, in a
  // video of `width` x `height`. Returns whether the read's pieces can be used: never for a read of the whole frame,
  // and not for a read of the crop without a good fit, which was right for only 64% of squares on the test videos,
  // against 99% with one. Nothing is read while the board is being looked for.
  update(fit: BoardFit | null, width: number, height: number, now: number): boolean {
    const usable = this.#crop.update(fitArray(fit), width, height, now);
    const roi = this.#crop.roi();
    const old = this.#roi;
    if (roi === undefined) {
      this.#roi = null;
    } else if (old === null || old.x !== roi[0] || old.y !== roi[1] || old.width !== roi[2] || old.height !== roi[3]) {
      this.#roi = toRoi(roi);
    }
    return usable;
  }
}
