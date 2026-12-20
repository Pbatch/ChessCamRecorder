import { describe, expect, it } from "vitest";
import { START_FEN } from "../constants.js";
import { flatten } from "../vision/beamTracker.js";
import { oneHotState } from "../test/helpers.js";
import * as core from "./core.js";

// The errors for input of the wrong size
const SHORT_FRAME = /frame needs 832 numbers, not 10/u;
const SHORT_DIRECTION = /direction needs 2/u;
const SHORT_FIT = /fit needs 10/u;
const SHORT_REGION = /region needs 4/u;

// A panic in the core traps, and in a method it leaves the object borrowed, so every later call on it throws. Input
// of the wrong size has to be an error instead.
describe("the core's objects", () => {
  const frame = (): Float64Array => Float64Array.from(flatten(oneHotState(START_FEN)));

  it("throw on a frame of the wrong size, and carry on", () => {
    // Play mode's tracker reads every square of the frame
    const session = new core.WasmSession(START_FEN, false, true, -1, false, undefined);
    session.start();
    session.tick(0, 1);
    expect(() => session.onRead(session.epoch(), frame().subarray(0, 10), undefined, undefined, 640, 480)).toThrow(
      SHORT_FRAME
    );
    expect(() => session.onRead(session.epoch(), frame(), [1], undefined, 640, 480)).toThrow(SHORT_DIRECTION);
    expect(() => session.onRead(session.epoch(), frame(), undefined, [1, 2, 3], 640, 480)).toThrow(SHORT_FIT);
    expect(() => session.setRoi([1, 2])).toThrow(SHORT_REGION);
    session.tick(250, 1);
    const step = session.onRead(session.epoch(), frame(), undefined, undefined, 640, 480);
    expect(step.kind()).toBe(3);
    step.free();
    session.free();
  });

  it("throw on a tracker's frame of the wrong size, and carry on", () => {
    const tracker = new core.WasmPlayTracker(-1, 0.95, 0);
    expect(() => tracker.update(frame().subarray(0, 10), 0, START_FEN, "")).toThrow(SHORT_FRAME);
    expect(tracker.update(frame(), 250, START_FEN, "")).toBeUndefined();
    tracker.free();
  });

  it("throw on a crop's fit of the wrong size, and carry on", () => {
    const crop = new core.WasmAutoCrop();
    expect(() => crop.update([1], 640, 480, 0)).toThrow(SHORT_FIT);
    expect(crop.update(undefined, 640, 480, 0)).toBe(false);
    crop.free();
  });
});
