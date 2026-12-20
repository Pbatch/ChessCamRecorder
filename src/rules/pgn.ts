import * as core from "../wasm/core.js";

// The SAN in PGN move text, e.g. "1. e4 e5 2. Nf3" or "1...e5", skipping move numbers, comments, variations, NAGs
// and the result
export const parseMoveText = (text: string): string[] => core.parseMoveText(text);

// Seconds as H:MM:SS, for [%emt] and [%clk]
export const makeClock = (seconds: number): string => core.makeClock(seconds);
