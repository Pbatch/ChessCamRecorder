// Why a setup is not a legal position
export type IllegalSetup = "empty" | "kings" | "opposite-check" | "pawns-on-backrank";

export class IllegalSetupError extends Error {
  readonly reason: IllegalSetup;

  constructor(reason: IllegalSetup) {
    super(`Illegal position: ${reason}`);
    this.name = "IllegalSetupError";
    this.reason = reason;
  }
}

export class FenError extends Error {
  constructor(fen: string) {
    super(`Invalid FEN: ${fen}`);
    this.name = "FenError";
  }
}
