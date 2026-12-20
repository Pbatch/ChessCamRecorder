// biome-ignore-all lint/style/noExcessiveClassesPerFile: the rules' errors belong together
// Why a setup is not a legal position
export type IllegalSetup = "empty" | "kings" | "opposite-check" | "pawns-on-backrank";

export class IllegalSetupError extends Error {
  readonly reason: IllegalSetup;

  constructor(reason: IllegalSetup, options?: ErrorOptions) {
    super(`Illegal position: ${reason}`, options);
    this.name = "IllegalSetupError";
    this.reason = reason;
  }
}

export class FenError extends Error {
  constructor(fen: string, options?: ErrorOptions) {
    super(`Invalid FEN: ${fen}`, options);
    this.name = "FenError";
  }
}
