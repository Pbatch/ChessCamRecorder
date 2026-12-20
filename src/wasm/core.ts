// The Rust core (rust/), compiled to WebAssembly and instantiated when this module loads, so everything built on it
// stays synchronous. The module is about 400 kB, inlined as base64 so there is no file for an app to serve.
import bytes from "./pkg/bytes.js";
import { initSync } from "./pkg/chesscam_wasm.js";
import { FenError, type IllegalSetup, IllegalSetupError } from "../rules/errors.js";

const decode = (text: string): Uint8Array<ArrayBuffer> => {
  const { fromBase64 } = Uint8Array as unknown as { fromBase64?: (text: string) => Uint8Array<ArrayBuffer> };
  if (fromBase64 !== undefined) {
    return fromBase64(text);
  }
  const binary = atob(text);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
};

initSync({ module: decode(bytes) });

export * from "./pkg/chesscam_wasm.js";

// Runs a call into the core, turning the errors it throws as text ("fen:<fen>", "illegal:<reason>") into the
// package's errors
export const call = <T>(f: () => T): T => {
  try {
    return f();
  } catch (error) {
    if (typeof error !== "string") {
      throw error;
    }
    if (error.startsWith("fen:")) {
      throw new FenError(error.slice(4), { cause: error });
    }
    if (error.startsWith("illegal:")) {
      throw new IllegalSetupError(error.slice(8) as IllegalSetup, { cause: error });
    }
    throw new Error(error, { cause: error });
  }
};
