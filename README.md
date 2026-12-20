# @chesscam/recorder

[![npm](https://img.shields.io/npm/v/@chesscam/recorder)](https://www.npmjs.com/package/@chesscam/recorder)

Point a camera at a real chess board and get the moves as they're played. Everything runs in the browser: no server,
no uploads.

This is the move detection from [ChessCam](https://www.chesscam.net), as a library. It works with a live camera, a
video file or a video stream.

## Install

```
npm install @chesscam/recorder
```

## Quick start

```ts
import { createRecorder, loadModel } from "@chesscam/recorder";

// 1. Load the model (about 22 MB, downloaded once)
const model = await loadModel();

// 2. Point a recorder at a <video> showing the board
const recorder = createRecorder({
  model,
  video: document.querySelector("video")!,
  onUpdate: (game) => console.log(game.moves) // e.g. "1. e4 e5 2. Nf3"
});

// 3. Start recording when the game starts
recorder.start();

// 4. When the game ends, stop and save it as PGN
recorder.pause();
const pgn = recorder.pgn({ White: "Alice", Black: "Bob" });
```

For a full working page with a camera or video file, see [`examples/demo`](examples/demo).

## Good to know

- **It finds the board itself.** The recorder looks for the board in the whole frame, then reads a crop around it,
  moving the crop if the camera moves. No moves are read while it's looking. `onRoi` tells you where the crop is (for
  example, to draw it), and `null` while it's still looking. If it picks the wrong area, pass the rectangle around the
  board yourself as `roi` (in video pixels), or later with `setRoi`; `setRoi(null)` goes back to finding it.
- **Start when the game starts.** Anything else on camera (an empty board, hands setting up the pieces) can be mistaken
  for moves.
- **Earlier moves can change.** If the recorder realises it misread a move, often because a hand was in the way, it
  fixes it a few seconds later. Always show the whole `game.moves` from each `onUpdate`, not just the newest move.
- **Which videos work.** Anything a `<video>` element can play and the page can read the pixels of: a camera, a local
  file, a WebRTC stream, or HLS/DASH served with CORS. YouTube or Twitch embeds and DRM-protected video can't be read.

## Setup with a bundler

The model runs in a web worker, which Vite and webpack pick up automatically. With Vite, add this to your config so the
worker file is found:

```ts
optimizeDeps: { exclude: ["@chesscam/recorder"] }
```

## Making it faster (optional)

By default the model runs on one thread, about 6 frames a second on a Pixel 7a. That's already more than the 4 frames
a second it reads by default. To use up to four threads (about 15 frames a second):

1. Send these headers with your page:

   ```
   Cross-Origin-Opener-Policy: same-origin
   Cross-Origin-Embedder-Policy: credentialless
   ```

2. Serve the LiteRT.js runtime from your own site: copy `node_modules/@litertjs/core/wasm/` into your public files and
   pass its URL with `loadModel({ wasmUrl: "/litert/" })`. It must be version `LITERT_VERSION`.

Serving the runtime yourself also lets the recorder work offline. You can host the model file yourself too, with
`loadModel({ modelUrl })`. By default it comes from Hugging Face.

## API

### `loadModel(options?)`

Loads the model and returns a promise of it. Calling it again returns the same model.

| Option | What it does |
|---|---|
| `modelUrl` | Load the `.tflite` model from here instead of Hugging Face |
| `wasmUrl` | Load the LiteRT.js runtime from here (a folder URL ending in `/`) instead of jsDelivr |

### `createRecorder(options)`

Creates a recorder. It starts paused; call `start()` to begin.

| Option | What it does |
|---|---|
| `model` | The model from `loadModel()` (required) |
| `video` | The `<video>` element to read (required) |
| `roi` | Where the board is: `{ x, y, width, height }` in video pixels |
| `start` | The starting position as FEN, if not the normal start |
| `timed` | Record how long each move took, saved in the PGN (default `true`) |
| `play` | Play one side against an online opponent: only report the user's move, once it's certain (about 1.75 s after it's played), and pass each of the opponent's moves with `setGame` and `fromOpponent`. The board may lag behind the opponent's move while the user copies it over. |
| `color` | In play mode, the side the user plays, or `null` (the default) to read whichever side is to move |
| `maxFps` | How many frames a second to read (default 4) |
| `onUpdate(game)` | Called whenever the moves change |
| `onError(error)` | Called when a frame fails. Recording carries on. |
| `onFps(fps)` | The current frame rate, about once a second (`null` once it stops) |
| `onOrientation(corners)` | Called when it works out which way round the board is |
| `onRoi(roi)` | Where the board is, whenever it moves, or `null` while it's still looking |
| `onDetect(detection)` | Called with the raw result of every frame |

A recorder has these methods and properties:

| | What it does |
|---|---|
| `start()` / `pause()` | Start or pause reading. Paused time doesn't count towards move times. |
| `game` | The game so far |
| `running` | Whether it's currently reading frames |
| `pgn(headers?)` | The game as PGN text, with any headers you pass (e.g. `White`, `Event`) |
| `reset(start?)` | Start a new game |
| `setGame({ moves, start?, fromOpponent?, times? })` | Replace the game yourself, e.g. for a takeback or an online opponent's move |
| `setRoi(roi)` / `setVideo(video)` | Change where the board is (`null` to find it again), or which video to read |
| `setColor(color)` | Change the side the user plays in play mode |
| `destroy()` | Stop and clean up |

A **game** has:

| | |
|---|---|
| `moves` | The moves so far, e.g. `"1. e4 e5 2. Nf3"` |
| `fen` | The current position |
| `start` | The starting position |
| `lastMove` | The last move, e.g. `"g1f3"` |
| `fromOpponent` | Whether the last move came from `setGame` rather than the board |
| `times` | When each move was played, in ms since recording started |

### `readPosition(model, video, roi?, turn?)`

Reads the current position from the board, to start recording a game that's already under way. Returns
`{ ok: true, fen }`, or `{ ok: false, problem }` if the board doesn't show a legal position (e.g. `"kings"`,
`"pawns-on-backrank"`).

### Errors

Errors are a `RecorderError` with a `code`, so you can show your own message:

| Code | Meaning |
|---|---|
| `not-ready` | The model isn't loaded or the video hasn't got a frame yet |
| `worker-stopped` | The model's worker crashed, e.g. out of memory |
| `unloaded` | The model was deleted |
| `detection-failed` | Something else went wrong; see `error.message` |

### Games, moves and rules

For apps that keep the game themselves (e.g. in a store) and pass changes to the recorder with `setGame`:

| Export | |
|---|---|
| `newGame(start?)`, `makePgn(game, headers?)` | A game with no moves, and a game as PGN |
| `makeBoard(game)`, `GameBoard` | The board after a game's moves, to play more (`playSan`, `playUci`, `undo`) and read its `moves`, `fen`, `history` |
| `makeUpdatePayload(board, fromOpponent?)` | A board's `moves`, `fen`, `lastMove` and `fromOpponent`, for a `Game` |
| `getMoveText(board)` | The last one or two moves, numbered, e.g. `3...Nc6 4.Bb5` |
| `replay(probs, fps, start?)` | Runs saved model outputs through the tracking, frame by frame, giving the moves and when each was played; for scoring the tracking on recorded games |
| `replayPlay(probs, fps, options)` | The same, as play mode runs: the user plays one side, and the other side's moves come from a simulated Lichess before the board shows them; gives each move sent, and whether Lichess took it |
| `BeamTracker`, `PlayTracker`, `DEFAULT_PLAY_OPTIONS`, `PLAY_WEIGHTS` | The move trackers (`PlayTracker` for play mode, `BeamTracker` otherwise), and play mode's settings and the weights of its move scorer, to replay with other settings |
| `videoReady(video)` | Whether a `<video>` has a frame that can be read |
| `getOrientation(direction)` | The board's corners, clockwise from the top left, given which way rank 8 faces |
| `START_FEN` | The normal starting position |
| `DEFAULT_MODEL_URL`, `DEFAULT_WASM_URL`, `LITERT_VERSION` | Where the model and LiteRT.js runtime load from by default, and the runtime version they need |

The chess rules are exported too: `Position` (legal moves, `play`, `isCheck`, `outcome`, `fen()`), `parseFen`,
`makeFen`, `parseSan`, `makeSan`, `parseUci`, `makeUci`, and the types `Color`, `Role`, `Piece`, `Square`,
`SquareName` and `Move`. Castling is the king's two-square move, e.g. `e1g1`.

## Development

The chess rules, the move tracking and what the recorder does with each frame read (`Session`, in
`rust/core/src/session.rs`) are written in Rust (`rust/core`) and run as WebAssembly (`rust/wasm` has the bindings). A
native app drives a `Session` the way `src/recorder.ts` does: it runs the camera, the model and the loop, and the
session decides the rest. The module is built into `src/wasm/pkg` and inlined into the package as base64, so it loads
synchronously and there is no extra file for an app to serve. The TypeScript in `src/` keeps the public API and runs the
model, the camera and the recorder's loop. Play mode's weights are built into the core (`rust/core/data`); after
changing `src/vision/playWeights.ts`, run `node scripts/export-play-weights.mjs`. Building needs Rust with the
WebAssembly target, and wasm-bindgen's CLI at the version `rust/wasm/Cargo.toml` pins:

```
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130
npm install
npm run check   # tests (TypeScript and Rust), types, lint
npm run build   # builds dist/
```

### Native apps (Android, iOS)

`rust/ffi` exposes the same core to Kotlin and Swift through [UniFFI](https://mozilla.github.io/uniffi-rs/): `Session`
(the recorder's per-frame logic), `GameBoard`, `makePgn`, `detectionFromOutputs` and the game types. The app runs the
camera, the model and the loop, as `src/recorder.ts` does: it calls `session.tick` often, and when a frame is due it
notes `session.epoch()`, reads `session.crop()` of the frame (the whole frame when there is none) and passes the read to
`session.onRead`, which may return `Step.ReadAgain` with a region to read the same frame again in, for `onReread`.

```
scripts/build-ffi.sh           # the Kotlin (package net.chesscam.core) and Swift (module ChessCamCore) in native/
scripts/build-ffi.sh android   # and the .so for arm64-v8a and x86_64 (needs cargo-ndk and the NDK)
scripts/build-ffi.sh apple     # and ChessCamCore.xcframework (on a Mac, with the iOS targets)
scripts/test-ffi-kotlin.sh     # runs rust/ffi/tests/kotlin on the JVM (needs kotlinc and JNA_JAR)
```

Android apps can take all of this as one library, `net.chesscam:chesscam-core`, which each release publishes to this
repo's GitHub Packages (`.github/workflows/publish-android.yml`; it brings JNA and the R8 rules JNA needs). GitHub
Packages asks for a login even to read a public package: a GitHub token with `read:packages`, here in
`~/.gradle/gradle.properties` as `gpr.user` and `gpr.key`:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        maven {
            url = uri("https://maven.pkg.github.com/Pbatch/ChessCamRecorder")
            credentials {
                username = providers.gradleProperty("gpr.user").get()
                password = providers.gradleProperty("gpr.key").get()
            }
        }
    }
}

// build.gradle.kts
dependencies {
    implementation("net.chesscam:chesscam-core:0.5.0")
}
```

To build it yourself: `scripts/build-ffi.sh android`, then `gradle -p android publishToMavenLocal` (or
`assembleRelease` for the `.aar`). Apps that take the generated Kotlin and `.so` files instead also need JNA
(`net.java.dev.jna:jna:5.17.0@aar`).

To run the demo: `cd examples/demo && npm install && npm run dev`. You can add `?video=<url>&t=<start s>&roi=x,y,w,h`
to the URL to play a video, and `&wasm=<url>` to load the runtime from the page's own site.

The code came from ChessCam's `src/vision` and `src/chess` at commit `880c130`. The tracker's settings are tuned on
replays of recorded games in ChessCam's research repo.

To release: bump `version` in `package.json`, commit and push, then publish a GitHub release tagged `v<version>`
(e.g. `v0.1.1`). `.github/workflows/publish.yml` publishes it to npm with trusted publishing, so no npm token is
needed, and `.github/workflows/publish-android.yml` publishes the Android library to GitHub Packages with the
workflow's own token.

## Licence

MIT. The chess rules, SAN, FEN and PGN code is its own (`src/rules`). Its dependencies have their own licences:

- [LiteRT.js](https://www.npmjs.com/package/@litertjs/core), which runs the model, is Apache-2.0.
- The default model, [chesscam-mobilenetv4](https://huggingface.co/PBatch23888/chesscam-mobilenetv4), is MIT. It is
  downloaded at runtime, not included in the package.
