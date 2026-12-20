#!/usr/bin/env bash
# Builds the Rust core's native bindings (rust/ffi) and writes their Kotlin and Swift into native/, with UniFFI.
#   scripts/build-ffi.sh              the host library and the bindings, e.g. to test them on the JVM
#   scripts/build-ffi.sh android      also native/android/jniLibs/<abi>/libchesscam_ffi.so, with cargo-ndk
#                                     (rustup target add aarch64-linux-android x86_64-linux-android; ANDROID_NDK_HOME)
#   scripts/build-ffi.sh apple        also native/apple/ChessCamCore.xcframework (on a Mac, with the iOS targets)
set -euo pipefail
cd "$(dirname "$0")/.."
out=native
cargo build --manifest-path rust/Cargo.toml --release -p chesscam-ffi
case "$(uname)" in
  Darwin) host=rust/target/release/libchesscam_ffi.dylib ;;
  *) host=rust/target/release/libchesscam_ffi.so ;;
esac
# Run in rust/, as the generator reads the crate's metadata with cargo
bindgen() {
  (cd rust && cargo run --release -p chesscam-ffi --features cli --bin uniffi-bindgen -- \
    generate --library "../$host" --no-format "$@")
}
rm -rf "$out/kotlin" "$out/swift"
bindgen --language kotlin --out-dir "../$out/kotlin"
bindgen --language swift --out-dir "../$out/swift"

if [ "${1:-}" = android ]; then
  # In rust/, as cargo-ndk reads the workspace's metadata from the folder it runs in
  (cd rust && cargo ndk -t arm64-v8a -t x86_64 -o "../$out/android/jniLibs" build --release -p chesscam-ffi)
fi

if [ "${1:-}" = apple ]; then
  targets=(aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios)
  for target in "${targets[@]}"; do
    cargo build --manifest-path rust/Cargo.toml --release -p chesscam-ffi --target "$target"
  done
  sim=rust/target/ios-sim/libchesscam_ffi.a
  mkdir -p "$(dirname "$sim")"
  lipo -create rust/target/aarch64-apple-ios-sim/release/libchesscam_ffi.a \
    rust/target/x86_64-apple-ios/release/libchesscam_ffi.a -output "$sim"
  headers=rust/target/ios-headers
  rm -rf "$headers" "$out/apple/ChessCamCore.xcframework"
  mkdir -p "$headers"
  cp "$out/swift/ChessCamCoreFFI.h" "$headers/"
  cp "$out/swift/ChessCamCoreFFI.modulemap" "$headers/module.modulemap"
  xcodebuild -create-xcframework \
    -library rust/target/aarch64-apple-ios/release/libchesscam_ffi.a -headers "$headers" \
    -library "$sim" -headers "$headers" \
    -output "$out/apple/ChessCamCore.xcframework"
fi
