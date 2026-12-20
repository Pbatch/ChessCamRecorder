//! Writes the Kotlin and Swift bindings of chesscam-ffi: see scripts/build-ffi.sh

fn main() {
    uniffi::uniffi_bindgen_main();
}
