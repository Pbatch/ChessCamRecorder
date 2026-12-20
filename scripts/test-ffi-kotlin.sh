#!/usr/bin/env bash
# Compiles the generated Kotlin with rust/ffi/tests/kotlin and runs it on the JVM against the host library.
# Needs kotlinc on the PATH (or KOTLINC) and JNA's jar (JNA_JAR), as Android apps get it from Maven.
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/build-ffi.sh
build=rust/target/kotlin-test
rm -rf "$build"
mkdir -p "$build"
"${KOTLINC:-kotlinc}" -nowarn -cp "$JNA_JAR" native/kotlin/net/chesscam/core/*.kt rust/ffi/tests/kotlin/*.kt -d "$build/test.jar"
java --enable-native-access=ALL-UNNAMED -Djna.library.path=rust/target/release -cp "$build/test.jar:$JNA_JAR:$(dirname "$(readlink -f "$(command -v "${KOTLINC:-kotlinc}")")")/../lib/kotlin-stdlib.jar" SessionTestKt
