#!/usr/bin/env bash
# Builds libredimnet_jni.so for Android and packs it with the Java wrapper:
#   dist/redimnet-jni-android-<version>.zip
#     jniLibs/<abi>/libredimnet_jni.so
#     java/io/github/rustedbytes/redimnet/*.java
#
# Needs the Android NDK (ANDROID_NDK_HOME) and cargo-ndk (`cargo install cargo-ndk`).
# usage: scripts/build-android.sh [extra cargo args, e.g. --features wgpu]
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the Android NDK}"
ABIS=${ABIS:-"arm64-v8a x86_64"}
API=${API:-24}
version=$(cargo metadata --no-deps --format-version 1 |
  sed -n 's/.*"name":"redimnet-jni","version":"\([^"]*\)".*/\1/p')

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
targets=()
for abi in $ABIS; do targets+=(-t "$abi"); done
cargo ndk "${targets[@]}" -P "$API" -o "$out/jniLibs" build --release -p redimnet-jni "$@"

strip="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$(uname -s | tr '[:upper:]' '[:lower:]')-x86_64/bin/llvm-strip"
find "$out/jniLibs" -name '*.so' -exec "$strip" --strip-unneeded {} \;
mkdir -p "$out/java" && cp -r crates/redimnet-jni/java/. "$out/java/"

mkdir -p dist
zip_path="$PWD/dist/redimnet-jni-android-$version.zip"
rm -f "$zip_path"
(cd "$out" && zip -qr "$zip_path" jniLibs java)
echo "$zip_path"
(cd "$out" && find jniLibs -name '*.so' -exec ls -l {} \;)
