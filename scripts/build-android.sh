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
# The same build as .github/workflows/release.yml: symbol tables out (the JNI exports stay
# in .dynsym), 16 KB pages as Google Play requires for Android 15+ devices.
export CARGO_PROFILE_RELEASE_STRIP=symbols
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
export CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
cargo ndk "${targets[@]}" -P "$API" -o "$out/jniLibs" build --release --locked -p redimnet-jni "$@"
mkdir -p "$out/java" && cp -r crates/redimnet-jni/java/. "$out/java/"

mkdir -p dist
zip_path="$PWD/dist/redimnet-jni-android-$version.zip"
rm -f "$zip_path"
(cd "$out" && zip -qr "$zip_path" jniLibs java)
echo "$zip_path"
(cd "$out" && find jniLibs -name '*.so' -exec ls -l {} \;)
