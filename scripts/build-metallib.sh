#!/usr/bin/env bash
# Compiles Sources/CohereKit/*.metal with Metal language 4.0 into one Cohere metallib per
# platform. SwiftPM cannot pass -std=metal4.0, so the results are committed as package
# resources, and a separate library keeps each host's default.metallib compatible with
# pre-Metal-4 devices (e.g. A13 running SSHTerminalMetal.metal).
#
# Usage: scripts/build-metallib.sh --all [<out-dir>]
#   Writes Cohere-iphoneos.metallib, Cohere-iphonesimulator.metallib,
#   Cohere-macosx.metallib and metallib.stamp into <out-dir>
#   (default Sources/CohereKit/Resources/Metal). Run it whenever a .metal file changes;
#   scripts/gate.sh rebuilds into a temp dir and byte-compares with the committed files.
#   Mac Catalyst never loads Cohere, so there is no Catalyst file.
set -euo pipefail

if [ "${1:-}" != "--all" ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 --all [<out-dir>]" >&2
  exit 2
fi

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../Sources/CohereKit" && pwd)"
OUT_DIR="${2:-$SRC_DIR/Resources/Metal}"
DEPLOY="26.0"

METAL_FILES=()
for f in "$SRC_DIR"/*.metal; do
  [ -f "$f" ] && METAL_FILES+=("$f")
done
if [ "${#METAL_FILES[@]}" -eq 0 ]; then
  echo "error: no .metal files found in $SRC_DIR" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cohere-metal.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
mkdir -p "$OUT_DIR"

# <file suffix> <sdk> <target>
PLATFORMS=(
  "iphoneos iphoneos air64-apple-ios${DEPLOY}"
  "iphonesimulator iphonesimulator air64-apple-ios${DEPLOY}-simulator"
  "macosx macosx air64-apple-macos${DEPLOY}"
)

STAMP="$WORK_DIR/metallib.stamp"
{
  echo "flags: -std=metal4.0 -O2"
  echo "toolchain: $(xcrun -sdk macosx metal --version 2>&1 | head -n 1)"
  for f in "${METAL_FILES[@]}"; do
    echo "source: $(shasum -a 256 "$f" | cut -d ' ' -f 1)  $(basename "$f")"
  done
} > "$STAMP"

for entry in "${PLATFORMS[@]}"; do
  read -r name sdk target <<< "$entry"
  air_files=()
  for f in "${METAL_FILES[@]}"; do
    air="$WORK_DIR/$name-$(basename "$f" .metal).air"
    xcrun -sdk "$sdk" metal -std=metal4.0 -target "$target" -O2 -c "$f" -o "$air"
    air_files+=("$air")
  done
  out="$OUT_DIR/Cohere-$name.metallib"
  xcrun -sdk "$sdk" metallib "${air_files[@]}" -o "$out"
  echo "target: $target  $(shasum -a 256 "$out" | cut -d ' ' -f 1)  $(basename "$out")" >> "$STAMP"
  echo "note: built $(basename "$out") ($sdk, $target)"
done

cp "$STAMP" "$OUT_DIR/metallib.stamp"
echo "note: wrote $OUT_DIR/metallib.stamp"
