#!/usr/bin/env bash
# The gate of record for YuwpKit: run it on a Mac with a Metal 4 GPU (the Mac Studio)
# before every tag. Hosted macOS runners have no Metal 4.
#
# Runs every step, prints one PASS/FAIL line per step, and exits non-zero if any failed.
# Step logs go to .build/gate/. Step 3 round-trips the asr-stream wire fixtures through
# DictationCore; step 4 replays text traces through DictationCore.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG_DIR="$ROOT/.build/gate"
rm -rf "$LOG_DIR"
mkdir -p "$LOG_DIR"

# Files allowed over the size limit; each committed Core ML model is named here.
SIZE_LIMIT=$((5 * 1024 * 1024))
SIZE_ALLOWLIST=(
  "Sources/CohereKit/Resources/silero_vad.mlmodelc/"
)

failed=0
step() {
  local name="$1" log="$LOG_DIR/$2.log"
  shift 2
  if "$@" > "$log" 2>&1; then
    echo "PASS  $name"
  else
    echo "FAIL  $name (log: ${log#"$ROOT"/})"
    failed=1
  fi
}

swift_build_test() {
  swift build && swift test
}

xcode_compile() {
  local scheme destination
  for scheme in CohereKit DictationCore DictationAudio DictationRemote DictationTesting; do
    for destination in "generic/platform=iOS" "generic/platform=iOS Simulator" "generic/platform=macOS,variant=Mac Catalyst"; do
      echo "== $scheme $destination"
      xcodebuild build -scheme "$scheme" -destination "$destination" \
        -derivedDataPath "$ROOT/.build/xcode" -quiet || return 1
    done
  done
}

wire_fixtures() {
  swift test --filter ASRStreamWireFixtureTests
}

trace_replay() {
  swift test --filter DictationTraceReplayTests
}

metallib_check() {
  local tmp
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/yuwpkit-metallib.XXXXXX")"
  scripts/build-metallib.sh --all "$tmp" &&
    diff -r "$tmp" Sources/CohereKit/Resources/Metal
  local status=$?
  rm -rf "$tmp"
  [ "$status" -eq 0 ] || echo "metallibs differ: run scripts/build-metallib.sh --all and commit the result"
  return "$status"
}

weights_guard() {
  local bad=0 path size allowed prefix
  # Tracked files and new files git would add.
  while IFS= read -r -d '' path; do
    case "$path" in
      *.safetensors | *.gguf | *.npz | *.pt | *.onnx)
        echo "weight file: $path"
        bad=1
        continue
        ;;
    esac
    [ -f "$path" ] || continue
    size=$(stat -f %z "$path")
    [ "$size" -gt "$SIZE_LIMIT" ] || continue
    allowed=0
    for prefix in "${SIZE_ALLOWLIST[@]}"; do
      [[ "$path" == "$prefix"* ]] && allowed=1
    done
    if [ "$allowed" -eq 0 ]; then
      echo "over 5 MB: $path ($size bytes)"
      bad=1
    fi
  done < <(git ls-files -z --cached --others --exclude-standard)
  return "$bad"
}

dependency_guard() {
  local dump="$LOG_DIR/dump-package.json" deps
  swift package dump-package > "$dump" || return 1
  deps="$(plutil -extract dependencies json -o - "$dump")" || return 1
  echo "dependencies: $deps"
  [ "$deps" = "[]" ]
}

step "1 swift build + swift test" 1-swift swift_build_test
step "2 xcodebuild CohereKit, DictationCore, DictationAudio, DictationRemote, DictationTesting (iOS, iOS Simulator, Mac Catalyst)" 2-xcodebuild xcode_compile
step "3 asr-stream fixture round-trip" 3-wire-fixtures wire_fixtures
step "4 trace replay" 4-trace trace_replay
step "5 metallibs match a fresh --all build" 5-metallib metallib_check
step "6 weights guard" 6-weights weights_guard
step "7 no package dependencies" 7-dependencies dependency_guard

if [ "$failed" -ne 0 ]; then
  echo "gate: FAIL"
  exit 1
fi
echo "gate: PASS"
