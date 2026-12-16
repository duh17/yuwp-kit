# YuwpKit

YuwpKit is the on-device audio kit shared by [Oppi](https://github.com/duh17/oppi) and
[Yuwp](https://github.com/duh17/yuwp). It is one Swift package with no external
dependencies: Apple frameworks only.

## Direction

The servers (`yuwp-asr`) and the clients (Oppi on iOS with UIKit, the Yuwp Mac app with
AppKit) share the same code wherever possible. Today that is the Cohere Transcribe engine.
Later steps move the dictation logic here, then the UI-adjacent parts (`DictationText`), so
both platforms share them. The package has zero external dependencies and never depends on
MLX.

## Products

| Product | Kind | What it is |
|---|---|---|
| `CohereKit` | library | Cohere Transcribe 2 on Metal 4: front end, encoder and decoder, live session, final-pass planning, word timing, Silero VAD pause detection, and the model converter |
| `DictationCore` | library | Shared dictation types (Foundation only): events, take state, correction phases, text rules, word diff and UTF-16 revision offsets |
| `DictationTesting` | library | Codable trace rows, `ManualDictationClock` and deterministic trace replay through `DictationTake` |
| `dictation-replay` | executable (macOS) | Replays audio through the live pipeline and writes step rows; also `convert`, `eval`, `word-times` and kernel checks. It is Oppi's former `CohereBench`, so its usage text still says `CohereBench` |

Platforms: iOS 26 and macOS 14. Code that needs Metal 4 is marked `@available(iOS 26,
macOS 26, *)`.

### Metal shaders

SwiftPM cannot compile Metal 4 shaders, so the package ships them prebuilt in CohereKit's
resource bundle: `Sources/CohereKit/Resources/Metal/Cohere-{iphoneos,iphonesimulator,macosx}.metallib`
and `metallib.stamp`. Load this platform's file with:

```swift
import CohereKit

let engine = try await CohereEngine(
    modelDirectory: modelDirectory,
    metallibURL: try CohereKit.metallibURL()
)
```

`metallibURL()` throws `CohereMetallibError.metallibMissing` when the resource bundle is not
where SwiftPM puts it, and on Mac Catalyst, which does not run Cohere. When a `.metal` file
changes, run `scripts/build-metallib.sh --all` and commit the regenerated files.

### Models

Cohere weights are never in this repo or in the apps' bundles. Each app downloads them and
converts them locally with `CohereConverter.convert(snapshot:to:format: .nano8)`
(`dictation-replay convert <snapshot> <out>` from the command line).

## Using it from an app

Pin an exact tag and commit `Package.resolved`:

- **Oppi** (`project.yml`, XcodeGen):
  `YuwpKit: { url: https://github.com/duh17/yuwp-kit, exactVersion: 0.1.0 }`
- **Yuwp** (`Package.swift`):
  `.package(url: "https://github.com/duh17/yuwp-kit", exact: "0.1.0")`

To work against a local checkout without a tag:

- **Oppi:** `YUWPKIT_PATH=~/workspace/yuwp-kit clients/apple/scripts/generate-project.sh`
  (arrives with Oppi's switch to the kit).
- **Yuwp:** `swift package edit yuwp-kit --path ~/workspace/yuwp-kit`, then
  `swift package unedit yuwp-kit`. SwiftPM names the package after its URL, and `edit`
  resolves the pinned tag first, so the tag must already be on GitHub.

A shared change lands here first and is tagged; each app then bumps its pin on its own.

## The gate

`scripts/gate.sh` is the gate of record. Run it on a Mac with a Metal 4 GPU before every
tag; hosted runners have no Metal 4. It prints one PASS or FAIL line per step and exits
non-zero if any step failed:

1. `swift build` and `swift test`, including the Metal 4 tests.
2. `xcodebuild` compile of `CohereKit`, `DictationCore` and `DictationTesting` for iOS, iOS Simulator and Mac Catalyst.
4. Trace replay through `DictationTake` at fixed instants.
5. Rebuild the metallibs with `--all` into a temp dir and byte-compare with the committed
   files.
6. Weights guard: no `*.safetensors`, `*.gguf`, `*.npz`, `*.pt` or `*.onnx`, and no file over
   5 MB outside the allowlist.
7. Dependency guard: `swift package dump-package` shows no dependencies.

Step 3 (wire fixtures) arrives with the slice that adds them.

## Licence

MIT; see [LICENSE](LICENSE). Third-party material and its licences are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
