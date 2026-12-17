# Changelog

## 0.4.1

- Fixes a crash on a real device when dictation starts: the microphone's render block was built
  on the main actor, so Swift's runtime isolation check trapped on the audio I/O thread. The
  render and delivery closures are now formed outside the main actor.

## 0.4.0

- Adds `DictationAudio` (microphone and file audio sources, capture feed, converter and
  spectrum levels) and the dictation engine protocol types in `DictationCore`.

## 0.3.1

- Fixes a crash when cancelling `ASRStreamHTTPTransport` while its session is torn down: the discard request is now tracked and awaited before teardown.

## 0.3.0

- Adds the `asr-stream` HTTP wire JSON Schema and fixtures (`Fixtures/wire/asr-stream/`,
  including UTF-16 `pause_pass` offsets), `ASRStreamWire` and `DictationTransport` in
  `DictationCore`, and the `DictationRemote` product (`ASRStreamHTTPTransport`).

## 0.2.0

- Adds `DictationCore`: shared dictation events, take state, correction phases, text rules,
  the word diff and UTF-16 revision offsets. `CohereKit` behavior is unchanged.
- Adds `DictationTesting`: Codable trace rows and `ManualDictationClock` for deterministic
  tests.

## 0.1.1

- Removed the rule-based dictionary correction API: the dictionary corrector and matcher and
  their parameter, swap, candidate and result types are gone. The final pass returns the
  model's text unchanged.
- `dictation-replay`: removed `--dictionary` and the `--dict-*` flags, and the summary row's
  `dictionary` object.
- The engine keeps its weight buffers GPU-resident (an `MTLResidencySet` on its command
  queue). New `CohereEngine.refreshResidency()` (also a `CohereLiveEngine` requirement, no-op
  by default): non-blocking and coalesced; call it while you expect to use the engine soon,
  such as on each audio feed. The live session calls it every step.
- `dictation-replay eval`: `--idle-s` and `--refresh-ms` to measure the idle gap.

## 0.1.0

- First release: `CohereKit`, the Cohere Transcribe 2 engine, identical to Oppi's copy with
  its history, plus prebuilt Metal 4 metallibs for iPhone, iOS Simulator and macOS in the
  resource bundle and `CohereKit.metallibURL()` to load them.
- `dictation-replay`: Oppi's CohereBench (convert, eval, live replay). Without `--metallib`
  it loads the bundled metallib.
