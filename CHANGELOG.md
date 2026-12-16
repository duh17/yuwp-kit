# Changelog

## 0.1.1

- Removed the rule-based dictionary correction API: the dictionary corrector and matcher and
  their parameter, swap, candidate and result types are gone. The final pass returns the
  model's text unchanged.
- `dictation-replay`: removed `--dictionary` and the `--dict-*` flags, and the summary row's
  `dictionary` object.

## 0.1.0

- First release: `CohereKit`, the Cohere Transcribe 2 engine, identical to Oppi's copy with
  its history, plus prebuilt Metal 4 metallibs for iPhone, iOS Simulator and macOS in the
  resource bundle and `CohereKit.metallibURL()` to load them.
- `dictation-replay`: Oppi's CohereBench (convert, eval, live replay). Without `--metallib`
  it loads the bundled metallib.
