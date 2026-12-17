# YuwpKit repo rules

- Shared Cohere and dictation code changes land here first. The apps (Oppi, Yuwp) never edit
  a copy in place; they bump their pinned tag after a change is tagged here.
- Run `scripts/gate.sh` on a Metal 4 Mac before every tag; every step must PASS.
- Don't tag per change: let `main` accumulate and tag only when an app landing needs a published
  pin, batching everything since the last tag; fixes get patch versions. While developing, apps
  build against a local checkout (`YUWPKIT_PATH`, `swift package edit`) and pin only when landing.
- No model weights in the repo: the gate fails on weight files and on files over 5 MB outside
  its allowlist. Weights are downloaded and converted by each app.
- No package dependencies, ever (no MLX): `Package.swift` keeps `dependencies: []`.
- When a `.metal` file changes, run `scripts/build-metallib.sh --all` and commit the three
  metallibs and `metallib.stamp` with the shader change.
- Keep `THIRD_PARTY_NOTICES.md` current when code adapted from elsewhere comes in.
- CHANGELOG entries cover user-visible behaviour and wire changes only.
