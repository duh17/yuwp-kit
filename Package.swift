// swift-tools-version: 6.0
import PackageDescription

// YuwpKit: the on-device audio kit shared by Oppi and Yuwp. CohereKit is the Cohere
// Transcribe 2 engine: front end, Metal 4 encoder/decoder, live session, final-pass
// planning and word timing. Yuwp's server runs the same live pipeline, so the floor
// stays macOS 14; anything that needs Metal 4 is marked `@available(iOS 26, macOS 26, *)`.
// No package dependencies, ever: scripts/gate.sh checks this.
let package = Package(
    name: "YuwpKit",
    platforms: [
        .macOS(.v14),
        .iOS("26.0"),
    ],
    products: [
        .library(name: "CohereKit", targets: ["CohereKit"]),
        .library(name: "DictationCore", targets: ["DictationCore"]),
        .library(name: "DictationAudio", targets: ["DictationAudio"]),
        .library(name: "DictationRemote", targets: ["DictationRemote"]),
        .library(name: "DictationTesting", targets: ["DictationTesting"]),
        .executable(name: "dictation-replay", targets: ["dictation-replay"]),
    ],
    dependencies: [],
    targets: [
        .target(
            name: "CohereKit",
            // SwiftPM cannot pass `-std=metal4.0` to its shader processing.
            // scripts/build-metallib.sh --all compiles these into Resources/Metal, and
            // `CohereKit.metallibURL()` finds this platform's file.
            exclude: ["CohereAlignmentHeads.metal", "CohereDecoder.metal", "CohereEncoder.metal"],
            resources: [
                // Silero VAD v6 (FluidInference Core ML conversion, MIT): the live session's
                // pause decision. `CohereSileroVAD()` loads it. Notices in THIRD_PARTY_NOTICES.md.
                .copy("Resources/silero_vad.mlmodelc"),
                // Prebuilt Metal 4 shaders per platform, plus the stamp that records how.
                .copy("Resources/Metal"),
            ]
        ),
        // Shared dictation types: Foundation only, no dependencies.
        .target(name: "DictationCore"),
        // Microphone and file audio sources, capture feed and conversion.
        .target(
            name: "DictationAudio",
            dependencies: ["DictationCore"]
        ),
        // Remote dictation engine and yuwp-asr HTTP transport.
        .target(
            name: "DictationRemote",
            dependencies: ["DictationCore", "DictationAudio"]
        ),
        // Trace rows and a manual clock for deterministic tests.
        .target(
            name: "DictationTesting",
            dependencies: ["DictationCore"]
        ),
        .executableTarget(
            name: "dictation-replay",
            dependencies: ["CohereKit"]
        ),
        .testTarget(
            name: "CohereKitTests",
            dependencies: ["CohereKit"]
        ),
        .testTarget(
            name: "DictationCoreTests",
            dependencies: ["DictationCore", "DictationTesting"]
        ),
        .testTarget(
            name: "DictationAudioTests",
            dependencies: ["DictationAudio", "DictationCore", "DictationTesting"]
        ),
        .testTarget(
            name: "DictationRemoteTests",
            dependencies: ["DictationAudio", "DictationCore", "DictationRemote", "DictationTesting"]
        ),
        .testTarget(
            name: "DictationTestingTests",
            dependencies: ["DictationCore", "DictationTesting"]
        ),
    ]
)
