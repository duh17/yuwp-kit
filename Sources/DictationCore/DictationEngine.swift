import Foundation

/// Stable identity of a dictation engine.
public struct DictationEngineID: RawRepresentable, Hashable, Sendable, Codable {
    public let rawValue: String

    public init(rawValue: String) {
        self.rawValue = rawValue
    }
}

/// What an engine can do on this device, without asking it to run a take.
public struct DictationEngineCapabilities: Sendable, Equatable, Codable {
    public let onDevice: Bool
    public let pausePass: Bool
    public let finalPass: Bool
    public let wordTiming: Bool
    public let vocabulary: Bool
    public let lateVocabulary: Bool

    public init(
        onDevice: Bool = true,
        pausePass: Bool = false,
        finalPass: Bool = false,
        wordTiming: Bool = false,
        vocabulary: Bool = false,
        lateVocabulary: Bool = false
    ) {
        self.onDevice = onDevice
        self.pausePass = pausePass
        self.finalPass = finalPass
        self.wordTiming = wordTiming
        self.vocabulary = vocabulary
        self.lateVocabulary = lateVocabulary
    }
}

/// One native-rate audio level frame for the orb and level meters.
public struct DictationLevelFrame: Equatable, Sendable {
    public var level: Float
    public var bands: SIMD8<Float>
    /// Sum of positive band-energy changes, in dB per analysis frame.
    public var flux: Float

    public static let zero = Self()

    public init(level: Float = 0, bands: SIMD8<Float> = .zero, flux: Float = 0) {
        self.level = level
        self.bands = bands
        self.flux = flux
    }
}

/// Startup timing breakdown reported by a capture source and an engine session.
public struct DictationStartTimings: Sendable, Equatable {
    public var analyzerStartMs: Int
    public var audioStartMs: Int
    /// Split of `audioStartMs`: bounded wait for a preferred Bluetooth HFP route to settle.
    public var routeSettleMs: Int
    /// Split of `audioStartMs`: failed capture attempt + retry backoff.
    public var retryMs: Int
    /// Split of `audioStartMs`: pure `AVAudioEngine.start()` duration.
    public var engineStartMs: Int
    /// Split of `audioStartMs`: engine started until first real buffer accepted.
    public var firstAudioWaitMs: Int

    public init(
        analyzerStartMs: Int = 0,
        audioStartMs: Int = 0,
        routeSettleMs: Int = 0,
        retryMs: Int = 0,
        engineStartMs: Int = 0,
        firstAudioWaitMs: Int = 0
    ) {
        self.analyzerStartMs = analyzerStartMs
        self.audioStartMs = audioStartMs
        self.routeSettleMs = routeSettleMs
        self.retryMs = retryMs
        self.engineStartMs = engineStartMs
        self.firstAudioWaitMs = firstAudioWaitMs
    }
}

/// Which part of a take the final pass covers.
public enum DictationFinalPassScope: Sendable, Equatable, Codable {
    /// One final pass over the whole take (dictation).
    case wholeTake
    /// Each open segment is finalized as it settles (notes).
    case openSegment
}

/// Contextual phrases for a take. Rule limits and merging land with the vocabulary slice.
public struct DictationVocabulary: Sendable, Equatable {
    public let phrases: [String]

    public init(phrases: [String] = []) {
        self.phrases = phrases
    }
}

/// Per-take request passed to an engine.
public struct DictationTakeRequest: Sendable {
    public var locale: Locale
    public var preferredLanguages: [Locale.Language]
    public var vocabulary: DictationVocabulary
    public var lateVocabulary: AsyncStream<DictationVocabulary>?
    public var finalPass: DictationFinalPassScope
    public var keepAudio: Bool

    public init(
        locale: Locale,
        preferredLanguages: [Locale.Language] = [],
        vocabulary: DictationVocabulary = DictationVocabulary(),
        lateVocabulary: AsyncStream<DictationVocabulary>? = nil,
        finalPass: DictationFinalPassScope = .wholeTake,
        keepAudio: Bool = false
    ) {
        self.locale = locale
        self.preferredLanguages = preferredLanguages
        self.vocabulary = vocabulary
        self.lateVocabulary = lateVocabulary
        self.finalPass = finalPass
        self.keepAudio = keepAudio
    }
}

/// Preparation output for a take: the resolved locale and what is known before ready.
public struct DictationPreparation: Sendable {
    /// The concrete locale the engine matched against its models.
    public let transcriptionLocale: Locale?
    /// Backend/model identity as far as it is known before ready.
    public let info: DictationEngineInfo?

    public init(transcriptionLocale: Locale? = nil, info: DictationEngineInfo? = nil) {
        self.transcriptionLocale = transcriptionLocale
        self.info = info
    }
}

/// The take's PCM kept after stop: signed 16-bit little-endian mono, 16 kHz by default.
public struct DictationKeptAudio: Sendable {
    public let pcm16: Data
    public let sampleRate: Int

    public init(pcm16: Data, sampleRate: Int = 16_000) {
        self.pcm16 = pcm16
        self.sampleRate = sampleRate
    }

    public var duration: Duration {
        guard sampleRate > 0 else { return .zero }
        let samples = pcm16.count / 2
        return .milliseconds(Int((Double(samples) / Double(sampleRate) * 1_000).rounded()))
    }
}

/// Offline transcription over a take's kept audio when the engine cannot finish it.
public protocol DictationOfflineFallback: Sendable {
    func transcribe(_ kept: DictationKeptAudio, locale: Locale) async throws -> String
}

/// Neutral engine-side metrics, read after stop.
public struct DictationEngineMetrics: Sendable, Equatable, Codable {
    public var stepP50Ms: Double?
    public var stepP95Ms: Double?
    public var stepP99Ms: Double?
    public var stepMaxMs: Double?
    public var firstCommittedMs: Double?
    public var decodeCount: Int?
    public var memoryPeakMb: Double?
    public var thermalStateMax: Int?
    public var pausePassCount: Int
    public var pausePassFailures: Int
    public var pausePassP50Ms: Double?
    public var pausePassP95Ms: Double?
    public var pausePassMaxMs: Double?
    public var liveRetention: DictationLiveRetention?

    public init(
        stepP50Ms: Double? = nil,
        stepP95Ms: Double? = nil,
        stepP99Ms: Double? = nil,
        stepMaxMs: Double? = nil,
        firstCommittedMs: Double? = nil,
        decodeCount: Int? = nil,
        memoryPeakMb: Double? = nil,
        thermalStateMax: Int? = nil,
        pausePassCount: Int = 0,
        pausePassFailures: Int = 0,
        pausePassP50Ms: Double? = nil,
        pausePassP95Ms: Double? = nil,
        pausePassMaxMs: Double? = nil,
        liveRetention: DictationLiveRetention? = nil
    ) {
        self.stepP50Ms = stepP50Ms
        self.stepP95Ms = stepP95Ms
        self.stepP99Ms = stepP99Ms
        self.stepMaxMs = stepMaxMs
        self.firstCommittedMs = firstCommittedMs
        self.decodeCount = decodeCount
        self.memoryPeakMb = memoryPeakMb
        self.thermalStateMax = thermalStateMax
        self.pausePassCount = pausePassCount
        self.pausePassFailures = pausePassFailures
        self.pausePassP50Ms = pausePassP50Ms
        self.pausePassP95Ms = pausePassP95Ms
        self.pausePassMaxMs = pausePassMaxMs
        self.liveRetention = liveRetention
    }
}

/// How a session's Stop gave the take its text.
public struct DictationFinalPassReport: Sendable, Equatable, Codable {
    public enum Result: String, Sendable, Codable {
        case finished
        case timedOut = "timed_out"
        case failed
    }

    public enum Fallback: String, Sendable, Codable {
        case none
        case liveText = "live_text"
        case appleOffline = "apple_offline"
    }

    public var result: Result
    public var fallback: Fallback

    public init(result: Result = .finished, fallback: Fallback = .none) {
        self.result = result
        self.fallback = fallback
    }
}

/// A pluggable dictation engine: control only, no AVFoundation types.
/// Each session owns its capture through the audio source its engine was built with.
public protocol DictationEngine: AnyObject, Sendable {
    var id: DictationEngineID { get }
    var capabilities: DictationEngineCapabilities { get }
    func prewarm(_ request: DictationTakeRequest) async throws
    func prepare(_ request: DictationTakeRequest) async throws -> DictationPreparation
    func makeSession(
        _ request: DictationTakeRequest,
        preparation: DictationPreparation,
        clock: any DictationClock
    ) throws -> any DictationEngineSession
    func unload() async
}

/// One take's engine session. Capture stays owned by the session.
@MainActor
public protocol DictationEngineSession: AnyObject {
    var events: AsyncThrowingStream<DictationEvent, Error> { get }
    var levels: AsyncStream<DictationLevelFrame> { get }
    var metrics: DictationEngineMetrics? { get }
    var finalPassReport: DictationFinalPassReport { get }
    var keptAudio: DictationKeptAudio? { get }
    /// Whole-take timed words returned by the final pass, read after `stop()`.
    var finalWords: [DictationWord]? { get }
    /// May return before ready; the mic runs first.
    func start() async throws -> DictationStartTimings
    /// Route change; Apple keeps its analyzer input open.
    func rebuildCapture() async throws
    func stop() async
    func cancel() async
}

public extension DictationEngineSession {
    var finalWords: [DictationWord]? { nil }
}
