import Foundation

/// Engine identity and capabilities reported once a dictation session resolves.
public struct DictationEngineInfo: Sendable, Equatable, Codable {
    public let backend: String
    public let model: String
    public let vocabularyApplied: Bool?

    public init(backend: String, model: String, vocabularyApplied: Bool? = nil) {
        self.backend = backend
        self.model = model
        self.vocabularyApplied = vocabularyApplied
    }
}

/// Final transcript payload returned when a `DictationTransport` stops.
public struct DictationTransportFinal: Sendable, Equatable {
    public let text: String
    public let committedText: String?
    public let activeText: String?
    /// Timed words covering the whole take, when reported by the backend.
    public let words: [DictationWord]?
    /// True when the final text may miss part of the take.
    public let incomplete: Bool
    /// Model that ran the stop-time final pass, when reported by the backend.
    public let batchModel: String?

    public init(
        text: String,
        committedText: String? = nil,
        activeText: String? = nil,
        words: [DictationWord]? = nil,
        incomplete: Bool = false,
        batchModel: String? = nil
    ) {
        self.text = text
        self.committedText = committedText
        self.activeText = activeText
        self.words = words
        self.incomplete = incomplete
        self.batchModel = batchModel
    }
}

/// Wire-neutral streaming dictation transport.
///
/// Oppi's `/dictation/stream`, Yuwp's stdio IPC, and `yuwp-asr`'s HTTP stream
/// (`ASRStreamHTTPTransport` in `DictationRemote`) all conform to this protocol.
public protocol DictationTransport: AnyObject, Sendable {
    /// Starts a remote dictation session.
    ///
    /// `vocabulary` carries per-take contextual phrases (raw strings until
    /// `DictationVocabulary` lands in S4b).
    func start(vocabulary: [String], language: String?) async throws -> DictationEngineInfo?
    /// Sends raw PCM audio (signed 16-bit little-endian, 16 kHz, mono).
    func sendAudio(_ pcm16: Data) async throws
    /// Closes the session and returns the final transcript.
    ///
    /// Implementations must finish `updates` when stopping so listeners can drain
    /// any trailing events (such as a stop-time pause-pass revision) before returning.
    func stop() async throws -> DictationTransportFinal
    /// Cancels the session without running a final pass (best-effort discard).
    func cancel()
    /// Live transcript updates, pause-pass revisions, backend resolution, and transport errors.
    var updates: AsyncStream<DictationEvent> { get }
}
