import DictationCore
import Foundation

/// One recorded event of a dictation take, at an offset from its start.
public struct DictationTraceRow: Codable, Sendable, Equatable {
    /// Milliseconds from the take's start, on the session clock.
    public let offsetMs: Double
    public let event: DictationTraceEvent

    public init(offsetMs: Double, event: DictationTraceEvent) {
        self.offsetMs = offsetMs
        self.event = event
    }
}

/// Codable mirror of `DictationEvent`, plus the app's controls.
public enum DictationTraceEvent: Codable, Sendable, Equatable {
    case partialTranscript(String)
    case appendFinalTranscript(String)
    case replaceFinalTranscript(
        text: String,
        snap: Bool,
        committed: String?,
        active: String?,
        words: [DictationWord]?
    )
    case pausePass(DictationRevision)
    case backendResolved(backend: String, model: String)
    case transcriptIncomplete
    case captureLimitReached
    /// `DictationCodedError.code`, else `"unknown"`.
    case engineLost(code: String)
    case stop
    case cancel

    public init(_ event: DictationEvent) {
        switch event {
        case .partialTranscript(let text):
            self = .partialTranscript(text)
        case .appendFinalTranscript(let text):
            self = .appendFinalTranscript(text)
        case .replaceFinalTranscript(let text, let snap, let committedText, let activeText):
            self = .replaceFinalTranscript(
                text: text,
                snap: snap,
                committed: committedText,
                active: activeText,
                words: nil
            )
        case .pausePass(let revision):
            self = .pausePass(revision)
        case .backendResolved(let backend, let model):
            self = .backendResolved(backend: backend, model: model)
        case .transcriptIncomplete:
            self = .transcriptIncomplete
        case .captureLimitReached:
            self = .captureLimitReached
        case .engineLost(let error):
            self = .engineLost(code: (error as? any DictationCodedError)?.code ?? "unknown")
        }
    }
}
