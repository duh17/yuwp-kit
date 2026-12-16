import Foundation

/// Provider-agnostic session events streamed back to the take state.
public enum DictationEvent: Sendable {
    case partialTranscript(String)
    case appendFinalTranscript(String)
    case replaceFinalTranscript(
        String,
        snap: Bool = false,
        committedText: String? = nil,
        activeText: String? = nil
    )
    /// A finished segment's text changed in place after a pause pass. The take's
    /// settled prefix advances to `settledPrefixUTF16`; only the finished segment is solid.
    case pausePass(DictationRevision)
    /// The STT backend and model resolved after async readiness.
    case backendResolved(backend: String, model: String)
    /// The take's final text may miss part of what was said; the text is kept.
    case transcriptIncomplete
    /// The take reached its length limit: the audio so far is kept.
    case captureLimitReached
    /// The engine or its connection died mid-take; the take finishes at Stop.
    case engineLost(any Error)
}

/// An error that carries a stable code for traces and telemetry.
public protocol DictationCodedError: Error {
    var code: String { get }
}
