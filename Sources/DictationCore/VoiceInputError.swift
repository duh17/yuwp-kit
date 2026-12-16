import Foundation

/// Dictation setup, capture, engine and transport errors.
///
/// Shared so the audio kit can report the same capture errors the apps classify and
/// show. The apps keep their own mapping to telemetry tags.
public enum VoiceInputError: Error, LocalizedError, Sendable, Equatable {
    case captureBusy
    case microphoneHeldByLiveVoice
    case audioCaptureUnavailable
    case captureBufferOverflow
    case invalidAudioFormat(String)
    case audioConverterFailed(String)
    case dictationConnectionLost
    case dictationRoutingStopped
    case remoteServerError(String)
    case microphonePermissionDenied
    case localeNotSupported(String)
    case serverNotConnected
    case serverAsrUnavailable
    case remoteRequestTimedOut
    case remoteNetwork(String?)
    case remoteBadResponseStatus(Int)
    case remoteInvalidResponse
    case remoteDecodeFailed
    case internalError(String)

    public var errorDescription: String? {
        switch self {
        case .captureBusy:
            "Voice input is already busy. Stop the current recording and try again."
        case .microphoneHeldByLiveVoice:
            "A Live Voice call is using the microphone. End the call to dictate."
        case .audioCaptureUnavailable:
            "The microphone did not deliver audio. Please try dictation again."
        case .captureBufferOverflow:
            "Dictation couldn’t continue. Please try again."
        case .invalidAudioFormat(let message), .audioConverterFailed(let message), .remoteServerError(let message):
            message
        case .dictationConnectionLost:
            "Dictation connection lost"
        case .dictationRoutingStopped:
            "Dictation routing stopped"
        case .microphonePermissionDenied:
            "Microphone permission denied"
        case .localeNotSupported(let locale):
            "Speech recognition not supported for \(locale)"
        case .serverNotConnected:
            "Server dictation is not connected. Connect to an Oppi server first."
        case .serverAsrUnavailable:
            "Server dictation is unavailable on this server. Check the ASR server and reconnect."
        case .remoteRequestTimedOut:
            "Remote ASR request timed out. Check server load or network latency."
        case .remoteNetwork:
            "Network error while contacting remote ASR."
        case .remoteBadResponseStatus(let statusCode):
            "Remote ASR returned HTTP \(statusCode)."
        case .remoteInvalidResponse:
            "Remote ASR returned an invalid response."
        case .remoteDecodeFailed:
            "Remote ASR response could not be decoded."
        case .internalError(let message):
            message
        }
    }
}
