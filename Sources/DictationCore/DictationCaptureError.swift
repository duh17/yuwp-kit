import Foundation

/// Capture errors thrown by the kit's audio sources, converter and input queue.
/// Apps map these to their own error types, user-facing text and telemetry.
public enum DictationCaptureError: Error, Sendable, Equatable {
    case audioCaptureUnavailable
    case captureBufferOverflow
    case invalidAudioFormat(String)
    case audioConverterFailed(String)
}
