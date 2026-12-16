@preconcurrency import AVFoundation
import Accelerate
import DictationCore
import Foundation

/// Where converted audio goes: the server stream, Cohere's take buffer, Apple's analyzer input.
public protocol DictationPCMSink: AnyObject {
    /// Keeps one converted buffer. False when it was not kept (input closed, or full and
    /// already failed); a throw is a conversion failure.
    func receive(_ buffer: AVAudioPCMBuffer) throws -> Bool
    /// A tap buffer could not be converted or kept: audio is missing, so the take fails.
    func conversionFailed(_ error: Error)
    /// The tail could not be drained at Stop.
    func flushFailed(_ error: Error)
}

/// Converts each tap buffer with `DictationAudioConverter` and hands it to a sink.
public final class DictationPCMFeed: DictationCaptureFeed, DictationCaptureFeedPreparing {
    /// `converted`: the delivered audio's RMS (the server's and Cohere's 16 kHz heartbeat);
    /// `native`: the spectrum's own level of the native-rate tap.
    public enum Level: Sendable {
        case converted
        case native
    }

    private let converter: DictationAudioConverter
    private let sink: any DictationPCMSink
    private let level: Level

    public init(converter: DictationAudioConverter, sink: any DictationPCMSink, level: Level) {
        self.converter = converter
        self.sink = sink
        self.level = level
    }

    public convenience init(
        from inputFormat: AVAudioFormat,
        to targetFormat: AVAudioFormat?,
        sink: any DictationPCMSink,
        level: Level
    ) throws {
        try self.init(converter: DictationAudioConverter(from: inputFormat, to: targetFormat), sink: sink, level: level)
    }

    /// Creates the converter when the source starts with its input format.
    public convenience init(
        to targetFormat: AVAudioFormat?,
        sink: any DictationPCMSink,
        level: Level
    ) {
        self.init(converter: DictationAudioConverter(to: targetFormat), sink: sink, level: level)
    }

    public func prepare(for inputFormat: AVAudioFormat) throws {
        try converter.prepare(for: inputFormat)
    }

    public func feed(_ buffer: AVAudioPCMBuffer, at _: AVAudioTime?, nativeLevel: Float) -> Float? {
        do {
            guard let output = try converter.convert(buffer), try sink.receive(output) else { return nil }
            switch level {
            case .native:
                return nativeLevel
            case .converted:
                guard let samples = output.floatChannelData?[0] else { return nil }
                var rms: Float = 0
                vDSP_rmsqv(samples, 1, &rms, UInt(output.frameLength))
                return min(1.0, rms * 25.0)
            }
        } catch {
            sink.conversionFailed(error)
            return nil
        }
    }

    public func flush() {
        do {
            try converter.flush { try sink.receive($0) }
        } catch {
            sink.flushFailed(error)
        }
    }

    public func captureLost(_ error: Error) {
        sink.conversionFailed(error)
    }
}

/// `AVAudioConverter` to a target format, or passthrough when there is none or it equals
/// the input, plus the bounded resampler tail flush.
public final class DictationAudioConverter {
    private var converter: AVAudioConverter?
    private var targetFormat: AVAudioFormat?
    private var isPrepared: Bool
    private let allocateBuffer: (AVAudioFormat, AVAudioFrameCount) -> AVAudioPCMBuffer?

    /// Eager: the microphone input format is already known.
    public init(from inputFormat: AVAudioFormat, to targetFormat: AVAudioFormat?) throws {
        if let targetFormat, inputFormat != targetFormat {
            guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
                throw VoiceInputError.audioConverterFailed("Cannot create microphone audio converter")
            }
            self.converter = converter
        } else {
            converter = nil
        }
        self.targetFormat = targetFormat
        isPrepared = true
        allocateBuffer = { AVAudioPCMBuffer(pcmFormat: $0, frameCapacity: $1) }
    }

    /// Lazy: prepares from the source's input format before the engine starts.
    public init(to targetFormat: AVAudioFormat?) {
        converter = nil
        self.targetFormat = targetFormat
        isPrepared = false
        allocateBuffer = { AVAudioPCMBuffer(pcmFormat: $0, frameCapacity: $1) }
    }

    public init(
        converter: AVAudioConverter,
        allocateBuffer: @escaping (AVAudioFormat, AVAudioFrameCount) -> AVAudioPCMBuffer? = {
            AVAudioPCMBuffer(pcmFormat: $0, frameCapacity: $1)
        }
    ) {
        self.converter = converter
        targetFormat = nil
        isPrepared = true
        self.allocateBuffer = allocateBuffer
    }

    /// Builds the converter for `inputFormat`; passthrough when the formats match or there
    /// is no target. Called before each engine start (and again on a rebuild, whose input
    /// format may differ).
    public func prepare(for inputFormat: AVAudioFormat) throws {
        if let targetFormat, inputFormat != targetFormat {
            guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
                throw VoiceInputError.audioConverterFailed("Cannot create microphone audio converter")
            }
            self.converter = converter
        } else {
            converter = nil
        }
        isPrepared = true
    }

    private func ensurePrepared(for inputFormat: AVAudioFormat) throws {
        guard !isPrepared else { return }
        try prepare(for: inputFormat)
    }

    /// Nil when there is nothing to deliver yet: an empty buffer, or legitimate converter
    /// buffering. NSError, `.error` (even without NSError) and allocation failure throw.
    public func convert(_ buffer: AVAudioPCMBuffer) throws -> AVAudioPCMBuffer? {
        guard buffer.frameLength > 0 else { return nil }
        try ensurePrepared(for: buffer.format)
        guard let converter else { return buffer }
        let targetFormat = converter.outputFormat
        let frameCapacity = AVAudioFrameCount(ceil(
            Double(buffer.frameLength) * targetFormat.sampleRate / converter.inputFormat.sampleRate
        ))
        guard let converted = allocateBuffer(targetFormat, frameCapacity) else {
            throw VoiceInputError.audioConverterFailed("Cannot allocate microphone conversion buffer")
        }
        var error: NSError?
        // AVAudioConverter invokes this synchronously within convert; each tap
        // buffer is supplied once, then noDataNow lets it retain buffered frames.
        nonisolated(unsafe) var suppliedInput = false
        let status = converter.convert(to: converted, error: &error) { _, outStatus in
            guard !suppliedInput else {
                outStatus.pointee = .noDataNow
                return nil
            }
            suppliedInput = true
            outStatus.pointee = .haveData
            return buffer
        }
        if let error { throw error }
        guard status != .error else {
            throw DictationCaptureError.audioConverterFailed("Microphone audio conversion failed")
        }
        return converted.frameLength > 0 ? converted : nil
    }

    /// Drains the frames the converter holds back (its filter delay) after the tap is gone,
    /// until `deliver` returns false or the tail is empty. Bounded so a stuck converter
    /// cannot hang Stop.
    public func flush(into deliver: (AVAudioPCMBuffer) throws -> Bool) throws {
        guard let converter else { return }
        for _ in 0..<8 {
            guard let output = allocateBuffer(converter.outputFormat, 4_096) else {
                throw DictationCaptureError.audioConverterFailed("Cannot allocate microphone converter flush buffer")
            }
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, outStatus in
                outStatus.pointee = .endOfStream
                return nil
            }
            if let error { throw error }
            guard status != .error else {
                throw DictationCaptureError.audioConverterFailed("Microphone audio converter flush failed")
            }
            if output.frameLength > 0 {
                guard try deliver(output) else { return }
            }
            if status != .haveData { return }
        }
        throw DictationCaptureError.audioConverterFailed("Microphone audio converter did not finish flushing")
    }
}
