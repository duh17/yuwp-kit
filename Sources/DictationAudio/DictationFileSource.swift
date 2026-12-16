@preconcurrency import AVFoundation
import DictationCore
import Foundation

/// A WAV file as an audio source: replay and tests run any engine on a recording through
/// its own session. Chunks are fed in the file's own format and timed like a microphone.
@MainActor
public final class DictationFileSource: DictationAudioSource {
    public enum Pace: Sendable {
        /// Feed chunks at the file's captured pace.
        case realTime
        /// Feed every chunk as fast as the consumer accepts it.
        case asFastAsPossible
    }

    public let levels: AsyncStream<DictationLevelFrame>
    public var metadata: [String: String] { [:] }
    public var hearsReadyHaptic: Bool { false }

    private let url: URL
    private let pace: Pace
    private let clock: any DictationClock
    private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation
    private var feedTask: Task<Void, Never>?
    private var feed: (any DictationCaptureFeed)?
    private var isStopping = false
    private var levelsFinished = false

    public init(url: URL, pace: Pace, clock: any DictationClock = SystemDictationClock()) {
        self.url = url
        self.pace = pace
        self.clock = clock
        (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
    }

    public func start(
        feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
        format _: DictationCaptureFormat
    ) async throws -> DictationStartTimings {
        isStopping = false
        let file = try AVAudioFile(forReading: url)
        let inputFormat = file.processingFormat
        let feed = try makeFeed(inputFormat)
        self.feed = feed
        let frameCapacity = AVAudioFrameCount(max(1, inputFormat.sampleRate * 0.1))
        let totalFrames = file.length
        guard let buffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCapacity) else {
            throw DictationCaptureError.audioConverterFailed("Cannot allocate file audio buffer")
        }
        let firstCount = AVAudioFrameCount(min(Int64(frameCapacity), totalFrames))
        if firstCount > 0 {
            try file.read(into: buffer, frameCount: firstCount)
        }
        let analyzer = try VoiceSpectrumAnalyzer()
        let startInstant = clock.now
        var sampleTime: AVAudioFramePosition = 0

        if buffer.frameLength > 0 {
            let frame = analyzer.analyze(buffer)
            let time = AVAudioTime(sampleTime: sampleTime, atRate: inputFormat.sampleRate)
            if let level = feed.feed(buffer, at: time, nativeLevel: frame.level) {
                var out = frame
                out.level = level
                levelContinuation.yield(out)
            }
            sampleTime += AVAudioFramePosition(buffer.frameLength)
        }

        feedTask = Task { [weak self] in
            guard let self else { return }
            do {
                while !Task.isCancelled, !self.isStopping {
                    try Task.checkCancellation()
                    let remaining = totalFrames - sampleTime
                    if remaining <= 0 { break }
                    let count = AVAudioFrameCount(min(Int64(frameCapacity), remaining))
                    let chunk = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: count)
                    guard let chunk else { break }
                    try file.read(into: chunk, frameCount: count)
                    if chunk.frameLength == 0 { break }
                    if self.pace == .realTime {
                        let deadline = startInstant.advanced(by: .seconds(
                            Double(sampleTime) / max(1, inputFormat.sampleRate)
                        ))
                        try await self.clock.sleep(until: deadline)
                    } else {
                        await Task.yield()
                    }
                    guard !Task.isCancelled, !self.isStopping else { break }
                    let frame = analyzer.analyze(chunk)
                    let time = AVAudioTime(sampleTime: sampleTime, atRate: inputFormat.sampleRate)
                    if let level = feed.feed(chunk, at: time, nativeLevel: frame.level) {
                        var out = frame
                        out.level = level
                        self.levelContinuation.yield(out)
                    }
                    sampleTime += AVAudioFramePosition(chunk.frameLength)
                }
            } catch is CancellationError {
                // Stop cancelled the read.
            } catch {
                feed.captureLost(error)
            }
        }
        let elapsed = startInstant.duration(to: clock.now).components
        let audioStartMs = max(0, Int(elapsed.seconds) * 1_000 + Int(elapsed.attoseconds / 1_000_000_000_000_000))
        return DictationStartTimings(analyzerStartMs: 0, audioStartMs: audioStartMs)
    }

    public func rebuild() async throws {
        // A file has no hardware route to rebuild onto.
    }

    public func stop(flush: Bool) async {
        guard !levelsFinished else { return }
        levelsFinished = true
        isStopping = true
        feedTask?.cancel()
        feedTask = nil
        if flush {
            feed?.flush()
        }
        feed = nil
        levelContinuation.finish()
    }
}
