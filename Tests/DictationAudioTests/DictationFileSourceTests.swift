import AVFoundation
import DictationCore
import DictationTesting
import Foundation
import Testing
@testable import DictationAudio

@Suite("Dictation file source")
@MainActor
struct DictationFileSourceTests {
    private func makeWAV(seconds: Double = 0.35, rate: Double = 16_000) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("dictation-file-source-\(UUID().uuidString).wav")
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let file = try AVAudioFile(
            forWriting: url,
            settings: format.settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        let frames = AVAudioFrameCount(rate * seconds)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        let channel = try #require(buffer.floatChannelData?[0])
        for i in 0..<Int(frames) {
            channel[i] = 0.2 * sin(2 * .pi * 440 * Float(i) / Float(rate))
        }
        try file.write(from: buffer)
        return url
    }

    private final class Sink: DictationPCMSink {
        let format: AVAudioFormat
        private(set) var frames = 0
        private(set) var failures: [String] = []
        init(format: AVAudioFormat) { self.format = format }
        func receive(_ buffer: AVAudioPCMBuffer) throws -> Bool {
            frames += Int(buffer.frameLength)
            return true
        }
        func conversionFailed(_ error: Error) { failures.append("conversion: \(error)") }
        func flushFailed(_: Error) { failures.append("flush") }
    }

    @Test func fastPaceFeedsEveryFrameAndFlushesOnStop() async throws {
        let url = try makeWAV()
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try DictationMicrophone.speechFormat()
        let sink = Sink(format: format)
        let feed = try DictationPCMFeed(from: format, to: format, sink: sink, level: .converted)
        let source = DictationFileSource(url: url, pace: .asFastAsPossible, clock: SystemDictationClock())
        let timings = try await source.start(
            feeding: { _ in feed },
            format: DictationCaptureFormat(format: format)
        )
        #expect(timings.audioStartMs >= 0)
        // Wait for the background read to reach the end of the file.
        let deadline = ContinuousClock.now + .seconds(3)
        while sink.frames < Int(16_000 * 0.35), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        await source.stop(flush: true)
        #expect(sink.failures.isEmpty)
        #expect(sink.frames == Int(16_000 * 0.35))
    }

    @Test func realTimePaceSleepsOnTheInjectedClock() async throws {
        let url = try makeWAV(seconds: 0.25)
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try DictationMicrophone.speechFormat()
        let clock = ManualDictationClock()
        let sink = Sink(format: format)
        let feed = try DictationPCMFeed(from: format, to: format, sink: sink, level: .converted)
        let source = DictationFileSource(url: url, pace: .realTime, clock: clock)
        let timings = try await source.start(
            feeding: { _ in feed },
            format: DictationCaptureFormat(format: format)
        )
        #expect(timings.audioStartMs == 0)
        // Advance time enough for the remaining chunks to wake.
        for _ in 0..<10 {
            clock.advance(by: .milliseconds(50))
            await Task.yield()
        }
        await source.stop(flush: true)
        #expect(sink.failures.isEmpty)
        #expect(sink.frames > 0)
    }
}
