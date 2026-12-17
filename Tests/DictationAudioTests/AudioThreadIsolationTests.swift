@preconcurrency import AVFoundation
@testable import DictationAudio
import DictationCore
import Foundation
import Testing
import os

/// The microphone's render block runs on Core Audio's real-time I/O thread and its delivery on
/// the input queue's consumer thread. Built from main-actor code, a closure can inherit
/// `@MainActor` and get a runtime executor check that traps on those threads (a device-only
/// crash: the simulator tests never drove a real I/O thread). This smoke test drives both from a
/// plain background thread. It can't catch that regression: Swift adds the check only where the
/// block is passed straight to `AVAudioSinkNode`, so the block itself is `@Sendable`.
@Suite("Dictation audio thread isolation")
@MainActor
struct AudioThreadIsolationTests {
    @Test func renderAndDeliveryRunOffTheMainActor() async throws {
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let feed = CountingFeed()
        let (_, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
        let (queue, render) = try LiveMicrophoneCapture.makeAudioPipeline(
            format: format,
            feed: feed,
            spectrum: VoiceSpectrumAnalyzer(),
            firstDelivery: LiveMicrophoneCapture.FirstDelivery(),
            levelContinuation: levelContinuation
        )
        defer {
            queue.finish(drain: false)
            levelContinuation.finish()
        }

        let frames: AVAudioFrameCount = 480
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        let renderer = Renderer(render: render, buffer: buffer)
        let thread = Thread { renderer.run(cycles: 40, frames: frames) }
        thread.start()

        #expect(await waitForMainActorCondition(timeout: .seconds(5)) { feed.count > 0 })
        #expect(renderer.finished.withLock { $0 })
    }
}

private final class Renderer: @unchecked Sendable {
    let render: AVAudioSinkNodeReceiverBlock
    let buffer: AVAudioPCMBuffer
    let finished = OSAllocatedUnfairLock(initialState: false)

    init(render: @escaping AVAudioSinkNodeReceiverBlock, buffer: AVAudioPCMBuffer) {
        self.render = render
        self.buffer = buffer
    }

    func run(cycles: Int, frames: AVAudioFrameCount) {
        for cycle in 0..<cycles {
            var stamp = AudioTimeStamp()
            stamp.mSampleTime = Double(cycle) * Double(frames)
            stamp.mHostTime = mach_absolute_time()
            stamp.mFlags = [.sampleTimeValid, .hostTimeValid]
            _ = render(&stamp, frames, buffer.audioBufferList)
        }
        finished.withLock { $0 = true }
    }
}

private final class CountingFeed: DictationCaptureFeed, @unchecked Sendable {
    private let delivered = OSAllocatedUnfairLock(initialState: 0)
    var count: Int { delivered.withLock { $0 } }

    func feed(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime?, nativeLevel: Float) -> Float? {
        delivered.withLock { $0 += 1 }
        return nativeLevel
    }

    func flush() {}
    func captureLost(_ error: Error) {}
}
