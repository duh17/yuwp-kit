@preconcurrency import AVFoundation
import DictationAudio
import DictationCore
@testable import DictationRemote
import DictationTesting
import Foundation
import Testing

// MARK: - Test Support

private struct TestTransportError: Error, Equatable, Sendable, DictationCodedError {
    let code: String
    let message: String

    init(_ message: String, code: String = "test_error") {
        self.code = code
        self.message = message
    }
}

private actor TestAsyncGate {
    private var open = false
    private var waiters: [CheckedContinuation<Void, Error>] = []

    func wait() async throws {
        if open { return }
        try Task.checkCancellation()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if open {
                    continuation.resume()
                    return
                }
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                waiters.append(continuation)
                _ = id
            }
        } onCancel: {
            Task { await self.cancelAll() }
        }
    }

    func release() {
        open = true
        let pending = waiters
        waiters.removeAll(keepingCapacity: false)
        for waiter in pending {
            waiter.resume()
        }
    }

    private func cancelAll() {
        let pending = waiters
        waiters.removeAll(keepingCapacity: false)
        for waiter in pending {
            waiter.resume(throwing: CancellationError())
        }
    }
}

/// Thread-safe fake `DictationTransport` for deterministic engine tests.
private final class FakeDictationTransport: DictationTransport, @unchecked Sendable {
    let updates: AsyncStream<DictationEvent>
    private let updatesContinuation: AsyncStream<DictationEvent>.Continuation

    private let lock = NSLock()
    private var _startCalls: [(vocabulary: [String], language: String?)] = []
    private var _sentAudio: [Data] = []
    private var _stopCalls = 0
    private var _cancelCalls = 0
    private var _onStart: (@Sendable ([String], String?) async throws -> DictationEngineInfo?)?
    private var _onSendAudio: (@Sendable (Data) async throws -> Void)?
    private var _onStop: (@Sendable () async throws -> DictationTransportFinal)?

    init(
        onStart: (@Sendable ([String], String?) async throws -> DictationEngineInfo?)? = nil,
        onSendAudio: (@Sendable (Data) async throws -> Void)? = nil,
        onStop: (@Sendable () async throws -> DictationTransportFinal)? = nil
    ) {
        (updates, updatesContinuation) = AsyncStream.makeStream(of: DictationEvent.self)
        self._onStart = onStart
        self._onSendAudio = onSendAudio
        self._onStop = onStop
    }

    var startCalls: [(vocabulary: [String], language: String?)] {
        lock.withLock { _startCalls }
    }

    var sentAudio: [Data] {
        lock.withLock { _sentAudio }
    }

    var totalSentBytes: Int {
        lock.withLock { _sentAudio.reduce(0) { $0 + $1.count } }
    }

    var stopCalls: Int {
        lock.withLock { _stopCalls }
    }

    var cancelCalls: Int {
        lock.withLock { _cancelCalls }
    }

    func setOnStart(_ handler: (@Sendable ([String], String?) async throws -> DictationEngineInfo?)?) {
        lock.withLock { _onStart = handler }
    }

    func setOnSendAudio(_ handler: (@Sendable (Data) async throws -> Void)?) {
        lock.withLock { _onSendAudio = handler }
    }

    func setOnStop(_ handler: (@Sendable () async throws -> DictationTransportFinal)?) {
        lock.withLock { _onStop = handler }
    }

    func yield(_ event: DictationEvent) {
        updatesContinuation.yield(event)
    }

    func finishUpdates() {
        updatesContinuation.finish()
    }

    func start(vocabulary: [String], language: String?) async throws -> DictationEngineInfo? {
        let handler: (@Sendable ([String], String?) async throws -> DictationEngineInfo?)? = lock.withLock {
            _startCalls.append((vocabulary, language))
            return _onStart
        }
        if let handler {
            return try await handler(vocabulary, language)
        }
        return nil
    }

    func sendAudio(_ pcm16: Data) async throws {
        let handler: (@Sendable (Data) async throws -> Void)? = lock.withLock {
            _sentAudio.append(pcm16)
            return _onSendAudio
        }
        if let handler {
            try await handler(pcm16)
        }
    }

    func stop() async throws -> DictationTransportFinal {
        let handler: (@Sendable () async throws -> DictationTransportFinal)? = lock.withLock {
            _stopCalls += 1
            return _onStop
        }
        defer { updatesContinuation.finish() }
        if let handler {
            return try await handler()
        }
        return DictationTransportFinal(text: "")
    }

    func cancel() {
        lock.withLock { _cancelCalls += 1 }
        updatesContinuation.finish()
    }
}

/// Fake `@MainActor` `DictationAudioSource` that feeds controlled PCM buffers on demand.
@MainActor
private final class FakeAudioSource: DictationAudioSource {
    let levels: AsyncStream<DictationLevelFrame>
    private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation

    private let inputFormat: AVAudioFormat
    private var makeFeed: (@MainActor (AVAudioFormat) throws -> any DictationCaptureFeed)?
    private var feed: (any DictationCaptureFeed)?

    var startGate: TestAsyncGate?
    var stopGate: TestAsyncGate?
    var startError: Error?
    var initialSamples: Int
    var onStopFlush: (() -> Void)?
    var onStartFeedCreated: ((any DictationCaptureFeed) -> Void)?
    var requireAudioOnRebuild = false

    private(set) var startCalls = 0
    private(set) var rebuildCalls = 0
    private(set) var stopFlushFlags: [Bool] = []
    private(set) var isRunning = false

    init(sampleRate: Double = 16_000, initialSamples: Int = 1_600) {
        (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
        self.inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )!
        self.initialSamples = initialSamples
    }

    func start(
        feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
        format _: DictationCaptureFormat
    ) async throws -> DictationStartTimings {
        startCalls += 1
        self.makeFeed = makeFeed
        if let startGate {
            try await startGate.wait()
        }
        try Task.checkCancellation()
        if let startError {
            throw startError
        }
        self.feed = try makeFeed(inputFormat)
        isRunning = true
        if let feed = self.feed {
            onStartFeedCreated?(feed)
        }
        if initialSamples > 0 {
            push(samples: initialSamples)
        }
        return DictationStartTimings(analyzerStartMs: 0, audioStartMs: 1)
    }

    func rebuild() async throws {
        rebuildCalls += 1
        guard let makeFeed else {
            throw DictationCaptureError.audioCaptureUnavailable
        }
        feed?.flush()
        self.feed = try makeFeed(inputFormat)
        if requireAudioOnRebuild {
            let receivedLevel = pushReturningLevel(samples: max(1, initialSamples), amplitude: 0.4)
            guard receivedLevel != nil else {
                throw DictationCaptureError.audioCaptureUnavailable
            }
        }
    }

    func stop(flush: Bool) async {
        stopFlushFlags.append(flush)
        isRunning = false
        if let stopGate {
            try? await stopGate.wait()
        }
        if flush {
            onStopFlush?()
            feed?.flush()
        }
        feed = nil
        levelContinuation.finish()
    }

    func push(samples: Int, amplitude: Float = 0.25) {
        _ = pushReturningLevel(samples: samples, amplitude: amplitude)
    }

    func triggerCaptureLost(_ error: Error) {
        feed?.captureLost(error)
    }

    @discardableResult
    func pushReturningLevel(samples: Int, amplitude: Float = 0.25) -> Float? {
        guard let feed, samples > 0 else { return nil }
        let frameCount = AVAudioFrameCount(samples)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCount) else { return nil }
        buffer.frameLength = frameCount
        if let data = buffer.floatChannelData?[0] {
            for i in 0 ..< samples {
                data[i] = amplitude
            }
        }
        if let level = feed.feed(buffer, at: nil, nativeLevel: 0.2) {
            levelContinuation.yield(DictationLevelFrame(level: level))
            return level
        }
        return nil
    }
}

/// Fake `DictationOfflineFallback` capturing the kept audio and locale.
private final class FakeOfflineFallback: DictationOfflineFallback, @unchecked Sendable {
    private let lock = NSLock()
    private let handler: @Sendable (DictationKeptAudio, Locale) async throws -> String
    private var _calls: [(kept: DictationKeptAudio, locale: Locale)] = []

    init(_ handler: @escaping @Sendable (DictationKeptAudio, Locale) async throws -> String) {
        self.handler = handler
    }

    var calls: [(kept: DictationKeptAudio, locale: Locale)] {
        lock.withLock { _calls }
    }

    func transcribe(_ kept: DictationKeptAudio, locale: Locale) async throws -> String {
        lock.withLock { _calls.append((kept, locale)) }
        return try await handler(kept, locale)
    }
}

@MainActor
private final class EventCollector {
    var events: [DictationEvent] = []
    var error: Error?
    var finished = false
    private var task: Task<Void, Never>?

    init(_ stream: AsyncThrowingStream<DictationEvent, Error>) {
        task = Task { @MainActor [weak self] in
            do {
                for try await event in stream {
                    self?.events.append(event)
                }
            } catch {
                self?.error = error
            }
            self?.finished = true
        }
    }

    func waitUntilFinished() async {
        await task?.value
    }
}

@MainActor
private func waitForCondition(
    timeout: Duration = .seconds(3),
    _ predicate: () -> Bool
) async -> Bool {
    let deadline = ContinuousClock.now + timeout
    while ContinuousClock.now < deadline {
        if predicate() { return true }
        await Task.yield()
        try? await Task.sleep(for: .milliseconds(5))
    }
    return predicate()
}

private func makeWAV(seconds: Double, sampleRate: Double, amplitude: Float = 0.25) throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("remote-engine-test-\(UUID().uuidString).wav")
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1))
    let file = try AVAudioFile(
        forWriting: url,
        settings: format.settings,
        commonFormat: .pcmFormatFloat32,
        interleaved: false
    )
    let frames = AVAudioFrameCount(sampleRate * seconds)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
    buffer.frameLength = frames
    let channel = try #require(buffer.floatChannelData?[0])
    for i in 0 ..< Int(frames) {
        channel[i] = amplitude * sin(2 * .pi * 440 * Float(i) / Float(sampleRate))
    }
    try file.write(from: buffer)
    return url
}

// MARK: - Tests

@Suite("RemoteDictationEngine")
@MainActor
struct RemoteDictationEngineTests {

    @Test("Pre-ready audio buffers while transport starts and flushes in order once ready")
    func preReadyBufferingFlushesInOrderOnceReady() async throws {
        let readyGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                try await readyGate.wait()
                return DictationEngineInfo(backend: "yuwp-asr", model: "qwen3-asr-0.6b", vocabularyApplied: true)
            },
            onStop: {
                DictationTransportFinal(
                    text: "Hello world.",
                    committedText: "Hello world.",
                    activeText: "",
                    words: [
                        DictationWord(word: "Hello", start: 0.1, end: 0.4),
                        DictationWord(word: "world", start: 0.45, end: 0.8),
                    ]
                )
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800) // 1600 bytes
        let clock = ManualDictationClock()
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-test"),
            audio: { source },
            transport: { transport },
            fallback: nil,
            readyTimeout: .seconds(10),
            preReadyBufferBytes: 16_000
        )

        let request = DictationTakeRequest(
            locale: Locale(identifier: "en-US"),
            vocabulary: DictationVocabulary(phrases: ["Yuwp", "Qwen3-ASR"]),
            keepAudio: true
        )
        try await engine.prewarm(request)
        let prep = try await engine.prepare(request)
        let session = try engine.makeSession(request, preparation: prep, clock: clock)
        let collector = EventCollector(session.events)

        // Capture starts immediately without waiting for transport readiness.
        _ = try await session.start()
        source.push(samples: 800, amplitude: 0.5) // another 1600 bytes pre-ready
        source.push(samples: 800, amplitude: -0.5) // another 1600 bytes pre-ready

        // Let the drain task consume pre-ready chunks; nothing sent to transport yet.
        try await Task.sleep(for: .milliseconds(30))
        #expect(transport.sentAudio.isEmpty)
        #expect(transport.startCalls.count == 1)
        #expect(transport.startCalls[0].vocabulary == ["Yuwp", "Qwen3-ASR"])
        #expect(transport.startCalls[0].language == "en")

        // Release readiness: all 3 pre-ready chunks flush in exact order.
        await readyGate.release()
        #expect(await waitForCondition { transport.sentAudio.count == 3 })

        // Post-ready live chunk streams immediately after the pre-ready backlog.
        source.push(samples: 400, amplitude: 0.75) // 800 bytes
        #expect(await waitForCondition { transport.sentAudio.count == 4 })
        #expect(transport.sentAudio.map(\.count) == [1_600, 1_600, 1_600, 800])

        // Verify sample ordering (chunk 1 = +0.5, chunk 2 = -0.5).
        let sample1 = transport.sentAudio[1].withUnsafeBytes { Int16(littleEndian: $0.bindMemory(to: Int16.self)[0]) }
        let sample2 = transport.sentAudio[2].withUnsafeBytes { Int16(littleEndian: $0.bindMemory(to: Int16.self)[0]) }
        #expect(sample1 == Int16(0.5 * Float(Int16.max)))
        #expect(sample2 == Int16(-0.5 * Float(Int16.max)))

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.stopCalls == 1)
        #expect(transport.cancelCalls == 0)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .finished, fallback: .none))
        #expect(session.finalWords == [
            DictationWord(word: "Hello", start: 0.1, end: 0.4),
            DictationWord(word: "world", start: 0.45, end: 0.8),
        ])
        #expect(session.keptAudio?.pcm16.count == 5_600)
        #expect(session.keptAudio?.sampleRate == 16_000)

        // Verify backendResolved + settled final transcript.
        #expect(collector.events.count == 2)
        if case .backendResolved(let backend, let model) = collector.events[0] {
            #expect(backend == "yuwp-asr")
            #expect(model == "qwen3-asr-0.6b")
        } else {
            Issue.record("Expected backendResolved as first event")
        }
        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = collector.events[1] {
            #expect(text == "Hello world.")
            #expect(snap)
            #expect(committed == "Hello world.")
            #expect(active == "")
        } else {
            Issue.record("Expected final replaceFinalTranscript as second event")
        }
    }

    @Test("Pre-ready buffer overflow fails terminally without sending truncated audio")
    func preReadyBufferOverflowFailsWithoutSendingTruncatedAudio() async throws {
        let readyGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                try await readyGate.wait()
                return nil
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 500) // 1000 bytes
        let clock = ManualDictationClock()
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-overflow"),
            audio: { source },
            transport: { transport },
            fallback: nil,
            readyTimeout: .seconds(10),
            preReadyBufferBytes: 1_500
        )

        let request = DictationTakeRequest(locale: Locale(identifier: "en-US"))
        let session = try engine.makeSession(request, preparation: DictationPreparation(), clock: clock)
        let collector = EventCollector(session.events)

        _ = try await session.start()
        // Second 1000-byte chunk crosses the 1500-byte pre-ready budget.
        source.push(samples: 500)

        await collector.waitUntilFinished()
        #expect(collector.error as? DictationCaptureError == .captureBufferOverflow)

        await readyGate.release()
        await session.stop()

        #expect(transport.sentAudio.isEmpty, "Overflow must never send truncated audio")
        #expect(transport.stopCalls == 0)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .liveText))
    }

    @Test("Ready timeout emits engineLost and Stop runs offline fallback over kept audio")
    func readyTimeoutTriggersEngineLostAndFallback() async throws {
        let readyGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                try await readyGate.wait()
                return nil
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600) // 3200 bytes
        let fallback = FakeOfflineFallback { kept, locale in
            #expect(locale.identifier == "en-US")
            #expect(kept.sampleRate == 16_000)
            return "offline recovered"
        }
        let clock = ManualDictationClock()
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-timeout"),
            audio: { source },
            transport: { transport },
            fallback: fallback,
            readyTimeout: .seconds(10),
            preReadyBufferBytes: 512 * 1024
        )

        let request = DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: false)
        let session = try engine.makeSession(request, preparation: DictationPreparation(), clock: clock)
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.startCalls.count == 1 })

        // Advance the manual clock past readyTimeout.
        clock.advance(by: .seconds(10))

        #expect(await waitForCondition {
            collector.events.contains {
                if case .engineLost(let err) = $0 {
                    return err as? RemoteDictationError == .readyTimedOut
                }
                return false
            }
        })
        #expect(transport.cancelCalls == 1)
        #expect(transport.sentAudio.isEmpty)

        // Audio captured after engineLost is still retained for the offline fallback.
        source.push(samples: 1_600)
        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.stopCalls == 0)
        #expect(fallback.calls.count == 1)
        #expect(fallback.calls[0].kept.pcm16.count == 6_400)
        #expect(session.keptAudio == nil, "keepAudio was false")
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
        if case .replaceFinalTranscript(let text, let snap, let committed, let active)? = collector.events.last {
            #expect(text == "offline recovered")
            #expect(snap)
            #expect(committed == "offline recovered")
            #expect(active == "")
        } else {
            Issue.record("Expected offline fallback transcript at stop")
        }
        await readyGate.release()
    }

    @Test("Live updates from transport map to DictationEvents and deduplicate repeats")
    func liveUpdatesMapToDictationEvents() async throws {
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                DictationEngineInfo(backend: "yuwp-asr", model: "qwen3-asr-0.6b")
            },
            onStop: {
                DictationTransportFinal(
                    text: "Final complete sentence.",
                    committedText: "Final complete sentence.",
                    activeText: "",
                    words: [DictationWord(word: "Final", start: 0.0, end: 0.3)],
                    incomplete: true
                )
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let clock = ManualDictationClock()
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-events"),
            audio: { source },
            transport: { transport }
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: clock
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let revision = DictationRevision(
            liveText: "blinker",
            revisedText: "linker",
            startUTF16: 0,
            settledPrefixUTF16: 6,
            durationMs: 42
        )

        // Duplicate backendResolved should be deduplicated against start() info.
        transport.yield(.backendResolved(backend: "yuwp-asr", model: "qwen3-asr-0.6b"))
        transport.yield(.partialTranscript("hel"))
        transport.yield(.appendFinalTranscript("hello "))
        transport.yield(.replaceFinalTranscript("hello world", snap: false, committedText: "hello", activeText: "world"))
        // Identical repeat should be deduplicated.
        transport.yield(.replaceFinalTranscript("hello world", snap: false, committedText: "hello", activeText: "world"))
        // Same text with snap: true should still propagate.
        transport.yield(.replaceFinalTranscript("hello world", snap: true, committedText: "hello world", activeText: ""))
        transport.yield(.pausePass(revision))
        transport.yield(.captureLimitReached)

        #expect(await waitForCondition { collector.events.count == 7 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(session.finalWords == [DictationWord(word: "Final", start: 0.0, end: 0.3)])

        // Expected sequence:
        // 0: backendResolved (once)
        // 1: partialTranscript("hel")
        // 2: appendFinalTranscript("hello ")
        // 3: replaceFinalTranscript("hello world", snap: false, ...)
        // 4: replaceFinalTranscript("hello world", snap: true, ...)
        // 5: pausePass(revision)
        // 6: captureLimitReached
        // 7: replaceFinalTranscript("Final complete sentence.", snap: true, ...)
        // 8: transcriptIncomplete
        #expect(collector.events.count == 9)
        if case .backendResolved(let backend, let model) = collector.events[0] {
            #expect(backend == "yuwp-asr" && model == "qwen3-asr-0.6b")
        } else { Issue.record("Expected backendResolved at index 0") }
        if case .partialTranscript(let text) = collector.events[1] {
            #expect(text == "hel")
        } else { Issue.record("Expected partialTranscript at index 1") }
        if case .appendFinalTranscript(let delta) = collector.events[2] {
            #expect(delta == "hello ")
        } else { Issue.record("Expected appendFinalTranscript at index 2") }
        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = collector.events[3] {
            #expect(text == "hello world" && !snap && committed == "hello" && active == "world")
        } else { Issue.record("Expected unsnapped replaceFinalTranscript at index 3") }
        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = collector.events[4] {
            #expect(text == "hello world" && snap && committed == "hello world" && active == "")
        } else { Issue.record("Expected snapped replaceFinalTranscript at index 4") }
        if case .pausePass(let rev) = collector.events[5] {
            #expect(rev == revision)
        } else { Issue.record("Expected pausePass at index 5") }
        if case .captureLimitReached = collector.events[6] {
            // ok
        } else { Issue.record("Expected captureLimitReached at index 6") }
        if case .replaceFinalTranscript(let text, let snap, _, _) = collector.events[7] {
            #expect(text == "Final complete sentence." && snap)
        } else { Issue.record("Expected final replaceFinalTranscript at index 7") }
        if case .transcriptIncomplete = collector.events[8] {
            // ok
        } else { Issue.record("Expected transcriptIncomplete at index 8") }
    }

    @Test("Empty or whitespace stop final preserves the last live text (Yuwp rule)", arguments: ["", "   \n\t "])
    func emptyStopFinalPreservesLastLiveText(emptyFinalText: String) async throws {
        let transport = FakeDictationTransport(
            onStop: {
                DictationTransportFinal(
                    text: emptyFinalText,
                    words: [DictationWord(word: "kept", start: 0.2, end: 0.5)]
                )
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-empty-final"),
            audio: { source },
            transport: { transport }
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        transport.yield(.replaceFinalTranscript("kept live text", snap: false, committedText: "kept", activeText: "live text"))
        #expect(await waitForCondition { collector.events.count == 1 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .finished, fallback: .liveText))
        #expect(session.finalWords == [DictationWord(word: "kept", start: 0.2, end: 0.5)])
        #expect(collector.events.count == 2)
        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = collector.events[1] {
            #expect(text == "kept live text")
            #expect(snap)
            #expect(committed == "kept live text")
            #expect(active == "")
        } else {
            Issue.record("Expected preserved live text as settled final event")
        }
    }

    @Test("Empty stop final with no prior live text emits no transcript event")
    func emptyStopFinalWithNoLiveTextEmitsNothing() async throws {
        let transport = FakeDictationTransport(
            onStop: { DictationTransportFinal(text: "") }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-silence"),
            audio: { source },
            transport: { transport }
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })
        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(collector.events.isEmpty)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .finished, fallback: .none))
    }

    @Test("Transport lost mid-take via engineLost event runs offline fallback over kept audio")
    func transportLostMidTakeViaEventRunsFallback() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in "fallback transcript" }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-lost-event"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: true),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let loss = TestTransportError("upstream died", code: "upstream_502")
        transport.yield(.engineLost(loss))

        #expect(await waitForCondition {
            collector.events.contains {
                if case .engineLost(let err) = $0 {
                    return err as? TestTransportError == loss
                }
                return false
            }
        })
        #expect(source.isRunning, "Capture stays open until Stop")
        source.push(samples: 1_600)

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.stopCalls == 0)
        #expect(transport.cancelCalls == 1)
        #expect(fallback.calls.count == 1)
        #expect(fallback.calls[0].kept.pcm16.count == 6_400)
        #expect(session.keptAudio?.pcm16.count == 6_400)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "fallback transcript" && snap)
        } else {
            Issue.record("Expected fallback transcript after mid-take loss")
        }
    }

    @Test("Transport sendAudio failure mid-take emits engineLost once and Stop runs fallback")
    func transportSendFailureRunsFallback() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in "recovered after send failure" }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-send-fail"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let sendErr = TestTransportError("broken pipe", code: "epipe")
        transport.setOnSendAudio { _ in
            // Mimic ASRStreamHTTPTransport emitting engineLost AND throwing.
            transport.yield(.engineLost(sendErr))
            throw sendErr
        }
        source.push(samples: 1_600)

        #expect(await waitForCondition { !collector.events.isEmpty })
        await session.stop()
        await collector.waitUntilFinished()

        let engineLostEvents = collector.events.filter {
            if case .engineLost = $0 { return true }
            return false
        }
        #expect(engineLostEvents.count == 1, "engineLost must be emitted at most once")
        #expect(collector.error == nil)
        #expect(fallback.calls.count == 1)
        #expect(fallback.calls[0].kept.pcm16.count == 6_400)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
    }

    @Test("Unexpected transport updates EOF mid-take triggers engineLost and fallback")
    func unexpectedUpdatesEOFTriggersEngineLostAndFallback() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in "eof fallback" }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-eof"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        transport.finishUpdates()
        #expect(await waitForCondition {
            collector.events.contains {
                if case .engineLost(let err) = $0 {
                    return err as? RemoteDictationError == .transportClosed
                }
                return false
            }
        })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "eof fallback" && snap)
        } else {
            Issue.record("Expected fallback transcript after EOF")
        }
    }

    @Test("Failed offline fallback keeps live text without failing the stream")
    func failedOfflineFallbackKeepsLiveText() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in
            throw TestTransportError("offline model unavailable")
        }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-fallback-fail"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })
        transport.yield(.replaceFinalTranscript("live text stays", snap: false))
        transport.yield(.engineLost(TestTransportError("dropped")))
        #expect(await waitForCondition { collector.events.count == 2 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(fallback.calls.count == 1)
        #expect(collector.events.count == 2, "Failed fallback emits no replacement event")
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .liveText))
    }

    @Test("Stop timeout on manual clock reports timedOut and runs offline fallback")
    func stopTimeoutReportsTimedOutAndRunsFallback() async throws {
        let stopGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStop: {
                try await stopGate.wait()
                return DictationTransportFinal(text: "too late")
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in "offline on stop timeout" }
        let clock = ManualDictationClock()
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-stop-timeout"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: clock
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let stopTask = Task { @MainActor in
            await session.stop()
        }
        #expect(await waitForCondition { transport.stopCalls == 1 })

        // Advance past defaultFinalLimit (15 s minimum).
        clock.advance(by: .seconds(15))
        await stopTask.value
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.cancelCalls == 1)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .timedOut, fallback: .appleOffline))
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "offline on stop timeout" && snap)
        } else {
            Issue.record("Expected offline fallback text on stop timeout")
        }
        await stopGate.release()
    }

    @Test("defaultFinalLimit scales with audio duration between 15 s and 65 s")
    func defaultFinalLimitScaling() {
        #expect(RemoteDictationEngine.defaultFinalLimit(audioSeconds: 0) == .seconds(15))
        #expect(RemoteDictationEngine.defaultFinalLimit(audioSeconds: 30) == .seconds(15))
        #expect(RemoteDictationEngine.defaultFinalLimit(audioSeconds: 100) == .seconds(28))
        #expect(RemoteDictationEngine.defaultFinalLimit(audioSeconds: 600) == .seconds(65))
        #expect(RemoteDictationEngine.defaultFinalLimit(audioSeconds: 1_800) == .seconds(65))
    }

    @Test("Cancel discards audio, cancels transport once, and is idempotent")
    func cancelCallsTransportCancelAndDiscards() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in
            Issue.record("Fallback must not run on cancel")
            return ""
        }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-cancel"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: true),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        await session.cancel()
        await session.cancel() // idempotent
        await session.stop() // no-op after cancel
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.cancelCalls == 1)
        #expect(transport.stopCalls == 0)
        #expect(source.stopFlushFlags == [false])
        #expect(session.keptAudio == nil)
        #expect(fallback.calls.isEmpty)
    }

    // MARK: - Races

    @Test("Stop before readiness resolves flushes pre-ready audio and tail before transport.stop")
    func stopBeforeReadinessFlushesAllAudioBeforeStop() async throws {
        let readyGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                try await readyGate.wait()
                return nil
            }
        )
        transport.setOnStop {
            // Every pre-ready chunk plus the stop-time flush chunk must be sent before stop().
            #expect(transport.sentAudio.count == 3)
            return DictationTransportFinal(text: "all flushed")
        }

        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        source.onStopFlush = {
            source.push(samples: 400)
        }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-stop-before-ready"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        source.push(samples: 800)

        let stopTask = Task { @MainActor in
            await session.stop()
        }
        try await Task.sleep(for: .milliseconds(25))
        #expect(transport.sentAudio.isEmpty)
        #expect(transport.stopCalls == 0)

        await readyGate.release()
        await stopTask.value
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.stopCalls == 1)
        #expect(transport.sentAudio.map(\.count) == [1_600, 1_600, 800])
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "all flushed" && snap)
        } else {
            Issue.record("Expected final text after pre-ready stop")
        }
    }

    @Test("Cancel before start rejects start with CancellationError")
    func cancelBeforeStartRejectsStart() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource()
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-cancel-before-start"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        await session.cancel()
        await collector.waitUntilFinished()

        await #expect(throws: CancellationError.self) {
            _ = try await session.start()
        }
        #expect(source.startCalls == 0)
        #expect(transport.startCalls.isEmpty)
    }

    @Test("Cancel during slow audio start aborts start and cancels transport")
    func cancelDuringSlowStartCancelsCaptureAndTransport() async throws {
        let captureGate = TestAsyncGate()
        let readyGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                try await readyGate.wait()
                return nil
            }
        )
        let source = FakeAudioSource()
        source.startGate = captureGate
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-cancel-during-start"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        let startTask = Task { @MainActor in
            try await session.start()
        }
        #expect(await waitForCondition { source.startCalls == 1 && transport.startCalls.count == 1 })

        await session.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await startTask.value
        }
        await collector.waitUntilFinished()

        #expect(transport.cancelCalls == 1)
        #expect(transport.stopCalls == 0)
        await captureGate.release()
        await readyGate.release()
    }

    @Test("Transport failure during slow audio start cancels capture and throws that error from start")
    func transportFailureDuringSlowAudioStartFailsStartImmediately() async throws {
        let captureGate = TestAsyncGate()
        let expectedError = TestTransportError("backend unavailable", code: "unavailable")
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                throw expectedError
            }
        )
        let source = FakeAudioSource()
        source.startGate = captureGate
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-start-fail"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )

        await #expect(throws: expectedError) {
            _ = try await session.start()
        }
        #expect(source.startCalls == 1)
        await session.cancel()
        await captureGate.release()
    }

    @Test("Cancel during slow transport.stop cancels transport and returns promptly")
    func cancelDuringSlowStopCancelsTransport() async throws {
        let stopGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStop: {
                try await stopGate.wait()
                return DictationTransportFinal(text: "late")
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-cancel-during-stop"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let stopTask = Task { @MainActor in
            await session.stop()
        }
        #expect(await waitForCondition { transport.stopCalls == 1 })

        await session.cancel()
        await stopTask.value
        await collector.waitUntilFinished()

        #expect(transport.cancelCalls == 1)
        #expect(collector.error == nil)
        #expect(collector.events.isEmpty)
        await stopGate.release()
    }

    @Test("Concurrent stop calls share one transport.stop and finish identically")
    func concurrentStopsAreIdempotent() async throws {
        let stopGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStop: {
                try await stopGate.wait()
                return DictationTransportFinal(text: "once")
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-concurrent-stop"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let stop1 = Task { @MainActor in await session.stop() }
        let stop2 = Task { @MainActor in await session.stop() }
        #expect(await waitForCondition { transport.stopCalls == 1 })

        await stopGate.release()
        await stop1.value
        await stop2.value
        await collector.waitUntilFinished()

        #expect(transport.stopCalls == 1)
        #expect(collector.events.count == 1)
    }

    @Test("Sequential stop calls are idempotent and preserve keptAudio, finalWords, and finalPassReport")
    func sequentialStopsAreIdempotent() async throws {
        let stopAttempt = NSLock()
        nonisolated(unsafe) var stopCount = 0
        let transport = FakeDictationTransport(
            onStop: {
                let callNumber: Int = stopAttempt.withLock {
                    stopCount += 1
                    return stopCount
                }
                if callNumber > 1 {
                    throw ASRStreamTransportError.sessionClosed
                }
                return DictationTransportFinal(
                    text: "finished once",
                    committedText: "finished once",
                    activeText: "",
                    words: [DictationWord(word: "finished", start: 0.0, end: 0.4)]
                )
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-sequential-stop"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: true),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        await session.stop()
        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.stopCalls == 1)
        #expect(transport.cancelCalls == 0)
        #expect(source.stopFlushFlags == [true])
        #expect(session.keptAudio?.pcm16.count == 3_200)
        #expect(session.finalWords == [DictationWord(word: "finished", start: 0.0, end: 0.4)])
        #expect(session.finalPassReport == DictationFinalPassReport(result: .finished, fallback: .none))
        #expect(collector.events.count == 1)
    }

    @Test("transport.stop failure runs offline fallback over kept audio")
    func transportStopFailureRunsFallback() async throws {
        let transport = FakeDictationTransport(
            onStop: {
                throw TestTransportError("500 internal error", code: "http_500")
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { kept, _ in
            #expect(kept.pcm16.count == 3_200)
            return "recovered on stop error"
        }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-stop-error"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(fallback.calls.count == 1)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "recovered on stop error" && snap)
        } else {
            Issue.record("Expected offline fallback transcript when transport.stop fails")
        }
    }

    @Test("Stop during slow audio start cancels start without hanging")
    func stopDuringSlowStartAbortsCleanly() async throws {
        let captureGate = TestAsyncGate()
        let transport = FakeDictationTransport()
        let source = FakeAudioSource()
        source.startGate = captureGate
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-stop-during-start"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        let startTask = Task { @MainActor in
            try await session.start()
        }
        #expect(await waitForCondition { source.startCalls == 1 })

        await session.stop()
        await #expect(throws: CancellationError.self) {
            _ = try await startTask.value
        }
        await collector.waitUntilFinished()
        #expect(collector.error == nil)
        #expect(transport.stopCalls == 0)
        await captureGate.release()
    }

    @Test("Session levels stream forwards audio source levels and finishes on stop")
    func levelsForwardAndFinishOnStop() async throws {
        let transport = FakeDictationTransport(
            onStop: { DictationTransportFinal(text: "ok") }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-levels"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )

        let levelsTask = Task<[DictationLevelFrame], Never> {
            var frames: [DictationLevelFrame] = []
            for await frame in session.levels {
                frames.append(frame)
            }
            return frames
        }

        _ = try await session.start()
        source.push(samples: 800, amplitude: 0.5)
        #expect(await waitForCondition { transport.sentAudio.count == 2 })

        await session.stop()
        let frames = await levelsTask.value
        #expect(frames.count == 2)
        #expect(frames.allSatisfy { $0.level > 0 })
    }

    @Test("rebuildCapture rebuilds the audio source and continues streaming")
    func rebuildCaptureKeepsStreaming() async throws {
        let transport = FakeDictationTransport(
            onStop: { DictationTransportFinal(text: "across route change") }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-rebuild"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        try await session.rebuildCapture()
        #expect(source.rebuildCalls == 1)
        source.push(samples: 800)
        #expect(await waitForCondition { transport.sentAudio.count == 2 })

        await session.stop()
        #expect(transport.stopCalls == 1)
    }

    @Test("After engineLost, levels keep emitting and rebuildCapture still succeeds with live audio")
    func backendLossPreservesLevelsAndRebuildCapture() async throws {
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        source.requireAudioOnRebuild = true
        let fallback = FakeOfflineFallback { _, _ in "rebuilt after loss" }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-loss-levels-rebuild"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: true),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)
        let levelsTask = Task<[DictationLevelFrame], Never> {
            var frames: [DictationLevelFrame] = []
            for await frame in session.levels {
                frames.append(frame)
            }
            return frames
        }

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        transport.yield(.engineLost(TestTransportError("dropped")))
        #expect(await waitForCondition {
            collector.events.contains {
                if case .engineLost = $0 { return true }
                return false
            }
        })

        // Pushing audio after backend loss must still yield live levels and keep PCM.
        let postLossLevel = source.pushReturningLevel(samples: 800, amplitude: 0.5)
        #expect(postLossLevel != nil && postLossLevel! > 0)

        // Route-change rebuildCapture() requires feed.feed(...) to return a non-nil level.
        try await session.rebuildCapture()
        #expect(source.rebuildCalls == 1)

        // Audio pushed after rebuild continues emitting levels and accumulating into keptPCM.
        let postRebuildLevel = source.pushReturningLevel(samples: 800, amplitude: 0.6)
        #expect(postRebuildLevel != nil && postRebuildLevel! > 0)

        await session.stop()
        await collector.waitUntilFinished()
        let frames = await levelsTask.value

        #expect(frames.count == 4, "initial + post-loss + rebuild probe + post-rebuild levels")
        #expect(frames.allSatisfy { $0.level > 0 })
        #expect(session.keptAudio?.pcm16.count == 6_400)
        #expect(fallback.calls.count == 1)
        #expect(fallback.calls[0].kept.pcm16.count == 6_400)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
    }

    @Test("After engineLost, multi-buffer resampler tail flush drains every tail buffer into keptPCM")
    func backendLossDrainsMultiBufferResamplerTail() throws {
        let inputFormat = try #require(AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            channels: 1,
            interleaved: false
        ))
        let targetFormat = try DictationMicrophone.speechFormat()
        let avConverter = try #require(AVAudioConverter(from: inputFormat, to: targetFormat))

        var flushBufferAllocations = 0
        let converter = DictationAudioConverter(converter: avConverter) { format, capacity in
            if capacity == 4_096 {
                // Force DictationAudioConverter.flush to drain the resampler tail across multiple buffers.
                flushBufferAllocations += 1
                return AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4)
            }
            return AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity)
        }

        let (audioStream, audioContinuation) = AsyncStream.makeStream(of: RemoteAudioInput.self)
        let (_, eventContinuation) = AsyncThrowingStream.makeStream(of: DictationEvent.self)
        _ = audioStream
        let kept = RemoteKeptPCM(retainBytes: true)
        let captureState = RemoteCaptureState()
        let sink = RemotePCMSink(
            audio: audioContinuation,
            events: eventContinuation,
            kept: kept,
            captureState: captureState
        )
        let feed = DictationPCMFeed(converter: converter, sink: sink, level: .converted)

        let inputFrames: AVAudioFrameCount = 2_400 // 50 ms at 48 kHz
        let inputBuffer = try #require(AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: inputFrames))
        inputBuffer.frameLength = inputFrames
        let channel = try #require(inputBuffer.floatChannelData?[0])
        for i in 0 ..< Int(inputFrames) {
            channel[i] = 0.25 * sin(2 * .pi * 440 * Float(i) / 48_000)
        }
        #expect(feed.feed(inputBuffer, at: nil, nativeLevel: 0.25) != nil)

        // Simulate loseBackend: enter backendLost mode and finish audioContinuation.
        captureState.setMode(.backendLost)
        audioContinuation.finish()

        let samplesBeforeFlush = kept.sampleCount
        feed.flush()
        let flushedSamples = kept.sampleCount - samplesBeforeFlush

        #expect(flushBufferAllocations > 2, "resampler tail should span multiple 4-frame flush buffers")
        #expect(flushedSamples > 4, "must drain past the first 4-frame tail buffer instead of aborting")
    }

    @Test("ClockDeadlineRace cancels operation and invokes onDiscard when expire() runs before arm()")
    func clockDeadlineRaceEarlyExpireCancelsOperation() async throws {
        let discardLock = NSLock()
        nonisolated(unsafe) var discardedValues: [Int] = []
        let race = ClockDeadlineRace<Int>(onDiscard: { value in
            discardLock.withLock { discardedValues.append(value) }
        })

        // Simulate the timer firing before arm() stores operation/timer.
        race.expire()

        let opCancelledGate = TestAsyncGate()
        let timerCancelledGate = TestAsyncGate()
        let operation = Task.detached {
            await withTaskCancellationHandler {
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(2))
                }
            } onCancel: {
                Task { await opCancelledGate.release() }
            }
        }
        let timer = Task.detached {
            await withTaskCancellationHandler {
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(2))
                }
            } onCancel: {
                Task { await timerCancelledGate.release() }
            }
        }

        let outcome: Int? = try await withCheckedThrowingContinuation { continuation in
            race.arm(continuation, operation: operation, timer: timer)
        }
        #expect(outcome == nil)

        // Both operation and timer must have been cancelled by arm().
        try await opCancelledGate.wait()
        try await timerCancelledGate.wait()
        await operation.value
        await timer.value

        // A late result arriving after expiration must invoke onDiscard.
        race.finish(.success(42))
        let discarded = discardLock.withLock { discardedValues }
        #expect(discarded == [42])
    }

    @Test("Late transport returned after ready timeout or cancel is cancelled instead of leaked")
    func lateTransportReturnedAfterReadyTimeoutOrCancelIsCancelled() async throws {
        /// Gate that ignores task cancellation, mimicking a transport factory that finishes
        /// creating a transport just after timeout or session cancellation.
        actor UncancellableGate {
            private var open = false
            private var waiters: [CheckedContinuation<Void, Never>] = []

            func wait() async {
                if open { return }
                await withCheckedContinuation { continuation in
                    if open {
                        continuation.resume()
                    } else {
                        waiters.append(continuation)
                    }
                }
            }

            func release() {
                open = true
                let pending = waiters
                waiters.removeAll(keepingCapacity: false)
                for waiter in pending {
                    waiter.resume()
                }
            }
        }

        // Case 1: Ready timeout wins while transportFactory is still completing.
        do {
            let factoryGate = UncancellableGate()
            let lateTransport = FakeDictationTransport()
            let factoryEntered = NSLock()
            nonisolated(unsafe) var entered = false
            let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
            let clock = ManualDictationClock()
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-late-timeout"),
                audio: { source },
                transport: {
                    factoryEntered.withLock { entered = true }
                    await factoryGate.wait()
                    return lateTransport
                },
                readyTimeout: .seconds(5)
            )
            let session = try engine.makeSession(
                DictationTakeRequest(locale: Locale(identifier: "en-US")),
                preparation: DictationPreparation(),
                clock: clock
            )
            let collector = EventCollector(session.events)

            _ = try await session.start()
            #expect(await waitForCondition { factoryEntered.withLock { entered } })

            clock.advance(by: .seconds(5))
            #expect(await waitForCondition {
                collector.events.contains {
                    if case .engineLost(let err) = $0 {
                        return err as? RemoteDictationError == .readyTimedOut
                    }
                    return false
                }
            })

            await factoryGate.release()
            #expect(await waitForCondition { lateTransport.cancelCalls == 1 })
            #expect(lateTransport.startCalls.isEmpty)

            await session.stop()
            await collector.waitUntilFinished()
        }

        // Case 2: Session cancel() wins while transportFactory is still completing.
        do {
            let factoryGate = UncancellableGate()
            let lateTransport = FakeDictationTransport()
            let factoryEntered = NSLock()
            nonisolated(unsafe) var entered = false
            let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-late-cancel"),
                audio: { source },
                transport: {
                    factoryEntered.withLock { entered = true }
                    await factoryGate.wait()
                    return lateTransport
                }
            )
            let session = try engine.makeSession(
                DictationTakeRequest(locale: Locale(identifier: "en-US")),
                preparation: DictationPreparation(),
                clock: ManualDictationClock()
            )
            let collector = EventCollector(session.events)

            _ = try await session.start()
            #expect(await waitForCondition { factoryEntered.withLock { entered } })

            await session.cancel()
            await collector.waitUntilFinished()

            await factoryGate.release()
            #expect(await waitForCondition { lateTransport.cancelCalls == 1 })
            #expect(lateTransport.startCalls.isEmpty)
        }
    }

    @Test("Stop awaits updatesListenTask to drain all trailing pausePass and live updates before final")
    func stopDrainsAllTrailingUpdatesBeforeEmittingFinal() async throws {
        let rev1 = DictationRevision(
            liveText: "alpha",
            revisedText: "Alpha",
            startUTF16: 0,
            settledPrefixUTF16: 5,
            durationMs: 12
        )
        let rev2 = DictationRevision(
            liveText: "beta",
            revisedText: "Beta",
            startUTF16: 6,
            settledPrefixUTF16: 10,
            durationMs: 15
        )
        let transport = FakeDictationTransport()
        transport.setOnStop {
            // Yield multiple trailing updates right before FakeDictationTransport.stop()'s
            // defer finishes `updates`, then return an empty final so the late live update
            // must be drained before emitTransportFinal runs.
            transport.yield(.pausePass(rev1))
            transport.yield(.replaceFinalTranscript("Alpha Beta", snap: false, committedText: "Alpha", activeText: "Beta"))
            transport.yield(.pausePass(rev2))
            return DictationTransportFinal(text: "")
        }

        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-stop-drain-updates"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .finished, fallback: .liveText))
        #expect(collector.events.count == 4)
        if case .pausePass(let r) = collector.events[0] {
            #expect(r == rev1)
        } else { Issue.record("Expected first trailing pausePass at index 0") }
        if case .replaceFinalTranscript(let text, let snap, _, _) = collector.events[1] {
            #expect(text == "Alpha Beta" && !snap)
        } else { Issue.record("Expected late live update at index 1") }
        if case .pausePass(let r) = collector.events[2] {
            #expect(r == rev2)
        } else { Issue.record("Expected second trailing pausePass at index 2") }
        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = collector.events[3] {
            #expect(text == "Alpha Beta" && snap && committed == "Alpha Beta" && active == "")
        } else { Issue.record("Expected preserved live text final at index 3") }
    }

    @Test("Updates stream closing before readiness resolves still triggers engineLost and fallback")
    func preReadyUpdatesEOFStillTriggersEngineLostAndFallback() async throws {
        let transport = FakeDictationTransport()
        transport.setOnStart { _, _ in
            // Close updates while start() is still running (before readinessResolved = true)
            // and let updatesListenTask observe EOF before start() returns successfully.
            transport.finishUpdates()
            try await Task.sleep(for: .milliseconds(25))
            return DictationEngineInfo(backend: "yuwp-asr", model: "qwen3-asr-0.6b")
        }

        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let fallback = FakeOfflineFallback { _, _ in "pre-ready eof fallback" }
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-pre-ready-eof"),
            audio: { source },
            transport: { transport },
            fallback: fallback
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition {
            collector.events.contains {
                if case .engineLost(let err) = $0 {
                    return err as? RemoteDictationError == .transportClosed
                }
                return false
            }
        })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.stopCalls == 0)
        #expect(fallback.calls.count == 1)
        #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .appleOffline))
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "pre-ready eof fallback" && snap)
        } else {
            Issue.record("Expected fallback transcript after pre-ready updates EOF")
        }
    }

    @Test("Audio-thread capture failure is visible synchronously to immediate stop() and start()")
    func audioThreadCaptureFailureIsVisibleSynchronously() async throws {
        // Case 1: Capture fails mid-take and consumer immediately calls stop() in catch.
        do {
            let transport = FakeDictationTransport(
                onStop: { DictationTransportFinal(text: "must not finalize truncated audio") }
            )
            let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-sync-capture-err-stop"),
                audio: { source },
                transport: { transport }
            )
            let session = try engine.makeSession(
                DictationTakeRequest(locale: Locale(identifier: "en-US")),
                preparation: DictationPreparation(),
                clock: ManualDictationClock()
            )

            _ = try await session.start()
            #expect(await waitForCondition { transport.sentAudio.count == 1 })

            let expectedError = DictationCaptureError.audioConverterFailed("corrupted frame")
            let consumerTask = Task<Error?, Never> { @MainActor in
                do {
                    for try await _ in session.events {}
                    return nil
                } catch {
                    // Immediately call stop() before any async onTermination hop can run.
                    await session.stop()
                    return error
                }
            }

            await Task.yield()
            source.triggerCaptureLost(expectedError)
            let caught = await consumerTask.value

            #expect(caught as? DictationCaptureError == expectedError)
            #expect(transport.stopCalls == 0, "stop() must not call transport.stop() after capture failure")
            #expect(transport.cancelCalls == 1)
            #expect(source.stopFlushFlags == [false])
            #expect(session.finalPassReport == DictationFinalPassReport(result: .failed, fallback: .liveText))
        }

        // Case 2: Capture error occurs synchronously during start() before start() returns.
        do {
            let transport = FakeDictationTransport()
            let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 0)
            let expectedError = DictationCaptureError.audioConverterFailed("init conversion failed")
            source.onStartFeedCreated = { feed in
                feed.captureLost(expectedError)
            }
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-sync-capture-err-start"),
                audio: { source },
                transport: { transport }
            )
            let session = try engine.makeSession(
                DictationTakeRequest(locale: Locale(identifier: "en-US")),
                preparation: DictationPreparation(),
                clock: ManualDictationClock()
            )

            await #expect(throws: expectedError) {
                _ = try await session.start()
            }
        }
    }

    @Test("languageHint prefers request.locale over preferredLanguages and falls back when locale has no language")
    func languageHintPrefersRequestLocaleOverPreferredLanguages() async throws {
        // Explicit take locale zh-CN wins over preferredLanguages ["en-US", "zh-Hans"].
        do {
            let transport = FakeDictationTransport(onStop: { DictationTransportFinal(text: "你好") })
            let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-lang-locale"),
                audio: { source },
                transport: { transport }
            )
            let request = DictationTakeRequest(
                locale: Locale(identifier: "zh-CN"),
                preferredLanguages: [
                    Locale.Language(identifier: "en-US"),
                    Locale.Language(identifier: "zh-Hans"),
                ]
            )
            let session = try engine.makeSession(
                request,
                preparation: DictationPreparation(),
                clock: ManualDictationClock()
            )
            _ = try await session.start()
            #expect(await waitForCondition { transport.startCalls.count == 1 })
            #expect(transport.startCalls[0].language == "zh")
            await session.stop()
        }

        // Locale without a language code falls back to preferredLanguages.first.
        do {
            let transport = FakeDictationTransport(onStop: { DictationTransportFinal(text: "hello") })
            let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-lang-fallback"),
                audio: { source },
                transport: { transport }
            )
            let request = DictationTakeRequest(
                locale: Locale(identifier: "_US"),
                preferredLanguages: [Locale.Language(identifier: "en-US")]
            )
            let session = try engine.makeSession(
                request,
                preparation: DictationPreparation(),
                clock: ManualDictationClock()
            )
            _ = try await session.start()
            #expect(await waitForCondition { transport.startCalls.count == 1 })
            #expect(transport.startCalls[0].language == "en")
            await session.stop()
        }
    }

    @Test("Cancel after completed stop is a no-op and preserves keptAudio and transport state")
    func cancelAfterCompletedStopIsNoOp() async throws {
        let transport = FakeDictationTransport(
            onStop: { DictationTransportFinal(text: "done") }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 1_600)
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-cancel-after-stop"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: true),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        await session.stop()
        await collector.waitUntilFinished()

        await session.cancel()

        #expect(source.stopFlushFlags == [true], "cancel after completed stop must not stop audio source again")
        #expect(transport.stopCalls == 1)
        #expect(transport.cancelCalls == 0, "cancel after completed stop must not cancel finished transport")
        #expect(session.keptAudio?.pcm16.count == 3_200, "cancel after completed stop must not wipe keptAudio")
    }

    @Test("Cancel during slow audio source stop cancels transport immediately and stops source once")
    func cancelDuringSlowSourceStopCancelsTransportImmediatelyAndDeduplicatesSourceStop() async throws {
        let stopGate = TestAsyncGate()
        let transport = FakeDictationTransport()
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 800)
        source.stopGate = stopGate
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-cancel-slow-source-stop"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition { transport.sentAudio.count == 1 })

        let stopTask = Task { @MainActor in await session.stop() }
        #expect(await waitForCondition { source.stopFlushFlags.count == 1 })

        let cancelTask = Task { @MainActor in await session.cancel() }
        // transport.cancel() must fire before source.stop(...) finishes.
        #expect(await waitForCondition { transport.cancelCalls == 1 })
        #expect(source.stopFlushFlags.count == 1, "cancel must share in-flight source.stop instead of calling it twice")

        await stopGate.release()
        await stopTask.value
        await cancelTask.value
        await collector.waitUntilFinished()

        #expect(source.stopFlushFlags == [true])
        #expect(transport.cancelCalls == 1)
        #expect(transport.stopCalls == 0)
    }

    @Test("Audio capture start failure closes events stream and cleans up tasks without hanging")
    func startFailureClosesEventsAndCleansUp() async throws {
        let readyGate = TestAsyncGate()
        let transport = FakeDictationTransport(
            onStart: { _, _ in
                try await readyGate.wait()
                return nil
            }
        )
        let source = FakeAudioSource(sampleRate: 16_000, initialSamples: 0)
        source.startError = DictationCaptureError.audioCaptureUnavailable
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-start-capture-fail"),
            audio: { source },
            transport: { transport }
        )
        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US")),
            preparation: DictationPreparation(),
            clock: ManualDictationClock()
        )
        let collector = EventCollector(session.events)

        await #expect(throws: DictationCaptureError.audioCaptureUnavailable) {
            _ = try await session.start()
        }
        await collector.waitUntilFinished()

        #expect(collector.error as? DictationCaptureError == .audioCaptureUnavailable)
        #expect(source.stopFlushFlags == [false])
        await session.cancel()
        #expect(source.stopFlushFlags == [false])
        await readyGate.release()
    }

    @Test("Reading levels after cancel or stop without start returns a finished stream without building audio source")
    func levelsAfterCancelOrStopWithoutStartFinishesImmediately() async throws {
        for useCancel in [true, false] {
            var factoryCalls = 0
            let engine = RemoteDictationEngine(
                id: DictationEngineID(rawValue: "remote-levels-after-teardown"),
                audio: {
                    factoryCalls += 1
                    return FakeAudioSource()
                },
                transport: { FakeDictationTransport() }
            )
            let session = try engine.makeSession(
                DictationTakeRequest(locale: Locale(identifier: "en-US")),
                preparation: DictationPreparation(),
                clock: ManualDictationClock()
            )
            if useCancel {
                await session.cancel()
            } else {
                await session.stop()
            }

            var frames: [DictationLevelFrame] = []
            for await frame in session.levels {
                frames.append(frame)
            }
            #expect(frames.isEmpty)
            #expect(factoryCalls == 0, "levels after teardown must not construct a fresh audio source")
        }
    }

    @Test("RemoteKeptPCM drains retained chunks once while preserving sampleCount")
    func keptPCMDrainsOnceAndPreservesSampleCount() async {
        let kept = RemoteKeptPCM(retainBytes: true)
        kept.append(Data([1, 2, 3, 4]))
        kept.append(Data([5, 6]))

        #expect(kept.sampleCount == 3)
        #expect(kept.retainedByteCount == 6)

        let (chunks, totalBytes) = kept.takeChunks()
        #expect(totalBytes == 6)
        #expect(kept.retainedByteCount == 0, "takeChunks must release internal chunk storage immediately")
        #expect(kept.sampleCount == 3, "sampleCount remains available for stop-deadline sizing")

        let assembled = await RemoteKeptPCM.assemble(chunks: chunks, totalBytes: totalBytes)
        #expect(assembled.sampleRate == 16_000)
        #expect(assembled.pcm16 == Data([1, 2, 3, 4, 5, 6]))

        let (secondChunks, secondBytes) = kept.takeChunks()
        #expect(secondChunks.isEmpty)
        #expect(secondBytes == 0)
    }

    // MARK: - DictationFileSource & Format Conversion

    @Test("DictationFileSource at 48 kHz resamples to 16 kHz mono s16le PCM and populates keptAudio")
    func fileSource48kHzConvertsTo16kHzMonoS16LE() async throws {
        let wavURL = try makeWAV(seconds: 0.3, sampleRate: 48_000)
        defer { try? FileManager.default.removeItem(at: wavURL) }

        let transport = FakeDictationTransport(
            onStop: {
                DictationTransportFinal(
                    text: "resampled audio",
                    words: [DictationWord(word: "resampled", start: 0.0, end: 0.25)]
                )
            }
        )
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "remote-file-48k"),
            audio: { DictationFileSource(url: wavURL, pace: .asFastAsPossible) },
            transport: { transport }
        )

        let session = try engine.makeSession(
            DictationTakeRequest(locale: Locale(identifier: "en-US"), keepAudio: true),
            preparation: DictationPreparation(),
            clock: SystemDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        // 0.3 s at 16 kHz mono s16le = 4800 samples = 9600 bytes (allow small resampler filter slack).
        #expect(await waitForCondition(timeout: .seconds(3)) { transport.totalSentBytes >= 9_000 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(transport.totalSentBytes % 2 == 0)
        #expect(abs(transport.totalSentBytes - 9_600) <= 640)
        let kept = try #require(session.keptAudio)
        #expect(kept.sampleRate == 16_000)
        #expect(kept.pcm16.count == transport.totalSentBytes)
        #expect(session.finalWords == [DictationWord(word: "resampled", start: 0.0, end: 0.25)])
    }

    @Test("End-to-end RemoteDictationEngine driving ASRStreamHTTPTransport over DictationFileSource")
    func endToEndWithASRStreamHTTPTransport() async throws {
        let wavURL = try makeWAV(seconds: 0.25, sampleRate: 16_000)
        defer { try? FileManager.default.removeItem(at: wavURL) }

        final class IntegrationStubProtocol: URLProtocol, @unchecked Sendable {
            private static let lock = NSLock()
            private nonisolated(unsafe) static var feedCount = 0
            private nonisolated(unsafe) static var totalAudioBytes = 0

            static func reset() {
                lock.withLock {
                    feedCount = 0
                    totalAudioBytes = 0
                }
            }

            static var receivedAudioBytes: Int {
                lock.withLock { totalAudioBytes }
            }

            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                let url = request.url!
                let method = request.httpMethod ?? "GET"
                let body = readBody(from: request)

                let data: Data
                do {
                    if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                        data = try JSONEncoder().encode(
                            ASRStreamWire.CreateResponse(
                                sessionID: "e2e-1",
                                contextApplied: true,
                                endpointingApplied: false
                            )
                        )
                    } else if method == "POST", url.path == "/v1/audio/transcriptions/stream/e2e-1" {
                        let count: Int = Self.lock.withLock {
                            Self.feedCount += 1
                            Self.totalAudioBytes += body.count
                            return Self.feedCount
                        }
                        let words: [ASRStreamWire.Word]? = switch count {
                        case 1: [ASRStreamWire.Word(word: "hello", start: 0.0, end: 0.1)]
                        case 2: [ASRStreamWire.Word(word: "world", start: 0.1, end: 0.2)]
                        default: nil
                        }
                        let update = ASRStreamWire.Update(
                            text: count == 1 ? "hello" : "hello world",
                            committedText: count == 1 ? "" : "hello",
                            activeText: count == 1 ? "hello" : "world",
                            updateKind: count == 1 ? .partial : .segmentCommit,
                            isFinal: false,
                            batchCorrected: count == 2 ? true : nil,
                            words: words
                        )
                        data = try JSONEncoder().encode(update)
                    } else if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/e2e-1" {
                        data = try JSONEncoder().encode(
                            ASRStreamWire.Update(
                                text: "Hello world.",
                                committedText: "Hello world.",
                                activeText: "",
                                updateKind: .final,
                                isFinal: true
                            )
                        )
                    } else {
                        data = try JSONEncoder().encode(ASRStreamWire.ErrorResponse(message: "unexpected"))
                    }
                } catch {
                    client?.urlProtocol(self, didFailWithError: error)
                    return
                }

                let response = HTTPURLResponse(
                    url: url,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: data)
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}

            private func readBody(from request: URLRequest) -> Data {
                if let body = request.httpBody { return body }
                guard let stream = request.httpBodyStream else { return Data() }
                stream.open()
                defer { stream.close() }
                var data = Data()
                var buffer = [UInt8](repeating: 0, count: 4_096)
                while stream.hasBytesAvailable {
                    let count = stream.read(&buffer, maxLength: buffer.count)
                    if count <= 0 { break }
                    data.append(buffer, count: count)
                }
                return data
            }
        }

        IntegrationStubProtocol.reset()
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [IntegrationStubProtocol.self]
        let urlSession = URLSession(configuration: config)
        defer { urlSession.invalidateAndCancel() }

        let endpoint = URL(string: "http://e2e-stub.local:7936")!
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "asr-stream-e2e"),
            audio: { DictationFileSource(url: wavURL, pace: .asFastAsPossible) },
            transport: {
                ASRStreamHTTPTransport(endpoint: endpoint, model: "qwen3-asr-0.6b", session: urlSession)
            }
        )

        let session = try engine.makeSession(
            DictationTakeRequest(
                locale: Locale(identifier: "en-US"),
                vocabulary: DictationVocabulary(phrases: ["Yuwp"]),
                keepAudio: true
            ),
            preparation: DictationPreparation(),
            clock: SystemDictationClock()
        )
        let collector = EventCollector(session.events)

        _ = try await session.start()
        #expect(await waitForCondition(timeout: .seconds(3)) { IntegrationStubProtocol.receivedAudioBytes >= 8_000 })

        await session.stop()
        await collector.waitUntilFinished()

        #expect(collector.error == nil)
        #expect(IntegrationStubProtocol.receivedAudioBytes == 8_000) // 0.25 s * 16000 * 2 bytes
        #expect(session.keptAudio?.pcm16.count == 8_000)
        #expect(session.finalWords == [
            DictationWord(word: "hello", start: 0.0, end: 0.1),
            DictationWord(word: "world", start: 0.1, end: 0.2),
        ])
        if case .replaceFinalTranscript(let text, let snap, _, _)? = collector.events.last {
            #expect(text == "Hello world." && snap)
        } else {
            Issue.record("Expected final transcript from ASRStreamHTTPTransport")
        }
    }
}
