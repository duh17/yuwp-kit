@preconcurrency import AVFoundation
import DictationAudio
import DictationCore
import Foundation

/// Errors surfaced by `RemoteDictationEngine` and its sessions.
public enum RemoteDictationError: Error, Sendable, Equatable, DictationCodedError, LocalizedError {
    case readyTimedOut
    case stopTimedOut
    case transportClosed
    case alreadyStarted

    public var code: String {
        switch self {
        case .readyTimedOut: "remote_ready_timed_out"
        case .stopTimedOut: "remote_stop_timed_out"
        case .transportClosed: "remote_transport_closed"
        case .alreadyStarted: "remote_already_started"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .readyTimedOut:
            return "Remote dictation transport did not become ready in time."
        case .stopTimedOut:
            return "Remote dictation transport did not return a final transcript in time."
        case .transportClosed:
            return "Remote dictation transport closed before finishing the take."
        case .alreadyStarted:
            return "Remote dictation session has already been started."
        }
    }
}

/// A `DictationEngine` that captures audio through a `DictationAudioSource` and streams
/// 16 kHz mono signed 16-bit little-endian PCM over any `DictationTransport`.
///
/// Audio capture starts immediately without waiting for the transport to become ready;
/// PCM is buffered losslessly up to `preReadyBufferBytes` and flushed in order once ready.
/// When a `fallback` is supplied or `request.keepAudio` is set, the session retains the take's
/// 16 kHz s16le PCM on device so a mid-take transport loss (or stop timeout) emits `.engineLost`
/// and runs the offline fallback at `stop()`.
public final class RemoteDictationEngine: DictationEngine {
    /// Default wait for transport readiness before reporting `.engineLost`.
    public static let defaultReadyTimeout: Duration = .seconds(10)
    /// Default pre-ready PCM buffer cap (~16 seconds of 16 kHz mono s16le).
    public static let defaultPreReadyBufferBytes = 512 * 1024
    /// Default remote engine capabilities.
    public static let defaultCapabilities = DictationEngineCapabilities(
        onDevice: false,
        pausePass: true,
        finalPass: true,
        wordTiming: true,
        vocabulary: true,
        lateVocabulary: false
    )

    public let id: DictationEngineID
    public let capabilities: DictationEngineCapabilities

    private let audioFactory: DictationAudioSourceFactory
    private let transportFactory: @Sendable () async throws -> any DictationTransport
    private let fallback: (any DictationOfflineFallback)?
    private let readyTimeout: Duration
    private let preReadyBufferBytes: Int
    private let finalLimit: @Sendable (_ audioSeconds: Double) -> Duration
    private let fallbackTimeLimit: @Sendable (_ sampleCount: Int) -> Duration

    public init(
        id: DictationEngineID,
        audio: @escaping DictationAudioSourceFactory,
        transport: @escaping @Sendable () async throws -> any DictationTransport,
        fallback: (any DictationOfflineFallback)? = nil,
        readyTimeout: Duration = RemoteDictationEngine.defaultReadyTimeout,
        preReadyBufferBytes: Int = RemoteDictationEngine.defaultPreReadyBufferBytes,
        capabilities: DictationEngineCapabilities = RemoteDictationEngine.defaultCapabilities
    ) {
        self.id = id
        self.capabilities = capabilities
        self.audioFactory = audio
        self.transportFactory = transport
        self.fallback = fallback
        self.readyTimeout = readyTimeout
        self.preReadyBufferBytes = max(0, preReadyBufferBytes)
        self.finalLimit = Self.defaultFinalLimit(audioSeconds:)
        self.fallbackTimeLimit = Self.defaultFallbackTimeLimit(sampleCount:)
    }

    /// How long `stop()` waits for the transport to drain and return its final transcript:
    /// 3 s + 0.2 s per audio second (up to 60 s server budget) + 5 s network margin,
    /// floored at 15 s and capped at 65 s.
    public nonisolated static func defaultFinalLimit(audioSeconds: Double) -> Duration {
        let serverMs = min(60_000, 3_000 + 200 * max(0, audioSeconds))
        return .milliseconds(Int(min(65_000, max(15_000, serverMs + 5_000))))
    }

    /// How long `stop()` waits for the offline fallback over kept audio:
    /// at least 15 s, or 1x real-time for takes longer than 15 s.
    nonisolated static func defaultFallbackTimeLimit(sampleCount: Int) -> Duration {
        max(.seconds(15), .milliseconds(max(0, sampleCount) / 16))
    }

    public func prewarm(_ request: DictationTakeRequest) async throws {
        // Remote transports open per-take streams on demand.
    }

    public func prepare(_ request: DictationTakeRequest) async throws -> DictationPreparation {
        DictationPreparation(transcriptionLocale: request.locale, info: nil)
    }

    public func makeSession(
        _ request: DictationTakeRequest,
        preparation _: DictationPreparation,
        clock: any DictationClock
    ) throws -> any DictationEngineSession {
        RemoteDictationSession(
            request: request,
            clock: clock,
            audioFactory: audioFactory,
            transportFactory: transportFactory,
            fallback: fallback,
            readyTimeout: readyTimeout,
            preReadyBufferBytes: preReadyBufferBytes,
            finalLimit: finalLimit,
            fallbackTimeLimit: fallbackTimeLimit
        )
    }

    public func unload() async {
        // No persistent resources held across takes.
    }
}

// MARK: - Session

/// Readiness shares the PCM drain's ordering lane so only the drain sends audio,
/// and buffered pre-ready chunks always flush ahead of live audio and `stop()`.
enum RemoteAudioInput: Sendable {
    case pcm(Data)
    case ready(any DictationTransport, DictationEngineInfo?)
}

private struct ReadyInfoBox: Sendable {
    let info: DictationEngineInfo?
}

private enum StopTransportOutcome: Sendable {
    case finished(DictationTransportFinal)
    case lost
}

@MainActor
public final class RemoteDictationSession: DictationEngineSession {
    /// Tap chunks the internal PCM queue may buffer ahead of the drain before overflow.
    nonisolated static let pcmBufferLimit = 256

    public let events: AsyncThrowingStream<DictationEvent, Error>
    public var levels: AsyncStream<DictationLevelFrame> {
        if let audioSource {
            return audioSource.levels
        }
        if cancelled || stopped {
            return AsyncStream { $0.finish() }
        }
        return ensureAudioSource().levels
    }

    public private(set) var metrics: DictationEngineMetrics?
    public private(set) var finalPassReport = DictationFinalPassReport()
    public private(set) var keptAudio: DictationKeptAudio?
    public private(set) var finalWords: [DictationWord]?

    private let request: DictationTakeRequest
    private let clock: any DictationClock
    private let audioFactory: DictationAudioSourceFactory
    private let transportFactory: @Sendable () async throws -> any DictationTransport
    private let fallback: (any DictationOfflineFallback)?
    private let readyTimeout: Duration
    private let preReadyBufferBytes: Int
    private let finalLimit: @Sendable (_ audioSeconds: Double) -> Duration
    private let fallbackTimeLimit: @Sendable (_ sampleCount: Int) -> Duration

    private let eventContinuation: AsyncThrowingStream<DictationEvent, Error>.Continuation
    private let keptPCM: RemoteKeptPCM
    private let captureState = RemoteCaptureState()

    private var audioSource: (any DictationAudioSource)?
    private var transport: (any DictationTransport)?
    private var transportCancelled = false

    private var audioContinuation: AsyncStream<RemoteAudioInput>.Continuation?
    private var pendingAudioStream: AsyncStream<RemoteAudioInput>?
    private var readinessTask: Task<Void, Never>?
    private var audioDrainTask: Task<Void, Never>?
    private var updatesListenTask: Task<Void, Never>?
    private var cancelCaptureAttempt: (() -> Void)?
    private var stopTask: Task<Void, Never>?
    private var audioSourceStopTask: Task<Void, Never>?
    private var audioSourceStopped = false

    private var started = false
    private var recording = false
    private var readinessResolved = false
    private var updatesStreamEnded = false
    private var captureStopped = false
    private var stoppingTransport = false
    private var stopped = false
    private var cancelled = false
    private var backendLost: Error?
    private var terminalError: Error?

    private var effectiveTerminalError: Error? {
        terminalError ?? captureState.error
    }

    private struct TranscriptUpdate: Equatable {
        let text: String
        let snap: Bool
        let committedText: String?
        let activeText: String?
    }

    private struct ResolvedBackend: Equatable {
        let backend: String
        let model: String
    }

    private var lastTranscriptUpdate: TranscriptUpdate?
    private var lastResolvedBackend: ResolvedBackend?
    private var liveTextTracker = DictationTake()
    private var lastLiveText = ""

    nonisolated init(
        request: DictationTakeRequest,
        clock: any DictationClock,
        audioFactory: @escaping DictationAudioSourceFactory,
        transportFactory: @escaping @Sendable () async throws -> any DictationTransport,
        fallback: (any DictationOfflineFallback)?,
        readyTimeout: Duration,
        preReadyBufferBytes: Int,
        finalLimit: @escaping @Sendable (_ audioSeconds: Double) -> Duration,
        fallbackTimeLimit: @escaping @Sendable (_ sampleCount: Int) -> Duration
    ) {
        self.request = request
        self.clock = clock
        self.audioFactory = audioFactory
        self.transportFactory = transportFactory
        self.fallback = fallback
        self.readyTimeout = readyTimeout
        self.preReadyBufferBytes = preReadyBufferBytes
        self.finalLimit = finalLimit
        self.fallbackTimeLimit = fallbackTimeLimit
        self.keptPCM = RemoteKeptPCM(retainBytes: fallback != nil || request.keepAudio)

        let (events, eventContinuation) = AsyncThrowingStream.makeStream(of: DictationEvent.self)
        self.events = events
        self.eventContinuation = eventContinuation
    }

    public func start() async throws -> DictationStartTimings {
        guard !cancelled, !stopped else {
            throw CancellationError()
        }
        guard !started else {
            throw RemoteDictationError.alreadyStarted
        }
        started = true

        // Capture/converter failures can originate on the audio thread. Events
        // remain the first terminal publisher; propagate to session state too.
        eventContinuation.onTermination = { [weak self] termination in
            guard case .finished(let error) = termination, let error else { return }
            Task { @MainActor [weak self] in self?.failSession(error) }
        }

        let (audioStream, audioContinuation) = AsyncStream.makeStream(
            of: RemoteAudioInput.self,
            bufferingPolicy: .bufferingOldest(Self.pcmBufferLimit)
        )
        self.audioContinuation = audioContinuation
        self.pendingAudioStream = audioStream

        let analyzerStart = clock.now
        startReadinessTask()
        let analyzerStartMs = Self.elapsedMs(from: analyzerStart, to: clock.now)

        let captureTimings: DictationStartTimings
        do {
            captureTimings = try await startAudioCapture(audioContinuation: audioContinuation)
        } catch {
            if let terminal = effectiveTerminalError {
                failSession(terminal)
                await cleanupAfterFailedStart(finishEventsWith: terminal)
                throw terminal
            }
            if cancelled || stopped {
                await cleanupAfterFailedStart(finishEventsWith: nil)
                throw CancellationError()
            }
            await cleanupAfterFailedStart(finishEventsWith: error)
            throw error
        }

        if let terminal = effectiveTerminalError {
            failSession(terminal)
            await cleanupAfterFailedStart(finishEventsWith: terminal)
            throw terminal
        }
        if cancelled || stopped {
            await cleanupAfterFailedStart(finishEventsWith: nil)
            throw CancellationError()
        }

        recording = true
        startAudioDrainTask()

        return DictationStartTimings(
            analyzerStartMs: analyzerStartMs,
            audioStartMs: captureTimings.audioStartMs,
            routeSettleMs: captureTimings.routeSettleMs,
            retryMs: captureTimings.retryMs,
            engineStartMs: captureTimings.engineStartMs,
            firstAudioWaitMs: captureTimings.firstAudioWaitMs
        )
    }

    public func rebuildCapture() async throws {
        guard started, !stopped, !cancelled, audioContinuation != nil, let source = audioSource else {
            throw DictationCaptureError.audioCaptureUnavailable
        }
        guard effectiveTerminalError == nil else {
            throw CancellationError()
        }
        do {
            try await runCaptureAttempt {
                try await source.rebuild()
            }
        } catch {
            if error is CancellationError || effectiveTerminalError != nil || cancelled {
                throw CancellationError()
            }
            throw error
        }
    }

    public func stop() async {
        guard !cancelled else { return }
        if let existing = stopTask {
            await existing.value
            return
        }
        guard !stopped else { return }
        stopped = true
        let task = Task<Void, Never> { @MainActor [weak self] in
            await self?.performStop()
        }
        stopTask = task
        await task.value
    }

    public func cancel() async {
        guard !cancelled else { return }
        if stopped, stopTask == nil {
            return
        }
        cancelled = true
        stopped = true
        captureState.setMode(.stopped)

        cancelCaptureAttempt?()
        stopTask?.cancel()
        readinessTask?.cancel()
        readinessTask = nil
        audioDrainTask?.cancel()
        audioDrainTask = nil
        updatesListenTask?.cancel()
        updatesListenTask = nil

        audioContinuation?.finish()
        audioContinuation = nil
        pendingAudioStream = nil

        // Cancel remote transport immediately before awaiting audio teardown.
        cancelTransportOnce()

        await stopAudioSourceOnce(flush: false)
        keptPCM.removeAll()
        keptAudio = nil

        eventContinuation.finish()
        stopTask = nil
    }

    // MARK: - Stop Pipeline

    private func performStop() async {
        defer { cleanupAfterStop() }

        // If stop() landed while start() was still waiting for capture, cancel capture cleanly.
        if !recording {
            cancelCaptureAttempt?()
        }

        if let error = effectiveTerminalError {
            failSession(error)
        }

        await stopAudioSourceOnce(flush: effectiveTerminalError == nil && !cancelled && recording)
        captureStopped = true
        captureState.setMode(.stopped)

        guard !cancelled else { return }

        if !recording {
            if effectiveTerminalError != nil {
                finalPassReport = DictationFinalPassReport(result: .failed, fallback: .liveText)
            }
            cancelTransportOnce()
            eventContinuation.finish()
            return
        }

        if request.keepAudio {
            let (chunks, totalBytes) = keptPCM.takeChunks()
            let assembled = await RemoteKeptPCM.assemble(chunks: chunks, totalBytes: totalBytes)
            guard !cancelled else { return }
            keptAudio = assembled
        }

        var transportFinal: DictationTransportFinal?
        if backendLost == nil, effectiveTerminalError == nil {
            let audioSeconds = Double(keptPCM.sampleCount) / Double(RemoteKeptPCM.sampleRate)
            let limit = finalLimit(audioSeconds)
            let deadline = clock.now.advanced(by: limit)
            let outcome = try? await RemoteClockWait.waitUntil(deadline, on: clock) { @MainActor [weak self] in
                await self?.finishOverTransport() ?? .lost
            }
            if cancelled { return }
            switch outcome {
            case .finished(let final):
                transportFinal = final
            case .lost:
                break
            case nil:
                // Stop timed out before the transport answered.
                finalPassReport.result = .timedOut
                loseBackend(RemoteDictationError.stopTimedOut)
            }
        }

        guard !cancelled else { return }

        if let error = effectiveTerminalError {
            failSession(error)
            finalPassReport = DictationFinalPassReport(result: .failed, fallback: .liveText)
            return
        }

        if let final = transportFinal {
            emitTransportFinal(final)
            eventContinuation.finish()
            return
        }

        if backendLost != nil {
            if finalPassReport.result == .finished {
                finalPassReport.result = .failed
            }
            await finishFromKeptPCM()
            return
        }

        eventContinuation.finish()
    }

    private func finishOverTransport() async -> StopTransportOutcome {
        // When Stop arrives before readiness, readinessTask closes audioContinuation
        // right after enqueuing `.ready` so buffered PCM flushes before transport.stop().
        if readinessResolved || readinessTask == nil || effectiveTerminalError != nil || backendLost != nil {
            audioContinuation?.finish()
        }
        await audioDrainTask?.value
        audioDrainTask = nil

        guard !cancelled, !Task.isCancelled, effectiveTerminalError == nil, backendLost == nil, let transport else {
            return .lost
        }
        if updatesStreamEnded {
            loseBackend(RemoteDictationError.transportClosed)
            return .lost
        }

        stoppingTransport = true
        do {
            let final = try await transport.stop()
            // Drain every trailing event buffered on `updates` (such as a stop-time
            // pause-pass revision or late live update needed for empty-final preservation)
            // before emitting the final transcript and closing `events`.
            if let listenTask = updatesListenTask {
                await withTaskCancellationHandler {
                    await listenTask.value
                } onCancel: {
                    listenTask.cancel()
                }
                if updatesListenTask == listenTask {
                    updatesListenTask = nil
                }
            }
            guard !cancelled, !Task.isCancelled, effectiveTerminalError == nil, backendLost == nil else {
                return .lost
            }
            return .finished(final)
        } catch {
            if cancelled || Task.isCancelled {
                return .lost
            }
            loseBackend(error)
            return .lost
        }
    }

    private func emitTransportFinal(_ final: DictationTransportFinal) {
        let trimmedFinal = final.text.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedLive = lastLiveText.trimmingCharacters(in: .whitespacesAndNewlines)

        if !trimmedFinal.isEmpty {
            yieldTranscriptIfChanged(
                final.text,
                snap: true,
                committedText: final.committedText,
                activeText: final.activeText
            )
        } else if !trimmedLive.isEmpty {
            // Yuwp rule (`finalUpdatePreservingLiveText`): when stop returns empty text,
            // preserve the last non-blank live transcript instead of erasing the take.
            yieldTranscriptIfChanged(
                lastLiveText,
                snap: true,
                committedText: lastLiveText,
                activeText: ""
            )
            finalPassReport.fallback = .liveText
        }

        finalWords = final.words
        if final.incomplete {
            eventContinuation.yield(.transcriptIncomplete)
        }
    }

    private func finishFromKeptPCM() async {
        let kept: DictationKeptAudio
        if let existing = keptAudio {
            kept = existing
        } else {
            let (chunks, totalBytes) = keptPCM.takeChunks()
            kept = await RemoteKeptPCM.assemble(chunks: chunks, totalBytes: totalBytes)
            guard !cancelled else { return }
        }
        var text = ""
        if let fallback, !kept.pcm16.isEmpty {
            let limit = fallbackTimeLimit(kept.pcm16.count / 2)
            let deadline = clock.now.advanced(by: limit)
            let locale = request.locale
            do {
                text = try await RemoteClockWait.waitUntil(deadline, on: clock) {
                    try await fallback.transcribe(kept, locale: locale)
                } ?? ""
            } catch {
                text = ""
            }
        }
        guard !cancelled else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            eventContinuation.yield(.replaceFinalTranscript(
                trimmed,
                snap: true,
                committedText: trimmed,
                activeText: ""
            ))
            finalPassReport.fallback = .appleOffline
        } else {
            finalPassReport.fallback = .liveText
        }
        eventContinuation.finish()
    }

    private func cleanupAfterStop() {
        captureState.setMode(.stopped)
        readinessTask?.cancel()
        readinessTask = nil
        audioDrainTask?.cancel()
        audioDrainTask = nil
        updatesListenTask?.cancel()
        updatesListenTask = nil
        audioContinuation?.finish()
        audioContinuation = nil
        pendingAudioStream = nil
        keptPCM.removeAll()
        if effectiveTerminalError == nil {
            eventContinuation.finish()
        }
        stopTask = nil
    }

    private func cleanupAfterFailedStart(finishEventsWith error: Error?) async {
        stopped = true
        captureState.setMode(.stopped)
        readinessTask?.cancel()
        readinessTask = nil
        audioDrainTask?.cancel()
        audioDrainTask = nil
        updatesListenTask?.cancel()
        updatesListenTask = nil
        audioContinuation?.finish()
        audioContinuation = nil
        pendingAudioStream = nil
        cancelTransportOnce()
        await stopAudioSourceOnce(flush: false)
        keptPCM.removeAll()
        if let error {
            if terminalError == nil {
                terminalError = error
            }
            eventContinuation.finish(throwing: error)
        } else {
            eventContinuation.finish()
        }
    }

    private func stopAudioSourceOnce(flush: Bool) async {
        if let existing = audioSourceStopTask {
            await existing.value
            return
        }
        guard !audioSourceStopped, let source = audioSource else {
            audioSourceStopped = true
            return
        }
        audioSourceStopped = true
        let task = Task<Void, Never> { @MainActor in
            await source.stop(flush: flush)
        }
        audioSourceStopTask = task
        await task.value
        audioSourceStopTask = nil
    }

    // MARK: - Audio Capture

    private func ensureAudioSource() -> any DictationAudioSource {
        if let audioSource {
            return audioSource
        }
        let created = audioFactory()
        audioSource = created
        return created
    }

    private func startAudioCapture(
        audioContinuation: AsyncStream<RemoteAudioInput>.Continuation
    ) async throws -> DictationStartTimings {
        let source = ensureAudioSource()
        let sink = RemotePCMSink(
            audio: audioContinuation,
            events: eventContinuation,
            kept: keptPCM,
            captureState: captureState
        )
        let speechFormat = try DictationMicrophone.speechFormat()
        let makeFeed: @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed = { inputFormat in
            try DictationPCMFeed(from: inputFormat, to: speechFormat, sink: sink, level: .converted)
        }
        let captureFormat = DictationCaptureFormat(
            format: speechFormat,
            waitForPreferredRoute: true
        )
        return try await runCaptureAttempt {
            try await source.start(feeding: makeFeed, format: captureFormat)
        }
    }

    private func runCaptureAttempt<T: Sendable>(
        _ attempt: @escaping @MainActor () async throws -> T
    ) async throws -> T {
        let task = Task { @MainActor in try await attempt() }
        cancelCaptureAttempt = { task.cancel() }
        defer { cancelCaptureAttempt = nil }
        return try await withTaskCancellationHandler {
            try await task.value
        } onCancel: {
            task.cancel()
        }
    }

    // MARK: - Transport Readiness & Audio Drain

    private func startReadinessTask() {
        let transportFactory = self.transportFactory
        let clock = self.clock
        let readyDeadline = clock.now.advanced(by: readyTimeout)
        let vocabulary = request.vocabulary.phrases
        let language = Self.languageHint(for: request)

        readinessTask = Task { @MainActor [weak self] in
            do {
                guard let created = try await RemoteClockWait.waitUntil(
                    readyDeadline,
                    on: clock,
                    onDiscard: { $0.cancel() },
                    {
                        try await transportFactory()
                    }
                ) else {
                    self?.loseBackend(RemoteDictationError.readyTimedOut)
                    return
                }

                guard let self, !Task.isCancelled, !self.cancelled,
                      self.effectiveTerminalError == nil, self.backendLost == nil else {
                    created.cancel()
                    return
                }

                self.transport = created
                self.updatesStreamEnded = false
                self.startUpdatesListener(for: created)

                guard let infoBox = try await RemoteClockWait.waitUntil(readyDeadline, on: clock, {
                    ReadyInfoBox(info: try await created.start(vocabulary: vocabulary, language: language))
                }) else {
                    self.loseBackend(RemoteDictationError.readyTimedOut)
                    return
                }

                guard !Task.isCancelled, !self.cancelled,
                      self.effectiveTerminalError == nil, self.backendLost == nil else {
                    self.cancelTransportOnce()
                    return
                }

                if self.updatesStreamEnded {
                    self.loseBackend(RemoteDictationError.transportClosed)
                    return
                }

                self.readinessResolved = true
                if let audioContinuation = self.audioContinuation {
                    _ = Self.enqueueAudioInput(
                        .ready(created, infoBox.info),
                        into: audioContinuation,
                        events: self.eventContinuation,
                        captureState: self.captureState
                    )
                    if self.captureStopped {
                        audioContinuation.finish()
                    }
                }
            } catch is CancellationError {
                self?.audioContinuation?.finish()
            } catch {
                self?.loseBackend(error)
            }
        }
    }

    private func startAudioDrainTask() {
        guard let audioStream = pendingAudioStream else { return }
        pendingAudioStream = nil

        let preReadyLimit = preReadyBufferBytes

        audioDrainTask = Task { @MainActor [weak self] in
            var activeTransport: (any DictationTransport)?
            var preReadyChunks: [Data] = []
            var preReadyBytes = 0

            do {
                for await input in audioStream {
                    try Task.checkCancellation()
                    guard let self, !self.cancelled, self.effectiveTerminalError == nil, self.backendLost == nil else {
                        return
                    }
                    switch input {
                    case .ready(let transport, let info):
                        activeTransport = transport
                        if let info {
                            self.emitBackendResolvedIfChanged(backend: info.backend, model: info.model)
                        }
                        for chunk in preReadyChunks {
                            try Task.checkCancellation()
                            try await transport.sendAudio(chunk)
                        }
                        preReadyChunks.removeAll(keepingCapacity: false)
                        preReadyBytes = 0

                    case .pcm(let chunk):
                        if let activeTransport {
                            try await activeTransport.sendAudio(chunk)
                        } else {
                            guard chunk.count <= preReadyLimit - preReadyBytes else {
                                self.failSession(DictationCaptureError.captureBufferOverflow)
                                return
                            }
                            preReadyChunks.append(chunk)
                            preReadyBytes += chunk.count
                        }
                    }
                }
            } catch is CancellationError {
                return
            } catch {
                self?.loseBackend(error)
            }
        }
    }

    // MARK: - Transport Updates

    private func startUpdatesListener(for transport: any DictationTransport) {
        let updates = transport.updates
        updatesListenTask = Task { @MainActor [weak self] in
            for await event in updates {
                guard !Task.isCancelled, let self, !self.cancelled,
                      self.effectiveTerminalError == nil, self.backendLost == nil else {
                    return
                }

                switch event {
                case .partialTranscript(let text):
                    self.recordLiveEvent(event)
                    self.lastTranscriptUpdate = nil
                    self.eventContinuation.yield(.partialTranscript(text))

                case .appendFinalTranscript(let delta):
                    self.recordLiveEvent(event)
                    self.lastTranscriptUpdate = nil
                    self.eventContinuation.yield(.appendFinalTranscript(delta))

                case .replaceFinalTranscript(let text, let snap, let committedText, let activeText):
                    self.recordLiveEvent(event)
                    self.yieldTranscriptIfChanged(
                        text,
                        snap: snap,
                        committedText: committedText,
                        activeText: activeText
                    )

                case .pausePass(let revision):
                    self.eventContinuation.yield(.pausePass(revision))

                case .backendResolved(let backend, let model):
                    self.emitBackendResolvedIfChanged(backend: backend, model: model)

                case .transcriptIncomplete:
                    self.eventContinuation.yield(.transcriptIncomplete)

                case .captureLimitReached:
                    self.eventContinuation.yield(.captureLimitReached)

                case .engineLost(let error):
                    self.loseBackend(error)
                    return
                }
            }

            guard !Task.isCancelled, let self, !self.cancelled,
                  self.effectiveTerminalError == nil, self.backendLost == nil else {
                return
            }

            self.updatesStreamEnded = true

            // Before readiness resolves, readinessTask owns any transport startup error
            // (transports like ASRStreamHTTPTransport close `updates` before throwing from start()).
            // If start() succeeds after `updates` already closed, readinessTask observes
            // `updatesStreamEnded` and reports `.transportClosed`.
            // During normal stop, transport.stop() finishes `updates` before returning its final.
            guard self.readinessResolved, !self.stoppingTransport, !self.stopped else {
                return
            }

            self.loseBackend(RemoteDictationError.transportClosed)
        }
    }

    private func recordLiveEvent(_ event: DictationEvent) {
        _ = liveTextTracker.apply(event, at: clock.now)
        if !liveTextTracker.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            lastLiveText = liveTextTracker.text
        }
    }

    private func yieldTranscriptIfChanged(
        _ text: String,
        snap: Bool,
        committedText: String?,
        activeText: String?
    ) {
        guard !text.isEmpty else { return }
        let update = TranscriptUpdate(
            text: text,
            snap: snap,
            committedText: committedText,
            activeText: activeText
        )
        guard lastTranscriptUpdate != update else { return }
        lastTranscriptUpdate = update
        eventContinuation.yield(.replaceFinalTranscript(
            text,
            snap: snap,
            committedText: committedText,
            activeText: activeText
        ))
    }

    private func emitBackendResolvedIfChanged(backend: String, model: String) {
        let resolved = ResolvedBackend(backend: backend, model: model)
        guard lastResolvedBackend != resolved else { return }
        lastResolvedBackend = resolved
        eventContinuation.yield(.backendResolved(backend: backend, model: model))
    }

    // MARK: - Error & Loss Transitions

    /// Transport or connection failure. Before capture starts this fails `start()`;
    /// once recording is active, the take keeps recording into `keptPCM`, reports
    /// `.engineLost`, and `stop()` finishes via the offline fallback.
    private func loseBackend(_ error: Error) {
        guard !cancelled else { return }
        guard recording, effectiveTerminalError == nil else {
            failSession(error)
            return
        }
        guard backendLost == nil else { return }
        backendLost = error

        captureState.setMode(.backendLost)
        audioContinuation?.finish()
        readinessTask?.cancel()
        readinessTask = nil
        audioDrainTask?.cancel()
        audioDrainTask = nil
        updatesListenTask?.cancel()
        updatesListenTask = nil
        cancelTransportOnce()

        // If stop() is already running, stop() itself transitions directly to the fallback.
        guard !stopped else { return }
        eventContinuation.yield(.engineLost(error))
    }

    private func failSession(_ error: Error) {
        guard !cancelled, terminalError == nil else { return }
        terminalError = error
        captureState.setMode(.stopped)
        cancelCaptureAttempt?()
        eventContinuation.finish(throwing: error)
        audioContinuation?.finish()
        readinessTask?.cancel()
        readinessTask = nil
        audioDrainTask?.cancel()
        audioDrainTask = nil
        updatesListenTask?.cancel()
        updatesListenTask = nil
        cancelTransportOnce()
    }

    private func cancelTransportOnce() {
        guard !transportCancelled, let transport else { return }
        transportCancelled = true
        transport.cancel()
    }

    // MARK: - Helpers

    private static func languageHint(for request: DictationTakeRequest) -> String? {
        if let code = request.locale.language.languageCode?.identifier, !code.isEmpty {
            return code
        }
        if let preferred = request.preferredLanguages.first?.languageCode?.identifier, !preferred.isEmpty {
            return preferred
        }
        return nil
    }

    private static func elapsedMs(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Int {
        let elapsed = start.duration(to: end).components
        return max(0, Int(elapsed.seconds) * 1_000 + Int(elapsed.attoseconds / 1_000_000_000_000_000))
    }

    nonisolated fileprivate static func enqueueAudioInput(
        _ input: RemoteAudioInput,
        into continuation: AsyncStream<RemoteAudioInput>.Continuation,
        events: AsyncThrowingStream<DictationEvent, Error>.Continuation,
        captureState: RemoteCaptureState? = nil
    ) -> Bool {
        switch continuation.yield(input) {
        case .enqueued:
            return true
        case .dropped:
            captureState?.recordCaptureError(DictationCaptureError.captureBufferOverflow)
            events.finish(throwing: DictationCaptureError.captureBufferOverflow)
            continuation.finish()
            return false
        case .terminated:
            return false
        @unknown default:
            captureState?.recordCaptureError(DictationCaptureError.captureBufferOverflow)
            events.finish(throwing: DictationCaptureError.captureBufferOverflow)
            continuation.finish()
            return false
        }
    }

    /// Converts a Float32 mono buffer to signed 16-bit little-endian PCM bytes.
    nonisolated static func convertToInt16PCM(buffer: AVAudioPCMBuffer) -> Data {
        guard let floatData = buffer.floatChannelData?[0] else { return Data() }
        let frameLength = Int(buffer.frameLength)
        guard frameLength > 0 else { return Data() }

        var data = Data(count: frameLength * 2)
        data.withUnsafeMutableBytes { rawBuffer in
            guard let int16Ptr = rawBuffer.bindMemory(to: Int16.self).baseAddress else { return }
            for i in 0 ..< frameLength {
                let sample = max(-1.0, min(1.0, floatData[i]))
                int16Ptr[i] = Int16(sample * Float(Int16.max)).littleEndian
            }
        }
        return data
    }
}

// MARK: - PCM Sink & Kept Audio

/// Lock-protected capture state shared between `@MainActor` (`RemoteDictationSession`)
/// and the audio consumer thread (`RemotePCMSink`).
final class RemoteCaptureState: @unchecked Sendable {
    enum Mode {
        case streaming
        case backendLost
        case stopped
    }

    private let lock = NSLock()
    private var mode: Mode = .streaming
    private var captureError: Error?

    var currentMode: Mode {
        lock.withLock { mode }
    }

    var error: Error? {
        lock.withLock { captureError }
    }

    func setMode(_ newMode: Mode) {
        lock.withLock {
            if mode == .stopped { return }
            mode = newMode
        }
    }

    func recordCaptureError(_ error: Error) {
        lock.withLock {
            if captureError == nil {
                captureError = error
            }
            mode = .stopped
        }
    }
}

/// Frames converted 16 kHz Float32 buffers as s16le Int16 PCM chunks on the session's
/// bounded queue, while also appending to `keptPCM` for offline fallback / archival.
final class RemotePCMSink: DictationPCMSink {
    private let audio: AsyncStream<RemoteAudioInput>.Continuation
    private let events: AsyncThrowingStream<DictationEvent, Error>.Continuation
    private let kept: RemoteKeptPCM
    private let captureState: RemoteCaptureState

    init(
        audio: AsyncStream<RemoteAudioInput>.Continuation,
        events: AsyncThrowingStream<DictationEvent, Error>.Continuation,
        kept: RemoteKeptPCM,
        captureState: RemoteCaptureState
    ) {
        self.audio = audio
        self.events = events
        self.kept = kept
        self.captureState = captureState
    }

    func receive(_ buffer: AVAudioPCMBuffer) throws -> Bool {
        let mode = captureState.currentMode
        guard mode != .stopped else { return false }
        let pcmData = RemoteDictationSession.convertToInt16PCM(buffer: buffer)
        guard !pcmData.isEmpty else {
            throw DictationCaptureError.audioConverterFailed("Microphone PCM data unavailable")
        }
        kept.append(pcmData)
        switch mode {
        case .streaming:
            if RemoteDictationSession.enqueueAudioInput(
                .pcm(pcmData),
                into: audio,
                events: events,
                captureState: captureState
            ) {
                return true
            }
            // If loseBackend finished `audio` right after we read `.streaming`, keep
            // returning true so levels, rebuildCapture(), and tail flush stay active.
            return captureState.currentMode == .backendLost
        case .backendLost:
            return true
        case .stopped:
            return false
        }
    }

    func conversionFailed(_ error: Error) {
        captureState.recordCaptureError(error)
        events.finish(throwing: error)
        audio.finish()
    }

    func flushFailed(_: Error) {
        // A failed resampler tail flush is non-fatal: stop() still finalizes the audio already sent.
    }
}

/// Thread-safe accumulator for the take's 16 kHz mono s16le PCM.
/// Bounded to 30 minutes (~57.6 MB) and stored in 1-second chunks so the capture thread
/// avoids copying earlier audio.
final class RemoteKeptPCM: @unchecked Sendable {
    static let sampleRate = 16_000
    static let maxByteCount = 16_000 * 60 * 30 * 2
    static let chunkByteCount = 16_000 * 2

    private let retainBytes: Bool
    private let lock = NSLock()
    private var chunks: [Data] = []
    private var storedBytes = 0
    private var totalSamples = 0

    init(retainBytes: Bool) {
        self.retainBytes = retainBytes
    }

    var sampleCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return totalSamples
    }

    var retainedByteCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return storedBytes
    }

    func append(_ pcm: Data) {
        guard !pcm.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        totalSamples += pcm.count / 2
        guard retainBytes else { return }
        let remainingBudget = max(0, Self.maxByteCount - storedBytes)
        guard remainingBudget > 0 else { return }
        var slice = pcm.prefix(remainingBudget)
        storedBytes += slice.count
        while !slice.isEmpty {
            if chunks.isEmpty || chunks[chunks.count - 1].count >= Self.chunkByteCount {
                var next = Data()
                next.reserveCapacity(Self.chunkByteCount)
                chunks.append(next)
            }
            let last = chunks.count - 1
            let room = Self.chunkByteCount - chunks[last].count
            let take = min(room, slice.count)
            chunks[last].append(contentsOf: slice.prefix(take))
            slice = slice.dropFirst(take)
        }
    }

    /// Drains retained chunks once so callers assemble contiguous PCM at most once and
    /// release the chunk list before running offline fallback.
    func takeChunks() -> (chunks: [Data], totalBytes: Int) {
        lock.lock()
        let taken = chunks
        let bytes = storedBytes
        chunks.removeAll(keepingCapacity: false)
        storedBytes = 0
        lock.unlock()
        return (taken, bytes)
    }

    /// Assembles drained chunks into contiguous PCM off the caller's actor.
    nonisolated static func assemble(chunks: [Data], totalBytes: Int) async -> DictationKeptAudio {
        guard totalBytes > 0 else {
            return DictationKeptAudio(pcm16: Data(), sampleRate: sampleRate)
        }
        return await Task.detached(priority: .userInitiated) {
            var combined = Data()
            combined.reserveCapacity(totalBytes)
            for chunk in chunks {
                combined.append(chunk)
            }
            return DictationKeptAudio(pcm16: combined, sampleRate: sampleRate)
        }.value
    }

    func removeAll() {
        lock.lock()
        chunks.removeAll(keepingCapacity: false)
        storedBytes = 0
        totalSamples = 0
        lock.unlock()
    }
}

// MARK: - Clock-Bounded Wait

/// Bounded wait using an injected `DictationClock` so timeouts are deterministic under
/// `ManualDictationClock` and wall-timed under `SystemDictationClock`.
enum RemoteClockWait {
    nonisolated static func waitUntil<T: Sendable>(
        _ deadline: ContinuousClock.Instant,
        on clock: any DictationClock,
        onDiscard: (@Sendable (T) -> Void)? = nil,
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T? {
        try Task.checkCancellation()
        if clock.now >= deadline {
            return nil
        }

        let race = ClockDeadlineRace<T>(onDiscard: onDiscard)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let work = Task.detached {
                    do {
                        race.finish(.success(try await operation()))
                    } catch {
                        race.finish(.failure(error))
                    }
                }
                let timer = Task.detached {
                    do {
                        try await clock.sleep(until: deadline)
                    } catch {
                        return
                    }
                    race.expire()
                }
                race.arm(continuation, operation: work, timer: timer)
            }
        } onCancel: {
            race.cancel()
        }
    }
}

final class ClockDeadlineRace<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<T?, Error>?
    private var operation: Task<Void, Never>?
    private var timer: Task<Void, Never>?
    private var result: Result<T?, Error>?
    private var operationCancelled = false
    private var cancelled = false
    private var onDiscard: (@Sendable (T) -> Void)?

    init(onDiscard: (@Sendable (T) -> Void)? = nil) {
        self.onDiscard = onDiscard
    }

    func arm(
        _ continuation: CheckedContinuation<T?, Error>,
        operation: Task<Void, Never>,
        timer: Task<Void, Never>
    ) {
        let (early, shouldCancelOperation): (Result<T?, Error>?, Bool) = {
            lock.lock()
            defer { lock.unlock() }
            if let existing = self.result {
                return (existing, self.operationCancelled || self.cancelled)
            }
            if self.cancelled {
                let failure: Result<T?, Error> = .failure(CancellationError())
                self.result = failure
                return (failure, true)
            }
            self.operation = operation
            self.timer = timer
            self.continuation = continuation
            return (nil, false)
        }()

        if shouldCancelOperation {
            operation.cancel()
        }
        if let early {
            timer.cancel()
            continuation.resume(with: early)
        }
    }

    func finish(_ outcome: Result<T, Error>) {
        let (cont, timerTask, discarded): (
            CheckedContinuation<T?, Error>?,
            Task<Void, Never>?,
            (T, @Sendable (T) -> Void)?
        ) = {
            lock.lock()
            defer { lock.unlock() }
            if self.result != nil {
                let discard = self.onDiscard
                self.onDiscard = nil
                if case .success(let value) = outcome, let discard {
                    return (nil, nil, (value, discard))
                }
                return (nil, nil, nil)
            }
            self.result = outcome.map(Optional.some)
            self.onDiscard = nil
            let c = self.continuation
            self.continuation = nil
            let t = self.timer
            self.timer = nil
            self.operation = nil
            return (c, t, nil)
        }()
        timerTask?.cancel()
        if let (value, discard) = discarded {
            discard(value)
        }
        cont?.resume(with: outcome.map(Optional.some))
    }

    func expire() {
        let (cont, opTask): (CheckedContinuation<T?, Error>?, Task<Void, Never>?) = {
            lock.lock()
            defer { lock.unlock() }
            guard self.result == nil else { return (nil, nil) }
            self.operationCancelled = true
            self.result = .success(nil)
            let c = self.continuation
            self.continuation = nil
            let op = self.operation
            self.operation = nil
            self.timer = nil
            return (c, op)
        }()
        opTask?.cancel()
        cont?.resume(with: .success(nil))
    }

    func cancel() {
        let (cont, opTask, timerTask): (
            CheckedContinuation<T?, Error>?,
            Task<Void, Never>?,
            Task<Void, Never>?
        ) = {
            lock.lock()
            defer { lock.unlock() }
            self.cancelled = true
            self.operationCancelled = true
            let op = self.operation
            let t = self.timer
            self.operation = nil
            self.timer = nil
            guard self.result == nil else { return (nil, op, t) }
            self.result = .failure(CancellationError())
            let c = self.continuation
            self.continuation = nil
            return (c, op, t)
        }()
        opTask?.cancel()
        timerTask?.cancel()
        cont?.resume(throwing: CancellationError())
    }
}
