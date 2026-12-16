@preconcurrency import AVFoundation
import Accelerate
// `UnsafeMutableAudioBufferListPointer`: AVFoundation re-exports it on iOS but not to Mac Catalyst.
import CoreAudio
import DictationCore
import Foundation
import os

/// One take's microphone source, shared by every dictation engine.
///
/// It starts the microphone and returns once real audio arrived: a headset that lands under
/// the first start gets one free restart, any other failure one retry, then the caller's
/// built-in fallback takes over. It bridges each attempt's levels into one stream and the
/// first-audio latch, and stops with or without the resampler tail, never waiting on a dead
/// engine longer than `engineStopLimit`. Interruptions and mid-take route changes stay with
/// the app's `DictationAudioSession` and voice manager.
@MainActor
public final class DictationMicrophone: DictationAudioSource {
    /// How long Stop waits for the engine to stop and its tail to flush.
    nonisolated public static let defaultEngineStopLimit: Duration = .seconds(2)

    /// Levels of every attempt, merged. Stays open across a rebuild; `stop` ends it.
    public let levels: AsyncStream<DictationLevelFrame>
    /// Port types and formats of the running engine, read once its first audio arrived.
    public private(set) var metadata: [String: String] = [:]
    public var isRunning: Bool { engine?.isRunning == true }
    /// The app's ready haptic is on and this capture records through the phone's own mic,
    /// which picks up the Taptic Engine; a headset mic does not.
    public var hearsReadyHaptic: Bool { engine?.hearsReadyHaptic == true }

    private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation
    private let session: (any DictationAudioSession)?
    private let engineStopLimit: Duration
    private let hearsReadyHapticForEngine: @Sendable () -> Bool
    private let hooks: DictationAudioHooks
    private var routeInfo: DictationRouteInfo?
    private var makeFeed: (@MainActor (AVAudioFormat) throws -> any DictationCaptureFeed)?
    private var captureFormat: DictationCaptureFormat?
    private var engine: (any DictationCaptureEngine)?
    private var levelTask: Task<Void, Never>?
    private var hasAudio = false
    /// A start's wait between first-audio checks; the first audio ends it at once.
    private var audioWaiter: CheckedContinuation<Void, Never>?
    private var cancelled = false
    private var levelsFinished = false

    public init(
        session: any DictationAudioSession,
        engineStopLimit: Duration = DictationMicrophone.defaultEngineStopLimit,
        hearsReadyHaptic: @escaping @Sendable () -> Bool = { false },
        hooks: DictationAudioHooks = DictationAudioHooks()
    ) {
        (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
        self.session = session
        self.engineStopLimit = engineStopLimit
        self.hearsReadyHapticForEngine = hearsReadyHaptic
        self.hooks = hooks
    }

    /// Seam for isolated route/retry tests without a platform audio session.
    init(
        hfpRoute: @escaping @MainActor @Sendable () -> DictationPreferredRoute = { .notPreferred },
        routeChangedSinceWaitBegan: @escaping @MainActor @Sendable () -> Bool = { false },
        engineStopLimit: Duration = DictationMicrophone.defaultEngineStopLimit,
        hooks: DictationAudioHooks = DictationAudioHooks()
    ) {
        (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
        session = nil
        self.engineStopLimit = engineStopLimit
        hearsReadyHapticForEngine = { false }
        self.hooks = hooks
        routeInfo = DictationRouteInfo(
            preferredRoute: hfpRoute,
            routeChangedSinceWaitBegan: routeChangedSinceWaitBegan
        )
    }

    // MARK: - DictationAudioSource

    public func start(
        feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
        format: DictationCaptureFormat
    ) async throws -> DictationStartTimings {
        self.makeFeed = makeFeed
        self.captureFormat = format
        if let session {
            routeInfo = try await session.prepareForCapture(format)
        }
        let timings = try await start(
            waitForPreferredRoute: format.waitForPreferredRoute,
            isCancelled: { [weak self] in self?.cancelled ?? true },
            makeEngine: { [weak self] in
                guard let self else { throw DictationCaptureError.audioCaptureUnavailable }
                return try self.makeLiveEngine()
            }
        )
        metadata = engine?.metadata ?? [:]
        return timings
    }

    public func rebuild() async throws {
        guard !cancelled, makeFeed != nil, var format = captureFormat else {
            throw DictationCaptureError.audioCaptureUnavailable
        }
        await stopCurrentEngine(flush: true)
        format.waitForPreferredRoute = false
        if let session {
            routeInfo = try await session.prepareForCapture(format)
        }
        _ = try await start(
            waitForPreferredRoute: false,
            isCancelled: { [weak self] in self?.cancelled ?? true },
            makeEngine: { [weak self] in
                guard let self else { throw DictationCaptureError.audioCaptureUnavailable }
                return try self.makeLiveEngine()
            }
        )
        metadata = engine?.metadata ?? [:]
    }

    /// Stops the engine (bounded by `engineStopLimit`) and ends `levels`. Called once the
    /// take has stopped or been cancelled.
    public func stop(flush: Bool) async {
        cancelled = true
        await stopCurrentEngine(flush: flush)
        session?.captureEnded()
        finishLevels()
    }

    private func makeLiveEngine() throws -> any DictationCaptureEngine {
        guard let makeFeed else { throw DictationCaptureError.audioCaptureUnavailable }
        let session = session
        return try LiveMicrophoneCapture.start(
            makeFeed: makeFeed,
            configure: { engine in try session?.configure(engine) },
            captureMetadata: { engine in
                session?.captureMetadata(engine) ?? Self.engineMetadata(engine: engine)
            },
            hearsReadyHaptic: hearsReadyHapticForEngine,
            hooks: hooks
        )
    }

    // MARK: - Start and retry

    /// `waitForPreferredRoute` marks the take's first start (see `startWithFirstAudio`); a
    /// rebuild passes false. `abandonAttempt` runs after a failed attempt released its engine.
    @discardableResult
    func start(
        waitForPreferredRoute: Bool,
        isCancelled: () -> Bool,
        makeEngine: () throws -> any DictationCaptureEngine,
        abandonAttempt: () -> Void = {},
        sleep: ((Duration) async throws -> Void)? = nil
    ) async throws -> DictationStartTimings {
        let route: () -> DictationPreferredRoute = { [weak self] in
            guard let info = self?.routeInfo else { return .notPreferred }
            return Self.settlingRoute(
                info.preferredRoute(),
                routeChangedSinceWaitBegan: info.routeChangedSinceWaitBegan()
            )
        }
        let routeMetadata: () -> [String: String] = { [weak self] in
            self?.session?.routeMetadata() ?? [:]
        }
        let timings = try await Self.startWithFirstAudio(
            start: {
                hasAudio = false
                let started = try makeEngine()
                engine = started
                bridgeLevels(of: started)
            },
            hasAudio: { hasAudio },
            isRunning: { isRunning },
            stop: {
                release()
                abandonAttempt()
            },
            isCancelled: isCancelled,
            waitForPreferredRoute: waitForPreferredRoute,
            hfpRoute: route,
            routeMetadata: routeMetadata,
            sleep: sleep ?? { [weak self] in
                guard let self else { return }
                try await self.waitForAudio(upTo: $0)
            },
            log: hooks.log
        )
        metadata = engine?.metadata ?? [:]
        log(.info, "Dictation audio engine started", metadata: metadata)
        return timings
    }

    /// Removes the tap and stops the engine; `flush` first drains the resampler tail into the
    /// consumer. `levels` stays open for a rebuild. The engine stops off the main actor and
    /// Stop waits for it at most `engineStopLimit`: a dead engine or converter is left behind,
    /// and the consumer keeps what it already has.
    private func stopCurrentEngine(flush: Bool) async {
        levelTask?.cancel()
        levelTask = nil
        guard let engine else { return }
        self.engine = nil
        nonisolated(unsafe) let stopping = engine
        let stopped = await Self.finishes(within: engineStopLimit) { stopping.stop(flush: flush) }
        if !stopped {
            log(.error, "Microphone did not stop in time; finishing without it", metadata: [
                "flush": String(flush),
                "limit_ms": String(engineStopLimit.components.seconds * 1_000),
            ])
        }
    }

    /// Stops a failed start attempt at once: it delivered no audio, so there is no tail.
    private func release() {
        levelTask?.cancel()
        levelTask = nil
        engine?.stop(flush: false)
        engine = nil
    }

    /// Stops only the engine, leaving `levels` open for a rebuild (the old stop seam).
    func stopEngineOnly(flush: Bool) async {
        await stopCurrentEngine(flush: flush)
    }

    /// Releases the engine without a tail and ends `levels`.
    func finish() {
        release()
        finishLevels()
    }

    private func finishLevels() {
        guard !levelsFinished else { return }
        levelsFinished = true
        levelContinuation.finish()
    }

    /// Sleeps up to `limit`, or until the first audio arrives: the haptic that follows
    /// should not wait out a poll interval. With no engine (a retry's backoff) nothing ends it early.
    private func waitForAudio(upTo limit: Duration) async throws {
        guard !hasAudio else { return }
        // A cancelled timer wakes nothing: a late wake would cut short a later wait.
        let timer = Task { [weak self] in
            guard (try? await Task.sleep(for: limit)) != nil else { return }
            self?.wakeAudioWaiter()
        }
        await withTaskCancellationHandler {
            await withCheckedContinuation { audioWaiter = $0 }
        } onCancel: {
            timer.cancel()
            // Runs after the waiter is stored: this hop waits for the MainActor job storing it.
            Task { @MainActor [weak self] in self?.wakeAudioWaiter() }
        }
        timer.cancel()
        try Task.checkCancellation()
    }

    private func wakeAudioWaiter() {
        audioWaiter?.resume()
        audioWaiter = nil
    }

    private func bridgeLevels(of started: any DictationCaptureEngine) {
        levelTask?.cancel()
        let levels = started.audioLevels
        levelTask = Task { [weak self] in
            for await level in levels {
                guard !Task.isCancelled, let self else { return }
                hasAudio = true
                wakeAudioWaiter()
                levelContinuation.yield(level)
            }
            // A failed attempt can end its levels before the retry; only `stop`/`finish` ends ours.
        }
    }

    private func log(_ level: DictationAudioLogLevel, _ message: String, metadata: [String: String] = [:]) {
        hooks.log?(level, message, metadata)
    }
}

// MARK: - First audio, headset settle and retry

extension DictationMicrophone {
    /// Longest wait between checks of the engine and route while first audio is awaited; the
    /// first audio itself ends the wait at once (`waitForAudio`).
    nonisolated public static let firstAudioPollInterval: Duration = .milliseconds(10)
    nonisolated public static let firstAudioPollAttempts = 100

    /// A route change that lands while the headset is still pending and does not
    /// bring it in (device logs: a built-in route change within ~230 ms, HFP never
    /// arrives) means the headset is not coming.
    /// See `startWithFirstAudio(waitForPreferredRoute:)`.
    nonisolated public static func settlingRoute(
        _ route: DictationPreferredRoute,
        routeChangedSinceWaitBegan: Bool
    ) -> DictationPreferredRoute {
        route == .pending && routeChangedSinceWaitBegan ? .notPreferred : route
    }

    /// `waitForPreferredRoute` marks the take's first start, which may have to let a
    /// pending headset arrive. It does not hold the engine back: iOS switches AirPods
    /// to HFP only once capture runs. Device logs: a 1.9-2.2 s pre-start wait never
    /// saw HFP arrive (0 of 9 takes); HFP then landed 0.9-1.1 s after the engine
    /// started, as it did 0.5-1.7 s after an immediate start (29 takes). The attempt
    /// that switch ends is restarted on the headset without spending the single
    /// retry; its time counts as `routeSettleMs`. Mid-take rebuilds pass false.
    @discardableResult
    static func startWithFirstAudio(
        start: () throws -> Void,
        hasAudio: () -> Bool,
        isRunning: () -> Bool,
        stop: () -> Void,
        isCancelled: () -> Bool,
        waitForPreferredRoute: Bool = false,
        hfpRoute: () -> DictationPreferredRoute = { .notPreferred },
        routeMetadata: () -> [String: String] = { [:] },
        sleep: (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        now: () -> ContinuousClock.Instant = { .now },
        log: (@Sendable (DictationAudioLogLevel, String, [String: String]) -> Void)? = nil
    ) async throws -> DictationStartTimings {
        let totalStart = now()
        var routeSettled = totalStart
        var routeSettleMs = 0
        var mayAwaitHeadset = waitForPreferredRoute

        // Preserve attempt 0's engine start duration when attempt 0 succeeded in
        // starting the engine but failed waiting for first audio, so attempt 1
        // does not overwrite attempt 0's timing or fold retry wait into engineStartMs.
        var firstAttemptEngineStartMs: Int?

        // A hardware format change can stop AVAudioEngine during start(),
        // without start() throwing. Require a running engine AND real tap audio.
        // Rebuild once, outside any configuration-change notification callback
        // (Apple warns against teardown in that callback).
        var attempt = 0
        while attempt < 2 {
            try Task.checkCancellation()
            guard !isCancelled() else { throw CancellationError() }
            // Only an attempt that began on the headset can lose it; one that
            // began elsewhere keeps the engine-state and timeout checks alone.
            let attemptRoute = hfpRoute()
            let startedOnHeadset = attemptRoute == .active
            let awaitsHeadset = mayAwaitHeadset && attemptRoute == .pending
            let attemptStart = now()
            do {
                try start()
                let engineStarted = now()
                let thisEngineStartMs = max(0, elapsedMs(attemptStart, until: engineStarted))
                if attempt == 0 {
                    firstAttemptEngineStartMs = thisEngineStartMs
                }

                func finishTimings() -> DictationStartTimings {
                    let done = now()
                    let engineStartMs: Int
                    let retryMs: Int
                    if attempt == 0 {
                        engineStartMs = thisEngineStartMs
                        retryMs = 0
                    } else if let firstStart = firstAttemptEngineStartMs {
                        engineStartMs = firstStart
                        retryMs = max(0, elapsedMs(routeSettled, until: engineStarted) - firstStart)
                    } else {
                        engineStartMs = thisEngineStartMs
                        retryMs = max(0, elapsedMs(routeSettled, until: attemptStart))
                    }
                    let totalMs = max(
                        routeSettleMs + retryMs + engineStartMs,
                        elapsedMs(totalStart, until: done)
                    )
                    let firstAudioWaitMs = max(0, totalMs - routeSettleMs - retryMs - engineStartMs)
                    return DictationStartTimings(
                        analyzerStartMs: 0,
                        audioStartMs: totalMs,
                        routeSettleMs: routeSettleMs,
                        retryMs: retryMs,
                        engineStartMs: engineStartMs,
                        firstAudioWaitMs: firstAudioWaitMs
                    )
                }

                // engine.start() blocks MainActor; the RT tap can queue first
                // PCM before the level latch runs. Yield so already-delivered
                // audio can complete without a poll bucket.
                if hasAudio() { return finishTimings() }
                await Task.yield()
                for _ in 0..<Self.firstAudioPollAttempts {
                    try Task.checkCancellation()
                    guard !isCancelled() else { throw CancellationError() }
                    guard isRunning() else { break }
                    if hasAudio() { return finishTimings() }
                    // Route left the headset: no audio will arrive, so end the
                    // attempt now instead of polling out the full window.
                    if startedOnHeadset, hfpRoute() != .active {
                        var metadata = routeMetadata()
                        metadata["cause"] = "route_left_headset"
                        log?(.warning, "Ending capture attempt: route left the headset", metadata)
                        break
                    }
                    try await sleep(Self.firstAudioPollInterval)
                }
                throw DictationCaptureError.audioCaptureUnavailable
            } catch {
                let wasRunning = isRunning()
                stop()
                if error is CancellationError || isCancelled() { throw CancellationError() }
                // The retry is spent unless the pending headset has already arrived.
                guard attempt == 0 || (awaitsHeadset && hfpRoute() == .active) else { throw error }
                log?(.warning, "Rebuilding capture after missing first audio or engine start failure", [
                    "engine_running": String(wasRunning),
                    "error_domain": (error as NSError).domain,
                    "error_code": String((error as NSError).code),
                ])
                // The pending headset arrived and ended this attempt: that is the
                // route switch, not a capture failure, so the retry stays unspent and
                // capture restarts on it at once (device logs: HFP had landed ~50 ms
                // before the attempt ended; the 250 ms backoff only delayed the take).
                let headsetArrived = awaitsHeadset && hfpRoute() == .active
                if !headsetArrived { try await sleep(.milliseconds(250)) }
                if headsetArrived || (awaitsHeadset && hfpRoute() == .active) {
                    mayAwaitHeadset = false
                    routeSettled = now()
                    routeSettleMs = max(0, elapsedMs(totalStart, until: routeSettled))
                    firstAttemptEngineStartMs = nil
                    log?(.info, "Headset route arrived; restarting capture on it", routeMetadata())
                    continue
                }
                guard attempt == 0 else { throw error }
                attempt += 1
            }
        }
        throw DictationCaptureError.audioCaptureUnavailable
    }
}

// MARK: - Bounded waits

extension DictationMicrophone {
    /// Runs `operation` and waits for it at most `limit`. Nil when the limit passed first: the
    /// operation is cancelled and its result dropped, so a caller never waits on a dead
    /// engine, socket or converter (work that ignores cancellation, like a blocked call, is
    /// left behind). Cancelling the caller cancels the operation. Errors the operation throws
    /// in time are rethrown.
    nonisolated public static func waitAtMost<T: Sendable>(
        _ limit: Duration,
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T? {
        let race = DeadlineRace<T>()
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
                    guard (try? await Task.sleep(for: limit)) != nil else { return }
                    race.expire()
                }
                race.arm(continuation, operation: work, timer: timer)
            }
        } onCancel: {
            race.cancelOperation()
        }
    }

    /// False when `operation` did not finish within `limit`.
    nonisolated public static func finishes(
        within limit: Duration,
        _ operation: @escaping @Sendable () async -> Void
    ) async -> Bool {
        // `try?` flattens the optional result: nil for a timeout (no error can be thrown).
        (try? await waitAtMost(limit) { await operation() }) != nil
    }

}

private func elapsedMs(_ start: ContinuousClock.Instant, until end: ContinuousClock.Instant) -> Int {
    let elapsed = start.duration(to: end).components
    return max(0, Int(elapsed.seconds) * 1_000 + Int(elapsed.attoseconds / 1_000_000_000_000_000))
}

/// The first of an operation and its deadline to finish resumes the waiter; the other is
/// ignored. A deadline that wins, or a cancelled waiter, cancels the operation.
private final class DeadlineRace<T: Sendable>: Sendable {
    private struct State {
        var continuation: CheckedContinuation<T?, Error>?
        var operation: Task<Void, Never>?
        var timer: Task<Void, Never>?
        var result: Result<T?, Error>?
        var operationCancelled = false
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    func arm(
        _ continuation: CheckedContinuation<T?, Error>,
        operation: Task<Void, Never>,
        timer: Task<Void, Never>
    ) {
        let (early, cancelOperation): (Result<T?, Error>?, Bool) = state.withLock { state in
            state.operation = operation
            state.timer = timer
            guard let result = state.result else {
                state.continuation = continuation
                return (nil, state.operationCancelled)
            }
            return (result, state.operationCancelled)
        }
        if cancelOperation { operation.cancel() }
        if let early {
            timer.cancel()
            continuation.resume(with: early)
        }
    }

    func finish(_ result: Result<T?, Error>) {
        let (continuation, timer): (CheckedContinuation<T?, Error>?, Task<Void, Never>?) = state.withLock { state in
            guard state.result == nil else { return (nil, nil) }
            state.result = result
            defer { state.continuation = nil }
            return (state.continuation, state.timer)
        }
        timer?.cancel()
        continuation?.resume(with: result)
    }

    /// The deadline won: the waiter gets nil and the operation is cancelled.
    func expire() {
        finish(.success(nil))
        cancelOperation()
    }

    func cancelOperation() {
        let operation = state.withLock { state -> Task<Void, Never>? in
            state.operationCancelled = true
            return state.operation
        }
        operation?.cancel()
    }
}

// MARK: - Formats, queues and diagnostics

extension DictationMicrophone {
    /// 16 kHz mono Float32: what the server stream and Cohere consume.
    nonisolated public static func speechFormat() throws -> AVAudioFormat {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        ) else {
            throw VoiceInputError.invalidAudioFormat("Cannot create 16kHz mono format")
        }
        return format
    }

    nonisolated public static func validateInputFormat(_ format: AVAudioFormat) throws {
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw VoiceInputError.invalidAudioFormat("Microphone input format unavailable")
        }
    }

    nonisolated public static var captureOverflowError: VoiceInputError {
        .captureBufferOverflow
    }

    nonisolated public static func enqueueCaptureInput<Element: Sendable>(
        _ input: Element,
        into continuation: AsyncStream<Element>.Continuation,
        events: AsyncThrowingStream<DictationEvent, Error>.Continuation
    ) -> Bool {
        switch continuation.yield(input) {
        case .enqueued:
            return true
        case .dropped:
            // Lost speech cannot be repaired by rebuilding a microphone. Latch
            // the failure now; a consumer that resumes must not revive this take.
            // Publish the error before ending input; otherwise a results task
            // could win the race by finishing events successfully.
            events.finish(throwing: captureOverflowError)
            continuation.finish()
            return false
        case .terminated:
            return false
        @unknown default:
            events.finish(throwing: captureOverflowError)
            continuation.finish()
            return false
        }
    }

    nonisolated public static func failCaptureConversion<Element: Sendable>(
        _ error: Error,
        into continuation: AsyncStream<Element>.Continuation,
        events: AsyncThrowingStream<DictationEvent, Error>.Continuation
    ) {
        // Publish before closing input: server finalization must not win with a
        // successful but incomplete transcript. Closing input also prevents a later
        // healthy buffer from restoring this take's delivery heartbeat.
        events.finish(throwing: error)
        continuation.finish()
    }

    /// Port types only: never upload Bluetooth names or hardware identifiers.
    nonisolated public static func sessionRouteMetadata() -> [String: String] {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        return [
            "category": session.category.rawValue,
            "mode": session.mode.rawValue,
            "session_hz": String(session.sampleRate),
            "input_ports": session.currentRoute.inputs.map { $0.portType.rawValue }.joined(separator: ","),
            "output_ports": session.currentRoute.outputs.map { $0.portType.rawValue }.joined(separator: ","),
        ]
        #else
        return [:]
        #endif
    }

    /// Port types only, like `sessionRouteMetadata`.
    nonisolated public static func preferredInputMetadata() -> [String: String] {
        #if os(iOS)
        var metadata = sessionRouteMetadata()
        metadata["preferred_input_port"] = AVAudioSession.sharedInstance().preferredInput?.portType.rawValue ?? "none"
        return metadata
        #else
        return [:]
        #endif
    }

    nonisolated static func captureMetadata(engine: AVAudioEngine) -> [String: String] {
        let input = engine.inputNode.inputFormat(forBus: 0)
        // Do not access outputNode for diagnostics: it is created on demand
        // and can change this input-only graph. Read session output state instead.
        var metadata = [
            "input_hz": String(input.sampleRate),
            "input_channels": String(input.channelCount),
            "engine_running": String(engine.isRunning),
        ]
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        metadata["category"] = session.category.rawValue
        metadata["mode"] = session.mode.rawValue
        metadata["session_hz"] = String(session.sampleRate)
        metadata["session_output_channels"] = String(session.outputNumberOfChannels)
        metadata["input_ports"] = session.currentRoute.inputs.map { $0.portType.rawValue }.joined(separator: ",")
        metadata["output_ports"] = session.currentRoute.outputs.map { $0.portType.rawValue }.joined(separator: ",")
        #endif
        return metadata
    }
}

// MARK: - Test seams

extension DictationMicrophone {
    // periphery:ignore - installs a hardware-free engine so Stop's tail flush runs without a microphone
    public func _installEngineForTesting(_ engine: any DictationCaptureEngine) {
        self.engine = engine
    }

    // periphery:ignore - starts the coordinator with a hardware-free capture engine
    public func _startForTesting(
        waitForPreferredRoute: Bool = false,
        isCancelled: () -> Bool,
        makeEngine: () throws -> any DictationCaptureEngine,
        abandonAttempt: () -> Void = {},
        sleep: ((Duration) async throws -> Void)? = nil
    ) async throws -> DictationStartTimings {
        try await start(
            waitForPreferredRoute: waitForPreferredRoute,
            isCancelled: isCancelled,
            makeEngine: makeEngine,
            abandonAttempt: abandonAttempt,
            sleep: sleep
        )
    }
}

// MARK: - Running microphone

/// A running microphone: `LiveMicrophoneCapture` live, a fake in tests.
public protocol DictationCaptureEngine: AnyObject {
    /// One frame per tap buffer whose audio reached the consumer; ends when stopped.
    var audioLevels: AsyncStream<DictationLevelFrame> { get }
    var isRunning: Bool { get }
    /// The app's ready haptic is on and this capture records through the phone's own mic,
    /// which picks up the Taptic Engine; a headset mic does not.
    var hearsReadyHaptic: Bool { get }
    /// Port types and formats, for diagnostics.
    var metadata: [String: String] { get }
    /// Removes the tap and stops; `flush` drains the converter's tail into the consumer. Once only.
    func stop(flush: Bool)
}

public extension DictationCaptureEngine {
    var hearsReadyHaptic: Bool { false }
}

/// The live `AVAudioEngine`. Its sink is built here, outside any actor: the closure runs on
/// the real-time audio thread, and one that inherits MainActor isolation crashes libdispatch
/// (`EXC_BREAKPOINT: Block was expected to execute on queue [com.apple.main-thread]`).
final class LiveMicrophoneCapture: DictationCaptureEngine {
    let audioLevels: AsyncStream<DictationLevelFrame>
    /// Read only by a take that plays the ready haptic, right after `start` on this engine and
    /// route, so other takes never pay for the hardware and route queries.
    lazy var hearsReadyHaptic: Bool = queryHearsReadyHaptic()
    private let queryHearsReadyHaptic: @Sendable () -> Bool
    private let engine: AVAudioEngine
    private let feed: any DictationCaptureFeed
    private let captureMetadata: (AVAudioEngine) -> [String: String]
    private let micToken: (any Sendable)?
    private let queue: DictationInputQueue
    private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation
    private let startSteps: StartSteps
    private let firstDelivery: FirstDelivery
    private let hooks: DictationAudioHooks
    private var stopped = false

    var isRunning: Bool { engine.isRunning }
    var metadata: [String: String] {
        var metadata = captureMetadata(engine)
        metadata.merge(startSteps.metadata) { _, new in new }
        if let captured = queue.firstCaptureHostTime, let delivered = firstDelivery.hostTime {
            metadata["first_capture_ms"] = Self.ms(from: startSteps.startedAt, to: captured)
            metadata["first_delivery_ms"] = Self.ms(from: captured, to: delivered)
        }
        return metadata
    }

    /// How long each step of `start` took, for the started log: with the first audio's
    /// capture and delivery times, they split `engine_start` and `first_audio_wait`.
    struct StartSteps {
        var buildMs = 0.0
        var feedMs = 0.0
        var prepareMs = 0.0
        var startMs = 0.0
        /// Host time `engine.start()` returned.
        var startedAt: UInt64 = 0

        var metadata: [String: String] {
            [
                "build_ms": String(Int(buildMs.rounded())),
                "feed_ms": String(Int(feedMs.rounded())),
                "prepare_ms": String(Int(prepareMs.rounded())),
                "start_ms": String(Int(startMs.rounded())),
            ]
        }
    }

    /// Host time the feed first kept audio.
    final class FirstDelivery: Sendable {
        private let time = DictationAtomicUInt64(0)
        var hostTime: UInt64? {
            let time = time.load()
            return time == 0 ? nil : time
        }

        func record() {
            guard time.load() == 0 else { return }
            time.store(mach_absolute_time())
        }
    }

    private static func ms(from: UInt64, to: UInt64) -> String {
        String(Int(((AVAudioTime.seconds(forHostTime: to) - AVAudioTime.seconds(forHostTime: from)) * 1_000).rounded()))
    }

    private init(
        engine: AVAudioEngine,
        feed: any DictationCaptureFeed,
        captureMetadata: @escaping (AVAudioEngine) -> [String: String],
        micToken: (any Sendable)?,
        queue: DictationInputQueue,
        audioLevels: AsyncStream<DictationLevelFrame>,
        levelContinuation: AsyncStream<DictationLevelFrame>.Continuation,
        hearsReadyHaptic: @escaping @Sendable () -> Bool,
        startSteps: StartSteps,
        firstDelivery: FirstDelivery,
        hooks: DictationAudioHooks
    ) {
        self.engine = engine
        self.feed = feed
        self.captureMetadata = captureMetadata
        self.micToken = micToken
        self.queue = queue
        self.audioLevels = audioLevels
        self.levelContinuation = levelContinuation
        queryHearsReadyHaptic = hearsReadyHaptic
        self.startSteps = startSteps
        self.firstDelivery = firstDelivery
        self.hooks = hooks
    }

    /// Builds the engine, connects its input to a sink in the input's native format and starts
    /// it. `DictationInputQueue` hands the feed 100 ms chunks, and the first audio with sound at once.
    /// A start failure releases the hardware before throwing, so a fallback can take the
    /// microphone.
    @MainActor
    static func start(
        makeFeed: @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
        configure: (AVAudioEngine) throws -> Void,
        captureMetadata: @escaping (AVAudioEngine) -> [String: String],
        hearsReadyHaptic: @escaping @Sendable () -> Bool,
        hooks: DictationAudioHooks
    ) throws -> LiveMicrophoneCapture {
        var steps = StartSteps()
        var stepStart = ContinuousClock.now
        func endStep() -> Double {
            let now = ContinuousClock.now
            defer { stepStart = now }
            let elapsed = stepStart.duration(to: now).components
            return Double(elapsed.seconds) * 1_000 + Double(elapsed.attoseconds) / 1e15
        }
        let engine = AVAudioEngine()
        try configure(engine)
        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        steps.buildMs = endStep()
        try DictationMicrophone.validateInputFormat(inputFormat)
        let feed = try makeFeed(inputFormat)

        let (levelStream, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
        let spectrum = try VoiceSpectrumAnalyzer()
        let firstDelivery = FirstDelivery()

        let queue = try DictationInputQueue(format: inputFormat, deliver: { chunk, time in
            // Spectrum always comes from the native-rate input; levels follow delivered audio.
            var frame = spectrum.analyze(chunk)
            guard let level = feed.feed(chunk, at: time, nativeLevel: frame.level) else { return }
            firstDelivery.record()
            frame.level = level
            levelContinuation.yield(frame)
        }, lost: { feed.captureLost($0) })
        let sink = AVAudioSinkNode { timestamp, frameCount, bufferList in
            queue.receive(
                bufferList,
                frames: Int(frameCount),
                sampleTime: timestamp.pointee.mSampleTime,
                hostTime: timestamp.pointee.mHostTime
            )
            return noErr
        }
        engine.attach(sink)
        engine.connect(inputNode, to: sink, format: inputFormat)
        steps.feedMs = endStep()

        engine.prepare()
        steps.prepareMs = endStep()
        do {
            try engine.start()
            steps.startMs = endStep()
            steps.startedAt = mach_absolute_time()
        } catch {
            var metadata = captureMetadata(engine)
            metadata["error_domain"] = (error as NSError).domain
            metadata["error_code"] = String((error as NSError).code)
            hooks.log?(.error, "Dictation audio engine start failed", metadata)
            engine.stop()
            queue.finish(drain: false)
            levelContinuation.finish()
            throw error
        }
        let micToken = hooks.onMicOpened?()
        return LiveMicrophoneCapture(
            engine: engine,
            feed: feed,
            captureMetadata: captureMetadata,
            micToken: micToken,
            queue: queue,
            audioLevels: levelStream,
            levelContinuation: levelContinuation,
            hearsReadyHaptic: hearsReadyHaptic,
            startSteps: steps,
            firstDelivery: firstDelivery,
            hooks: hooks
        )
    }

    func stop(flush: Bool) {
        guard !stopped else { return }
        stopped = true
        engine.stop()
        hooks.onMicClosed?(micToken)
        // The engine no longer calls the sink: what the queue holds goes to the feed, then
        // the converter's tail.
        queue.finish(drain: flush)
        if flush {
            feed.flush()
        }
        levelContinuation.finish()
    }

    deinit {
        if !stopped {
            engine.stop()
            hooks.onMicClosed?(micToken)
            queue.finish(drain: false)
        }
        levelContinuation.finish()
    }
}
