@preconcurrency import AVFoundation
import DictationCore
import Foundation

/// Where the source's audio goes: the server stream, Cohere's take buffer, Apple's analyzer
/// input. `feed` runs on the capture consumer thread and never blocks; `flush` runs once at
/// Stop, after the engine is gone.
public protocol DictationCaptureFeed: AnyObject {
    /// The level to show for this buffer, or nil when none of its audio reached the consumer.
    func feed(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime?, nativeLevel: Float) -> Float?
    func flush()
    /// Audio was lost before it reached `feed` (the input queue overflowed): the take fails.
    func captureLost(_ error: Error)
}

/// Optional feed hook called with the microphone input format before the engine starts,
/// so a feed can build its converter off the real-time path.
public protocol DictationCaptureFeedPreparing: AnyObject {
    func prepare(for inputFormat: AVAudioFormat) throws
}

/// What an engine asks a source to capture.
public struct DictationCaptureFormat: Sendable {
    /// Target audio format; nil means the source's native format.
    public var format: AVAudioFormat?
    /// Apple: false; Cohere/server: true.
    public var waitForPreferredRoute: Bool

    public init(format: AVAudioFormat? = nil, waitForPreferredRoute: Bool = false) {
        self.format = format
        self.waitForPreferredRoute = waitForPreferredRoute
    }
}

/// The preferred HFP route state used to let an arriving Bluetooth headset finish settling.
public enum DictationPreferredRoute: Sendable, Equatable {
    case notPreferred
    case pending
    case active
}

/// What the app's audio session reports for this capture.
public struct DictationRouteInfo: Sendable {
    /// Port types and formats, for diagnostics.
    public var metadata: [String: String]
    /// The current preferred route; queried while first audio is awaited.
    public var preferredRoute: @MainActor @Sendable () -> DictationPreferredRoute
    /// True once a route change landed since this capture's wait began.
    public var routeChangedSinceWaitBegan: @MainActor @Sendable () -> Bool

    public init(
        metadata: [String: String] = [:],
        preferredRoute: @escaping @MainActor @Sendable () -> DictationPreferredRoute = { .notPreferred },
        routeChangedSinceWaitBegan: @escaping @MainActor @Sendable () -> Bool = { false }
    ) {
        self.metadata = metadata
        self.preferredRoute = preferredRoute
        self.routeChangedSinceWaitBegan = routeChangedSinceWaitBegan
    }
}

/// An audio-session interruption as the platform reported it.
public enum DictationInterruption: Sendable, Equatable {
    case began(reason: String?)
    case ended
}

/// The app's platform audio session: AVAudioSession and HFP plan on iOS, input-device
/// selection on Yuwp.
@MainActor
public protocol DictationAudioSession: AnyObject, Sendable {
    /// Per attempt, before start.
    func configure(_ engine: AVAudioEngine) throws
    func prepareForCapture(_ format: DictationCaptureFormat) async throws -> DictationRouteInfo
    func captureEnded()
    var interruptions: AsyncStream<DictationInterruption> { get }
}

/// A mic or a file. The session that owns it calls these; one fresh source per take.
@MainActor
public protocol DictationAudioSource: AnyObject {
    func start(
        feeding feed: any DictationCaptureFeed,
        format: DictationCaptureFormat
    ) async throws -> DictationStartTimings
    func rebuild() async throws
    /// The session re-exposes these as its own levels.
    var levels: AsyncStream<DictationLevelFrame> { get }
    /// Port types and formats of the running capture, read after start.
    var metadata: [String: String] { get }
    /// The app's ready haptic is on and this capture records through the phone's own mic.
    var hearsReadyHaptic: Bool { get }
    /// Stops the capture and ends `levels`; never waits on a dead engine past its limit.
    func stop(flush: Bool) async
}

public extension DictationAudioSource {
    var metadata: [String: String] { [:] }
    var hearsReadyHaptic: Bool { false }
}

public typealias DictationAudioSourceFactory = @MainActor @Sendable () -> any DictationAudioSource

/// App hooks for capture diagnostics and lifecycle telemetry; all are optional.
public struct DictationAudioHooks: Sendable {
    public var onMicOpened: (@Sendable () -> Void)?
    public var onMicClosed: (@Sendable () -> Void)?
    public var log: (@Sendable (DictationAudioLogLevel, String, [String: String]) -> Void)?

    public init(
        onMicOpened: (@Sendable () -> Void)? = nil,
        onMicClosed: (@Sendable () -> Void)? = nil,
        log: (@Sendable (DictationAudioLogLevel, String, [String: String]) -> Void)? = nil
    ) {
        self.onMicOpened = onMicOpened
        self.onMicClosed = onMicClosed
        self.log = log
    }
}

public enum DictationAudioLogLevel: Sendable {
    case info
    case warning
    case error
}
