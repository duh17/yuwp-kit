import Foundation

/// Time source injected wherever a dictation decision depends on time
/// (pause settle, correction phases, ready timeout, metrics).
public protocol DictationClock: Sendable {
    var now: ContinuousClock.Instant { get }
    func sleep(until deadline: ContinuousClock.Instant) async throws
}

/// The wall-clock implementation used by the apps and by engine sessions.
public struct SystemDictationClock: DictationClock {
    public init() {}

    public var now: ContinuousClock.Instant { ContinuousClock().now }

    public func sleep(until deadline: ContinuousClock.Instant) async throws {
        try await Task.sleep(until: deadline, clock: .continuous)
    }
}
