import DictationCore
import Foundation

/// A fixed-instant clock for deterministic tests and trace replay. Time moves only
/// when `advance(by:)` is called; sleepers resume once their deadline is reached.
public final class ManualDictationClock: DictationClock, @unchecked Sendable {
    private struct Sleeper {
        let id: Int
        let deadline: ContinuousClock.Instant
        let continuation: CheckedContinuation<Void, Error>
    }

    private final class ResumeBox: @unchecked Sendable {
        var id: Int?
    }

    private let lock = NSLock()
    private var current: ContinuousClock.Instant
    private var sleepers: [Sleeper] = []
    private var nextID = 0

    public init(start: ContinuousClock.Instant = .now) {
        current = start
    }

    public var now: ContinuousClock.Instant {
        lock.withLock { current }
    }

    public func advance(by duration: Duration) {
        let due: [Sleeper]
        lock.lock()
        current = current.advanced(by: duration)
        let now = current
        due = sleepers.filter { $0.deadline <= now }
        let dueIDs = Set(due.map(\.id))
        sleepers.removeAll { dueIDs.contains($0.id) }
        lock.unlock()
        for sleeper in due {
            sleeper.continuation.resume()
        }
    }

    public func sleep(until deadline: ContinuousClock.Instant) async throws {
        try Task.checkCancellation()
        let box = ResumeBox()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                lock.lock()
                if Task.isCancelled {
                    lock.unlock()
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if current >= deadline {
                    lock.unlock()
                    continuation.resume()
                    return
                }
                let id = nextID
                nextID += 1
                box.id = id
                sleepers.append(Sleeper(id: id, deadline: deadline, continuation: continuation))
                lock.unlock()
            }
        } onCancel: {
            lock.lock()
            let id = box.id
            var cancelled: Sleeper?
            if let id, let index = sleepers.firstIndex(where: { $0.id == id }) {
                cancelled = sleepers.remove(at: index)
            }
            lock.unlock()
            cancelled?.continuation.resume(throwing: CancellationError())
        }
    }
}
