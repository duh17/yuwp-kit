import Darwin

/// Lock-free atomics that keep the audio kit's macOS 14 floor (Synchronization's
/// `Atomic` needs macOS 15, and the input ring runs on the real-time thread).
/// 64-bit, like the frame counters Oppi kept in `Int`: the input queue's `written`/`read`
/// grow past 2^31 frames (about 12 h at 48 kHz, 3 h at 192 kHz) and must not trap on the
/// real-time thread.
final class DictationAtomicInt: @unchecked Sendable {
    private let storage = UnsafeMutablePointer<Int64>.allocate(capacity: 1)

    init(_ value: Int) {
        storage.pointee = Int64(value)
    }

    deinit {
        storage.deallocate()
    }

    func load() -> Int {
        Int(OSAtomicAdd64Barrier(0, storage))
    }

    func store(_ value: Int) {
        let target = Int64(value)
        while true {
            let old = OSAtomicAdd64Barrier(0, storage)
            if old == target { return }
            if OSAtomicCompareAndSwap64Barrier(old, target, storage) { return }
        }
    }

    func add(_ delta: Int) -> Int {
        Int(OSAtomicAdd64Barrier(Int64(delta), storage))
    }
}

final class DictationAtomicBool: @unchecked Sendable {
    private let storage = UnsafeMutablePointer<Int32>.allocate(capacity: 1)

    init(_ value: Bool) {
        storage.pointee = value ? 1 : 0
    }

    deinit {
        storage.deallocate()
    }

    func load() -> Bool {
        OSAtomicAdd32Barrier(0, storage) != 0
    }

    func store(_ value: Bool) {
        let target: Int32 = value ? 1 : 0
        while true {
            let old = OSAtomicAdd32Barrier(0, storage)
            if old == target { return }
            if OSAtomicCompareAndSwap32Barrier(old, target, storage) { return }
        }
    }
}

final class DictationAtomicInt64: @unchecked Sendable {
    private let storage = UnsafeMutablePointer<Int64>.allocate(capacity: 1)

    init(_ value: Int64) {
        storage.pointee = value
    }

    deinit {
        storage.deallocate()
    }

    func load() -> Int64 {
        OSAtomicAdd64Barrier(0, storage)
    }

    func store(_ value: Int64) {
        while true {
            let old = OSAtomicAdd64Barrier(0, storage)
            if old == value { return }
            if OSAtomicCompareAndSwap64Barrier(old, value, storage) { return }
        }
    }
}

final class DictationAtomicUInt64: @unchecked Sendable {
    private let storage = UnsafeMutablePointer<Int64>.allocate(capacity: 1)

    init(_ value: UInt64) {
        storage.pointee = Int64(bitPattern: value)
    }

    deinit {
        storage.deallocate()
    }

    func load() -> UInt64 {
        UInt64(bitPattern: OSAtomicAdd64Barrier(0, storage))
    }

    func store(_ value: UInt64) {
        let target = Int64(bitPattern: value)
        while true {
            let old = OSAtomicAdd64Barrier(0, storage)
            if old == target { return }
            if OSAtomicCompareAndSwap64Barrier(old, target, storage) { return }
        }
    }
}
