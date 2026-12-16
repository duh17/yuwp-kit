@preconcurrency import AVFoundation
import Foundation
import Testing

actor AsyncGate {
    private var isOpen = false
    private var continuations: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        if isOpen { return }
        await withCheckedContinuation { continuation in
            continuations.append(continuation)
        }
    }

    func open() {
        isOpen = true
        let pending = continuations
        continuations.removeAll(keepingCapacity: false)
        for continuation in pending {
            continuation.resume()
        }
    }
}

struct TestVoiceError: Error, LocalizedError {
    let message: String

    init(_ message: String) {
        self.message = message
    }

    var errorDescription: String? { message }
}

@MainActor
func waitForMainActorCondition(
    timeout: Duration = .seconds(1),
    poll: Duration = .milliseconds(20),
    _ predicate: () -> Bool
) async -> Bool {
    let deadline = ContinuousClock.now + timeout
    while ContinuousClock.now < deadline {
        if predicate() { return true }
        await Task.yield()
        try? await Task.sleep(for: poll)
    }
    return predicate()
}

enum TestOrdinaryConversionFailure: CaseIterable, Sendable {
    case nsError, errorStatus, allocation
}

/// Inject failures at the ordinary AVAudioConverter call, including `.error`
/// without NSError and an NSError even when the status/output look successful.
final class TestOrdinaryConverter: AVAudioConverter, @unchecked Sendable {
    var failure: TestOrdinaryConversionFailure?
    var buffered = false

    override func convert(
        to outputBuffer: AVAudioBuffer,
        error outError: NSErrorPointer,
        withInputFrom inputBlock: AVAudioConverterInputBlock
    ) -> AVAudioConverterOutputStatus {
        var status = AVAudioConverterInputStatus.noDataNow
        _ = inputBlock(128, &status)
        #expect(status == .haveData)
        (outputBuffer as? AVAudioPCMBuffer)?.frameLength = buffered ? 0 : 1
        if failure == .nsError {
            outError?.pointee = NSError(domain: "TestOrdinaryConverter", code: 42)
        }
        if failure == .errorStatus { return .error }
        return buffered ? .inputRanDry : .haveData
    }
}

/// Inject at AVAudioConverter's actual flush boundary, not at the event queue.
final class TestFailingFlushConverter: AVAudioConverter, @unchecked Sendable {
    var reportsNSError = true
    private(set) var flushCallCount = 0

    override func convert(
        to outputBuffer: AVAudioBuffer,
        error outError: NSErrorPointer,
        withInputFrom inputBlock: AVAudioConverterInputBlock
    ) -> AVAudioConverterOutputStatus {
        flushCallCount += 1
        var status = AVAudioConverterInputStatus.haveData
        #expect(inputBlock(1, &status) == nil)
        #expect(status == .endOfStream)
        if reportsNSError {
            outError?.pointee = NSError(
                domain: "TestConverterFlush", code: 42,
                userInfo: [NSLocalizedDescriptionKey: "Injected converter flush failure"]
            )
        }
        return .error
    }
}
