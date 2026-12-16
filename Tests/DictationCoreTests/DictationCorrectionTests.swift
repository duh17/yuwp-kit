import Foundation
import Testing
@testable import DictationCore

@Suite("DictationCorrection phases")
struct DictationCorrectionTests {
    private static let diff = DictationFinalPassDiff.compute(
        live: "the sim pool was locked",
        final: "The sim-pool was locked."
    )!

    @Test("Phases move landing -> settling -> settled at 0, 500 and 1000 ms")
    func phasesOnTimeline() {
        let start = ContinuousClock().now
        let correction = DictationCorrection(
            kind: .finalPass,
            startUTF16: 0,
            diff: Self.diff,
            landedAt: start
        )
        #expect(correction.phase(at: start, reduceMotion: false) == .landing)
        #expect(correction.phase(at: start.advanced(by: .milliseconds(499)), reduceMotion: false) == .landing)
        #expect(correction.phase(at: start.advanced(by: .milliseconds(500)), reduceMotion: false) == .settling)
        #expect(correction.phase(at: start.advanced(by: .milliseconds(999)), reduceMotion: false) == .settling)
        #expect(correction.phase(at: start.advanced(by: .milliseconds(1000)), reduceMotion: false) == .settled)
        #expect(correction.phase(at: start.advanced(by: .seconds(5)), reduceMotion: false) == .settled)
    }

    @Test("Reduce Motion holds still for 1 s, then settles")
    func reduceMotionStill() {
        let start = ContinuousClock().now
        let correction = DictationCorrection(
            kind: .pausePass,
            startUTF16: 4,
            diff: Self.diff,
            landedAt: start
        )
        #expect(correction.phase(at: start, reduceMotion: true) == .still)
        #expect(correction.phase(at: start.advanced(by: .milliseconds(999)), reduceMotion: true) == .still)
        #expect(correction.phase(at: start.advanced(by: .milliseconds(1000)), reduceMotion: true) == .settled)
    }

    @Test("Correction keeps its diff, marks and kind")
    func keepsFields() {
        let start = ContinuousClock().now
        let correction = DictationCorrection(
            kind: .pausePass,
            startUTF16: 8,
            diff: Self.diff,
            landedAt: start
        )
        #expect(correction.kind == .pausePass)
        #expect(correction.startUTF16 == 8)
        #expect(correction.marks == Self.diff.marks())
        #expect(correction.diff == Self.diff)
    }
}
