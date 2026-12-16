import Foundation

/// Visual lifecycle of a dictation correction's change animation.
public enum DictationCorrectionPhase: Sendable, Hashable {
    /// 0–500 ms: full green tint + underline and full-opacity red struck-through overlay.
    case landing
    /// 500–1000 ms: tint fading, struck-through overlay shrinking and fading out.
    case settling
    /// Motion off: the landing's green tint and underline on changed words, held still
    /// for as long as landing and settling together; no removed-word overlay and no fade.
    case still
    /// >= 1000 ms (or after snap): clean final text; notice visible if words changed.
    case settled
}

/// One in-place correction of a take: a pause pass or the final pass.
public struct DictationCorrection: Sendable, Equatable {
    public enum Kind: Sendable, Equatable {
        case pausePass
        case finalPass
    }

    public let kind: Kind
    /// UTF-16 offset in the take's text where the correction starts.
    public let startUTF16: Int
    public let diff: DictationFinalPassDiff
    public let marks: DictationFinalPassDiff.Marks
    public let landedAt: ContinuousClock.Instant

    public init(
        kind: Kind,
        startUTF16: Int,
        diff: DictationFinalPassDiff,
        marks: DictationFinalPassDiff.Marks? = nil,
        landedAt: ContinuousClock.Instant
    ) {
        self.kind = kind
        self.startUTF16 = startUTF16
        self.diff = diff
        self.marks = marks ?? diff.marks()
        self.landedAt = landedAt
    }

    /// How long the landing phase holds before settling starts.
    public static let landingDuration: Duration = .milliseconds(500)
    /// How long the settling phase holds before the correction is settled.
    public static let settlingDuration: Duration = .milliseconds(500)
    /// How long Reduce Motion holds `.still`, the landing and settling spans together.
    public static let stillDuration: Duration = landingDuration + settlingDuration

    /// The correction's phase at `now`: 0.5 s landing, 0.5 s settling, then settled;
    /// with motion off, `still` for 1 s then settled.
    public func phase(at now: ContinuousClock.Instant, reduceMotion: Bool) -> DictationCorrectionPhase {
        let elapsed = landedAt.duration(to: now)
        if elapsed >= Self.stillDuration { return .settled }
        if reduceMotion { return .still }
        if elapsed >= Self.landingDuration { return .settling }
        return .landing
    }
}
