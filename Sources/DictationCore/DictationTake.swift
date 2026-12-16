import Foundation

/// What applying one event changed in a take.
public struct DictationTakeChange: Sendable, Equatable {
    public let textChanged: Bool
    public let correctionAdded: Bool

    public init(textChanged: Bool, correctionAdded: Bool) {
        self.textChanged = textChanged
        self.correctionAdded = correctionAdded
    }
}

/// Committed/active take state for full-replacement transcript updates.
/// Everything after `committed` stays visually volatile until the next
/// segment commit (`snap`) settles it.
public struct DictationTake: Sendable, Equatable {
    public private(set) var committed: String = ""
    public private(set) var active: String = ""
    /// The take's current displayed text.
    public private(set) var text: String = ""
    /// In-place corrections (pause passes; the final pass) applied to this take.
    public private(set) var corrections: [DictationCorrection] = []
    /// Best-known settled prefix carried across later corrections.
    /// Stored as text, not a raw count, so boundary protection survives
    /// word merges/splits and other length-changing corrections.
    private var protectedCommittedText = ""
    /// Finalized text carried across volatile partials, as Oppi's manager keeps it.
    private var finalizedText = ""

    public init() {}

    public var isTracking: Bool {
        !committed.isEmpty || !active.isEmpty
    }

    public mutating func reset() {
        committed = ""
        active = ""
        text = ""
        protectedCommittedText = ""
        finalizedText = ""
        corrections = []
    }

    private mutating func resetTracking() {
        committed = ""
        active = ""
        protectedCommittedText = ""
    }

    /// Applies one session event at `now`. Events that only change certainty or
    /// engine metadata leave the take's text unchanged.
    @discardableResult
    public mutating func apply(
        _ event: DictationEvent,
        at now: ContinuousClock.Instant
    ) -> DictationTakeChange {
        switch event {
        case .partialTranscript(let value):
            let newText = finalizedText + value
            let changed = newText != text
            resetTracking()
            text = newText
            return DictationTakeChange(textChanged: changed, correctionAdded: false)

        case .appendFinalTranscript(let delta):
            finalizedText += delta
            let changed = finalizedText != text
            resetTracking()
            text = finalizedText
            return DictationTakeChange(textChanged: changed, correctionAdded: false)

        case .replaceFinalTranscript(let value, let snap, let committedText, let activeText):
            let changed = value != text
            applyReplacement(
                fullText: value,
                snap: snap,
                explicitCommittedText: committedText,
                explicitActiveText: activeText
            )
            return DictationTakeChange(textChanged: changed, correctionAdded: false)

        case .pausePass(let revision):
            guard let diff = DictationFinalPassDiff.compute(
                live: revision.liveText,
                final: revision.revisedText
            ) else {
                return DictationTakeChange(textChanged: false, correctionAdded: false)
            }
            corrections.append(DictationCorrection(
                kind: .pausePass,
                startUTF16: revision.startUTF16,
                diff: diff,
                landedAt: now
            ))
            return DictationTakeChange(textChanged: false, correctionAdded: true)

        case .backendResolved, .transcriptIncomplete, .captureLimitReached, .engineLost:
            return DictationTakeChange(textChanged: false, correctionAdded: false)
        }
    }

    public mutating func applyReplacement(
        fullText: String,
        snap: Bool,
        explicitCommittedText: String? = nil,
        explicitActiveText: String? = nil
    ) {
        text = fullText
        finalizedText = fullText
        let trimmedFullText = fullText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedFullText.isEmpty else {
            reset()
            text = fullText
            finalizedText = fullText
            return
        }

        if snap {
            committed = trimmedFullText
            active = ""
            protectedCommittedText = trimmedFullText
            return
        }

        let trimmedCommitted = explicitCommittedText?.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedActive = explicitActiveText?.trimmingCharacters(in: .whitespacesAndNewlines)
        let protectedBoundary = Self.inferredProtectedBoundary(
            in: trimmedFullText,
            protectedText: protectedCommittedText
        )

        if explicitCommittedText != nil || explicitActiveText != nil,
           let boundary = Self.boundaryFromExplicitSplit(
                in: trimmedFullText,
                explicitCommittedText: trimmedCommitted,
                explicitActiveText: trimmedActive,
                protectedBoundary: protectedBoundary
           ) {
            applyBoundary(boundary, in: trimmedFullText)
            return
        }

        if let boundary = Self.boundaryFromCommittedPrefix(
            in: trimmedFullText,
            committedText: committed,
            protectedBoundary: protectedBoundary
        ) {
            applyBoundary(boundary, in: trimmedFullText)
            return
        }

        if let boundary = protectedBoundary {
            applyBoundary(boundary, in: trimmedFullText)
            return
        }

        committed = ""
        active = trimmedFullText
    }

    /// UTF-16 code units at the end of `displayText` that are still volatile.
    public func visibleActiveSuffixLength(in displayText: String) -> Int {
        guard isTracking else { return 0 }
        let trimmedDisplayText = displayText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedDisplayText.isEmpty else { return 0 }

        let committedPrefixLength = committedVisiblePrefixLength(in: trimmedDisplayText)
        let total = trimmedDisplayText.utf16.count
        return max(0, total - committedPrefixLength)
    }

    /// UTF-16 code units at the start of `displayText` that are committed.
    func committedVisiblePrefixLength(in displayText: String) -> Int {
        let boundary = committedVisiblePrefixCharacterCount(in: displayText)
        guard boundary > 0 else { return 0 }
        let end = displayText.index(displayText.startIndex, offsetBy: min(boundary, displayText.count))
        return displayText[..<end].utf16.count
    }

    private func committedVisiblePrefixCharacterCount(in displayText: String) -> Int {
        guard !displayText.isEmpty, !committed.isEmpty else { return 0 }
        var boundary = min(displayText.count, Self.commonPrefixCount(displayText, committed))

        if !active.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           boundary < displayText.count {
            let index = displayText.index(displayText.startIndex, offsetBy: boundary)
            if Self.isWhitespace(displayText[index]) {
                boundary = min(displayText.count, boundary + 1)
            }
        }

        return boundary
    }

    private mutating func applyBoundary(_ boundary: Int, in fullText: String) {
        let clampedBoundary = max(0, min(boundary, fullText.utf16.count))
        let boundaryIndex = String.Index(utf16Offset: clampedBoundary, in: fullText)
        committed = String(fullText[..<boundaryIndex])

        var activeStart = boundaryIndex
        if activeStart < fullText.endIndex, Self.isWhitespace(fullText[activeStart]) {
            activeStart = fullText.index(after: activeStart)
        }
        active = String(fullText[activeStart...])

        if !committed.isEmpty {
            protectedCommittedText = committed
        }
    }

    private static func boundaryFromExplicitSplit(
        in fullText: String,
        explicitCommittedText: String?,
        explicitActiveText: String?,
        protectedBoundary: Int?
    ) -> Int? {
        let minimumBoundary = protectedBoundary ?? 0

        if let activeText = explicitActiveText,
           !activeText.isEmpty,
           let activeBoundary = boundaryFromActiveSuffix(in: fullText, activeText: activeText) {
            return max(minimumBoundary, activeBoundary)
        }

        if let committedText = explicitCommittedText,
           !committedText.isEmpty,
           let committedBoundary = bestPrefixBoundary(for: committedText, in: fullText) {
            return max(minimumBoundary, committedBoundary)
        }

        if minimumBoundary > 0 {
            return minimumBoundary
        }

        return nil
    }

    private static func boundaryFromCommittedPrefix(
        in fullText: String,
        committedText: String,
        protectedBoundary: Int?
    ) -> Int? {
        let trimmedCommitted = committedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedCommitted.isEmpty else { return protectedBoundary }
        guard let boundary = bestPrefixBoundary(for: trimmedCommitted, in: fullText) else {
            return protectedBoundary
        }
        if let protectedBoundary {
            return max(boundary, protectedBoundary)
        }
        return boundary
    }

    private static func boundaryFromActiveSuffix(in fullText: String, activeText: String) -> Int? {
        guard !activeText.isEmpty, fullText.hasSuffix(activeText) else { return nil }
        let activeStart = fullText.index(fullText.endIndex, offsetBy: -activeText.count)
        if activeStart > fullText.startIndex {
            let previous = fullText.index(before: activeStart)
            if isWhitespace(fullText[previous]) {
                return fullText[..<previous].utf16.count
            }
        }
        return fullText[..<activeStart].utf16.count
    }

    private static func inferredProtectedBoundary(in fullText: String, protectedText: String) -> Int? {
        let trimmedProtected = protectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedProtected.isEmpty else { return nil }
        return bestPrefixBoundary(for: trimmedProtected, in: fullText)
    }

    private static func bestPrefixBoundary(for targetText: String, in fullText: String) -> Int? {
        guard !targetText.isEmpty, !fullText.isEmpty else { return nil }

        if fullText == targetText {
            return fullText.utf16.count
        }

        let separator = targetText + " "
        if fullText.hasPrefix(separator) {
            return targetText.utf16.count
        }

        if let tokenBoundary = bestTokenPrefixBoundary(for: targetText, in: fullText) {
            return tokenBoundary
        }

        return bestCharacterPrefixBoundary(for: targetText, in: fullText)
    }

    private static func bestCharacterPrefixBoundary(for targetText: String, in fullText: String) -> Int? {
        let target = Array(targetText)
        let full = Array(fullText)
        var previous = Array(0...full.count)
        var current = Array(repeating: 0, count: full.count + 1)

        for (i, targetCharacter) in target.enumerated() {
            current[0] = i + 1
            for (j, fullCharacter) in full.enumerated() {
                let substitutionCost = targetCharacter == fullCharacter ? 0 : 1
                current[j + 1] = min(
                    previous[j + 1] + 1,
                    current[j] + 1,
                    previous[j] + substitutionCost
                )
            }
            swap(&previous, &current)
        }

        var bestBoundary: Int?
        var bestDistance = Int.max
        var bestSimilarity = -Double.infinity

        for boundary in 0...full.count {
            let distance = previous[boundary]
            let denominator = max(target.count, boundary, 1)
            let similarity = 1 - (Double(distance) / Double(denominator))
            let isBetter = distance < bestDistance
                || (distance == bestDistance && similarity > bestSimilarity)
                || (distance == bestDistance && similarity == bestSimilarity
                    && boundary > (bestBoundary ?? 0))
            if isBetter {
                bestBoundary = boundary
                bestDistance = distance
                bestSimilarity = similarity
            }
        }

        guard let bestBoundary, bestSimilarity >= 0.6 else { return nil }
        return full[..<bestBoundary].reduce(0) { $0 + $1.utf16.count }
    }

    private struct WordToken {
        let text: String
        let boundary: Int
    }

    private static func bestTokenPrefixBoundary(for targetText: String, in fullText: String) -> Int? {
        let targetTokens = wordTokens(in: targetText)
        let fullTokens = wordTokens(in: fullText)
        guard !targetTokens.isEmpty, !fullTokens.isEmpty else { return nil }

        var previous = Array(0...fullTokens.count)
        var current = Array(repeating: 0, count: fullTokens.count + 1)

        for (i, targetToken) in targetTokens.enumerated() {
            current[0] = i + 1
            for (j, fullToken) in fullTokens.enumerated() {
                let substitutionCost = targetToken.text == fullToken.text ? 0 : 1
                current[j + 1] = min(
                    previous[j + 1] + 1,
                    current[j] + 1,
                    previous[j] + substitutionCost
                )
            }
            swap(&previous, &current)
        }

        var bestBoundary: Int?
        var bestDistance = Int.max
        var bestSimilarity = -Double.infinity

        for tokenCount in 1...fullTokens.count {
            let distance = previous[tokenCount]
            let denominator = max(targetTokens.count, tokenCount, 1)
            let similarity = 1 - (Double(distance) / Double(denominator))
            let boundary = fullTokens[tokenCount - 1].boundary
            let isBetter = distance < bestDistance
                || (distance == bestDistance && similarity > bestSimilarity)
                || (distance == bestDistance && similarity == bestSimilarity
                    && boundary > (bestBoundary ?? 0))
            if isBetter {
                bestBoundary = boundary
                bestDistance = distance
                bestSimilarity = similarity
            }
        }

        guard let bestBoundary, bestSimilarity >= 0.65 else { return nil }
        return bestBoundary
    }

    private static func wordTokens(in text: String) -> [WordToken] {
        let nsText = text as NSString
        var tokens: [WordToken] = []

        text.enumerateSubstrings(
            in: text.startIndex..<text.endIndex,
            options: [.byWords, .substringNotRequired]
        ) { _, substringRange, _, _ in
            let nsRange = NSRange(substringRange, in: text)
            let tokenText = nsText.substring(with: nsRange).lowercased()
            let boundary = nsRange.location + nsRange.length
            tokens.append(WordToken(text: tokenText, boundary: boundary))
        }

        return tokens
    }

    private static func commonPrefixCount(_ lhs: String, _ rhs: String) -> Int {
        var count = 0
        var leftIndex = lhs.startIndex
        var rightIndex = rhs.startIndex

        while leftIndex < lhs.endIndex,
              rightIndex < rhs.endIndex,
              lhs[leftIndex] == rhs[rightIndex] {
            count += 1
            leftIndex = lhs.index(after: leftIndex)
            rightIndex = rhs.index(after: rightIndex)
        }

        return count
    }

    private static func isWhitespace(_ character: Character) -> Bool {
        character.unicodeScalars.allSatisfy { CharacterSet.whitespacesAndNewlines.contains($0) }
    }
}
