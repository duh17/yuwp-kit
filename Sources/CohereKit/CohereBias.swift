// Cohere Transcribe 2 — TurboBias-style greedy prefix-tree decoder biasing.
//
// Builds a compact prefix tree on the CPU once per take from up to 100 dictionary
// phrases (<= 8192 UTF-8 bytes) using the main BPE tokenizer. Each phrase is inserted
// in up to four spellings (word-start written, word-start capitalised, word-start
// lowercase, and bare written form).
//
// Bonus rules (depth-spread potential formulation):
// - Each node `u` carries a monotonic cumulative bonus `V(u)` capped at `budget * weight`
//   (scaled down for short phrases under 4 UTF-8 bytes, e.g. "Pi", "Rex").
// - Depth 1 has its own cap `firstTokenCap * weight * shortScale`, so single-token and
//   first-token bonuses stay conservative against false insertions.
// - Leaving a partial match `u` subtracts its unearned bonus `V(u) - V_lastTerminal(u)`.
//   Shifting all logits at a step by `+maxUnearned` leaves argmax and log-softmax
//   identical while turning the per-step bias into a sparse non-negative list of
//   `(token, bonus)` entries for active children, root children, and end-of-text.
// - Completing any spelling of phrase `p` starts a per-phrase cooldown (`cooldown` steps)
//   suppressing all spellings of `p` via a 128-bit phrase mask (`uint4`), stopping loops.
//   Abandoning a deep or repeated non-terminal partial match also puts that phrase on
//   cooldown, which stops partial-match loops such as "herd herd…".
// - End-of-text (`eosTokenID`) receives the maximum bonus among active (partial-match)
//   node children, so biasing never pushes the decoder to invent a continuation instead of
//   stopping. At the root with no partial match it gets no bonus, avoiding a push to stop
//   early.

import Foundation
import Metal

/// Dictionary biasing configuration for Cohere greedy decoding.
///
/// Biasing only adjusts LM-head logits during decoding; it performs no post-pass
/// text replacement. Setting `weight <= 0`, `budget <= 0`, or passing no non-empty
/// phrases disables biasing completely and produces bit-identical output to decoding
/// without bias.
public struct CohereBias: Sendable, Hashable {
    /// Maximum number of distinct phrases accepted per take.
    public static let maxPhrases = 100
    /// Maximum combined UTF-8 byte length across accepted phrases.
    public static let maxUTF8Bytes = 8_192

    /// Default bias weight `w` when a dictionary is supplied without an explicit weight.
    public static let defaultWeight: Double = 2.0
    /// Default per-phrase budget multiplier `B` (total phrase bonus <= `budget * weight` nats).
    public static let defaultBudget: Double = 2.0
    /// Default first-token cap multiplier (depth-1 bonus <= `firstTokenCap * weight` nats).
    public static let defaultFirstTokenCap: Double = 0.5
    /// Default cooldown in decode steps after completing a phrase.
    public static let defaultCooldown: Int = 8

    /// Phrases to boost during decoding (trimmed, deduplicated, and capped at
    /// `maxPhrases` and `maxUTF8Bytes` when building the prefix tree).
    public var phrases: [String]
    /// Master weight `w` scaling all bonuses. `0` disables biasing bit-for-bit.
    public var weight: Double
    /// Per-phrase cumulative bonus cap `B` in units of `weight` (max total `B * w` nats).
    public var budget: Double
    /// First-token bonus cap in units of `weight` (further scaled for short phrases).
    public var firstTokenCap: Double
    /// Number of decode steps to suppress a phrase after it completes (`0` disables cooldown).
    public var cooldown: Int

    public init(
        phrases: [String],
        weight: Double = Self.defaultWeight,
        budget: Double = Self.defaultBudget,
        firstTokenCap: Double = Self.defaultFirstTokenCap,
        cooldown: Int = Self.defaultCooldown
    ) {
        self.phrases = phrases
        self.weight = weight
        self.budget = budget
        self.firstTokenCap = firstTokenCap
        self.cooldown = max(0, cooldown)
    }

    /// True when biasing has positive finite weight/budget and at least one usable phrase.
    public var isActive: Bool {
        weight.isFinite && weight > 0
            && budget.isFinite && budget > 0
            && !sanitizedPhrases().isEmpty
    }

    /// Trims, deduplicates (preserving order), and enforces `maxPhrases` and `maxUTF8Bytes`.
    public func sanitizedPhrases() -> [String] {
        var result: [String] = []
        result.reserveCapacity(min(phrases.count, Self.maxPhrases))
        var seen = Set<String>()
        var usedBytes = 0
        for raw in phrases {
            if result.count >= Self.maxPhrases { break }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            guard seen.insert(trimmed).inserted else { continue }
            let byteCount = trimmed.utf8.count
            guard usedBytes + byteCount <= Self.maxUTF8Bytes else { continue }
            result.append(trimmed)
            usedBytes += byteCount
        }
        return result
    }
}

// MARK: - GPU-Compatible Trie Structures (Layout-Matched to CohereDecoder.metal)

/// Flat trie node laid out identically to `CohereBiasNode` in `CohereDecoder.metal` (48 bytes).
struct CohereBiasNodeGPU: Equatable, Sendable {
    /// Low 16 bits: token ID (0 for root). High 16 bits: contiguous child count.
    var tokenAndCount: UInt32
    /// Index of the first child in the flat node array (children are sorted by token ID).
    var childStart: UInt32
    /// Cumulative bonus `V(u)` along the path from root, already scaled by `weight`.
    var cumBonus: Float
    /// Cumulative bonus of the deepest terminal node on `root ... u` (or `cumBonus` if `u` is terminal).
    var lastTerminalBonus: Float
    /// 128-bit bitmask of phrases whose paths pass through `u`.
    var phraseMask: SIMD4<UInt32>
    /// 128-bit bitmask of phrases that terminate at `u`.
    var terminalMask: SIMD4<UInt32>

    var tokenID: Int { Int(tokenAndCount & 0xFFFF) }
    var childCount: Int { Int(tokenAndCount >> 16) }
}

/// Per-step parameters passed to `cohere_dec_bias_step` (16 bytes).
struct CohereBiasParamsGPU: Sendable {
    var eosTokenID: UInt32
    var cooldownSteps: UInt32
    var hasInputToken: UInt32
    var maxEntries: UInt32
}

/// One sparse `(token, bonus)` entry emitted by `cohere_dec_bias_step` (8 bytes).
struct CohereBiasEntryGPU: Equatable, Sendable {
    var token: UInt32
    var bonus: Float
}

/// Header preceding the sparse bias entries written by `cohere_dec_bias_step` (8 bytes).
struct CohereBiasListHeaderGPU: Sendable {
    var count: UInt32
    var pad: UInt32 = 0
}

// MARK: - Prefix Tree Builder

/// Compiled prefix tree ready for CPU reference stepping or upload to a Metal buffer.
struct CohereBiasTree: Sendable, Equatable {
    static let maxActiveNodes = 64
    static let maxPhrasesCapacity = 128
    /// Size in bytes of `CohereBiasState` in `CohereDecoder.metal`:
    /// `step` (4) + `active_count` (4) + `active_nodes[64]` (256) + `cooldown_until[128]` (512).
    static let gpuStateBytes = (2 + maxActiveNodes + maxPhrasesCapacity) * MemoryLayout<UInt32>.stride
    static let maxBiasEntries = 2_048

    let nodes: [CohereBiasNodeGPU]
    let phraseCount: Int
    let eosTokenID: Int
    let cooldownSteps: Int

    var isEmpty: Bool {
        nodes.isEmpty || nodes[0].childCount == 0
    }

    /// Short-phrase scale factor: phrases under 4 UTF-8 bytes ("Pi", "Rex", "Jev") receive
    /// proportionally less total and first-token bonus.
    static func shortPhraseScale(utf8Bytes: Int) -> Double {
        min(1.0, Double(max(0, utf8Bytes)) / 4.0)
    }

    /// Cumulative bonus schedule `[V_1, V_2, ..., V_L]` for a spelling of `tokenCount` tokens.
    static func cumulativeBonuses(
        tokenCount: Int,
        phraseUTF8Bytes: Int,
        bias: CohereBias
    ) -> [Float] {
        guard tokenCount > 0, bias.weight.isFinite, bias.weight > 0, bias.budget.isFinite, bias.budget > 0 else {
            return []
        }
        let scale = shortPhraseScale(utf8Bytes: phraseUTF8Bytes)
        let phraseBudget = max(0.0, bias.budget * bias.weight * scale)
        let capKnob = bias.firstTokenCap.isFinite ? max(0.0, bias.firstTokenCap) : 0.0
        let firstCap = min(phraseBudget, capKnob * bias.weight * scale)

        if tokenCount == 1 {
            return [Float(firstCap)]
        }

        let depth1 = min(phraseBudget / Double(tokenCount), firstCap)
        let remaining = max(0.0, phraseBudget - depth1)
        let step = remaining / Double(tokenCount - 1)
        var bonuses: [Float] = []
        bonuses.reserveCapacity(tokenCount)
        for index in 0 ..< tokenCount {
            let value = index == tokenCount - 1 ? phraseBudget : depth1 + step * Double(index)
            bonuses.append(Float(value))
        }
        return bonuses
    }

    /// Expands a phrase into its distinct valid token-ID spellings:
    /// word-start written, word-start capitalised, word-start lowercase, and bare written form.
    static func spellings(
        for phrase: String,
        tokenizer: CohereTokenizer,
        eosTokenID: Int
    ) -> [[Int]] {
        let written = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !written.isEmpty else { return [] }

        let capitalized: String
        if let first = written.first {
            capitalized = String(first).uppercased() + written.dropFirst()
        } else {
            capitalized = written
        }
        let lowercased = written.lowercased()

        let candidates: [(text: String, wordStart: Bool)] = [
            (written, true),
            (capitalized, true),
            (lowercased, true),
            (written, false),
        ]

        var seen = Set<[Int]>()
        var sequences: [[Int]] = []
        sequences.reserveCapacity(candidates.count)

        for candidate in candidates {
            let tokens = tokenizer.encode(candidate.text, wordStart: candidate.wordStart)
            guard !tokens.isEmpty else { continue }
            guard tokens.allSatisfy({ id in
                id >= 0
                    && id < tokenizer.vocabSize
                    && id <= 0xFFFF
                    && id != eosTokenID
                    && !tokenizer.isSpecialToken(id)
            }) else {
                continue
            }
            if seen.insert(tokens).inserted {
                sequences.append(tokens)
            }
        }
        return sequences
    }

    /// Builds a flat prefix tree from `bias` using `tokenizer`.
    static func build(
        bias: CohereBias,
        tokenizer: CohereTokenizer,
        eosTokenID: Int
    ) -> CohereBiasTree {
        let phrases = bias.sanitizedPhrases()
        guard bias.isActive, !phrases.isEmpty else {
            return CohereBiasTree(
                nodes: [],
                phraseCount: 0,
                eosTokenID: eosTokenID,
                cooldownSteps: bias.cooldown
            )
        }

        final class BuilderNode {
            let tokenID: Int
            var children: [Int: BuilderNode] = [:]
            var cumBonus: Float = 0
            var phraseMask = SIMD4<UInt32>.zero
            var terminalMask = SIMD4<UInt32>.zero

            init(tokenID: Int) {
                self.tokenID = tokenID
            }
        }

        let root = BuilderNode(tokenID: 0)
        var insertedPhrases = 0

        for (phraseIndex, phrase) in phrases.enumerated() {
            let tokenSequences = spellings(for: phrase, tokenizer: tokenizer, eosTokenID: eosTokenID)
            guard !tokenSequences.isEmpty else { continue }
            let mask = bitMask(phraseIndex: phraseIndex)
            let utf8Count = phrase.utf8.count
            insertedPhrases += 1

            for sequence in tokenSequences {
                let schedule = cumulativeBonuses(
                    tokenCount: sequence.count,
                    phraseUTF8Bytes: utf8Count,
                    bias: bias
                )
                guard schedule.count == sequence.count else { continue }
                var current = root
                current.phraseMask |= mask
                for (depth, token) in sequence.enumerated() {
                    let child: BuilderNode
                    if let existing = current.children[token] {
                        child = existing
                    } else {
                        let created = BuilderNode(tokenID: token)
                        current.children[token] = created
                        child = created
                    }
                    child.phraseMask |= mask
                    if schedule[depth] > child.cumBonus {
                        child.cumBonus = schedule[depth]
                    }
                    if depth == sequence.count - 1 {
                        child.terminalMask |= mask
                    }
                    current = child
                }
            }
        }

        guard !root.children.isEmpty else {
            return CohereBiasTree(
                nodes: [],
                phraseCount: 0,
                eosTokenID: eosTokenID,
                cooldownSteps: bias.cooldown
            )
        }

        // Pack into BFS order so every node's children occupy a contiguous slice sorted by tokenID.
        var queue: [(node: BuilderNode, lastTerminalBonus: Float)] = [(root, 0)]
        var flatNodes: [CohereBiasNodeGPU] = []
        flatNodes.reserveCapacity(max(16, insertedPhrases * 12))

        var cursor = 0
        while cursor < queue.count {
            let (node, parentLastTerminal) = queue[cursor]
            let sortedChildren = node.children.values.sorted { $0.tokenID < $1.tokenID }
            let childStart = sortedChildren.isEmpty ? 0 : queue.count
            let isTerminal = node.terminalMask != .zero
            let lastTerminal = isTerminal ? node.cumBonus : parentLastTerminal

            for child in sortedChildren {
                // Keep cumulative bonus monotonically non-decreasing down every branch.
                if child.cumBonus < node.cumBonus {
                    child.cumBonus = node.cumBonus
                }
                queue.append((child, lastTerminal))
            }

            let packed = UInt32(node.tokenID & 0xFFFF) | (UInt32(sortedChildren.count & 0xFFFF) << 16)
            flatNodes.append(CohereBiasNodeGPU(
                tokenAndCount: packed,
                childStart: UInt32(childStart),
                cumBonus: node.cumBonus,
                lastTerminalBonus: lastTerminal,
                phraseMask: node.phraseMask,
                terminalMask: node.terminalMask
            ))
            cursor += 1
        }

        return CohereBiasTree(
            nodes: flatNodes,
            phraseCount: phrases.count,
            eosTokenID: eosTokenID,
            cooldownSteps: bias.cooldown
        )
    }

    /// Builds a prefix tree directly from pre-tokenized phrases (for unit tests without a tokenizer).
    static func buildFromTokenSequences(
        phraseSequences: [(utf8Bytes: Int, spellings: [[Int]])],
        bias: CohereBias,
        eosTokenID: Int
    ) -> CohereBiasTree {
        guard bias.weight.isFinite, bias.weight > 0, bias.budget.isFinite, bias.budget > 0, !phraseSequences.isEmpty else {
            return CohereBiasTree(nodes: [], phraseCount: 0, eosTokenID: eosTokenID, cooldownSteps: bias.cooldown)
        }

        final class BuilderNode {
            let tokenID: Int
            var children: [Int: BuilderNode] = [:]
            var cumBonus: Float = 0
            var phraseMask = SIMD4<UInt32>.zero
            var terminalMask = SIMD4<UInt32>.zero

            init(tokenID: Int) {
                self.tokenID = tokenID
            }
        }

        let root = BuilderNode(tokenID: 0)
        let capped = phraseSequences.prefix(CohereBias.maxPhrases)
        for (phraseIndex, item) in capped.enumerated() {
            let mask = bitMask(phraseIndex: phraseIndex)
            for sequence in item.spellings where !sequence.isEmpty {
                let schedule = cumulativeBonuses(
                    tokenCount: sequence.count,
                    phraseUTF8Bytes: item.utf8Bytes,
                    bias: bias
                )
                var current = root
                current.phraseMask |= mask
                for (depth, token) in sequence.enumerated() {
                    let child = current.children[token] ?? {
                        let created = BuilderNode(tokenID: token)
                        current.children[token] = created
                        return created
                    }()
                    child.phraseMask |= mask
                    if schedule[depth] > child.cumBonus {
                        child.cumBonus = schedule[depth]
                    }
                    if depth == sequence.count - 1 {
                        child.terminalMask |= mask
                    }
                    current = child
                }
            }
        }

        guard !root.children.isEmpty else {
            return CohereBiasTree(nodes: [], phraseCount: 0, eosTokenID: eosTokenID, cooldownSteps: bias.cooldown)
        }

        var queue: [(node: BuilderNode, lastTerminalBonus: Float)] = [(root, 0)]
        var flatNodes: [CohereBiasNodeGPU] = []
        var cursor = 0
        while cursor < queue.count {
            let (node, parentLastTerminal) = queue[cursor]
            let sortedChildren = node.children.values.sorted { $0.tokenID < $1.tokenID }
            let childStart = sortedChildren.isEmpty ? 0 : queue.count
            let isTerminal = node.terminalMask != .zero
            let lastTerminal = isTerminal ? node.cumBonus : parentLastTerminal
            for child in sortedChildren {
                if child.cumBonus < node.cumBonus {
                    child.cumBonus = node.cumBonus
                }
                queue.append((child, lastTerminal))
            }
            let packed = UInt32(node.tokenID & 0xFFFF) | (UInt32(sortedChildren.count & 0xFFFF) << 16)
            flatNodes.append(CohereBiasNodeGPU(
                tokenAndCount: packed,
                childStart: UInt32(childStart),
                cumBonus: node.cumBonus,
                lastTerminalBonus: lastTerminal,
                phraseMask: node.phraseMask,
                terminalMask: node.terminalMask
            ))
            cursor += 1
        }

        return CohereBiasTree(
            nodes: flatNodes,
            phraseCount: capped.count,
            eosTokenID: eosTokenID,
            cooldownSteps: bias.cooldown
        )
    }

    private static func bitMask(phraseIndex: Int) -> SIMD4<UInt32> {
        var mask = SIMD4<UInt32>.zero
        let word = phraseIndex / 32
        let bit = UInt32(1) << UInt32(phraseIndex % 32)
        mask[word] = bit
        return mask
    }
}

// MARK: - GPU Buffer Wrapper

/// Uploaded GPU representation of a compiled `CohereBiasTree`.
final class CohereBiasGPUTree: @unchecked Sendable {
    let tree: CohereBiasTree
    let nodesBuffer: MTLBuffer

    init(tree: CohereBiasTree, device: MTLDevice) throws {
        precondition(!tree.isEmpty, "CohereBiasGPUTree requires a non-empty tree")
        let byteLength = max(tree.nodes.count * MemoryLayout<CohereBiasNodeGPU>.stride, 256)
        guard let buffer = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
            throw CohereError.bufferAllocationFailed(byteLength)
        }
        tree.nodes.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(buffer.contents(), base, raw.count)
            }
        }
        self.tree = tree
        self.nodesBuffer = buffer
    }
}

// MARK: - CPU Reference Stepper (Mirrors cohere_dec_bias_step)

/// CPU reference implementation of `cohere_dec_bias_step`, used for unit testing and
/// GPU-vs-CPU parity checks.
struct CohereBiasStepper: Sendable {
    let tree: CohereBiasTree
    private(set) var currentStep: UInt32 = 0
    private(set) var activeNodes: [Int] = []
    private(set) var cooldownUntil: [UInt32] = Array(repeating: 0, count: CohereBiasTree.maxPhrasesCapacity)

    init(tree: CohereBiasTree) {
        self.tree = tree
    }

    /// Advances state by `chosenToken` (`nil` for the initial prefill step) and returns the
    /// sorted sparse `(token, bonus)` bias list for the upcoming argmax.
    mutating func step(chosenToken: Int?) -> [CohereBiasEntryGPU] {
        guard !tree.isEmpty else { return [] }
        let nodes = tree.nodes
        let preActive = activeMask(at: currentStep)
        var nextActive: [Int] = []

        let root = nodes[0]
        let rootStart = Int(root.childStart)
        let rootChildrenEnd = rootStart + root.childCount

        if let chosen = chosenToken {
            currentStep += 1
            var completed = SIMD4<UInt32>.zero
            var advancedPhrases = SIMD4<UInt32>.zero
            var abandonedPhrases = SIMD4<UInt32>.zero

            for nodeIdx in activeNodes.prefix(CohereBiasTree.maxActiveNodes) {
                if let childIdx = findChild(of: nodeIdx, token: chosen) {
                    let child = nodes[childIdx]
                    if hasIntersection(child.phraseMask, preActive) {
                        completed |= (child.terminalMask & preActive)
                        advancedPhrases |= (child.phraseMask & preActive)
                        if !nextActive.contains(childIdx), nextActive.count < CohereBiasTree.maxActiveNodes {
                            nextActive.append(childIdx)
                        }
                    }
                } else {
                    let prevNode = nodes[nodeIdx]
                    let isNonTerminal = prevNode.terminalMask == .zero
                    let isDeep = nodeIdx >= rootChildrenEnd
                    let isRepeat = prevNode.tokenID == chosen
                    if isNonTerminal && (isDeep || isRepeat) {
                        abandonedPhrases |= (prevNode.phraseMask & preActive)
                    }
                }
            }

            let abandonedCooldown = abandonedPhrases & ~advancedPhrases
            let rootEligible = preActive & ~(completed | abandonedCooldown)
            if let rootChild = findChild(of: 0, token: chosen) {
                let child = nodes[rootChild]
                if hasIntersection(child.phraseMask, rootEligible) {
                    completed |= (child.terminalMask & rootEligible)
                    if !nextActive.contains(rootChild), nextActive.count < CohereBiasTree.maxActiveNodes {
                        nextActive.append(rootChild)
                    }
                }
            }

            let allCooldown = completed | abandonedCooldown
            if tree.cooldownSteps > 0, allCooldown != .zero {
                for w in 0 ..< 4 {
                    var bits = allCooldown[w]
                    while bits != 0 {
                        let bit = bits.trailingZeroBitCount
                        let phraseIdx = w * 32 + bit
                        cooldownUntil[phraseIdx] = currentStep + UInt32(tree.cooldownSteps)
                        bits &= bits - 1
                    }
                }
            }
        }

        let mask = activeMask(at: currentStep)
        activeNodes = nextActive.filter { idx in
            let node = nodes[idx]
            return node.childCount > 0 && hasIntersection(node.phraseMask, mask)
        }

        var entries: [CohereBiasEntryGPU] = []
        var maxBonus: Float = 0

        for i in 0 ..< root.childCount {
            let child = nodes[rootStart + i]
            if hasIntersection(child.phraseMask, mask), child.cumBonus > 0 {
                if entries.count < CohereBiasTree.maxBiasEntries {
                    entries.append(CohereBiasEntryGPU(token: UInt32(child.tokenID), bonus: child.cumBonus))
                }
            }
        }

        for nodeIdx in activeNodes {
            let parent = nodes[nodeIdx]
            let start = Int(parent.childStart)
            for i in 0 ..< parent.childCount {
                let child = nodes[start + i]
                if hasIntersection(child.phraseMask, mask) {
                    let bonus = child.cumBonus - parent.lastTerminalBonus
                    if bonus > 0 {
                        upsertSorted(&entries, token: UInt32(child.tokenID), bonus: bonus)
                        maxBonus = max(maxBonus, bonus)
                    }
                }
            }
        }

        if maxBonus > 0 {
            upsertSorted(&entries, token: UInt32(tree.eosTokenID), bonus: maxBonus)
        }

        return entries
    }

    private func activeMask(at step: UInt32) -> SIMD4<UInt32> {
        var mask = SIMD4<UInt32>.zero
        for w in 0 ..< 4 {
            var word: UInt32 = 0
            for b in 0 ..< 32 {
                if cooldownUntil[w * 32 + b] <= step {
                    word |= (UInt32(1) << UInt32(b))
                }
            }
            mask[w] = word
        }
        return mask
    }

    private func hasIntersection(_ a: SIMD4<UInt32>, _ b: SIMD4<UInt32>) -> Bool {
        (a & b) != .zero
    }

    private func findChild(of nodeIndex: Int, token: Int) -> Int? {
        let node = tree.nodes[nodeIndex]
        let count = node.childCount
        guard count > 0 else { return nil }
        var lo = Int(node.childStart)
        var hi = lo + count
        while lo < hi {
            let mid = (lo + hi) >> 1
            let midTok = tree.nodes[mid].tokenID
            if midTok < token {
                lo = mid + 1
            } else if midTok > token {
                hi = mid
            } else {
                return mid
            }
        }
        return nil
    }

    private func upsertSorted(_ entries: inout [CohereBiasEntryGPU], token: UInt32, bonus: Float) {
        guard bonus > 0 else { return }
        var lo = 0
        var hi = entries.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if entries[mid].token < token {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        if lo < entries.count, entries[lo].token == token {
            entries[lo].bonus = max(entries[lo].bonus, bonus)
            return
        }
        guard entries.count < CohereBiasTree.maxBiasEntries else { return }
        entries.insert(CohereBiasEntryGPU(token: token, bonus: bonus), at: lo)
    }
}
