import Foundation
import Metal
import Testing
@testable import CohereKit

@Suite("Cohere decoder biasing")
struct CohereBiasTests {
    // MARK: - Synthetic BPE Tokenizer Fixture

    /// Minimal SentencePiece-style BPE tokenizer matching Cohere's normalizer pipeline
    /// (`Prepend("▁")` + `Replace(" " -> "▁")`).
    private static func makeSyntheticTokenizer() throws -> CohereTokenizer {
        let vocabTokens: [String] = [
            "<unk>",       // 0
            "<pad>",       // 1
            "<|bos|>",     // 2
            "<|endoftext|>", // 3 (EOS)
            "▁",           // 4
            "O", "p", "i", "o", "T", "t", "a", "l", "s", "c", "e", "P", "R", "r", "x",
            "S", "w", "f", "U", "I", "u", "n", "d", "k", "-", "g",
            "▁O", "pp", "▁opp",
            "▁T", "▁t", "il", "ils", "ale", "▁ta",
            "▁P", "▁pi", "pi",
            "▁Re", "▁re", "ex",
            "▁Sw", "ift", "▁sw",
            "▁C", "la", "ude", "▁Code", "ode", "▁c", "▁code",
        ]
        var fullVocab: [String: Int] = [:]
        for (idx, tok) in vocabTokens.enumerated() {
            fullVocab[tok] = idx
        }
        var nextID = vocabTokens.count
        func ensure(_ piece: String) {
            if fullVocab[piece] == nil {
                fullVocab[piece] = nextID
                nextID += 1
            }
        }
        let mergePairs: [(String, String)] = [
            ("▁", "O"),
            ("p", "p"),
            ("▁", "o"),
            ("▁o", "pp"),
            ("▁", "T"),
            ("▁", "t"),
            ("▁t", "a"),
            ("i", "l"),
            ("il", "s"),
            ("a", "l"),
            ("al", "e"),
            ("▁", "P"),
            ("▁", "p"),
            ("▁p", "i"),
            ("p", "i"),
            ("▁", "R"),
            ("▁R", "e"),
            ("▁", "r"),
            ("▁r", "e"),
            ("e", "x"),
            ("▁", "S"),
            ("▁S", "w"),
            ("▁", "s"),
            ("▁s", "w"),
            ("i", "f"),
            ("if", "t"),
        ]
        for (l, r) in mergePairs {
            ensure(l)
            ensure(r)
            ensure(l + r)
        }

        let jsonObj: [String: Any] = [
            "added_tokens": [
                ["id": 3, "content": "<|endoftext|>", "special": true],
            ],
            "normalizer": [
                "type": "Sequence",
                "normalizers": [
                    ["type": "Prepend", "prepend": "▁"],
                    ["type": "Replace", "pattern": ["String": " "], "content": "▁"],
                ],
            ],
            "model": [
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": false,
                "fuse_unk": false,
                "ignore_merges": false,
                "vocab": fullVocab,
                "merges": mergePairs.map { [$0.0, $0.1] },
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: jsonObj)
        return try CohereTokenizer(tokenizerJSON: data, processorConfigJSON: nil)
    }

    // MARK: - Struct Layout & Limits

    @Test func gpuStructLayoutsMatchMetal() {
        #expect(MemoryLayout<CohereBiasNodeGPU>.stride == 48)
        #expect(MemoryLayout<CohereBiasNodeGPU>.alignment == 16)
        #expect(MemoryLayout<CohereBiasNodeGPU>.offset(of: \.tokenAndCount) == 0)
        #expect(MemoryLayout<CohereBiasNodeGPU>.offset(of: \.childStart) == 4)
        #expect(MemoryLayout<CohereBiasNodeGPU>.offset(of: \.cumBonus) == 8)
        #expect(MemoryLayout<CohereBiasNodeGPU>.offset(of: \.lastTerminalBonus) == 12)
        #expect(MemoryLayout<CohereBiasNodeGPU>.offset(of: \.phraseMask) == 16)
        #expect(MemoryLayout<CohereBiasNodeGPU>.offset(of: \.terminalMask) == 32)
        #expect(MemoryLayout<CohereBiasParamsGPU>.stride == 16)
        #expect(MemoryLayout<CohereBiasEntryGPU>.stride == 8)
        #expect(MemoryLayout<CohereBiasListHeaderGPU>.stride == 8)
        #expect(CohereBiasTree.gpuStateBytes == 776)
    }

    @Test func sanitizedPhrasesEnforcesLimitsAndWeightZeroIsInactive() {
        // Deduplicates, trims, drops empty, enforces <= 100 phrases.
        let many = ["  Oppi  ", "", "Oppi", "  \n"] + (0 ..< 150).map { "Term\($0)" }
        let bias = CohereBias(phrases: many, weight: 2.0)
        let sanitized = bias.sanitizedPhrases()
        #expect(sanitized.count == CohereBias.maxPhrases)
        #expect(sanitized.first == "Oppi")
        #expect(sanitized[1] == "Term0")

        // Enforces <= 8192 UTF-8 bytes.
        let bigPhrase = String(repeating: "a", count: 1_000)
        let bigList = (0 ..< 20).map { "\(bigPhrase)\($0)" }
        let bigSanitized = CohereBias(phrases: bigList).sanitizedPhrases()
        #expect(bigSanitized.count == 8)
        #expect(bigSanitized.reduce(0) { $0 + $1.utf8.count } <= CohereBias.maxUTF8Bytes)

        // Weight 0, negative weight, budget 0, or empty phrases are inactive.
        #expect(!CohereBias(phrases: ["Oppi"], weight: 0).isActive)
        #expect(!CohereBias(phrases: ["Oppi"], weight: -1).isActive)
        #expect(!CohereBias(phrases: ["Oppi"], weight: 2, budget: 0).isActive)
        #expect(!CohereBias(phrases: ["   ", ""], weight: 2).isActive)
        #expect(CohereBias(phrases: ["Oppi"], weight: 2).isActive)
    }

    // MARK: - Spellings & Tree Building

    @Test func spellingsIncludeWordStartCapitalisedLowercaseAndWrittenForms() throws {
        let tokenizer = try Self.makeSyntheticTokenizer()

        // Lowercase written input "tailscale" produces:
        //   word-start written/lower ("▁tailscale"), word-start capitalised ("▁Tailscale"), bare written ("tailscale").
        let tailscaleSpellings = CohereBiasTree.spellings(for: "tailscale", tokenizer: tokenizer, eosTokenID: 3)
        let tailscalePieces = tailscaleSpellings.map { ids in
            ids.compactMap { tokenizer.token(for: $0) }
        }
        #expect(tailscalePieces.contains(["▁ta", "ils", "c", "ale"]))
        #expect(tailscalePieces.contains(["▁T", "a", "ils", "c", "ale"]))
        #expect(tailscalePieces.contains(["t", "a", "ils", "c", "ale"]))
        #expect(tailscalePieces.count == 3)

        // Capitalised written input "Oppi" produces:
        //   word-start written/cap ("▁Oppi"), word-start lowercase ("▁oppi"), bare written ("Oppi").
        let oppiSpellings = CohereBiasTree.spellings(for: "Oppi", tokenizer: tokenizer, eosTokenID: 3)
        let oppiPieces = oppiSpellings.map { ids in
            ids.compactMap { tokenizer.token(for: $0) }
        }
        #expect(oppiPieces.contains(["▁O", "pp", "i"]))
        #expect(oppiPieces.contains(["▁opp", "i"]))
        #expect(oppiPieces.contains(["O", "pp", "i"]))
        #expect(oppiPieces.count == 3)

        // Special tokens like EOS are excluded.
        #expect(CohereBiasTree.spellings(for: "<|endoftext|>", tokenizer: tokenizer, eosTokenID: 3).isEmpty)

        // Build tree and verify sorted children and monotonic cumBonus.
        let bias = CohereBias(phrases: ["Oppi", "tailscale", "Pi", "Rex"], weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 8)
        let tree = CohereBiasTree.build(bias: bias, tokenizer: tokenizer, eosTokenID: 3)
        #expect(!tree.isEmpty)
        for node in tree.nodes where node.childCount > 0 {
            let start = Int(node.childStart)
            let children = Array(tree.nodes[start ..< start + node.childCount])
            let tokenIDs = children.map(\.tokenID)
            #expect(tokenIDs == tokenIDs.sorted())
            for child in children {
                #expect(child.cumBonus >= node.cumBonus)
            }
        }
    }

    // MARK: - Bonus, Cap, Short Phrase, Retreat, Cooldown, and EOS Math

    @Test func bonusBudgetFirstTokenCapAndShortPhraseScaling() {
        let bias = CohereBias(phrases: ["placeholder"], weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 8)

        // Normal 4+ byte phrase (e.g. "Oppi", 3 tokens): budget = 4.0, firstCap = 1.0.
        let oppi = CohereBiasTree.cumulativeBonuses(tokenCount: 3, phraseUTF8Bytes: 4, bias: bias)
        #expect(oppi.count == 3)
        #expect(abs(oppi[0] - 1.0) < 1e-5)
        #expect(abs(oppi[1] - 2.5) < 1e-5)
        #expect(abs(oppi[2] - 4.0) < 1e-5)

        // Longer 5-token phrase (e.g. "Tailscale"): uniform 4.0 / 5 = 0.8 <= 1.0 firstCap.
        let tailscale = CohereBiasTree.cumulativeBonuses(tokenCount: 5, phraseUTF8Bytes: 9, bias: bias)
        #expect(tailscale.count == 5)
        #expect(abs(tailscale[0] - 0.8) < 1e-5)
        #expect(abs(tailscale[4] - 4.0) < 1e-5)

        // Short 3-byte phrase ("Rex", 2 tokens): scale = 0.75 -> budget = 3.0, firstCap = 0.75.
        let rex = CohereBiasTree.cumulativeBonuses(tokenCount: 2, phraseUTF8Bytes: 3, bias: bias)
        #expect(abs(rex[0] - 0.75) < 1e-5)
        #expect(abs(rex[1] - 3.0) < 1e-5)

        // Short 2-byte phrase ("Pi", 2 tokens): scale = 0.5 -> budget = 2.0, firstCap = 0.5.
        let piTwo = CohereBiasTree.cumulativeBonuses(tokenCount: 2, phraseUTF8Bytes: 2, bias: bias)
        #expect(abs(piTwo[0] - 0.5) < 1e-5)
        #expect(abs(piTwo[1] - 2.0) < 1e-5)

        // Single-token short phrase ("▁pi", 2 bytes): capped at firstCap = 0.5, NOT full budget 2.0.
        let piOne = CohereBiasTree.cumulativeBonuses(tokenCount: 1, phraseUTF8Bytes: 2, bias: bias)
        #expect(abs(piOne[0] - 0.5) < 1e-5)

        // Ordering: Pi < Rex < Oppi == Tailscale.
        #expect(piTwo[0] < rex[0] && rex[0] < oppi[0])
        #expect(piTwo.last! < rex.last! && rex.last! < oppi.last!)
        #expect(abs(oppi.last! - tailscale.last!) < 1e-5)
    }

    @Test func retreatCooldownPrefixCompletionAndEOSRulesOnCPUReference() {
        let eos = 3
        let bias = CohereBias(phrases: ["p0", "p1"], weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 3)
        // Phrase 0 ("Tailscale"-like, 4+ bytes): spelling A = [10, 20, 30], spelling B = [11, 20, 30]
        // Phrase 1 (shared prefix token 10, 4+ bytes): [10, 40]
        let tree = CohereBiasTree.buildFromTokenSequences(
            phraseSequences: [
                (utf8Bytes: 9, spellings: [[10, 20, 30], [11, 20, 30]]),
                (utf8Bytes: 6, spellings: [[10, 40]]),
            ],
            bias: bias,
            eosTokenID: eos
        )

        var stepper = CohereBiasStepper(tree: tree)

        // Step 0 (prefill): root children 10 (1.0), 11 (1.0); no EOS at the root
        // without an active partial match.
        let s0 = stepper.step(chosenToken: nil)
        #expect(s0 == [
            CohereBiasEntryGPU(token: 10, bonus: 1.0),
            CohereBiasEntryGPU(token: 11, bonus: 1.0),
        ])

        // Step 1: choose 10 -> active node(10) has children 20 (cum=2.5) and 40 (cum=4.0).
        // Shifted bonuses reflect retreat penalty (-1.0 on leaving node(10)):
        // 20 gets 2.5 (1.5 delta + 1.0 avoided retreat), 40 gets 4.0 (3.0 delta + 1.0 avoided retreat),
        // root children 10/11 get 1.0, and EOS gets max = 4.0 so decoder isn't pushed into continuing.
        let s1 = stepper.step(chosenToken: 10)
        #expect(s1 == [
            CohereBiasEntryGPU(token: 3, bonus: 4.0),
            CohereBiasEntryGPU(token: 10, bonus: 1.0),
            CohereBiasEntryGPU(token: 11, bonus: 1.0),
            CohereBiasEntryGPU(token: 20, bonus: 2.5),
            CohereBiasEntryGPU(token: 40, bonus: 4.0),
        ])

        // Step 2: retreat by choosing unrelated token 99 -> active set empties, back to root
        // bonuses; EOS is unbonused again.
        let s2 = stepper.step(chosenToken: 99)
        #expect(s2 == [
            CohereBiasEntryGPU(token: 10, bonus: 1.0),
            CohereBiasEntryGPU(token: 11, bonus: 1.0),
        ])

        // Steps 3..5: complete phrase 0 via [10, 20, 30].
        _ = stepper.step(chosenToken: 10)
        let s4 = stepper.step(chosenToken: 20)
        #expect(s4.first(where: { $0.token == 30 })?.bonus == 4.0)
        #expect(s4.first(where: { $0.token == UInt32(eos) })?.bonus == 4.0)

        // Completing token 30 triggers cooldown=3 on ALL spellings of phrase 0 (11 is gone, 20 won't fire),
        // while phrase 1 (starting with shared token 10) stays active!
        let s5 = stepper.step(chosenToken: 30) // step = 5, phrase 0 cooldown_until = 8
        #expect(s5 == [
            CohereBiasEntryGPU(token: 10, bonus: 1.0),
        ])

        // Step 6: choose 10 while phrase 0 is on cooldown -> only phrase 1's child 40 is emitted, NOT 20!
        let s6 = stepper.step(chosenToken: 10)
        #expect(s6.first(where: { $0.token == 20 }) == nil)
        #expect(s6.first(where: { $0.token == 40 })?.bonus == 4.0)
        // With an active partial match (node 10), EOS gets the best active-child bonus.
        #expect(s6.first(where: { $0.token == UInt32(eos) })?.bonus == 4.0)

        // Step 7: choose 40 -> completes phrase 1 (cooldown_until = 10). Now BOTH phrases are on cooldown!
        // With no active phrases, bias list is empty (EOS is not boosted either).
        let s7 = stepper.step(chosenToken: 40)
        #expect(s7.isEmpty)

        // Step 8: phrase 0's cooldown (until 8) expires! Both spellings 10 and 11 return,
        // still without a root-level EOS bonus.
        let s8 = stepper.step(chosenToken: 99)
        #expect(s8 == [
            CohereBiasEntryGPU(token: 10, bonus: 1.0),
            CohereBiasEntryGPU(token: 11, bonus: 1.0),
        ])

        // Deep partial match abandonment ([10, 20] -> 10) triggers cooldown on phrase 0
        // so partial-match loops ("herd herd...") cannot happen.
        _ = stepper.step(chosenToken: 10) // depth 1
        _ = stepper.step(chosenToken: 20) // depth 2 (only phrase 0)
        let afterAbandon = stepper.step(chosenToken: 10) // abandons depth-2 [10, 20], tries to restart 10
        // Phrase 0 is now on cooldown (11 gone, 20 gone), while phrase 1 (step 10 -> 40) stays active!
        #expect(afterAbandon.first(where: { $0.token == 11 }) == nil)
        #expect(afterAbandon.first(where: { $0.token == 20 }) == nil)
    }

    @Test func eosBonusComesOnlyFromActivePartialMatchChildren() {
        let eos = 3
        let bias = CohereBias(phrases: ["Term"], weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 0)
        let tree = CohereBiasTree.buildFromTokenSequences(
            phraseSequences: [(utf8Bytes: 6, spellings: [[10, 20, 30]])],
            bias: bias,
            eosTokenID: eos
        )
        var stepper = CohereBiasStepper(tree: tree)

        // At the root with no partial match, EOS gets no bonus.
        let root = stepper.step(chosenToken: nil)
        #expect(root.contains(where: { $0.token == UInt32(eos) }) == false)
        #expect(root.map(\.token) == [10])

        // A partial match offers EOS the maximum bonus among active children only.
        let deep = stepper.step(chosenToken: 10)
        let bestActive = deep.filter { $0.token != UInt32(eos) }.map(\.bonus).max() ?? 0
        #expect(bestActive > 0)
        #expect(deep.first(where: { $0.token == UInt32(eos) })?.bonus == bestActive)

        // Back at the root after abandoning the match, EOS is unbonused again.
        let back = stepper.step(chosenToken: 99)
        #expect(back.contains(where: { $0.token == UInt32(eos) }) == false)
    }

    @Test func terminalNodeLocksInBonusSoPrefixExtensionOnlyAddsRemainingDelta() {
        let eos = 3
        let bias = CohereBias(phrases: ["ab", "abc"], weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 0)
        // Phrase 0 ("ab", 2 bytes -> budget 2.0, firstCap 0.5): [10, 20] -> cum [0.5, 2.0]
        // Phrase 1 ("abcd", 4 bytes -> budget 4.0, firstCap 1.0): [10, 20, 30] -> cum [1.0, 2.5, 4.0]
        let tree = CohereBiasTree.buildFromTokenSequences(
            phraseSequences: [
                (utf8Bytes: 2, spellings: [[10, 20]]),
                (utf8Bytes: 4, spellings: [[10, 20, 30]]),
            ],
            bias: bias,
            eosTokenID: eos
        )
        var stepper = CohereBiasStepper(tree: tree)
        _ = stepper.step(chosenToken: nil)
        _ = stepper.step(chosenToken: 10)
        // Token 20 terminates phrase 0 (cumBonus = 2.5, lastTerminalBonus = 2.5).
        // Continuing to token 30 should add only (4.0 - 2.5 = 1.5), NOT 4.0!
        let afterTerminal = stepper.step(chosenToken: 20)
        let bonus30 = afterTerminal.first(where: { $0.token == 30 })?.bonus
        #expect(bonus30 != nil)
        #expect(abs((bonus30 ?? 0) - 1.5) < 1e-5)
    }

    // MARK: - GPU Parity Tests (Bias Step Kernel + Both Argmax Variants + Weight 0)

    @available(macOS 26, iOS 26, *)
    @Test func gpuBiasStepAndBothArgmaxVariantsMatchCPUReference() throws {
        guard CohereDeviceSupport.current().metal4 else { return }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let library = try device.makeLibrary(URL: try CohereKit.metallibURL())
        #expect(library.functionNames.contains("cohere_dec_bias_step"))

        let hiddenSize = 1024
        let vocabSize = 64 // multiple of argmaxSimdgroups (8)
        let eos = 3
        let eps: Float = 2.44140625e-10

        func makeArgmaxPSO(scoring: Bool, biased: Bool) throws -> MTLComputePipelineState {
            let cv = MTLFunctionConstantValues()
            var k = Int32(hiddenSize)
            var n = Int32(vocabSize)
            var e = eps
            cv.setConstantValue(&k, type: .int, index: 0)
            cv.setConstantValue(&n, type: .int, index: 1)
            cv.setConstantValue(&e, type: .float, index: 8)
            if scoring {
                var s = true
                cv.setConstantValue(&s, type: .bool, index: 10)
            }
            if biased {
                var b = true
                cv.setConstantValue(&b, type: .bool, index: 11)
            }
            let fn = try library.makeFunction(name: "cohere_dec_norm_matvec_argmax_q8", constantValues: cv)
            return try device.makeComputePipelineState(function: fn)
        }

        let biasStepFn = try #require(library.makeFunction(name: "cohere_dec_bias_step"))
        let biasStepPSO = try device.makeComputePipelineState(function: biasStepFn)
        let argmaxPlainPSO = try makeArgmaxPSO(scoring: false, biased: false)
        let argmaxBiasPSO = try makeArgmaxPSO(scoring: false, biased: true)
        let argmaxScoreBiasPSO = try makeArgmaxPSO(scoring: true, biased: true)

        // Build a synthetic LM head where x = all 1s, norm_w = all 1s (so inv = 1.0),
        // and each row `r` has constant weight such that `logit[r] = targetLogits[r]`.
        // Use non-unit x = 2.0 (so inv = 0.5) to specifically verify RMS scaling before adding bias!
        let xValue: Float = 2.0
        let xBF16 = [UInt16](repeating: CohereBFloat16.fromFloat(xValue), count: hiddenSize)
        let normWBF16 = [UInt16](repeating: CohereBFloat16.fromFloat(1.0), count: hiddenSize)
        let expectedInv = 1.0 / sqrt(xValue * xValue + eps) // ~0.5

        func makeWeightBuffers(targetLogits: [Float]) -> (wq: MTLBuffer, scales: MTLBuffer, rawAcc: [Float], exactUnbiasedLogits: [Float]) {
            // Each row has all int8 weights = 1, dot with (x * norm_w) = hiddenSize * xValue = 2048.
            // Row scale = targetLogit / hiddenSize, so acc = hiddenSize * xValue * scale.
            let wqBytes = [Int8](repeating: 1, count: vocabSize * hiddenSize)
            var scales = [Float](repeating: 0, count: vocabSize)
            var rawAcc = [Float](repeating: 0, count: vocabSize)
            var exactLogits = [Float](repeating: 0, count: vocabSize)
            for r in 0 ..< vocabSize {
                let scale = targetLogits[r] / Float(hiddenSize)
                scales[r] = scale
                let acc = Float(hiddenSize) * xValue * scale
                rawAcc[r] = acc
                let rounded = CohereBFloat16.toFloat(CohereBFloat16.fromFloat(acc))
                exactLogits[r] = rounded * expectedInv
            }
            let wBuf = device.makeBuffer(bytes: wqBytes, length: wqBytes.count, options: .storageModeShared)!
            let sBuf = device.makeBuffer(bytes: scales, length: scales.count * 4, options: .storageModeShared)!
            return (wBuf, sBuf, rawAcc, exactLogits)
        }

        // Phrase 0: [10, 20, 30] (4+ bytes, w=2, B=2 -> cum [1.0, 2.5, 4.0], cooldown=2)
        // Phrase 1: [10, 40] (4+ bytes, cum [1.0, 4.0])
        let bias = CohereBias(phrases: ["p0", "p1"], weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 2)
        let tree = CohereBiasTree.buildFromTokenSequences(
            phraseSequences: [
                (utf8Bytes: 6, spellings: [[10, 20, 30]]),
                (utf8Bytes: 6, spellings: [[10, 40]]),
            ],
            bias: bias,
            eosTokenID: eos
        )
        let gpuTree = try CohereBiasGPUTree(tree: tree, device: device)

        // 7-step synthetic logit sequence testing:
        // Step 0: token 10 (5.4) beats token 15 (6.0) thanks to +1.0 bias (6.4 > 6.0) -> enters [10]
        // Step 1: token 20 (4.5) beats token 15 (6.0) thanks to +2.5 bias (7.0 > 6.0) -> enters [10, 20]
        // Step 2: token 30 (3.0) beats token 15 (6.0) thanks to +4.0 bias (7.0 > 6.0) -> completes phrase 0 (cooldown=2)
        // Step 3: phrase 0 is on cooldown; token 15 (6.0) beats token 10 (5.4 + 1.0? wait: phrase 1 still boosts 10 by +1.0 -> 10 wins!)
        // Step 4: phrase 0 STILL on cooldown -> token 20 gets NO bias (4.5 < 6.0), so token 15 (6.0) wins (retreat)!
        // Step 5: phrase 0 cooldown expired; token 10 (5.4) beats 15 (6.0) -> enters [10]
        // Step 6: EOS (5.5) vs token 40 (5.0): EOS gets max bonus (+4.0 -> 9.5) and beats token 40 (5.0 + 4.0 = 9.0)!
        let stepTargets: [[Float]] = (0 ..< 7).map { step in
            var logits = [Float](repeating: -2.0, count: vocabSize)
            logits[15] = 6.0
            switch step {
            case 0: logits[10] = 5.4
            case 1: logits[20] = 4.5
            case 2: logits[30] = 3.0
            case 3: logits[10] = 5.4
            case 4: logits[20] = 4.5
            case 5: logits[10] = 5.4
            case 6:
                logits[15] = 2.0
                logits[40] = 5.0
                logits[eos] = 5.5
            default: break
            }
            return logits
        }

        // Also test suppression: suppress token 15? No, suppress token 50 and verify it never wins even with huge logit.
        var suppressedBytes = [UInt8](repeating: 0, count: vocabSize)
        suppressedBytes[50] = 1
        let suppressedBuf = device.makeBuffer(bytes: suppressedBytes, length: vocabSize, options: .storageModeShared)!
        let xBuf = device.makeBuffer(bytes: xBF16, length: xBF16.count * 2, options: .storageModeShared)!
        let normWBuf = device.makeBuffer(bytes: normWBF16, length: normWBF16.count * 2, options: .storageModeShared)!

        let stateBuf = device.makeBuffer(length: CohereBiasTree.gpuStateBytes, options: .storageModeShared)!
        let headerBuf = device.makeBuffer(length: 256, options: .storageModeShared)!
        let entriesBuf = device.makeBuffer(
            length: CohereBiasTree.maxBiasEntries * MemoryLayout<CohereBiasEntryGPU>.stride,
            options: .storageModeShared
        )!
        let tokensBuf = device.makeBuffer(length: 16 * 16, options: .storageModeShared)!
        let scoreGroups = vocabSize / 8
        let scorePartialsBuf = device.makeBuffer(
            length: scoreGroups * MemoryLayout<SIMD4<Float>>.stride,
            options: .storageModeShared
        )!
        let unbiasedBuf = device.makeBuffer(length: vocabSize * 4, options: .storageModeShared)!

        for scoring in [false, true] {
            memset(stateBuf.contents(), 0, CohereBiasTree.gpuStateBytes)
            memset(tokensBuf.contents(), 0, tokensBuf.length)
            var cpuStepper = CohereBiasStepper(tree: tree)
            var gpuTokens: [Int] = []
            var cpuTokens: [Int] = []
            var gpuLogProbs: [Float] = []
            var cpuUnbiasedLogProbs: [Float] = []

            for step in 0 ..< stepTargets.count {
                var targets = stepTargets[step]
                targets[50] = 20.0 // suppressed row with huge logit
                let (wBuf, sBuf, rawAcc, _) = makeWeightBuffers(targetLogits: targets)

                // CPU reference step: bias added in accumulator units before one bf16 rounding.
                let cpuEntries = cpuStepper.step(chosenToken: step == 0 ? nil : cpuTokens.last)
                var bestToken = -1
                var bestScore: Float = -.infinity
                for r in 0 ..< vocabSize where suppressedBytes[r] == 0 {
                    var accValue = rawAcc[r]
                    if let entry = cpuEntries.first(where: { Int($0.token) == r }), entry.bonus != 0 {
                        accValue += entry.bonus / expectedInv
                    }
                    let ranked = CohereBFloat16.toFloat(CohereBFloat16.fromFloat(accValue))
                    if ranked > bestScore {
                        bestScore = ranked
                        bestToken = r
                    }
                }
                cpuTokens.append(bestToken)

                // GPU step: bias_step -> argmax
                guard let cmd = queue.makeCommandBuffer(),
                      let enc = cmd.makeComputeCommandEncoder()
                else {
                    Issue.record("failed to create Metal command buffer")
                    return
                }
                var params = CohereBiasParamsGPU(
                    eosTokenID: UInt32(eos),
                    cooldownSteps: UInt32(tree.cooldownSteps),
                    hasInputToken: step == 0 ? 0 : 1,
                    maxEntries: UInt32(CohereBiasTree.maxBiasEntries)
                )
                enc.setComputePipelineState(biasStepPSO)
                enc.setBuffer(gpuTree.nodesBuffer, offset: 0, index: 0)
                enc.setBuffer(stateBuf, offset: 0, index: 1)
                enc.setBuffer(tokensBuf, offset: max(0, step - 1) * 16, index: 2)
                enc.setBuffer(headerBuf, offset: 0, index: 3)
                enc.setBuffer(entriesBuf, offset: 0, index: 4)
                enc.setBytes(&params, length: MemoryLayout<CohereBiasParamsGPU>.stride, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                )

                enc.setComputePipelineState(scoring ? argmaxScoreBiasPSO : argmaxBiasPSO)
                enc.setBuffer(wBuf, offset: 0, index: 0)
                enc.setBuffer(sBuf, offset: 0, index: 1)
                enc.setBuffer(xBuf, offset: 0, index: 2)
                enc.setBuffer(normWBuf, offset: 0, index: 3)
                enc.setBuffer(tokensBuf, offset: step * 16, index: 4)
                if scoring {
                    enc.setBuffer(scorePartialsBuf, offset: 0, index: 5)
                }
                enc.setBuffer(suppressedBuf, offset: 0, index: 6)
                enc.setBuffer(headerBuf, offset: 0, index: 7)
                enc.setBuffer(entriesBuf, offset: 0, index: 8)
                enc.setBuffer(unbiasedBuf, offset: 0, index: 9)
                enc.dispatchThreadgroups(
                    MTLSize(width: scoreGroups, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1)
                )
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                #expect(cmd.error == nil)

                // Compare emitted sparse bias list GPU vs CPU exact element-for-element!
                let gpuCount = Int(headerBuf.contents().load(as: CohereBiasListHeaderGPU.self).count)
                let gpuEntryPtr = entriesBuf.contents().assumingMemoryBound(to: CohereBiasEntryGPU.self)
                let gpuEntries = (0 ..< gpuCount).map { gpuEntryPtr[$0] }
                #expect(gpuEntries == cpuEntries)

                // Compare chosen token GPU vs CPU!
                let packed = tokensBuf.contents().load(fromByteOffset: step * 16, as: UInt32.self)
                let chosenToken = Int(0xFFFF - (packed & 0xFFFF))
                gpuTokens.append(chosenToken)
                #expect(chosenToken == bestToken)

                // Scored log-prob must be the unbiased log-softmax of the same chosen token,
                // even though the biased argmax picked it.
                if scoring {
                    let partials = scorePartialsBuf.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                    var maximum = -Float.infinity
                    var factor: Float = 0
                    for g in 0 ..< scoreGroups {
                        maximum = max(maximum, partials[g].x)
                        factor = max(factor, partials[g].z)
                    }
                    var sum: Float = 0
                    for g in 0 ..< scoreGroups where partials[g].x > -Float.infinity {
                        sum += partials[g].y * exp(partials[g].x - maximum)
                    }
                    let chosenUnbiasedLogit = unbiasedBuf.contents().assumingMemoryBound(to: Float.self)[chosenToken]
                    let gpuLogProb = chosenUnbiasedLogit - (maximum + log(sum))

                    var cpuUnbiased = [Float](repeating: -Float.infinity, count: vocabSize)
                    var cpuMax = -Float.infinity
                    for r in 0 ..< vocabSize where suppressedBytes[r] == 0 {
                        let rounded = CohereBFloat16.toFloat(CohereBFloat16.fromFloat(rawAcc[r])) * factor
                        cpuUnbiased[r] = rounded
                        cpuMax = max(cpuMax, rounded)
                    }
                    var cpuSum: Float = 0
                    for r in 0 ..< vocabSize where suppressedBytes[r] == 0 {
                        cpuSum += exp(cpuUnbiased[r] - cpuMax)
                    }
                    let cpuLogProb = cpuUnbiased[chosenToken] - (cpuMax + log(cpuSum))
                    #expect(gpuLogProb <= 0.001)
                    #expect(abs(gpuLogProb - cpuLogProb) < 1e-4)
                    gpuLogProbs.append(gpuLogProb)
                    cpuUnbiasedLogProbs.append(cpuLogProb)
                }
            }

            if scoring {
                let gpuMean = gpuLogProbs.reduce(0, +) / Float(gpuLogProbs.count)
                let cpuMean = cpuUnbiasedLogProbs.reduce(0, +) / Float(cpuUnbiasedLogProbs.count)
                #expect(abs(gpuMean - cpuMean) < 1e-4)
            }

            // Expected token trajectory proves biasing, cooldown, retreat, and EOS protection!
            #expect(gpuTokens == [10, 20, 30, 10, 15, 10, eos])
            #expect(cpuTokens == gpuTokens)
        }

        // Verify weight 0 / no-bias path produces identical tokens to plain argmax.
        let zeroBias = CohereBias(phrases: ["Oppi", "Tailscale"], weight: 0)
        #expect(!zeroBias.isActive)
        let tokenizer = try Self.makeSyntheticTokenizer()
        #expect(CohereBiasTree.build(bias: zeroBias, tokenizer: tokenizer, eosTokenID: eos).isEmpty)

        // Compare plain argmax (FC_BIAS = false) vs biased argmax with an empty bias list (count = 0).
        let (wBuf, sBuf, _, _) = makeWeightBuffers(targetLogits: stepTargets[0])
        let outPlain = device.makeBuffer(length: 256, options: .storageModeShared)!
        let outZeroBias = device.makeBuffer(length: 256, options: .storageModeShared)!
        memset(outPlain.contents(), 0, 256)
        memset(outZeroBias.contents(), 0, 256)
        headerBuf.contents().storeBytes(of: CohereBiasListHeaderGPU(count: 0), as: CohereBiasListHeaderGPU.self)

        guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            Issue.record("failed to create Metal command buffer")
            return
        }
        enc.setComputePipelineState(argmaxPlainPSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(sBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(normWBuf, offset: 0, index: 3)
        enc.setBuffer(outPlain, offset: 0, index: 4)
        enc.setBuffer(suppressedBuf, offset: 0, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: scoreGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1)
        )

        enc.setComputePipelineState(argmaxBiasPSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(sBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(normWBuf, offset: 0, index: 3)
        enc.setBuffer(outZeroBias, offset: 0, index: 4)
        enc.setBuffer(suppressedBuf, offset: 0, index: 6)
        enc.setBuffer(headerBuf, offset: 0, index: 7)
        enc.setBuffer(entriesBuf, offset: 0, index: 8)
        enc.setBuffer(unbiasedBuf, offset: 0, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: scoreGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let plainToken = Int(0xFFFF - (outPlain.contents().load(as: UInt32.self) & 0xFFFF))
        let zeroBiasToken = Int(0xFFFF - (outZeroBias.contents().load(as: UInt32.self) & 0xFFFF))
        #expect(plainToken == 15)
        #expect(zeroBiasToken == plainToken)
    }

    @available(macOS 26, iOS 26, *)
    @Test func gpuBiasedArgmaxSingleRoundParityWithNonPowerOfTwoInvAndUnbiasedScoring() throws {
        guard CohereDeviceSupport.current().metal4 else { return }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let library = try device.makeLibrary(URL: try CohereKit.metallibURL())

        let hiddenSize = 1024
        let vocabSize = 64
        let eps: Float = 2.44140625e-10
        // 1 / sqrt(9 + eps) is ~1/3, not representable as a power of two.
        let xValue: Float = 3.0
        let expectedInv = 1.0 / sqrt(xValue * xValue + eps)

        func makePSO(scoring: Bool, biased: Bool) throws -> MTLComputePipelineState {
            let cv = MTLFunctionConstantValues()
            var k = Int32(hiddenSize)
            var n = Int32(vocabSize)
            var e = eps
            cv.setConstantValue(&k, type: .int, index: 0)
            cv.setConstantValue(&n, type: .int, index: 1)
            cv.setConstantValue(&e, type: .float, index: 8)
            if scoring {
                var s = true
                cv.setConstantValue(&s, type: .bool, index: 10)
            }
            if biased {
                var b = true
                cv.setConstantValue(&b, type: .bool, index: 11)
            }
            let fn = try library.makeFunction(name: "cohere_dec_norm_matvec_argmax_q8", constantValues: cv)
            return try device.makeComputePipelineState(function: fn)
        }

        let plainPSO = try makePSO(scoring: false, biased: false)
        let biasedPSO = try makePSO(scoring: false, biased: true)
        let biasedScorePSO = try makePSO(scoring: true, biased: true)

        // Rows 20 and 21 sit one bf16 step apart before the RMS scale: the old double
        // rounding (bf16(bf16(acc) * inv)) tied them and picked the lower id 20; single
        // rounding before the scale keeps the plain order and picks 21.
        var targetLogits = [Float](repeating: -2.0, count: vocabSize)
        targetLogits[20] = 0.5026041865348816
        targetLogits[21] = 0.5052083134651184
        let wqBytes = [Int8](repeating: 1, count: vocabSize * hiddenSize)
        var scales = [Float](repeating: 0, count: vocabSize)
        var rawAcc = [Float](repeating: 0, count: vocabSize)
        for r in 0 ..< vocabSize {
            scales[r] = targetLogits[r] / Float(hiddenSize)
            rawAcc[r] = Float(hiddenSize) * xValue * scales[r]
        }
        let wBuf = device.makeBuffer(bytes: wqBytes, length: wqBytes.count, options: .storageModeShared)!
        let sBuf = device.makeBuffer(bytes: scales, length: scales.count * 4, options: .storageModeShared)!
        let xBF16 = [UInt16](repeating: CohereBFloat16.fromFloat(xValue), count: hiddenSize)
        let normWBF16 = [UInt16](repeating: CohereBFloat16.fromFloat(1.0), count: hiddenSize)
        let xBuf = device.makeBuffer(bytes: xBF16, length: xBF16.count * 2, options: .storageModeShared)!
        let normWBuf = device.makeBuffer(bytes: normWBF16, length: normWBF16.count * 2, options: .storageModeShared)!
        let suppressedBuf = device.makeBuffer(length: vocabSize, options: .storageModeShared)!
        memset(suppressedBuf.contents(), 0, vocabSize)

        let headerBuf = device.makeBuffer(length: 256, options: .storageModeShared)!
        let entriesBuf = device.makeBuffer(
            length: CohereBiasTree.maxBiasEntries * MemoryLayout<CohereBiasEntryGPU>.stride,
            options: .storageModeShared
        )!
        let unbiasedBuf = device.makeBuffer(length: vocabSize * 4, options: .storageModeShared)!
        let scoreGroups = vocabSize / 8
        let scorePartialsBuf = device.makeBuffer(
            length: scoreGroups * MemoryLayout<SIMD4<Float>>.stride,
            options: .storageModeShared
        )!

        func setSingleEntry(token: UInt32, bonus: Float) {
            headerBuf.contents().storeBytes(of: CohereBiasListHeaderGPU(count: 1), as: CohereBiasListHeaderGPU.self)
            let ptr = entriesBuf.contents().assumingMemoryBound(to: CohereBiasEntryGPU.self)
            ptr[0] = CohereBiasEntryGPU(token: token, bonus: bonus)
        }

        // Parity: with a bias list that does not touch rows 20/21, biased argmax picks
        // the same row as plain argmax (21, not the double-rounded tie 20).
        let outPlain = device.makeBuffer(length: 256, options: .storageModeShared)!
        let outBiased = device.makeBuffer(length: 256, options: .storageModeShared)!
        memset(outPlain.contents(), 0, 256)
        memset(outBiased.contents(), 0, 256)
        setSingleEntry(token: 30, bonus: 0.01)
        let cmd = try #require(queue.makeCommandBuffer())
        let enc = try #require(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(plainPSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(sBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(normWBuf, offset: 0, index: 3)
        enc.setBuffer(outPlain, offset: 0, index: 4)
        enc.setBuffer(suppressedBuf, offset: 0, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: scoreGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1)
        )
        enc.setComputePipelineState(biasedPSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(sBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(normWBuf, offset: 0, index: 3)
        enc.setBuffer(outBiased, offset: 0, index: 4)
        enc.setBuffer(suppressedBuf, offset: 0, index: 6)
        enc.setBuffer(headerBuf, offset: 0, index: 7)
        enc.setBuffer(entriesBuf, offset: 0, index: 8)
        enc.setBuffer(unbiasedBuf, offset: 0, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: scoreGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        #expect(cmd.error == nil)
        let plainToken = Int(0xFFFF - (outPlain.contents().load(as: UInt32.self) & 0xFFFF))
        let biasedToken = Int(0xFFFF - (outBiased.contents().load(as: UInt32.self) & 0xFFFF))
        #expect(plainToken == 21)
        #expect(biasedToken == plainToken)

        // The chosen token's unbiased logit and log-softmax stay unbiased even when the
        // winning row carries a bonus (row 20 wins here only because of its +0.1 bonus).
        setSingleEntry(token: 20, bonus: 0.1)
        let tokensBuf = device.makeBuffer(length: 256, options: .storageModeShared)!
        memset(tokensBuf.contents(), 0, 256)
        let scoreCmd = try #require(queue.makeCommandBuffer())
        let scoreEnc = try #require(scoreCmd.makeComputeCommandEncoder())
        scoreEnc.setComputePipelineState(biasedScorePSO)
        scoreEnc.setBuffer(wBuf, offset: 0, index: 0)
        scoreEnc.setBuffer(sBuf, offset: 0, index: 1)
        scoreEnc.setBuffer(xBuf, offset: 0, index: 2)
        scoreEnc.setBuffer(normWBuf, offset: 0, index: 3)
        scoreEnc.setBuffer(tokensBuf, offset: 0, index: 4)
        scoreEnc.setBuffer(scorePartialsBuf, offset: 0, index: 5)
        scoreEnc.setBuffer(suppressedBuf, offset: 0, index: 6)
        scoreEnc.setBuffer(headerBuf, offset: 0, index: 7)
        scoreEnc.setBuffer(entriesBuf, offset: 0, index: 8)
        scoreEnc.setBuffer(unbiasedBuf, offset: 0, index: 9)
        scoreEnc.dispatchThreadgroups(
            MTLSize(width: scoreGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1)
        )
        scoreEnc.endEncoding()
        scoreCmd.commit()
        scoreCmd.waitUntilCompleted()
        #expect(scoreCmd.error == nil)
        let packed = tokensBuf.contents().load(as: UInt32.self)
        let chosenToken = Int(0xFFFF - (packed & 0xFFFF))
        #expect(chosenToken == 20)

        let partials = scorePartialsBuf.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        var maximum = -Float.infinity
        var factor: Float = 0
        for g in 0 ..< scoreGroups {
            maximum = max(maximum, partials[g].x)
            factor = max(factor, partials[g].z)
        }
        #expect(abs(factor - expectedInv) < 1e-5)
        var sum: Float = 0
        for g in 0 ..< scoreGroups where partials[g].x > -Float.infinity {
            sum += partials[g].y * exp(partials[g].x - maximum)
        }
        let chosenUnbiasedLogit = unbiasedBuf.contents().assumingMemoryBound(to: Float.self)[chosenToken]
        let gpuLogProb = chosenUnbiasedLogit - (maximum + log(sum))

        var cpuUnbiased = [Float](repeating: -Float.infinity, count: vocabSize)
        var cpuMax = -Float.infinity
        for r in 0 ..< vocabSize {
            let rounded = CohereBFloat16.toFloat(CohereBFloat16.fromFloat(rawAcc[r])) * factor
            cpuUnbiased[r] = rounded
            cpuMax = max(cpuMax, rounded)
        }
        var cpuSum: Float = 0
        for r in 0 ..< vocabSize {
            cpuSum += exp(cpuUnbiased[r] - cpuMax)
        }
        let cpuLogProb = cpuUnbiased[chosenToken] - (cpuMax + log(cpuSum))
        #expect(abs(gpuLogProb - cpuLogProb) < 1e-5)
    }

    @available(macOS 26, iOS 26, *)
    @Test func gpuCooldownWorksAcrossAll100PhraseMaskWords() throws {
        guard CohereDeviceSupport.current().metal4 else { return }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let library = try device.makeLibrary(URL: try CohereKit.metallibURL())
        let biasStepFn = try #require(library.makeFunction(name: "cohere_dec_bias_step"))
        let biasStepPSO = try device.makeComputePipelineState(function: biasStepFn)

        // 100 phrases spanning all 4 uint32 words of the 128-bit phrase mask (indices 0..99).
        let eos = 3
        let phrases = (0 ..< 100).map { idx in
            (utf8Bytes: 6, spellings: [[100 + idx * 2, 101 + idx * 2]])
        }
        let bias = CohereBias(phrases: (0 ..< 100).map { "Phrase\($0)" }, weight: 2.0, budget: 2.0, firstTokenCap: 0.5, cooldown: 2)
        let tree = CohereBiasTree.buildFromTokenSequences(phraseSequences: phrases, bias: bias, eosTokenID: eos)
        #expect(tree.phraseCount == 100)
        let gpuTree = try CohereBiasGPUTree(tree: tree, device: device)

        let stateBuf = device.makeBuffer(length: CohereBiasTree.gpuStateBytes, options: .storageModeShared)!
        let headerBuf = device.makeBuffer(length: 256, options: .storageModeShared)!
        let entriesBuf = device.makeBuffer(
            length: CohereBiasTree.maxBiasEntries * MemoryLayout<CohereBiasEntryGPU>.stride,
            options: .storageModeShared
        )!
        let tokBuf = device.makeBuffer(length: 256, options: .storageModeShared)!
        memset(stateBuf.contents(), 0, CohereBiasTree.gpuStateBytes)

        // Exercise phrase 0 (word 0), phrase 35 (word 1), phrase 70 (word 2), phrase 99 (word 3).
        let sequence: [Int?] = [
            nil,
            100 + 99 * 2, 101 + 99 * 2, // complete phrase 99 (word 3)
            100 + 70 * 2, 101 + 70 * 2, // complete phrase 70 (word 2); phrase 99 cooldown expires after 2 steps
            100 + 35 * 2, 101 + 35 * 2, // complete phrase 35 (word 1)
            100 + 0 * 2,  101 + 0 * 2,  // complete phrase 0 (word 0)
            999,
        ]
        var cpuStepper = CohereBiasStepper(tree: tree)
        for token in sequence {
            let cpuEntries = cpuStepper.step(chosenToken: token)
            if let token {
                let packed = UInt32(0xFFFF - token)
                tokBuf.contents().storeBytes(of: packed, as: UInt32.self)
            }
            var params = CohereBiasParamsGPU(
                eosTokenID: UInt32(eos),
                cooldownSteps: UInt32(tree.cooldownSteps),
                hasInputToken: token == nil ? 0 : 1,
                maxEntries: UInt32(CohereBiasTree.maxBiasEntries)
            )
            let cmd = try #require(queue.makeCommandBuffer())
            let enc = try #require(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(biasStepPSO)
            enc.setBuffer(gpuTree.nodesBuffer, offset: 0, index: 0)
            enc.setBuffer(stateBuf, offset: 0, index: 1)
            enc.setBuffer(tokBuf, offset: 0, index: 2)
            enc.setBuffer(headerBuf, offset: 0, index: 3)
            enc.setBuffer(entriesBuf, offset: 0, index: 4)
            enc.setBytes(&params, length: MemoryLayout<CohereBiasParamsGPU>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
            )
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            #expect(cmd.error == nil)

            let gpuCount = Int(headerBuf.contents().load(as: CohereBiasListHeaderGPU.self).count)
            let ptr = entriesBuf.contents().assumingMemoryBound(to: CohereBiasEntryGPU.self)
            let gpuEntries = (0 ..< gpuCount).map { ptr[$0] }
            #expect(gpuEntries == cpuEntries)
        }
    }

    @Test func liveSessionForwardsBiasWhenConfiguredAndDefaultsToNil() async throws {
        actor RecordingEngine: CohereLiveEngine {
            var seenWindowBiases: [CohereBias?] = []
            func transcribe(
                samples: [Float],
                language: String?,
                mode: String,
                suppressing: CohereSuppressedScripts,
                bias: CohereBias?
            ) async throws -> String { "" }

            func decodeWindow(
                samples: [Float],
                language: String?,
                mode: String,
                maxNewTokens: Int?,
                stopOnRepetition: Bool,
                captureActivations: Bool,
                scoring: Bool,
                suppressing: CohereSuppressedScripts,
                bias: CohereBias?
            ) async throws -> CohereWindowResult {
                seenWindowBiases.append(bias)
                return CohereWindowResult(text: "hello")
            }
        }

        let loud = [Float](repeating: 0.1, count: 5_120) // 320 ms (2 steps)
        let defaultEngine = RecordingEngine()
        let defaultSession = CohereLiveSession(engine: defaultEngine, language: "en")
        _ = try await defaultSession.processChunk(loud)
        #expect(await defaultEngine.seenWindowBiases == [nil])

        let bias = CohereBias(phrases: ["Oppi"], weight: 2.0)
        let biasedEngine = RecordingEngine()
        let biasedSession = CohereLiveSession(engine: biasedEngine, language: "en", bias: bias)
        _ = try await biasedSession.processChunk(loud)
        #expect(await biasedEngine.seenWindowBiases == [bias])
    }
}
