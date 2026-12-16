import Foundation
import Testing
import DictationCore

@Suite("DictationTake replace state")
struct DictationTakeTests {
    @Test("Without an explicit split the entire first text is volatile")
    func infersVolatileUntilSnap() {
        var take = DictationTake()
        take.applyReplacement(fullText: "Hello world.", snap: false)
        #expect(take.committed == "")
        #expect(take.active == "Hello world.")
        #expect(take.visibleActiveSuffixLength(in: "Hello world.") == "Hello world.".utf16.count)

        take.applyReplacement(fullText: "Hello world.", snap: true)
        #expect(take.committed == "Hello world.")
        #expect(take.active == "")
        #expect(take.visibleActiveSuffixLength(in: "Hello world.") == 0)

        take.applyReplacement(fullText: "Hello world. testing now", snap: false)
        #expect(take.committed == "Hello world.")
        #expect(take.active == "testing now")
        #expect(take.visibleActiveSuffixLength(in: "Hello world. testing now") == "testing now".utf16.count)
    }

    @Test("An explicit committed/active split is honored")
    func usesExplicitSplit() {
        var take = DictationTake()
        take.applyReplacement(
            fullText: "Hello world.",
            snap: false,
            explicitCommittedText: "",
            explicitActiveText: "Hello world."
        )
        #expect(take.committed == "")
        #expect(take.active == "Hello world.")
        #expect(take.visibleActiveSuffixLength(in: "Hello world.") == "Hello world.".utf16.count)

        take.applyReplacement(
            fullText: "Hello world.",
            snap: true,
            explicitCommittedText: "Hello world.",
            explicitActiveText: ""
        )
        #expect(take.visibleActiveSuffixLength(in: "Hello world.") == 0)

        take.applyReplacement(
            fullText: "Hello world. testing now",
            snap: false,
            explicitCommittedText: "Hello world.",
            explicitActiveText: "testing now"
        )
        #expect(take.committed == "Hello world.")
        #expect(take.active == "testing now")
        #expect(take.visibleActiveSuffixLength(in: "Hello world. testing now") == "testing now".utf16.count)
    }

    @Test("A corrected committed chunk stays settled when the heuristic split fails")
    func correctedCommittedChunkStaysSettled() {
        var take = DictationTake()
        take.applyReplacement(
            fullText: "Hello wurld.",
            snap: true,
            explicitCommittedText: "Hello wurld.",
            explicitActiveText: ""
        )
        #expect(take.visibleActiveSuffixLength(in: "Hello wurld.") == 0)

        take.applyReplacement(fullText: "Hello world. testing now", snap: false)
        #expect(take.visibleActiveSuffixLength(in: "Hello world. testing now") == "testing now".utf16.count)
    }

    @Test("A later proxy split must not repaint committed text as volatile")
    func explicitSplitDoesNotRetreat() {
        var take = DictationTake()
        take.applyReplacement(
            fullText: "Hello world.",
            snap: true,
            explicitCommittedText: "Hello world.",
            explicitActiveText: ""
        )

        take.applyReplacement(
            fullText: "Hello world. testing now",
            snap: false,
            explicitCommittedText: "Hello",
            explicitActiveText: "world. testing now"
        )
        #expect(take.committed == "Hello world.")
        #expect(take.active == "testing now")
        #expect(take.visibleActiveSuffixLength(in: "Hello world. testing now") == "testing now".utf16.count)
    }

    @Test("A correction that changes the committed prefix length keeps it settled")
    func correctionChangingLengthKeepsPrefixSettled() {
        var take = DictationTake()
        take.applyReplacement(
            fullText: "screen recording stopped",
            snap: true,
            explicitCommittedText: "screen recording stopped",
            explicitActiveText: ""
        )
        #expect(take.visibleActiveSuffixLength(in: "screen recording stopped") == 0)

        take.applyReplacement(fullText: "screen recording randomly stopped testing now", snap: false)
        #expect(take.committed == "screen recording randomly stopped")
        #expect(take.visibleActiveSuffixLength(in: "screen recording randomly stopped testing now")
            == "testing now".utf16.count)
    }

    @Test("Suffix and prefix lengths are UTF-16 with emoji and CJK")
    func suffixLengthsAreUtf16() {
        var take = DictationTake()
        take.applyReplacement(
            fullText: "👍 hello",
            snap: false,
            explicitCommittedText: "👍",
            explicitActiveText: "hello"
        )
        #expect(take.committed == "👍")
        #expect(take.active == "hello")
        #expect(take.committedVisiblePrefixLength(in: "👍 hello") == 3, "👍 (2) + space (1)")
        #expect(take.visibleActiveSuffixLength(in: "👍 hello") == 5)

        var cjk = DictationTake()
        cjk.applyReplacement(
            fullText: "我们去公园",
            snap: false,
            explicitCommittedText: "我们去",
            explicitActiveText: "公园"
        )
        #expect(cjk.committed == "我们去")
        #expect(cjk.active == "公园")
        #expect(cjk.visibleActiveSuffixLength(in: "我们去公园") == 2)

        var emojiTail = DictationTake()
        emojiTail.applyReplacement(
            fullText: "hello 👍",
            snap: false,
            explicitCommittedText: "hello",
            explicitActiveText: "👍"
        )
        #expect(emojiTail.active == "👍")
        #expect(emojiTail.visibleActiveSuffixLength(in: "hello 👍") == 2,
                "the trailing emoji is 2 UTF-16 units, not 1 Character")
    }

    @Test("apply reduces partial, append, replace and pause-pass events")
    func applyReducesEvents() {
        let clock = ManualClock()
        var take = DictationTake()
        take.apply(.partialTranscript("hel"), at: clock.now)
        #expect(take.text == "hel")
        #expect(take.visibleActiveSuffixLength(in: "hel") == 3)

        take.apply(.appendFinalTranscript("lo"), at: clock.now)
        #expect(take.text == "hello")
        #expect(take.committed == "hello")
        #expect(take.active == "")

        take.apply(.replaceFinalTranscript(
            "hello world",
            snap: false,
            committedText: "hello",
            activeText: "world"
        ), at: clock.now)
        #expect(take.text == "hello world")
        #expect(take.committed == "hello")
        #expect(take.active == "world")

        let revision = DictationRevision(
            liveText: "hello wrench",
            revisedText: "hello world",
            characterStart: 6,
            characterSettledPrefix: 11,
            in: "hello world",
            durationMs: 40
        )
        let change = take.apply(.pausePass(revision), at: clock.now)
        #expect(change.correctionAdded)
        #expect(take.corrections.count == 1)
        #expect(take.corrections[0].kind == .pausePass)
        #expect(take.corrections[0].startUTF16 == 6)
        #expect(take.corrections[0].diff.changedWordCount == 1)

        let unchanged = take.apply(.backendResolved(backend: "cohere", model: "nano"), at: clock.now)
        #expect(!unchanged.textChanged && !unchanged.correctionAdded)

        take.reset()
        #expect(take.text.isEmpty && take.committed.isEmpty && take.active.isEmpty && take.corrections.isEmpty)
    }
}

private final class ManualClock {
    var now: ContinuousClock.Instant { ContinuousClock().now }
}
