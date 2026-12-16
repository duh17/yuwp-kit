import Foundation
import Testing
@testable import DictationCore

@Suite("Dictation final-pass diff classification")
struct DictationFinalPassDiffTests {
    @Test("Mock sentence classifies word merge separately from case and punctuation")
    func mockSentenceClassifiesWordMergeAndCasePunctApart() throws {
        let live = "so the build failed because the sim pool was locked and i think we should retry it after lunch"
        let final = "So the build failed because the sim-pool was locked, and I think we should retry it after lunch."

        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.changedWordCount == 1)
        #expect(diff.showsNotice)
        #expect(diff.noticeSummary == "Final pass changed 1 word")

        #expect(diff.wordChanges.count == 1)
        #expect(diff.wordChanges[0].removedText == "sim pool")
        #expect(diff.wordChanges[0].insertedText == "sim-pool")
        #expect(diff.wordChanges[0].wordCount == 1)

        #expect(diff.marks().removed.map(\.text) == ["sim pool"])

        let caseFinalTokens = diff.caseOrPunctuationChanges.map(\.finalText)
        #expect(caseFinalTokens == ["So", "locked,", "I", "lunch."])

        let marks = diff.marks()
        let nsFinal = final as NSString
        #expect(marks.text == final)
        #expect(marks.wordRanges.map { nsFinal.substring(with: $0) } == ["sim-pool"])
        #expect(marks.quietRanges.map { nsFinal.substring(with: $0) } == ["S", ",", "I", "."])
    }

    @Test("Case and punctuation alone animate but do not count as changed words")
    func caseAndPunctuationAloneDoNotCount() throws {
        let live = "hello world how are you"
        let final = "Hello, world! How are you?"

        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.hasAnyVisualChange)
        #expect(diff.changedWordCount == 0)
        #expect(!diff.showsNotice)
        #expect(diff.wordChanges.isEmpty)
        #expect(diff.marks().removed.isEmpty)

        let marks = diff.marks()
        let nsFinal = final as NSString
        #expect(marks.wordRanges.isEmpty)
        #expect(marks.quietRanges.map { nsFinal.substring(with: $0) } == ["H", ",", "!", "H", "?"])
    }

    @Test("Only removed punctuation leaves nothing to mark, so no final pass")
    func onlyRemovedPunctuationIsNoVisualChange() {
        #expect(DictationFinalPassDiff.compute(live: "ship it now.", final: "ship it now") == nil)
    }

    @Test("Word splits count as 1 word change")
    func wordSplitCountsAsOneChange() throws {
        let live = "review the checkout flow"
        let final = "review the check out flow"

        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.changedWordCount == 1)
        #expect(diff.wordChanges.count == 1)
        #expect(diff.wordChanges[0].removedText == "checkout")
        #expect(diff.wordChanges[0].insertedText == "check out")
        #expect(diff.noticeSummary == "Final pass changed 1 word")
    }

    @Test("Multiple distinct word substitutions pluralize notice copy")
    func multipleSubstitutionsPluralizeNotice() throws {
        let live = "the red cat sat on the mat"
        let final = "the blue dog sat on the rug"

        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.changedWordCount == 3)
        #expect(diff.noticeSummary == "Final pass changed 3 words")
        #expect(diff.wordChanges.count == 2)
        #expect(diff.wordChanges[0].removedText == "red cat")
        #expect(diff.wordChanges[0].insertedText == "blue dog")
        #expect(diff.wordChanges[1].removedText == "mat")
        #expect(diff.wordChanges[1].insertedText == "rug")
    }

    @Test("Pure deletion creates a removal overlay with no inserted range")
    func pureDeletionCreatesOverlayOnly() throws {
        let live = "please um check this"
        let final = "please check this"

        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.changedWordCount == 1)
        #expect(diff.marks().wordRanges.isEmpty)
        let removed = diff.marks().removed
        #expect(removed.map(\.text) == ["um"])
        let expectedOffset = (final as NSString).range(of: "check").location
        #expect(removed.first?.anchorOffset == expectedOffset)
    }

    @Test("Pure insertion highlights inserted words with no removal overlay")
    func pureInsertionHighlightsWithoutOverlay() throws {
        let live = "check this"
        let final = "please check this now"

        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.changedWordCount == 2)
        #expect(diff.marks().removed.isEmpty)
        let nsFinal = final as NSString
        #expect(diff.marks().wordRanges.map { nsFinal.substring(with: $0) } == ["please", "now"])
    }

    @Test("CJK without spaces detects word changes and ignores punctuation-only additions")
    func cjkWithoutSpacesDiffClassification() throws {
        // Punctuation-only addition in Chinese: animates, 0 word changes, no notice.
        let punctOnly = try #require(DictationFinalPassDiff.compute(
            live: "今天天气很好",
            final: "今天天气很好。"
        ))
        #expect(punctOnly.changedWordCount == 0)
        #expect(!punctOnly.showsNotice)
        #expect(punctOnly.hasAnyVisualChange)
        #expect(punctOnly.marks().removed.isEmpty)
        let nsPunctFinal = "今天天气很好。" as NSString
        #expect(punctOnly.marks().wordRanges.isEmpty)
        #expect(punctOnly.marks().quietRanges.map { nsPunctFinal.substring(with: $0) } == ["。"])

        // Real word substitution + punctuation in Chinese: counts changed words, keeps punctuation apart.
        let wordDiff = try #require(DictationFinalPassDiff.compute(
            live: "我们去测试这个功能",
            final: "我们去调试这个功能。"
        ))
        #expect(wordDiff.changedWordCount >= 1)
        #expect(wordDiff.showsNotice)
        #expect(wordDiff.wordChanges.count == 1)
        #expect(wordDiff.wordChanges[0].removedText == "测试")
        #expect(wordDiff.wordChanges[0].insertedText == "调试")
        #expect(wordDiff.caseOrPunctuationChanges.map(\.finalText) == ["。"])

        // Words separated only by punctuation still diff word by word.
        let punctSeparated = try #require(DictationFinalPassDiff.compute(
            live: "测试，调试",
            final: "测试，修复"
        ))
        #expect(punctSeparated.wordChanges.count == 1)
        #expect(punctSeparated.wordChanges[0].removedText == "调试")
        #expect(punctSeparated.wordChanges[0].insertedText == "修复")
    }

    @Test("Thai, Lao, and Khmer no-space runs route through .byWords")
    func unspacedSoutheastAsianScriptsDiffByWords() throws {
        // Thai: single word substitution inside a no-space sentence.
        let thai = try #require(DictationFinalPassDiff.compute(
            live: "วันนี้เราจะไปทดสอบระบบนี้",
            final: "วันนี้เราจะไปแก้ไขระบบนี้"
        ))
        #expect(thai.changedWordCount == 1)
        #expect(thai.wordChanges.count == 1)
        #expect(thai.wordChanges[0].removedText == "ทดสอบ")
        #expect(thai.wordChanges[0].insertedText == "แก้ไข")

        // Lao: second word changes while first word aligns.
        let lao = try #require(DictationFinalPassDiff.compute(
            live: "ສະບາຍດີທຸກຄົນ",
            final: "ສະບາຍດີເພື່ອນ"
        ))
        #expect(lao.changedWordCount == 1)
        #expect(lao.wordChanges.count == 1)
        #expect(lao.wordChanges[0].removedText == "ທຸກຄົນ")
        #expect(lao.wordChanges[0].insertedText == "ເພື່ອນ")

        // Khmer: shared greeting aligns while trailing phrase changes without inserting bogus spaces.
        let khmer = try #require(DictationFinalPassDiff.compute(
            live: "សួស្តីអ្នកទាំងអស់គ្នា",
            final: "សួស្តីមិត្តភក្តិ"
        ))
        #expect(khmer.changedWordCount >= 1)
        #expect(khmer.wordChanges.count == 1)
        #expect(!khmer.wordChanges[0].removedText.contains("សួស្តី"))
        #expect(!khmer.wordChanges[0].removedText.contains(" "))
        #expect(khmer.wordChanges[0].insertedText == "មិត្តភក្តិ")
    }

    @Test("Empty live text or identical text yields nil")
    func emptyOrIdenticalReturnsNil() {
        #expect(DictationFinalPassDiff.compute(live: "", final: "Hello world") == nil)
        #expect(DictationFinalPassDiff.compute(live: "   ", final: "Hello world") == nil)
        #expect(DictationFinalPassDiff.compute(live: "Hello world", final: "Hello world") == nil)
        #expect(DictationFinalPassDiff.compute(live: "Hello", final: "") == nil)
    }

    @Test("Live retention counts committed words and the longest run the final text lacks", arguments: [
        // Rewrites, case and punctuation are not runs of lost words.
        ("ship it tonight", "Ship it tomorrow.", 3, 1),
        ("Hello, world", "hello world.", 2, 0),
        // A dropped span in the middle, and the longer of two gaps.
        ("one two three four five six", "one two six", 6, 3),
        ("a b c d e f g", "a c g", 7, 3),
        // The final pass heard nothing, or there was nothing committed.
        ("a b c", "", 3, 3),
        ("", "anything at all", 0, 0),
        // CJK and kana count per character, whatever the word segmentation.
        ("我们今天去公园", "我们去公园。", 7, 2),
        ("きょうはいい天気", "きょうは天気", 8, 2),
    ])
    func liveRetention(committed: String, final: String, words: Int, missingRun: Int) {
        let retention = DictationFinalPassDiff.liveRetention(committed: committed, final: final)
        #expect(retention == DictationLiveRetention(committedWords: words, missingRunMax: missingRun))
    }

    @Test("Live retention over the alignment budget reports the word count without a run")
    func liveRetentionOverBudget() {
        let live = (0 ... 2_000).map { "live\($0)" }.joined(separator: " ")
        let final = (0 ... 2_000).map { "final\($0)" }.joined(separator: " ")
        let retention = DictationFinalPassDiff.liveRetention(committed: live, final: final)
        #expect(retention == DictationLiveRetention(committedWords: 2_001, missingRunMax: nil))
    }

    // MARK: Marks

    @Test("A case or punctuation change marks only the characters that changed", arguments: [
        ("so i then", "so I then", ["I"]),
        ("so twice. then", "so twice? then", ["?"]),
        ("so okay then", "so Okay, then", ["O", ","]),
        ("wait then", "wait — then", ["—"]),
    ])
    func changedCharacterRanges(live: String, final: String, marked: [String]) throws {
        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        let change = try #require(diff.caseOrPunctuationChanges.first)
        #expect(diff.caseOrPunctuationChanges.count == 1)
        let text = final as NSString
        #expect(change.changedCharacterRanges.map { text.substring(with: $0) } == marked)
    }

    @Test("Removed punctuation has nothing left to mark")
    func removedPunctuationMarksNothing() {
        let standalone = DictationFinalPassDiff.CaseOrPunctuationChange(
            liveText: "—", finalText: "", finalRange: NSRange(location: 5, length: 0)
        )
        let trailing = DictationFinalPassDiff.CaseOrPunctuationChange(
            liveText: "now.", finalText: "now", finalRange: NSRange(location: 7, length: 3)
        )
        #expect(standalone.changedCharacterRanges.isEmpty)
        #expect(trailing.changedCharacterRanges.isEmpty)
    }

    /// `marks.text` with every "…" put back to the run it stands for.
    private func unfolded(_ marks: DictationFinalPassDiff.Marks, finalText: String) -> String {
        let text = NSMutableString(string: marks.text)
        for elision in marks.elisions.reversed() {
            text.replaceCharacters(in: elision.range, with: (finalText as NSString).substring(with: elision.hiddenRange))
        }
        return text as String
    }

    @Test("Show's excerpt keeps 6 words around each change, folds the rest, and moves every mark onto it")
    func excerptFoldsUnchangedRunsAndMovesMarks() throws {
        let diff = try #require(DictationFinalPassDiff.compute(live: LongTake.live, final: LongTake.final))
        #expect(diff.changedWordCount == 4)
        #expect(diff.caseOrPunctuationChanges.count == 16)

        let folded = diff.marks(caseAndPunctuation: false, context: 6)
        let text = folded.text as NSString
        #expect(folded.wordRanges.map { text.substring(with: $0) } == ["linker", "retry", "stale", "Priya."])
        #expect(folded.quietRanges.isEmpty)
        #expect(folded.removed.map(\.text) == ["blinker", "retreat", "stable", "Prius."])
        for (item, replacement) in zip(folded.removed, ["linker", "retry", "stale", "Priya."]) {
            #expect(text.substring(from: item.anchorOffset).hasPrefix(replacement), "\(item.text) sits before \(replacement)")
        }
        #expect(folded.text.hasPrefix("… the logs this morning and the linker"))
        #expect(folded.text.hasSuffix("Thanks, and ping me in the …"))
        #expect(folded.elisions.allSatisfy { $0.hiddenWordCount >= 4 })
        #expect(folded.elisions.map(\.hiddenWordCount).first == 14)
        #expect(unfolded(folded, finalText: diff.finalText) == diff.finalText)

        // Case and punctuation shown: the marks come back inline and fold less away.
        let expanded = diff.marks(caseAndPunctuation: true, context: 6)
        let expandedText = expanded.text as NSString
        #expect(expanded.quietRanges.count >= 16)
        #expect(expanded.quietRanges.allSatisfy { $0.length == 1 })
        #expect(expanded.quietRanges.map { expandedText.substring(with: $0) }.contains("?"))
        #expect(expanded.wordRanges.map { expandedText.substring(with: $0) } == ["linker", "retry", "stale", "Priya."])
        #expect(expanded.elisions.count < folded.elisions.count)
        #expect(unfolded(expanded, finalText: diff.finalText) == diff.finalText)

        // Unfolding a run shows its words in place.
        let first = try #require(folded.elisions.first)
        let opened = diff.marks(caseAndPunctuation: false, context: 6, unfolded: [first.hiddenRange])
        #expect(opened.text.hasPrefix("Okay, so the nightly build"))
        #expect(opened.elisions.count == folded.elisions.count - 1)
    }

    @Test("A change at either end keeps its context; a run under 4 words stays as text")
    func excerptAtTheEdgesAndShortRuns() throws {
        let edges = try #require(DictationFinalPassDiff.compute(
            live: "red a b c d e f g h i blue",
            final: "green a b c d e f g h i black"
        ))
        let marks = edges.marks(context: 2)
        #expect(marks.text == "green a b … h i black")
        let text = marks.text as NSString
        #expect(marks.wordRanges.map { text.substring(with: $0) } == ["green", "black"])
        #expect(marks.removed.map { text.substring(from: $0.anchorOffset) } == [marks.text, "black"])
        #expect(marks.elisions.map(\.hiddenWordCount) == [5])
        #expect(marks.spokenText == "changed red to green, a b, 5 unchanged words, h i, changed blue to black")

        let short = try #require(DictationFinalPassDiff.compute(
            live: "red a b c d e f blue",
            final: "green a b c d e f black"
        ))
        #expect(short.marks(context: 2).elisions.isEmpty, "c d: two words stay as text")
        #expect(short.marks(context: 2).text == short.finalText)
    }

    @Test("A CJK take folds by the diff's own word segments, with no spaces added")
    func cjkExcerptFoldsBySegments() throws {
        let tail = "今天天气很好我们一起去公园散步然后回家吃晚饭"
        let diff = try #require(DictationFinalPassDiff.compute(
            live: "我们去测试这个功能" + tail,
            final: "我们去调试这个功能" + tail
        ))
        let marks = diff.marks(context: 2)
        let text = marks.text as NSString
        #expect(marks.wordRanges.map { text.substring(with: $0) } == ["调试"])
        #expect(marks.removed.map(\.text) == ["测试"])
        #expect(text.substring(from: marks.removed[0].anchorOffset).hasPrefix("调试"))
        #expect(marks.elisions.count == 1)
        #expect(marks.text.hasSuffix(DictationFinalPassDiff.elisionMark))
        #expect(!marks.text.contains(" "))
        #expect(unfolded(marks, finalText: diff.finalText) == diff.finalText)
    }

    @Test("A take with no changes marks nothing and folds nothing")
    func noChangesMarkNothing() {
        let text = "the build is green and the tests pass on every simulator"
        let diff = DictationFinalPassDiff(liveText: text, finalText: text, wordChanges: [], caseOrPunctuationChanges: [])
        for marks in [diff.marks(), diff.marks(context: 2)] {
            #expect(marks.text == text)
            #expect(marks.wordRanges.isEmpty && marks.quietRanges.isEmpty && marks.removed.isEmpty && marks.elisions.isEmpty)
            #expect(marks.spokenText == text)
        }
    }

    @Test("VoiceOver reads a change, an insertion and a deletion in place", arguments: [
        ("please check the blinker now", "please check the linker now", "please check the, changed blinker to linker, now"),
        ("check this", "please check this", "added please, check this"),
        ("please um check this", "please check this", "please, removed um, check this"),
    ])
    func spokenTextReadsChangesInPlace(live: String, final: String, spoken: String) throws {
        let diff = try #require(DictationFinalPassDiff.compute(live: live, final: final))
        #expect(diff.marks().spokenText == spoken)
    }
}

/// The long synthetic take Show was designed on: 149 words of developer chat with 4 word
/// changes and 16 case and punctuation changes (the debug preview's `SCREENSHOT_TAKE_TEXT=long`).
enum LongTake {
    static let live = "okay so the nightly build broke again on the release branch. i looked at the logs this morning and the blinker is complaining about a duplicate symbol in the networking module. did someone merge the retreat patch twice. it looks like the same file got added to both targets which would explain it. can you check the project file and remove the extra reference. after that run the unit tests locally before you push because the cache on the build machine is stable and it will hide the problem. I would also bump the version number since the last tag was already uploaded to the store last week. if the tests pass open a pull request against main and tag me as a reviewer. Let's not touch the database migration today, that one needs a proper review from Prius. thanks and ping me in the channel when it's green"
    static let final = "Okay, so the nightly build broke again on the release branch. I looked at the logs this morning and the linker is complaining about a duplicate symbol in the networking module. Did someone merge the retry patch twice? It looks like the same file got added to both targets, which would explain it. Can you check the project file and remove the extra reference? After that, run the unit tests locally before you push, because the cache on the build machine is stale and it will hide the problem. I would also bump the version number since the last tag was already uploaded to the store last week. If the tests pass, open a pull request against main and tag me as a reviewer. Let's not touch the database migration today; that one needs a proper review from Priya. Thanks, and ping me in the channel when it's green."
}
