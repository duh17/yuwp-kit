import Foundation
import Testing
@testable import DictationCore

@Suite("DictationRevision offsets")
struct DictationRevisionTests {
    @Test("CJK offsets stay one UTF-16 unit per character")
    func cjkOffsetsAreUtf16() {
        let text = "我们今天"
        #expect(text.count == 4)
        let revision = DictationRevision(
            liveText: "我们测试",
            revisedText: "我们调试",
            characterStart: 2,
            characterSettledPrefix: 4,
            in: text,
            durationMs: 120
        )
        #expect(revision.startUTF16 == 2)
        #expect(revision.settledPrefixUTF16 == 4)
    }

    @Test("Emoji is one Character and two UTF-16 units")
    func emojiOffsetsAreUtf16() {
        // 👍 is 1 Character but 2 UTF-16 code units.
        let text = "👍 我们今天"
        #expect(text.count == 6)
        #expect(text.utf16.count == 7)

        let revision = DictationRevision(
            liveText: "👍 我们",
            revisedText: "👍 我们",
            characterStart: 2,
            characterSettledPrefix: 6,
            in: text,
            durationMs: 80
        )
        #expect(revision.startUTF16 == 3, "👍 (2) + space (1) precede the third Character")
        #expect(revision.settledPrefixUTF16 == 7)
    }

    @Test("An emoji suffix shifts the start by its UTF-16 length")
    func emojiSuffixOffset() {
        let settled = "hello 👍"
        let revised = "👍"
        let characterStart = settled.count - revised.count
        let revision = DictationRevision(
            liveText: "hi",
            revisedText: revised,
            characterStart: characterStart,
            characterSettledPrefix: settled.count,
            in: settled,
            durationMs: 50
        )
        #expect(characterStart == 6)
        #expect(revision.startUTF16 == 6, "hello plus one space")
        #expect(revision.settledPrefixUTF16 == 8)
    }

    @Test("Character offsets clamp to the text's bounds")
    func offsetsClamp() {
        let revision = DictationRevision(
            liveText: "a",
            revisedText: "a",
            characterStart: 99,
            characterSettledPrefix: -3,
            in: "👍a",
            durationMs: 1
        )
        #expect(revision.startUTF16 == 3)
        #expect(revision.settledPrefixUTF16 == 0)
    }

    @Test("DictationRevision round-trips through Codable with UTF-16 offsets")
    func codableRoundTrip() throws {
        let revision = DictationRevision(
            liveText: "测试",
            revisedText: "调试",
            characterStart: 1,
            characterSettledPrefix: 3,
            in: "👍测试",
            durationMs: 95
        )
        let data = try JSONEncoder().encode(revision)
        let decoded = try JSONDecoder().decode(DictationRevision.self, from: data)
        #expect(decoded == revision)
        #expect(decoded.startUTF16 == 2)
        #expect(decoded.settledPrefixUTF16 == 4)
    }
}
