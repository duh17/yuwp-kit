import Foundation
import Testing
@testable import DictationCore

@Suite("DictationTextRules")
struct DictationTextRulesTests {
    @Test("Unfinished ellipses are stripped from live text")
    func stripsUnfinishedEllipses() {
        #expect(DictationTextRules.withoutUnfinishedEllipses("...").isEmpty)
        #expect(DictationTextRules.withoutUnfinishedEllipses("And so… my fellow...") == "And so my fellow")
        #expect(DictationTextRules.withoutUnfinishedEllipses("我想……") == "我想")
        #expect(DictationTextRules.withoutUnfinishedEllipses("one... two… three") == "one two three")
    }

    @Test("Join adds a space between spaced scripts and none between CJK pieces")
    func joinsByScript() {
        #expect(DictationTextRules.join("hello", "world") == "hello world")
        #expect(DictationTextRules.join("  hello ", " world  ") == "hello world")
        #expect(DictationTextRules.join("", "world") == "world")
        #expect(DictationTextRules.join("hello", "   ") == "hello")
        #expect(DictationTextRules.join("我们今天", "去公园") == "我们今天去公园")
        #expect(DictationTextRules.join("你好", "世界。") == "你好世界。")
        #expect(DictationTextRules.join("用", "Python") == "用 Python", "Han/Latin keeps its space")
        #expect(DictationTextRules.join("Python", "写") == "Python 写")
        #expect(DictationTextRules.join("こんにちは", "世界") == "こんにちは世界")
        #expect(DictationTextRules.join("안녕", "하세요") == "안녕 하세요", "Korean spaces its words")
        #expect(DictationTextRules.join("hello 👍", "世界") == "hello 👍 世界")
    }

    @Test("Script classification covers the CJK and common scripts")
    func classifiesScripts() {
        #expect(DictationTextRules.script(of: "a") == .latin)
        #expect(DictationTextRules.script(of: "今") == .han)
        #expect(DictationTextRules.script(of: "の") == .kana)
        #expect(DictationTextRules.script(of: "한") == .hangul)
        #expect(DictationTextRules.script(of: "Ж") == .cyrillic)
        #expect(DictationTextRules.script(of: "ع") == .arabic)
        #expect(DictationTextRules.script(of: "👍") == .other)
    }

    @Test("Kana and Hangul are allowed only when the preferred languages include them")
    func allowedScriptsFollowPreferredLanguages() {
        let english = DictationTextRules.allowedScripts(preferred: [Locale.Language(identifier: "en-US")])
        #expect(english.contains(.latin))
        #expect(!english.contains(.kana))
        #expect(!english.contains(.hangul))

        let japanese = DictationTextRules.allowedScripts(preferred: [Locale.Language(identifier: "ja-JP")])
        #expect(japanese.contains(.kana))
        #expect(!japanese.contains(.hangul))

        let korean = DictationTextRules.allowedScripts(preferred: [Locale.Language(identifier: "ko-KR")])
        #expect(korean.contains(.hangul))
        #expect(!korean.contains(.kana))

        let mixed = DictationTextRules.allowedScripts(preferred: [
            Locale.Language(identifier: "en-US"),
            Locale.Language(identifier: "ja-JP"),
            Locale.Language(identifier: "ko-KR"),
        ])
        #expect(mixed.contains(.kana) && mixed.contains(.hangul))

        let all = DictationTextRules.allowedScripts(preferred: [])
        #expect(all.contains(.kana) && all.contains(.hangul) && all.contains(.han))
    }
}
