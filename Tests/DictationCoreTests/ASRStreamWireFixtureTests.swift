import Foundation
import Testing
import DictationCore

@Suite("ASR stream wire fixtures")
struct ASRStreamWireFixtureTests {
    private static var fixturesDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/wire/asr-stream", isDirectory: true)
    }

    private func loadFixture(_ name: String) throws -> Data {
        try Data(contentsOf: Self.fixturesDirectory.appendingPathComponent(name))
    }

    private func assertJSONRoundTrip<T: Codable & Equatable>(
        _ type: T.Type,
        fixture name: String
    ) throws -> T {
        let originalData = try loadFixture(name)
        let decoded = try JSONDecoder().decode(T.self, from: originalData)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let reencodedData = try encoder.encode(decoded)

        let originalObject = try JSONSerialization.jsonObject(with: originalData) as? NSObject
        let reencodedObject = try JSONSerialization.jsonObject(with: reencodedData) as? NSObject
        #expect(
            originalObject == reencodedObject,
            "Fixture \(name) did not round-trip to equivalent JSON.\nRe-encoded: \(String(decoding: reencodedData, as: UTF8.self))"
        )

        let redecoded = try JSONDecoder().decode(T.self, from: reencodedData)
        #expect(redecoded == decoded, "Fixture \(name) did not re-decode to an equal value")
        return decoded
    }

    @Test("Schema file is valid JSON documenting units and message definitions")
    func schemaDocumentIsValid() throws {
        let data = try loadFixture("schema.json")
        let root = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let description = try #require(root["description"] as? String)
        #expect(description.contains("UTF-16"))
        #expect(description.contains("s16le"))
        #expect(description.contains("16 kHz"))
        #expect(description.contains("mono"))

        let defs = try #require(root["$defs"] as? [String: Any])
        for expected in [
            "StreamConfig",
            "CreateRequest",
            "CreateResponse",
            "UpdateKind",
            "Word",
            "PausePass",
            "Update",
            "DiscardResponse",
            "ErrorDetail",
            "ErrorResponse",
        ] {
            #expect(defs[expected] != nil, "Missing $defs.\(expected) in schema.json")
        }
    }

    @Test("Every fixture in Fixtures/wire/asr-stream round-trips through ASRStreamWire")
    func allFixturesRoundTrip() throws {
        let files = try FileManager.default
            .contentsOfDirectory(atPath: Self.fixturesDirectory.path)
            .filter { $0.hasSuffix(".json") && $0 != "schema.json" }
            .sorted()

        #expect(!files.isEmpty, "Expected fixture JSON files in Fixtures/wire/asr-stream")

        let expectedKinds: [String: String] = [
            "create-request-minimal.json": "CreateRequest",
            "create-request-full.json": "CreateRequest",
            "create-response.json": "CreateResponse",
            "create-response-minimal.json": "CreateResponse",
            "update-partial.json": "Update",
            "update-segment-commit.json": "Update",
            "update-endpointing.json": "Update",
            "update-pause-pass-emoji.json": "Update",
            "update-pause-pass-cjk.json": "Update",
            "delete-final-response.json": "Update",
            "delete-discard-response.json": "DiscardResponse",
            "error-string.json": "ErrorResponse",
            "error-invalid-request.json": "ErrorResponse",
        ]

        #expect(Set(files) == Set(expectedKinds.keys), "Every committed fixture file must be covered by round-trip tests")

        for file in files {
            switch expectedKinds[file] {
            case "CreateRequest":
                _ = try assertJSONRoundTrip(ASRStreamWire.CreateRequest.self, fixture: file)
            case "CreateResponse":
                _ = try assertJSONRoundTrip(ASRStreamWire.CreateResponse.self, fixture: file)
            case "Update":
                _ = try assertJSONRoundTrip(ASRStreamWire.Update.self, fixture: file)
            case "DiscardResponse":
                _ = try assertJSONRoundTrip(ASRStreamWire.DiscardResponse.self, fixture: file)
            case "ErrorResponse":
                _ = try assertJSONRoundTrip(ASRStreamWire.ErrorResponse.self, fixture: file)
            default:
                Issue.record("Unhandled fixture kind for \(file)")
            }
        }
    }

    @Test("Emoji pause_pass fixture UTF-16 offsets index the exact revised substring and diff marks")
    func emojiPausePassOffsetsIndexRightSubstring() throws {
        let update = try assertJSONRoundTrip(ASRStreamWire.Update.self, fixture: "update-pause-pass-emoji.json")
        let revision = try #require(update.pausePassRevision())

        // 👍 is 1 Character and 2 UTF-16 code units.
        #expect(update.text.count == 31)
        #expect(update.text.utf16.count == 32)
        #expect(revision.startUTF16 == 3)
        #expect(revision.settledPrefixUTF16 == 27)

        let nsText = update.text as NSString
        let settledPrefix = nsText.substring(with: NSRange(location: 0, length: revision.settledPrefixUTF16))
        #expect(settledPrefix == update.committedText)

        let revisedSlice = nsText.substring(
            with: NSRange(location: revision.startUTF16, length: revision.settledPrefixUTF16 - revision.startUTF16)
        )
        #expect(revisedSlice == revision.revisedText)

        // Contrast: treating start_utf16=3 as a Character offset would skip "G" in "Great".
        let wrongCharStart = update.text.index(update.text.startIndex, offsetBy: revision.startUTF16)
        #expect(!update.text[wrongCharStart...].hasPrefix(revision.revisedText))

        // Applying the update and pause pass to DictationTake places the diff mark on "linker".
        var take = DictationTake()
        let now = ContinuousClock().now
        take.apply(
            .replaceFinalTranscript(
                update.text,
                snap: update.isSegmentCommit,
                committedText: update.committedText,
                activeText: update.activeText
            ),
            at: now
        )
        let change = take.apply(.pausePass(revision), at: now)
        #expect(change.correctionAdded)

        let correction = try #require(take.corrections.last)
        #expect(correction.startUTF16 == 3)
        let changedRange = try #require(correction.marks.wordRanges.first)
        let shifted = NSRange(
            location: correction.startUTF16 + changedRange.location,
            length: changedRange.length
        )
        #expect(nsText.substring(with: shifted) == "linker")
    }

    @Test("CJK pause_pass fixture UTF-16 offsets index the exact revised substring and diff marks")
    func cjkPausePassOffsetsIndexRightSubstring() throws {
        let update = try assertJSONRoundTrip(ASRStreamWire.Update.self, fixture: "update-pause-pass-cjk.json")
        let revision = try #require(update.pausePassRevision())

        // "我们今天" is 4 UTF-16 code units (12 UTF-8 bytes).
        #expect("我们今天".utf16.count == 4)
        #expect("我们今天".utf8.count == 12)
        #expect(revision.startUTF16 == 4)
        #expect(revision.settledPrefixUTF16 == 9)

        let nsText = update.text as NSString
        let settledPrefix = nsText.substring(with: NSRange(location: 0, length: revision.settledPrefixUTF16))
        #expect(settledPrefix == update.committedText)

        let revisedSlice = nsText.substring(
            with: NSRange(location: revision.startUTF16, length: revision.settledPrefixUTF16 - revision.startUTF16)
        )
        #expect(revisedSlice == revision.revisedText)
        #expect(nsText.substring(from: revision.settledPrefixUTF16) == update.activeText)

        var take = DictationTake()
        let now = ContinuousClock().now
        take.apply(
            .replaceFinalTranscript(
                update.text,
                snap: update.isSegmentCommit,
                committedText: update.committedText,
                activeText: update.activeText
            ),
            at: now
        )
        let change = take.apply(.pausePass(revision), at: now)
        #expect(change.correctionAdded)

        let correction = try #require(take.corrections.last)
        #expect(correction.startUTF16 == 4)
        let changedRange = try #require(correction.marks.wordRanges.first)
        let shifted = NSRange(
            location: correction.startUTF16 + changedRange.location,
            length: changedRange.length
        )
        #expect(nsText.substring(with: shifted).contains("调"))
    }

    @Test("Unknown additive fields and future update kinds are ignored cleanly on decode")
    func forwardCompatibilityIgnoresUnknownFields() throws {
        let createJSON = Data("""
        {
          "session_id": "abc123",
          "context_applied": true,
          "endpointing_applied": false,
          "future_flag": 42
        }
        """.utf8)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: createJSON)
        #expect(created.sessionID == "abc123")
        #expect(created.contextApplied == true)
        #expect(created.endpointingApplied == false)

        let updateJSON = Data("""
        {
          "text": "hello world",
          "committed_text": "hello",
          "active_text": "world",
          "update_kind": "future_kind",
          "is_final": false,
          "unknown_nested": {"a": [1, 2, 3]}
        }
        """.utf8)
        let update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: updateJSON)
        #expect(update.text == "hello world")
        #expect(update.updateKind == ASRStreamWire.UpdateKind(rawValue: "future_kind"))
        #expect(!update.isSegmentCommit)
    }

    @Test("Update words convert cleanly to DictationWord deltas")
    func wordsConvertToDictationWords() throws {
        let update = try assertJSONRoundTrip(ASRStreamWire.Update.self, fixture: "update-segment-commit.json")
        let words = try #require(update.words).map(\.dictationWord)
        #expect(words == [
            DictationWord(word: "ask", start: 2.4, end: 2.72),
            DictationWord(word: "not", start: 2.72, end: 3.04),
        ])
    }
}
