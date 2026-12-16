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

    private static let fixtureDefs: [String: String] = [
        "create-request-minimal.json": "CreateRequest",
        "create-request-full.json": "CreateRequest",
        "create-response.json": "CreateResponse",
        "create-response-minimal.json": "CreateResponse",
        "update-partial.json": "Update",
        "update-partial-preview.json": "Update",
        "update-segment-commit.json": "Update",
        "update-endpointing.json": "Update",
        "update-pause-pass-emoji.json": "Update",
        "update-pause-pass-cjk.json": "Update",
        "delete-final-response.json": "Update",
        "delete-discard-response.json": "DiscardResponse",
        "error-string.json": "ErrorResponse",
        "error-invalid-request.json": "ErrorResponse",
    ]

    @Test("Every fixture in Fixtures/wire/asr-stream round-trips through ASRStreamWire")
    func allFixturesRoundTrip() throws {
        let files = try FileManager.default
            .contentsOfDirectory(atPath: Self.fixturesDirectory.path)
            .filter { $0.hasSuffix(".json") && $0 != "schema.json" }
            .sorted()

        #expect(!files.isEmpty, "Expected fixture JSON files in Fixtures/wire/asr-stream")
        #expect(Set(files) == Set(Self.fixtureDefs.keys), "Every committed fixture file must be covered by round-trip tests")

        for file in files {
            switch Self.fixtureDefs[file] {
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

    @Test("Every fixture conforms to its schema $defs entry")
    func fixturesConformToSchema() throws {
        let schemaData = try loadFixture("schema.json")
        let root = try #require(try JSONSerialization.jsonObject(with: schemaData) as? [String: Any])
        let defs = try #require(root["$defs"] as? [String: Any])

        for file in Self.fixtureDefs.keys.sorted() {
            let defName = try #require(Self.fixtureDefs[file], "No $defs entry mapped for \(file)")
            let schema = try #require(defs[defName] as? [String: Any], "Missing $defs.\(defName)")
            let data = try loadFixture(file)
            let object = try JSONSerialization.jsonObject(with: data)
            let errors = Self.validate(value: object, schema: schema, defs: defs, path: file)
            #expect(
                errors.isEmpty,
                "\(file) does not conform to $defs.\(defName):\n\(errors.joined(separator: "\n"))"
            )
        }
    }

    private static func validate(
        value: Any,
        schema: [String: Any],
        defs: [String: Any],
        path: String
    ) -> [String] {
        var errors: [String] = []

        if let ref = schema["$ref"] as? String {
            guard ref.hasPrefix("#/$defs/") else {
                return ["\(path): unsupported $ref \(ref)"]
            }
            let name = String(ref.dropFirst("#/$defs/".count))
            guard let target = defs[name] as? [String: Any] else {
                return ["\(path): unresolved $ref \(ref)"]
            }
            errors.append(contentsOf: validate(value: value, schema: target, defs: defs, path: path))
        }

        if let oneOf = schema["oneOf"] as? [[String: Any]] {
            let matches = oneOf.contains { branch in
                validate(value: value, schema: branch, defs: defs, path: path).isEmpty
            }
            if !matches {
                errors.append("\(path): value does not match any oneOf branch")
            }
        }

        if let type = schema["type"] as? String {
            switch type {
            case "object":
                guard let object = value as? [String: Any] else {
                    errors.append("\(path): expected object")
                    return errors
                }
                let properties = schema["properties"] as? [String: Any] ?? [:]
                if let required = schema["required"] as? [String] {
                    for key in required where object[key] == nil {
                        errors.append("\(path): missing required key '\(key)'")
                    }
                }
                for key in object.keys.sorted() {
                    guard let propertySchema = properties[key] as? [String: Any] else {
                        errors.append("\(path): key '\(key)' is not listed in properties")
                        continue
                    }
                    errors.append(contentsOf: validate(
                        value: object[key]!,
                        schema: propertySchema,
                        defs: defs,
                        path: "\(path).\(key)"
                    ))
                }
            case "array":
                guard let array = value as? [Any] else {
                    errors.append("\(path): expected array")
                    return errors
                }
                if let itemSchema = schema["items"] as? [String: Any] {
                    for (index, item) in array.enumerated() {
                        errors.append(contentsOf: validate(
                            value: item,
                            schema: itemSchema,
                            defs: defs,
                            path: "\(path)[\(index)]"
                        ))
                    }
                }
            case "string":
                guard let text = value as? String else {
                    errors.append("\(path): expected string")
                    return errors
                }
                if let enumValues = schema["enum"] as? [String], !enumValues.contains(text) {
                    errors.append("\(path): '\(text)' is not one of \(enumValues)")
                }
            case "boolean":
                if !isJSONBool(value) {
                    errors.append("\(path): expected boolean")
                }
            case "integer":
                if !isJSONInteger(value) {
                    errors.append("\(path): expected integer")
                }
            case "number":
                if !isJSONNumber(value) {
                    errors.append("\(path): expected number")
                }
            default:
                errors.append("\(path): unsupported schema type \(type)")
            }
        }
        return errors
    }

    private static func isJSONBool(_ value: Any) -> Bool {
        guard let number = value as? NSNumber else { return false }
        return CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    private static func isJSONNumber(_ value: Any) -> Bool {
        guard let number = value as? NSNumber else { return false }
        return CFGetTypeID(number) != CFBooleanGetTypeID()
    }

    private static func isJSONInteger(_ value: Any) -> Bool {
        guard let number = value as? NSNumber, isJSONNumber(number) else { return false }
        let double = number.doubleValue
        return double.isFinite && double.rounded() == double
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
