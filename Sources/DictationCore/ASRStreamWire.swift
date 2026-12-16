import Foundation

/// Codable wire types for the `yuwp-asr` HTTP streaming endpoint
/// (`/v1/audio/transcriptions/stream`).
///
/// Field names match the JSON wire (`snake_case`) verbatim. There is no wire-version
/// field; additive fields are optional and unknown fields are ignored on decode.
///
/// Units:
/// - `PausePass.startUTF16` and `settledPrefixUTF16`: UTF-16 code units indexing `Update.text`.
/// - `Word.start` and `Word.end`: seconds from session start (`Update.words` on audio append
///   is a delta of words committed since the previous response).
/// - `StreamConfig.endpointingMs` and `Update.trailingSilenceMs`: whole milliseconds.
/// - Audio request bodies: raw signed 16-bit little-endian (s16le) PCM, 16 kHz, mono.
public enum ASRStreamWire {
    /// Path prefix for stream session requests.
    public static let pathPrefix = "/v1/audio/transcriptions/stream"

    /// Optional per-session stream configuration inside `CreateRequest.stream_config`.
    public struct StreamConfig: Codable, Sendable, Equatable {
        public var contextualStrings: [String]?
        public var endpointingMs: Int?
        public var defaultHints: Bool?

        public init(
            contextualStrings: [String]? = nil,
            endpointingMs: Int? = nil,
            defaultHints: Bool? = nil
        ) {
            self.contextualStrings = contextualStrings
            self.endpointingMs = endpointingMs
            self.defaultHints = defaultHints
        }

        enum CodingKeys: String, CodingKey {
            case contextualStrings = "contextual_strings"
            case endpointingMs = "endpointing_ms"
            case defaultHints = "default_hints"
        }
    }

    /// Optional JSON body for `POST /v1/audio/transcriptions/stream[?language=<hint>]`.
    public struct CreateRequest: Codable, Sendable, Equatable {
        public var model: String?
        public var streamConfig: StreamConfig?

        public init(model: String? = nil, streamConfig: StreamConfig? = nil) {
            self.model = model
            self.streamConfig = streamConfig
        }

        enum CodingKeys: String, CodingKey {
            case model
            case streamConfig = "stream_config"
        }
    }

    /// HTTP 200 JSON body returned by `POST /v1/audio/transcriptions/stream`.
    public struct CreateResponse: Codable, Sendable, Equatable {
        public let sessionID: String
        public let contextApplied: Bool?
        public let endpointingApplied: Bool?

        public init(
            sessionID: String,
            contextApplied: Bool? = nil,
            endpointingApplied: Bool? = nil
        ) {
            self.sessionID = sessionID
            self.contextApplied = contextApplied
            self.endpointingApplied = endpointingApplied
        }

        enum CodingKeys: String, CodingKey {
            case sessionID = "session_id"
            case contextApplied = "context_applied"
            case endpointingApplied = "endpointing_applied"
        }
    }

    /// Lifecycle stage of a transcript update (`Update.update_kind`).
    ///
    /// Preserves unknown future values on decode without failing.
    public struct UpdateKind: RawRepresentable, Codable, Sendable, Hashable {
        public let rawValue: String

        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        public static let partial = Self(rawValue: "partial")
        public static let segmentCommit = Self(rawValue: "segment_commit")
        public static let final = Self(rawValue: "final")

        public init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            self.rawValue = try container.decode(String.self)
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.singleValueContainer()
            try container.encode(rawValue)
        }
    }

    /// One timed committed word on the `asr-stream` wire (seconds from session start).
    public struct Word: Codable, Sendable, Equatable {
        public let word: String
        public let start: Double
        public let end: Double

        public init(word: String, start: Double, end: Double) {
            self.word = word
            self.start = start
            self.end = end
        }

        public init(_ word: DictationWord) {
            self.word = word.word
            self.start = word.start
            self.end = word.end
        }

        public var dictationWord: DictationWord {
            DictationWord(word: word, start: start, end: end)
        }
    }

    /// Additive pause-pass revision payload on `Update.pause_pass`.
    ///
    /// `startUTF16` and `settledPrefixUTF16` are UTF-16 code-unit offsets into `Update.text`.
    public struct PausePass: Codable, Sendable, Equatable {
        public let liveText: String
        public let revisedText: String
        public let startUTF16: Int
        public let settledPrefixUTF16: Int

        public init(
            liveText: String,
            revisedText: String,
            startUTF16: Int,
            settledPrefixUTF16: Int
        ) {
            self.liveText = liveText
            self.revisedText = revisedText
            self.startUTF16 = startUTF16
            self.settledPrefixUTF16 = settledPrefixUTF16
        }

        public init(_ revision: DictationRevision) {
            self.liveText = revision.liveText
            self.revisedText = revision.revisedText
            self.startUTF16 = revision.startUTF16
            self.settledPrefixUTF16 = revision.settledPrefixUTF16
        }

        /// Maps directly to `DictationRevision` with UTF-16 offsets preserved as-is.
        public func dictationRevision(durationMs: Double = 0) -> DictationRevision {
            DictationRevision(
                liveText: liveText,
                revisedText: revisedText,
                startUTF16: startUTF16,
                settledPrefixUTF16: settledPrefixUTF16,
                durationMs: durationMs
            )
        }

        enum CodingKeys: String, CodingKey {
            case liveText = "live_text"
            case revisedText = "revised_text"
            case startUTF16 = "start_utf16"
            case settledPrefixUTF16 = "settled_prefix_utf16"
        }
    }

    /// HTTP 200 JSON body returned by `POST /v1/audio/transcriptions/stream/:id`
    /// and `DELETE /v1/audio/transcriptions/stream/:id`.
    public struct Update: Codable, Sendable, Equatable {
        public let text: String
        public let committedText: String?
        public let activeText: String?
        public let updateKind: UpdateKind?
        public let isFinal: Bool?
        public let batchCorrected: Bool?
        /// Timed words committed since the previous response (delta on feed).
        public let words: [Word]?
        public let speechActive: Bool?
        public let speechFinal: Bool?
        public let trailingSilenceMs: Int?
        /// Stop-pass model ID when a final pass ran and its text was adopted.
        public let batchModel: String?
        /// Additive pause-pass revision with UTF-16 offsets into `text`.
        public let pausePass: PausePass?

        public init(
            text: String,
            committedText: String? = nil,
            activeText: String? = nil,
            updateKind: UpdateKind? = nil,
            isFinal: Bool? = nil,
            batchCorrected: Bool? = nil,
            words: [Word]? = nil,
            speechActive: Bool? = nil,
            speechFinal: Bool? = nil,
            trailingSilenceMs: Int? = nil,
            batchModel: String? = nil,
            pausePass: PausePass? = nil
        ) {
            self.text = text
            self.committedText = committedText
            self.activeText = activeText
            self.updateKind = updateKind
            self.isFinal = isFinal
            self.batchCorrected = batchCorrected
            self.words = words
            self.speechActive = speechActive
            self.speechFinal = speechFinal
            self.trailingSilenceMs = trailingSilenceMs
            self.batchModel = batchModel
            self.pausePass = pausePass
        }

        /// Whether this update represents a segment commit (snap).
        public var isSegmentCommit: Bool {
            updateKind == .segmentCommit || batchCorrected == true
        }

        /// Maps `pausePass` directly to a `DictationRevision` (UTF-16 offsets unchanged).
        public func pausePassRevision(durationMs: Double = 0) -> DictationRevision? {
            pausePass?.dictationRevision(durationMs: durationMs)
        }

        enum CodingKeys: String, CodingKey {
            case text
            case committedText = "committed_text"
            case activeText = "active_text"
            case updateKind = "update_kind"
            case isFinal = "is_final"
            case batchCorrected = "batch_corrected"
            case words
            case speechActive = "speech_active"
            case speechFinal = "speech_final"
            case trailingSilenceMs = "trailing_silence_ms"
            case batchModel = "batch_model"
            case pausePass = "pause_pass"
        }
    }

    /// HTTP 200 JSON body returned by `DELETE /v1/audio/transcriptions/stream/:id?discard=true`.
    public struct DiscardResponse: Codable, Sendable, Equatable {
        public let sessionID: String
        public let discarded: Bool

        public init(sessionID: String, discarded: Bool) {
            self.sessionID = sessionID
            self.discarded = discarded
        }

        enum CodingKeys: String, CodingKey {
            case sessionID = "session_id"
            case discarded
        }
    }

    /// OpenAI-shaped validation error object returned on 400 stream-create errors.
    public struct ErrorDetail: Codable, Sendable, Equatable {
        public let message: String
        public let type: String
        public let param: String?
        public let code: String?

        public init(message: String, type: String, param: String? = nil, code: String? = nil) {
            self.message = message
            self.type = type
            self.param = param
            self.code = code
        }
    }

    /// Error envelope returned on non-2xx responses: either `{ "error": "..." }`
    /// (routing/session errors) or `{ "error": { "message": ..., "type": ... } }`
    /// (stream-create validation errors).
    public struct ErrorResponse: Codable, Sendable, Equatable {
        public enum Payload: Sendable, Equatable {
            case message(String)
            case detail(ErrorDetail)

            public var message: String {
                switch self {
                case .message(let text): return text
                case .detail(let detail): return detail.message
                }
            }
        }

        public let error: Payload

        public init(message: String) {
            self.error = .message(message)
        }

        public init(detail: ErrorDetail) {
            self.error = .detail(detail)
        }

        public var message: String { error.message }

        enum CodingKeys: String, CodingKey {
            case error
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            if let text = try? container.decode(String.self, forKey: .error) {
                self.error = .message(text)
            } else {
                let detail = try container.decode(ErrorDetail.self, forKey: .error)
                self.error = .detail(detail)
            }
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            switch error {
            case .message(let text):
                try container.encode(text, forKey: .error)
            case .detail(let detail):
                try container.encode(detail, forKey: .error)
            }
        }
    }
}
