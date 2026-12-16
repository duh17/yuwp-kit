import Foundation

/// A pause pass's revised text for a finished segment, in the take's displayed text.
///
/// All offsets are UTF-16 code units. The initializer is the one place Character
/// offsets (what the engines' strings yield) become UTF-16.
public struct DictationRevision: Sendable, Equatable, Codable {
    /// The segment's live text before the batch decode, for the change animation.
    public let liveText: String
    public let revisedText: String
    /// UTF-16 offset in the take's displayed text where `revisedText` starts.
    public let startUTF16: Int
    /// UTF-16 code units of the take's displayed text that are now settled.
    public let settledPrefixUTF16: Int
    public let durationMs: Double

    /// - Parameters:
    ///   - characterStart: `Character` offset in `text` where `revisedText` starts.
    ///   - characterSettledPrefix: `Character` count of `text` that is now settled.
    ///   - text: The take's displayed text the Character offsets index.
    public init(
        liveText: String,
        revisedText: String,
        characterStart: Int,
        characterSettledPrefix: Int,
        in text: String,
        durationMs: Double
    ) {
        self.liveText = liveText
        self.revisedText = revisedText
        self.durationMs = durationMs

        let clampedStart = min(max(characterStart, 0), text.count)
        let clampedSettled = min(max(characterSettledPrefix, 0), text.count)
        let startIndex = text.index(text.startIndex, offsetBy: clampedStart)
        let settledIndex = text.index(text.startIndex, offsetBy: clampedSettled)
        self.startUTF16 = text[..<startIndex].utf16.count
        self.settledPrefixUTF16 = text[..<settledIndex].utf16.count
    }

    /// Creates a revision whose offsets are already in UTF-16 code units
    /// (for example, decoded from the `asr-stream` wire).
    public init(
        liveText: String,
        revisedText: String,
        startUTF16: Int,
        settledPrefixUTF16: Int,
        durationMs: Double = 0
    ) {
        self.liveText = liveText
        self.revisedText = revisedText
        self.startUTF16 = max(0, startUTF16)
        self.settledPrefixUTF16 = max(0, settledPrefixUTF16)
        self.durationMs = durationMs
    }
}
