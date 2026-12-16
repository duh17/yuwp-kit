import Foundation

/// One timed word of a dictation take. Times are seconds from the take's start.
public struct DictationWord: Sendable, Equatable, Codable {
    public let word: String
    public let start: Double
    public let end: Double

    public init(word: String, start: Double, end: Double) {
        self.word = word
        self.start = start
        self.end = end
    }
}
