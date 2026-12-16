import Foundation

/// The writing system a scalar belongs to, for script-aware joining and suppression.
public enum DictationScript: Sendable, Hashable {
    case latin, han, kana, hangul, cyrillic, arabic, other
}

/// Text rules shared by every dictation engine and take.
public enum DictationTextRules {
    /// Joins two transcript pieces the way the language writes them: no space where
    /// both sides write no spaces (Han, kana, CJK punctuation and full-width forms);
    /// one space otherwise. Pieces are trimmed and empty pieces skipped.
    public static func join(_ committed: String, _ next: String) -> String {
        let before = committed.trimmingCharacters(in: .whitespacesAndNewlines)
        let after = next.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !before.isEmpty else { return after }
        guard !after.isEmpty else { return before }
        guard let last = before.unicodeScalars.last, let first = after.unicodeScalars.first,
              isUnspaced(last), isUnspaced(first) else {
            return before + " " + after
        }
        return before + after
    }

    /// Clean mode ends a clause it has not heard finish with "..." or "…", and a pause can
    /// commit it that way. Live text is a draft, so a word-final ellipsis is dropped and a
    /// bare one shows as nothing; the batch pass at stop keeps every ellipsis it writes.
    public static func withoutUnfinishedEllipses(_ text: String) -> String {
        text.split(separator: " ", omittingEmptySubsequences: true)
            .compactMap { token -> Substring? in
                var word = token
                while word.hasSuffix("...") || word.hasSuffix("…") {
                    word = word.dropLast(word.hasSuffix("…") ? 1 : 3)
                }
                return word.isEmpty ? nil : word
            }
            .joined(separator: " ")
    }

    /// The script of one scalar.
    public static func script(of scalar: Unicode.Scalar) -> DictationScript {
        if scalar.properties.isIdeographic { return .han }
        switch scalar.value {
        case 0x0041...0x024F, 0x1E00...0x1EFF:
            return .latin
        case 0x3040...0x30FF, 0x31F0...0x31FF, 0xFF66...0xFF9F:
            return .kana
        case 0x1100...0x11FF, 0x3130...0x318F, 0xAC00...0xD7AF:
            return .hangul
        case 0x0400...0x052F:
            return .cyrillic
        case 0x0600...0x06FF, 0x0750...0x077F, 0x08A0...0x08FF, 0xFB50...0xFDFF, 0xFE70...0xFEFF:
            return .arabic
        default:
            return .other
        }
    }

    /// The scripts the preferred languages allow: kana only when Japanese is preferred
    /// and Hangul only when Korean is; without preferences every script stays allowed.
    public static func allowedScripts(preferred: [Locale.Language]) -> Set<DictationScript> {
        guard !preferred.isEmpty else {
            return [.latin, .han, .kana, .hangul, .cyrillic, .arabic, .other]
        }
        let codes = Set(preferred.compactMap { $0.languageCode?.identifier.lowercased() })
        var scripts: Set<DictationScript> = [.latin, .han, .cyrillic, .arabic, .other]
        if codes.contains("ja") { scripts.insert(.kana) }
        if codes.contains("ko") { scripts.insert(.hangul) }
        return scripts
    }

    /// Han, kana, CJK symbols and punctuation, and full-width forms.
    private static func isUnspaced(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.properties.isIdeographic { return true }
        switch scalar.value {
        case 0x3000...0x303F, 0x3040...0x30FF, 0x31F0...0x31FF, 0xFF00...0xFFEF, 0x30FC:
            return true
        default:
            return false
        }
    }
}
