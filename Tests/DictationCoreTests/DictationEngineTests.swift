import Foundation
import Testing
import DictationCore

@Suite("Dictation engine protocol types")
struct DictationEngineTests {
    @Test func keptAudioDurationFollowsSampleRate() {
        let audio = DictationKeptAudio(pcm16: Data(count: 32_000), sampleRate: 16_000)
        #expect(audio.duration == .seconds(1))
        #expect(audio.pcm16.count == 32_000)
    }

    @Test func engineMetricsRoundTripThroughCodable() throws {
        let metrics = DictationEngineMetrics(
            stepP50Ms: 12.5,
            firstCommittedMs: 420,
            decodeCount: 8,
            pausePassCount: 2,
            pausePassFailures: 1,
            liveRetention: DictationLiveRetention(committedWords: 12, missingRunMax: 2)
        )
        let data = try JSONEncoder().encode(metrics)
        let decoded = try JSONDecoder().decode(DictationEngineMetrics.self, from: data)
        #expect(decoded == metrics)
    }

    @Test func reportAndCapabilitiesAreCodable() throws {
        let report = DictationFinalPassReport(result: .timedOut, fallback: .appleOffline)
        let decoded = try JSONDecoder().decode(DictationFinalPassReport.self, from: JSONEncoder().encode(report))
        #expect(decoded == report)
        let capabilities = DictationEngineCapabilities(
            onDevice: true, pausePass: true, finalPass: true, wordTiming: true, vocabulary: true, lateVocabulary: false
        )
        #expect(try JSONDecoder().decode(DictationEngineCapabilities.self, from: JSONEncoder().encode(capabilities)) == capabilities)
    }

    @Test func takeRequestCarriesTakeOptions() {
        let request = DictationTakeRequest(
            locale: Locale(identifier: "en-US"),
            preferredLanguages: [Locale.Language(identifier: "en-US")],
            vocabulary: DictationVocabulary(phrases: ["Yuwp"]),
            finalPass: .wholeTake,
            keepAudio: true
        )
        #expect(request.vocabulary.phrases == ["Yuwp"])
        #expect(request.keepAudio)
        #expect(request.finalPass == .wholeTake)
    }
}
