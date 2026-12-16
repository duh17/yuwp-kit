import Foundation
import Testing
import DictationCore
import DictationTesting

/// Text-only, public preview cases from Oppi's `dictation-final-pass` debug preview
/// (`DictationFinalPassPreview.swift`: `Take.Script.short`, `Take.Script.long`, and the
/// landing/settling/settled fixture).
private enum PreviewCase {
    static let short = (
        committed: "You will find me continually speaking of four man, Titian, Holbein, Turnor, and Tintarat,",
        active: "in almost the same terms.",
        final: "You will find me continually speaking of four men, Titian, Holbein, Turner, and Tintoret, in almost the same terms."
    )
    static let long = (
        committed: "okay so the nightly build broke again on the release branch. i looked at the logs this morning and the blinker is complaining about a duplicate symbol in the networking module. did someone merge the retreat patch twice. it looks like the same file got added to both targets which would explain it. can you check the project file and remove the extra reference. after that run the unit tests locally before you push because the cache on the build machine is stable and it will hide the problem. I would also bump the version number since the last tag was already uploaded to the store last week. if the tests pass open a pull request against main and tag me as a reviewer. Let's not touch the database migration today, that one needs a proper review from Prius. thanks and ping me in the channel",
        active: "when it's green",
        final: "Okay, so the nightly build broke again on the release branch. I looked at the logs this morning and the linker is complaining about a duplicate symbol in the networking module. Did someone merge the retry patch twice? It looks like the same file got added to both targets, which would explain it. Can you check the project file and remove the extra reference? After that, run the unit tests locally before you push, because the cache on the build machine is stale and it will hide the problem. I would also bump the version number since the last tag was already uploaded to the store last week. If the tests pass, open a pull request against main and tag me as a reviewer. Let's not touch the database migration today; that one needs a proper review from Priya. Thanks, and ping me in the channel when it's green."
    )
    static let live = (
        committed: "so the build failed because the sim pool was locked and i think we should retry it",
        active: "after lunch",
        final: "So the build failed because the sim-pool was locked, and I think we should retry it after lunch."
    )
}

@Suite("Dictation trace rows and replay")
struct DictationTraceReplayTests {
    @Test("Trace rows round-trip through Codable")
    func traceRowsCodableRoundTrip() throws {
        let rows: [DictationTraceRow] = [
            DictationTraceRow(offsetMs: 0, event: .replaceFinalTranscript(
                text: "hello",
                snap: false,
                committed: "hel",
                active: "lo",
                words: [DictationWord(word: "hello", start: 0.1, end: 0.5)]
            )),
            DictationTraceRow(offsetMs: 100, event: .partialTranscript("par")),
            DictationTraceRow(offsetMs: 120, event: .appendFinalTranscript("tial")),
            DictationTraceRow(offsetMs: 200, event: .pausePass(DictationRevision(
                liveText: "👍 我们测试",
                revisedText: "👍 我们调试",
                characterStart: 2,
                characterSettledPrefix: 6,
                in: "👍 我们测试",
                durationMs: 75
            ))),
            DictationTraceRow(offsetMs: 250, event: .backendResolved(backend: "cohere", model: "nano")),
            DictationTraceRow(offsetMs: 300, event: .transcriptIncomplete),
            DictationTraceRow(offsetMs: 310, event: .captureLimitReached),
            DictationTraceRow(offsetMs: 320, event: .engineLost(code: "engineStopped")),
            DictationTraceRow(offsetMs: 400, event: .stop),
            DictationTraceRow(offsetMs: 410, event: .cancel),
        ]
        let data = try JSONEncoder().encode(rows)
        let decoded = try JSONDecoder().decode([DictationTraceRow].self, from: data)
        #expect(decoded == rows)
        if case .pausePass(let revision) = decoded[3].event {
            #expect(revision.startUTF16 == 3)
            #expect(revision.settledPrefixUTF16 == 7)
        } else {
            Issue.record("pausePass did not round-trip")
        }
    }

    @Test("Every preview case replays through DictationTake at fixed instants")
    func previewCasesReplay() {
        let cases = [
            ("short", PreviewCase.short),
            ("long", PreviewCase.long),
            ("live", PreviewCase.live),
        ]
        for (name, script) in cases {
            let liveFull = script.committed + " " + script.active
            let rows = [
                DictationTraceRow(offsetMs: 0, event: .replaceFinalTranscript(
                    text: liveFull,
                    snap: false,
                    committed: script.committed,
                    active: script.active,
                    words: nil
                )),
                DictationTraceRow(offsetMs: 700, event: .stop),
                DictationTraceRow(offsetMs: 700, event: .replaceFinalTranscript(
                    text: script.final,
                    snap: true,
                    committed: script.final,
                    active: "",
                    words: nil
                )),
            ]
            let clock = ManualDictationClock(start: ContinuousClock().now)
            let start = clock.now
            var take = DictationTake()

            apply(rows[0], to: &take, clock: clock, start: start)
            #expect(take.text == liveFull, "\(name): live text at 0 ms")
            #expect(take.committed == script.committed, "\(name)")
            #expect(take.active == script.active, "\(name)")
            #expect(
                take.visibleActiveSuffixLength(in: liveFull) == script.active.utf16.count,
                "\(name): volatile suffix is UTF-16"
            )

            apply(rows[1], to: &take, clock: clock, start: start)
            #expect(take.text == liveFull, "\(name): stop control leaves the take text")
            apply(rows[2], to: &take, clock: clock, start: start)
            #expect(take.text == script.final, "\(name): final text at 700 ms")
            #expect(take.committed == script.final, "\(name)")
            #expect(take.active.isEmpty, "\(name)")
            #expect(take.visibleActiveSuffixLength(in: script.final) == 0, "\(name)")

            let diff = DictationFinalPassDiff.compute(live: liveFull, final: script.final)
            #expect(diff != nil, "\(name): the preview's final pass changes words")
            if let diff {
                let landed = start.advanced(by: .milliseconds(700))
                let correction = DictationCorrection(
                    kind: .finalPass,
                    startUTF16: 0,
                    diff: diff,
                    landedAt: landed
                )
                #expect(correction.phase(at: landed, reduceMotion: false) == .landing, "\(name)")
                #expect(
                    correction.phase(at: landed.advanced(by: .milliseconds(500)), reduceMotion: false) == .settling,
                    "\(name)"
                )
                #expect(
                    correction.phase(at: landed.advanced(by: .milliseconds(1000)), reduceMotion: false) == .settled,
                    "\(name)"
                )
                #expect(correction.phase(at: landed.advanced(by: .milliseconds(999)), reduceMotion: true) == .still)
                #expect(correction.phase(at: landed.advanced(by: .milliseconds(1000)), reduceMotion: true) == .settled)
            }
        }
    }

    @Test("A pause-pass trace checks UTF-16 offsets and phases at fixed instants")
    func pausePassTraceChecksPhases() throws {
        let settledPrefix = "👍 我们去调试公园"
        let diff = try #require(DictationFinalPassDiff.compute(
            live: "测试公园",
            final: "调试公园"
        ))
        let revision = DictationRevision(
            liveText: "测试公园",
            revisedText: "调试公园",
            characterStart: 5,
            characterSettledPrefix: settledPrefix.count,
            in: settledPrefix,
            durationMs: 60
        )
        // 👍 is 1 Character / 2 UTF-16 units; prefix "👍 我们去" is 5 Characters, 6 UTF-16 units.
        #expect(settledPrefix.count == 9)
        #expect(revision.startUTF16 == 6)
        #expect(revision.settledPrefixUTF16 == 10)

        let rows = [
            DictationTraceRow(offsetMs: 0, event: .replaceFinalTranscript(
                text: settledPrefix,
                snap: false,
                committed: settledPrefix,
                active: "",
                words: nil
            )),
            DictationTraceRow(offsetMs: 300, event: .pausePass(revision)),
        ]
        let clock = ManualDictationClock(start: ContinuousClock().now)
        let start = clock.now
        var take = DictationTake()
        for row in rows {
            apply(row, to: &take, clock: clock, start: start)
        }
        #expect(take.text == settledPrefix)
        let correction = try #require(take.corrections.last)
        #expect(correction.kind == .pausePass)
        #expect(correction.startUTF16 == 6)
        #expect(correction.diff == diff)

        let landed = start.advanced(by: .milliseconds(300))
        #expect(correction.phase(at: landed, reduceMotion: false) == .landing)
        #expect(correction.phase(at: landed.advanced(by: .milliseconds(499)), reduceMotion: false) == .landing)
        #expect(correction.phase(at: landed.advanced(by: .milliseconds(500)), reduceMotion: false) == .settling)
        #expect(correction.phase(at: landed.advanced(by: .milliseconds(999)), reduceMotion: false) == .settling)
        #expect(correction.phase(at: landed.advanced(by: .milliseconds(1000)), reduceMotion: false) == .settled)
        #expect(correction.phase(at: landed.advanced(by: .milliseconds(999)), reduceMotion: true) == .still)
        #expect(correction.phase(at: landed.advanced(by: .milliseconds(1000)), reduceMotion: true) == .settled)

        // The manual clock advances to each fixed instant without wall-clock waiting.
        clock.advance(by: .milliseconds(499))
        #expect(clock.now == landed.advanced(by: .milliseconds(499)))
        #expect(correction.phase(at: clock.now, reduceMotion: false) == .landing)
        clock.advance(by: .milliseconds(501))
        #expect(correction.phase(at: clock.now, reduceMotion: false) == .settled)
    }

    @Test("ManualDictationClock sleepers wake when time advances")
    func manualClockSleep() async throws {
        let clock = ManualDictationClock(start: ContinuousClock().now)
        let deadline = clock.now.advanced(by: .milliseconds(250))
        let sleeper = Task {
            try await clock.sleep(until: deadline)
            return clock.now
        }
        await Task.yield()
        clock.advance(by: .milliseconds(249))
        #expect(!sleeper.isCancelled)
        clock.advance(by: .milliseconds(1))
        let woke = try await sleeper.value
        #expect(woke >= deadline)
    }

    private func apply(
        _ row: DictationTraceRow,
        to take: inout DictationTake,
        clock: ManualDictationClock,
        start: ContinuousClock.Instant
    ) {
        let target = start.advanced(by: .milliseconds(Int(row.offsetMs.rounded())))
        if target > clock.now {
            clock.advance(by: clock.now.duration(to: target))
        }
        switch row.event {
        case .partialTranscript(let text):
            take.apply(.partialTranscript(text), at: clock.now)
        case .appendFinalTranscript(let text):
            take.apply(.appendFinalTranscript(text), at: clock.now)
        case .replaceFinalTranscript(let text, let snap, let committed, let active, _):
            take.apply(.replaceFinalTranscript(
                text,
                snap: snap,
                committedText: committed,
                activeText: active
            ), at: clock.now)
        case .pausePass(let revision):
            take.apply(.pausePass(revision), at: clock.now)
        case .backendResolved(let backend, let model):
            take.apply(.backendResolved(backend: backend, model: model), at: clock.now)
        case .transcriptIncomplete:
            take.apply(.transcriptIncomplete, at: clock.now)
        case .captureLimitReached:
            take.apply(.captureLimitReached, at: clock.now)
        case .engineLost:
            take.apply(.engineLost(TraceReplayError()), at: clock.now)
        case .stop, .cancel:
            break
        }
    }
}

private struct TraceReplayError: Error {}
