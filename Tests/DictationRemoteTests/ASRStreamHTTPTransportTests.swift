import DictationCore
@testable import DictationRemote
import Foundation
import Testing

/// Per-host `URLProtocol` stub so concurrent Swift Testing cases stay isolated.
/// Handlers run off the loading thread so concurrent requests and cancellation can be tested.
private final class StubURLProtocol: URLProtocol, @unchecked Sendable {
    typealias Handler = @Sendable (URLRequest, Data) throws -> (HTTPURLResponse, Data)

    private static let lock = NSLock()
    private nonisolated(unsafe) static var handlers: [String: Handler] = [:]
    private nonisolated(unsafe) static var stopHandlers: [String: @Sendable (URLRequest) -> Void] = [:]

    private let stateLock = NSLock()
    private var stopped = false

    static func makeSession(
        onStop: (@Sendable (URLRequest) -> Void)? = nil,
        handler: @escaping Handler
    ) -> (URLSession, URL, () -> Void) {
        let host = "asr-stub-\(UUID().uuidString.lowercased()).local"
        lock.lock()
        handlers[host] = handler
        if let onStop {
            stopHandlers[host] = onStop
        }
        lock.unlock()

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubURLProtocol.self]
        let session = URLSession(configuration: config)
        let baseURL = URL(string: "http://\(host):7936")!
        let cleanup: () -> Void = {
            session.invalidateAndCancel()
            lock.lock()
            handlers.removeValue(forKey: host)
            stopHandlers.removeValue(forKey: host)
            lock.unlock()
        }
        return (session, baseURL, cleanup)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let host = request.url?.host ?? ""
        Self.lock.lock()
        let handler = Self.handlers[host]
        Self.lock.unlock()

        guard let handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
            return
        }

        let body = Self.readBody(from: request)
        let request = self.request
        DispatchQueue.global().async { [weak self] in
            do {
                let (response, data) = try handler(request, body)
                guard let self, !self.isStopped else { return }
                self.client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                self.client?.urlProtocol(self, didLoad: data)
                self.client?.urlProtocolDidFinishLoading(self)
            } catch {
                guard let self, !self.isStopped else { return }
                self.client?.urlProtocol(self, didFailWithError: error)
            }
        }
    }

    override func stopLoading() {
        let wasStopped: Bool = {
            stateLock.lock()
            defer { stateLock.unlock() }
            let previous = stopped
            stopped = true
            return previous
        }()
        guard !wasStopped else { return }
        let host = request.url?.host ?? ""
        Self.lock.lock()
        let stopHandler = Self.stopHandlers[host]
        Self.lock.unlock()
        stopHandler?(request)
    }

    private var isStopped: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return stopped
    }

    private static func readBody(from request: URLRequest) -> Data {
        if let body = request.httpBody {
            return body
        }
        guard let stream = request.httpBodyStream else {
            return Data()
        }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return data
    }
}

private final class LockedRecorder<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Value] = []

    func append(_ value: Value) {
        lock.lock()
        values.append(value)
        lock.unlock()
    }

    func snapshot() -> [Value] {
        lock.lock()
        defer { lock.unlock() }
        return values
    }
}

private struct RecordedRequest: Sendable {
    let method: String
    let path: String
    let query: String?
    let contentType: String?
    let body: Data
}

private func jsonResponse(url: URL, status: Int = 200, _ value: some Encodable) throws -> (HTTPURLResponse, Data) {
    let data = try JSONEncoder().encode(value)
    let response = HTTPURLResponse(
        url: url,
        statusCode: status,
        httpVersion: "HTTP/1.1",
        headerFields: ["Content-Type": "application/json"]
    )!
    return (response, data)
}

@Suite("ASRStreamHTTPTransport")
struct ASRStreamHTTPTransportTests {
    @Test("Drives create, PCM audio chunks, live updates, pause pass, words, and stop")
    func createAudioUpdatesAndStop() async throws {
        let recorded = LockedRecorder<RecordedRequest>()
        let feedCounter = LockedRecorder<Int>()

        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, body in
            let url = request.url!
            let method = request.httpMethod ?? "GET"
            recorded.append(RecordedRequest(
                method: method,
                path: url.path,
                query: url.query,
                contentType: request.value(forHTTPHeaderField: "Content-Type"),
                body: body
            ))

            if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(
                        sessionID: "sess-001",
                        contextApplied: true,
                        endpointingApplied: false
                    )
                )
            }

            if method == "POST", url.path == "/v1/audio/transcriptions/stream/sess-001" {
                feedCounter.append(1)
                let index = feedCounter.snapshot().count
                if index == 1 {
                    return try jsonResponse(
                        url: url,
                        ASRStreamWire.Update(
                            text: "👍 Great work on the blinker",
                            committedText: "",
                            activeText: "👍 Great work on the blinker",
                            updateKind: .partial,
                            isFinal: false,
                            words: [
                                ASRStreamWire.Word(word: "Great", start: 0.2, end: 0.5),
                            ]
                        )
                    )
                }
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "👍 Great work on the linker",
                        committedText: "👍 Great work on the linker",
                        activeText: "",
                        updateKind: .segmentCommit,
                        isFinal: false,
                        batchCorrected: true,
                        words: [
                            ASRStreamWire.Word(word: "linker", start: 1.1, end: 1.5),
                        ],
                        pausePass: ASRStreamWire.PausePass(
                            liveText: "Great work on the blinker",
                            revisedText: "Great work on the linker",
                            startUTF16: 3,
                            settledPrefixUTF16: 27
                        )
                    )
                )
            }

            if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/sess-001" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "👍 Great work on the linker.",
                        committedText: "👍 Great work on the linker.",
                        activeText: "",
                        updateKind: .final,
                        isFinal: true,
                        batchModel: "cohere-transcribe-2"
                    )
                )
            }

            return try jsonResponse(
                url: url,
                status: 404,
                ASRStreamWire.ErrorResponse(message: "unexpected request")
            )
        }
        defer { cleanup() }

        let transport = ASRStreamHTTPTransport(
            endpoint: baseURL,
            model: "qwen3-asr-0.6b",
            session: session
        )

        let eventsTask = Task<[DictationEvent], Never> {
            var collected: [DictationEvent] = []
            for await event in transport.updates {
                collected.append(event)
            }
            return collected
        }

        let info = try await transport.start(vocabulary: ["Yuwp", "Qwen3-ASR"], language: "English")
        #expect(info == DictationEngineInfo(backend: "asr-stream", model: "qwen3-asr-0.6b", vocabularyApplied: true))

        let pcm1 = Data([0x01, 0x02, 0x03, 0x04])
        let pcm2 = Data([0x10, 0x20, 0x30, 0x40])
        try await transport.sendAudio(Data()) // empty audio is a no-op
        try await transport.sendAudio(pcm1)
        try await transport.sendAudio(pcm2)

        let finalResult = try await transport.stop()
        let events = await eventsTask.value

        #expect(finalResult == DictationTransportFinal(
            text: "👍 Great work on the linker.",
            committedText: "👍 Great work on the linker.",
            activeText: "",
            words: [
                DictationWord(word: "Great", start: 0.2, end: 0.5),
                DictationWord(word: "linker", start: 1.1, end: 1.5),
            ],
            incomplete: false,
            batchModel: "cohere-transcribe-2"
        ))

        // Verify emitted events: partial, segment_commit, pause_pass.
        #expect(events.count == 3)
        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = events[0] {
            #expect(text == "👍 Great work on the blinker")
            #expect(!snap)
            #expect(committed == "")
            #expect(active == "👍 Great work on the blinker")
        } else {
            Issue.record("Expected first event to be replaceFinalTranscript partial")
        }

        if case .replaceFinalTranscript(let text, let snap, let committed, let active) = events[1] {
            #expect(text == "👍 Great work on the linker")
            #expect(snap)
            #expect(committed == "👍 Great work on the linker")
            #expect(active == "")
        } else {
            Issue.record("Expected second event to be replaceFinalTranscript segment_commit")
        }

        if case .pausePass(let revision) = events[2] {
            #expect(revision.liveText == "Great work on the blinker")
            #expect(revision.revisedText == "Great work on the linker")
            #expect(revision.startUTF16 == 3)
            #expect(revision.settledPrefixUTF16 == 27)
        } else {
            Issue.record("Expected third event to be pausePass")
        }

        // Verify wire-level HTTP requests.
        let requests = recorded.snapshot()
        #expect(requests.count == 4)

        #expect(requests[0].method == "POST")
        #expect(requests[0].path == "/v1/audio/transcriptions/stream")
        #expect(requests[0].query == "language=English")
        #expect(requests[0].contentType == "application/json")
        let createBody = try JSONDecoder().decode(ASRStreamWire.CreateRequest.self, from: requests[0].body)
        #expect(createBody == ASRStreamWire.CreateRequest(
            model: "qwen3-asr-0.6b",
            streamConfig: ASRStreamWire.StreamConfig(contextualStrings: ["Yuwp", "Qwen3-ASR"])
        ))

        #expect(requests[1].method == "POST")
        #expect(requests[1].path == "/v1/audio/transcriptions/stream/sess-001")
        #expect(requests[1].contentType == "application/octet-stream")
        #expect(requests[1].body == pcm1)

        #expect(requests[2].method == "POST")
        #expect(requests[2].path == "/v1/audio/transcriptions/stream/sess-001")
        #expect(requests[2].body == pcm2)

        #expect(requests[3].method == "DELETE")
        #expect(requests[3].path == "/v1/audio/transcriptions/stream/sess-001")
        #expect(requests[3].query == nil)
    }

    @Test("Cancel sends DELETE with discard=true and closes the updates stream")
    func cancelSendsDiscardAndClosesStream() async throws {
        let discardSignal = AsyncStream.makeStream(of: RecordedRequest.self)

        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, body in
            let url = request.url!
            let method = request.httpMethod ?? "GET"

            if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(sessionID: "sess-cancel", contextApplied: false, endpointingApplied: false)
                )
            }
            if method == "POST", url.path == "/v1/audio/transcriptions/stream/sess-cancel" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "hello",
                        committedText: "",
                        activeText: "hello",
                        updateKind: .partial,
                        isFinal: false
                    )
                )
            }
            if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/sess-cancel" {
                discardSignal.continuation.yield(RecordedRequest(
                    method: method,
                    path: url.path,
                    query: url.query,
                    contentType: request.value(forHTTPHeaderField: "Content-Type"),
                    body: body
                ))
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.DiscardResponse(sessionID: "sess-cancel", discarded: true)
                )
            }
            return try jsonResponse(url: url, status: 404, ASRStreamWire.ErrorResponse(message: "not found"))
        }
        defer { cleanup() }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        let eventsTask = Task<[DictationEvent], Never> {
            var collected: [DictationEvent] = []
            for await event in transport.updates {
                collected.append(event)
            }
            return collected
        }

        let info = try await transport.start(vocabulary: [], language: nil)
        #expect(info == nil)
        try await transport.sendAudio(Data([0x00, 0x01]))
        transport.cancel()
        transport.cancel() // idempotent
        await transport.waitForPendingDiscard()

        let events = await eventsTask.value
        #expect(events.count == 1)

        var iterator = discardSignal.stream.makeAsyncIterator()
        let discardRequest = await iterator.next()
        #expect(discardRequest?.method == "DELETE")
        #expect(discardRequest?.path == "/v1/audio/transcriptions/stream/sess-cancel")
        #expect(discardRequest?.query == "discard=true")

        await #expect(throws: ASRStreamTransportError.sessionClosed) {
            try await transport.sendAudio(Data([0x01, 0x02]))
        }
        await #expect(throws: ASRStreamTransportError.sessionClosed) {
            _ = try await transport.stop()
        }
    }

    @Test("HTTP 404 during sendAudio emits engineLost and throws structured HTTP error")
    func feedNotFoundEmitsEngineLost() async throws {
        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, _ in
            let url = request.url!
            if request.httpMethod == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(sessionID: "sess-lost", contextApplied: false, endpointingApplied: false)
                )
            }
            return try jsonResponse(
                url: url,
                status: 404,
                ASRStreamWire.ErrorResponse(message: "session not found")
            )
        }
        defer { cleanup() }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        let eventsTask = Task<[DictationEvent], Never> {
            var collected: [DictationEvent] = []
            for await event in transport.updates {
                collected.append(event)
            }
            return collected
        }

        _ = try await transport.start(vocabulary: [], language: nil)
        await #expect(throws: ASRStreamTransportError.httpError(statusCode: 404, message: "session not found")) {
            try await transport.sendAudio(Data([0x01, 0x02]))
        }
        transport.cancel()
        await transport.waitForPendingDiscard()

        let events = await eventsTask.value
        #expect(events.count == 1)
        if case .engineLost(let error) = events[0] {
            let coded = error as? ASRStreamTransportError
            #expect(coded == .httpError(statusCode: 404, message: "session not found"))
            #expect(coded?.code == "http_404")
        } else {
            Issue.record("Expected engineLost event on HTTP 404")
        }
    }

    @Test("HTTP 400 validation error on create surfaces OpenAI-style error message")
    func createValidationErrorSurfacesMessage() async throws {
        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, _ in
            let url = request.url!
            return try jsonResponse(
                url: url,
                status: 400,
                ASRStreamWire.ErrorResponse(
                    detail: ASRStreamWire.ErrorDetail(
                        message: "stream_config.endpointing_ms must be an integer from 0 to 5000.",
                        type: "invalid_request_error",
                        param: "stream_config.endpointing_ms"
                    )
                )
            )
        }
        defer { cleanup() }

        let transport = ASRStreamHTTPTransport(
            endpoint: baseURL.appendingPathComponent("v1/audio/transcriptions/stream"),
            model: nil,
            session: session
        )

        await #expect(
            throws: ASRStreamTransportError.httpError(
                statusCode: 400,
                message: "stream_config.endpointing_ms must be an integer from 0 to 5000."
            )
        ) {
            _ = try await transport.start(vocabulary: [], language: nil)
        }
    }

    @Test("Cancel cancels a pending create request and start fails promptly")
    func cancelCancelsPendingCreate() async throws {
        let createEntered = AsyncStream.makeStream(of: Void.self)
        let createStopped = AsyncStream.makeStream(of: Void.self)
        let releaseCreate = DispatchSemaphore(value: 0)

        let (session, baseURL, cleanup) = StubURLProtocol.makeSession(onStop: { request in
            guard request.url?.path == "/v1/audio/transcriptions/stream" else { return }
            createStopped.continuation.yield(())
            releaseCreate.signal()
        }) { request, _ in
            let url = request.url!
            if request.httpMethod == "POST", url.path == "/v1/audio/transcriptions/stream" {
                createEntered.continuation.yield(())
                _ = releaseCreate.wait(timeout: .now() + 5)
                throw URLError(.cancelled)
            }
            return try jsonResponse(url: url, status: 404, ASRStreamWire.ErrorResponse(message: "unexpected request"))
        }
        defer {
            releaseCreate.signal()
            cleanup()
        }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        let startTask = Task {
            try await transport.start(vocabulary: [], language: nil)
        }

        var enteredIterator = createEntered.stream.makeAsyncIterator()
        #expect(await enteredIterator.next() != nil)

        transport.cancel()

        var stoppedIterator = createStopped.stream.makeAsyncIterator()
        #expect(await stoppedIterator.next() != nil)
        await #expect(throws: ASRStreamTransportError.sessionClosed) {
            _ = try await startTask.value
        }
    }

    @Test("Cancel cancels an in-flight audio send and discards the session")
    func cancelCancelsInFlightSend() async throws {
        let feedEntered = AsyncStream.makeStream(of: Void.self)
        let feedStopped = AsyncStream.makeStream(of: Void.self)
        let releaseFeed = DispatchSemaphore(value: 0)
        let discardSignal = AsyncStream.makeStream(of: RecordedRequest.self)

        let (session, baseURL, cleanup) = StubURLProtocol.makeSession(onStop: { request in
            guard request.httpMethod == "POST",
                  request.url?.path == "/v1/audio/transcriptions/stream/sess-feed"
            else { return }
            feedStopped.continuation.yield(())
            releaseFeed.signal()
        }) { request, body in
            let url = request.url!
            let method = request.httpMethod ?? "GET"

            if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(sessionID: "sess-feed", contextApplied: false, endpointingApplied: false)
                )
            }
            if method == "POST", url.path == "/v1/audio/transcriptions/stream/sess-feed" {
                feedEntered.continuation.yield(())
                _ = releaseFeed.wait(timeout: .now() + 5)
                throw URLError(.cancelled)
            }
            if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/sess-feed" {
                discardSignal.continuation.yield(RecordedRequest(
                    method: method,
                    path: url.path,
                    query: url.query,
                    contentType: request.value(forHTTPHeaderField: "Content-Type"),
                    body: body
                ))
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.DiscardResponse(sessionID: "sess-feed", discarded: true)
                )
            }
            return try jsonResponse(url: url, status: 404, ASRStreamWire.ErrorResponse(message: "unexpected request"))
        }
        defer {
            releaseFeed.signal()
            cleanup()
        }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        _ = try await transport.start(vocabulary: [], language: nil)

        let sendTask = Task {
            try await transport.sendAudio(Data([0x01, 0x02]))
        }
        var enteredIterator = feedEntered.stream.makeAsyncIterator()
        #expect(await enteredIterator.next() != nil)

        transport.cancel()

        var stoppedIterator = feedStopped.stream.makeAsyncIterator()
        #expect(await stoppedIterator.next() != nil)
        await #expect(throws: ASRStreamTransportError.sessionClosed) {
            try await sendTask.value
        }

        var discardIterator = discardSignal.stream.makeAsyncIterator()
        let discardRequest = await discardIterator.next()
        #expect(discardRequest?.method == "DELETE")
        #expect(discardRequest?.query == "discard=true")
        await transport.waitForPendingDiscard()
    }

    @Test("stop waits for an in-flight send and keeps its words")
    func stopWithSendInFlightKeepsWords() async throws {
        let feedEntered = AsyncStream.makeStream(of: Void.self)
        let releaseFeed = DispatchSemaphore(value: 0)
        let recorded = LockedRecorder<RecordedRequest>()

        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, body in
            let url = request.url!
            let method = request.httpMethod ?? "GET"
            recorded.append(RecordedRequest(
                method: method,
                path: url.path,
                query: url.query,
                contentType: request.value(forHTTPHeaderField: "Content-Type"),
                body: body
            ))

            if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(sessionID: "sess-stop", contextApplied: false, endpointingApplied: false)
                )
            }
            if method == "POST", url.path == "/v1/audio/transcriptions/stream/sess-stop" {
                feedEntered.continuation.yield(())
                _ = releaseFeed.wait(timeout: .now() + 5)
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "tail words",
                        committedText: "tail words",
                        activeText: "",
                        updateKind: .segmentCommit,
                        isFinal: false,
                        batchCorrected: true,
                        words: [ASRStreamWire.Word(word: "tail", start: 2.0, end: 2.4)]
                    )
                )
            }
            if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/sess-stop" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "tail words.",
                        committedText: "tail words.",
                        activeText: "",
                        updateKind: .final,
                        isFinal: true
                    )
                )
            }
            return try jsonResponse(url: url, status: 404, ASRStreamWire.ErrorResponse(message: "unexpected request"))
        }
        defer {
            releaseFeed.signal()
            cleanup()
        }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        _ = try await transport.start(vocabulary: [], language: nil)

        let sendTask = Task {
            try await transport.sendAudio(Data([0x01, 0x02]))
        }
        var enteredIterator = feedEntered.stream.makeAsyncIterator()
        #expect(await enteredIterator.next() != nil)

        let stopTask = Task {
            try await transport.stop()
        }
        try await Task.sleep(for: .milliseconds(100))
        #expect(!recorded.snapshot().contains { $0.method == "DELETE" })

        releaseFeed.signal()

        let final = try await stopTask.value
        try await sendTask.value

        #expect(final.text == "tail words.")
        #expect(final.words == [DictationWord(word: "tail", start: 2.0, end: 2.4)])
        #expect(final.incomplete == false)
        #expect(recorded.snapshot().map(\.method) == ["POST", "POST", "DELETE"])
    }

    @Test("Concurrent sendAudio calls reach the server in call order")
    func concurrentSendsReachServerInOrder() async throws {
        let firstEntered = AsyncStream.makeStream(of: Void.self)
        let releaseFirst = DispatchSemaphore(value: 0)
        let completedBodies = LockedRecorder<Data>()
        let pcm1 = Data([0x01, 0x02])
        let pcm2 = Data([0x03, 0x04])

        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, body in
            let url = request.url!
            let method = request.httpMethod ?? "GET"

            if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(sessionID: "sess-order", contextApplied: false, endpointingApplied: false)
                )
            }
            if method == "POST", url.path == "/v1/audio/transcriptions/stream/sess-order" {
                if body == pcm1 {
                    firstEntered.continuation.yield(())
                    _ = releaseFirst.wait(timeout: .now() + 5)
                }
                completedBodies.append(body)
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "",
                        committedText: "",
                        activeText: "",
                        updateKind: .partial,
                        isFinal: false
                    )
                )
            }
            if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/sess-order" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "",
                        committedText: "",
                        activeText: "",
                        updateKind: .final,
                        isFinal: true
                    )
                )
            }
            return try jsonResponse(url: url, status: 404, ASRStreamWire.ErrorResponse(message: "unexpected request"))
        }
        defer {
            releaseFirst.signal()
            cleanup()
        }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        _ = try await transport.start(vocabulary: [], language: nil)

        let firstTask = Task {
            try await transport.sendAudio(pcm1)
        }
        var enteredIterator = firstEntered.stream.makeAsyncIterator()
        #expect(await enteredIterator.next() != nil)

        let secondTask = Task {
            try await transport.sendAudio(pcm2)
        }
        try await Task.sleep(for: .milliseconds(100))
        releaseFirst.signal()

        try await firstTask.value
        try await secondTask.value
        _ = try await transport.stop()

        #expect(completedBodies.snapshot() == [pcm1, pcm2])
    }

    @Test("A send that 404s marks the final transcript incomplete")
    func send404MarksFinalIncomplete() async throws {
        let (session, baseURL, cleanup) = StubURLProtocol.makeSession { request, _ in
            let url = request.url!
            let method = request.httpMethod ?? "GET"

            if method == "POST", url.path == "/v1/audio/transcriptions/stream" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.CreateResponse(sessionID: "sess-gone", contextApplied: false, endpointingApplied: false)
                )
            }
            if method == "POST", url.path == "/v1/audio/transcriptions/stream/sess-gone" {
                return try jsonResponse(
                    url: url,
                    status: 404,
                    ASRStreamWire.ErrorResponse(message: "session not found")
                )
            }
            if method == "DELETE", url.path == "/v1/audio/transcriptions/stream/sess-gone" {
                return try jsonResponse(
                    url: url,
                    ASRStreamWire.Update(
                        text: "hello",
                        committedText: "hello",
                        activeText: "",
                        updateKind: .final,
                        isFinal: true
                    )
                )
            }
            return try jsonResponse(url: url, status: 404, ASRStreamWire.ErrorResponse(message: "unexpected request"))
        }
        defer { cleanup() }

        let transport = ASRStreamHTTPTransport(endpoint: baseURL, model: nil, session: session)
        _ = try await transport.start(vocabulary: [], language: nil)

        await #expect(throws: ASRStreamTransportError.httpError(statusCode: 404, message: "session not found")) {
            try await transport.sendAudio(Data([0x01, 0x02]))
        }
        let final = try await transport.stop()
        #expect(final.text == "hello")
        #expect(final.incomplete)
        #expect(final.words == nil)
    }
}
