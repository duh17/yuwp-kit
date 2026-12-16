import DictationCore
import Foundation

/// Errors thrown by `ASRStreamHTTPTransport`.
public enum ASRStreamTransportError: Error, Sendable, Equatable, DictationCodedError, LocalizedError {
    case invalidEndpoint
    case alreadyStarted
    case notStarted
    case sessionClosed
    case httpError(statusCode: Int, message: String?)
    case invalidResponse(String)

    public var code: String {
        switch self {
        case .invalidEndpoint: "invalid_endpoint"
        case .alreadyStarted: "already_started"
        case .notStarted: "not_started"
        case .sessionClosed: "session_closed"
        case .httpError(let statusCode, _): "http_\(statusCode)"
        case .invalidResponse: "invalid_response"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .invalidEndpoint:
            return "Invalid ASR stream endpoint URL."
        case .alreadyStarted:
            return "ASR stream transport has already been started."
        case .notStarted:
            return "ASR stream transport has not been started."
        case .sessionClosed:
            return "ASR stream session is already closed."
        case .httpError(let statusCode, let message):
            if let message, !message.isEmpty {
                return "ASR stream HTTP \(statusCode): \(message)"
            }
            return "ASR stream HTTP \(statusCode)."
        case .invalidResponse(let detail):
            return "Invalid ASR stream response: \(detail)"
        }
    }
}

/// HTTP `DictationTransport` client for `yuwp-asr`'s `/v1/audio/transcriptions/stream` API.
///
/// Drives the three-step HTTP lifecycle using `DictationCore`'s `ASRStreamWire` Codable types:
/// - `POST /v1/audio/transcriptions/stream[?language=<hint>]` to create a session
/// - `POST /v1/audio/transcriptions/stream/:id` with raw s16le 16 kHz mono PCM chunks
/// - `DELETE /v1/audio/transcriptions/stream/:id` to stop and retrieve the final transcript,
///   or `DELETE /v1/audio/transcriptions/stream/:id?discard=true` on `cancel()`.
///
/// Audio sends run one at a time in call order; `stop()` waits for every send queued before
/// it sends the finalize `DELETE` and reads the collected words.
public final class ASRStreamHTTPTransport: DictationTransport, @unchecked Sendable {
    public let updates: AsyncStream<DictationEvent>

    private enum Phase {
        case idle
        case starting
        case active(sessionID: String)
        case stopping(sessionID: String)
        case stopped
        case cancelled
    }

    private struct State {
        var phase: Phase = .idle
        var accumulatedWords: [DictationWord] = []
        var audioLost = false
        var sendTail: Task<Void, Error>?
        var inFlightRequests: [UUID: Task<Data, Error>] = [:]
        var discardTask: Task<Void, Never>?
        var discardRequest: URLSessionDataTask?
    }

    private let baseStreamURL: URL
    private let model: String?
    private let session: URLSession
    private let updatesContinuation: AsyncStream<DictationEvent>.Continuation
    private let lock = NSLock()
    private var state = State()

    private static let requestTimeout: TimeInterval = 30
    private static let discardTimeout: TimeInterval = 10

    /// Creates an HTTP stream transport targeting `endpoint` (either a server base URL like
    /// `http://127.0.0.1:7936` or a URL already ending in `/v1/audio/transcriptions/stream`).
    public init(
        endpoint: URL,
        model: String?,
        session: URLSession = .shared
    ) {
        self.baseStreamURL = Self.resolveBaseStreamURL(from: endpoint)
        self.model = model
        self.session = session
        let (stream, continuation) = AsyncStream.makeStream(of: DictationEvent.self)
        self.updates = stream
        self.updatesContinuation = continuation
    }

    deinit {
        let pending = withLock { state -> (Task<Void, Never>?, URLSessionDataTask?) in
            let pending = (state.discardTask, state.discardRequest)
            state.discardTask = nil
            state.discardRequest = nil
            return pending
        }
        pending.0?.cancel()
        pending.1?.cancel()
        updatesContinuation.finish()
    }

    public func start(vocabulary: [String], language: String?) async throws -> DictationEngineInfo? {
        try withLock { state in
            switch state.phase {
            case .idle:
                state.phase = .starting
            case .starting, .active:
                throw ASRStreamTransportError.alreadyStarted
            case .stopping, .stopped, .cancelled:
                throw ASRStreamTransportError.sessionClosed
            }
        }

        do {
            let createURL = try makeCreateURL(language: language)
            var request = URLRequest(url: createURL)
            request.httpMethod = "POST"
            request.timeoutInterval = Self.requestTimeout
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")

            let createBody = makeCreateRequestBody(vocabulary: vocabulary)
            request.httpBody = try JSONEncoder().encode(createBody)

            let data = try await performTrackedHTTP(request)
            let created: ASRStreamWire.CreateResponse
            do {
                created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: data)
            } catch {
                throw ASRStreamTransportError.invalidResponse("failed to decode create response")
            }
            guard !created.sessionID.isEmpty else {
                throw ASRStreamTransportError.invalidResponse("empty session_id")
            }

            let cancelledWhileStarting = withLock { state -> Bool in
                if case .cancelled = state.phase {
                    return true
                }
                state.phase = .active(sessionID: created.sessionID)
                return false
            }

            if cancelledWhileStarting {
                fireDiscard(sessionID: created.sessionID)
                throw ASRStreamTransportError.sessionClosed
            }

            guard let model = normalizedModel() else { return nil }
            return DictationEngineInfo(
                backend: "asr-stream",
                model: model,
                vocabularyApplied: created.contextApplied
            )
        } catch {
            let cancelled = withLock { state -> Bool in
                if case .cancelled = state.phase {
                    return true
                }
                if case .starting = state.phase {
                    state.phase = .stopped
                }
                return false
            }
            updatesContinuation.finish()
            if cancelled {
                throw ASRStreamTransportError.sessionClosed
            }
            throw error
        }
    }

    public func sendAudio(_ pcm16: Data) async throws {
        guard !pcm16.isEmpty else { return }

        let task = try withLock { state -> Task<Void, Error> in
            let sessionID: String
            switch state.phase {
            case .active(let sid):
                sessionID = sid
            case .idle, .starting:
                throw ASRStreamTransportError.notStarted
            case .stopping, .stopped, .cancelled:
                throw ASRStreamTransportError.sessionClosed
            }
            let previous = state.sendTail
            let task = Task { [weak self] in
                _ = await previous?.result
                guard let self else {
                    throw ASRStreamTransportError.sessionClosed
                }
                try await self.performSend(pcm16, sessionID: sessionID)
            }
            state.sendTail = task
            return task
        }

        try await task.value
    }

    public func stop() async throws -> DictationTransportFinal {
        let (sessionID, pendingSends) = try withLock { state -> (String, Task<Void, Error>?) in
            switch state.phase {
            case .active(let sid):
                state.phase = .stopping(sessionID: sid)
                return (sid, state.sendTail)
            case .idle, .starting:
                throw ASRStreamTransportError.notStarted
            case .stopping, .stopped, .cancelled:
                throw ASRStreamTransportError.sessionClosed
            }
        }

        defer {
            withLock { state in
                if case .stopping = state.phase {
                    state.phase = .stopped
                }
            }
            updatesContinuation.finish()
        }

        // Wait for every send queued before stop so the server has all the audio and
        // their words are in accumulatedWords before the finalize DELETE.
        _ = await pendingSends?.result

        let (accumulatedWords, audioLost) = try withLock { state -> ([DictationWord], Bool) in
            guard case .stopping(let activeID) = state.phase, activeID == sessionID else {
                throw ASRStreamTransportError.sessionClosed
            }
            return (state.accumulatedWords, state.audioLost)
        }

        let stopURL = try makeSessionURL(sessionID: sessionID, discard: false)
        var request = URLRequest(url: stopURL)
        request.httpMethod = "DELETE"
        request.timeoutInterval = Self.requestTimeout

        let data = try await performTrackedHTTP(request)
        let update: ASRStreamWire.Update
        do {
            update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: data)
        } catch {
            throw ASRStreamTransportError.invalidResponse("failed to decode final update")
        }

        if let revision = update.pausePassRevision() {
            updatesContinuation.yield(.pausePass(revision))
        }

        return DictationTransportFinal(
            text: update.text,
            committedText: update.committedText,
            activeText: update.activeText,
            words: accumulatedWords.isEmpty ? nil : accumulatedWords,
            incomplete: audioLost,
            batchModel: update.batchModel
        )
    }

    public func cancel() {
        let (sessionToDiscard, tasksToCancel) = withLock { state -> (String?, [Task<Data, Error>]) in
            let tasks = Array(state.inFlightRequests.values)
            state.inFlightRequests.removeAll()
            switch state.phase {
            case .idle, .starting:
                state.phase = .cancelled
                return (nil, tasks)
            case .active(let sid), .stopping(let sid):
                state.phase = .cancelled
                return (sid, tasks)
            case .stopped, .cancelled:
                return (nil, tasks)
            }
        }
        updatesContinuation.finish()

        for task in tasksToCancel {
            task.cancel()
        }
        if let sessionToDiscard {
            fireDiscard(sessionID: sessionToDiscard)
        }
    }

    /// Waits for the best-effort discard request started by `cancel()` to finish, if any.
    func waitForPendingDiscard() async {
        let task = withLock { $0.discardTask }
        await task?.value
    }

    // MARK: - Helpers

    private func performSend(_ pcm16: Data, sessionID: String) async throws {
        let allowed = withLock { state in
            Self.matchesLiveSession(state.phase, sessionID: sessionID)
        }
        guard allowed else {
            throw ASRStreamTransportError.sessionClosed
        }

        let feedURL = try makeSessionURL(sessionID: sessionID, discard: false)
        var request = URLRequest(url: feedURL)
        request.httpMethod = "POST"
        request.timeoutInterval = Self.requestTimeout
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.httpBody = pcm16

        let data: Data
        do {
            data = try await performTrackedHTTP(request)
        } catch {
            let shouldReportLoss = withLock { state -> Bool in
                guard Self.matchesLiveSession(state.phase, sessionID: sessionID) else {
                    return false
                }
                state.audioLost = true
                return true
            }
            if shouldReportLoss {
                updatesContinuation.yield(.engineLost(error))
            }
            throw error
        }

        let update: ASRStreamWire.Update
        do {
            update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: data)
        } catch {
            let decodeError = ASRStreamTransportError.invalidResponse("failed to decode feed update")
            let shouldReportLoss = withLock { state -> Bool in
                Self.matchesLiveSession(state.phase, sessionID: sessionID)
            }
            if shouldReportLoss {
                updatesContinuation.yield(.engineLost(decodeError))
            }
            throw decodeError
        }

        let stillActive = withLock { state -> Bool in
            guard Self.matchesLiveSession(state.phase, sessionID: sessionID) else {
                return false
            }
            if let words = update.words, !words.isEmpty {
                state.accumulatedWords.append(contentsOf: words.map(\.dictationWord))
            }
            if case .active = state.phase {
                return true
            }
            return false
        }
        guard stillActive else { return }

        if !update.text.isEmpty || update.isSegmentCommit {
            updatesContinuation.yield(
                .replaceFinalTranscript(
                    update.text,
                    snap: update.isSegmentCommit,
                    committedText: update.committedText,
                    activeText: update.activeText
                )
            )
        }
        if let revision = update.pausePassRevision() {
            updatesContinuation.yield(.pausePass(revision))
        }
    }

    private func withLock<T>(_ body: (inout State) throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body(&state)
    }

    private func normalizedModel() -> String? {
        let trimmed = model?.trimmingCharacters(in: .whitespacesAndNewlines)
        return (trimmed?.isEmpty == false) ? trimmed : nil
    }

    private static func matchesLiveSession(_ phase: Phase, sessionID: String) -> Bool {
        switch phase {
        case .active(let activeID), .stopping(let activeID):
            return activeID == sessionID
        default:
            return false
        }
    }

    private func makeCreateRequestBody(vocabulary: [String]) -> ASRStreamWire.CreateRequest {
        let contextualStrings = vocabulary.isEmpty ? nil : vocabulary
        let streamConfig = contextualStrings.map { ASRStreamWire.StreamConfig(contextualStrings: $0) }
        return ASRStreamWire.CreateRequest(model: normalizedModel(), streamConfig: streamConfig)
    }

    private func makeCreateURL(language: String?) throws -> URL {
        let trimmed = language?.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let trimmed, !trimmed.isEmpty else {
            return baseStreamURL
        }
        guard var components = URLComponents(url: baseStreamURL, resolvingAgainstBaseURL: false) else {
            throw ASRStreamTransportError.invalidEndpoint
        }
        var items = components.queryItems ?? []
        items.append(URLQueryItem(name: "language", value: trimmed))
        components.queryItems = items
        guard let url = components.url else {
            throw ASRStreamTransportError.invalidEndpoint
        }
        return url
    }

    private func makeSessionURL(sessionID: String, discard: Bool) throws -> URL {
        let url = baseStreamURL.appendingPathComponent(sessionID, isDirectory: false)
        guard discard else { return url }
        guard var components = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            throw ASRStreamTransportError.invalidEndpoint
        }
        var items = components.queryItems ?? []
        items.append(URLQueryItem(name: "discard", value: "true"))
        components.queryItems = items
        guard let discardURL = components.url else {
            throw ASRStreamTransportError.invalidEndpoint
        }
        return discardURL
    }

    private func performTrackedHTTP(_ request: URLRequest) async throws -> Data {
        let id = UUID()
        let task = Task { try await self.performHTTP(request) }
        let allowed = withLock { state -> Bool in
            if case .cancelled = state.phase {
                return false
            }
            state.inFlightRequests[id] = task
            return true
        }
        guard allowed else {
            task.cancel()
            throw ASRStreamTransportError.sessionClosed
        }
        defer {
            _ = withLock { state in
                state.inFlightRequests.removeValue(forKey: id)
            }
        }

        return try await withTaskCancellationHandler {
            do {
                return try await task.value
            } catch {
                let cancelled = withLock { state -> Bool in
                    if case .cancelled = state.phase {
                        return true
                    }
                    return false
                }
                if cancelled {
                    throw ASRStreamTransportError.sessionClosed
                }
                throw error
            }
        } onCancel: {
            task.cancel()
        }
    }

    private func performHTTP(_ request: URLRequest) async throws -> Data {
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ASRStreamTransportError.invalidResponse("non-HTTP response")
        }
        guard (200 ..< 300).contains(http.statusCode) else {
            let errorMessage = (try? JSONDecoder().decode(ASRStreamWire.ErrorResponse.self, from: data))?.message
            throw ASRStreamTransportError.httpError(statusCode: http.statusCode, message: errorMessage)
        }
        return data
    }

    /// Starts a tracked best-effort `DELETE .../:id?discard=true`, cancelled on deinit.
    private func fireDiscard(sessionID: String) {
        guard let discardURL = try? makeSessionURL(sessionID: sessionID, discard: true) else { return }
        var request = URLRequest(url: discardURL)
        request.httpMethod = "DELETE"
        request.timeoutInterval = Self.discardTimeout

        let (finished, continuation) = AsyncStream.makeStream(of: Void.self)
        let dataTask = session.dataTask(with: request) { _, _, _ in
            continuation.finish()
        }
        let task = Task {
            for await _ in finished {}
        }
        withLock { state in
            state.discardTask?.cancel()
            state.discardRequest?.cancel()
            state.discardTask = task
            state.discardRequest = dataTask
        }
        dataTask.resume()
    }

    private static func resolveBaseStreamURL(from endpoint: URL) -> URL {
        guard var components = URLComponents(url: endpoint, resolvingAgainstBaseURL: false) else {
            return endpoint.appendingPathComponent("v1/audio/transcriptions/stream")
        }
        var path = components.path
        while path.hasSuffix("/") {
            path.removeLast()
        }
        if !path.hasSuffix(ASRStreamWire.pathPrefix) {
            path += ASRStreamWire.pathPrefix
        }
        components.path = path
        components.query = nil
        components.fragment = nil
        return components.url ?? endpoint
    }
}
