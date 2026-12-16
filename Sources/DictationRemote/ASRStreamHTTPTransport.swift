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
public final class ASRStreamHTTPTransport: DictationTransport, @unchecked Sendable {
    public let updates: AsyncStream<DictationEvent>

    private enum Phase {
        case idle
        case starting
        case active(sessionID: String)
        case stopping
        case stopped
        case cancelled
    }

    private struct State {
        var phase: Phase = .idle
        var accumulatedWords: [DictationWord] = []
    }

    private let baseStreamURL: URL
    private let model: String?
    private let session: URLSession
    private let endpointingMs: Int?
    private let defaultHints: Bool?
    private let requestTimeout: TimeInterval
    private let updatesContinuation: AsyncStream<DictationEvent>.Continuation
    private let lock = NSLock()
    private var state = State()

    /// Creates an HTTP stream transport targeting `endpoint` (either a server base URL like
    /// `http://127.0.0.1:7936` or a URL already ending in `/v1/audio/transcriptions/stream`).
    public init(
        endpoint: URL,
        model: String?,
        session: URLSession = .shared,
        endpointingMs: Int? = nil,
        defaultHints: Bool? = nil,
        requestTimeout: TimeInterval = 30
    ) {
        self.baseStreamURL = Self.resolveBaseStreamURL(from: endpoint)
        self.model = model
        self.session = session
        self.endpointingMs = endpointingMs
        self.defaultHints = defaultHints
        self.requestTimeout = requestTimeout
        let (stream, continuation) = AsyncStream.makeStream(of: DictationEvent.self)
        self.updates = stream
        self.updatesContinuation = continuation
    }

    deinit {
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
            request.timeoutInterval = requestTimeout
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")

            let createBody = makeCreateRequestBody(vocabulary: vocabulary)
            request.httpBody = try JSONEncoder().encode(createBody)

            let data = try await performHTTP(request)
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

            return DictationEngineInfo(
                backend: "asr-stream",
                model: model ?? "",
                vocabularyApplied: created.contextApplied
            )
        } catch {
            withLock { state in
                if case .starting = state.phase {
                    state.phase = .stopped
                }
            }
            updatesContinuation.finish()
            throw error
        }
    }

    public func sendAudio(_ pcm16: Data) async throws {
        guard !pcm16.isEmpty else { return }

        let sessionID = try withLock { state -> String in
            switch state.phase {
            case .active(let sid):
                return sid
            case .idle, .starting:
                throw ASRStreamTransportError.notStarted
            case .stopping, .stopped, .cancelled:
                throw ASRStreamTransportError.sessionClosed
            }
        }

        let feedURL = try makeSessionURL(sessionID: sessionID, discard: false)
        var request = URLRequest(url: feedURL)
        request.httpMethod = "POST"
        request.timeoutInterval = requestTimeout
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.httpBody = pcm16

        let data: Data
        do {
            data = try await performHTTP(request)
        } catch {
            let shouldReportLoss = withLock { state -> Bool in
                if case .active(let activeID) = state.phase, activeID == sessionID {
                    return true
                }
                return false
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
                if case .active(let activeID) = state.phase, activeID == sessionID {
                    return true
                }
                return false
            }
            if shouldReportLoss {
                updatesContinuation.yield(.engineLost(decodeError))
            }
            throw decodeError
        }

        let stillActive = withLock { state -> Bool in
            guard case .active(let activeID) = state.phase, activeID == sessionID else {
                return false
            }
            if let words = update.words, !words.isEmpty {
                state.accumulatedWords.append(contentsOf: words.map(\.dictationWord))
            }
            return true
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

    public func stop() async throws -> DictationTransportFinal {
        let (sessionID, accumulatedWords) = try withLock { state -> (String, [DictationWord]) in
            switch state.phase {
            case .active(let sid):
                state.phase = .stopping
                let words = state.accumulatedWords
                return (sid, words)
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

        let stopURL = try makeSessionURL(sessionID: sessionID, discard: false)
        var request = URLRequest(url: stopURL)
        request.httpMethod = "DELETE"
        request.timeoutInterval = requestTimeout

        let data = try await performHTTP(request)
        let update: ASRStreamWire.Update
        do {
            update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: data)
        } catch {
            throw ASRStreamTransportError.invalidResponse("failed to decode final update")
        }

        if let revision = update.pausePassRevision() {
            updatesContinuation.yield(.pausePass(revision))
        }

        let finalWords: [DictationWord]?
        if let responseWords = update.words {
            finalWords = responseWords.map(\.dictationWord)
        } else if !accumulatedWords.isEmpty {
            finalWords = accumulatedWords
        } else {
            finalWords = nil
        }

        return DictationTransportFinal(
            text: update.text,
            committedText: update.committedText,
            activeText: update.activeText,
            words: finalWords,
            incomplete: false,
            batchModel: update.batchModel
        )
    }

    public func cancel() {
        let sessionToDiscard = withLock { state -> String? in
            switch state.phase {
            case .idle, .starting:
                state.phase = .cancelled
                return nil
            case .active(let sid):
                state.phase = .cancelled
                return sid
            case .stopping, .stopped, .cancelled:
                return nil
            }
        }
        updatesContinuation.finish()

        if let sessionToDiscard {
            fireDiscard(sessionID: sessionToDiscard)
        }
    }

    // MARK: - Helpers

    private func withLock<T>(_ body: (inout State) throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body(&state)
    }

    private func makeCreateRequestBody(vocabulary: [String]) -> ASRStreamWire.CreateRequest {
        let trimmedModel = model?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedModel = (trimmedModel?.isEmpty == false) ? trimmedModel : nil

        let contextualStrings = vocabulary.isEmpty ? nil : vocabulary
        let streamConfig: ASRStreamWire.StreamConfig?
        if contextualStrings != nil || endpointingMs != nil || defaultHints != nil {
            streamConfig = ASRStreamWire.StreamConfig(
                contextualStrings: contextualStrings,
                endpointingMs: endpointingMs,
                defaultHints: defaultHints
            )
        } else {
            streamConfig = nil
        }
        return ASRStreamWire.CreateRequest(model: normalizedModel, streamConfig: streamConfig)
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

    /// Fires a best-effort `DELETE .../:id?discard=true` that outlives the transport instance.
    private func fireDiscard(sessionID: String) {
        guard let discardURL = try? makeSessionURL(sessionID: sessionID, discard: true) else { return }
        var request = URLRequest(url: discardURL)
        request.httpMethod = "DELETE"
        request.timeoutInterval = min(requestTimeout, 10)
        let session = self.session
        Task.detached(priority: .utility) {
            _ = try? await session.data(for: request)
        }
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
