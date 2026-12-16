// Cohere Transcribe 2 — on-device Metal 4 batch engine actor.
//
// The batch path is Yuwp's `CohereTranscriber.transcribe`: audio over 35 s split at
// quiet points (`CohereAudioFrontEnd.chunkRanges`), each chunk encoded and decoded
// greedily, and the chunks' text joined as its `join` does (here
// `CohereTokenizer.joinChunks`).
//
// Public entry point for Oppi's on-device Cohere dictation: loads a packed
// directory produced by `CohereConverter`, prebuilds every Metal 4 pipeline
// from `Cohere.metallib`, and runs batch transcription on 16 kHz mono Float32 PCM.

import Dispatch
import Foundation
import Metal
import OSLog
import os

private let cohereEngineLogger = Logger(subsystem: "dev.chenda.CohereKit", category: "CohereEngine")

@available(iOS 26, macOS 26, *)
public actor CohereEngine: CohereLiveEngine {
    private struct LoadedComponents: @unchecked Sendable {
        let config: CohereConfig
        let tokenizer: CohereTokenizer
        let weightStore: CohereWeightStore
        let commandQueue: MTLCommandQueue
        let residencySet: MTLResidencySet
        let encoderRunner: CohereEncoderRunner
        let decoderRunner: CohereDecoderRunner
        let wordTimer: CohereWordTimer?
    }

    /// Dedicated serial queue so synchronous GPU waits never occupy Swift's cooperative thread pool.
    private let executorQueue: DispatchSerialQueue

    nonisolated public var unownedExecutor: UnownedSerialExecutor {
        executorQueue.asUnownedSerialExecutor()
    }

    nonisolated public var liveExecutorQueue: DispatchSerialQueue? {
        executorQueue
    }

    nonisolated public var liveWordTimer: (any CohereLiveWordTiming)? {
        wordTimer
    }

    public var residentBytes: Int {
        weightStore.residentBytes
            + encoderRunner.residentScratchBytes
            + decoderRunner.residentScratchBytes
            + (wordTimer?.residentBytes ?? 0)
    }

    /// Word timer backed by the checkpoint's GPU alignment heads and alignment tokenizer,
    /// or `nil` if the converted directory does not ship timing head weights / alignment tokenizer.
    nonisolated public let wordTimer: CohereWordTimer?

    private let config: CohereConfig
    private let tokenizer: CohereTokenizer
    private let frontEnd = CohereAudioFrontEnd()
    private let weightStore: CohereWeightStore
    private let commandQueue: MTLCommandQueue
    /// The weight buffers, attached to `commandQueue`. `MTLResidencySet` methods are not
    /// thread-safe: after load, every call on it runs on `residencyQueue`.
    nonisolated(unsafe) private let residencySet: MTLResidencySet
    /// Serial queue for residency-set calls. `requestResidency()` can block in the kernel
    /// under memory pressure, so it never runs on a caller's thread.
    private let residencyQueue = DispatchSerialQueue(label: "dev.chenda.CohereKit.residency", qos: .utility)
    /// True while a residency request is queued or running; further refreshes skip.
    private let residencyRequestPending = OSAllocatedUnfairLock(initialState: false)
    private let encoderRunner: CohereEncoderRunner
    private let decoderRunner: CohereDecoderRunner

    /// Last transcription's per-stage timing breakdown (for dev benchmarking).
    public private(set) var lastTimings = CohereStageTimings()
    /// Last transcription's greedy token ids, one array per 35 s chunk (for dev parity checks).
    public private(set) var lastTokenIDs: [[Int]] = []
    /// Argmax masks built so far, one per set of suppressed scripts.
    private var suppressionMasks: [CohereSuppressedScripts: MTLBuffer] = [:]
    /// Last compiled GPU bias tree, reused across chunks/stretches/windows for the same take.
    private var cachedBiasTree: (bias: CohereBias, gpuTree: CohereBiasGPUTree)?

    /// Loads a packed model directory produced by `CohereConverter` and prebuilds
    /// every Metal 4 compute pipeline from the metallib at `metallibURL`.
    public init(modelDirectory: URL, metallibURL: URL) async throws {
        let queue = DispatchSerialQueue(label: "dev.chenda.CohereKit.cohere-engine", qos: .userInitiated)
        let loaded: LoadedComponents = try await withCheckedThrowingContinuation { continuation in
            queue.async {
                do {
                    continuation.resume(returning: try Self.loadComponents(
                        modelDirectory: modelDirectory,
                        metallibURL: metallibURL
                    ))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }

        self.executorQueue = queue
        self.config = loaded.config
        self.tokenizer = loaded.tokenizer
        self.weightStore = loaded.weightStore
        self.commandQueue = loaded.commandQueue
        self.residencySet = loaded.residencySet
        self.encoderRunner = loaded.encoderRunner
        self.decoderRunner = loaded.decoderRunner
        self.wordTimer = loaded.wordTimer
        refreshResidency()
    }

    deinit {
        // Queued behind any in-flight request, so teardown never races it.
        nonisolated(unsafe) let set = residencySet
        let queue = commandQueue
        residencyQueue.async {
            queue.removeResidencySet(set)
            set.endResidency()
        }
    }

    /// Asks Metal to keep the weights in GPU memory. The system drops an idle engine's
    /// weights from GPU residency after a few seconds, and the next pass's first command
    /// buffer then waits for them. Call this while you expect to use the engine soon: on each
    /// audio feed or live step, or when a take starts. It never blocks and is safe to call
    /// often, from any thread except a real-time audio thread (it may lock and allocate): the request runs on the engine's own utility queue, and a call
    /// made while a request is still queued or running is dropped. The engine runs no timer
    /// of its own, so the weights may still drop while nobody calls it.
    nonisolated public func refreshResidency() {
        let claimed = residencyRequestPending.withLock { pending in
            guard !pending else { return false }
            pending = true
            return true
        }
        guard claimed else { return }
        nonisolated(unsafe) let set = residencySet
        let pending = residencyRequestPending
        residencyQueue.async {
            set.requestResidency()
            pending.withLock { $0 = false }
        }
    }

    private static func loadComponents(modelDirectory: URL, metallibURL: URL) throws -> LoadedComponents {
        guard CohereDeviceSupport.current().metal4 else {
            throw CohereError.metal4Unsupported
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw CohereError.metalDeviceUnavailable
        }
        guard let queue = device.makeCommandQueue() else {
            throw CohereError.metalCommandFailed("failed to create MTLCommandQueue")
        }

        let library = try device.makeLibrary(URL: metallibURL)

        let config = try CohereConfig.load(from: modelDirectory)
        let tokenizer = try CohereTokenizer(directory: modelDirectory)
        try tokenizer.validate(against: config)

        let manifestURL = modelDirectory.appendingPathComponent("cohere-packed.json")
        guard let manifestData = FileManager.default.contents(atPath: manifestURL.path) else {
            throw CohereError.missingFile(manifestURL.path)
        }
        let manifest: CoherePackedManifest
        do {
            manifest = try JSONDecoder().decode(CoherePackedManifest.self, from: manifestData)
        } catch {
            throw CohereError.invalidManifest(error.localizedDescription)
        }
        guard manifest.version == CoherePackedManifest.currentVersion else {
            throw CohereError.invalidManifest("unsupported manifest version \(manifest.version)")
        }

        let store = try CohereWeightStore(directory: modelDirectory, manifest: manifest, device: device)
        let residencyDescriptor = MTLResidencySetDescriptor()
        residencyDescriptor.label = "CohereKit weights"
        residencyDescriptor.initialCapacity = store.buffers.count
        let residencySet = try device.makeResidencySet(descriptor: residencyDescriptor)
        residencySet.addAllocations(store.buffers)
        residencySet.commit()
        queue.addResidencySet(residencySet)
        let encoder = try CohereEncoderRunner(config: config, store: store, device: device, library: library)
        let decoder = try CohereDecoderRunner(
            config: config.decoder,
            maxPromptTokens: try tokenizer.promptTokenIDs(language: nil, mode: "").count,
            store: store,
            device: device,
            library: library
        )

        let timer: CohereWordTimer?
        let alignTokURL = modelDirectory
            .appendingPathComponent(CohereWordTimer.alignmentTokenizerDirectory)
            .appendingPathComponent("tokenizer.json")
        if config.alignmentHead != nil,
           let timingTensors = manifest.timingTensors,
           !timingTensors.isEmpty,
           FileManager.default.fileExists(atPath: alignTokURL.path) {
            do {
                timer = try CohereWordTimer(
                    directory: modelDirectory,
                    config: config,
                    tokenizer: tokenizer,
                    device: device,
                    library: library,
                    commandQueue: queue
                )
            } catch {
                cohereEngineLogger.error("Failed to load Cohere word timer; continuing without word timing: \(error.localizedDescription, privacy: .public)")
                timer = nil
            }
        } else {
            timer = nil
        }

        return LoadedComponents(
            config: config,
            tokenizer: tokenizer,
            weightStore: store,
            commandQueue: queue,
            residencySet: residencySet,
            encoderRunner: encoder,
            decoderRunner: decoder,
            wordTimer: timer
        )
    }

    /// Transcribe 16 kHz mono Float32 samples.
    /// - Parameters:
    ///   - samples: 16 kHz mono Float32 PCM samples.
    ///   - language: One of `ar de el en es fr it ja ko nl pl pt vi zh`, or `nil` (auto).
    ///   - mode: `"clean"` or `"verbatim"` prompt slot.
    ///   - suppressing: Scripts the decode may not write.
    public func transcribe(
        samples: [Float],
        language: String?,
        mode: String,
        suppressing: CohereSuppressedScripts
    ) async throws -> String {
        try transcription(
            samples: samples,
            language: language,
            mode: mode,
            scoring: false,
            suppressing: suppressing,
            bias: nil
        ).text
    }

    /// Transcribe 16 kHz mono Float32 samples with optional dictionary biasing.
    /// - Parameters:
    ///   - samples: 16 kHz mono Float32 PCM samples.
    ///   - language: One of `ar de el en es fr it ja ko nl pl pt vi zh`, or `nil` (auto).
    ///   - mode: `"clean"` or `"verbatim"` prompt slot.
    ///   - suppressing: Scripts the decode may not write.
    ///   - bias: Optional prefix-tree dictionary bias (`nil` or weight `0` matches unbiased output bit-for-bit).
    public func transcribe(
        samples: [Float],
        language: String?,
        mode: String,
        suppressing: CohereSuppressedScripts,
        bias: CohereBias?
    ) async throws -> String {
        try transcription(
            samples: samples,
            language: language,
            mode: mode,
            scoring: false,
            suppressing: suppressing,
            bias: bias
        ).text
    }

    /// `transcribe`, plus how confident the model was: the mean log-probability of the
    /// tokens it chose, the end-of-text token included (`CohereScoredTranscript`).
    public func transcribeScored(
        samples: [Float],
        language: String?,
        mode: String,
        bias: CohereBias? = nil
    ) async throws -> CohereScoredTranscript {
        let result = try transcription(
            samples: samples,
            language: language,
            mode: mode,
            scoring: true,
            suppressing: [],
            bias: bias
        )
        let score = result.logProbs.isEmpty
            ? -Double.infinity
            : result.logProbs.reduce(0) { $0 + Double($1) } / Double(result.logProbs.count)
        return CohereScoredTranscript(text: result.text, meanLogProb: score)
    }

    private func transcription(
        samples: [Float],
        language: String?,
        mode: String,
        scoring: Bool,
        suppressing: CohereSuppressedScripts,
        bias: CohereBias?
    ) throws -> (text: String, logProbs: [Float]) {
        try Task.checkCancellation()
        let totalStart = CFAbsoluteTimeGetCurrent()
        let normalizedLang = try tokenizer.normalizedLanguage(language)
        _ = try tokenizer.promptTokenIDs(language: normalizedLang, mode: mode)

        guard samples.count >= CohereAudioFrontEnd.hopLength else {
            lastTimings = CohereStageTimings(totalSeconds: CFAbsoluteTimeGetCurrent() - totalStart)
            lastTokenIDs = []
            return ("", [])
        }

        let ranges = CohereAudioFrontEnd.chunkRanges(samples)
        var texts: [String] = []
        texts.reserveCapacity(ranges.count)
        var chunkTokens: [[Int]] = []
        chunkTokens.reserveCapacity(ranges.count)
        var logProbs: [Float] = []

        var frontEndSec = 0.0
        var encoderSec = 0.0
        var crossKVSec = 0.0
        var decoderSec = 0.0
        var totalTokens = 0

        for range in ranges {
            try Task.checkCancellation()
            let chunk = Array(samples[range])
            let decoded = try decodeChunk(
                samples: chunk,
                language: normalizedLang,
                mode: mode,
                maxNewTokens: nil,
                stopOnRepetition: true,
                captureActivations: false,
                scoring: scoring,
                suppressing: suppressing,
                bias: bias
            )
            logProbs += decoded.tokenLogProbs
            frontEndSec += decoded.timings.frontEndSeconds
            encoderSec += decoded.timings.encoderSeconds
            crossKVSec += decoded.timings.crossKVSeconds
            decoderSec += decoded.timings.decoderSeconds
            totalTokens += decoded.tokens.count
            chunkTokens.append(decoded.tokens)
            if !decoded.text.isEmpty {
                texts.append(decoded.text)
            }
        }

        let totalSec = CFAbsoluteTimeGetCurrent() - totalStart
        lastTokenIDs = chunkTokens
        lastTimings = CohereStageTimings(
            frontEndSeconds: frontEndSec,
            encoderSeconds: encoderSec,
            crossKVSeconds: crossKVSec,
            decoderSeconds: decoderSec,
            totalSeconds: totalSec,
            generatedTokens: totalTokens,
            chunks: ranges.count
        )

        return (CohereTokenizer.joinChunks(texts, language: normalizedLang), logProbs)
    }

    /// Runs a single bounded-window encode + greedy decode pass for live dictation,
    /// without per-token scores. Convenience for `decodeWindow(..., scoring: false)`.
    public func decodeWindow(
        samples: [Float],
        language: String?,
        mode: String,
        maxNewTokens: Int? = nil,
        stopOnRepetition: Bool = true,
        captureActivations: Bool = false,
        bias: CohereBias? = nil
    ) async throws -> CohereWindowResult {
        try await decodeWindow(
            samples: samples,
            language: language,
            mode: mode,
            maxNewTokens: maxNewTokens,
            stopOnRepetition: stopOnRepetition,
            captureActivations: captureActivations,
            scoring: false,
            suppressing: [],
            bias: bias
        )
    }

    /// Runs a single bounded-window encode + greedy decode pass for live dictation.
    public func decodeWindow(
        samples: [Float],
        language: String?,
        mode: String,
        maxNewTokens: Int?,
        stopOnRepetition: Bool,
        captureActivations: Bool,
        scoring: Bool,
        suppressing: CohereSuppressedScripts
    ) async throws -> CohereWindowResult {
        try decodeChunk(
            samples: samples,
            language: language,
            mode: mode,
            maxNewTokens: maxNewTokens,
            stopOnRepetition: stopOnRepetition,
            captureActivations: captureActivations,
            scoring: scoring,
            suppressing: suppressing,
            bias: nil
        )
    }

    /// Runs a single bounded-window encode + greedy decode pass with optional dictionary biasing.
    public func decodeWindow(
        samples: [Float],
        language: String?,
        mode: String,
        maxNewTokens: Int?,
        stopOnRepetition: Bool,
        captureActivations: Bool,
        scoring: Bool,
        suppressing: CohereSuppressedScripts,
        bias: CohereBias?
    ) async throws -> CohereWindowResult {
        try decodeChunk(
            samples: samples,
            language: language,
            mode: mode,
            maxNewTokens: maxNewTokens,
            stopOnRepetition: stopOnRepetition,
            captureActivations: captureActivations,
            scoring: scoring,
            suppressing: suppressing,
            bias: bias
        )
    }

    /// The compiled GPU bias tree for `bias`, cached across chunks/stretches of the same take;
    /// `nil` when biasing is off or has no usable phrases.
    private func biasGPUTree(for bias: CohereBias?) throws -> CohereBiasGPUTree? {
        guard let bias, bias.isActive else { return nil }
        if let cached = cachedBiasTree, cached.bias == bias {
            return cached.gpuTree
        }
        let tree = CohereBiasTree.build(
            bias: bias,
            tokenizer: tokenizer,
            eosTokenID: config.decoder.eosTokenID
        )
        guard !tree.isEmpty else { return nil }
        let gpuTree = try decoderRunner.biasGPUTree(for: tree)
        cachedBiasTree = (bias, gpuTree)
        return gpuTree
    }

    /// The argmax mask for `scripts`, built from the vocabulary on first use; nil when
    /// nothing is suppressed.
    private func suppressionMask(_ scripts: CohereSuppressedScripts) throws -> MTLBuffer? {
        guard !scripts.isEmpty else { return nil }
        if let mask = suppressionMasks[scripts] { return mask }
        let ids = (0 ..< tokenizer.vocabSize).filter { id in
            !tokenizer.isSpecialToken(id) && tokenizer.token(for: id).map(scripts.suppresses) == true
        }
        let mask = try decoderRunner.suppressionMask(ids)
        suppressionMasks[scripts] = mask
        return mask
    }

    private func decodeChunk(
        samples: [Float],
        language: String?,
        mode: String,
        maxNewTokens: Int?,
        stopOnRepetition: Bool,
        captureActivations: Bool,
        scoring: Bool,
        suppressing: CohereSuppressedScripts,
        bias: CohereBias?
    ) throws -> CohereWindowResult {
        try Task.checkCancellation()
        let totalStart = CFAbsoluteTimeGetCurrent()
        let normalizedLang = try tokenizer.normalizedLanguage(language)
        let prompt = try tokenizer.promptTokenIDs(language: normalizedLang, mode: mode)

        guard samples.count >= CohereAudioFrontEnd.hopLength else {
            let timings = CohereStageTimings(totalSeconds: CFAbsoluteTimeGetCurrent() - totalStart)
            return CohereWindowResult(text: "", tokens: [], activations: nil, timings: timings)
        }
        let suppressed = try suppressionMask(suppressing)
        let gpuBias = try biasGPUTree(for: bias)

        return try autoreleasepool {
            let feStart = CFAbsoluteTimeGetCurrent()
            let (features, _, validFrames) = frontEnd.features(samples)
            let frontEndSec = CFAbsoluteTimeGetCurrent() - feStart
            guard validFrames > 0 else {
                let timings = CohereStageTimings(
                    frontEndSeconds: frontEndSec,
                    totalSeconds: CFAbsoluteTimeGetCurrent() - totalStart
                )
                return CohereWindowResult(text: "", tokens: [], activations: nil, timings: timings)
            }

            let encoded = try encoderRunner.encodeAndBuildCrossKV(
                features: features,
                validFrames: validFrames,
                commandQueue: commandQueue,
                captureTiming: captureActivations
            )
            guard encoded.encodedFrames > 0 else {
                let timings = CohereStageTimings(
                    frontEndSeconds: frontEndSec,
                    encoderSeconds: encoded.encoderSeconds,
                    crossKVSeconds: encoded.crossKVSeconds,
                    totalSeconds: CFAbsoluteTimeGetCurrent() - totalStart
                )
                return CohereWindowResult(text: "", tokens: [], activations: nil, timings: timings)
            }

            try Task.checkCancellation()
            let decoded = try decoderRunner.decode(
                prompt: prompt,
                crossKeys: encoded.keys,
                crossValues: encoded.values,
                encodedFrames: encoded.encodedFrames,
                commandQueue: commandQueue,
                maxNewTokens: maxNewTokens,
                stopOnRepetition: stopOnRepetition,
                scoring: scoring,
                suppressed: suppressed,
                bias: gpuBias
            )

            let text = tokenizer.decode(tokens: decoded.tokens, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)

            let timings = CohereStageTimings(
                frontEndSeconds: frontEndSec,
                encoderSeconds: encoded.encoderSeconds,
                crossKVSeconds: encoded.crossKVSeconds,
                decoderSeconds: decoded.decoderSeconds,
                totalSeconds: CFAbsoluteTimeGetCurrent() - totalStart,
                generatedTokens: decoded.tokens.count,
                chunks: 1
            )
            return CohereWindowResult(
                text: text,
                tokens: decoded.tokens,
                activations: encoded.timingActivations,
                timings: timings,
                tokenLogProbs: decoded.logProbs
            )
        }
    }

    /// Creates a `CohereLiveSession` serialized directly on this engine's dedicated executor,
    /// timing its commits with the model's word timer.
    nonisolated public func makeLiveSession(
        config: CohereLiveConfig = CohereLiveConfig(),
        language: String?,
        mode: String = "clean",
        bias: CohereBias? = nil
    ) -> CohereLiveSession {
        CohereLiveSession(
            engine: self,
            config: config,
            language: language,
            mode: mode,
            wordTimer: wordTimer,
            bias: bias
        )
    }
}
