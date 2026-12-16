// The prebuilt Cohere metallib for this platform, from CohereKit's resource bundle.
//
// SwiftPM cannot pass `-std=metal4.0`, so `scripts/build-metallib.sh --all` compiles the
// shaders into `Resources/Metal/Cohere-{iphoneos,iphonesimulator,macosx}.metallib`, which
// ship in the package's resource bundle. The lookup searches the places SwiftPM's and
// Xcode's generated `Bundle.module` search, without calling `Bundle.module`: that accessor
// calls `fatalError` when the bundle is missing, which would crash a server or app on a
// packaging slip. Here a missing file throws.

import Foundation

/// Why `metallibURL()` found no metallib.
public enum CohereMetallibError: LocalizedError, Equatable, Sendable {
    /// No metallib for this platform in any searched resource bundle, or a platform that
    /// never loads Cohere (Mac Catalyst).
    case metallibMissing(String)

    public var errorDescription: String? {
        switch self {
        case .metallibMissing(let detail):
            return "Cohere metallib not found: \(detail)"
        }
    }
}

private final class CohereMetallibBundleFinder {}

/// The prebuilt Cohere metallib for the running platform, to pass to `CohereEngine`.
///
/// Searches for CohereKit's resource bundle beside the executable, in `Bundle.main`'s
/// resources, and in the directory of the image that holds CohereKit (the build
/// directory for `swift test`, a framework's bundle otherwise). Call it as
/// `CohereKit.metallibURL()`.
public func metallibURL() throws -> URL {
    #if targetEnvironment(macCatalyst)
    throw CohereMetallibError.metallibMissing("Mac Catalyst does not run Cohere")
    #elseif os(macOS)
    return try bundledMetallib(named: "Cohere-macosx")
    #elseif os(iOS) && targetEnvironment(simulator)
    return try bundledMetallib(named: "Cohere-iphonesimulator")
    #elseif os(iOS)
    return try bundledMetallib(named: "Cohere-iphoneos")
    #else
    throw CohereMetallibError.metallibMissing("no Cohere metallib for this platform")
    #endif
}

private func bundledMetallib(named name: String) throws -> URL {
    let bundleName = "YuwpKit_CohereKit.bundle"
    let finder = Bundle(for: CohereMetallibBundleFinder.self)
    let candidates: [URL?] = [
        Bundle.main.bundleURL,
        Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent(),
        Bundle.main.resourceURL,
        finder.resourceURL,
        finder.bundleURL,
        finder.bundleURL.deletingLastPathComponent(),
    ]
    var searched: [String] = []
    for directory in candidates.compactMap({ $0?.standardizedFileURL }) {
        let bundleURL = directory.appendingPathComponent(bundleName, isDirectory: true)
        guard !searched.contains(bundleURL.path) else { continue }
        searched.append(bundleURL.path)
        if let url = Bundle(url: bundleURL)?.url(forResource: name, withExtension: "metallib", subdirectory: "Metal") {
            return url
        }
    }
    throw CohereMetallibError.metallibMissing("\(name).metallib in none of \(searched.joined(separator: ", "))")
}
