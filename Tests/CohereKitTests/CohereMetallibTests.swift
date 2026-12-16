import Foundation
import Metal
import Testing
import CohereKit

@Suite("Cohere metallib resource")
struct CohereMetallibTests {
    /// `swift test` runs from an .xctest bundle, so the lookup must reach the build directory
    /// beside it, as a consumer's test target does.
    @Test func bundledMetallibLoadsFromTheBuildDirectory() throws {
        let url = try CohereKit.metallibURL()
        #expect(url.lastPathComponent == "Cohere-macosx.metallib")
        let device = try #require(MTLCreateSystemDefaultDevice())
        let library = try device.makeLibrary(URL: url)
        #expect(library.functionNames.contains("cohere_head_conv"))
    }
}
