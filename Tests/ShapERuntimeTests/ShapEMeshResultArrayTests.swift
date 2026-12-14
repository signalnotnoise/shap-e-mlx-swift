import Foundation
import MLX
import XCTest
@testable import ShapERuntime

final class ShapEMeshResultArrayTests: XCTestCase {
    private func tensor<T>(_ values: [T], _ type: TensorDataType, shape: [Int]) throws -> RuntimeTensor {
        try RuntimeTensor(name: "t", shape: shape, dataType: type,
                          data: values.withUnsafeBytes { Data($0) })
    }

    private func result(faces: RuntimeTensor) throws -> ShapEMeshResult {
        try ShapEMeshResult(meshResult: MeshResult(
            vertices: tensor([Float(0), 0, 0, 1, 0, 0, 0, 1, 0], .float32, shape: [3, 3]),
            faces: faces,
            vertexChannels: ["RGBA": tensor([Float](repeating: 0.5, count: 12), .float32, shape: [3, 4])],
            bbox: BoundingBox(minCorner: [0, 0, 0], maxCorner: [1, 1, 0]),
            timings: [:],
            artifactInfo: ArtifactVersionInfo(artifactVersion: 0, manifestPath: "test")
        ))
    }

    func testScalarAccessorsRoundTrip() throws {
        let r = try result(faces: tensor([Int32(0), 1, 2], .int32, shape: [1, 3]))
        XCTAssertEqual(try r.verticesArray().count, 9)
        XCTAssertEqual(try r.facesArray(), [0, 1, 2])
        XCTAssertEqual(try r.colorsArray()?.count, 12)
    }

    func testInt64FacesConvertWhenInRange() throws {
        let r = try result(faces: tensor([Int64(0), 1, 2], .int64, shape: [1, 3]))
        XCTAssertEqual(try r.facesArray(), [0, 1, 2])
    }

    func testInt64FacesOutOfRangeThrowInsteadOfTrapping() throws {
        let r = try result(faces: tensor([Int64(0), 1, Int64(Int32.max) + 1], .int64, shape: [1, 3]))
        XCTAssertThrowsError(try r.facesArray())
    }

    func testPreviewColorParity() async throws {
        guard let path = ProcessInfo.processInfo.environment["SHAP_E_COLOR_TEST_BUNDLE"], !path.isEmpty else {
            throw XCTSkip("Set SHAP_E_COLOR_TEST_BUNDLE to a full text and image bundle.")
        }
        let url = URL(fileURLWithPath: path)
        let runtime = try ShapERuntime(
            modelBundleURL: url, bpeVocabularyURL: ClipBPELocation.fileURL(inBundle: url))
        let chunkSize = 1024
        // The final step falls between previews. The final grid exceeds the preview cap of 48.
        for useImage in [false, true] {
            var reference: ShapEMeshResult?
            for interval in [0, 3] {
                var previews: [ShapEMeshResult] = []
                let progress: ShapERuntime.ShapEProgressCallback = { _, _, _, meshes in
                    previews.append(contentsOf: meshes ?? [])
                }
                let results: [ShapEMeshResult]
                if useImage {
                    results = try await runtime.generate(
                        image: MLX.zeros([1, 224, 224, 3], type: Float.self),
                        numInferenceSteps: 8, gridSize: 52, queryBatchSize: chunkSize,
                        seed: 7, progressInterval: interval, progress: progress)
                } else {
                    results = try await runtime.generate(
                        prompt: "a red chair", batchSize: 1, numInferenceSteps: 8,
                        gridSize: 52, queryBatchSize: chunkSize, seed: 7,
                        progressInterval: interval, progress: progress)
                }
                let mesh = try XCTUnwrap(results.first)
                let vertexCount = mesh.meshResult.vertices.elementCount / 3
                XCTAssertGreaterThan(vertexCount, chunkSize)
                XCTAssertFalse(vertexCount.isMultiple(of: chunkSize))
                let nonempty = previews.filter { $0.meshResult.vertices.elementCount > 0 }
                XCTAssertEqual(nonempty.isEmpty, interval == 0)
                // Read after generation so previews must survive subsequent extracts and cache clears.
                for result in nonempty + [mesh] {
                    let colors = try XCTUnwrap(result.colorsArray())
                    XCTAssertEqual(colors.count, 4 * (result.meshResult.vertices.elementCount / 3))
                    XCTAssertTrue(colors.allSatisfy { $0.isFinite })
                }
                if let reference {
                    let expected = reference.meshResult
                    let actual = mesh.meshResult
                    XCTAssertEqual(actual.vertices.data, expected.vertices.data)
                    XCTAssertEqual(actual.faces.data, expected.faces.data)
                    XCTAssertEqual(actual.vertexChannels?["RGBA"]?.data, expected.vertexChannels?["RGBA"]?.data)
                }
                reference = mesh
            }
        }
    }
}
