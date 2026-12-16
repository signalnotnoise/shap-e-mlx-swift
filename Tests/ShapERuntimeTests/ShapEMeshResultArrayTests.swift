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

extension ShapEMeshResultArrayTests {
    func testVariationEmbeddingsPreserveWholeInputBatches() throws {
        let text = try tensor([Float(1), 2], .float32, shape: [1, 2])
        XCTAssertEqual(try text.repeatedForVariations(1), text)
        XCTAssertEqual(try text.repeatedForVariations(4).shape, [4, 2])
        XCTAssertThrowsError(try text.repeatedForVariations(0))
        let images = try tensor([Float(1), 2, 3, 4], .float32, shape: [2, 1, 2])
        let grids = try images.repeatedForVariations(2)
        XCTAssertEqual(grids.shape, [4, 1, 2])
        XCTAssertEqual(grids.data, images.data + images.data)
    }

    func testVariationsMatchIndependentSeeds() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["SHAP_E_SLAB_TEST_BUNDLE"], !path.isEmpty,
              let bpe = env["SHAP_E_BPE"], !bpe.isEmpty else {
            throw XCTSkip("Set SHAP_E_SLAB_TEST_BUNDLE to a full text and image bundle and SHAP_E_BPE to its vocabulary.")
        }
        let runtime = try ShapERuntime(modelBundleURL: URL(fileURLWithPath: path),
                                       bpeVocabularyURL: URL(fileURLWithPath: bpe))
        for image in [false, true] {
            func generate(_ count: Int, _ seed: Int) async throws -> [ShapEMeshResult] {
                if image {
                    return try await runtime.generate(
                        image: MLX.zeros([1, 224, 224, 3], type: Float.self), batchSize: count,
                        numInferenceSteps: 4, gridSize: 32, queryBatchSize: 4096, seed: seed)
                }
                return try await runtime.generate(
                    prompt: "a red chair", batchSize: count, numInferenceSteps: 4,
                    gridSize: 32, queryBatchSize: 4096, seed: seed)
            }
            let batch = try await generate(2, 7)
            XCTAssertEqual(batch.count, 2)
            for (index, result) in batch.enumerated() {
                let single = try await generate(1, 7 + index)
                let expected = try XCTUnwrap(single.first).meshResult
                XCTAssertGreaterThan(expected.faces.elementCount, 0)
                XCTAssertEqual(result.meshResult.faces.data, expected.faces.data)
                // Batched decoder projection can round differently. Require the
                // same topology and bound the error for every position and color.
                func compare(_ lhs: RuntimeTensor, _ rhs: RuntimeTensor, tolerance: Float) throws {
                    XCTAssertEqual(lhs.shape, rhs.shape)
                    let pairs = try zip(lhs.float32Values(), rhs.float32Values())
                    let delta = pairs.reduce(Float.zero) { largest, pair in
                        let difference = abs(pair.0 - pair.1)
                        return difference.isFinite ? max(largest, difference) : .infinity
                    }
                    XCTAssertLessThanOrEqual(delta, tolerance, "image=\(image), row=\(index), \(lhs.name)")
                }
                // Stay within 1% of a grid cell and one 8-bit color level.
                try compare(result.meshResult.vertices, expected.vertices, tolerance: 2.0 / 31 / 100)
                try compare(XCTUnwrap(result.meshResult.vertexChannels?["RGBA"]),
                            XCTUnwrap(expected.vertexChannels?["RGBA"]), tolerance: 1.0 / 255)
            }
        }
    }
}

extension ShapEMeshResultArrayTests {
    func testVolumeChunksMatchDenseGridAcrossPlaneBoundaries() throws {
        let bundle = try RuntimeArtifactBundle(bundleURL: RuntimeBundleFixture.bundleURL)
        let renderer = try STFMeshRenderer(artifact: bundle.loadRendererArtifact())
        let grid = 7
        let total = grid * grid * grid
        let dense = renderer.volumeQueryPoints(gridSize: grid).asArray(Float.self)
        for size in [13, 49, 128, 4096] {
            let chunks = stride(from: 0, to: total, by: size).flatMap { start in
                renderer.volumePointChunk(gridSize: grid, range: start..<min(start + size, total))
                    .asArray(Float.self)
            }
            XCTAssertEqual(chunks, dense)
        }
    }
}
