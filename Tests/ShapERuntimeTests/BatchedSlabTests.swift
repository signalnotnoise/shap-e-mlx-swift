import Foundation
import CoreGraphics
import Darwin
import MLX
import Metal
import XCTest
@testable import ShapERuntime

final class BatchedSlabTests: XCTestCase {
    func testExtractionStrategyRejectsInvalidDepth() throws {
        XCTAssertNil(try MeshExtractionStrategy.fullVolume.validatedSlabDepth())
        XCTAssertEqual(try MeshExtractionStrategy.slabStreaming().validatedSlabDepth(), 8)
        for depth in [0, -1, Int.min] {
            XCTAssertThrowsError(try MeshExtractionStrategy.slabStreaming(depth: depth).validatedSlabDepth()) { error in
                guard case STFRendererError.invalidSlabDepth(let actual) = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
                XCTAssertEqual(actual, depth)
            }
        }
    }

    func testRendererStrategiesWithoutModelBundle() throws {
        try Device.withDefaultDevice(.cpu) {
            func tensor(_ values: [Float], _ shape: [Int]) throws -> RuntimeTensor {
                try RuntimeTensor(name: "synthetic", shape: shape, dataType: .float32,
                                  data: values.withUnsafeBufferPointer { Data(buffer: $0) })
            }
            // Route only X through a width-one network. The two rows have
            // opposite signs, so a swapped variation or a broadcast is visible.
            let weights = try [
                4: tensor([1] + Array(repeating: 0, count: 51), [1,52]),
                5: tensor([1], [1,1]),
                6: tensor([1,0,1,1,1], [5,1])
            ]
            let zero = try tensor([0], [1])
            var biases = Dictionary(uniqueKeysWithValues: (0..<6).map { ($0, zero) })
            biases[6] = try tensor([0,0,0,0,0], [5])
            let renderer = try STFMeshRenderer(artifact: RendererArtifact(
                gridSize: 6, bboxMin: tensor([-1,-1,-1], [3]), bboxMax: tensor([1,1,1], [3]),
                staticWeights: weights, staticBiases: biases, separateCoarseChannels: false))
            var x = [Float](repeating: 0, count: 93 * 2)
            x[0] = 1
            x[93] = -1
            var params = ["nerstf.mlp.0.weight": MLXArray(x, [2,1,93])]
            for i in 1...3 { params["nerstf.mlp.\(i).weight"] = MLX.ones([2,1,1]) }
            XCTAssertThrowsError(try renderer.extractMeshes(dynamicParams: params,
                meshExtraction: .slabStreaming(depth: 0))) { error in
                guard case STFRendererError.invalidSlabDepth(0) = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
            let dense = try renderer.extractMeshes(dynamicParams: params, queryBatchSize: 64,
                includeVertexColors: true).meshes
            XCTAssertEqual(dense.count, 2)
            XCTAssertNotEqual(dense[0].vertices.data, dense[1].vertices.data)
            for (depth, expected) in [(2, 9), (Int.max, 7)] {
                var volume: [Int] = []
                let rows = try renderer.extractMeshes(dynamicParams: params, queryBatchSize: 64,
                    includeVertexColors: true, meshExtraction: .slabStreaming(depth: depth)) { phase, step, total in
                        if phase == "volume" {
                            XCTAssertEqual(total, expected)
                            volume.append(step)
                        }
                    }.meshes
                XCTAssertEqual(volume, Array(1...expected))
                XCTAssertEqual(rows.count, dense.count)
                for (row, reference) in zip(rows, dense) {
                    XCTAssertGreaterThan(row.faces.elementCount, 0)
                    XCTAssertEqual(row.vertices, reference.vertices)
                    XCTAssertEqual(Self.triangles(try row.faces.int32Values()),
                                   Self.triangles(try reference.faces.int32Values()))
                    XCTAssertEqual(row.vertexChannels, reference.vertexChannels)
                }
            }
        }
    }

    /// Canonicalize triangle order and cyclic rotation, preserving winding and duplicates.
    static func triangles(_ faces: [Int32]) -> [[Int32]] {
        stride(from: 0, to: faces.count, by: 3).map { i in
            let f = Array(faces[i..<(i + 3)])
            let first = f.firstIndex(of: f.min()!)!
            return (0..<3).map { f[(first + $0) % 3] }
        }.sorted { $0.lexicographicallyPrecedes($1) }
    }

    func testAnalyticSlabsMatchDenseAcrossBoundaries() throws {
        try Device.withDefaultDevice(.cpu) { try compareSlabs(metal: false) }
    }

    func testMetalSlabsMatchDenseAcrossBoundaries() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device unavailable")
        try compareSlabs(metal: true)
    }

    private func compareSlabs(metal: Bool) throws {
        let g = 13
        let lo = MLXArray([Float(-1), -1, -1]), size = MLXArray([Float(2), 2, 2])
        for batch in [2, 4] {
            // Interior sphere, exterior-crossing plane, empty row, and all-positive row.
            let fields = (0..<batch).map { row in
                (0..<(g * g * g)).map { i -> Float in
                    let x = Float(i / (g*g)) / Float(g-1) * 2 - 1
                    let y = Float((i/g) % g) / Float(g-1) * 2 - 1
                    let z = Float(i % g) / Float(g-1) * 2 - 1
                    switch row {
                    case 0: return 0.63 - sqrt(x*x + y*y + z*z)
                    case 1: return x + y * 0.31 + z * 0.17 - 0.123
                    case 2: return -1
                    default: return 1
                    }
                }
            }
            let dense = fields.map { values -> (verts: MLXArray, faces: MLXArray) in
                let sdf = MLX.padded(MLXArray(values, [g,g,g]), widths: [IntOrPair(1),IntOrPair(1),IntOrPair(1)], value: MLXArray(Float(-1)))
                return MarchingCubes.extract(sdf: sdf, bboxMin: lo, bboxSize: size)
            }
            for depth in [1, 4, 8, 32] {
                var visited: [Int] = []
                var reports: [(String, Int, Int)] = []
                let slabs = try BatchedSlabMesher.extract(
                    grid: g, batchSize: batch, depth: depth, queryBatchSize: 97,
                    bboxMin: lo, bboxSize: size, useMetal: metal, check: {},
                    evaluate: { range in
                        visited.append(contentsOf: range)
                        return MLXArray(fields.flatMap { Array($0[range]) }, [batch,range.count,1])
                    }, progress: { reports.append(($0,$1,$2)) })
                XCTAssertEqual(visited, Array(0..<(g*g*g)), "Every sample evaluated exactly once")
                let volume = reports.filter { $0.0 == "volume" }
                XCTAssertEqual(volume.map { $0.1 }, Array(1...volume.count))
                XCTAssertTrue(volume.allSatisfy { $0.2 == volume.count })
                XCTAssertEqual(reports.last?.0, "meshing")
                for row in 0..<batch {
                    let expected = dense[row], actual = slabs[row]
                    XCTAssertEqual(actual.verts.shape, expected.verts.shape)
                    let a = actual.verts.asArray(Float.self), b = expected.verts.asArray(Float.self)
                    XCTAssertLessThanOrEqual(zip(a,b).map { abs($0-$1) }.max() ?? 0, 1e-6)
                    let f = actual.faces
                    XCTAssertEqual(Self.triangles(f), Self.triangles(expected.faces.asArray(Int32.self)))
                    let topology = MeshTopology.stats(vertexCount: actual.verts.shape[0], faces: f)
                    XCTAssertEqual(topology.boundaryEdgeCount, 0, "batch=\(batch) metal=\(metal) depth=\(depth) row=\(row)")
                    XCTAssertEqual(topology.nonManifoldEdgeCount, 0)
                    XCTAssertEqual(topology.invalidFaceCount, 0)
                }
            }
        }
        XCTAssertEqual(SlabPlan(grid: g, depth: 4).starts, [0,4,8,12])
        XCTAssertEqual(SlabPlan(grid: g, depth: 4).padded, 15)
    }

    func testSlabCheckStopsFurtherEvaluation() throws {
        enum Stop: Error { case cancelled }
        var checks = 0, evaluations = 0
        XCTAssertThrowsError(try BatchedSlabMesher.extract(
            grid: 9, batchSize: 4, depth: 2, queryBatchSize: 13,
            bboxMin: MLXArray([Float(-1),-1,-1]), bboxSize: MLXArray([Float(2),2,2]),
            useMetal: false, check: { checks += 1; if checks == 4 { throw Stop.cancelled } },
            evaluate: { range in evaluations += 1; return MLX.zeros([4,range.count,1]) }, progress: nil))
        XCTAssertEqual(evaluations, 2)
    }

    func testMetalSlabCheckStopsBeforeEitherSubmission() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device unavailable")
        for stopAt in [1, 2] {
            var checks = 0
            var accumulator = SlabMeshAccumulator()
            XCTAssertThrowsError(try MetalMarchingCubes.appendTriangles(
                sdfFloats: [1,-1,-1,-1,-1,-1,-1,-1], shape: [2,2,2],
                bboxMinF: [-1,-1,-1], bboxSizeF: [2,2,2], full: [2,2,2], offsetX: 0, check: {
                    checks += 1
                    if checks == stopAt { throw ShapERuntimeError.gpuNotForeground }
                }, into: &accumulator)) { error in
                    guard case ShapERuntimeError.gpuNotForeground = error else {
                        return XCTFail("Unexpected error: \(error)")
                    }
                }
            XCTAssertEqual(checks, stopAt)
            XCTAssertTrue(accumulator.finish().faces.isEmpty)
        }
    }

    func testCancellationAfterSlabQueryStopsBeforeMeshing() async throws {
        let work = Task {
            var evaluations = 0
            do {
                _ = try BatchedSlabMesher.extract(
                    grid: 3, batchSize: 2, depth: 4, queryBatchSize: 27,
                    bboxMin: MLXArray([Float(-1),-1,-1]), bboxSize: MLXArray([Float(2),2,2]),
                    useMetal: true, check: throwIfMetalNotPermitted,
                    evaluate: { range in
                        evaluations += 1
                        return MLX.ones([2,range.count,1])
                    }, progress: { phase, _, _ in
                        if phase == "volume" { withUnsafeCurrentTask { $0?.cancel() } }
                        else { XCTFail("Unexpected phase after cancellation: \(phase)") }
                    })
                XCTFail("Cancelled extraction returned geometry")
            } catch is CancellationError {
                XCTAssertEqual(evaluations, 1)
            }
        }
        try await work.value
    }

    private func realParams(batch: Int) throws -> (STFMeshRenderer, [String: MLXArray]) {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["SHAP_E_SLAB_TEST_BUNDLE"], let bpe = env["SHAP_E_BPE"] else {
            throw XCTSkip("Set SHAP_E_SLAB_TEST_BUNDLE and SHAP_E_BPE for real-weight slab checks.")
        }
        let runtime = try ShapERuntime(modelBundleURL: URL(fileURLWithPath: path), bpeVocabularyURL: URL(fileURLWithPath: bpe))
        let embeddings = try runtime.embedder.embedText(["a red chair"])
        let uncond = try runtime.embedder.embedText([""])
        var latents: [MLXArray] = []
        for i in 0..<batch {
            let sampled = try KarrasSampler.sample(
                denoiser: runtime.denoiser, embeddings: embeddings, uncondEmbeddings: uncond,
                shape: (batchSize: 1, dLatent: runtime.transformer.dLatent),
                config: KarrasSampler.Config(steps: 8, guidanceScale: 15, seed: 734469 + i))
            MLX.eval(sampled.x)
            latents.append(sampled.x)
        }
        let params = try runtime.projector.project(latent: MLX.concatenated(latents, axis: 0))
        MLX.eval(Array(params.values))
        return (runtime.renderer, params)
    }

    // Dense Metal emits triangles in arbitrary order. Match each vertex once
    // by position, then reuse the same mapping for connectivity and colors.
    private func nearestVertices(_ actual: [Float], _ reference: [Float]) -> [Int] {
        var mapping: [Int] = []
        for i in stride(from: 0, to: actual.count, by: 3) {
            var best = Float.infinity
            var closest = 0
            for j in stride(from: 0, to: reference.count, by: 3) {
                let dx = actual[i] - reference[j]
                let dy = actual[i + 1] - reference[j + 1]
                let dz = actual[i + 2] - reference[j + 2]
                let distance = dx * dx + dy * dy + dz * dz
                if distance < best {
                    best = distance
                    closest = j / 3
                }
            }
            mapping.append(closest)
        }
        return mapping
    }

    private func maximumError(_ actual: [Float], _ reference: [Float],
                              mapping: [Int], channels: Int) -> Float {
        guard actual.count == reference.count, actual.count == mapping.count * channels else {
            return .infinity
        }
        var largest: Float = 0
        for (i, j) in mapping.enumerated() {
            for c in 0..<channels {
                let difference = abs(actual[i * channels + c] - reference[j * channels + c])
                guard difference.isFinite else { return .infinity }
                largest = max(largest, difference)
            }
        }
        return largest
    }

    func testRealWeightBatchGeometryColorsAndProgress() throws {
        let previousLimit = Memory.cacheLimit
        defer { Memory.cacheLimit = previousLimit }
        Memory.cacheLimit = 256 * 1024 * 1024
        let (renderer, params) = try realParams(batch: 4)
        for batch in [1,2,4] {
            let selected = params.mapValues { $0[0..<batch] }
            let dense = try renderer.extractMeshes(dynamicParams: selected, queryBatchSize: 1024,
                includeVertexColors: true, gridSizeOverride: 33)
            for metal in MTLCreateSystemDefaultDevice() == nil ? [false] : [false, true] {
                var phases: [String] = []
                let streamed = try renderer.extractMeshes(dynamicParams: selected, queryBatchSize: 1024,
                    includeVertexColors: true, gridSizeOverride: 33, useMetalMarchingCubes: metal,
                    meshExtraction: .slabStreaming(),
                    progress: { phase, _, _ in phases.append(phase) })
                XCTAssertEqual(streamed.meshes.count, batch)
                let rank = ["volume": 0, "meshing": 1, "colors": 2]
                XCTAssertEqual(phases.map { rank[$0]! }, phases.map { rank[$0]! }.sorted())
                for row in 0..<batch {
                    let a = streamed.meshes[row], b = dense.meshes[row]
                    XCTAssertGreaterThan(b.faces.elementCount, 0)
                    XCTAssertEqual(a.vertices.shape, b.vertices.shape)
                    let av = try a.vertices.float32Values(), bv = try b.vertices.float32Values()
                    guard av.count == bv.count else { return XCTFail("Vertex counts differ") }
                    let vertexCount = av.count / 3
                    let mapping = batch == 1 && metal ? nearestVertices(av, bv) : Array(0..<vertexCount)
                    XCTAssertEqual(Set(mapping).count, vertexCount)
                    let remappedFaces = try a.faces.int32Values().map { Int32(mapping[Int($0)]) }
                    XCTAssertEqual(Self.triangles(remappedFaces), Self.triangles(try b.faces.int32Values()))
                    let delta = maximumError(av, bv, mapping: mapping, channels: 3)
                    XCTAssertLessThan(delta, 2.0 / 32 / 100)
                    let ca = try XCTUnwrap(a.vertexChannels?["RGBA"]).float32Values()
                    let cb = try XCTUnwrap(b.vertexChannels?["RGBA"]).float32Values()
                    XCTAssertEqual(ca.count, cb.count)
                    let colorError = maximumError(ca, cb, mapping: mapping, channels: 4)
                    XCTAssertLessThan(colorError, 1.0 / 255)
                }
            }
        }
    }

    func testGenerationStrategiesPreserveFinalAndPreviewMeshes() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let bundle = env["SHAP_E_SLAB_TEST_BUNDLE"], let bpe = env["SHAP_E_BPE"] else {
            throw XCTSkip("Set SHAP_E_SLAB_TEST_BUNDLE and SHAP_E_BPE for generation strategy checks.")
        }
        let runtime = try ShapERuntime(modelBundleURL: URL(fileURLWithPath: bundle),
                                       bpeVocabularyURL: URL(fileURLWithPath: bpe))
        let context = try XCTUnwrap(CGContext(data: nil, width: 224, height: 224,
            bitsPerComponent: 8, bytesPerRow: 224 * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(gray: 0.5, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 224, height: 224))
        let cgImage = try XCTUnwrap(context.makeImage())
        for input in ["text", "mlxImage", "cgImage"] {
            var reference: [ShapEMeshResult] = []
            var referencePreviews: [[ShapEMeshResult]] = []
            for strategy in [MeshExtractionStrategy.fullVolume, .slabStreaming(depth: 3)] {
                var previews: [[ShapEMeshResult]] = []
                var volumeTotal = 0
                let progress: ShapERuntime.ShapEProgressCallback = { phase, _, total, meshes in
                    if let meshes { previews.append(meshes) }
                    if phase == "volume" { volumeTotal = total }
                }
                let results: [ShapEMeshResult]
                switch input {
                case "text":
                    results = try await runtime.generate(prompt: "a red chair", batchSize: 2,
                        numInferenceSteps: 4, gridSize: 17, queryBatchSize: 1024, seed: 7,
                        progressInterval: 2, meshExtraction: strategy, progress: progress)
                case "mlxImage":
                    results = try await runtime.generate(image: MLX.zeros([1,224,224,3]), batchSize: 2,
                        numInferenceSteps: 4, gridSize: 17, queryBatchSize: 1024, seed: 7,
                        progressInterval: 2, meshExtraction: strategy, progress: progress)
                default:
                    results = try await runtime.generate(image: cgImage, batchSize: 2,
                        numInferenceSteps: 4, gridSize: 17, queryBatchSize: 1024, seed: 7,
                        progressInterval: 2, meshExtraction: strategy, progress: progress)
                }
                XCTAssertEqual(results.count, 2)
                XCTAssertFalse(previews.isEmpty, input)
                XCTAssertTrue(previews.allSatisfy { $0.count == 2 })
                if strategy == .fullVolume {
                    reference = results
                    referencePreviews = previews
                    XCTAssertEqual(volumeTotal, 10)
                    continue
                }
                // Distinguishes actual slab execution from accidentally using the default.
                XCTAssertEqual(volumeTotal, SlabPlan(grid: 17, depth: 3).chunkCount(querySize: 512))
                XCTAssertEqual(previews.count, referencePreviews.count)
                // Access every preview after later extracts/cache clears to check ownership.
                for (actualBatch, expectedBatch) in zip(previews + [results], referencePreviews + [reference]) {
                    for (actual, expected) in zip(actualBatch, expectedBatch) {
                        XCTAssertEqual(actual.meshResult.vertices.shape, expected.meshResult.vertices.shape)
                        XCTAssertEqual(Self.triangles(try actual.facesArray()), Self.triangles(try expected.facesArray()))
                        let a = try actual.verticesArray(), b = try expected.verticesArray()
                        XCTAssertTrue(zip(a,b).allSatisfy { abs($0-$1) <= 2.0/16/100 })
                        if a.isEmpty {
                            XCTAssertNil(try actual.colorsArray())
                            XCTAssertNil(try expected.colorsArray())
                            continue
                        }
                        let ca = try XCTUnwrap(actual.colorsArray()), cb = try XCTUnwrap(expected.colorsArray())
                        XCTAssertEqual(ca.count, cb.count)
                        XCTAssertTrue(zip(ca,cb).allSatisfy { abs($0-$1) <= 1.0/255 })
                    }
                }
                XCTAssertTrue(results.contains { $0.meshResult.faces.elementCount > 0 })
            }
        }
    }

    /// Run each mode in a fresh test process for isolated peak accounting.
    func testExtractionBenchmark() throws {
        let env = ProcessInfo.processInfo.environment
        guard let mode = env["SHAP_E_SLAB_BENCH_MODE"] else { throw XCTSkip("Opt-in slab benchmark") }
        let batch = Int(env["SHAP_E_SLAB_BENCH_BATCH"] ?? "2")!
        let grid = Int(env["SHAP_E_SLAB_BENCH_GRID"] ?? "257")!
        let metal = env["SHAP_E_SLAB_BENCH_METAL"] == "1"
        try XCTSkipIf(metal && MTLCreateSystemDefaultDevice() == nil, "Metal device unavailable")
        let previousLimit = Memory.cacheLimit
        defer { Memory.cacheLimit = previousLimit }
        Memory.cacheLimit = 256 * 1024 * 1024
        let (renderer, params) = try realParams(batch: batch)
        Memory.clearCache()
        let active = Memory.activeMemory
        Memory.peakMemory = 0
        let monitor = ExtractionRSSMonitor()
        monitor.start()
        defer { monitor.stop() }
        let start = Date()
        let mesh = try renderer.extractMeshes(dynamicParams: params, queryBatchSize: 16384,
            includeVertexColors: true, gridSizeOverride: grid, useMetalMarchingCubes: metal,
            slabDepth: mode == "slab" ? 8 : nil)
        let seconds = Date().timeIntervalSince(start)
        monitor.stop()
        let report: [String: Any] = ["mode": mode, "batch": batch, "grid": grid, "metal": metal,
            "seconds": seconds, "mlxActiveBefore": active, "mlxPeak": Memory.peakMemory,
            "sampledRSSPeak": monitor.peak,
            "vertices": mesh.meshes.map { $0.vertices.shape[0] }, "faces": mesh.meshes.map { $0.faces.shape[0] }]
        let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
        print("SLAB_BENCHMARK " + String(decoding: data, as: UTF8.self))
        if let dir = env["SHAP_E_SLAB_BENCH_OUT"] {
            let url = URL(fileURLWithPath: dir)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            let name = "\(mode)-b\(batch)-\(metal ? "metal" : "cpu")"
            try data.write(to: url.appendingPathComponent(name + ".json"))
            try JSONEncoder().encode(mesh.meshes).write(to: url.appendingPathComponent(name + ".meshes.json"))
        }
    }
}

/// Samples process resident memory during extraction, excluding test startup and diffusion.
private final class ExtractionRSSMonitor: @unchecked Sendable {
    private let queue = DispatchQueue(label: "shap-e.slab-rss")
    private let lock = NSLock()
    private var value: UInt64 = 0
    private var timer: DispatchSourceTimer?
    var peak: UInt64 { lock.lock(); defer { lock.unlock() }; return value }
    func start() {
        sample()
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(10))
        timer.setEventHandler { [weak self] in self?.sample() }
        self.timer = timer
        timer.resume()
    }
    func stop() {
        timer?.cancel()
        timer = nil
        queue.sync {}
        sample()
    }
    private func sample() {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        if result == KERN_SUCCESS {
            lock.lock(); value = max(value, info.resident_size); lock.unlock()
        }
    }
}
