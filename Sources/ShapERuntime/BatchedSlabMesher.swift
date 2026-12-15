import Foundation
import MLX

/// Marching-cubes vertices plus their exact lattice-edge identities (never position hashes).
struct IdentifiedMesh {
    let verts: MLXArray
    let faces: MLXArray
    let edgeIDs: MLXArray

    static var empty: Self {
        Self(verts: MLX.zeros([0, 3], type: Float.self),
             faces: MLX.zeros([0, 3], type: Int32.self),
             edgeIDs: MLX.zeros([0], type: Int32.self))
    }
}

/// Owns disjoint X cell ranges in the padded lattice. Adjacent ranges share one sample plane.
struct SlabPlan {
    let grid: Int
    let depth: Int
    var padded: Int { grid + 2 }
    var starts: [Int] { Array(stride(from: 0, to: grid + 1, by: depth)) }
    func end(_ start: Int) -> Int { min(start + depth, grid + 1) }
    func newPoints(_ start: Int) -> Range<Int> {
        // Padded x=1...G corresponds to unpadded x=0..<G.
        let first = max(1, start + 1)
        let last = min(grid, end(start))
        return ((first - 1) * grid * grid)..<(last * grid * grid)
    }
    func chunkCount(querySize: Int) -> Int {
        starts.reduce(0) { $0 + (newPoints($1).count + querySize - 1) / querySize }
    }
}

/// Output-sized storage only. No SDF or MLX graph survives append().
struct SlabMeshAccumulator {
    private var edgeToIndex: [Int32: Int32] = [:]
    private var edges: [Int32] = []
    private var vertices: [Float] = []
    private var faces: [Int32] = []

    mutating func append(_ mesh: IdentifiedMesh, shape: [Int], offsetX: Int, fullSize: Int) {
        let ids = mesh.edgeIDs.asArray(Int32.self)
        let xyz = mesh.verts.asArray(Float.self)
        let triangles = mesh.faces.asArray(Int32.self)
        var remap = [Int32](repeating: 0, count: ids.count)
        for (i, id) in ids.enumerated() {
            let global = Self.globalEdge(id, shape: shape, offsetX: offsetX, fullSize: fullSize)
            if let existing = edgeToIndex[global] {
                remap[i] = existing
            } else {
                let index = Int32(edges.count)
                edgeToIndex[global] = index
                remap[i] = index
                edges.append(global)
                vertices.append(contentsOf: xyz[(i * 3)..<(i * 3 + 3)])
            }
        }
        faces.append(contentsOf: triangles.map { remap[Int($0)] })
    }

    /// Same directional edge numbering as dense CPU MC, translated from the local slab.
    static func globalEdge(_ id: Int32, shape: [Int], offsetX: Int, fullSize p: Int) -> Int32 {
        let x = shape[0], y = shape[1], z = shape[2]
        let nx = (x - 1) * y * z, ny = x * (y - 1) * z
        let n = Int(id)
        if n < nx { return Int32(n + offsetX * p * p) }
        let globalNX = (p - 1) * p * p
        if n < nx + ny {
            return Int32(globalNX + n - nx + offsetX * (p - 1) * p)
        }
        return Int32(globalNX + p * (p - 1) * p + n - nx - ny + offsetX * p * (p - 1))
    }

    mutating func finish() -> (verts: MLXArray, faces: MLXArray) {
        // Release CPU geometry and stitching maps as soon as this row is finalized.
        defer { self = Self() }
        // Preserve dense CPU vertex ordering; Metal triangle ordering remains unspecified.
        let order = edges.indices.sorted { edges[$0] < edges[$1] }
        var remap = [Int32](repeating: 0, count: order.count)
        var sorted: [Float] = []
        sorted.reserveCapacity(vertices.count)
        for (new, old) in order.enumerated() {
            remap[old] = Int32(new)
            sorted.append(contentsOf: vertices[(old * 3)..<(old * 3 + 3)])
        }
        return (MLXArray(sorted, [order.count, 3]),
                MLXArray(faces.map { remap[Int($0)] }, [faces.count / 3, 3]))
    }
}

/// Slab scheduling is independent of the neural renderer so analytic fields can test seams.
/// The evaluator receives absolute unpadded linear indices and must return [B,N,1].
enum BatchedSlabMesher {
    static func extract(
        grid: Int, batchSize: Int, depth: Int, queryBatchSize: Int,
        bboxMin: MLXArray, bboxSize: MLXArray, useMetal: Bool,
        check: () throws -> Void,
        evaluate: (Range<Int>) throws -> MLXArray,
        progress: STFMeshRenderer.MeshExtractProgress?
    ) throws -> [(verts: MLXArray, faces: MLXArray)] {
        precondition(grid >= 2 && depth > 0 && queryBatchSize > 0 && batchSize > 0)
        let plan = SlabPlan(grid: grid, depth: depth)
        let p = plan.padded, plane = p * p
        let total = plan.chunkCount(querySize: queryBatchSize)
        var completed = 0
        var accumulators = [SlabMeshAccumulator](repeating: SlabMeshAccumulator(), count: batchSize)
        var boundary = [[Float]](repeating: [], count: batchSize)
        for start in plan.starts {
            try check()
            let end = plan.end(start), samples = end - start + 1
            // Only exterior faces stay -1; internal first/last planes are evaluated or shared.
            var slabs = (0..<batchSize).map { b -> [Float] in
                var slab = [Float](repeating: -1, count: samples * plane)
                if start > 0 { slab.replaceSubrange(0..<plane, with: boundary[b]) }
                return slab
            }
            let points = plan.newPoints(start)
            for i in stride(from: points.lowerBound, to: points.upperBound, by: queryBatchSize) {
                try check()
                let range = i..<min(i + queryBatchSize, points.upperBound)
                // Materialize each query before the next; never retain its MLP graph in the slab.
                let values = try (evaluate(range) + Float(0)).asArray(Float.self)
                precondition(values.count == batchSize * range.count)
                for b in 0..<batchSize {
                    for (j, absolute) in range.enumerated() {
                        let x = absolute / (grid * grid) + 1 - start
                        let y = (absolute / grid) % grid + 1
                        let z = absolute % grid + 1
                        slabs[b][x * plane + y * p + z] = values[b * range.count + j]
                    }
                }
                completed += 1
                progress?("volume", completed, total)
            }
            for b in 0..<batchSize {
                try check()
                boundary[b] = Array(slabs[b][((samples - 1) * plane)..<(samples * plane)])
                let shape = [samples, p, p]
                let sdf = MLXArray(slabs[b], shape)
                let mesh = useMetal
                    ? try MetalMarchingCubes.extractIdentified(sdf: sdf, bboxMin: bboxMin,
                        bboxSize: bboxSize, fullShape: [p, p, p], offsetX: start, check: check)
                    : MarchingCubes.extractIdentified(sdf: sdf, bboxMin: bboxMin,
                        bboxSize: bboxSize, fullShape: [p, p, p], offsetX: start)
                accumulators[b].append(mesh, shape: shape, offsetX: start, fullSize: p)
            }
        }
        try check()
        progress?("meshing", batchSize, batchSize)
        var results: [(verts: MLXArray, faces: MLXArray)] = []
        results.reserveCapacity(batchSize)
        for b in accumulators.indices {
            try check()
            results.append(accumulators[b].finish())
        }
        return results
    }
}
