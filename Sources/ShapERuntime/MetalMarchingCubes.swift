import Foundation
import Metal
import MLX
import simd

public enum MetalMarchingCubesError: Error, LocalizedError {
    case deviceNotFound
    case libraryNotFound
    case functionNotFound(String)
    case bufferAllocationFailed
    case sdfLayoutMismatch(expected: Int, actual: Int)
    
    public var errorDescription: String? {
        switch self {
        case .deviceNotFound: return "No suitable Metal device found."
        case .libraryNotFound: return "Could not load the Metal library."
        case .functionNotFound(let name): return "Could not find Metal function: \(name)"
        case .bufferAllocationFailed: return "Failed to allocate Metal buffer."
        case .sdfLayoutMismatch(let expected, let actual):
            return "SDF host buffer size mismatch: expected \(expected) floats (X*Y*Z), got \(actual)."
        }
    }
}

public enum MetalMarchingCubes {
    private struct Uniforms {
        var gridSize: simd_uint4
        var bboxMin: simd_float4
        var bboxSize: simd_float4
        var fullGridSize: simd_uint4
        var gridOffset: simd_uint4
    }
    
    nonisolated(unsafe) private static var device: MTLDevice? = MTLCreateSystemDefaultDevice()
    nonisolated(unsafe) private static var commandQueue: MTLCommandQueue? = device?.makeCommandQueue()
    nonisolated(unsafe) private static var countPipelineState: MTLComputePipelineState?
    nonisolated(unsafe) private static var extractPipelineState: MTLComputePipelineState?
    nonisolated(unsafe) private static var mcTableBuffer: MTLBuffer?
    nonisolated(unsafe) private static var numTrisTableBuffer: MTLBuffer?
    private static let setupLock = NSLock()
    
    private static func setup() throws {
        setupLock.lock()
        defer { setupLock.unlock() }
        guard let device = device else { throw MetalMarchingCubesError.deviceNotFound }
        if countPipelineState != nil { return }
        
        guard let library = try? device.makeDefaultLibrary(bundle: Bundle.module) else {
            throw MetalMarchingCubesError.libraryNotFound
        }
        guard let countFunction = library.makeFunction(name: "countTriangles"),
              let extractFunction = library.makeFunction(name: "extractMesh") else {
            throw MetalMarchingCubesError.functionNotFound("countTriangles or extractMesh")
        }
        
        countPipelineState = try device.makeComputePipelineState(function: countFunction)
        extractPipelineState = try device.makeComputePipelineState(function: extractFunction)
        
        // Generate marching cubes tables
        let casesArr = LookupTable.shared.cases.asArray(Int32.self)
        let masksArr = LookupTable.shared.masks.asArray(Bool.self)
        
        var numTrisArr = [Int32](repeating: 0, count: 256)
        for i in 0..<256 {
            var count: Int32 = 0
            for j in 0..<5 {
                if masksArr[i * 5 + j] { count += 1 }
            }
            numTrisArr[i] = count
        }
        
        mcTableBuffer = device.makeBuffer(bytes: casesArr, length: casesArr.count * 4, options: .storageModeShared)
        numTrisTableBuffer = device.makeBuffer(bytes: numTrisArr, length: 256 * 4, options: .storageModeShared)
    }
    
    /// Metal implementation of Marching Cubes.
    public static func extract(
        sdf: MLXArray,
        bboxMin: MLXArray,
        bboxSize: MLXArray
    ) throws -> (verts: MLXArray, faces: MLXArray) {
        try throwIfMetalNotPermitted()
        var accumulator = SlabMeshAccumulator()
        // Dense inputs may be strided. Slabs already have contiguous host storage.
        try appendTriangles(sdfFloats: (sdf + Float(0)).asArray(Float.self), shape: sdf.shape,
            bboxMinF: bboxMin.asArray(Float.self), bboxSizeF: bboxSize.asArray(Float.self),
            full: sdf.shape, offsetX: 0, check: throwIfMetalNotPermitted, into: &accumulator)
        try throwIfMetalNotPermitted()
        let mesh = accumulator.finish(sortedByEdge: false)
        return (mesh.verts, MLXArray(mesh.faces, [mesh.faces.count / 3, 3]))
    }

    /// Each group of three vertices is a triangle. Weld directly into the destination
    /// while the shared Metal buffers are alive, including edges shared by slabs.
    static func appendTriangles(
        sdfFloats: [Float], shape: [Int], bboxMinF: [Float], bboxSizeF: [Float],
        full: [Int], offsetX: Int, check: () throws -> Void, into accumulator: inout SlabMeshAccumulator
    ) throws {
        try setup()
        guard let device = device, let commandQueue = commandQueue,
              let countPipelineState = countPipelineState,
              let extractPipelineState = extractPipelineState,
              let mcTableBuffer = mcTableBuffer,
              let numTrisTableBuffer = numTrisTableBuffer else {
            throw MetalMarchingCubesError.deviceNotFound
        }
        
        let (X, Y, Z) = (shape[0], shape[1], shape[2])
        let expectedSDFCount = X * Y * Z
        guard sdfFloats.count == expectedSDFCount else {
            throw MetalMarchingCubesError.sdfLayoutMismatch(
                expected: expectedSDFCount,
                actual: sdfFloats.count
            )
        }
        guard let sdfBuffer = device.makeBuffer(bytes: sdfFloats, length: sdfFloats.count * 4, options: .storageModeShared) else {
            throw MetalMarchingCubesError.bufferAllocationFailed
        }
        
        var uniforms = Uniforms(
            gridSize: simd_uint4(UInt32(X), UInt32(Y), UInt32(Z), 0),
            bboxMin: simd_float4(bboxMinF[0], bboxMinF[1], bboxMinF[2], 0),
            bboxSize: simd_float4(bboxSizeF[0], bboxSizeF[1], bboxSizeF[2], 0),
            fullGridSize: simd_uint4(UInt32(full[0]), UInt32(full[1]), UInt32(full[2]), 0),
            gridOffset: simd_uint4(UInt32(offsetX), 0, 0, 0)
        )
        
        let totalVoxels = X * Y * Z
        guard let voxelOffsetsBuffer = device.makeBuffer(length: totalVoxels * 4, options: .storageModePrivate),
              let totalTrianglesBuffer = device.makeBuffer(length: 4, options: .storageModeShared) else {
            throw MetalMarchingCubesError.bufferAllocationFailed
        }
        totalTrianglesBuffer.contents().storeBytes(of: UInt32(0), as: UInt32.self)
        
        let gridSize = MTLSize(width: X, height: Y, depth: Z)
        let w = min(8, X)
        let h = min(8, Y)
        let d = min(8, Z)
        let tgSize = MTLSize(width: w, height: h, depth: d)
        
        // 2. Dispatch Pass 1: Count Triangles
        let countCB = commandQueue.makeCommandBuffer()!
        let countCE = countCB.makeComputeCommandEncoder()!
        countCE.setComputePipelineState(countPipelineState)
        countCE.setBuffer(sdfBuffer, offset: 0, index: 0)
        countCE.setBuffer(numTrisTableBuffer, offset: 0, index: 1)
        countCE.setBuffer(totalTrianglesBuffer, offset: 0, index: 2)
        countCE.setBuffer(voxelOffsetsBuffer, offset: 0, index: 3)
        countCE.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 4)
        countCE.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
        countCE.endEncoding()
        
        try check()
        countCB.commit()
        countCB.waitUntilCompleted()
        if let error = countCB.error { throw error }
        
        // 3. Read back Atomic Counters
        let totalTris = Int(totalTrianglesBuffer.contents().load(as: UInt32.self))
        if totalTris == 0 {
            return
        }
        
        let totalVerts = totalTris * 3
        // packed_float3 is 12 bytes per vertex.
        // edgeIds: one int32 global edge index per unindexed vertex (for topological welding).
        guard let vertsBuffer = device.makeBuffer(length: totalVerts * 12, options: .storageModeShared),
              let edgeIdsBuffer = device.makeBuffer(length: totalVerts * 4, options: .storageModeShared) else {
            throw MetalMarchingCubesError.bufferAllocationFailed
        }
        
        // 4. Dispatch Pass 2: Extract Mesh
        let extractCB = commandQueue.makeCommandBuffer()!
        let extractCE = extractCB.makeComputeCommandEncoder()!
        extractCE.setComputePipelineState(extractPipelineState)
        extractCE.setBuffer(sdfBuffer, offset: 0, index: 0)
        extractCE.setBuffer(numTrisTableBuffer, offset: 0, index: 1)
        extractCE.setBuffer(mcTableBuffer, offset: 0, index: 2)
        extractCE.setBuffer(voxelOffsetsBuffer, offset: 0, index: 3)
        extractCE.setBuffer(vertsBuffer, offset: 0, index: 4)
        extractCE.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 6)
        extractCE.setBuffer(edgeIdsBuffer, offset: 0, index: 7)
        extractCE.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
        extractCE.endEncoding()
        
        try check()
        extractCB.commit()
        extractCB.waitUntilCompleted()
        if let error = extractCB.error { throw error }
        
        withExtendedLifetime((vertsBuffer, edgeIdsBuffer)) {
            let xyz = vertsBuffer.contents().bindMemory(to: Float.self, capacity: totalVerts * 3)
            let ids = edgeIdsBuffer.contents().bindMemory(to: Int32.self, capacity: totalVerts)
            accumulator.appendTriangles(xyz: UnsafeBufferPointer(start: xyz, count: totalVerts * 3),
                                        ids: UnsafeBufferPointer(start: ids, count: totalVerts))
        }
    }
}
