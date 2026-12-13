//
//  MLXRuntimeTensor.swift
//  ShapERuntime
//
//  Created by Alexander Otero on 12/12/26.
//

import Foundation
import MLX

public struct MLXRuntimeTensor: Codable {
    public let name: String
    public let array: MLXArray

    public var shape: [Int] { array.shape }
    public var dtype: DType { array.dtype }
    public var elementCount: Int { array.size }

    public init(name: String, array: MLXArray) {
        self.name = name
        self.array = array
    }
    public init(
        name: String,
        shape: [Int],
        dataType: TensorDataType,
        data: Data
    ) throws {
        // Reuse existing shape and byte-count validation.
        let tensor = try RuntimeTensor(
            name: name,
            shape: shape,
            dataType: dataType,
            data: data
        )
        self.name = tensor.name
        array = tensor.asMLXLazy()

    }

}

extension MLXRuntimeTensor {
    public func snapshot() throws -> RuntimeTensor {
        let type: TensorDataType

        switch array.dtype {
        case .float32: type = .float32
        case .int32:   type = .int32
        case .int64:   type = .int64
        default:
            throw MLXTensorError.unsupportedDataType
        }

        return try RuntimeTensor(
            name: name,
            shape: shape,
            dataType: type,
            data: array.asData(access: .copy).data
        )
    }

    public enum MLXTensorError: Error {
        case unsupportedDataType
        case failedToCreate
        case failedToLoad
    }
}

extension MLXRuntimeTensor {
    public func encode(to encoder: Encoder) throws {
        try snapshot().encode(to: encoder)
    }

    public init(from decoder: Decoder) throws {
        let tensor = try RuntimeTensor(from: decoder)

        self.name = tensor.name

        switch tensor.dataType {
        case .float32:
            array = MLXArray(
                tensor.data, tensor.shape, type: Float.self
            )
        case .int32:
            array = MLXArray(
                tensor.data, tensor.shape, type: Int32.self
            )
        case .int64:
            array = MLXArray(
                tensor.data, tensor.shape, type: Int64.self
            )
        }
    }
}
