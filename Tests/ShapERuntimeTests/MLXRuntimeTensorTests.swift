import Foundation
import MLX
import XCTest
@testable import ShapERuntime

final class MLXRuntimeTensorTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        _ = MLX.Stream.defaultStream(.cpu)
    }

    func testSnapshotCopiesNoncontiguousValues() throws {
        let tensor = MLXRuntimeTensor(
            name: "transposed",
            array: MLXArray([Float(1), 2, 3, 4, 5, 6], [2, 3]).transposed()
        )
        let snapshot = try tensor.snapshot()
        XCTAssertEqual(snapshot.shape, [3, 2])
        XCTAssertEqual(try snapshot.float32Values(), [1, 4, 2, 5, 3, 6])
    }

    func testCodablePreservesInt64WithoutFloatConversion() throws {
        let values = [Int64.max, Int64.min, 16_777_217]
        let tensor = MLXRuntimeTensor(name: "integers", array: MLXArray(values))
        let encoded = try JSONEncoder().encode(tensor)
        let decoded = try JSONDecoder().decode(MLXRuntimeTensor.self, from: encoded)
        XCTAssertEqual(decoded.name, "integers")
        XCTAssertEqual(decoded.dtype, .int64)
        XCTAssertEqual(try decoded.snapshot().int64Values(), values)
    }

    func testDecodedTensorRejectsInvalidByteCount() throws {
        let json = Data(#"{"name":"bad","shape":[2],"dataType":"float32","data":""}"#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(MLXRuntimeTensor.self, from: json))
    }

    func testSnapshotRejectsUnsupportedDType() {
        let tensor = MLXRuntimeTensor(name: "boolean", array: MLXArray([true, false]))
        XCTAssertThrowsError(try tensor.snapshot()) { error in
            guard case MLXRuntimeTensor.MLXTensorError.unsupportedDataType = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }
}
