import Foundation

/// HFA1 container: a JSON header followed by raw little-endian arrays. See docs/ARCHITECTURE.md.
/// The file is memory mapped; array views stay valid while the HFAFile is alive.
public final class HFAFile: @unchecked Sendable {
  public struct ArrayInfo: Codable, Sendable {
    public var type: String
    public var shape: [Int]
    public var offset: Int
    public var length: Int
    public var count: Int { shape.first ?? 0 }
  }

  public enum Failure: Error, CustomStringConvertible {
    case badFile(String), missingArray(String), badType(String)
    public var description: String {
      switch self {
      case .badFile(let s): "bad HFA file: \(s)"
      case .missingArray(let s): "missing array: \(s)"
      case .badType(let s): "wrong element layout: \(s)"
      }
    }
  }

  private struct Header: Decodable { var kind: String; var arrays: [String: ArrayInfo] }
  private struct MetaBox<M: Decodable>: Decodable { var meta: M }

  public let url: URL
  public let kind: String
  public let arrays: [String: ArrayInfo]
  private let data: NSData
  private let json: Data

  public init(url: URL) throws {
    self.url = url
    data = try NSData(contentsOf: url, options: .alwaysMapped)
    guard data.length >= 16, memcmp(data.bytes, "HFA1", 4) == 0 else { throw Failure.badFile(url.lastPathComponent) }
    let n = Int(data.bytes.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
    guard 16 + n <= data.length else { throw Failure.badFile("\(url.lastPathComponent): truncated header") }
    json = Data(bytes: data.bytes + 16, count: n)
    let h = try JSONDecoder().decode(Header.self, from: json)
    for (name, a) in h.arrays where a.offset < 0 || a.length < 0 || a.offset + a.length > data.length {
      throw Failure.badFile("\(url.lastPathComponent): array \(name) is out of range")
    }
    kind = h.kind
    arrays = h.arrays
  }

  public func meta<M: Decodable>(_: M.Type = M.self) throws -> M { try JSONDecoder().decode(MetaBox<M>.self, from: json).meta }
  public func has(_ name: String) -> Bool { arrays[name] != nil }

  public func bytes(_ name: String) throws -> UnsafeRawBufferPointer {
    guard let a = arrays[name] else { throw Failure.missingArray("\(url.lastPathComponent):\(name)") }
    return UnsafeRawBufferPointer(start: data.bytes + a.offset, count: a.length)
  }

  /// Typed view. T must be tightly packed, for example Float or UInt32. SIMD3 is not: use Float and stride by 3.
  public func array<T: BitwiseCopyable>(_ name: String, as _: T.Type = T.self) throws -> UnsafeBufferPointer<T> {
    let b = try bytes(name)
    guard b.count % MemoryLayout<T>.stride == 0 else { throw Failure.badType("\(url.lastPathComponent):\(name)") }
    return b.bindMemory(to: T.self)
  }

  public func float3(_ name: String) throws -> [SIMD3<Float>] {
    let f = try array(name, as: Float.self)
    return (0..<f.count / 3).map { SIMD3(f[$0 * 3], f[$0 * 3 + 1], f[$0 * 3 + 2]) }
  }
}

/// Builds HFA1 files. Tools/hfa.py is the Python equivalent.
public struct HFAWriter {
  private var entries: [(name: String, type: String, shape: [Int], data: Data)] = []
  public init() {}

  public mutating func add<T: BitwiseCopyable>(_ name: String, _ values: [T], type: String, columns: Int = 1) {
    let shape = columns == 1 ? [values.count] : [values.count / columns, columns]
    entries.append((name, type, shape, values.withUnsafeBytes { Data($0) }))
  }

  public func write<M: Encodable>(kind: String, meta: M, to url: URL) throws {
    let metaObject = try JSONSerialization.jsonObject(with: JSONEncoder().encode(meta), options: .fragmentsAllowed)
    func header(_ base: Int) throws -> Data {
      var offset = base, list: [String: Any] = [:]
      for e in entries {
        list[e.name] = ["type": e.type, "shape": e.shape, "offset": offset, "length": e.data.count]
        offset += (e.data.count + 255) & ~255
      }
      return try JSONSerialization.data(withJSONObject: ["kind": kind, "meta": metaObject, "arrays": list], options: .sortedKeys)
    }
    // Offsets are part of the header, so grow the reserved size until it fits.
    var base = 256
    var json = try header(base)
    while 16 + json.count > base { base = (16 + json.count + 64 + 255) & ~255; json = try header(base) }
    json.append(Data(repeating: 0x20, count: base - 16 - json.count))
    var out = Data("HFA1".utf8)
    for v in [UInt32(json.count), 1, 0] { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
    out.append(json)
    for e in entries { out.append(e.data); out.append(Data(repeating: 0, count: ((e.data.count + 255) & ~255) - e.data.count)) }
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try out.write(to: url, options: .atomic)
  }
}
