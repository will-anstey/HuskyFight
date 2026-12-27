import HFCore
import simd

/// Finds things near a point on the map. It is rebuilt as a whole after something was added, removed or moved,
/// which takes some microseconds for thousands of things and happens rarely.
public struct SpatialGrid: Sendable {
  @usableFromInline static let cell: Float = 4
  @usableFromInline static let buckets = 4096
  @usableFromInline var heads = [Int32](repeating: -1, count: SpatialGrid.buckets)
  @usableFromInline var next: [Int32] = []
  @usableFromInline var keys: [UInt64] = []
  public var isStale = true
  public init() {}

  @inlinable static func key(_ x: Int32, _ z: Int32) -> UInt64 { UInt64(UInt32(bitPattern: x)) << 32 | UInt64(UInt32(bitPattern: z)) }
  @inlinable static func bucket(_ k: UInt64) -> Int { Int((k &* 0x9E37_79B9_7F4A_7C15) >> 52) }
  @inlinable static func index(_ v: Float) -> Int32 { Int32(max(-1e6, min(1e6, (v / cell).rounded(.down)))) }

  public mutating func rebuild(_ count: Int, _ position: (Int) -> SIMD3<Float>) {
    for i in heads.indices { heads[i] = -1 }
    next.removeAll(keepingCapacity: true)
    keys.removeAll(keepingCapacity: true)
    for i in 0..<count {
      let p = position(i), k = Self.key(Self.index(p.x), Self.index(p.z)), b = Self.bucket(k)
      keys.append(k)
      next.append(heads[b])
      heads[b] = Int32(i)
    }
    isStale = false
  }

  /// Calls the closure with the index of everything in the cells within reach. Some of it is farther away than `radius`.
  @inlinable @inline(__always)
  public func visit(near p: SIMD3<Float>, radius: Float, _ body: (Int) -> Void) {
    for x in Self.index(p.x - radius)...Self.index(p.x + radius) {
      for z in Self.index(p.z - radius)...Self.index(p.z + radius) {
        let k = Self.key(x, z)
        var i = heads[Self.bucket(k)]
        while i >= 0 {
          if keys[Int(i)] == k { body(Int(i)) }
          i = next[Int(i)]
        }
      }
    }
  }
}
