import Foundation
import HFCore
import HFSim
import simd

/// The only error that a decoder throws. Whoever called it drops the packet.
enum DecodeError: Error { case truncated, invalid }

/// Appends values of any width up to 32 bits, least significant bit first.
struct BitWriter {
  private(set) var bytes: [UInt8] = []
  private var pending: UInt64 = 0
  private var pendingBits = 0

  init(capacity: Int = 1200) { bytes.reserveCapacity(capacity) }

  var bitCount: Int { bytes.count * 8 + pendingBits }
  /// Size of the finished message so far.
  var byteCount: Int { bytes.count + (pendingBits > 0 ? 1 : 0) }

  /// Bits of `value` above `count` are ignored.
  mutating func bits(_ value: UInt32, _ count: Int) {
    pending |= (UInt64(value) & ((1 << UInt64(count)) - 1)) << UInt64(pendingBits)
    pendingBits += count
    while pendingBits >= 8 {
      bytes.append(UInt8(truncatingIfNeeded: pending))
      pending >>= 8
      pendingBits -= 8
    }
  }

  mutating func finish() -> [UInt8] {
    if pendingBits > 0 { bytes.append(UInt8(truncatingIfNeeded: pending)); pending = 0; pendingBits = 0 }
    return bytes
  }

  struct Mark { fileprivate let count: Int, pending: UInt64, pendingBits: Int }
  /// For taking back something that turned out not to fit.
  var mark: Mark { Mark(count: bytes.count, pending: pending, pendingBits: pendingBits) }
  mutating func rewind(to m: Mark) {
    bytes.removeLast(bytes.count - m.count)
    pending = m.pending
    pendingBits = m.pendingBits
  }

  mutating func flag(_ on: Bool) { bits(on ? 1 : 0, 1) }
  mutating func signed(_ value: Int32, _ count: Int) { bits(UInt32(bitPattern: value), count) }
  mutating func byte(_ v: UInt8) { bits(UInt32(v), 8) }
  mutating func u16(_ v: UInt16) { bits(UInt32(v), 16) }
  mutating func u32(_ v: UInt32) { bits(v, 32) }
  mutating func u64(_ v: UInt64) { u32(UInt32(truncatingIfNeeded: v)); u32(UInt32(truncatingIfNeeded: v >> 32)) }
  mutating func float(_ v: Float) { u32((v.isFinite ? v : 0).bitPattern) }

  /// Small numbers take few bits: 6, 10, 16 or 32 after a 2-bit length.
  mutating func compact(_ v: UInt32) {
    let i = Compact.widths.firstIndex { $0 == 32 || v >> UInt32($0) == 0 } ?? 3
    bits(UInt32(i), 2)
    bits(v, Compact.widths[i])
  }

  /// A clamped value in `count` bits, in steps of 1 / scale.
  mutating func scaled(_ v: Float, _ scale: Float, _ count: Int) { bits(UInt32(quantized(v, scale, 0...(Float(1 << count) - 1))), count) }

  mutating func raw(_ data: some Sequence<UInt8>) { for b in data { byte(b) } }

  /// Cut at a character boundary if it is longer than maxBytes (at most 255).
  mutating func text(_ s: String, maxBytes: Int) {
    var t = s
    while t.utf8.count > maxBytes { t.removeLast() }
    byte(UInt8(t.utf8.count))
    raw(t.utf8)
  }

  mutating func position(_ p: SIMD3<Float>) {
    signed(Quantized.position(p.x), Quantized.horizontalBits)
    signed(Quantized.height(p.y), Quantized.verticalBits)
    signed(Quantized.position(p.z), Quantized.horizontalBits)
  }

  /// A unit vector folded onto an octahedron, 0.02 degrees or better.
  mutating func direction(_ d: SIMD3<Float>) {
    let sum = abs(d.x) + abs(d.y) + abs(d.z)
    guard sum.isFinite, sum > 1e-6 else { bits(1 << 13, 14); bits(1 << 13, 14); return }
    var p = SIMD2(d.x, d.y) / sum
    if d.z < 0 { p = SIMD2((1 - abs(p.y)) * (p.x < 0 ? -1 : 1), (1 - abs(p.x)) * (p.y < 0 ? -1 : 1)) }
    scaled(p.x + 1, 8191.5, 14)
    scaled(p.y + 1, 8191.5, 14)
  }
}

private enum Compact { static let widths = [6, 10, 16, 32] }

/// Reads what BitWriter wrote. It never reads past the end and never traps, whatever the bytes are.
struct BitReader {
  private let bytes: [UInt8]
  private var cursor: Int
  private let end: Int

  init(_ bytes: [UInt8]) { self.bytes = bytes; cursor = 0; end = bytes.count * 8 }
  init(_ bytes: ArraySlice<UInt8>) { self.init(Array(bytes)) }

  var remainingBits: Int { end - cursor }

  mutating func bits(_ count: Int) throws(DecodeError) -> UInt32 {
    guard count >= 0, count <= 32, count <= end - cursor else { throw .truncated }
    // 32 bits at any bit offset touch at most five bytes.
    let first = cursor >> 3, last = (cursor + count + 7) >> 3
    var v: UInt64 = 0
    for i in first..<last { v |= UInt64(bytes[i]) << UInt64((i - first) * 8) }
    v >>= UInt64(cursor & 7)
    cursor += count
    return UInt32(truncatingIfNeeded: v & ((1 << UInt64(count)) - 1))
  }

  mutating func flag() throws(DecodeError) -> Bool { try bits(1) != 0 }
  mutating func signed(_ count: Int) throws(DecodeError) -> Int32 {
    let v = Int32(bitPattern: try bits(count)), shift = Int32(32 - count)
    return count == 0 ? 0 : (v << shift) >> shift
  }
  mutating func byte() throws(DecodeError) -> UInt8 { UInt8(try bits(8)) }
  mutating func u16() throws(DecodeError) -> UInt16 { UInt16(try bits(16)) }
  mutating func u32() throws(DecodeError) -> UInt32 { try bits(32) }
  mutating func u64() throws(DecodeError) -> UInt64 { let low = try u32(); return UInt64(low) | UInt64(try u32()) << 32 }

  /// Rejects NaN, infinity and values that no field of the game can have.
  mutating func float() throws(DecodeError) -> Float {
    let v = Float(bitPattern: try u32())
    guard abs(v) < 1e7 else { throw .invalid }
    return v
  }

  mutating func compact() throws(DecodeError) -> UInt32 { try bits(Compact.widths[Int(try bits(2))]) }
  mutating func scaled(_ scale: Float, _ count: Int) throws(DecodeError) -> Float { Float(try bits(count)) / scale }

  mutating func raw(_ count: Int) throws(DecodeError) -> [UInt8] {
    guard count >= 0, count * 8 <= remainingBits else { throw .truncated }
    var r = [UInt8]()
    r.reserveCapacity(count)
    for _ in 0..<count { r.append(try byte()) }
    return r
  }

  /// Untrusted text. Pass names through `PlayerName.clean` before showing them.
  mutating func text(maxBytes: Int) throws(DecodeError) -> String {
    let n = Int(try byte())
    guard n <= maxBytes else { throw .invalid }
    return String(decoding: try raw(n), as: UTF8.self)
  }

  mutating func value<T: RawRepresentable>(_: T.Type, _ count: Int) throws(DecodeError) -> T where T.RawValue: BinaryInteger {
    guard let raw = T.RawValue(exactly: try bits(count)), let v = T(rawValue: raw) else { throw .invalid }
    return v
  }

  mutating func player() throws(DecodeError) -> PlayerID { PlayerID(rawValue: try u16()) }

  mutating func position() throws(DecodeError) -> SIMD3<Float> {
    let x = try signed(Quantized.horizontalBits), y = try signed(Quantized.verticalBits), z = try signed(Quantized.horizontalBits)
    return SIMD3(Float(x), Float(y), Float(z)) / Quantized.perMetre
  }

  mutating func direction() throws(DecodeError) -> SIMD3<Float> {
    let p = SIMD2(try scaled(8191.5, 14) - 1, try scaled(8191.5, 14) - 1)
    var d = SIMD3(p.x, p.y, 1 - abs(p.x) - abs(p.y))
    if d.z < 0 { (d.x, d.y) = ((1 - abs(p.y)) * (p.x < 0 ? -1 : 1), (1 - abs(p.x)) * (p.y < 0 ? -1 : 1)) }
    return simd_normalize(d)
  }
}

/// Rounds to steps of 1 / scale and clamps. NaN becomes the lower bound or 0, so it cannot trap.
@inline(__always)
func quantized(_ v: Float, _ scale: Float, _ range: ClosedRange<Float>) -> Int32 {
  let s = (v * scale).rounded()
  guard !s.isNaN else { return Int32(max(range.lowerBound, 0)) }
  return Int32(min(max(s, range.lowerBound), range.upperBound))
}

/// Fixed-point forms of the quantities that travel often.
enum Quantized {
  static let perMetre: Float = 100
  /// 2.6 km and 1.3 km either way in centimetres.
  static let horizontalBits = 19, verticalBits = 18
  static let velocityBits = 16

  @inline(__always) static func position(_ v: Float) -> Int32 { quantized(v, perMetre, -262_144...262_143) }
  @inline(__always) static func height(_ v: Float) -> Int32 { quantized(v, perMetre, -131_072...131_071) }
  @inline(__always) static func velocity(_ v: Float) -> Int32 { quantized(v, perMetre, -32768...32767) }

  /// A full turn in 65536 steps.
  @inline(__always) static func angle(_ v: Float) -> Int32 { quantized(wrapAngle(v.isFinite ? v : 0), 65536 / (2 * .pi), -32768...32768) & 0xFFFF }
  @inline(__always) static func angle(_ q: Int32) -> Float { Float(Int16(truncatingIfNeeded: q)) * (2 * .pi / 65536) }
}
