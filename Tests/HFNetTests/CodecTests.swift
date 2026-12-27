import Foundation
import HFCore
import Testing
import simd
@testable import HFNet
@testable import HFSim

@Suite struct BitTests {
  @Test func everyWidthSurvives() throws {
    var g = SeededRandom(seed: 1), w = BitWriter(), expected: [(UInt32, Int)] = []
    for _ in 0..<5000 {
      let n = g.int(33), v = UInt32(truncatingIfNeeded: g.next())
      expected.append((n == 32 ? v : v & (1 << UInt32(n) - 1), n))
      w.bits(v, n)
    }
    let size = w.byteCount, bytes = w.finish()
    #expect(bytes.count == size)
    var r = BitReader(bytes)
    for (v, n) in expected { #expect(try r.bits(n) == v) }
    #expect(r.remainingBits < 8)
    #expect(throws: DecodeError.truncated) { try r.bits(8) }
  }

  @Test func rewindForgets() {
    var w = BitWriter()
    w.bits(5, 3)
    let m = w.mark
    for _ in 0..<40 { w.bits(0xFFFF_FFFF, 31) }
    w.rewind(to: m)
    w.bits(9, 5)
    #expect(w.finish() == [5 | 9 << 3])
  }

  @Test func quantities() throws {
    var g = SeededRandom(seed: 2)
    for _ in 0..<2000 {
      let p = SIMD3(g.float(-2600, 2600), g.float(-100, 1300), g.float(-2600, 2600))
      let d = simd_normalize(SIMD3(g.float(-1, 1), g.float(-1, 1), g.float(-1, 1)) + 1e-4)
      var w = BitWriter()
      w.position(p); w.direction(d); w.float(p.x); w.signed(-3, 7); w.compact(UInt32(truncatingIfNeeded: g.next()) >> UInt32(g.int(32)))
      var r = BitReader(w.finish())
      #expect(simd_reduce_max(simd_abs(try r.position() - p)) <= 0.0052)
      #expect(simd_dot(try r.direction(), d) > 0.9999999 - 1e-6)
      #expect(try r.float() == p.x)
      #expect(try r.signed(7) == -3)
      _ = try r.compact()
      let a = g.float(-50, 50)
      #expect(abs(wrapAngle(Quantized.angle(Quantized.angle(a)) - a)) < 0.00006)
    }
  }

  @Test func hostileNumbersDoNotTrap() {
    var w = BitWriter()
    for v in [Float.nan, .infinity, -.infinity, .greatestFiniteMagnitude, -1e30, 1e30] {
      w.position(SIMD3(repeating: v)); w.direction(SIMD3(repeating: v)); w.float(v); w.scaled(v, 100, 12)
      _ = Quantized.angle(v)
      var i = PlayerInput()
      i.move = SIMD2(v, v); i.yaw = v; i.pitch = v; i.viewDelay = v
      let p = PackedInput(i).input(tick: 1)
      #expect(simd_length(p.move) <= 1.0001 && p.yaw.isFinite && abs(p.pitch) <= .pi / 2 + 1e-4 && p.viewDelay >= 0 && p.viewDelay <= PackedInput.maxViewDelay)
    }
    #expect(w.bitCount > 0)
  }
}

@Suite struct NameTests {
  @Test func cleansNames() {
    #expect(PlayerName.clean("Ada") == "Ada")
    #expect(PlayerName.clean("  Ada \n\t Lovelace ") == "Ada Lovelace")
    #expect(PlayerName.clean("\u{1B}[31mred\u{07}") == "[31mred")
    #expect(PlayerName.clean("abc\u{202E}def\u{200B}") == "abcdef")
    #expect(PlayerName.clean("") == "Husky")
    #expect(PlayerName.clean("\u{0000}\u{FEFF}", fallback: "X") == "X")
    #expect(PlayerName.clean("Zoë 雪 🐺") == "Zoë 雪 🐺")
    let zalgo = "a" + String(repeating: "\u{0301}\u{0316}", count: 50)
    #expect(PlayerName.clean(zalgo).unicodeScalars.count <= 3)
    let long = PlayerName.clean(String(repeating: "🐺", count: 500))
    #expect(long.count <= PlayerName.maxCharacters && long.utf8.count <= PlayerName.maxBytes)
  }

  @Test func randomNamesAreHarmless() {
    var g = SeededRandom(seed: 3)
    for _ in 0..<5000 {
      let raw = String(decoding: (0..<g.int(80)).map { _ in UInt8(truncatingIfNeeded: g.next()) }, as: UTF8.self)
      let n = PlayerName.clean(raw)
      #expect(!n.isEmpty && n.count <= PlayerName.maxCharacters && n.utf8.count <= PlayerName.maxBytes)
      #expect(!n.unicodeScalars.contains { $0.properties.generalCategory == .control || $0.properties.generalCategory == .format })
      #expect(PlayerName.clean(n) == n, "cleaning twice changes nothing")
    }
  }

  @Test func namesBecomeUnique() {
    #expect(PlayerName.unique("Ada", among: ["Bob"]) == "Ada")
    #expect(PlayerName.unique("Ada", among: ["Ada", "Ada 2"]) == "Ada 3")
    #expect(PlayerName.unique(String(repeating: "x", count: 20), among: [String(repeating: "x", count: 20)]).count == 20)
    #expect(PlayerName.identifier("../../etc/passwd", fallback: "husky") == "husky")
    #expect(PlayerName.identifier("goldenHour", fallback: "-") == "goldenHour")
  }
}
