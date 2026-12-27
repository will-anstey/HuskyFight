import Foundation
import HFSim

/// How one 32-bit word of a replicated row travels.
struct Field: Sendable {
  enum Check: Sendable { case none, atMost(Int32), item, stack, number }

  /// Width of the full value.
  let bits: Int
  /// Widths of a signed difference to the expected value. The first one that fits is used, else the full value.
  var near = 0
  var wide = 0
  var signed = false
  /// Angles wrap around at `bits`, so their differences do too.
  var wraps = false
  /// Word with the velocity of this one, in units per second.
  var rate: Int?
  var check = Check.none

  /// Exact floating-point value.
  static let float = Field(bits: 32, check: .number)
  static func flags(_ bits: Int) -> Field { Field(bits: bits) }
  static func choice(_ bits: Int, max: UInt8) -> Field { Field(bits: bits, check: .atMost(Int32(max))) }
  static func amount(_ bits: Int, near: Int) -> Field { Field(bits: bits, near: near) }

  private static let items: UInt64 = ItemKind.allCases.reduce(0) { $0 | 1 << UInt64($1.rawValue) }

  /// Whether a decoded value can be shown to the rest of the game.
  func accepts(_ v: Int32) -> Bool {
    if bits < 32 && !wraps {
      if signed { guard v >= -(1 << Int32(bits - 1)), v < 1 << Int32(bits - 1) else { return false } } else { guard v >= 0, v < 1 << Int32(bits) else { return false } }
    }
    switch check {
    case .none: return true
    case .atMost(let m): return v >= 0 && v <= m
    case .item: return v >= 0 && v < 64 && Field.items >> UInt64(v) & 1 == 1
    case .stack: return v >= 0 && v >> 6 <= Int32(Rarity.legend.rawValue) && Field.items >> UInt64(v & 63) & 1 == 1
    case .number: return abs(Float(bitPattern: UInt32(bitPattern: v))) < 1e7
    }
  }
}

/// The words of one kind of entity. Word 0 holds the tick at which the row was sampled and does not travel.
final class Schema: Sendable {
  let fields: [Field]
  /// Words that usually change together. An unchanged group costs one bit.
  let groups: [Range<Int>]
  /// Words of the position, if the entity has one.
  let position: Int?
  let rowsPerPage: Int
  let maxRows: Int
  var stride: Int { fields.count }

  init(groups: [[Field]], position: Int?, rowsPerPage: Int, maxRows: Int) {
    var all = [Field(bits: 0)], ranges: [Range<Int>] = []
    for g in groups { ranges.append(all.count..<all.count + g.count); all += g }
    fields = all
    self.groups = ranges
    self.position = position
    self.rowsPerPage = rowsPerPage
    self.maxRows = maxRows
  }

  /// What the receiver assumes when it hears nothing about a word: the old value, moved on at its old speed.
  @inline(__always)
  private func expected(_ i: Int, _ base: UnsafePointer<Int32>, _ ticks: Int32) -> Int32 {
    guard let r = fields[i].rate else { return base[i] }
    return base[i] &+ base[r] &* ticks / 60
  }

  private func ticks(_ tick: UInt32, _ base: UnsafePointer<Int32>) -> Int32 {
    let d = Int32(bitPattern: tick &- UInt32(bitPattern: base[0]))
    return min(max(d, 0), 240)
  }

  func isExpected(_ row: UnsafePointer<Int32>, from base: UnsafePointer<Int32>, tick: UInt32) -> Bool {
    let t = ticks(tick, base)
    for i in 1..<stride where row[i] != expected(i, base, t) { return false }
    return true
  }

  func encode(_ row: UnsafePointer<Int32>, from base: UnsafePointer<Int32>, tick: UInt32, to w: inout BitWriter) {
    let t = ticks(tick, base)
    for g in groups {
      guard g.contains(where: { row[$0] != expected($0, base, t) }) else { w.flag(false); continue }
      w.flag(true)
      for i in g {
        let f = fields[i], e = expected(i, base, t)
        guard row[i] != e else { w.flag(false); continue }
        w.flag(true)
        var d = row[i] &- e
        if f.wraps { d = (d << Int32(32 - f.bits)) >> Int32(32 - f.bits) }
        if f.near > 0 {
          let fits = d >= -(1 << Int32(f.near - 1)) && d < 1 << Int32(f.near - 1)
          w.flag(!fits)
          if fits { w.signed(d, f.near); continue }
        }
        if f.wide > 0 {
          let fits = d >= -(1 << Int32(f.wide - 1)) && d < 1 << Int32(f.wide - 1)
          w.flag(!fits)
          if fits { w.signed(d, f.wide); continue }
        }
        w.bits(UInt32(bitPattern: row[i]), f.bits)
      }
    }
  }

  /// The row that a receiver assumes at `tick` when nothing about it changed.
  func advance(_ base: UnsafePointer<Int32>, to tick: UInt32, into row: UnsafeMutablePointer<Int32>) throws(DecodeError) {
    let t = ticks(tick, base)
    for i in 1..<stride {
      row[i] = expected(i, base, t)
      if !fields[i].accepts(row[i]) { throw .invalid }
    }
    row[0] = Int32(bitPattern: tick)
  }

  /// `row` may be the same memory as `base`.
  func decode(_ r: inout BitReader, from base: UnsafePointer<Int32>, tick: UInt32, into row: UnsafeMutablePointer<Int32>) throws(DecodeError) {
    let t = ticks(tick, base)
    // Expected values depend on velocities in the old row, so they are all needed before the first word is replaced.
    var words = [Int32](repeating: 0, count: stride)
    for i in 1..<stride { words[i] = expected(i, base, t) }
    for g in groups where try r.flag() {
      for i in g where try r.flag() {
        let f = fields[i]
        if f.near > 0, try !r.flag() { words[i] = words[i] &+ (try r.signed(f.near)) } else if f.wide > 0, try !r.flag() { words[i] = words[i] &+ (try r.signed(f.wide)) } else {
          words[i] = f.signed ? try r.signed(f.bits) : Int32(bitPattern: try r.bits(f.bits))
        }
        if f.wraps { words[i] &= Int32((1 << UInt32(f.bits)) - 1) }
      }
    }
    for i in 1..<stride where !fields[i].accepts(words[i]) { throw .invalid }
    words[0] = Int32(bitPattern: tick)
    for i in 0..<stride { row[i] = words[i] }
  }

  /// A row of zeros, the base of everything that the receiver has not heard of yet.
  nonisolated(unsafe) static let zeros: UnsafePointer<Int32> = {
    let p = UnsafeMutablePointer<Int32>.allocate(capacity: 256)
    p.initialize(repeating: 0, count: 256)
    return UnsafePointer(p)
  }()
}

/// Rows of one schema, found by id. The rows live in pages that are shared copy-on-write, because a host keeps
/// dozens of nearly equal world states for every client, and comparing two of them must not touch what they share.
struct EntityTable: Sendable {
  struct Page: Sendable, Equatable {
    let index: UInt32
    /// Bit i is set when row i exists. Missing rows are all zeros.
    var present: UInt64 = 0
    var words: [Int32]
  }

  let schema: Schema
  /// Ascending by index, without empty pages.
  private(set) var pages: [Page] = []

  init(_ schema: Schema) { self.schema = schema }

  var count: Int { pages.reduce(0) { $0 + $1.present.nonzeroBitCount } }

  private func find(_ index: UInt32) -> (at: Int, found: Bool) {
    var lo = 0, hi = pages.count
    while lo < hi { let m = (lo + hi) / 2; if pages[m].index < index { lo = m + 1 } else { hi = m } }
    return (lo, lo < pages.count && pages[lo].index == index)
  }

  private func locate(_ id: UInt32) -> (page: UInt32, row: Int) {
    let n = UInt32(schema.rowsPerPage)
    return (id / n, Int(id % n))
  }

  func contains(_ id: UInt32) -> Bool {
    let l = locate(id), p = find(l.page)
    return p.found && pages[p.at].present >> UInt64(l.row) & 1 == 1
  }

  /// Calls `body` with the row, or with nil if there is none.
  func with<R, E: Error>(_ id: UInt32, _ body: (UnsafePointer<Int32>?) throws(E) -> R) throws(E) -> R {
    let l = locate(id), p = find(l.page)
    guard p.found, pages[p.at].present >> UInt64(l.row) & 1 == 1 else { return try body(nil) }
    return try pages[p.at].words.withUnsafeBufferPointer { b throws(E) in try body(b.baseAddress! + l.row * schema.stride) }
  }

  func with<R, E: Error>(orZeros id: UInt32, _ body: (UnsafePointer<Int32>) throws(E) -> R) throws(E) -> R {
    try with(id) { row throws(E) in try body(row ?? Schema.zeros) }
  }

  /// Creates the row if needed and stores `row` in it. Does nothing, and keeps pages shared, when it is stored already.
  mutating func set(_ id: UInt32, _ row: UnsafePointer<Int32>) {
    let l = locate(id), p = find(l.page), stride = schema.stride
    if !p.found { pages.insert(Page(index: l.page, words: [Int32](repeating: 0, count: schema.rowsPerPage * stride)), at: p.at) }
    let bit: UInt64 = 1 << UInt64(l.row)
    if pages[p.at].present & bit != 0 {
      let same = pages[p.at].words.withUnsafeBufferPointer { memcmp($0.baseAddress! + l.row * stride, row, stride * 4) == 0 }
      if same { return }
    }
    pages[p.at].present |= bit
    pages[p.at].words.withUnsafeMutableBufferPointer { ($0.baseAddress! + l.row * stride).update(from: row, count: stride) }
  }

  mutating func remove(_ id: UInt32) {
    let l = locate(id), p = find(l.page), bit: UInt64 = 1 << UInt64(l.row)
    guard p.found, pages[p.at].present & bit != 0 else { return }
    pages[p.at].present &= ~bit
    if pages[p.at].present == 0 { pages.remove(at: p.at); return }
    pages[p.at].words.withUnsafeMutableBufferPointer { ($0.baseAddress! + l.row * schema.stride).update(repeating: 0, count: schema.stride) }
  }

  func forEach(_ body: (UInt32, UnsafePointer<Int32>) -> Void) {
    let n = UInt32(schema.rowsPerPage)
    for p in pages {
      p.words.withUnsafeBufferPointer { b in
        var m = p.present
        while m != 0 {
          let i = m.trailingZeroBitCount
          m &= m - 1
          body(p.index * n + UInt32(i), b.baseAddress! + i * schema.stride)
        }
      }
    }
  }

  private static func shares(_ a: Page, _ b: Page) -> Bool {
    a.present == b.present && a.words.withUnsafeBufferPointer { x in b.words.withUnsafeBufferPointer { x.baseAddress == $0.baseAddress } }
  }

  /// Reports every id whose row differs, with nil for rows that are gone. Rows are compared without their tick.
  static func differences(from old: EntityTable, to new: EntityTable, _ body: (UInt32, UnsafePointer<Int32>?) -> Void) {
    let n = UInt32(new.schema.rowsPerPage), stride = new.schema.stride
    var i = 0, j = 0
    while i < old.pages.count || j < new.pages.count {
      let a = i < old.pages.count ? old.pages[i].index : .max, b = j < new.pages.count ? new.pages[j].index : .max
      if a < b {
        var m = old.pages[i].present
        while m != 0 { body(a * n + UInt32(m.trailingZeroBitCount), nil); m &= m - 1 }
        i += 1
        continue
      }
      new.pages[j].words.withUnsafeBufferPointer { w in
        let words = w.baseAddress!
        if b < a {
          var m = new.pages[j].present
          while m != 0 { let k = m.trailingZeroBitCount; m &= m - 1; body(b * n + UInt32(k), words + k * stride) }
        } else if !shares(old.pages[i], new.pages[j]) {
          let before = old.pages[i], after = new.pages[j]
          before.words.withUnsafeBufferPointer { o in
            var m = before.present | after.present
            while m != 0 {
              let k = m.trailingZeroBitCount, bit: UInt64 = 1 << UInt64(k)
              m &= m - 1
              if after.present & bit == 0 { body(b * n + UInt32(k), nil); continue }
              let row = words + k * stride
              if before.present & bit == 0 || memcmp(row + 1, o.baseAddress! + k * stride + 1, (stride - 1) * 4) != 0 { body(b * n + UInt32(k), row) }
            }
          }
        }
      }
      if a == b { i += 1 }
      j += 1
    }
  }

  /// Takes over the pages of `other` wherever they are equal, so that later comparisons and copies are free.
  mutating func share(with other: EntityTable) {
    var j = 0
    for i in pages.indices {
      while j < other.pages.count, other.pages[j].index < pages[i].index { j += 1 }
      guard j < other.pages.count else { return }
      if other.pages[j].index == pages[i].index, !EntityTable.shares(pages[i], other.pages[j]), pages[i] == other.pages[j] { pages[i] = other.pages[j] }
    }
  }
}
