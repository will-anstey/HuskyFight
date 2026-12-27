import HFCore
import simd

extension RandomAccessCollection where Element: Identifiable, Element.ID == UInt32, Index == Int {
  /// Items, containers and projectiles are always in the order of their ids.
  func index(ofID id: UInt32) -> Int? {
    var lo = startIndex, hi = endIndex
    while lo < hi {
      let mid = (lo + hi) / 2
      if self[mid].id < id { lo = mid + 1 } else { hi = mid }
    }
    return lo < endIndex && self[lo].id == id ? lo : nil
  }
}

extension SeededRandom {
  /// Continues a sequence from its `state`.
  init(resuming s: UInt64) { self.init(seed: s &- 0x9E37_79B9_7F4A_7C15) }
}
