import Foundation
import HFSim

/// A copy of a list as it was when somebody last looked, for finding what has changed since. With many thousand things that hardly
/// ever change, comparing their bytes costs a small part of what it costs to write them all out again.
struct Shadow<T: Identifiable & Sendable>: Sendable where T.ID == UInt32 {
  private var old: [T] = []

  /// Reports everything that is new or different, and the ids of what is gone. Works only while both lists are sorted by id:
  /// otherwise it returns false, and what it has reported means nothing.
  mutating func update(_ new: [T], changed: (T) -> Void, gone: (UInt32) -> Void) -> Bool {
    precondition(_isPOD(T.self), "only plain values can be compared by their bytes")
    let size = MemoryLayout<T>.stride, block = 32
    var isSorted = true, hasMoved = false
    new.withUnsafeBufferPointer { n in
      old.withUnsafeMutableBufferPointer { o in
        var i = 0, j = 0
        while i < n.count || j < o.count {
          while i + block <= n.count, j + block <= o.count, memcmp(n.baseAddress! + i, o.baseAddress! + j, block * size) == 0 { i += block; j += block }
          if i > 0, i < n.count, n[i].id <= n[i - 1].id { isSorted = false; return }
          if j < o.count, i == n.count || o[j].id < n[i].id {
            gone(o[j].id)
            j += 1
            hasMoved = true
          } else if i < n.count, j == o.count || n[i].id < o[j].id {
            changed(n[i])
            i += 1
            hasMoved = true
          } else if i < n.count {
            if memcmp(n.baseAddress! + i, o.baseAddress! + j, size) != 0 {
              changed(n[i])
              memcpy(o.baseAddress! + j, n.baseAddress! + i, size)
            }
            i += 1
            j += 1
          }
        }
      }
    }
    if hasMoved || !isSorted {
      old.removeAll(keepingCapacity: true)
      if isSorted { old.append(contentsOf: new) }
    }
    return isSorted
  }
}

/// Everything of which there are thousands.
struct Shadows: Sendable {
  var items = Shadow<WorldItem>(), containers = Shadow<ContainerState>(), doors = Shadow<DoorState>()
}
