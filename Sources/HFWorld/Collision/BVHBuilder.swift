import Foundation
import HFCore
import simd

/// Builds the four-wide tree with binned surface area splits. Leaves hold one packet of a single kind.
final class BVHBuilder: @unchecked Sendable {
  /// panes holds four numbers for every packet of triangles.
  struct Output { var nodes: [BVHNode] = []; var triangles: [TrianglePacket] = []; var panes: [UInt32] = []; var boxes: [BoxPacket] = [] }

  private struct Item { var lo, hi: SIMD3<Float> }
  private struct Range { var start, end: Int; var lo, hi: SIMD3<Float>; var leaf: UInt32 }
  private struct Job { var range: Range; var node, lane: Int }

  private let source: CollisionBuilder
  private let items: UnsafeMutablePointer<Item>
  private let order: UnsafeMutablePointer<UInt32>
  private let count: Int
  private let firstBox: UInt32
  private let firstDoor: UInt32

  /// moving: the space that each packet of moving boxes can reach.
  init(_ b: CollisionBuilder, moving doorBounds: [AABB]) {
    source = b
    count = b.triangles.count + b.boxes.count + doorBounds.count
    firstBox = UInt32(b.triangles.count)
    firstDoor = firstBox + UInt32(b.boxes.count)
    items = .allocate(capacity: max(count, 1))
    order = .allocate(capacity: max(count, 1))
    for i in 0..<count { order[i] = UInt32(i) }
    for (i, t) in b.triangles.enumerated() { items[i] = Item(lo: simd_min(t.a, simd_min(t.b, t.c)), hi: simd_max(t.a, simd_max(t.b, t.c))) }
    for (i, x) in b.boxes.enumerated() {
      let e = SIMD3(abs(x.cs) * x.half.x + abs(x.sn) * x.half.z, x.half.y, abs(x.sn) * x.half.x + abs(x.cs) * x.half.z)
      items[Int(firstBox) + i] = Item(lo: x.center - e, hi: x.center + e)
    }
    for (i, x) in doorBounds.enumerated() { items[Int(firstDoor) + i] = Item(lo: x.min, hi: x.max) }
  }

  deinit { items.deallocate(); order.deallocate() }

  private func kind(_ i: UInt32) -> UInt32 { i < firstBox ? ChildKind.triangles : i < firstDoor ? ChildKind.boxes : ChildKind.door }

  func build() -> Output {
    guard count > 0 else { return Output(nodes: [.empty]) }
    // The top of the tree is split on this thread; the subtrees below are independent jobs.
    var top = Output(), jobs: [Job] = []
    let root = range(0, count)
    if root.leaf != 0 {
      top.nodes.append(.empty)
      let c = emit(root, into: &top)
      top.nodes[0].set(0, lo: root.lo, hi: root.hi, child: c)
      return top
    }
    _ = split(root, into: &top, jobSize: count > 20_000 ? max(count / 64, 512) : 0, jobs: &jobs)
    guard !jobs.isEmpty else { return top }

    let results = UnsafeMutableBufferPointer<Output>.allocate(capacity: jobs.count)
    results.initialize(repeating: Output())
    defer { results.deinitialize(); results.deallocate() }
    nonisolated(unsafe) let slots = results
    let work = jobs
    DispatchQueue.concurrentPerform(iterations: work.count) { i in
      var o = Output(), none: [Job] = []
      _ = split(work[i].range, into: &o, jobSize: 0, jobs: &none)
      slots[i] = o
    }
    for (i, j) in jobs.enumerated() {
      let n = UInt32(top.nodes.count), t = UInt32(top.triangles.count), b = UInt32(top.boxes.count)
      top.nodes[j.node].child[j.lane] = n
      for var node in results[i].nodes {
        for k in 0..<4 where node.minX[k] < 1e29 {
          let kind = node.child[k] >> 30
          if kind == ChildKind.inner { node.child[k] += n } else if kind == ChildKind.triangles { node.child[k] += t } else if kind == ChildKind.boxes { node.child[k] += b }
        }
        top.nodes.append(node)
      }
      top.triangles += results[i].triangles
      top.panes += results[i].panes
      top.boxes += results[i].boxes
    }
    return top
  }

  private func range(_ s: Int, _ e: Int) -> Range {
    var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
    for i in s..<e { let x = items[Int(order[i])]; lo = simd_min(lo, x.lo); hi = simd_max(hi, x.hi) }
    var leaf: UInt32 = 0
    if e - s <= 4 {
      leaf = kind(order[s])
      for i in s..<e where kind(order[i]) != leaf { leaf = 0; break }
      if leaf == ChildKind.door, e - s > 1 { leaf = 0 }
    }
    return Range(start: s, end: e, lo: lo, hi: hi, leaf: leaf)
  }

  private func area(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> Float { let d = hi - lo; return d.x * d.y + d.y * d.z + d.z * d.x }

  /// Turns a range that is no leaf into a node with up to four children. Returns the node's index.
  private func split(_ r: Range, into out: inout Output, jobSize: Int, jobs: inout [Job]) -> UInt32 {
    let index = out.nodes.count
    out.nodes.append(.empty)
    var parts = [r]
    while parts.count < 4 {
      var pick = -1, best: Float = -1
      for (i, p) in parts.enumerated() where p.leaf == 0 { let a = area(p.lo, p.hi); if a > best { best = a; pick = i } }
      if pick < 0 { break }
      let p = parts[pick], m = partition(p)
      parts[pick] = range(p.start, m)
      parts.append(range(m, p.end))
    }
    var node = BVHNode.empty
    for (i, p) in parts.enumerated() {
      let c: UInt32
      if p.leaf != 0 {
        c = emit(p, into: &out)
      } else if p.end - p.start <= jobSize {
        jobs.append(Job(range: p, node: index, lane: i))
        c = 0
      } else {
        c = split(p, into: &out, jobSize: jobSize, jobs: &jobs)
      }
      node.set(i, lo: p.lo, hi: p.hi, child: c)
    }
    out.nodes[index] = node
    return UInt32(index)
  }

  private func emit(_ r: Range, into out: inout Output) -> UInt32 {
    switch r.leaf {
    case ChildKind.triangles:
      var p = TrianglePacket.empty
      var numbers = SIMD4<UInt32>.zero
      for (lane, i) in (r.start..<r.end).enumerated() { let t = source.triangles[Int(order[i])]; p.set(lane, t); numbers[lane] = t.pane }
      out.triangles.append(p)
      for lane in 0..<4 { out.panes.append(numbers[lane]) }
      return ChildKind.triangles << 30 | UInt32(out.triangles.count - 1)
    case ChildKind.boxes:
      var p = BoxPacket.empty
      for (lane, i) in (r.start..<r.end).enumerated() { p.set(lane, source.boxes[Int(order[i] - firstBox)]) }
      out.boxes.append(p)
      return ChildKind.boxes << 30 | UInt32(out.boxes.count - 1)
    default:
      return ChildKind.door << 30 | (order[r.start] - firstDoor)
    }
  }

  /// Reorders the range and returns where its second half starts.
  private func partition(_ r: Range) -> Int {
    let n = r.end - r.start
    if n <= 4 {
      // Small but mixed: separate the kinds.
      let k = kind(order[r.start])
      let m = reorder(r) { kind($0) == k }
      return m > r.start && m < r.end ? m : r.start + n / 2
    }
    var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
    for i in r.start..<r.end { let x = items[Int(order[i])], c = x.lo + x.hi; lo = simd_min(lo, c); hi = simd_max(hi, c) }
    let extent = hi - lo
    let bins = 16
    var bestCost = Float.infinity, bestAxis = -1, bestBin = 0
    withUnsafeTemporaryAllocation(of: Item.self, capacity: bins * 3) { box in
      withUnsafeTemporaryAllocation(of: Int32.self, capacity: bins * 3) { number in
        for i in 0..<bins * 3 { box[i] = Item(lo: SIMD3(repeating: .infinity), hi: SIMD3(repeating: -.infinity)); number[i] = 0 }
        let scale = SIMD3<Float>(repeating: Float(bins) * 0.9999) / simd_max(extent, SIMD3(repeating: 1e-9))
        for i in r.start..<r.end {
          let x = items[Int(order[i])], b = (x.lo + x.hi - lo) * scale
          for a in 0..<3 {
            let k = a * bins + min(max(Int(b[a]), 0), bins - 1)
            box[k].lo = simd_min(box[k].lo, x.lo)
            box[k].hi = simd_max(box[k].hi, x.hi)
            number[k] += 1
          }
        }
        var right = [Float](repeating: 0, count: bins)
        for a in 0..<3 where extent[a] > 1e-5 {
          var b = Item(lo: SIMD3(repeating: .infinity), hi: SIMD3(repeating: -.infinity)), c: Int32 = 0
          for k in stride(from: bins - 1, to: 0, by: -1) {
            let x = box[a * bins + k]
            b.lo = simd_min(b.lo, x.lo)
            b.hi = simd_max(b.hi, x.hi)
            c += number[a * bins + k]
            right[k] = c == 0 ? .infinity : area(b.lo, b.hi) * Float((c + 3) / 4)
          }
          b = Item(lo: SIMD3(repeating: .infinity), hi: SIMD3(repeating: -.infinity))
          c = 0
          for k in 0..<bins - 1 {
            let x = box[a * bins + k]
            b.lo = simd_min(b.lo, x.lo)
            b.hi = simd_max(b.hi, x.hi)
            c += number[a * bins + k]
            guard c > 0 else { continue }
            let cost = area(b.lo, b.hi) * Float((c + 3) / 4) + right[k + 1]
            if cost < bestCost { bestCost = cost; bestAxis = a; bestBin = k }
          }
        }
      }
    }
    guard bestAxis >= 0 else { return r.start + n / 2 }
    let a = bestAxis, s = Float(bins) * 0.9999 / max(extent[a], 1e-9)
    let m = reorder(r) { let x = items[Int($0)]; return min(max(Int((x.lo[a] + x.hi[a] - lo[a]) * s), 0), bins - 1) <= bestBin }
    return m > r.start && m < r.end ? m : r.start + n / 2
  }

  private func reorder(_ r: Range, _ left: (UInt32) -> Bool) -> Int {
    var i = r.start, j = r.end
    while true {
      while i < j, left(order[i]) { i += 1 }
      while i < j, !left(order[j - 1]) { j -= 1 }
      if i >= j { return i }
      swap(&order[i], &order[j - 1])
    }
  }
}
