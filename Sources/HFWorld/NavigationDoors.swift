import HFCore
import simd

/// Which way a door should not open, because its open leaf would leave no way past it.
extension CampusWorld {
  /// How much of the floor behind a door somebody still gets to when it stands open on that side, 0 to 1.
  /// `side` is 1 for inwards, the direction of the door's yaw, and -1 for outwards.
  public func roomPastLeaf(door k: Int, side: Float) -> Float {
    let d = doors[k], c = collision
    guard d.kind != .sliding else { return 1 }
    // Whoever fits around the end of the leaf gets everywhere.
    var tight = false
    for l in d.leaves(angle: side) {
      let hinge = d.position + right(yaw: d.yaw) * (d.width / 2) * (simd_dot(l.center - d.position, right(yaw: d.yaw)) < 0 ? -1 : 1)
      let out = SIMD3(l.center.x - hinge.x, 0, l.center.z - hinge.z), tip = SIMD3(hinge.x, d.position.y, hinge.z) + out * 2
      for h in [Float(1.05), 1.5] as InlineArray<2, Float> where c.overlapsSphere(center: tip + SIMD3(0, h, 0), radius: 0.68, mask: .withoutDoors) { tight = true }
    }
    guard tight else { return 1 }

    // From the doorway over the floor in steps of 22 cm, once without the leaf and once with it.
    let cell: Float = 0.22, wide = 19, deep = 9, n = forward(yaw: d.yaw) * side, r = right(yaw: d.yaw)
    var height = InlineArray<171, Float>(repeating: .nan), stack = InlineArray<171, Int16>(repeating: 0)
    func flood(_ leaf: Bool) -> Int {
      var seen = InlineArray<171, Bool>(repeating: false), top = 0, count = 0
      func visit(_ x: Int, _ z: Int, _ y: Float) {
        guard x >= 0, x < wide, z >= 0, z < deep, !seen[z * wide + x] else { return }
        let i = z * wide + x
        seen[i] = true
        let q = d.position + r * (Float(x - wide / 2) * cell) + n * (Float(z) * cell + 0.36)
        if height[i].isNaN {
          height[i] = .infinity
          if let g = c.raycast(from: SIMD3(q.x, y + 0.6, q.z), direction: SIMD3(0, -1, 0), maxDistance: 1.2, mask: .withoutDoors), g.normal.y > 0.6,
             !c.overlapsCapsule(feet: g.position, height: 1.7, radius: 0.3, ignoringBelow: 0.45, mask: .withoutDoors) { height[i] = g.position.y }
        }
        guard height[i] < .infinity, abs(height[i] - y) < 0.46 else { return }
        if leaf, c.doorTouches(index: k, angle: side, feet: SIMD3(q.x, height[i], q.z), height: 1.7, radius: 0.3) { return }
        stack[top] = Int16(i)
        top += 1
        count += 1
      }
      for x in -1...1 { visit(wide / 2 + x, 0, d.position.y) }
      while top > 0 {
        top -= 1
        let i = Int(stack[top]), y = height[i]
        visit(i % wide - 1, i / wide, y); visit(i % wide + 1, i / wide, y); visit(i % wide, i / wide - 1, y); visit(i % wide, i / wide + 1, y)
      }
      return count
    }
    let all = flood(false)
    return all == 0 ? 0 : Float(flood(true)) / Float(all)
  }

  /// 1 or -1 when it has to open to that side, 0 when it opens away from whoever comes.
  public func onlySwing(door k: Int) -> Float {
    let a = roomPastLeaf(door: k, side: 1), b = roomPastLeaf(door: k, side: -1)
    return Self.isTight(a, other: b) ? -1 : Self.isTight(b, other: a) ? 1 : 0
  }

  static func isTight(_ room: Float, other: Float) -> Bool { room < 0.7 && other > room + 0.25 }
}

extension NavWorld {
  /// To which side a door opens for somebody who pushes it towards `away`, 1 inwards and -1 outwards: to the other one when its leaf would leave no way past it.
  public func swing(door k: Int, away: Float) -> Float {
    func share(_ side: Float) -> Float {
      let i = k * 2 + (side > 0 ? 1 : 0)
      let known = rooms.withLock { t in
        if t.count != world.doors.count * 2 { t = Array(repeating: -1, count: world.doors.count * 2) }
        return t[i]
      }
      if known >= 0 { return known }
      let r = world.roomPastLeaf(door: k, side: side)
      rooms.withLock { $0[i] = r }
      return r
    }
    let r = share(away)
    return r < 0.7 && CampusWorld.isTight(r, other: share(-away)) ? -away : away
  }
}
