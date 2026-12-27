import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

/// A random soup of boxes and triangles, with a slow reference implementation next to the tree.
private struct Soup {
  let builder: CollisionBuilder
  let world: CollisionWorld

  init(seed: UInt64, count: Int, size: Float = 60) {
    var g = SeededRandom(seed: seed), b = CollisionBuilder()
    func p() -> SIMD3<Float> { SIMD3(g.float(-size, size), g.float(-size / 3, size / 3), g.float(-size, size)) }
    for i in 0..<count {
      let s = SurfaceTag(rawValue: UInt8(g.int(8)))!
      if i % 2 == 0 {
        b.addBox(center: p(), half: SIMD3(g.float(0.05, 3), g.float(0.05, 3), g.float(0.05, 3)), yaw: g.float(-3, 3), surface: s)
      } else {
        let a = p()
        b.addTriangle(a, a + SIMD3(g.float(-4, 4), g.float(-4, 4), g.float(-4, 4)), a + SIMD3(g.float(-4, 4), g.float(-4, 4), g.float(-4, 4)), surface: s)
      }
    }
    builder = b
    world = b.build()
  }

  func slowRay(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ limit: Float) -> Float? {
    var best = limit, hit = false
    for b in builder.boxes {
      let r = o - b.center
      let l = SIMD3(r.x * b.cs + r.z * b.sn, r.y, r.z * b.cs - r.x * b.sn), v = SIMD3(d.x * b.cs + d.z * b.sn, d.y, d.z * b.cs - d.x * b.sn)
      let t0 = (-b.half - l) / v, t1 = (b.half - l) / v
      let near = simd_reduce_max(simd_min(t0, t1)), far = simd_reduce_min(simd_max(t0, t1))
      if near <= far, near >= 0, near < best { best = near; hit = true }
    }
    for t in builder.triangles {
      let u = t.b - t.a, v = t.c - t.a, p = simd_cross(d, v), k = 1 / simd_dot(u, p), s = o - t.a
      let a = simd_dot(s, p) * k, q = simd_cross(s, u), b = simd_dot(d, q) * k, x = simd_dot(v, q) * k
      if a >= 0, b >= 0, a + b <= 1, x >= 0, x < best { best = x; hit = true }
    }
    return hit ? best : nil
  }

  func distance(_ p: SIMD3<Float>) -> Float {
    var best = Float.infinity
    for b in builder.boxes {
      let r = p - b.center
      let l = SIMD3(r.x * b.cs + r.z * b.sn, r.y, r.z * b.cs - r.x * b.sn)
      best = min(best, simd_length(simd_max(simd_abs(l) - b.half, .zero)))
    }
    for t in builder.triangles { best = min(best, simd_distance(p, Closest.pointOnTriangle(p, t.a, t.b, t.c))) }
    return best
  }
}

private func randomDirection(_ g: inout SeededRandom) -> SIMD3<Float> {
  while true {
    let v = SIMD3(g.float(-1, 1), g.float(-1, 1), g.float(-1, 1)), l = simd_length(v)
    if l > 0.05, l < 1 { return v / l }
  }
}

@Suite struct RayTests {
  @Test(arguments: [(1, 1), (2, 7), (3, 300), (4, 4000)] as [(UInt64, Int)])
  func matchesBruteForce(seed: UInt64, count: Int) {
    let s = Soup(seed: seed, count: count)
    var g = SeededRandom(seed: seed &* 77), hits = 0
    for _ in 0..<(count > 1000 ? 1500 : 4000) {
      let o = SIMD3(g.float(-80, 80), g.float(-30, 30), g.float(-80, 80)), d = randomDirection(&g), limit = g.float(5, 200)
      let a = s.world.raycast(from: o, direction: d, maxDistance: limit), b = s.slowRay(o, d, limit)
      if let a, let b { hits += 1; #expect(abs(a.distance - b) < 2e-3); #expect(simd_dot(a.normal, d) <= 1e-4); #expect(abs(simd_length(a.normal) - 1) < 1e-3) } else {
        #expect((a == nil) == (b == nil), "ray from \(o) along \(d): tree \(String(describing: a?.distance)), brute force \(String(describing: b))")
      }
      let clear = s.world.lineOfSight(from: o, to: o + d * limit, mask: .all)
      if let b, b < limit - 0.02 { #expect(!clear) } else if b == nil { #expect(clear) }
    }
    if count >= 300 { #expect(hits > 100) }
  }

  @Test func axisAlignedRaysAndFlatShapes() {
    var b = CollisionBuilder()
    b.addBox(center: SIMD3(0, 0, 0), half: SIMD3(1, 1, 1), surface: .wood)
    b.addQuad(SIMD3(-9, -2, -9), SIMD3(9, -2, -9), SIMD3(9, -2, 9), SIMD3(-9, -2, 9), surface: .grass)
    let w = b.build()
    for (d, n) in [(SIMD3<Float>(1, 0, 0), SIMD3<Float>(-1, 0, 0)), (SIMD3(0, 0, -1), SIMD3(0, 0, 1)), (SIMD3(0, -1, 0), SIMD3(0, 1, 0))] {
      let h = w.raycast(from: -d * 5, direction: d, maxDistance: 100)!
      #expect(abs(h.distance - 4) < 1e-4)
      #expect(simd_distance(h.normal, n) < 1e-4)
      #expect(h.surface == .wood)
    }
    #expect(w.groundHeight(at: SIMD3(4, 0, 4)) == -2)
    #expect(w.raycast(from: SIMD3(4, 0, 4), direction: SIMD3(0, -1, 0))?.surface == .grass)
    #expect(w.groundHeight(at: SIMD3(40, 0, 4)) == nil)
    // Along the diagonal that both triangles of the quad share.
    for i in -8...8 { #expect(w.raycast(from: SIMD3(Float(i), 5, Float(i)), direction: SIMD3(0, -1, 0)) != nil) }
    #expect(w.raycast(from: SIMD3(0, 5, 0), direction: .zero) == nil)
    #expect(w.raycast(from: SIMD3(.nan, 5, 0), direction: SIMD3(0, -1, 0)) == nil)
  }

  @Test func masksAndEmptyWorld() {
    var b = CollisionBuilder()
    b.addBox(center: SIMD3(0, 1, 0), half: SIMD3(2, 1, 0.02), surface: .glass)
    b.addBox(center: SIMD3(0, 1, -3), half: SIMD3(2, 1, 0.1), surface: .brick)
    let w = b.build()
    let o = SIMD3<Float>(0, 1, 5), d = SIMD3<Float>(0, 0, -1)
    #expect(w.raycast(from: o, direction: d)?.surface == .glass)
    #expect(w.raycast(from: o, direction: d, mask: .sight)?.surface == .brick)
    #expect(w.lineOfSight(from: o, to: SIMD3(0, 1, -2)))
    #expect(!w.lineOfSight(from: o, to: SIMD3(0, 1, -2), mask: .all))
    #expect(!w.lineOfSight(from: o, to: SIMD3(0, 1, -4)))
    let empty = CollisionBuilder().build()
    #expect(empty.raycast(from: o, direction: d) == nil)
    #expect(empty.sphereCast(from: o, direction: d, radius: 1, maxDistance: 10) == nil)
    #expect(!empty.overlapsCapsule(feet: .zero, height: 1.8, radius: 0.3))
    let r = empty.moveCapsule(CapsuleMove(position: .zero, velocity: SIMD3(1, 0, 0), displacement: SIMD3(0.1, 0, 0), grounded: true))
    #expect(!r.grounded && abs(r.position.x - 0.1) < 1e-5)
  }

  @Test func tiltedAndPermutedBoxesKeepTheirShape() {
    var g = SeededRandom(seed: 5)
    for k in 0..<40 {
      let half = SIMD3(g.float(0.2, 2), g.float(0.2, 2), g.float(0.2, 2))
      // Quarter turns about x and z have to end up as upright boxes, anything else as triangles.
      let q = k < 20 ? simd_quatf(angle: Float(g.int(4)) * .pi / 2, axis: SIMD3(1, 0, 0)) * simd_quatf(angle: Float(g.int(4)) * .pi / 2, axis: SIMD3(0, 0, 1))
        : simd_quatf(angle: g.float(0.1, 3), axis: randomDirection(&g))
      let turn = simd_quatf(angle: g.float(-3, 3), axis: worldUp) * q
      var b = CollisionBuilder()
      b.addBox(center: SIMD3(1, 2, 3), half: half, rotation: turn, surface: .wood)
      if k < 20 { #expect(b.boxCount == 1 && b.triangleCount == 0) }
      let w = b.build()
      for _ in 0..<60 {
        let d = randomDirection(&g), target = SIMD3(1, 2, 3) + turn.act(half * SIMD3(g.float(-0.9, 0.9), g.float(-0.9, 0.9), g.float(-0.9, 0.9)))
        let h = try! #require(w.raycast(from: target - d * 20, direction: d, maxDistance: 40))
        let local = simd_abs(turn.inverse.act(h.position - SIMD3(1, 2, 3))) - half
        #expect(abs(simd_reduce_max(local)) < 2e-3)
      }
    }
  }
}

@Suite struct ShapeTests {
  @Test func sphereCastStopsAtFirstTouch() {
    let s = Soup(seed: 11, count: 500, size: 40)
    var g = SeededRandom(seed: 12), hits = 0
    for _ in 0..<1200 {
      let o = SIMD3(g.float(-50, 50), g.float(-20, 20), g.float(-50, 50)), d = randomDirection(&g), r = g.float(0.05, 0.6)
      let start = s.distance(o)
      if start < r + 0.01 { continue }
      let h = s.world.sphereCast(from: o, direction: d, radius: r, maxDistance: 30)
      let end = h?.distance ?? 30
      // Nothing is touched on the way, and something is at the end.
      var t: Float = 0
      while t < end - 0.02 { let c = s.distance(o + d * t); #expect(c > r - 2e-3); t += max(c - r, 0.01) }
      if let h { hits += 1; #expect(abs(s.distance(h.position) - r) < 0.012) }
    }
    #expect(hits > 200)
  }

  @Test func overlaps() {
    let s = Soup(seed: 21, count: 400, size: 30)
    var g = SeededRandom(seed: 22)
    for _ in 0..<3000 {
      let c = SIMD3(g.float(-35, 35), g.float(-12, 12), g.float(-35, 35)), r = g.float(0.1, 1.5), d = s.distance(c)
      if abs(d - r) > 1e-3 { #expect(s.world.overlapsSphere(center: c, radius: r) == (d < r)) }
      // A capsule touches exactly when one of many spheres along its core does.
      let h = g.float(1, 2.5), rc: Float = 0.3
      var near = Float.infinity
      for i in 0...60 { near = min(near, s.distance(c + SIMD3(0, rc + (h - 2 * rc) * Float(i) / 60, 0))) }
      if abs(near - rc) > 0.02 { #expect(s.world.overlapsCapsule(feet: c, height: h, radius: rc, ignoringBelow: 0) == (near < rc)) }
    }
  }

  @Test func capsuleSweepAgreesWithOverlap() {
    let s = Soup(seed: 31, count: 400, size: 30)
    var g = SeededRandom(seed: 32), hits = 0
    for _ in 0..<800 {
      let o = SIMD3(g.float(-35, 35), g.float(-12, 12), g.float(-35, 35)), d = randomDirection(&g)
      if s.world.overlapsCapsule(feet: o, height: 1.8, radius: 0.36, ignoringBelow: 0) { continue }
      let h = s.world.sweepCapsule(feet: o, height: 1.8, radius: 0.32, by: d * 12)
      let end = h?.distance ?? 12
      for i in 0..<40 {
        let t = end * Float(i) / 40
        if t < end - 0.01 { #expect(!s.world.overlapsCapsule(feet: o + d * t, height: 1.8, radius: 0.315, ignoringBelow: 0)) }
      }
      if let h {
        hits += 1
        // The same capsule grown by 15 mm on every side.
        #expect(s.world.overlapsCapsule(feet: h.position - SIMD3(0, 0.015, 0), height: 1.83, radius: 0.335, ignoringBelow: 0))
      }
    }
    #expect(hits > 100)
  }
}

@Suite struct DoorTests {
  private func door(_ kind: DoorDef.Kind, yaw: Float = 0, width: Float = 1) -> CollisionWorld {
    var b = CollisionBuilder()
    b.addBox(center: SIMD3(0, -0.5, 0), half: SIMD3(20, 0.5, 20), surface: .concrete)
    b.doors = [.make(id: 0, kind: kind, position: SIMD3(0, 0, 0), yaw: yaw, width: width, height: 2.1, prefab: "door_wood", exterior: false)]
    return b.build()
  }

  @Test(arguments: [DoorDef.Kind.single, .double, .sliding], [Float(0), 0.7, 2.5, -1.2])
  func leavesFollowTheDrawnModel(kind: DoorDef.Kind, yaw: Float) {
    // The transform that SceneBuilder in the app draws the leaf with.
    let width: Float = kind == .double ? 1.8 : 1, w = door(kind, yaw: yaw, width: width), d = w.doors[0]
    let base = simd_float4x4(translation: d.position, rotation: yawRotation(d.yaw))
    for angle in [Float(-1), -0.4, 0, 0.3, 1] {
      let leaves = Array(d.leaves(angle: angle)), leafWidth = kind == .double ? width / 2 : width
      #expect(leaves.count == (kind == .double ? 2 : 1))
      for (i, l) in leaves.enumerated() {
        let mirrored = i == 1, swing = angle * radians(98)
        let local = kind == .sliding ? simd_float4x4(translation: SIMD3(-width / 2 + abs(angle) * width * 0.94, 0, 0.06), rotation: simd_quatf(angle: 0, axis: worldUp))
          : simd_float4x4(translation: SIMD3(mirrored ? width / 2 : -width / 2, 0, 0), rotation: simd_quatf(angle: mirrored ? .pi - swing : swing, axis: worldUp))
        let drawn = (base * local).transformPoint(SIMD3(leafWidth / 2, d.height / 2, 0))
        #expect(simd_distance(drawn, l.center) < 1e-3)
        let along = (base * local).transformVector(SIMD3(1, 0, 0))
        #expect(abs(simd_dot(along, right(yaw: l.yaw))) > 0.9999)
        #expect(d.swingBounds(leaf: i).contains(l.center + along * (leafWidth / 2)) && d.swingBounds(leaf: i).contains(l.center - along * (leafWidth / 2)))
      }
    }
  }

  @Test func closedDoorBlocksAndOpenDoorDoesNot() {
    let w = door(.single)
    let a = SIMD3<Float>(0, 1, 2), b = SIMD3<Float>(0, 1, -2)
    #expect(!w.lineOfSight(from: a, to: b))
    #expect(w.lineOfSight(from: a, to: b, mask: .withoutDoors))
    let h = w.raycast(from: a, direction: SIMD3(0, 0, -1))!
    #expect(h.door == 0 && h.surface == .wood)
    for angle in [Float(1), -1] {
      w.setDoor(index: 0, angle: angle)
      #expect(w.lineOfSight(from: a, to: b))
    }
    // Inwards is towards the door's yaw.
    w.setDoor(index: 0, angle: 1)
    #expect(w.raycast(from: SIMD3(2, 1, -0.6), direction: SIMD3(-1, 0, 0), maxDistance: 5)?.door == 0)
    #expect(w.raycast(from: SIMD3(2, 1, 0.6), direction: SIMD3(-1, 0, 0), maxDistance: 5) == nil)
    #expect(w.doorTouches(index: 0, angle: 0, feet: SIMD3(0, 0, 0.1), height: 1.8, radius: 0.32))
    #expect(!w.doorTouches(index: 0, angle: 0, feet: SIMD3(0, 0, 0.5), height: 1.8, radius: 0.32))
  }
}
