import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

/// Keeps results alive so that the optimiser cannot drop the work.
nonisolated(unsafe) private var sink: Float = 0

private func nanoseconds(_ n: Int, _ body: (Int) -> Void) -> Double {
  // Best of five, because other programs share this machine.
  var best = Double.infinity
  for _ in 0..<5 {
    let t = ContinuousClock.now
    for i in 0..<n { body(i) }
    best = min(best, Double((ContinuousClock.now - t).components.attoseconds) / 1e9 / Double(n))
  }
  return best
}

/// About as many shapes as the real campus will have: 5 x 5 blocks of buildings full of furniture on hilly ground.
private func bigWorld() -> CollisionWorld {
  var b = CollisionBuilder(), g = SeededRandom(seed: 3)
  func height(_ x: Float, _ z: Float) -> Float { 2 * sin(x * 0.013) + 1.5 * cos(z * 0.017) }
  for i in -100..<100 { for j in -100..<100 {
    let x = Float(i) * 6, z = Float(j) * 6
    b.addQuad(SIMD3(x, height(x, z), z), SIMD3(x + 6, height(x + 6, z), z), SIMD3(x + 6, height(x + 6, z + 6), z + 6), SIMD3(x, height(x, z + 6), z + 6), surface: .grass)
  } }
  for i in 0..<60 {
    let c = SIMD3(g.float(-500, 500), 3, g.float(-500, 500)), yaw = g.float(-3, 3)
    let r = right(yaw: yaw), f = forward(yaw: yaw)
    for floor in 0..<5 {
      let y = Float(floor) * 4
      b.addBox(center: c + SIMD3(0, y, 0), half: SIMD3(30, 0.15, 12), yaw: yaw, surface: .tile)
      for k in -10...10 { for s in [Float(-12), -2, 2, 12] { b.addBox(center: c + r * Float(k) * 3 + f * s + SIMD3(0, y + 2, 0), half: SIMD3(1, 2, 0.12), yaw: yaw, surface: .brick) } }
      for _ in 0..<900 { b.addBox(center: c + r * g.float(-29, 29) + f * g.float(-11, 11) + SIMD3(0, y + 0.5, 0), half: SIMD3(0.25, 0.35, 0.25), yaw: g.float(-3, 3), surface: .wood) }
    }
  }
  return b.build()
}

@Suite(.serialized) struct PerformanceTests {
  @Test func report() {
    let clock = ContinuousClock.now
    let big = bigWorld()
    let build = ContinuousClock.now - clock
    print("big world: \(big.boxPacketCount) box packets, \(big.trianglePacketCount) triangle packets, \(big.nodeCount) nodes, made in \(build)")
    let small = CampusWorld.testWorld().collision
    for (name, w, size) in [("test", small, Float(120)), ("big", big, Float(480))] {
      var g = SeededRandom(seed: 8)
      var rays: [(SIMD3<Float>, SIMD3<Float>)] = [], feet: [SIMD3<Float>] = []
      while rays.count < 4096 {
        let a = g.float(0, 2 * .pi), o = SIMD3(g.float(-size, size), 60, g.float(-size, size))
        guard let ground = w.raycast(from: o, direction: SIMD3(0, -1, 0)) else { continue }
        rays.append((ground.position + SIMD3(0, 1.5, 0), direction(yaw: a, pitch: g.float(-0.2, 0.2))))
        feet.append(ground.position)
      }
      let ray = nanoseconds(4096) { i in sink += w.raycast(from: rays[i].0, direction: rays[i].1, maxDistance: 300)?.distance ?? 0 }
      let sight = nanoseconds(4096) { i in sink += w.lineOfSight(from: rays[i].0, to: rays[(i * 7) & 4095].0) ? 1 : 0 }
      let down = nanoseconds(4096) { i in sink += w.groundHeight(at: feet[i]) ?? 0 }
      let sphere = nanoseconds(4096) { i in sink += w.sphereCast(from: rays[i].0, direction: rays[i].1, radius: 0.2, maxDistance: 3)?.distance ?? 0 }
      let move = nanoseconds(4096) { i in
        let v = rays[i].1 * 7
        sink += w.moveCapsule(CapsuleMove(position: feet[i], velocity: v, displacement: v / 60, grounded: true)).position.x
      }
      print(String(format: "%@ world: ray %.0f ns, line of sight %.0f ns, ground %.0f ns, sphere cast 3 m %.0f ns, character move %.0f ns", name, ray, sight, down, sphere, move))
      // The targets are 1 and 5 microseconds. Leave room for a busy machine.
      #expect(ray < 3000 && move < 10000)
    }
  }
}
