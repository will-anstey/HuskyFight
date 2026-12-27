import HFCore
import Testing
import simd
@testable import HFWorld
@Suite struct ScratchTests {
  @Test func oneSeed() {
    let w = CampusWorld.testWorld(), m = WalkMap(w.collision)
    m.explore(from: [SIMD3(0.25, 0, 60.25)])
    print("SEED count", m.count, "holes", m.holes.count, "bounds", w.collision.playBounds, "first", m.at.prefix(6))
    let n = w.collision
    for d in [SIMD3<Float>(1, 0, 0), SIMD3(0, 0, 1)] {
      var p = SIMD3<Float>(0.25, 0, 60.25), g = worldUp
      for _ in 0..<4 {
        var x = CapsuleMove(position: p, velocity: d * 5, displacement: d * 0.125, grounded: true)
        x.groundNormal = g
        let r = n.moveCapsule(x, mask: .withoutDoors)
        print("SEED step", r.position, r.grounded, r.groundNormal)
        p = r.position; g = r.groundNormal
      }
    }
    print("SEED node", m.node(at: SIMD3(0.75, 0, 60.25)) as Any, m.node(at: SIMD3(0.25, 0, 60.25)) as Any, m.node(at: SIMD3(20.25, 0, 60.25)) as Any)
  }
}
