import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct CameraTests {
  let world = testCampus.collision

  func pose(_ p: PlayerState) -> CameraPose { CameraRig.thirdPerson(feet: p.visualPosition, state: p, yaw: p.yaw, pitch: p.pitch, world: world) }

  @Test func looksOverTheRightShoulder() {
    var a = Actor(at: Places.open, yaw: 0.7)
    a.input.pitch = -0.2
    a.step(90)
    let c = pose(a.state), local = c.position - a.state.position
    #expect(simd_dot(local, right(yaw: 0.7)) > 0.45)
    #expect(simd_dot(local, forward(yaw: 0.7)) < -2)
    #expect(c.position.y > 1.7)
    a.input.buttons = .leftShoulder
    a.step(90)
    #expect(simd_dot(pose(a.state).position - a.state.position, right(yaw: 0.7)) < -0.45)
  }

  /// Whatever the camera shows in the middle of the screen is what gets hit.
  @Test func aimAgreesWithTheView() {
    var g = SeededRandom(seed: 11), tested = 0
    for _ in 0..<400 {
      let at = SIMD3(g.float(-80, 80), 0, g.float(-80, 80))
      guard !world.overlapsCapsule(feet: at, height: 1.8, radius: 0.4) else { continue }
      var a = Actor(at: at, yaw: g.float(-3, 3))
      a.input.pitch = g.float(-0.4, 0.5)
      a.input.buttons = g.chance(0.5) ? .aim : []
      a.state.slots[0] = ItemStack(.blizzard, loaded: 5)
      a.step(40)
      let c = pose(a.state), s = CameraRig.aim(a.state, world: world)
      // The camera ray continues through the pivot to the same surface.
      let h = world.raycast(from: c.position, direction: c.direction, maxDistance: 420)
      if let h, h.distance > c.boom + 0.05 {
        #expect(simd_distance(h.position, s.target) < 0.05 + h.distance * 1e-3, "\(h.position) and \(s.target)")
        if !s.blocked, simd_distance(s.muzzle, s.target) > 0.5 {
          let shot = world.raycast(from: s.muzzle, direction: s.direction, maxDistance: 420)
          #expect(shot != nil && simd_distance(shot!.position, s.target) < 0.25 + h.distance * 2e-3, "the shot lands at \(String(describing: shot?.position)), not \(s.target)")
        }
        tested += 1
      }
    }
    #expect(tested > 150)
  }

  @Test func staysOutOfWallsInsideBuildings() {
    var g = SeededRandom(seed: 4), shortest: Float = 9, tested = 0
    for b in 0..<5 {
      for _ in 0..<60 {
        let at = Places.inside(b, g.float(-11, 11), g.int(2), g.float(-7, 7))
        guard !world.overlapsCapsule(feet: at, height: 1.8, radius: 0.34, ignoringBelow: 0.05), let f = world.ground(below: at), abs(f.position.y - at.y) < 0.05 else { continue }
        var a = Actor(at: at, yaw: g.float(-3, 3))
        a.input.pitch = g.float(-1, 1)
        for _ in 0..<40 {
          a.input.yaw += 0.12
          a.step()
          let c = pose(a.state)
          #expect(!world.overlapsSphere(center: c.position, radius: CameraRig.radius - 0.03), "camera at \(c.position) is in a wall")
          #expect(world.lineOfSight(from: c.position, to: c.pivot, mask: .all))
          shortest = min(shortest, c.boom)
          tested += 1
        }
      }
    }
    #expect(tested > 3000)
    #expect(shortest >= 0)
  }

  /// Walking along the corridor and out through doors at a run, the camera must not jump about.
  @Test func movesSmoothlyThroughDoorways() {
    for b in 0..<5 {
      let y = Places.buildings[b].yaw
      // From the corridor into room 1 and back out.
      for (from, yaw) in [(Places.inside(b, -7.75, 0, 0.6), y), (Places.inside(b, -7.75, 0, -4), y + .pi), (Places.inside(b, -11, 0, 0), y + .pi / 2)] {
        var a = Actor(at: from, yaw: yaw)
        a.input.move = SIMD2(0, 1)
        a.step(20)
        var last = pose(a.state), worst: Float = 0
        a.step(70) { p in
          let c = pose(p)
          worst = max(worst, simd_distance(c.position, last.position))
          last = c
        }
        // 5.2 m/s is 9 cm per tick. The camera may catch up faster, but not teleport.
        #expect(worst < 0.5, "building \(b): \(worst) m in one tick")
      }
    }
  }

  @Test func noticesABlockedMuzzle() {
    // Behind the crate of 1.6 m: crouched, the camera looks over the top but the hands are behind the wood.
    let c = Places.crates[4]
    var a = Actor(at: c.center - SIMD3(0, 0, 1.3), yaw: .pi)
    a.state.slots[0] = ItemStack(.blizzard, loaded: 5)
    a.input.buttons = [.aim]
    a.input.pitch = 0.0
    a.step(60)
    let s = CameraRig.aim(a.state, world: world)
    #expect(simd_distance(s.target, a.state.position) > 5, "the crosshair is on the crate itself: \(s.target)")
    #expect(s.blocked && simd_distance(s.obstacle, a.state.position) < 3, "\(s)")
  }

  @Test func playersInTheLineOfFireAreTheTarget() {
    var a = Actor(at: Places.open)
    a.step(60)
    let s = CameraRig.aim(a.state, world: world) { _, _, limit in limit > 8 ? 8 : nil }
    #expect(abs(simd_distance(s.target, pose(a.state).pivot) - 8) < 0.01)
  }
}
