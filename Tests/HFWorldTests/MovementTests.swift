import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

/// Drives moveCapsule like a very simple motor: constant horizontal speed, gravity in the air.
struct Walker {
  let world: CollisionWorld
  var position: SIMD3<Float>
  var fall: Float = 0
  var grounded = true
  var height: Float = 1.8
  var last = MoveResult(position: .zero, velocity: .zero)

  init(_ w: CollisionWorld, at p: SIMD3<Float>) { world = w; position = p }

  /// Returns how far it got, as the crow flies.
  @discardableResult mutating func walk(_ v: SIMD2<Float>, ticks: Int = 1, check: ((MoveResult) -> Void)? = nil) -> Float {
    let start = position, dt: Float = 1 / 60
    for _ in 0..<ticks {
      if !grounded { fall -= 22 * dt } else { fall = 0 }
      let velocity = SIMD3(v.x, grounded ? 0 : fall, v.y)
      var m = CapsuleMove(position: position, velocity: velocity, displacement: velocity * dt, grounded: grounded)
      m.height = height
      m.groundNormal = last.groundNormal
      last = world.moveCapsule(m)
      position = last.position
      grounded = last.grounded
      if grounded || last.hitCeiling { fall = 0 }
      check?(last)
    }
    return simd_distance(SIMD2(start.x, start.z), SIMD2(position.x, position.z))
  }
}

/// Built once: everything only reads it, apart from the tests that move doors, which make their own.
let sharedTestWorld = CampusWorld.testWorld()

@Suite struct TestWorldTests {
  @Test func hasWhatTheRulesNeed() {
    let w = CampusWorld.testWorld()
    #expect(w.doors.count > 50)
    for (i, d) in w.doors.enumerated() { #expect(d.id == i) }
    #expect(w.lootSpots.count > 100)
    #expect(Set(w.lootSpots.map(\.kind)) == [.floor, .bin, .locker, .vending])
    #expect(w.chunks.count == 7 && w.elevators.count == 1 && w.problems.isEmpty)
    for s in w.lootSpots {
      let g = w.collision.ground(below: s.position)
      #expect(g != nil && abs(g!.position.y - s.position.y) < 0.02, "loot at \(s.position) floats or is buried")
      #expect(!w.collision.overlapsCapsule(feet: s.position, height: 0.7, radius: 0.1, ignoringBelow: 0.05), "loot at \(s.position) is inside something")
    }
  }

  @Test func knowsIndoorsFromOutdoors() {
    let w = CampusWorld.testWorld(), c = w.collision
    #expect(!c.isIndoors(CampusWorld.TestPlaces.open + SIMD3(0, 1, 0)))
    for b in 0..<5 {
      #expect(c.isIndoors(CampusWorld.TestPlaces.inside(b, 0, 0, 0) + SIMD3(0, 1.5, 0)))
      #expect(c.isIndoors(CampusWorld.TestPlaces.inside(b, -8, 1, 4) + SIMD3(0, 1.5, 0)))
      #expect(!c.isIndoors(CampusWorld.TestPlaces.inside(b, 0, CampusWorld.TestPlaces.buildings[b].floors, 0) + SIMD3(0, 1.5, 0)))
      #expect(!c.isIndoors(CampusWorld.TestPlaces.inside(b, -14, 0, 0) + SIMD3(0, 1.5, 0)))
    }
  }
}

@Suite struct MovementTests {
  typealias Places = CampusWorld.TestPlaces
  let world = CampusWorld.testWorld().collision

  @Test func walksOnFlatGroundAtFullSpeed() {
    var w = Walker(world, at: Places.open)
    #expect(abs(w.walk(SIMD2(5, 0), ticks: 60) - 5) < 0.01)
    #expect(w.grounded && abs(w.position.y) < 1e-4)
  }

  @Test func stopsAtWallsAndSlidesAlongThem() {
    // North side of the first building, whose outer face is at z = -45 - 8.
    var w = Walker(world, at: SIMD3(-5, 0, -58))
    w.walk(SIMD2(0, 7), ticks: 120)
    #expect(abs(w.position.z - (-53 - 0.33)) < 0.02)
    let along = w.walk(SIMD2(5, 5), ticks: 60)
    #expect(abs(along - 5) < 0.05)
    #expect(abs(w.position.z - (-53 - 0.33)) < 0.02)
    #expect(!world.overlapsCapsule(feet: w.position, height: 1.8, radius: 0.32, ignoringBelow: 0.2))
  }

  @Test(arguments: 0..<5, [Float(1), -1])
  func stairsUpAndDownAtSprintSpeed(building: Int, speed: Float) {
    let b = Places.buildings[building]
    for floor in 0..<b.floors {
      let bottom = Places.inside(building, 4.3, floor, 6.94), top = Places.inside(building, 11.3, floor + 1, 6.94)
      let (from, to) = speed > 0 ? (bottom, top) : (top, bottom)
      var w = Walker(world, at: from)
      let d = simd_normalize(SIMD2(to.x - from.x, to.z - from.z))
      var previous = w.position.y, steps = 0
      for _ in 0..<56 {
        w.walk(d * 7.4)
        #expect(w.grounded, "left the ground at \(w.position)")
        #expect((w.position.y - previous) * speed > -0.002, "went the wrong way")
        #expect(abs(w.position.y - previous) < 0.1)
        if w.last.stepped != 0 { steps += 1 }
        previous = w.position.y
      }
      #expect(steps == 0, "a ramp must feel smooth")
      #expect(abs(w.position.y - to.y) < 0.01, "ended at \(w.position), wanted \(to)")
    }
  }

  @Test func steepSlopesCannotBeClimbedAndGentleOnesCan() {
    let h = Places.hill
    var south = Walker(world, at: h + SIMD3(0, 0, 25))
    south.walk(SIMD2(0, -5), ticks: 60 * 4)
    #expect(south.position.y > 5.99)
    var west = Walker(world, at: h + SIMD3(-20, 0, 0))
    west.walk(SIMD2(5, 0), ticks: 60 * 4)
    #expect(west.position.y > 5.99)
    var north = Walker(world, at: h + SIMD3(0, 0, -20))
    north.walk(SIMD2(0, 7), ticks: 60 * 6)
    #expect(north.position.y < 0.05, "climbed 60 degrees to \(north.position)")
    // Dropped onto the steep side it slides down to the ground.
    var slide = Walker(world, at: h + SIMD3(0, 8, -8.5))
    slide.grounded = false
    slide.walk(.zero, ticks: 240)
    #expect(slide.grounded && slide.position.y < 0.05)
  }

  @Test func stepsOverKerbsButNotOverCrates() {
    var w = Walker(world, at: SIMD3(-3, 0, 5))
    var stepped = 0
    w.walk(SIMD2(0, 5), ticks: 60) { if $0.stepped != 0 { stepped += 1 } }
    #expect(w.position.z > 9.9)
    #expect(stepped == 1)
    for c in Places.crates {
      var w = Walker(world, at: c.center + SIMD3(0, 0, 3))
      w.walk(SIMD2(0, -5), ticks: 40)
      if c.height <= 0.45 { #expect(abs(w.position.y - c.height) < 1e-3) } else { #expect(w.position.y == 0 && w.position.z > c.center.z + 1.1) }
    }
  }

  @Test func passesDoorFramesWithoutSnagging() {
    // Through the open double door at the west end, starting off centre and running at an angle.
    let w = CampusWorld.testWorld()
    for i in w.doors.indices { w.collision.setDoor(index: i, angle: 1) }
    for b in 0..<5 {
      for offset in [Float(-0.75), -0.4, 0, 0.4, 0.75] {
        for slant in [Float(-0.25), 0, 0.25] {
          var p = Walker(w.collision, at: Places.inside(b, -14, 0, offset - slant * 2) - SIMD3(0, Places.sill, 0))
          let yaw = Places.buildings[b].yaw, d = right(yaw: yaw) - forward(yaw: yaw) * slant
          let v = simd_normalize(SIMD2(d.x, d.z)) * 7
          p.walk(v, ticks: 45)
          let l = p.position - Places.buildings[b].center
          let x = simd_dot(l, right(yaw: yaw))
          #expect(x > -11, "building \(b), offset \(offset), slant \(slant): only got to x = \(x)")
        }
      }
    }
  }

  @Test func crouchedCapsuleFitsUnderThings() {
    let c = Places.crawl
    var tall = Walker(world, at: c + SIMD3(-6, 0, 0))
    tall.walk(SIMD2(4, 0), ticks: 180)
    #expect(tall.position.x < c.x - 3)
    var low = Walker(world, at: c + SIMD3(-6, 0, 0))
    low.height = 1.25
    low.walk(SIMD2(4, 0), ticks: 180)
    #expect(low.position.x > c.x + 5)
    // There is no room to stand up in the middle.
    #expect(world.overlapsCapsule(feet: c, height: 1.8, radius: 0.32))
    #expect(!world.overlapsCapsule(feet: c, height: 1.25, radius: 0.32))
  }

  @Test func fallsOnRoofsAtAnySpeed() {
    for b in 0..<5 {
      for speed in [Float(3), 20, 60] {
        let n = Places.buildings[b].floors, roof = Places.inside(b, -6, n, -3)
        var w = Walker(world, at: roof + SIMD3(0, 30, 0))
        w.grounded = false
        w.fall = -speed
        w.walk(SIMD2(1, 0), ticks: 200)
        #expect(w.grounded && abs(w.position.y - roof.y) < 1e-3)
      }
    }
  }

  @Test func neverEntersSolidsWhateverHappens() {
    // Random walks with wild speeds. Every step has to stay out of walls, and must not jump through one.
    var g = SeededRandom(seed: 99)
    for run in 0..<60 {
      let b = run % 5
      var w = Walker(world, at: Places.inside(b, g.float(-11, 3), g.int(2), g.float(-0.6, 0.6)))
      var v = SIMD2<Float>(0, 0)
      for t in 0..<900 {
        if t % 25 == 0 { let a = g.float(0, 2 * .pi), s = g.float(1, 20); v = SIMD2(sin(a), cos(a)) * s }
        if t % 200 == 199 { w.grounded = false; w.fall = g.float(3, 9) }
        let before = w.position
        w.walk(v)
        #expect(w.position.isFinite && w.position.y > -0.01)
        #expect(!w.last.stuck, "stuck at \(w.position)")
        let moved = simd_distance(before, w.position)
        #expect(moved < 0.9, "jumped \(moved) from \(before) to \(w.position)")
        #expect(world.lineOfSight(from: before + SIMD3(0, 1, 0), to: w.position + SIMD3(0, 1, 0), mask: .all), "passed through something from \(before) to \(w.position)")
        // The core of the body is never inside anything.
        #expect(!world.overlapsCapsule(feet: w.position, height: 1.75, radius: 0.2, ignoringBelow: 0.47), "inside a solid at \(w.position)")
      }
    }
  }
}
