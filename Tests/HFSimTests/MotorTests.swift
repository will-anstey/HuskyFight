import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct MotorTests {
  @Test func reachesItsSpeedsQuicklyAndStops() {
    for (buttons, speed) in [(Buttons(), PlayerMotor.runSpeed), (.sprint, PlayerMotor.sprintSpeed), (.crouch, PlayerMotor.crouchSpeed)] {
      var a = Actor(at: Places.open)
      a.state.slots[0] = ItemStack(.flurry, loaded: 10)
      a.input.buttons = buttons
      a.input.move = SIMD2(0, 1)
      a.step(12)
      #expect(a.speed > min(speed, PlayerMotor.runSpeed) * 0.95)
      a.step(30)
      #expect(abs(a.speed - speed) < 0.02, "\(a.speed) instead of \(speed)")
      a.input.move = .zero
      a.input.buttons = []
      let from = a.state.position
      a.step(20)
      #expect(a.speed < 0.01)
      #expect(simd_distance(from, a.state.position) < 0.75)
    }
  }

  @Test func sprintsOnlyForward() {
    var a = Actor(at: Places.open)
    a.input.buttons = .sprint
    a.input.move = SIMD2(0, -1)
    a.step(40)
    #expect(!a.state.sprinting && a.speed < 4.5)
    a.input.move = simd_normalize(SIMD2(0.7, 0.7))
    a.step(40)
    #expect(a.state.sprinting && abs(a.speed - PlayerMotor.sprintSpeed * Arsenal.pace(of: .none)) < 0.05)
  }

  @Test func jumpsAboutOneMetreAndOnlyOnce() {
    var a = Actor(at: Places.open), top: Float = 0, ticks = 0
    a.input.buttons = .jump
    a.step()
    #expect(a.events.contains(.jumped))
    while a.state.mode == .airborne, ticks < 100 { a.step(); top = max(top, a.state.position.y); ticks += 1 }
    #expect(top > 1.0 && top < 1.2, "\(top)")
    #expect(ticks > 30 && ticks < 42, "\(ticks)")
    // Still held, so there is no second jump.
    a.events = []
    a.step(20)
    #expect(!a.events.contains(.jumped))
    // Pressing it again in the air does nothing either.
    a.release(.jump, 2)
    a.tap(.jump)
    a.step(10)
    a.events = []
    a.hold(.jump, 2)
    #expect(!a.events.contains(.jumped))
  }

  @Test func forgivesLateJumpsAndRemembersEarlyOnes() {
    // Off the edge of a roof, then jump a little too late.
    for (late, works) in [(3, true), (5, true), (9, false)] {
      let c = Places.crates[4]
      var a = Actor(at: c.center + SIMD3(0, c.height, 0), yaw: .pi / 2)
      a.input.move = SIMD2(0, 1)
      while a.state.mode == .grounded { a.step() }
      a.step(late - 1)
      a.events = []
      a.hold(.jump)
      #expect(a.events.contains(.jumped) == works, "\(late) ticks after the edge")
    }
    for (early, works) in [(5, true), (14, false)] {
      var a = Actor(at: Places.open + SIMD3(0, 2, 0))
      a.state.mode = .airborne
      a.state.motor.airTime = 1
      a.state.motor.jumping = true
      var probe = a, ticks = 0
      while probe.state.mode != .grounded { probe.step(); ticks += 1 }
      a.step(ticks - early)
      a.hold(.jump)
      a.release(.jump, early + 3)
      #expect(a.events.contains(.jumped) == works, "\(early) ticks before landing")
    }
  }

  @Test func staysLowWhereThereIsNoRoomToStand() {
    let c = Places.crawl
    var a = Actor(at: c - SIMD3(5, 0, 0), yaw: .pi / 2)
    a.input.move = SIMD2(0, 1)
    a.step(80)
    #expect(a.state.position.x < c.x - 3, "walked in upright")
    a.hold(.crouch, 100)
    #expect(a.state.position.x > c.x - 2.5)
    a.release(.crouch, 30)
    #expect(a.state.crouch > 0.6, "stood up into the ceiling: \(a.state.crouch)")
    #expect(!testCampus.collision.overlapsCapsule(feet: a.state.position, height: a.state.height, radius: 0.3, ignoringBelow: 0.1))
    // Jumping is not possible either.
    a.events = []
    a.tap(.jump)
    #expect(!a.events.contains(.jumped))
    a.step(200)
    #expect(a.state.position.x > c.x + 3.4 && a.state.crouch == 0)
  }

  @Test func climbsLedgesUpToChestHeight() {
    for c in Places.crates where c.height > CollisionWorld.stepHeight {
      var a = Actor(at: c.center - SIMD3(0, 0, 3), yaw: .pi)
      a.input.move = SIMD2(0, 1)
      a.step(40)
      a.hold(.jump, 1)
      a.release(.jump, 1)
      var ticks = 0
      while a.state.mode != .grounded, ticks < 80 { a.step(); ticks += 1 }
      a.input.move = .zero
      a.step(10)
      let up = abs(a.state.position.y - c.height) < 0.02
      #expect(up == (c.height <= PlayerMotor.mantleReach), "crate of \(c.height) m: feet at \(a.state.position.y)")
      if c.height > 1.05, c.height <= PlayerMotor.mantleReach { #expect(a.events.contains(.mantled)) }
      #expect(!testCampus.collision.overlapsCapsule(feet: a.state.position, height: 1.8, radius: 0.3, ignoringBelow: 0.1))
    }
  }

  /// The highest crate can still be reached by jumping at it with some speed only if the rules say so: it is 1.6 m high.
  @Test func cannotClimbAWallByJumpingAgainAndAgain() {
    let c = Places.crates[4]
    var a = Actor(at: c.center - SIMD3(0, 0, 2), yaw: .pi)
    a.input.move = SIMD2(0, 1)
    var top: Float = 0
    for i in 0..<600 {
      if i % 7 == 0 { a.input.buttons.formSymmetricDifference(.jump) }
      a.step()
      top = max(top, a.state.position.y)
    }
    #expect(top < 1.25, "\(top)")
  }

  @Test(arguments: 0..<5) func sprintsUpAndDownStairsWithoutLeavingThem(_ b: Int) {
    let yaw = Places.buildings[b].yaw + .pi / 2
    var a = Actor(at: Places.inside(b, 4.4, 0, 6.94), yaw: yaw)
    a.input.move = SIMD2(0, 1)
    a.input.buttons = .sprint
    var air = 0, jolt: Float = 0
    a.step(75) { p in if p.mode != .grounded { air += 1 }; jolt = max(jolt, abs(p.motor.stepOffset)) }
    #expect(abs(a.state.position.y - Places.inside(b, 0, 1, 0).y) < 0.01, "arrived at \(a.state.position.y)")
    #expect(air == 0 && jolt < 0.03, "\(air) ticks in the air, offset \(jolt)")

    var d = Actor(at: Places.inside(b, 11.2, 1, 6.94), yaw: yaw + .pi)
    d.input.move = SIMD2(0, 1)
    d.input.buttons = .sprint
    air = 0; jolt = 0
    d.step(75) { p in if p.mode != .grounded { air += 1 }; jolt = max(jolt, abs(p.motor.stepOffset)) }
    #expect(abs(d.state.position.y - Places.inside(b, 0, 0, 0).y) < 0.01, "arrived at \(d.state.position.y)")
    #expect(air == 0 && jolt < 0.03, "\(air) ticks in the air, offset \(jolt)")
  }

  @Test func kerbsDoNotShakeTheView() {
    var a = Actor(at: SIMD3(4, 0, 14), yaw: 0), last: Float = 0, jump: Float = 0
    a.input.move = SIMD2(0, 1)
    a.input.buttons = .sprint
    a.step(180) { p in
      let y = p.visualPosition.y
      jump = max(jump, abs(y - last))
      last = y
    }
    #expect(a.state.position.z < -8)
    #expect(jump < 0.05, "the drawn height jumps by \(jump) m")
  }

  @Test func fallsFromTheSkyAndLandsSoftly() {
    for dive in [false, true] {
      var a = Actor(at: Places.open + SIMD3(0, 220, 0))
      a.state.mode = .aboard
      a.input.pitch = dive ? -1.4 : 0
      a.hold(.jump, 2)
      a.release(.jump)
      #expect(a.events.contains(.leftAirship))
      var fastest: Float = 0, ticks = 0, opened: Float = 0
      while a.state.mode != .grounded, ticks < 4000 {
        a.step()
        ticks += 1
        fastest = max(fastest, -a.state.velocity.y)
        if a.state.motor.events.contains(.gliderOpened) { opened = a.state.position.y }
      }
      #expect(a.state.mode == .grounded)
      #expect(dive ? fastest > 55 : fastest < 40, "\(fastest) m/s")
      #expect(opened > 30 && opened < 70, "glider opened at \(opened)")
      #expect(a.state.motor.landingSpeed < 14, "landed at \(a.state.motor.landingSpeed)")
      #expect(a.events.contains([.gliderOpened, .gliderClosed, .landed]))
    }
  }

  @Test func opensTheGliderOnRequestAndSteers() {
    var a = Actor(at: Places.open + SIMD3(0, 250, 0), yaw: .pi / 2)
    a.state.mode = .skydiving
    a.input.move = SIMD2(0, 1)
    a.step(60)
    #expect(a.state.velocity.x > 12)
    a.tap(.jump)
    #expect(a.state.mode == .gliding && a.state.position.y > 200)
    a.step(120)
    #expect(a.state.velocity.x > 13 && a.state.velocity.y > -6 && abs(a.state.velocity.z) < 0.5)
    // High up it can be folded again.
    a.tap(.jump)
    #expect(a.state.mode == .skydiving)
  }

  @Test func landsOnRoofs() {
    for (i, b) in Places.buildings.enumerated() {
      var a = Actor(at: b.center + SIMD3(3, 60, -2))
      a.state.mode = .gliding
      a.input.move = SIMD2(0, -1)
      var ticks = 0
      while a.state.mode != .grounded, ticks < 3000 { a.step(); ticks += 1 }
      let roof = Places.inside(i, 0, b.floors, 0).y
      #expect(a.state.mode == .grounded)
      #expect(abs(a.state.position.y - roof) < 0.02 || a.state.position.y < 0.2, "\(b.name): at \(a.state.position.y)")
    }
  }

  @Test func isAPureFunction() {
    var g = SeededRandom(seed: 5)
    let inputs = (0..<1500).map { i -> PlayerInput in
      var n = PlayerInput()
      n.tick = UInt32(i)
      n.move = SIMD2(g.float(-1, 1), g.float(0, 1))
      n.yaw = sin(Float(i) * 0.01) * 3
      n.pitch = g.float(-0.4, 0.2)
      n.buttons = Buttons(rawValue: UInt32(truncatingIfNeeded: g.next()) & 0x7FF)
      n.slot = UInt8(i / 100 % 6)
      return n
    }
    func run(_ s: PlayerState, _ range: Range<Int>) -> PlayerState {
      var p = s
      for i in range { PlayerMotor.step(&p, input: inputs[i], world: testCampus.collision); _ = WeaponMotor.step(&p, input: inputs[i], seed: 3) }
      return p
    }
    var start = Actor(at: Places.inside(0, 0, 0, 0)).state
    start.slots = [ItemStack(.blizzard, loaded: 20), ItemStack(.snowblower, loaded: 3), ItemStack(.slushBomb, count: 3), ItemStack(.icedCoffee, count: 2), ItemStack(.hockeyStick)]
    start.reserve = [90, 90, 9, 9, 9]
    let whole = run(start, 0..<1500), middle = run(start, 0..<700)
    let copied = try! JSONDecoder().decode(PlayerState.self, from: JSONEncoder().encode(middle))
    #expect(copied == middle)
    #expect(run(copied, 700..<1500) == whole)
  }

  @Test func survivesNonsenseInput() {
    var a = Actor(at: Places.open)
    a.input.move = SIMD2(.nan, .infinity)
    a.input.yaw = .nan
    a.input.pitch = .infinity
    a.input.slot = 200
    a.step(10)
    #expect(a.state.position.x.isFinite && a.state.position.y.isFinite && a.state.yaw.isFinite && a.state.pitch.isFinite)
    a.input.move = SIMD2(1e9, -1e9)
    a.input.yaw = 1e12
    a.step(30)
    #expect(a.speed < 6)
  }

  @Test func leavesFootstepsAtAWalkersPace() {
    var a = Actor(at: Places.open + SIMD3(-20, 0, 0), yaw: .pi / 2), steps = 0
    a.input.move = SIMD2(0, 1)
    a.input.buttons = .sprint
    a.step(180) { if $0.motor.events.contains(.footstep) { steps += 1 } }
    #expect(steps >= 9 && steps <= 13, "\(steps) in 3 s")
  }
}
