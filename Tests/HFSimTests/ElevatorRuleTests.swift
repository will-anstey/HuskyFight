import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct ElevatorRuleTests {
  static let base = Places.tower
  static func arena(_ p: [SIMD3<Float>] = [base + SIMD3(0, 0, -2.2)], stop: Int = 1) -> Arena {
    let a = Arena(p + [Places.open])
    a.sim.debugEdit { $0.elevators = [ElevatorState(at: stop)] }
    for i in p.indices { a.input(i) { $0.yaw = .pi } }
    a.step(2)
    return a
  }
  static func lift(_ a: Arena) -> ElevatorPose { a.sim.collision.movers.elevator(0) }
  static func events(_ a: Arena) -> [ElevatorEvent] { a.events.compactMap { if case .elevator(_, let e, _) = $0 { e } else { nil } } }

  /// The whole way: call it, walk in, tap, ride, walk out.
  @Test func rideFromTheGroundToTheTop() {
    let a = Self.arena(stop: 2)
    #expect(a.sim.interaction(for: a.ids[0]) == .callElevator(id: 0, stop: "G", called: false))
    a.tap(0, .interact)
    #expect(a.sim.interaction(for: a.ids[0]) == .callElevator(id: 0, stop: "G", called: true) && Self.events(a).prefix(2) == [.called, .departed])
    var ticks = 0
    while Self.lift(a).doors < 1, ticks < 2000 { a.step(); ticks += 1 }
    #expect(Self.lift(a).stop == 0 && a.sim.interaction(for: a.ids[0]) == nil)
    a.input(0) { $0.move = SIMD2(0, 1) }
    a.step(28)
    a.input(0) { $0.move = .zero }
    a.step(12)
    #expect(a.sim.interaction(for: a.ids[0]) == .rideElevator(id: 0, current: 0, next: 1, stops: ["G", "2", "3"]), "\(a[0].position)")
    a.hold(0, .interact, 3)
    #expect(a.sim.state.elevators[0].calls == 0)
    a.release(0, .interact)
    #expect(a.sim.state.elevators[0].calls & 0b010 != 0)
    // Feet stay on the floor of the cab, exactly, and nothing shakes.
    var worst: Float = 0, shake: Float = 0, air = 0, top: Float = 0, last = a[0].position.y, lastStep: Float = 0
    ticks = 0
    while Self.lift(a).stop != 1 || Self.lift(a).doors < 1, ticks < 2000 {
      a.step()
      ticks += 1
      worst = max(worst, abs(a[0].position.y - Self.lift(a).y))
      let rise = a[0].position.y - last
      shake = max(shake, abs(rise - lastStep))
      (last, lastStep) = (a[0].position.y, rise)
      top = max(top, rise * 60)
      if a[0].mode != .grounded { air += 1 }
      #expect(a[0].motor.stepOffset == 0)
    }
    #expect(ticks < 400 && worst < 1e-3 && shake < 0.0012 && air == 0 && top > 2.45, "\(ticks) ticks, off by \(worst), shakes \(shake), \(air) in the air, \(top) m/s")
    #expect(!a.events.contains { if case .landed(let p, _, _) = $0 { p == a.ids[0] } else { false } })
    // Backwards out onto the landing.
    a.input(0) { $0.move = SIMD2(0, -1) }
    var back: Float = 0
    last = a[0].position.z
    a.step(50) { back = max(back, a[0].position.z - last); last = a[0].position.z }
    #expect(back == 0, "thrown back by \(back)")
    #expect(a[0].position.z < Self.base.z - 1.6 && abs(a[0].position.y - 4.15) < 0.01 && a[0].mode == .grounded, "\(a[0].position)")
  }

  @Test func numberKeysPickAnyFloor() {
    let a = Self.arena([base(0, 0)], stop: 0)
    a.give(0, Arena.gun(.blizzard), Arena.gun(.slapshot))
    #expect(a.sim.interaction(for: a.ids[0]) != nil && a[0].activeSlot == 0)
    a.hold(0, .interact, 5)
    a.input(0) { $0.slot = 2; $0.buttons.insert(.floor) }
    a.step(3)
    a.input(0) { $0.slot = 0; $0.buttons.remove(.floor) }
    a.step(3)
    a.release(0, .interact, 1)
    #expect(a.sim.state.elevators[0].to == 2 && a[0].activeSlot == 0 && a[0].action == .ready)
    a.step(60 * 8)
    // It stopped nowhere else, and the tap of the released key did not count.
    #expect(Self.events(a).count { $0 == .arrived } == 1 && Self.events(a).count { $0 == .called } == 1 && Self.lift(a).stop == 2)
    #expect(abs(a[0].position.y - 8.15) < 1e-3)
    // From the top a tap leads to the bottom.
    #expect(a.sim.interaction(for: a.ids[0]) == .rideElevator(id: 0, current: 2, next: 0, stops: ["G", "2", "3"]))
    a.tap(0, .interact)
    a.step(60 * 10)
    #expect(Self.lift(a).stop == 0 && abs(a[0].position.y - 0.15) < 1e-3 && a[0].health == 100)
    // A number that the lift does not have.
    a.input(0) { $0.slot = 7; $0.buttons.insert(.floor) }
    a.step(2)
    #expect(a.sim.state.elevators[0].calls == 0)
  }
  private func base(_ x: Float, _ z: Float) -> SIMD3<Float> { Self.base + SIMD3(x, 0, z) }

  @Test func jumpingInAMovingCab() {
    let a = Self.arena([base(0.3, 0.1)], stop: 0)
    a.input(0) { $0.slot = 2; $0.buttons.insert(.floor) }
    a.step(2)
    a.input(0) { $0.slot = 0; $0.buttons = [] }
    while Self.lift(a).stop != nil { a.step() }
    a.input(0) { $0.buttons = .jump }
    var high: Float = 0, low: Float = 9, jumps = 0
    while Self.lift(a).stop == nil {
      a.input(0) { $0.buttons = a.sim.state.tick % 50 < 5 ? .jump : [] }
      a.step()
      let h = a[0].position.y - Self.lift(a).y
      (high, low) = (max(high, h), min(low, h))
    }
    jumps = a.events.count { if case .jumped = $0 { true } else { false } }
    // 2.4 m of headroom let nobody through the roof.
    #expect(jumps >= 3 && high > 0.5 && high < 0.61 && low > -0.002 && a[0].health == 100, "\(jumps) jumps between \(low) and \(high)")
    a.step(60)
    #expect(a[0].mode == .grounded && abs(a[0].position.y - 8.15) < 1e-3)
  }

  /// Against the closed doors at every landing, with a run and a jump, while the cab comes and goes.
  @Test func nobodyFallsIntoTheShaft() {
    for (k, y) in [Float(0.15), 4.15, 8.15].enumerated() {
      let back: Float = k == 2 ? 1 : -1
      let a = Self.arena([SIMD3(Self.base.x, y, Self.base.z + back * 3)], stop: k == 0 ? 2 : 0)
      a.input(0) { $0.yaw = back > 0 ? 0 : .pi; $0.move = SIMD2(0, 1); $0.buttons = .sprint }
      a.step(400) { a.input(0) { if a.sim.state.tick % 40 == 0 { $0.buttons.insert(.jump) } else { $0.buttons.remove(.jump) } } }
      #expect((a[0].position.z - Self.base.z) * back > 1.2 && abs(a[0].position.y - y) < 0.9 && a.sim.collision.movers.shaft(at: a[0].position) == nil, "stop \(k): \(a[0].position)")
    }
  }

  /// Everywhere in the doorway while the doors close: whoever does nothing is moved gently aside, and never squeezed.
  @Test func doorsAreKind() {
    for z in stride(from: Float(-1.4), through: -0.4, by: 0.1) {
      for x in [Float(0), 0.2, -0.4] {
        let a = Self.arena([base(x, z)], stop: 0)
        a.sim.debugEdit { $0.elevators[0].calls = 1 }
        a.step(1)
        var fastest: Float = 0, last = a[0].position, touching = 0
        a.step(60 * 9) {
          fastest = max(fastest, simd_distance(a[0].position, last) * 60)
          last = a[0].position
          if a.sim.collision.overlapsCapsule(feet: a[0].position, height: 1.8, radius: 0.28, ignoringBelow: 0.1) { touching += 1 }
        }
        #expect(Self.lift(a).doors == 0 && fastest < 1.7 && touching == 0 && a[0].health == 100, "at \(x), \(z): \(Self.lift(a)), pushed with \(fastest), \(touching) ticks inside something, now \(a[0].position)")
        #expect((abs(a[0].position.z - Self.base.z) < 0.56) == (z > -0.9), "from \(z) to \(a[0].position.z - Self.base.z)")
      }
    }
  }

  /// Somebody who keeps running in and out, and one who leans against the closing doors from the side.
  @Test func doorsOpenForWhoInsists() {
    for period in [UInt32(17), 25, 40] {
      let a = Self.arena([base(0.1, -0.9), base(-0.2, -1.9)], stop: 0)
      a.sim.debugEdit { $0.elevators[0].calls = 0b11 }
      var stuck = 0
      a.step(60 * 20) {
        let t = a.sim.state.tick
        a.input(0) { $0.move = SIMD2(0, a[0].position.z > Self.base.z ? -1 : a[0].position.z < Self.base.z - 2 ? 1 : t / period % 2 == 0 ? 1 : -1) }
        a.input(1) { $0.move = SIMD2(t / 90 % 2 == 0 ? 0.3 : -0.3, a[1].position.z > Self.base.z - 0.9 ? -0.4 : 0.4) }
        for i in 0..<2 where a.sim.collision.overlapsCapsule(feet: a[i].position, height: 1.8, radius: 0.26, ignoringBelow: 0.2) { stuck += 1 }
      }
      #expect(stuck == 0 && a[0].isAlive && a[1].isAlive && a.sim.rescues == 0, "\(stuck) ticks in a door")
      #expect(Self.events(a).count { $0 == .opening } >= 3, "\(Self.events(a))")
      // Once they leave it alone, it goes where it was called to.
      for i in 0..<2 { a.edit(i) { $0.position = Self.base + SIMD3(Float(i), 0, -3) }; a.input(i) { $0.move = .zero } }
      a.step(60 * 10)
      #expect(Self.lift(a).stop == 1)
    }
  }

  @Test func thingsRideAlong() {
    let a = Self.arena([base(0, 0.2)], stop: 0)
    a.give(0, ItemStack(.pizzaSlice, count: 2), ItemStack(.steamCan, count: 2))
    a.tap(0, .drop)
    a.step(60)
    #expect(a.sim.state.items.count == 1)
    let d = a.sim.state.items[0].position - a[0].position
    #expect(abs(d.y) < 0.02 && a.sim.collision.movers.cab(at: a.sim.state.items[0].position) == 0)
    a.sim.debugEdit { s in
      var p = Projectile(id: s.nextID, kind: .steamCan, owner: a.ids[0], position: a[0].position + SIMD3(0.3, 0.1, 0), velocity: .zero)
      p.resting = true
      p.fuse = 30
      s.nextID += 1
      s.projectiles.append(p)
    }
    let c = a.sim.state.projectiles[0].position.y - a[0].position.y
    a.input(0) { $0.slot = 2; $0.buttons = .floor }
    a.step(2)
    a.input(0) { $0.slot = 0; $0.buttons = [] }
    while Self.lift(a).stop != 2 {
      a.step()
      #expect(simd_distance(a.sim.state.items[0].position - a[0].position, d) < 2e-3 && abs(a.sim.state.projectiles[0].position.y - a[0].position.y - c) < 2e-3)
    }
    #expect(a.sim.state.items[0].position.y > 8.1)
    // It can be picked up there.
    a.look(0, at: a.sim.state.items[0].position)
    a.step()
    a.tap(0, .interact)
    #expect(a.sim.state.items.isEmpty && a.sim.state.elevators[0].calls == 0 && !a[0].liftTap)
  }

  /// Bots that get in by accident find the doors open again. Whoever ends up beside the cab in the shaft is put into it.
  @Test func nobodyIsTrapped() {
    let a = Self.arena([base(0, 0), base(0, 0)], stop: 1)
    a.edit(0) { $0.position.y = 0.2 }
    a.edit(1) { $0.position.y = 9 }
    a.step(2)
    #expect((0..<2).allSatisfy { abs(a[$0].position.y - 4.15) < 0.01 })
    a.step(400)
    #expect(Self.events(a).isEmpty)
    a.sim.debugEdit { $0.players[1].isBot = true }
    a.step(70)
    #expect(Self.events(a) == [.opening] && Self.lift(a).doors == 1)
  }

  @Test func doorsStopShots() {
    let a = Self.arena([base(0, -4), base(0, 0.2)], stop: 0)
    a.give(0, Arena.gun(.icicle))
    a.look(0, at: a.chest(1))
    a.step(30)
    a.tap(0, .fire)
    a.step(100)
    #expect(a[1].health == 100)
    a.sim.debugEdit { $0.elevators[0].calls = 1 }
    a.step(90)
    a.look(0, at: a.chest(1))
    a.step(1)
    a.tap(0, .fire)
    a.step(3)
    #expect(a[1].health < 40, "\(a[1].health)")
  }

  /// A client that knows the lift's decisions and its own inputs gets the same ride, also when it replays from somewhere in the middle.
  @Test func predictionAgreesInTheCab() {
    let host = Self.arena([base(0, 0)], stop: 0), client = CampusWorld.testWorld()
    var states: [(PlayerState, [ElevatorState])] = [], inputs: [PlayerInput] = [], g = SeededRandom(seed: 5)
    for k in 0..<900 {
      host.input(0) { n in
        n.yaw = g.float(-3, 3)
        n.move = SIMD2(g.float(-0.4, 0.4), g.float(-0.4, 0.4))
        n.buttons = k % 70 < 4 ? .jump : []
        n.slot = 0
        if k == 20 || k == 500 { n.buttons = .floor; n.slot = k == 20 ? 2 : 1 }
      }
      host.step()
      states.append((host[0], host.sim.state.elevators))
      inputs.append(host.sim.inputs[0])
    }
    #expect(Self.events(host).count { $0 == .arrived } == 2)
    var events: [GameEvent] = []
    for start in stride(from: 40, to: 880, by: 13) {
      var p = states[start].0
      client.collision.movers.elevatorStates = states[start].1
      for k in start + 1...min(start + 12, 899) {
        client.collision.movers.pose(tick: inputs[k].tick)
        _ = PlayerTick.step(&p, input: inputs[k], airship: AirshipState(), seed: 1, world: client.collision, events: &events)
        // The lift may decide something that the client does not know yet, but nothing that it feels at once.
        #expect(simd_distance(p.position, states[k].0.position) < (states[k].1 == states[start].1 ? 1e-5 : 0.03), "\(start) + \(k - start)")
      }
    }
  }

  @Test func savedMatchesGoOnInTheMiddleOfARide() throws {
    let a = Self.arena([base(0, 0)], stop: 0)
    a.input(0) { $0.slot = 2; $0.buttons = .floor }
    a.step(2)
    a.input(0) { $0.slot = 0; $0.buttons = [] }
    a.step(150)
    let saved = try JSONDecoder().decode(MatchState.self, from: JSONEncoder().encode(a.sim.state))
    let b = Simulation(world: .testWorld(), nav: nil, config: a.sim.config, resuming: saved)
    for _ in 0..<400 {
      a.step()
      b.step(inputs: a.inputs)
    }
    #expect(b.state.elevators == a.sim.state.elevators && b.state.players[0].position == a[0].position && abs(a[0].position.y - 8.15) < 1e-3)
  }

  /// Others in a cab or on a train are hit where they are seen: in the same place of the cab.
  @Test func olderPosesMoveWithTheCab() {
    let a = Self.arena([base(0, 0)], stop: 0)
    a.input(0) { $0.slot = 2; $0.buttons = .floor }
    a.step(2)
    a.input(0) { $0.slot = 0; $0.buttons = [] }
    while Self.lift(a).speed < 2.4 { a.step() }
    let past = a.sim.pose(of: a.ids[0], ticksAgo: 9.5)!
    #expect(abs(past.position.y - a[0].position.y) < 1e-3)
    let m = a.sim.collision.movers!, t = Double(a.sim.state.tick)
    #expect(abs(m.carried(a[0].position, from: t, to: t - 30).y - m.elevators[0].pose(a.sim.state.elevators[0], tick: a.sim.state.tick - 30).y) < 1e-3 && m.carried(Places.open, from: t, to: t - 30) == Places.open)
  }
}
