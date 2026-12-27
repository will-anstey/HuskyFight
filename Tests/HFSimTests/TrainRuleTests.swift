import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct TrainRuleTests {
  static func arena(_ p: [SIMD3<Float>]) -> Arena { Arena(p, world: .testWorld(trains: true)) }

  @Test func clocksAgree() { #expect(TrainSchedule.ticksPerSecond == Double(tickRate)) }

  @Test func whoeverStandsOnTheTrackIsWarnedAndRunOver() {
    let north = SIMD3<Float>(-20, 0.02, -3), south = SIMD3<Float>(-60, 0.02, 3)
    let a = Self.arena([north, Places.open + SIMD3(5, 0, 0), Places.open])
    a.edit(0) { $0.position = Places.open - SIMD3(5, 0, 0) }
    func wait(_ p: SIMD3<Float>) { while (a.sim.world.trains.nextTrain(at: p, time: TrainSchedule.time(tick: a.sim.state.tick))?.arrives ?? 0) < 8 { a.step() } }
    wait(north)
    a.edit(0) { $0.position = north }
    var horns: [Float] = []
    for _ in 0..<60 * 60 where a[0].isAlive {
      a.step()
      for e in a.latest { if case .trainHorn(_, let at, let p, let s) = e, p == a.ids[0] { horns.append(s); #expect(at.x > -20 && abs(at.z + 3) < 0.01) } }
    }
    #expect(!a[0].isAlive && a[0].cause == .train && a[0].placement == 3, "\(a[0].cause), place \(a[0].placement)")
    #expect(horns.count >= 2 && horns[0] > 4.4 && horns.last! < horns[0], "\(horns)")
    #expect(a.sim.state.players[1].isAlive)
    wait(south)
    a.edit(1) { $0.position = south }
    a.step(60 * 60)
    #expect(!a[1].isAlive && a[1].cause == .train && a[1].eliminatedBy == .none && a.sim.state.winner == a.ids[2])
    // The credit of whoever hurt them shortly before depends on the time, as with falls.
    let b = Self.arena([SIMD3(60, 0.02, -3), Places.open, Places.open + SIMD3(5, 0, 0)])
    while (b.sim.world.trains.nextTrain(at: b[0].position, time: TrainSchedule.time(tick: b.sim.state.tick))?.arrives ?? 0) > 3 { b.step() }
    b.sim.hurt(0, 10, by: b.ids[1], kind: .blizzard, at: .zero)
    b.step(60 * 5)
    #expect(b[0].cause == .train && b[0].eliminatedBy == b.ids[1] && b[1].eliminations == 1)
  }

  @Test func besideTheTrackIsSafe() {
    let a = Self.arena([SIMD3(60, 0.02, -5.1), SIMD3(20, 0.02, 0), SIMD3(-10, 0.36, 5)])
    a.step(60 * 100)
    #expect((0..<3).allSatisfy { a[$0].isAlive } && !a.events.contains { if case .trainHorn = $0 { true } else { false } })
  }

  @Test func aStandingTrainIsAWall() {
    let a = Self.arena([SIMD3(-10, 0.36, 5.2)])
    while !a.sim.collision.movers.cars.contains(where: { $0.line == 0 && $0.doors == 1 }) { a.step() }
    a.input(0) { $0.move = SIMD2(0, 1) }
    a.step(60)
    #expect(a[0].isAlive && a[0].position.z > 4.5, "\(a[0].position)")
  }

  @Test func fistsRoundsAndBlastsBreakTheirWindows() throws {
    let w = CampusWorld.testWorld(trains: true, glass: CampusWorld.testGlass), a = Arena([SIMD3(-10, 0.36, 7)], world: w), c = a.sim.collision
    while !c.movers.cars.contains(where: { $0.line == 0 && $0.doors == 1 }) { a.step() }
    let car = try #require(c.movers.cars.first { $0.line == 0 && $0.index == 0 }), first = c.movers.firstPane(of: car)
    // The platform lies to its right, and its panes 2 and 3 are on that side.
    a.edit(0) { $0.position = SIMD3(car.world(SIMD3(0, 0, -3)).x, 0.36, car.position.z + 2.1); $0.mode = .grounded }
    a.look(0, at: car.world(SIMD3(1.42, 1.8, -3)))
    a.step(5)
    a.tap(0, .fire)
    a.step(40)
    #expect(a.sim.state.brokenPanes == [first + 2], "\(a.sim.state.brokenPanes), first \(first)")
    #expect(a.events.contains { if case .glassBroken(let p, let at, let n, _) = $0 { p == first + 2 && simd_distance(at, car.world(SIMD3(1.42, 1.8, -3))) < 0.01 && n.z > 0.99 } else { false } })
    a.give(0, Arena.gun(.frostbite))
    a.edit(0) { $0.position = SIMD3(car.world(SIMD3(0, 0, 1)).x, 0.36, car.position.z + 4) }
    a.look(0, at: car.world(SIMD3(1.42, 1.8, 3)))
    a.step(40)
    #expect(c.movers.cars.contains { $0.line == 0 && $0.index == 0 && $0.speed == 0 })
    a.look(0, at: car.world(SIMD3(1.42, 1.8, 3)))
    a.tap(0, .fire)
    a.step(5)
    #expect(a.sim.state.brokenPanes == [first + 2, first + 3], "\(a.sim.state.brokenPanes), first \(first)")
    // A blast on the other side, at a train that moves.
    while !c.movers.cars.contains(where: { $0.line == 1 && abs($0.position.x) < 60 && $0.speed > 5 }) { a.step() }
    let fast = try #require(c.movers.cars.first { $0.line == 1 && abs($0.position.x) < 60 }), before = a.sim.state.brokenPanes.count
    a.sim.debugEdit { s in
      var q = Projectile(id: 900, kind: .slushBomb, owner: a.ids[0], position: fast.world(SIMD3(2.5, 1.5, 0)), velocity: .zero)
      q.fuse = 0.01
      s.projectiles = [q]
    }
    a.step(3)
    let more = a.sim.state.brokenPanes[before...].map { Int($0) - Int(c.movers.firstPane(of: fast)) }.sorted()
    #expect(more == [2, 3], "\(more)")
    #expect(a.sim.state.brokenPanes == c.brokenPanes)
  }

  /// On the roof from the platform to full speed: nobody slides, and a jump comes down on the same car.
  @Test func roofsCarryPeople() throws {
    let a = Self.arena([Places.open])
    while !a.sim.collision.movers.cars.contains(where: { $0.line == 0 && $0.doors == 1 }) { a.step() }
    let car = try #require(a.sim.collision.movers.cars.first { $0.line == 0 && $0.doors == 1 })
    a.edit(0) { $0.position = car.position + SIMD3(2, car.top, 0.3); $0.mode = .grounded }
    a.step(10)
    func here() -> TrainCar { a.sim.collision.movers.cars.first { $0.id == car.id }! }
    let spot = here().local(a[0].position)
    while here().speed == 0 { a.step() }
    #expect(here().local(a[0].position) == spot)
    var worst: Float = 0, fastest: Float = 0
    for _ in 0..<60 * 13 {
      a.step()
      worst = max(worst, simd_distance(here().local(a[0].position), spot))
      fastest = max(fastest, here().speed)
    }
    #expect(fastest > 8 && worst < 0.02 && a[0].isAlive && a[0].mode == .grounded, "slid by \(worst) at \(fastest)")
    a.tap(0, .jump)
    var high: Float = 0
    a.step(50) { high = max(high, a[0].position.y - car.top) }
    let after = here().local(a[0].position)
    #expect(high > 0.9 && a[0].isAlive && a[0].mode == .grounded && abs(after.y - car.top) < 0.05 && abs(after.z - spot.z) < 1.2, "\(spot) then \(after)")
  }

  /// A client that knows only the tick sees the same trains and moves in the same way on them.
  @Test func predictionAgreesOnTheRoof() {
    let host = CampusWorld.testWorld(trains: true), client = CampusWorld.testWorld(trains: true)
    var tick = UInt32(60 * 24)
    while !host.trains.cars(at: TrainSchedule.time(tick: tick)).contains(where: { $0.line == 0 && $0.speed > 3 }) { tick += 1 }
    let car = host.trains.cars(at: TrainSchedule.time(tick: tick)).first { $0.line == 0 && $0.speed > 3 }!
    var p = PlayerState(id: PlayerID(rawValue: 0), name: "", skin: "", isBot: false)
    p.mode = .grounded
    p.position = car.position + SIMD3(0, car.top, 0)
    var states = [p], events: [GameEvent] = [], g = SeededRandom(seed: 2), inputs: [PlayerInput] = []
    for k in 1...600 {
      var n = PlayerInput()
      n.tick = tick + UInt32(k)
      n.yaw = g.float(-3, 3)
      n.move = SIMD2(g.float(-0.3, 0.3), g.float(-0.3, 0.3))
      n.buttons = k % 90 == 0 ? .jump : []
      inputs.append(n)
      host.collision.movers.pose(tick: n.tick)
      _ = PlayerTick.step(&p, input: n, airship: AirshipState(), seed: 1, world: host.collision, events: &events)
      states.append(p)
    }
    #expect(simd_distance(p.position, car.position) > 40)
    // The client replays a second at a time, starting anywhere.
    for start in [500, 100, 300] {
      var q = states[start]
      for k in start..<start + 60 {
        client.collision.movers.pose(tick: inputs[k].tick)
        _ = PlayerTick.step(&q, input: inputs[k], airship: AirshipState(), seed: 1, world: client.collision, events: &events)
      }
      #expect(q == states[start + 60])
    }
  }
}
