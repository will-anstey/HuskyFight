import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct GlassRuleTests {
  /// South of the glass house, looking north through its middle panes.
  static let south = Places.glassHouse + SIMD3(0, 0, 3.2)
  static func broken(_ a: Arena) -> Int { a.events.count { if case .glassBroken = $0 { true } else { false } } }

  @Test func fistsAndSticksBreakWhatTheyReach() {
    for stick in [false, true] {
      let a = Arena([Self.south])
      if stick { a.give(0, Arena.gun(.hockeyStick)) }
      a.step(60)
      a.tap(0, .fire)
      a.step(40)
      #expect(Self.broken(a) == 1 && a.sim.state.brokenPanes.count == 1 && a.sim.state.brokenPanes == a.sim.collision.brokenPanes)
      // Too far away.
      let b = Arena([Self.south + SIMD3(0, 0, 1.4)])
      if stick { b.give(0, Arena.gun(.hockeyStick)) }
      b.step(60)
      b.tap(0, .fire)
      b.step(40)
      #expect(Self.broken(b) == 0)
    }
    // A window with a sill, from inside a room.
    let c = Arena([Places.inside(0, 0, 0, -6.9)])
    c.tap(0, .fire)
    c.step(40)
    #expect(Self.broken(c) == 1)
  }

  @Test func everyRoundGoesThroughTheHole() {
    for k in [ItemKind.frostbite, .flurry, .blizzard, .snowblower, .slapshot, .icicle] {
      let a = Arena([Places.glassHouse + SIMD3(0, 0, 6), Places.glassHouse + SIMD3(0, 0, 0.5)])
      a.give(0, Arena.gun(k))
      a.hold(0, .aim, 60)
      a.look(0, at: a.chest(1))
      a.step(30)
      a.tap(0, .fire)
      a.step(50)
      let first = a.damage(to: 1).reduce(0) { $0 + $1.amount }
      // Only an icicle goes on through people as well.
      #expect(a.sim.state.brokenPanes.count == (k == .icicle ? 2 : 1) && first > 0, "\(k): \(a.sim.state.brokenPanes.count) panes, damage \(first)")
      // The second one meets no glass.
      a.events = []
      a.look(0, at: a.chest(1))
      a.step(60)
      a.look(0, at: a.chest(1))
      a.tap(0, .fire)
      a.step(50)
      let second = a.damage(to: 1).reduce(0) { $0 + $1.amount }
      // Stray pellets may reach the pane at the back.
      #expect(k == .snowblower ? second >= first * 0.7 : Self.broken(a) == 0 && second >= first * 0.99, "\(k): \(first), then \(second)")
    }
  }

  /// A car at Places.open: a box for the body, one for the cabin, and four windows on it.
  static func withCar() -> CampusWorld {
    var parts = CampusWorld.testParts()
    let o = Places.open
    func add(_ g: inout CollisionBuilder) {
      g.addBox(center: o + SIMD3(0, 0.56, 0), half: SIMD3(0.87, 0.37, 2.3), surface: .metal)
      g.addBox(center: o + SIMD3(0, 1.17, 0.45), half: SIMD3(0.64, 0.24, 0.95), surface: .metal)
      let lean = simd_normalize(SIMD3<Float>(0, 0.89, -0.46)), rear = SIMD3<Float>(0, lean.y, -lean.z)
      g.addPane(GlassPane(center: o + SIMD3(0, 1.17, -0.46), u: SIMD3(-1, 0, 0), v: simd_cross(lean, SIMD3(-1, 0, 0)), halfWidth: 0.55, halfHeight: 0.42, cover: 0.24))
      g.addPane(GlassPane(center: o + SIMD3(0, 1.17, 1.5), u: SIMD3(1, 0, 0), v: simd_cross(rear, SIMD3(1, 0, 0)), halfWidth: 0.55, halfHeight: 0.32, cover: 0.2))
      g.addPane(GlassPane(center: o + SIMD3(0.7, 1.17, 0.4), u: SIMD3(0, 0, -1), v: worldUp, halfWidth: 0.8, halfHeight: 0.18, cover: 0.01))
      g.addPane(GlassPane(center: o + SIMD3(-0.7, 1.17, 0.4), u: SIMD3(0, 0, 1), v: worldUp, halfWidth: 0.8, halfHeight: 0.18, cover: 0.01))
    }
    add(&parts[0].geometry)
    return CampusWorld(manifest: CampusWorld.testWorld().manifest, parts: parts)
  }

  @Test func windowsOfACarBreakToo() {
    let o = Places.open, w = Self.withCar(), first = w.chunks[0].panes.upperBound - 4
    #expect(w.collision.panes[first...(first + 3)].allSatisfy { $0.cover > 0 })
    func pane(_ a: Arena) -> [Int] { a.sim.state.brokenPanes.map { Int($0) - first }.sorted() }
    // Fists and sticks, from every side.
    for stick in [false, true] {
      for (k, from) in [(0, SIMD3<Float>(0.2, 0, -2.75)), (1, SIMD3(-0.2, 0, 2.75)), (2, SIMD3(1.35, 0, 0.3)), (3, SIMD3(-1.35, 0, 0.3))] where k > 1 {
        let a = Arena([o + from], world: w)
        if stick { a.give(0, Arena.gun(.hockeyStick)) }
        a.step(60)
        a.look(0, at: w.collision.panes[first + k].center)
        a.tap(0, .fire)
        a.step(40)
        #expect(pane(a) == [k] && Self.broken(a) == 1, "side \(k), stick \(stick): \(pane(a))")
      }
    }
    // Rounds that hit at once, rounds that fly, and a blast beside it. The far side stays whole.
    for kind in [ItemKind.frostbite, .flurry, .blizzard, .slapshot, .icicle] {
      for (k, from) in [(0, SIMD3<Float>(0.2, 0, -9)), (1, SIMD3(-0.2, 0, 9)), (2, SIMD3(8, 0, 1)), (3, SIMD3(-8, 0, 1))] {
        let a = Arena([o + from], world: w)
        a.give(0, Arena.gun(kind))
        a.hold(0, .aim, 60)
        a.look(0, at: w.collision.panes[first + k].center)
        a.step(30)
        a.tap(0, .fire)
        a.step(60)
        #expect(pane(a) == [k], "\(kind) from side \(k): \(pane(a))")
      }
    }
    let b = Arena([o + SIMD3(0, 0, 20)], world: w)
    b.sim.debugEdit { s in
      var q = Projectile(id: 900, kind: .slushBomb, owner: b.ids[0], position: o + SIMD3(2, 0.8, 0.4), velocity: .zero)
      q.fuse = 0.05
      s.projectiles = [q]
    }
    b.step(30)
    #expect(pane(b).contains(2) && !pane(b).contains(3), "\(pane(b))")
    // Whoever runs into a car gets nowhere, with or without its windows.
    let r = Arena([o + SIMD3(7, 0, 0.4)], world: w)
    r.input(0) { $0.move = SIMD2(0, 1); $0.yaw = -.pi / 2; $0.buttons = .sprint }
    r.step(120)
    #expect(pane(r).isEmpty && r[0].position.x > o.x + 0.8, "\(r[0].position)")
  }

  /// Panes behind somebody who is hit stay whole.
  @Test func roundsStopAtPeople() {
    let a = Arena([Places.glassHouse + SIMD3(0, 0, 1), Places.glassHouse + SIMD3(0, 0, -1.2)])
    a.give(0, Arena.gun(.blizzard))
    a.hold(0, .aim, 60)
    a.look(0, at: a.chest(1))
    a.step(20)
    a.tap(0, .fire)
    a.step(5)
    #expect(a.damage(to: 1).count == 1 && a.sim.state.brokenPanes.isEmpty)
  }

  @Test func thrownThingsFlyThroughAndBlastsBreakAllAround() {
    let a = Arena([Places.glassHouse + SIMD3(0, 0, 7)])
    a.give(0, ItemStack(.slushBomb, count: 2))
    a.step(60)
    a.look(0, at: Places.glassHouse + SIMD3(0, 0.4, 0))
    a.tap(0, .fire)
    a.step(150)
    // It burst inside, after the pane in front: every pane of the house is within its 4.2 m.
    #expect(a.events.contains { if case .explosion(let p, .slushBomb, _) = $0 { abs(p.z - Places.glassHouse.z) < 2.6 } else { false } }, "\(a.events)")
    #expect(a.sim.state.brokenPanes.count >= 7, "\(a.sim.state.brokenPanes.count)")
    // Walls protect glass: a blast in the corridor leaves the windows of the rooms alone.
    let b = Arena([Places.inside(0, 9, 0, 0)])
    b.sim.debugEdit { s in
      var q = Projectile(id: 900, kind: .slushBomb, owner: b.ids[0], position: Places.inside(0, 0, 0, -0.6) + SIMD3(0, 1, 0), velocity: SIMD3(0, -1, 0))
      q.fuse = 0.05
      s.projectiles = [q]
    }
    b.step(30)
    #expect(b.events.contains { if case .explosion = $0 { true } else { false } } && Self.broken(b) == 0)
  }

  @Test func runnersCrashThroughAndWalkersDoNot() {
    func go(_ buttons: Buttons, yaw: Float = 0, from: SIMD3<Float> = Places.glassHouse + SIMD3(0, 0, 8), ticks: Int = 100) -> Arena {
      let a = Arena([from])
      a.input(0) { $0.move = SIMD2(0, 1); $0.yaw = yaw; $0.buttons = buttons }
      a.step(ticks)
      return a
    }
    let run = go(.sprint), walk = go([])
    #expect(run.sim.state.brokenPanes.count == 2 && run[0].position.z < Places.glassHouse.z - 2.5, "\(run[0].position)")
    #expect(walk.sim.state.brokenPanes.isEmpty && walk[0].position.z > Places.glassHouse.z + 2.2)
    // Nobody loses speed or stumbles on the way.
    var slowest: Float = 10
    let again = Arena([Places.glassHouse + SIMD3(0, 0, 8)])
    again.input(0) { $0.move = SIMD2(0, 1); $0.buttons = .sprint }
    again.step(40)
    again.step(60) { slowest = min(slowest, simd_length(again[0].velocity)) }
    #expect(slowest > 7.2, "\(slowest)")
    // Along the glass at a shallow angle it holds.
    let along = go(.sprint, yaw: -.pi / 2 + 0.3, from: Places.glassHouse + SIMD3(3.3, 0, 2.5), ticks: 50)
    #expect(along.sim.state.brokenPanes.isEmpty && along[0].position.z > Places.glassHouse.z + 2.2)
  }

  @Test func bodiesFallThroughGlassRoofs() {
    let a = Arena([Places.glassHouse + SIMD3(0.2, 9, 0)])
    a.edit(0) { $0.mode = .airborne; $0.motor.peakHeight = 9 }
    a.step(120)
    #expect(a.sim.state.brokenPanes.count == 1 && a[0].position.y < 0.05 && a[0].mode == .grounded)
    // From half a metre it carries them.
    let b = Arena([Places.glassHouse + SIMD3(0.2, 3.3, 0)])
    b.edit(0) { $0.mode = .airborne }
    b.step(60)
    #expect(b.sim.state.brokenPanes.isEmpty && abs(b[0].position.y - 2.8) < 0.02)
    // Shot away under their feet.
    b.sim.collision.breakPane(b.sim.collision.panes(near: b[0].position, radius: 0.1)[0])
    b.step(60)
    #expect(b[0].position.y < 0.05 && b.sim.state.brokenPanes.count == 1)
  }

  @Test func glassDoors() throws {
    let a = Arena([Places.inside(0, -14.5, 0, 0)]), w = a.sim.world
    let k = try #require(w.doors.firstIndex { $0.prefab == "door_glass_double" && simd_distance($0.position, a[0].position) < 4 })
    a.input(0) { $0.yaw = w.doors[k].yaw; $0.move = SIMD2(0, 1); $0.buttons = .sprint }
    a.edit(0) { $0.position = w.doors[k].position - forward(yaw: w.doors[k].yaw) * 4.5; $0.position.y = 0.01 }
    a.step(80)
    #expect(a.sim.state.doors[k].broken && a.sim.state.doors[k].angle == 0 && a.sim.state.brokenPanes.isEmpty)
    #expect(simd_dot(a[0].position - w.doors[k].position, forward(yaw: w.doors[k].yaw)) > 1.5, "\(a[0].position)")
    #expect(a.events.contains { if case .glassBroken(CollisionWorld.noPane, _, _, _) = $0 { true } else { false } })
    // Nothing left to open.
    a.input(0) { $0.move = .zero; $0.buttons = [] }
    a.edit(0) { $0.position = w.doors[k].position - forward(yaw: w.doors[k].yaw) * 1; $0.position.y = 0.01 }
    a.step(2)
    #expect(a.sim.interaction(for: a.ids[0]) == nil)
  }

  @Test func newMatchesStartWithWholeGlassAndSavedOnesWithout() {
    let w = CampusWorld.testWorld()
    let a = Arena([Self.south], world: w)
    a.tap(0, .fire)
    a.step(40)
    let door = w.doors.firstIndex { $0.isGlass }!
    w.collision.breakDoor(door)
    a.step()
    let saved = a.sim.state
    #expect(saved.brokenPanes.count == 1 && saved.doors[door].broken)
    let b = Simulation(world: w, nav: nil, config: a.sim.config)
    #expect(w.collision.brokenPanes.isEmpty && b.state.brokenPanes.isEmpty && w.collision.brokenDoors.isEmpty && b.step(inputs: [:]).isEmpty)
    _ = Simulation(world: w, nav: nil, config: a.sim.config, resuming: saved)
    #expect(w.collision.brokenPanes == saved.brokenPanes && w.collision.brokenDoors == [door])
  }

  /// A client predicts its own crash and goes the same way as the host, also when it replays old inputs after the glass is gone.
  @Test func predictionAgreesWithTheHost() {
    let host = CampusWorld.testWorld().collision, client = CampusWorld.testWorld().collision
    var p = PlayerState(id: PlayerID(rawValue: 0), name: "", skin: "", isBot: false)
    p.mode = .grounded
    p.position = Places.glassHouse + SIMD3(0.4, 0, 6)
    var q = p, states: [PlayerState] = [], inputs: [PlayerInput] = [], events: [GameEvent] = [], mine: [GameEvent] = []
    for t in 0..<120 {
      var n = PlayerInput()
      n.tick = UInt32(t)
      n.move = SIMD2(0.2, 1)
      n.buttons = .sprint
      inputs.append(n)
      _ = PlayerTick.step(&p, input: n, airship: AirshipState(), seed: 1, world: host, events: &events)
      states.append(p)
      _ = PlayerTick.step(&q, input: n, airship: AirshipState(), seed: 1, world: client, events: &mine)
      #expect(p == q)
    }
    #expect(host.brokenPanes.count >= 2 && client.brokenPanes == host.brokenPanes)
    mine = []
    q = states[20]
    for t in 21..<120 { _ = PlayerTick.step(&q, input: inputs[t], airship: AirshipState(), seed: 1, world: client, events: &mine) }
    #expect(q == p && !mine.contains { if case .glassBroken = $0 { true } else { false } })
  }
}
