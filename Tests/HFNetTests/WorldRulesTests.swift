import Foundation
import HFCore
import simd
import Testing
@testable import HFNet
@testable import HFSim
@testable import HFWorld

/// Glass, lifts and trains, which every Mac works out for itself from a few numbers.
@Suite struct WorldRulesTests {
  typealias Places = CampusWorld.TestPlaces

  static func panes(_ e: [GameEvent]) -> [UInt32] { e.compactMap { if case .glassBroken(let p, _, _, _) = $0 { p } else { nil } } }

  /// Glass is gone for the shooter with the shot, for the others together with its pieces, and for a late guest from the start.
  @Test func glassBreaksForEverybody() throws {
    let world = CampusWorld.testWorld(), k = Places.glassHouse
    let door = try #require(world.doors.firstIndex { $0.isGlass }), d = world.doors[door]
    // Doors lead inwards.
    let outside = d.position - forward(yaw: d.yaw) * 5
    for c in RealMatchTests.networks {
      let p = RealMatchTests.scene(c, guests: 2) { s in
        s.players[1].position = SIMD3(k.x, 0, k.z - 7)
        s.players[1].slots[0] = ItemStack(.blizzard, rarity: .junior, loaded: 4000)
        s.players[2].position = SIMD3(k.x - 6, 0, k.z - 7)
      }
      let (a, b) = (p.guests[0], p.guests[1]), me = a.session.localID
      var target = SIMD3(k.x, 1.4, k.z - 2), ticks = 0, late = 0, early = 0, order: [Int] = []
      a.play = { _, p1 in
        ticks += 1
        var n = PlayerInput()
        (n.yaw, n.pitch) = RealMatchTests.aim(p1, at: target, a.world.collision)
        n.buttons = ticks % 60 == 59 ? [.aim, .fire] : .aim
        return n
      }
      a.watch = { s, new in
        // The shot, its glass and the hole in the picture belong to the same tick.
        guard new.contains(where: { RealMatchTests.isShot($0, by: me) }) else { late += Self.panes(new).count; return }
        order.append(Self.panes(new).count)
        for g in Self.panes(new) where g != CollisionWorld.noPane && !s.brokenPanes.contains(g) { early += 1 }
      }
      b.watch = { s, new in for g in Self.panes(new) where g != CollisionWorld.noPane && !s.brokenPanes.contains(g) { early += 1 } }
      p.run(3)
      #expect(order.first == 2 && p.host.state.brokenPanes.count == 2, "\(order), the host has \(p.host.state.brokenPanes)")

      // Now the glass of a door.
      p.edit { s in s.players[1].position = SIMD3(outside.x, d.position.y, outside.z) }
      p.run(1)
      target = d.position + SIMD3(0, 1.3, 0)
      p.run(4)
      a.play = nil
      p.run(1)
      #expect(p.host.state.doors[door].broken)
      let l = p.invite("Late")
      p.run(until: { l.session.stage == .match })
      p.run(1.5)
      let truth = p.host.state
      for g in [a, b, l] {
        #expect(g.session.state.brokenPanes.sorted() == truth.brokenPanes.sorted() && g.world.collision.brokenPanes.sorted() == truth.brokenPanes.sorted(), "\(g.name)")
        #expect(g.session.state.doors.map(\.broken) == truth.doors.map(\.broken) && g.world.collision.brokenDoors == p.guests[0].world.collision.brokenDoors, "\(g.name)")
      }
      let happened = Self.panes(p.hostEvents).sorted()
      #expect(happened.count > 2 && Self.panes(a.events).sorted() == happened && Self.panes(b.events).sorted() == happened && Self.panes(l.events).isEmpty, "\(happened)")
      #expect(late == 0 && early == 0)
      let s = a.session.prediction
      print("glass, latency \(c.latency): \(happened.count) broken, \(order.reduce(0, +)) shown with the shot, news in \(s.corrected) of \(s.compared), displaced \(s.displaced)")
    }
  }

  /// A window of a train has a number beyond those of the campus. It breaks at once for whoever shoots, and then for everybody.
  @Test func windowsOfTrainsBreakForEverybody() throws {
    for c in RealMatchTests.networks {
      let p = RealMatchTests.scene(c, guests: 2, trains: true) { s in s.players[1].slots[0] = ItemStack(.frostbite, rarity: .junior, loaded: 4000) }
      let (a, b) = (p.guests[0], p.guests[1]), there = try #require(p.match as? RealMatch).simulation.collision, movers = there.movers!
      p.run(until: { movers.cars.contains { $0.line == 0 && $0.index == 0 && $0.doors == 1 } })
      let car = try #require(movers.cars.first { $0.line == 0 && $0.index == 0 }), first = movers.firstPane(of: car)
      #expect(Int(first) >= there.panes.count)
      p.edit { s in s.players[1].position = SIMD3(car.position.x, 0.36, car.position.z + 4) }
      var ticks = 0
      a.play = { _, p1 in
        ticks += 1
        var n = PlayerInput()
        (n.yaw, n.pitch) = RealMatchTests.aim(p1, at: car.position + right(yaw: car.yaw) * 1.42 + forward(yaw: car.yaw) * 3 + SIMD3(0, 1.8, 0), a.world.collision)
        n.buttons = ticks > 60 && ticks % 30 == 29 ? [.aim, .fire] : .aim
        return n
      }
      p.run(3)
      a.play = nil
      p.run(1.5)
      #expect(p.host.state.brokenPanes == [first + 2], "\(p.host.state.brokenPanes), first \(first)")
      for g in [a, b] { #expect(g.session.state.brokenPanes == p.host.state.brokenPanes && g.world.collision.brokenPanes == p.host.state.brokenPanes && Self.panes(g.events) == [first + 2], "\(g.name)") }
    }
  }

  /// Whoever knows the seed knows where everything lies, at the start as well as later, and nobody has to wait for it.
  @Test func lootNeedsNoTransport() throws {
    for c in RealMatchTests.networks {
      let p = Party(c, guests: 1, players: 12, seed: 3, real: true), g = p.guests[0]
      p.start(seed: 77)
      let start = p.run(until: { g.session.state.items.count == p.host.state.items.count && g.session.state.containers.count == p.host.state.containers.count })
      #expect(p.host.state.items.count > 100 && zip(p.host.state.items, g.session.state.items).allSatisfy { $0.id == $1.id && $0.stack == $1.stack && simd_distance($0.position, $1.position) < 0.01 })
      // Most of it is gone when somebody joins late.
      p.edit { s in
        s.items.removeAll { $0.id % 3 != 0 }
        for i in s.containers.indices where i % 2 == 0 { s.containers[i].opened = true }
      }
      p.run(1)
      let l = p.invite("Late")
      p.run(until: { l.session.stage == .match })
      let late = p.run(until: { l.session.state.items.count == p.host.state.items.count && l.session.state.containers.map(\.opened) == p.host.state.containers.map(\.opened) })
      print("loot, latency \(c.latency): \(p.host.state.items.count) items known \(start) s after the first picture, \(late) s for somebody who comes later")
      #expect(start < 0.5 && late < 2.5)
    }
  }

  /// What breaks only on one Mac is whole again after a second.
  @Test func glassThatOnlyBrokeHereIsMended() {
    let p = RealMatchTests.scene(RealMatchTests.networks[1], guests: 1) { _ in }, g = p.guests[0]
    let door = g.world.doors.firstIndex { $0.hasGlass }!
    g.world.collision.breakPane(3)
    g.world.collision.breakDoor(door)
    p.run(0.1)
    #expect(g.session.state.brokenPanes == [3] && g.session.state.doors[door].broken)
    p.edit { $0.brokenPanes = [7] }
    p.run(2.5)
    #expect(g.session.state.brokenPanes == [7] && g.world.collision.brokenPanes == [7] && !g.world.collision.isPaneBroken(3))
    #expect(!g.session.state.doors[door].broken && g.world.collision.brokenDoors.isEmpty)
  }

  /// The key for a floor is down for one tick. If that tick comes late, the lift still has to go to this floor, not to the slot of a weapon.
  @Test func aLateFloorStaysTheSameFloor() {
    var b = InputBuffer(), n = PlayerInput()
    n.slot = 2
    n.tick = 10
    b.insert(n, done: 9)
    #expect(b.take(10).slot == 2 && b.take(11).buttons.isEmpty)
    n.tick = 11
    (n.buttons, n.slot) = ([.interact, .floor], 6)
    b.insert(n, done: 11)
    n.tick = 12
    (n.buttons, n.slot) = (.interact, 2)
    b.insert(n, done: 11)
    let i = b.take(12)
    #expect(i.buttons == [.interact, .floor] && i.slot == 6)
    n.tick = 13
    b.insert(n, done: 12)
    #expect(b.take(13).buttons == .interact && b.take(14).slot == 2)
    // The highest floor survives the wire.
    n.slot = 30
    #expect(PackedInput(n).input(tick: 13).slot == 30)
  }

  /// A ride from the ground to the roof: a tap for the next floor, then a key for a certain one.
  @Test func liftsCarryPeopleAndThings() {
    for c in RealMatchTests.networks {
      let p = RealMatchTests.scene(c, guests: 2) { s in
        s.elevators[0] = ElevatorState(at: 0)
        s.players[1].position = Places.tower
        s.players[2].position = Places.tower + SIMD3(0, 0, -6)
        s.items = [WorldItem(id: 70_000, stack: ItemStack(.pizzaSlice), position: Places.tower + SIMD3(0.4, 0, 0.3))]
        s.nextID = 70_001
      }
      let (a, b) = (p.guests[0], p.guests[1]), me = a.session.localID
      var ticks = 0, own: Float = 0, seen: Float = 0, thing: Float = 0, moving = 0
      a.play = { _, _ in
        ticks += 1
        var n = PlayerInput()
        if ticks < 6 { n.buttons = .interact }
        if (900..<920).contains(ticks) { n.buttons = .interact }
        if ticks == 910 { n.buttons.insert(.floor); n.slot = 2 }
        return n
      }
      func watch(_ g: Party.Guest, _ off: @escaping (Float, MatchState) -> Void) {
        g.watch = { s, _ in
          let e = g.world.collision.movers.elevator(0)
          guard e.speed != 0, s.elevators == p.host.state.elevators else { return }
          off(e.y, s)
        }
      }
      watch(a) { y, s in moving += 1; own = max(own, abs(s.player(me)!.position.y - y)) }
      watch(b) { y, s in
        seen = max(seen, abs(s.player(me)!.position.y - y))
        thing = max(thing, abs(s.items[0].position.y - y))
      }
      let before = a.session.prediction
      p.run(14)
      let first = p.host.state.players[1].position.y
      p.run(14)
      let second = p.host.state.players[1].position.y, s = a.session.prediction
      print("lift, latency \(c.latency): from \(Places.tower.y) to \(first) and \(second); \(moving) ticks on the way, own feet off by \(own) m, seen by the other \(seen) m, a thing \(thing) m; news in \(s.corrected - before.corrected), displaced \(s.displaced - before.displaced) of \(s.compared - before.compared), at most \(s.maxError) m")
      #expect(abs(first - 4.15) < 0.02 && abs(second - 8.15) < 0.02 && moving > 100)
      #expect(own < 0.06 && seen < 0.06 && thing < 0.06)
      #expect(abs(a.me!.position.y - second) < 0.02 && a.session.state.elevators == p.host.state.elevators && b.session.state.elevators == p.host.state.elevators)
      let rings: (GameEvent) -> Bool = { if case .elevator(0, .arrived, _) = $0 { true } else { false } }
      #expect(p.hostEvents.count(where: rings) == 2 && a.events.count(where: rings) == 2 && b.events.count(where: rings) == 2)
      let l = p.invite("Late")
      p.run(until: { l.session.stage == .match })
      p.run(0.5)
      #expect(l.session.state.elevators == p.host.state.elevators && l.world.collision.movers.elevator(0) == p.guests[0].world.collision.movers.elevator(0))
    }
  }

  /// One guest rides on a roof, another one stands in the way.
  @Test func trainsCarryAndKill() throws {
    for c in RealMatchTests.networks {
      let p = RealMatchTests.scene(c, guests: 3, trains: true) { _ in }
      let host = (p.match as! RealMatch).simulation, trains = host.world.trains, far = SIMD3<Float>(-20, 0.02, -3)
      func car() -> TrainCar? { host.collision.movers.cars.first { $0.line == 1 && $0.index == 1 && $0.position.x < 130 && $0.position.x > 100 } }
      p.run(until: { car() != nil && host.state.tick % 2 == 0 }, atMost: 60)
      let id = try #require(car()).id
      p.edit { s in
        let c = trains.cars(at: TrainSchedule.time(tick: s.tick)).first { $0.id == id }!
        s.players[1].position = c.position + SIMD3(1, c.top, 0.2)
        s.players[2].position = far
      }
      let (a, b, w) = (p.guests[0], p.guests[1], p.guests[2]), rider = a.session.localID, victim = b.session.localID
      p.run(0.7)
      // On one Mac after the other: where the rider is on the car, in the car's own frame.
      func spot(_ g: Party.Guest) -> SIMD3<Float>? { g.world.collision.movers.cars.first { $0.id == id }.map { $0.local(g.session.state.player(rider)!.position) } }
      let start = try #require(host.collision.movers.cars.first { $0.id == id }).local(host.state.players[1].position)
      var own: Float = 0, seen: Float = 0, ticks = 0
      a.watch = { _, _ in if let q = spot(a) { own = max(own, simd_distance(q, start)) } }
      w.watch = { _, _ in if let q = spot(w) { seen = max(seen, simd_distance(q, start)); ticks += 1 } }
      let before = a.session.prediction
      p.run(5)
      a.watch = nil
      w.watch = nil
      let s = a.session.prediction
      p.run(until: { !host.state.players[2].isAlive }, atMost: 70)
      p.run(2)
      print("train, latency \(c.latency): \(ticks) ticks on the roof, own place off by \(own) m, seen by another \(seen) m, displaced \(s.displaced - before.displaced) of \(s.compared - before.compared)")
      #expect(ticks > 200 && own < 0.03 && seen < 0.03)
      #expect(host.state.players[2].cause == .train)
      for g in [a, b, w] {
        #expect(g.session.state.player(victim)?.cause == .train && g.events.contains { if case .eliminated(victim, _, _, _) = $0 { true } else { false } }, "\(g.name)")
      }
      let horns = b.events.count { if case .trainHorn(1, _, victim, _) = $0 { true } else { false } }
      #expect(horns > 0 && horns == p.hostEvents.count { if case .trainHorn(1, _, victim, _) = $0 { true } else { false } })
    }
  }
}
