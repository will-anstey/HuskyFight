import Foundation
import HFCore
import HFWorld
import simd
import Testing
@testable import HFNet
@testable import HFSim

/// The network together with the whole simulation.
@Suite struct RealMatchTests {
  static let networks = [LinkConditions(latency: 0.002, jitter: 0.002), SessionTests.badNetwork]

  /// The host and one guest face each other on the empty road, the guest with a weapon and all the ammunition in the world.
  static func duel(_ c: LinkConditions, _ weapon: ItemKind, distance: Float, seed: UInt64 = 1) -> Party {
    scene(c, guests: 1, seed: seed) { s in
      for i in s.players.indices {
        s.players[i].position = SIMD3(i == 0 ? distance / 2 : -distance / 2, 0, 0)
        // Whoever is hit survives it.
        s.players[i].health = 60_000
      }
      s.players[1].slots[0] = ItemStack(weapon, rarity: .junior, loaded: 4000)
    }
  }

  /// A match without bots, loot and airship, in which `edit` puts everybody in place.
  static func scene(_ c: LinkConditions, guests: Int, trains: Bool = false, seed: UInt64 = 1, _ edit: @escaping (inout MatchState) -> Void) -> Party {
    let p = Party(c, players: guests + 1, seed: seed, real: true, trains: trains)
    // One after the other, so that they are players 1, 2 and so on.
    for i in 1...guests { let g = p.invite("Guest \(i)"); p.run(until: { g.session.stage == .lobby }) }
    p.start()
    p.edit { s in
      s.phase = .playing
      s.airship.active = false
      s.storm.timer = 10_000
      s.items = []
      for i in s.players.indices {
        s.players[i].mode = .grounded
        s.players[i].velocity = .zero
        s.players[i].position = CampusWorld.TestPlaces.open + SIMD3(Float(i) * 2, 0, 0)
      }
      edit(&s)
    }
    p.run(1.5)
    return p
  }

  /// Where to look so that the crosshair is on a point. The camera looks past the head, not out of it.
  static func aim(_ p: PlayerState, at q: SIMD3<Float>, _ w: CollisionWorld) -> (yaw: Float, pitch: Float) {
    var look = (yaw: p.yaw, pitch: p.pitch)
    for _ in 0..<4 {
      let l = yawPitch(of: q - CameraRig.thirdPerson(feet: p.position, state: p, yaw: look.yaw, pitch: look.pitch, world: w).pivot)
      look = (wrapAngle(l.yaw - p.recoil.x), l.pitch - p.recoil.y)
    }
    return look
  }

  static func isShot(_ e: GameEvent, by id: PlayerID) -> Bool { if case .shot(let p, _, _, _) = e { p == id } else { false } }

  /// Whoever has the crosshair on somebody hits, however late the picture is, and sees the shot at once.
  @Test func shotsHitWhatTheShooterSees() {
    for c in Self.networks {
      let p = Self.duel(c, .blizzard, distance: 18), g = p.guests[0], me = g.session.localID
      var side: Float = 1
      p.hostPlay = { s in
        if abs(s.players[0].position.z) > 5 { side = s.players[0].position.z > 0 ? -1 : 1 }
        var n = PlayerInput()
        n.yaw = yawPitch(of: SIMD3(0, 0, side)).yaw
        n.move.y = 1
        n.buttons = .sprint
        return n
      }
      p.run(2)
      let before = p.hostEvents.count
      var ticks = 0, presses = 0, shown = 0, late: [Float] = [], isPressed = false
      g.play = { s, p1 in
        ticks += 1
        var n = PlayerInput()
        (n.yaw, n.pitch) = Self.aim(p1, at: s.players[0].position + SIMD3(0, 1.1, 0), g.world.collision)
        n.buttons = .aim
        isPressed = ticks % 40 == 39
        if isPressed { n.buttons.insert(.fire); presses += 1 }
        late.append(simd_distance(s.players[0].position, p.host.state.players[0].position))
        return n
      }
      g.watch = { _, new in if isPressed { isPressed = false; if new.contains(where: { Self.isShot($0, by: me) }) { shown += 1 } } }
      p.run(40)
      g.play = nil
      p.run(1)
      func hits(_ e: some Sequence<GameEvent>) -> Int { e.count { if case .damage(_, me, _, _, _, _) = $0 { true } else { false } } }
      let happened = p.hostEvents.dropFirst(before), fired = happened.count { Self.isShot($0, by: me) }
      print("duel, latency \(c.latency): \(presses) shots, \(shown) shown at once, \(fired) on the host, \(hits(happened)) hits; the picture was \(late.reduce(0, +) / Float(late.count)) m behind, lead \(g.session.prediction.lead), others \(g.session.prediction.delay) ticks late")
      #expect(presses > 50 && shown == presses && fired == presses)
      #expect(hits(happened) * 10 >= presses * 9)
      #expect(hits(g.events) == hits(happened))
      #expect(g.events.count { Self.isShot($0, by: me) } == presses, "none twice")
    }
  }

  /// One's own puck leaves at once and does not jump when the host's version of it arrives.
  @Test func anOwnPuckFliesSmoothly() {
    for c in Self.networks {
      let p = Self.duel(c, .slapshot, distance: 200), g = p.guests[0], me = g.session.localID
      var ticks = 0, way: [(tick: UInt32, at: [SIMD3<Float>])] = []
      g.play = { _, p1 in
        ticks += 1
        var n = PlayerInput()
        n.yaw = yawPitch(of: SIMD3(1, 0, 0)).yaw
        n.pitch = 0.05
        if ticks == 5 { n.buttons = .fire }
        return n
      }
      g.watch = { s, _ in if ticks >= 5 { way.append((s.tick, s.projectiles.filter { $0.owner == me }.map(\.position))) } }
      p.run(1)
      let flight = way.prefix { !$0.at.isEmpty }
      // Now and then the client takes no step or two at once, to stay as far ahead of the host as it has to.
      let steps = zip(flight, flight.dropFirst()).map { (ticks: Float($1.tick - $0.tick), length: simd_distance($0.at[0], $1.at[0])) }
      let single = steps.filter { $0.ticks == 1 }.map(\.length)
      print("puck, latency \(c.latency): shown for \(flight.count) ticks, \(single.count) single steps of \(single.min() ?? 0) to \(single.max() ?? 0) m")
      #expect(flight.count > 40 && flight.allSatisfy { $0.at.count == 1 } && single.count > 40)
      #expect(steps.allSatisfy { abs($0.length - 1.367 * $0.ticks) < 0.02 })
    }
  }

  @Test func aCompleteMatch() {
    for (i, c) in Self.networks.enumerated() {
      let p = Party(c, guests: 3, players: 24, seed: UInt64(i + 2), real: true, pace: 12)
      p.start(seed: UInt64(i + 4))
      p.hostWalk = Wanderer(1, grabs: true)
      for (k, g) in p.guests.enumerated() { g.walk = Wanderer(UInt64(k + 30), grabs: true) }
      // A rest in the middle, to compare what everybody carries. It is longer than any reload or snack.
      p.run(until: { p.host.state.phase == .playing }, atMost: 60)
      (p.match as! RealMatch).edit = { s in
        var g = SeededRandom(seed: 3)
        for i in s.players.indices {
          s.players[i].slots = [.blizzard, .slapshot, .snowblower, .slushBomb, .pizzaSlice].map { ItemStack($0, rarity: .junior, count: 1 + g.int(3), loaded: 4) }
          s.players[i].reserve = (0..<5).map { _ in g.int(40) }
        }
      }
      p.run(12)
      let walks = p.guests.map(\.walk)
      p.settle(5)
      let full = p.host.state.players.reduce(0) { $0 + $1.slots.count { !$0.isEmpty } }
      #expect(full > 40)
      for g in p.guests { #expect(zip(p.host.state.players, g.session.state.players).allSatisfy { $0.slots == $1.slots && $0.reserve == $1.reserve && $0.armorKind == $1.armorKind }, "\(g.name): inventories") }
      p.match!.isFrozen = false
      p.hostWalk = Wanderer(2, grabs: true)
      for (g, w) in zip(p.guests, walks) { g.walk = w }
      let t = p.run(until: { p.host.state.phase == .finished }, atMost: 300)
      let s = p.guests.map { $0.session.prediction }
      p.settle(6)
      let truth = SessionTests.eliminations(p.hostEvents)
      print("real match, latency \(c.latency): \(t) s to the end, \(truth.count) eliminations, \(p.host.state.items.count) items, \(full) carried at half-time")
      #expect(truth.count >= 20)
      for (g, s) in zip(p.guests, s) {
        SessionTests.compare(p, g)
        #expect(SessionTests.eliminations(g.events).sorted() == truth.sorted())
        #expect(g.events.contains { if case .victory(let w) = $0 { w == p.host.state.winner } else { false } })
        let e = g.otherError.sorted()
        print("  \(g.name): news in \(s.corrected) of \(s.compared), displaced in \(s.displaced), error mean \(s.meanError) max \(s.maxError) m; others off by median \(e[e.count / 2]) p99 \(e[e.count * 99 / 100]) m")
      }
    }
  }
}
