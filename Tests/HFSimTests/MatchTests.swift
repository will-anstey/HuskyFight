import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

/// People who press buttons at random, the same ones in every run with the same seed.
struct Crowd {
  var g: SeededRandom
  var inputs: [PlayerID: PlayerInput]
  let ids: [PlayerID]
  init(_ ids: [PlayerID], seed: UInt64) {
    g = SeededRandom(seed: seed)
    self.ids = ids
    inputs = Dictionary(uniqueKeysWithValues: ids.map { ($0, PlayerInput()) })
  }
  mutating func next() -> [PlayerID: PlayerInput] {
    for id in ids where g.chance(0.12) {
      var n = inputs[id]!
      n.move = SIMD2(g.float(-1, 1), g.float(-0.4, 1))
      n.yaw = wrapAngle(n.yaw + g.float(-0.9, 0.9))
      n.pitch = g.float(-0.7, 0.3)
      n.buttons = []
      for (b, chance) in [(Buttons.jump, Float(0.15)), (.crouch, 0.1), (.sprint, 0.6), (.fire, 0.45), (.aim, 0.3), (.reload, 0.05), (.interact, 0.5), (.drop, 0.03), (.melee, 0.05), (.emote, 0.02), (.leftShoulder, 0.1)] where g.chance(chance) { n.buttons.insert(b) }
      n.slot = UInt8(g.int(6))
      inputs[id] = n
    }
    return inputs
  }
}

@Suite struct MatchTests {
  /// Six people in front of a building in the middle of a match, with loot and storm.
  static func brawl(seed: UInt64) -> Simulation {
    var c = MatchConfig()
    c.seed = seed
    c.fillWithBots = false
    let sim = Simulation(world: .testWorld(), nav: nil, config: c)
    for k in 0..<6 { sim.addPlayer(name: "P\(k)", skin: "husky", isBot: false) }
    sim.start()
    sim.debugEdit { s in
      s.phase = .playing
      s.storm.nextRadius = 60
      s.storm.stage = 1
      s.storm.timer = 5
      s.storm.duration = 5
      s.supplyTimer = 4
      let kinds: [ItemKind] = [.blizzard, .flurry, .snowblower, .slapshot, .teeCannon, .icicle]
      for i in s.players.indices {
        s.players[i].mode = .grounded
        s.players[i].position = Places.inside(0, Float(i) * 3 - 8, 0, i % 2 == 0 ? 0.3 : 12.5)
        if i % 2 == 1 { s.players[i].position.y = 0.01 }
        s.players[i].slots = [Arena.gun(kinds[i]), ItemStack(.slushBomb, count: 3), ItemStack(.steamCan, count: 3), ItemStack(.squeakyToy, count: 3), ItemStack(.icedCoffee, count: 2)]
        s.players[i].reserve = [90, 90, 20, 10, 8]
        s.players[i].armorKind = .parka
        s.players[i].armor = 65
      }
    }
    return sim
  }

  @Test func sameSeedAndInputsGiveTheSameMatch() {
    for seed in 1...4 as ClosedRange<UInt64> {
      let a = Self.brawl(seed: seed), b = Self.brawl(seed: seed)
      var c = Crowd(a.state.players.map(\.id), seed: seed), d = c, log = 0
      for t in 0..<3000 {
        log += a.step(inputs: c.next()).count
        b.step(inputs: d.next())
        if t % 50 == 0 { #expect(a.state == b.state, "seed \(seed): different on tick \(t)"); if a.state != b.state { return } }
      }
      #expect(log > 300)
    }
  }

  /// A whole match with bots, from the lobby to the end.
  @Test func matchesWithBotsAreTheSameToo() {
    func run() -> (MatchState, [Int]) {
      var c = MatchConfig()
      c.seed = 11
      c.totalPlayers = 16
      c.stormPace = 4
      let s = Simulation(world: .testWorld(), nav: nil, config: c)
      s.start()
      var alive: [Int] = []
      while s.state.phase != .finished, s.state.tick < 60 * 600 {
        s.step(inputs: [:])
        if s.state.tick % 600 == 0 { alive.append(s.state.aliveCount) }
      }
      return (s.state, alive)
    }
    let a = run(), b = run()
    #expect(a.0.phase == .finished && a.0 == b.0 && a.1 == b.1)
    #expect(Set(a.0.players.map(\.placement)) == Set(1...16))
    #expect(a.0.players.filter(\.isAlive).map(\.id) == [a.0.winner])
  }

  /// The entire state is in MatchState: a match goes on the same way after it was written out and read in again.
  @Test func goesOnFromASavedState() throws {
    for seed in 1...4 as ClosedRange<UInt64> {
      let a = Self.brawl(seed: seed)
      var c = Crowd(a.state.players.map(\.id), seed: seed)
      for _ in 0..<700 + Int(seed) * 130 { a.step(inputs: c.next()) }
      let data = try JSONEncoder().encode(a.state), saved = try JSONDecoder().decode(MatchState.self, from: data)
      #expect(saved == a.state)
      let b = Simulation(world: .testWorld(), nav: nil, config: a.config, resuming: saved)
      #expect(b.state == a.state)
      var d = c
      for t in 0..<1500 {
        a.step(inputs: c.next())
        b.step(inputs: d.next())
        if a.state != b.state { Issue.record("seed \(seed): different \(t) ticks later"); return }
      }
    }
  }

  @Test func eventsOfOneTickAreReadableByEverybody() throws {
    let a = Self.brawl(seed: 3)
    var c = Crowd(a.state.players.map(\.id), seed: 3), seen: Set<String> = []
    for _ in 0..<2500 {
      let e = a.step(inputs: c.next())
      #expect(a.recentEvents.count == e.count)
      if !e.isEmpty { _ = try JSONDecoder().decode([GameEvent].self, from: JSONEncoder().encode(e)) }
      for x in e { seen.insert(String(String(describing: x).prefix { $0 != "(" })) }
    }
    for k in ["shot", "tracer", "impact", "damage", "explosion", "footstep", "jumped", "landed", "thrown", "equipped", "pickup", "dropped", "stormClosing", "supplyIncoming"] { #expect(seen.contains(k), "never saw \(k)") }
  }

  // MARK: From the lobby to the end

  static func lobby(_ n: Int, bots: Bool = false, _ change: (inout MatchConfig) -> Void = { _ in }) -> (Simulation, [PlayerID]) {
    var c = MatchConfig()
    c.seed = 5
    c.fillWithBots = bots
    change(&c)
    let s = Simulation(world: .testWorld(), nav: nil, config: c)
    return (s, (0..<n).map { s.addPlayer(name: "P\($0)", skin: "husky", isBot: false) })
  }

  @Test func countdownAirshipAndForcedExit() throws {
    let (s, ids) = Self.lobby(3)
    var fight = PlayerInput()
    fight.buttons = .fire
    // In the lobby people can walk about, but nobody gets hurt.
    let start = s.state.players[0].position
    var walk = PlayerInput()
    walk.move = SIMD2(0, 1)
    walk.yaw = s.state.players[0].yaw
    for _ in 0..<60 { s.step(inputs: [ids[0]: walk, ids[1]: fight]) }
    #expect(simd_distance(start, s.state.players[0].position) > 2 && s.state.phase == .lobby)
    s.start()
    s.start()
    var changes: [MatchPhase] = [], warnings = 0, out: [PlayerID] = [], ticks = 0
    var hold = PlayerInput()
    hold.buttons = .jump
    let full = s.state.items.count
    #expect(full > 20)
    while s.state.phase != .playing, ticks < 60 * 90 {
      ticks += 1
      // Jump is still held down when the airship appears, and that must not throw anybody out.
      let jump = s.state.phase == .countdown || (s.state.phase == .airship && (s.state.phaseTime < 1 || s.state.phaseTime > 3))
      for e in s.step(inputs: [ids[0]: jump ? hold : PlayerInput(), ids[1]: fight, ids[2]: PlayerInput()]) {
        switch e {
        case .phaseChanged(let p): changes.append(p)
        case .stormWarning: warnings += 1
        case .leftAirship(let p):
          out.append(p)
          if p == ids[0] { #expect(s.state.phaseTime > 2.9 && s.state.phaseTime < 3.2, "left after \(s.state.phaseTime)") }
        case .damage: Issue.record("somebody was hurt in \(s.state.phase)")
        default: break
        }
      }
      if s.state.phase == .airship { #expect(s.state.airship.active || ticks > 0) }
    }
    #expect(changes == [.countdown, .airship, .playing] && warnings == 1 && out == ids)
    #expect(s.state.players.allSatisfy { $0.mode != .aboard && $0.slots.allSatisfy(\.isEmpty) && $0.health == 100 })
    // The route leads across campus, and everybody can reach the ground from it.
    let r = s.state.airship
    #expect(simd_distance(r.start, r.end) > 150 && r.start.y > 150 && r.start.y == r.end.y)
    for _ in 0..<60 * 60 { s.step(inputs: [:]) }
    #expect(s.state.players.allSatisfy { $0.mode == .grounded })
  }

  @Test func boardingEmptiesThePaws() {
    let (s, ids) = Self.lobby(2)
    s.start()
    s.debugEdit { $0.players[0].slots[0] = Arena.gun(.blizzard); $0.players[0].health = 40; $0.players[0].eliminations = 3 }
    while s.state.phase == .countdown { s.step(inputs: [:]) }
    #expect(s.state.phase == .airship && s.state.players[0].slots[0].isEmpty && s.state.players[0].health == 100 && s.state.players[0].eliminations == 0)
    #expect(s.state.players.map(\.id) == ids)
  }

  @Test func routesDiffer() {
    var routes: Set<Int> = []
    for seed in 1...20 as ClosedRange<UInt64> {
      let (s, _) = Self.lobby(1) { $0.seed = seed; $0.countdown = 0 }
      s.start()
      s.step(inputs: [:])
      #expect(s.state.airship.active)
      let r = s.state.airship, b = s.collision.playBounds
      #expect(b.contains(SIMD3(r.start.x, 0, r.start.z)) && b.contains(SIMD3(r.end.x, 0, r.end.z)))
      routes.insert(Int((yawPitch(of: r.end - r.start).yaw + .pi) * 4))
    }
    #expect(routes.count > 10)
  }

  // MARK: Coming and going

  @Test func leavingInEveryPhase() {
    // Lobby: simply gone. Ids are never used again.
    let (a, ids) = Self.lobby(4)
    a.removePlayer(ids[3])
    a.removePlayer(PlayerID(rawValue: 999))
    #expect(a.state.players.map(\.id) == Array(ids[0..<3]))
    let new = a.addPlayer(name: "New", skin: "husky", isBot: false)
    #expect(new.rawValue == 4)
    a.start()
    // Countdown: out, but still on the list.
    a.removePlayer(ids[0])
    #expect(a.state.players.count == 4 && a.state.players[0].placement == 4 && a.state.players[0].cause == .left && a.state.phase == .countdown)
    while a.state.phase != .airship { a.step(inputs: [:]) }
    #expect(!a.state.players[0].isAlive && a.state.players[1].mode == .aboard)
    // Airship.
    a.removePlayer(ids[1])
    let e = a.step(inputs: [:])
    #expect(e.contains { if case .eliminated(ids[1], _, _, 3) = $0 { true } else { false } }, "events between two steps come with the next one")
    #expect(a.state.phase == .airship)
    // The last one who is left has won.
    a.removePlayer(ids[2])
    #expect(a.state.phase == .finished && a.state.winner == new)
    #expect(a.step(inputs: [:]).contains { if case .victory(new) = $0 { true } else { false } })
    // Leaving after the end changes nothing.
    a.removePlayer(new)
    #expect(a.state.winner == new && a.state.players[3].placement == 1)
  }

  @Test func everybodyLeavesDuringTheCountdown() {
    let (a, ids) = Self.lobby(2)
    a.start()
    for id in ids { a.removePlayer(id) }
    for _ in 0..<60 * 20 { a.step(inputs: [:]) }
    #expect(a.state.phase == .finished && a.state.winner == .none)
  }

  @Test func leavingLeavesTheThingsBehindAndGivesCredit() {
    let a = Arena([Places.open, Places.open + SIMD3(6, 0, 0), Places.open + SIMD3(20, 0, 0)])
    a.give(1, Arena.gun(.icicle))
    a.sim.hurt(1, 40, by: a.ids[0], kind: .blizzard, at: .zero)
    a.step()
    a.sim.removePlayer(a.ids[1])
    #expect(a.sim.state.items.contains { $0.stack.kind == .icicle } && a[0].eliminations == 1 && a[1].eliminatedBy == a.ids[0] && a[1].cause == .left)
  }

  /// Cut off for a while: stands still and lets go of everything, can be hurt, and goes on afterwards.
  @Test func cutOffAndBack() {
    let a = Arena([Places.open, Places.open + SIMD3(0, 0, -12)])
    a.give(0, Arena.gun(.blizzard))
    a.input(0) { $0.move = SIMD2(0, 1); $0.buttons = [.sprint] }
    a.step(30)
    a.sim.setConnected(a.ids[0], false)
    a.input(0) { $0.buttons = [.fire, .jump] }
    a.step(60)
    let p = a[0].position
    a.step(60)
    #expect(a[0].position == p && a[0].isAlive && a[0].slots[0].loaded == Arena.gun(.blizzard).loaded && a[0].activeSlot == 0)
    a.sim.hurt(0, 10, by: a.ids[1], kind: .flurry, at: .zero)
    a.step()
    #expect(a[0].health == 90)
    a.sim.setConnected(a.ids[0], true)
    a.step(30)
    #expect(a[0].slots[0].loaded < Arena.gun(.blizzard).loaded)
  }

  @Test func latecomersWatch() {
    let a = Arena([Places.open, Places.open + SIMD3(5, 0, 0)])
    let id = a.sim.addPlayer(name: "Late", skin: "husky", isBot: false)
    a.step(5)
    let p = a.sim.state.player(id)!
    #expect(!p.isAlive && p.placement == 0 && p.spectating == a.ids[0] && a.sim.state.aliveCount == 2)
    // They do not count when places are given out.
    a.sim.hurt(0, 500, by: a.ids[1], kind: .blizzard, at: .zero)
    a.step()
    #expect(a[0].placement == 2 && a.sim.state.winner == a.ids[1] && a.sim.state.player(id)!.spectating == a.ids[1])
    // On the airship there is still a seat.
    let (s, _) = Self.lobby(2) { $0.countdown = 0 }
    s.start()
    s.step(inputs: [:])
    let late = s.addPlayer(name: "Late", skin: "husky", isBot: false)
    #expect(s.state.player(late)!.mode == .aboard)
    s.step(inputs: [:])
    #expect(simd_distance(s.state.player(late)!.position, s.state.airship.position) < 8)
  }

  @Test func botsFillUpWithDifferentNames() {
    let (s, _) = Self.lobby(3, bots: true)
    s.botSkins = ["a", "b", "c"]
    s.start()
    #expect(s.state.players.count == 40 && Set(s.state.players.map(\.name)).count == 40 && Set(s.state.players.map(\.id)).count == 40)
    #expect(s.state.players.filter(\.isBot).count == 37 && Set(s.state.players.filter(\.isBot).map(\.skin)) == ["a", "b", "c"])
  }

  // MARK: The end

  @Test func severalAtOnceGetPlacesOfTheirOwn() {
    let a = Arena((0..<6).map { Places.open + SIMD3(Float($0) * 3, 0, 0) })
    a.edit(2) { $0.eliminations = 2 }
    a.edit(4) { $0.health = 20 }
    for i in 1...4 { a.sim.hurt(i, 120, by: a.ids[0], kind: .teeCannon, at: .zero) }
    a.step()
    #expect(a.sim.state.aliveCount == 2 && a.sim.state.phase == .playing && a[0].eliminations == 4)
    // Hurt most first, and more eliminations count for a better place.
    #expect(a[4].placement == 6 && a[2].placement == 3 && Set([a[1].placement, a[3].placement]) == [4, 5])
  }

  @Test func theLastTwoInOneTick() {
    for swap in [false, true] {
      let a = Arena([Places.open, Places.open + SIMD3(0, 0, -8)])
      let (x, y) = swap ? (1, 0) : (0, 1)
      a.edit(x) { $0.damageDealt = 200 }
      a.sim.hurt(0, 100, by: a.ids[1], kind: .blizzard, at: .zero)
      a.sim.hurt(1, 100, by: a.ids[0], kind: .blizzard, at: .zero)
      a.step()
      #expect(a.sim.state.phase == .finished && a.sim.state.winner == a.ids[x] && a[x].isAlive && a[x].placement == 1 && a[y].placement == 2)
      #expect(a.latest.count { if case .victory = $0 { true } else { false } } == 1)
      #expect(a.latest.count { if case .eliminated = $0 { true } else { false } } == 1)
      #expect(a[x].eliminations == 1 && a[y].eliminations == 0)
    }
    // For real: two shots that cross.
    let b = Arena([Places.open, Places.open + SIMD3(0, 0, -8)])
    for i in 0...1 { b.give(i, Arena.gun(.icicle)); b.edit(i) { $0.health = 30 } }
    b.input(1) { $0.yaw = .pi }
    b.hold(0, .aim, 0)
    b.hold(1, .aim, 60)
    b.look(0, at: b.chest(1))
    b.look(1, at: b.chest(0))
    b.step(30)
    b.input(0) { $0.buttons.insert(.fire) }
    b.input(1) { $0.buttons.insert(.fire) }
    b.step(20)
    #expect(b.sim.state.phase == .finished && b.sim.state.aliveCount == 1 && b.sim.state.winner != .none)
  }

  /// Three left, all in one blast.
  @Test func allThatAreLeftAtOnce() {
    let a = Arena((0..<3).map { Places.open + SIMD3(Float($0) * 2, 0, 0) })
    for i in 0..<3 { a.sim.hurt(i, 150, by: a.ids[0], kind: .slushBomb, at: .zero) }
    a.step()
    #expect(a.sim.state.phase == .finished && Set((0..<3).map { a[$0].placement }) == [1, 2, 3] && a.sim.state.aliveCount == 1)
  }

  @Test func creditForWhoeverHurtThemLast() {
    func fall(after wait: Int) -> Arena {
      let a = Arena([Places.open, Places.open + SIMD3(5, 0, 0), Places.open + SIMD3(9, 0, 0)])
      a.sim.hurt(1, 10, by: a.ids[0], kind: .slapshot, at: .zero)
      a.step(wait)
      a.edit(1) { $0.position.y = 40; $0.mode = .airborne; $0.motor.peakHeight = 40 }
      a.step(240)
      return a
    }
    let soon = fall(after: 60), late = fall(after: 60 * 14)
    #expect(!soon[1].isAlive && soon[1].cause == .fall && soon[1].eliminatedBy == soon.ids[0] && soon[0].eliminations == 1)
    #expect(!late[1].isAlive && late[1].eliminatedBy == .none && late[0].eliminations == 0)
    // An own blast does not count as an elimination.
    let own = Arena([Places.open, Places.open + SIMD3(5, 0, 0), Places.open + SIMD3(9, 0, 0)])
    own.sim.hurt(0, 500, by: own.ids[0], kind: .slushBomb, at: .zero)
    own.step()
    #expect(own[0].eliminations == 0 && own[0].placement == 3)
  }

  @Test func watchingGoesDownTheChain() {
    let a = Arena((0..<4).map { Places.open + SIMD3(Float($0) * 5, 0, 0) })
    a.sim.hurt(0, 500, by: a.ids[1], kind: .blizzard, at: .zero)
    a.step()
    #expect(a[0].spectating == a.ids[1])
    a.sim.hurt(1, 500, by: a.ids[2], kind: .blizzard, at: .zero)
    a.step()
    #expect(a[0].spectating == a.ids[2] && a[1].spectating == a.ids[2])
    a.sim.hurt(2, 500, by: a.ids[3], kind: .blizzard, at: .zero)
    a.step()
    #expect((0..<3).allSatisfy { a[$0].spectating == a.ids[3] } && a.sim.state.winner == a.ids[3])
  }
}
