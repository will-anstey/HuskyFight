import Foundation
import HFCore
import HFWorld
import Testing
import simd
@testable import HFNet
@testable import HFSim

@Suite struct SnapshotTests {
  /// Fails when somebody adds a field to the state and nobody decides whether clients need it.
  @Test func everyFieldIsReplicated() {
    var g = SeededRandom(seed: 4)
    let s = randomState(&g, players: 3, items: 4, containers: 3, projectiles: 3, doors: 3)
    var world = ReplicatedWorld(), last = Shadows()
    world.update(from: s, &last)
    var r = restore(world, like: s)
    for i in r.players.indices {
      // Position, velocity and other words that travel twice have to agree in both forms.
      var exact = r.players[i]
      world.details.with(orZeros: UInt32(r.players[i].id.rawValue)) { Rows.readDetail($0, into: &exact) }
      #expect(simd_distance(exact.position, r.players[i].position) < 0.01 && exact.position == s.players[i].position)
      r.players[i] = exact
    }
    var before: [String: String] = [:], after: [String: String] = [:], defaults: [String: String] = [:]
    flatten(s, into: &before)
    flatten(r, into: &after)
    flatten(MatchState(), into: &defaults)
    flatten(PlayerState(id: .none, name: "", skin: "", isBot: false), into: &defaults)
    flatten(WorldItem(id: 0, stack: .empty, position: .zero), into: &defaults)
    flatten(ContainerState(id: 0, kind: 0, position: .zero, yaw: 0), into: &defaults)
    flatten(Projectile(id: 0, kind: .none, owner: .none, position: .zero, velocity: .zero), into: &defaults)
    flatten(DoorState(id: 9999), into: &defaults)
    #expect(before.count > 120)
    for (field, value) in before {
      let name = field.split(separator: "[")[0].description
      if !["MatchState.players", "PlayerState.isBot"].contains(name) {
        #expect(value != defaults[field], "\(field) is new: give it a random value in Support.swift and a word in Rows.swift")
      }
      if Rows.hostOnly.contains(name) { continue }
      let got = after[field] ?? "nothing"
      if let a = Double(value), let b = Double(got) { #expect(abs(a - b) <= 0.0101, "\(field): \(a) arrived as \(b)") } else { #expect(value == got, "\(field)") }
    }
  }

  /// Whatever happens to the lists, looking only at what changed leads to the same rows as looking at everything.
  @Test func shadowsFindEveryChange() {
    var g = SeededRandom(seed: 21), s = randomState(&g, items: 900, containers: 200, doors: 700), world = ReplicatedWorld(), last = Shadows()
    for k in 0..<60 {
      for _ in 0..<g.int(6) where s.items.count > 10 { s.items.remove(at: g.int(s.items.count)) }
      for _ in 0..<g.int(6) { s.items[g.int(s.items.count)].position.y += 0.5 }
      if g.chance(0.5) { s.items.append(WorldItem(id: s.nextID, stack: g.stack(), position: g.vector(90))); s.nextID += 1 }
      if g.chance(0.3) { s.containers[g.int(s.containers.count)].opened.toggle() }
      if g.chance(0.3) { s.containers.remove(at: g.int(s.containers.count)) }
      for _ in 0..<4 { let i = g.int(s.doors.count); s.doors[i].angle = g.chance(0.5) ? 0 : 0.5; s.doors[i].target = s.doors[i].angle; s.doors[i].broken = g.chance(0.2) }
      // Out of order now and then, which nobody should do, and all gone at once.
      if k == 30 { s.items.swapAt(3, 700) } else if k == 33 { s.items.sort { $0.id < $1.id } }
      if k == 50 { s.items = [] } else if k == 52 { s.items = [WorldItem(id: s.nextID, stack: g.stack(), position: .zero)] }
      s.items = s.items.isEmpty ? [WorldItem(id: s.nextID + 5, stack: g.stack(), position: .zero)] : s.items
      s.tick += 1
      world.update(from: s, &last)
      var fresh = ReplicatedWorld(), none = Shadows()
      fresh.update(from: s, &none)
      for kind in ReplicatedWorld.Kind.allCases { expectSame(world[kind], fresh[kind], "\(kind) after \(k)") }
      #expect(world.checksum == fresh.checksum)
    }
  }

  @Test func schemasMatchTheirWords() {
    #expect(Rows.players.stride == PlayerWord.allCases.count)
    #expect(Rows.details.stride == DetailWord.allCases.count)
    #expect(Rows.items.stride == ItemWord.allCases.count)
    #expect(Rows.containers.stride == ContainerWord.allCases.count)
    #expect(Rows.projectiles.stride == ProjectileWord.allCases.count)
    #expect(Rows.doors.stride == DoorWord.allCases.count)
    #expect(Rows.elevators.stride == ElevatorWord.allCases.count)
    #expect(Rows.globals.stride == GlobalWord.allCases.count)
  }

  @Test func fullSnapshotRoundTrip() throws {
    var g = SeededRandom(seed: 5)
    for _ in 0..<20 {
      let s = randomState(&g)
      var world = ReplicatedWorld(), last = Shadows()
      world.update(from: s, &last)
      let (bytes, view) = encodeSnapshot(world, base: nil, viewer: Viewer(player: s.players[0].id, watching: s.players[1].id))
      var r = BitReader(bytes)
      let h = try Snapshot.header(&r)
      #expect(h == SnapshotHeader(match: 1, tick: s.tick, base: nil, inputMargin: 2))
      let (got, updated) = try Snapshot.decode(&r, header: h, base: nil)
      #expect(updated.count == s.players.count)
      #expect(got.globals.dropFirst() == view.globals.dropFirst() && got.globals.dropFirst() == world.globals.dropFirst())
      expectSame(got.players, world.players, "players")
      expectSame(got.details, view.details, "details")
      #expect(got.details.count == 2)
      for k in ReplicatedWorld.Kind.allCases { expectSame(got[k], world[k], "\(k)") }
      let q = restore(got, like: s)
      for (a, b) in zip(s.players, q.players) {
        #expect(simd_distance(a.position, b.position) < 0.009 && abs(wrapAngle(a.yaw - b.yaw)) < 0.0001 && a.slots == b.slots && a.reserve == b.reserve)
      }
      #expect(s.items.map(\.stack) == q.items.map(\.stack))
    }
  }

  /// A match in fast motion: snapshots and confirmations get lost, and still both sides always agree on what the client knows.
  @Test(arguments: [0.0, 0.05, 0.4]) func deltaChainWithLoss(loss: Double) throws {
    var g = SeededRandom(seed: 6), s = randomState(&g, items: 1500, containers: 200, projectiles: 0, doors: 900), world = ReplicatedWorld(), last = Shadows()
    for i in s.items.indices { s.items[i].velocity = .zero }
    for i in s.containers.indices { s.containers[i].fallSpeed = 0; s.containers[i].opened = false }
    for i in s.doors.indices { s.doors[i].angle = 0; s.doors[i].target = 0 }
    let me = s.players[0].id
    var sent: [ReplicatedWorld] = [], base: ReplicatedWorld?, known: [UInt32: ReplicatedWorld] = [:], newest: ReplicatedWorld?, bytesSent = 0, decoded = 0
    for step in 0..<1200 {
      let quiet = step >= 1000
      s.tick += 2
      if !quiet { mutate(&s, &g) } else {
        for i in s.players.indices { s.players[i].velocity = .zero; s.players[i].actionRemaining = 0 }
        s.projectiles = []
      }
      world.update(from: s, &last)
      let (bytes, view) = encodeSnapshot(world, base: base, viewer: Viewer(player: me, watching: me), count: UInt32(step), maxBytes: 1150)
      #expect(bytes.count <= 1150)
      bytesSent += bytes.count
      sent.append(view)
      if sent.count > 64 { sent.removeFirst() }
      if Double(g.float()) < loss { continue }
      var r = BitReader(bytes)
      let h = try Snapshot.header(&r)
      let from = h.base.map { known[$0] } ?? nil
      #expect(h.base == nil || from != nil, "the client has thrown away a state that the host still uses")
      let got = try Snapshot.decode(&r, header: h, base: from).world
      #expect(r.remainingBits < 8)
      #expect(got.globals.dropFirst() == view.globals.dropFirst())
      expectSame(got.players, view.players, "players")
      expectSame(got.details, view.details, "details")
      for k in ReplicatedWorld.Kind.allCases { expectSame(got[k], view[k], "\(k)") }
      known = known.filter { $0.key >= h.base ?? 0 }
      known[got.tick] = got
      newest = got
      decoded += 1
      if Double(g.float()) < loss { continue }
      base = sent.first { $0.tick == got.tick }
      sent.removeAll { $0.tick < got.tick }
    }
    // Everything has settled, so the client knows everything.
    let end = try #require(newest)
    expectSame(end.players, world.players, "players at the end")
    for k in ReplicatedWorld.Kind.allCases { expectSame(end[k], world[k], "\(k) at the end") }
    #expect(decoded > Int(1200 * (1 - loss) * 0.8))
    print("delta chain, loss \(loss): \(bytesSent / 1200) bytes per snapshot, \(bytesSent / 40 / 1000) kB/s")
  }

  /// People run, doors move, items come and go.
  private func mutate(_ s: inout MatchState, _ g: inout SeededRandom) {
    for i in s.players.indices where s.players[i].mode != .eliminated {
      if g.chance(0.05) { s.players[i].velocity = SIMD3(g.float(-6, 6), 0, g.float(-6, 6)) }
      s.players[i].position += s.players[i].velocity / 30
      s.players[i].yaw = wrapAngle(s.players[i].yaw + g.float(-0.05, 0.05))
      if g.chance(0.05) { s.players[i].slots[g.int(5)].loaded = g.int(30) }
      if g.chance(0.002) { s.players[i].mode = .eliminated; s.players[i].placement = 40 - i }
      if g.chance(0.02) { s.players[i].actionRemaining = g.float(0.1, 2) } else { s.players[i].actionRemaining = max(0, s.players[i].actionRemaining - 1 / 30) }
    }
    if g.chance(0.3), !s.items.isEmpty { s.items.remove(at: g.int(s.items.count)) }
    if g.chance(0.3) { s.items.append(WorldItem(id: s.nextID, stack: g.stack(), position: s.players[g.int(40)].position)); s.nextID += 1 }
    if g.chance(0.5) {
      s.projectiles.append(Projectile(id: s.nextID, kind: .slapshot, owner: s.players[g.int(40)].id, position: s.players[g.int(40)].position, velocity: g.vector(50)))
      s.nextID += 1
    }
    for i in s.projectiles.indices { s.projectiles[i].position += s.projectiles[i].velocity / 30; s.projectiles[i].age += 1 / 30; s.projectiles[i].velocity.y -= 9.8 / 30 }
    s.projectiles.removeAll { $0.age > 2 }
    if g.chance(0.2) { let i = g.int(s.doors.count); s.doors[i].target = s.doors[i].target == 0 ? 1 : 0 }
    for i in s.doors.indices where s.doors[i].angle != s.doors[i].target { s.doors[i].angle += min(max(s.doors[i].target - s.doors[i].angle, -0.1), 0.1) }
    if g.chance(0.05) { s.containers[g.int(s.containers.count)].opened = true }
    s.phaseTime += 1 / 30
    s.storm.timer -= 1 / 30
  }

  @Test func garbageIsRejected() {
    var g = SeededRandom(seed: 7)
    var accepted = 0
    for _ in 0..<30_000 {
      let bytes = g.bytes(g.int(400))
      var r = BitReader(bytes)
      if let h = try? Snapshot.header(&r), (try? Snapshot.decode(&r, header: h, base: nil)) != nil { accepted += 1 }
      _ = try? HostMessage(bytes)
      _ = try? ClientMessage(bytes)
      _ = try? InputFrame(bytes)
      _ = try? Handshake.Join(bytes)
      _ = Handshake(bytes)
    }
    print("random bytes accepted as a snapshot: \(accepted) of 30000")
  }

  /// Truncated and damaged versions of real snapshots, applied to a real base.
  @Test func damagedSnapshotsAreHarmless() throws {
    var g = SeededRandom(seed: 8), s = randomState(&g), world = ReplicatedWorld(), last = Shadows()
    world.update(from: s, &last)
    let viewer = Viewer(player: s.players[0].id, watching: s.players[0].id)
    let (first, base) = encodeSnapshot(world, base: nil, viewer: viewer)
    s.tick += 2
    mutate(&s, &g)
    world.update(from: s, &last)
    let (second, _) = encodeSnapshot(world, base: base, viewer: viewer)
    var survived = 0
    for (bytes, from) in [(first, nil), (second, base)] as [([UInt8], ReplicatedWorld?)] {
      for _ in 0..<8000 {
        var b = bytes
        if g.chance(0.5) { b.removeLast(g.int(b.count)) }
        for _ in 0..<g.int(6) where !b.isEmpty { b[g.int(b.count)] ^= UInt8(1 << g.int(8)) }
        var r = BitReader(b)
        guard let h = try? Snapshot.header(&r), let got = try? Snapshot.decode(&r, header: h, base: from) else { continue }
        survived += 1
        // Whatever came through must be safe to convert and has to respect the limits.
        for (table, schema) in [(got.world.players, Rows.players), (got.world.details, Rows.details)] + ReplicatedWorld.Kind.allCases.map({ (got.world[$0], Rows.schema($0)) }) {
          #expect(table.count <= schema.maxRows)
          table.forEach { _, row in for i in 1..<schema.stride where !schema.fields[i].accepts(row[i]) { Issue.record("illegal word") } }
        }
        let q = restore(got.world, like: s)
        #expect(q.players.allSatisfy { $0.position.x.isFinite && $0.health.isFinite })
      }
    }
    print("damaged snapshots that still decoded: \(survived) of 16000")
  }
}

@Suite struct MessageTests {
  @Test func inputsRoundTrip() throws {
    var g = SeededRandom(seed: 9)
    for _ in 0..<3000 {
      var f = InputFrame()
      f.match = UInt8(g.int(256)); f.snapshot = UInt32(g.int(1 << 30)); f.watching = PlayerID(rawValue: UInt16(g.int(65536)))
      let tick = UInt32(100 + g.int(1 << 30))
      var i = PlayerInput()
      for k in 0..<g.int(InputFrame.maxInputs + 1) {
        if g.chance(0.7) { i.yaw = wrapAngle(i.yaw + g.float(-0.2, 0.2)); i.pitch = g.float(-1.5, 1.5) }
        if g.chance(0.3) { i.move = SIMD2(g.float(-1, 1), g.float(-1, 1)) }
        if g.chance(0.3) { i.buttons = Buttons(rawValue: UInt32(g.int(1 << PackedInput.buttonBits))); i.slot = UInt8(g.int(8)) }
        if g.chance(0.3) { i.viewDelay = g.float(0, 30) }
        i.tick = tick &- UInt32(k)
        f.inputs.append(PackedInput(i).input(tick: i.tick))
      }
      let bytes = f.encoded(), h = try InputFrame(bytes)
      #expect(h.match == f.match && h.snapshot == f.snapshot && h.watching == f.watching && h.inputs == f.inputs)
      #expect(bytes.count < 130)
      for i in h.inputs { #expect(PackedInput(i).input(tick: i.tick) == i, "sending twice changes nothing") }
    }
  }

  @Test func lobbyAndStartRoundTrip() throws {
    var l = SessionLobby()
    l.settings.totalPlayers = 24; l.settings.botSkill = 0.8; l.settings.stormPace = 2; l.settings.season = "snowDay"; l.settings.dayTime = "night"
    l.members = (0..<16).map { .init(id: PlayerID(rawValue: $0), name: "Player \($0)", skin: "husky_\($0)", isHost: $0 == 0, isLocal: false, connected: $0 != 3) }
    l.hostName = "Player 0"
    guard case .lobby(let got) = try HostMessage(HostMessage.lobby(l).encoded()) else { Issue.record("wrong kind"); return }
    #expect(got.members == l.members && got.hostName == l.hostName && got.settings.season == "snowDay" && got.settings.dayTime == "night" && got.settings.totalPlayers == 24)
    #expect(abs(got.settings.botSkill - 0.8) < 0.003 && got.settings.stormPace == 2)

    let s = MatchStart(match: 7, seed: 0xDEAD_BEEF_1234_5678, localID: PlayerID(rawValue: 2), doors: 1012,
                       roster: (0..<40).map { .init(id: PlayerID(rawValue: $0), name: "Name \($0)", skin: "s\($0)", isBot: $0 > 3) })
    let bytes = HostMessage.start(s).encoded()
    guard case .start(let q) = try HostMessage(bytes) else { Issue.record("wrong kind"); return }
    #expect(q.match == 7 && q.seed == s.seed && q.localID == s.localID && q.doors == 1012 && q.roster.map(\.name) == s.roster.map(\.name) && q.roster.map(\.isBot) == s.roster.map(\.isBot))
    for n in 0..<bytes.count { #expect(throws: DecodeError.self) { try HostMessage(Array(bytes[..<n])) } }
  }

  @Test func eventsRoundTrip() throws {
    var g = SeededRandom(seed: 10)
    let a = PlayerID(rawValue: 3), b = PlayerID.none, at = SIMD3<Float>(12.34, 5.67, -89.01), stack = ItemStack(.frostbite, rarity: .legend, count: 1, loaded: 30)
    let all: [GameEvent] = [
      .shot(player: a, kind: .flurry, origin: at, direction: simd_normalize(g.vector(1))), .tracer(player: a, kind: .blizzard, from: at, end: at + 50),
      .impact(position: at, normal: SIMD3(0, 1, 0), surface: .flesh, kind: .icicle), .damage(target: a, source: b, amount: 37.5, armorHit: true, headshot: false, position: at),
      .eliminated(player: a, by: b, kind: .none, placement: 12), .explosion(position: at, kind: .slushBomb, radius: 4.5), .pickup(player: a, stack: stack),
      .containerOpened(id: 2077, position: at), .door(id: 900, position: at, opening: true), .jumped(player: a), .landed(player: a, speed: 7.5, surface: .snow),
      .footstep(player: a, position: at, surface: .tile, loud: true), .reload(player: a, kind: .snowblower), .dryFire(player: a), .melee(player: a, hit: true), .used(player: a, kind: .icedCoffee),
      .armorBroken(player: a), .gliderOpened(player: a), .noise(position: at, kind: .squeakyToy), .stormWarning(stage: 2, seconds: 45.5), .stormClosing(stage: 3), .phaseChanged(.airship), .victory(player: a),
      .thrown(player: a, kind: .steamCan, position: at), .equipped(player: a, kind: .none), .dropped(player: a, stack: stack, position: at), .useStarted(player: a, kind: .pizzaSlice), .useCancelled(player: a, kind: .pizzaSlice),
      .reloadStep(player: a, kind: .snowblower), .leftAirship(player: a), .gliderClosed(player: a), .mantled(player: a), .emote(player: a, emote: 3), .supplyIncoming(id: 5000, position: at), .supplyLanded(id: 5000, position: at),
      .elevator(id: 93, event: .arrived, position: at), .trainHorn(line: 3, position: at, player: a, seconds: 4.5),
      .glassBroken(pane: 12_345, position: at, normal: SIMD3(0, 0, -1), size: 1.85), .glassBroken(pane: CollisionWorld.noPane, position: at, normal: SIMD3(0, 0, -1), size: 1.85),
    ]
    let timed = all.enumerated().map { TimedEvent(tick: 5000 + UInt32($0.offset / 3), event: $0.element) }
    let bytes = HostMessage.events(timed).encoded()
    guard case .events(let got) = try HostMessage(bytes) else { Issue.record("wrong kind"); return }
    #expect(got.map(\.tick) == timed.map(\.tick))
    for (x, y) in zip(all, got.map(\.event)) {
      // Same numbers up to rounding: compare the words of their descriptions.
      let p = "\(x)".split { !$0.isLetter && !$0.isNumber && $0 != "." && $0 != "-" }, q = "\(y)".split { !$0.isLetter && !$0.isNumber && $0 != "." && $0 != "-" }
      #expect(p.count == q.count)
      for (u, v) in zip(p, q) { if let m = Double(u), let n = Double(v) { #expect(abs(m - n) < 0.06, "\(x) became \(y)") } else { #expect(u == v, "\(x) became \(y)") } }
    }
    print("all \(all.count) events in \(bytes.count) bytes")
  }
}
