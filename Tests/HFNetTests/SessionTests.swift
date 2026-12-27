import CryptoKit
import Foundation
import HFCore
import simd
import Testing
@testable import HFNet
@testable import HFSim

@Suite struct SessionTests {
  static let badNetwork = LinkConditions(latency: 0.04, jitter: 0.03, loss: 0.05, duplication: 0.02)

  /// Everything that a client shows, compared with the host once nothing moves any more.
  static func compare(_ p: Party, _ g: Party.Guest, at: SourceLocation = #_sourceLocation) {
    let a = p.host.state, b = g.session.state
    #expect(a.players.count == b.players.count, sourceLocation: at)
    for (x, y) in zip(a.players, b.players) {
      let own = y.id == g.session.localID
      #expect(x.id == y.id && x.name == y.name && x.isBot == y.isBot, sourceLocation: at)
      let d = simd_distance(x.position, y.position)
      #expect(d < (own ? 0.0005 : 0.012), "\(g.name): \(x.name) is \(d) m off", sourceLocation: at)
      #expect(x.slots == y.slots && x.reserve == y.reserve && x.activeSlot == y.activeSlot, "\(g.name): what \(x.name) carries", sourceLocation: at)
      #expect(x.mode == y.mode && x.eliminations == y.eliminations && x.placement == y.placement && x.eliminatedBy == y.eliminatedBy && x.cause == y.cause, sourceLocation: at)
      #expect(abs(x.health - y.health) < 0.011 && abs(x.damageDealt - y.damageDealt) < 0.051, sourceLocation: at)
    }
    #expect(a.items.count == b.items.count && zip(a.items, b.items).allSatisfy { $0.id == $1.id && $0.stack == $1.stack && simd_distance($0.position, $1.position) < 0.012 }, sourceLocation: at)
    #expect(zip(a.doors, b.doors).allSatisfy { $0.target == $1.target && abs($0.angle - $1.angle) < 0.003 }, sourceLocation: at)
    #expect(a.projectiles.count == b.projectiles.count && a.winner == b.winner && a.phase == b.phase && a.seed == b.seed, sourceLocation: at)
  }

  static func eliminations(_ e: [GameEvent]) -> [String] {
    e.compactMap { if case .eliminated(let a, let b, let k, let n) = $0 { "\(a.rawValue) by \(b.rawValue) with \(k), \(n)." } else { nil } }
  }

  @Test func everybodySeesTheSameLobby() {
    let p = Party(Self.badNetwork)
    let a = p.invite("Husky"), b = p.invite("Husky")
    p.run(until: { [a, b].allSatisfy { $0.session.lobby.members.count == 3 } }, atMost: 5)
    #expect(p.host.lobby.members.map(\.name) == ["Host", "Husky", "Husky 2"])
    #expect(a.session.lobby.members.map(\.name) == ["Host", "Husky", "Husky 2"])
    #expect(a.session.lobby.members.filter(\.isLocal).count == 1 && b.session.lobby.members.filter(\.isLocal).count == 1)
    #expect(p.hostNotices.contains(.joined("Husky")) && p.hostNotices.contains(.joined("Husky 2")))

    var s = MatchSettings()
    s.totalPlayers = 24; s.botSkill = 1; s.stormPace = 2; s.season = "winter"; s.dayTime = "night"
    p.host.setSettings(s)
    b.session.setProfile(PlayerProfile(name: "Paws\n\u{202E}", skin: "goalie"))
    p.run(2)
    #expect(a.session.lobby.settings == s)
    let paws = a.session.lobby.members.first { !$0.isHost && !$0.isLocal }
    #expect(paws?.name == "Paws" && paws?.skin == "goalie")
    #expect(p.listener.advertisement?.players == 3 && p.listener.advertisement?.inProgress == false)

    b.session.leave()
    p.run(2)
    #expect(p.host.lobby.members.count == 2 && a.session.lobby.members.count == 2)
    #expect(p.hostNotices.contains(.left("Paws")) && a.has(.left("Paws")))
    p.host.remove(member: a.session.lobby.members.first(where: \.isLocal)!.id)
    p.run(1)
    #expect(a.has(.ended(.removed)) && p.host.lobby.members.count == 1)
  }

  @Test func aMatchLooksTheSameForEverybody() {
    for (i, c) in [LinkConditions(latency: 0.002, jitter: 0.002), Self.badNetwork].enumerated() {
      let p = Party(c, guests: 3, players: 12, seed: UInt64(i + 3))
      p.start()
      #expect(Set(p.guests.map(\.session.localID)).count == 3)
      p.hostWalk = Wanderer(1)
      for (k, g) in p.guests.enumerated() { g.walk = Wanderer(UInt64(k + 10)) }
      p.run(40)
      let s = p.guests.map { $0.session.prediction }
      p.settle()
      for g in p.guests { Self.compare(p, g) }
      for (g, s) in zip(p.guests, s) {
        let e = g.otherError.sorted()
        print("network \(i), \(g.name): corrected \(s.corrected) of \(s.compared), error mean \(s.meanError) max \(s.maxError) m, lead \(s.lead), delay \(s.delay) ticks; "
          + "others off by median \(e[e.count / 2]) p99 \(e[e.count * 99 / 100]) m; steps \(g.ownStep) / \(g.otherStep) m; late inputs \(p.host.substitutedInputs)")
      }
    }
  }

  @Test func refusesWhoDoesNotFit() {
    let p = Party()
    let other = p.invite("Other campus", content: 8)
    p.run(1)
    #expect(other.has(.ended(.differentCampus)))
    // Another version, with a packet as a future one might send it.
    for (version, problem) in [(NetProtocol.version + 1, UInt8(1)), (0, 1)] {
      let l = p.network.connect(p.listener, from: "stranger")
      var h = Handshake(.hello, salt: 5, body: [])
      h.version = version
      l.send(h.bytes)
      p.run(0.1)
      let answer = l.receive().first.flatMap { Handshake($0.bytes) }
      #expect(answer?.kind == .deny && answer?.body == [problem] && answer?.version == NetProtocol.version && answer?.salt == 5)
    }
    for i in 1..<NetProtocol.maxPeople { p.invite("G\(i)") }
    p.run(until: { p.host.lobby.members.count == NetProtocol.maxPeople }, atMost: 5)
    let late = p.invite("One too many")
    p.run(1)
    #expect(late.has(.ended(.full)))
    #expect(p.guests.dropFirst().dropLast().allSatisfy { $0.session.stage == .lobby })
    #expect(SessionProblem.differentVersion(hostIsNewer: true).message.contains("newer"))
  }

  @Test func givesUpWhenNobodyAnswers() {
    let p = Party()
    p.hostHasStopped = true
    let g = p.invite("Lonely")
    p.run(until: { g.session.stage == .ended }, atMost: 12)
    #expect(g.has(.ended(.noAnswer)))
  }

  @Test func whoeverComesLateWatches() {
    let p = Party(Self.badNetwork, guests: 1, players: 10)
    p.start()
    p.run(5)
    let late = p.invite("Late")
    p.run(until: { late.session.stage == .match }, atMost: 5)
    #expect(late.session.localID == .none && late.session.state.players.count == 10)
    late.session.watching = PlayerID(rawValue: 3)
    p.run(until: { late.session.state.items.count > 290 }, atMost: 5)
    p.run(3)
    // The one that is watched comes with everything the camera needs.
    let a = p.host.state.players[3], b = late.session.state.players[3]
    #expect(abs(b.motor.boom - a.motor.boom) < 1.5 && b.motor.boom != PlayerState(id: .none, name: "", skin: "", isBot: false).motor.boom)
    #expect(p.listener.advertisement?.inProgress == true)
    p.settle()
    Self.compare(p, late)
    // In the next match everybody plays.
    p.host.returnToLobby()
    p.run(1)
    #expect(late.has(.backInLobby) && late.session.stage == .lobby && late.session.localID == .none)
    p.host.startMatch(seed: 9)
    p.run(2)
    #expect(late.session.stage == .match && late.me?.name == "Late")
    #expect(late.session.state.tick > 60 && late.session.state.tick < 200)
  }

  @Test func returnsAfterADrop() {
    let p = Party(LinkConditions(latency: 0.005, jitter: 0.005, loss: 0.02), guests: 2, players: 8)
    p.start()
    let g = p.guests[0]
    g.walk = Wanderer(4)
    p.guests[1].walk = Wanderer(5)
    p.run(5)
    let id = g.session.localID, body = p.host.state.player(id)!.position
    // The Wi-Fi is gone for six seconds, and the old path never works again.
    g.isOffline = true
    p.run(2.5)
    #expect(g.has(.interrupted) && g.session.isInterrupted)
    p.run(3.5)
    let gone = p.hostNotices.contains(.dropped(g.name)) && p.host.state.player(id)?.connected == false && p.guests[1].has(.dropped(g.name))
    #expect(gone)
    let old = g.links
    g.isOffline = false
    for l in old { l.isCut = true }
    let waited = p.run(until: { !g.session.isInterrupted }, atMost: 10)
    print("back after \(waited) more seconds, \(g.links.count) links")
    p.run(1)
    #expect(g.notices.last == .restored && g.session.stage == .match && g.session.localID == id)
    let isBack = p.hostNotices.contains(.returned(g.name)) && p.host.state.player(id)?.connected == true && p.guests[1].has(.returned(g.name))
    #expect(isBack)
    #expect(p.hostNotices.filter { $0 == .joined(g.name) }.count == 1)
    #expect(simd_distance(p.host.state.player(id)!.position, body) > 0)
    let before = p.host.state.player(id)!.position
    p.run(4)
    #expect(simd_distance(p.host.state.player(id)!.position, before) > 0.5, "plays on")
    p.settle()
    for g in p.guests { Self.compare(p, g) }
  }

  @Test func aShortInterruptionNeedsNoNewConnection() {
    let p = Party(guests: 1, players: 4)
    p.start()
    let g = p.guests[0]
    g.walk = Wanderer(4)
    p.run(2)
    g.links[0].isCut = true
    p.run(1.5)
    g.links[0].isCut = false
    p.run(3)
    #expect(!g.has(.interrupted) && g.links.count == 1)
    p.settle()
    Self.compare(p, g)
  }

  @Test func whoeverStaysAwayIsOut() {
    let p = Party(guests: 2, players: 5)
    p.start()
    let g = p.guests[0], id = g.session.localID
    g.hasStopped = true
    p.run(30)
    #expect(p.host.state.player(id)?.isAlive == true)
    p.run(35)
    #expect(p.host.state.player(id)?.isAlive == false && p.hostNotices.contains(.left(g.name)) && p.guests[1].has(.left(g.name)))
    #expect(p.guests[1].session.state.player(id)?.isAlive == false)
  }

  @Test func theEndOfTheHostIsTheEndForAll() {
    for says in [true, false] {
      let p = Party(LinkConditions(latency: 0.01, loss: 0.1), guests: 3, players: 6)
      p.start()
      p.run(1)
      if says { p.host.leave() }
      p.hostHasStopped = true
      let t = p.run(until: { p.guests.allSatisfy { $0.session.stage == .ended } }, atMost: 25)
      print("host \(says ? "left" : "vanished"): over after \(t) s")
      #expect(p.guests.allSatisfy { $0.has(.ended(says ? .hostLeft : .hostLost)) })
      if says { #expect(t < 0.2 && p.listener.isClosed) }
    }
  }

  @Test func strangersCannotInterfere() {
    let p = Party(guests: 2, players: 8)
    p.start()
    p.guests[0].walk = Wanderer(1)
    var g = SeededRandom(seed: 3), seen: [[UInt8]] = []
    let links = (0..<20).map { p.network.connect(p.listener, from: "stranger \($0)") }
    var ticks = 0
    p.run(10) {
      ticks += 1
      guard ticks % 4 == 0 else { return }
      for l in links {
        // Noise, handshakes with nonsense in them, and packets that look like ours.
        var d = g.bytes(g.int(300))
        if g.chance(0.5), d.count > 3 { d[0] = 0x48; d[1] = 0x46; d[2] = UInt8(g.int(6)); d[3] = 1; if d.count > 4 { d[4] = 0 } } else if !d.isEmpty { d[0] = Channel.magic }
        l.send(d)
      }
      // The same on the address of somebody who plays: forged, and repeated.
      p.guests[0].links[0].send(g.bytes(g.int(200)))
      p.guests[1].links[0].send([Channel.magic] + g.bytes(100))
      p.guests[0].links[0].peer?.send([Channel.magic] + g.bytes(100))
    }
    seen.removeAll()
    #expect(p.host.lobby.members.count == 3 && p.guests.allSatisfy { $0.session.stage == .match })
    p.settle()
    for g in p.guests { Self.compare(p, g) }
  }

  @Test func aFullMatchWithEliminations() {
    var o = PracticeMatch.Options()
    o.isDeadly = true
    o.flight = 1
    o.hunts = true
    let p = Party(LinkConditions(latency: 0.01, jitter: 0.01, loss: 0.03), guests: 3, players: 14, o)
    p.start()
    p.hostWalk = Wanderer(3)
    for (i, g) in p.guests.enumerated() { g.walk = Wanderer(UInt64(i + 20)) }
    let t = p.run(until: { p.host.state.phase == .finished }, atMost: 600)
    p.settle(3)
    let truth = Self.eliminations(p.hostEvents)
    print("match of \(t) s, \(truth.count) eliminations")
    for g in p.guests {
      Self.compare(p, g)
      #expect(Self.eliminations(g.events).sorted() == truth.sorted())
      #expect(g.events.contains { if case .victory(let w) = $0 { w == p.host.state.winner } else { false } })
    }
  }

  @Test func fortyPlayersAndTwoThousandItems() {
    for c in [LinkConditions(latency: 0.002, jitter: 0.002), Self.badNetwork] {
      var o = PracticeMatch.Options()
      o.items = 2000
      let p = Party(c, guests: 6, players: 40, o)
      p.start()
      let filled = p.run(until: { p.guests.allSatisfy { $0.session.state.items.count > 1990 } }, atMost: 20)
      p.hostWalk = Wanderer(1)
      for (i, g) in p.guests.enumerated() { g.walk = Wanderer(UInt64(i + 40)) }
      _ = p.host.statistics(p.network.now)
      var peak = 0.0, sum = 0.0, n = 0.0
      let clock = ContinuousClock(), begin = clock.now
      for _ in 0..<20 {
        p.run(1)
        for (_, s) in p.host.statistics(p.network.now) { peak = max(peak, s.bytesOut); sum += s.bytesOut; n += 1 }
      }
      let took = clock.now - begin
      let up = p.guests.compactMap { $0.session.statistics(p.network.now).values.first?.bytesOut }
      print("40 players, latency \(c.latency): all items after \(filled) s, down \(Int(sum / n)) B/s on average, at most \(Int(peak)) B/s in one second, up \(Int(up.max() ?? 0)) B/s, 20 s of host and 6 guests took \(took)")
      #expect(peak < 60_000)
      p.settle()
      for g in p.guests { Self.compare(p, g) }
    }
  }
}
