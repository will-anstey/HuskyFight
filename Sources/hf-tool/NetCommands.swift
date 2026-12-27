import Foundation
import HFCore
import HFSim
import HFWorld
import simd

#if canImport(HFNet)
import HFNet

/// Matches over the local network without a window, for testing. Every process is one player:
///
///     hf-tool net-host --name Ann --people 3 --players 20 --log /tmp/host.json &
///     hf-tool net-join --name Ben --log /tmp/ben.json &        (three times)
///     hf-tool net-compare /tmp/host.json /tmp/ben.json ...
///
/// With --scene on every side, the host puts people in front of windows, into a lift, onto a train and under one instead.
///
/// The people play by a simple script. The logs say who saw what, and net-compare checks that against the host.
enum NetCommands {
  static let help = """
    net-host [--name Ann] [--people 3] [--players 20] [--seed 5] [--pace 4] [--matches 1] [--limit 900] [--world test|campus|trains] [--scene] [--port n] [--log file] | \
    net-join [--find name | --address ip --port n] [--name Ben] [--latency ms] [--jitter ms] [--loss percent] [--idle] [--scene] [--world test|campus|trains] [--log file] | \
    net-browse [--seconds 5] | net-compare <host.json> <client.json>...
    """

  static func run(_ args: [String]) throws {
    let o = Options(args.dropFirst())
    setlinebuf(stdout)
    for s in [SIGINT, SIGTERM] { signal(s) { _ in NetCommands.stopRequested = true } }
    switch args.first {
    case "net-host": try host(o)
    case "net-join": try join(o)
    case "net-browse": browse(o)
    case "net-compare": try NetComparison.run(Array(args.dropFirst()))
    default: print(help)
    }
  }

  nonisolated(unsafe) fileprivate static var stopRequested = false

  private static func world(_ o: Options) throws -> CampusWorld {
    let name = o.string("world", "test")
    return name == "trains" ? .testWorld(trains: true) : try loadWorld(name)
  }

  // MARK: Host

  private static func host(_ o: Options) throws {
    let world = try world(o), nav = try? NavWorld(world: world)
    var settings = MatchSettings()
    settings.totalPlayers = o.int("players", 20)
    settings.stormPace = o.float("pace", 4)
    settings.botSkill = o.float("skill", 0.5)
    let session = NetSession.host(world: world, nav: nav, profile: PlayerProfile(name: o.string("name", "Ann"), skin: "husky"), settings: settings,
                                  port: UInt16(o.int("port", Int(NetProtocol.port))))
    say("session open")
    var table = Table(session, world, o), said = false, played = 0, finished = 0, ready = 0.0, stage = o.has("scene") ? Stage(world) : nil
    let people = o.int("people", 3), limit = o.float("limit", 900)
    while session.stage != .ended, !stopRequested {
      if session.stage == .match, let s = session.simulation { stage?.direct(s) }
      table.tick()
      if !said, let p = session.port { said = true; say("listening on port \(p)") }
      let here = session.lobby.members.filter(\.connected).count
      if session.stage == .lobby, here > people {
        // A moment for everybody to get the list of players.
        if ready == 0 { ready = NetClock.now() + 1 } else if NetClock.now() > ready {
          ready = 0
          session.startMatch(seed: UInt64(o.int("seed", 5) + played))
          played += 1
        }
      }
      if session.stage == .match {
        finished = session.state.phase == .finished ? finished + 1 : 0
        if finished == 240 || session.state.tick > UInt32(limit * 60) {
          table.finish()
          if played >= o.int("matches", 1) { break }
          finished = 0
          session.returnToLobby()
        }
      }
    }
    if session.stage == .match { table.finish() }
    session.leave()
    say("left")
  }

  // MARK: Client

  private static func join(_ o: Options) throws {
    let world = try world(o)
    var bad: LinkConditions?
    if o.has("latency") || o.has("jitter") || o.has("loss") {
      bad = LinkConditions(latency: Double(o.float("latency", 0)) / 1000, jitter: Double(o.float("jitter", 0)) / 1000, loss: Double(o.float("loss", 0)) / 100)
    }
    let me = PlayerProfile(name: o.string("name", "Ben"), skin: "husky")
    let session: NetSession
    if o.has("address") {
      session = .join(address: o.string("address", "127.0.0.1"), port: UInt16(o.int("port", Int(NetProtocol.port))), world: world, profile: me, conditions: bad)
    } else {
      let browser = LANBrowser(), begin = NetClock.now()
      browser.start()
      var game: LANBrowser.Game?
      while game == nil, !stopRequested {
        game = browser.games.first { $0.isCompatible && (!o.has("find") || $0.hostName == o.string("find", "")) }
        usleep(5000)
        if NetClock.now() - begin > 30 { throw Complaint(browser.problem?.message ?? "nobody hosts a game here") }
      }
      guard let game else { return }
      say("found \(game.hostName), \(game.players) of \(game.capacity), after \(ms(NetClock.now() - begin))")
      browser.stop()
      session = .join(game, world: world, profile: me, conditions: bad)
    }
    var table = Table(session, world, o)
    while session.stage != .ended, !stopRequested { table.tick() }
    table.finish()
    if stopRequested { session.leave(); say("left") }
  }

  private static func browse(_ o: Options) {
    let browser = LANBrowser(), begin = NetClock.now()
    var last: [LANBrowser.Game] = [], problem: SessionProblem?
    browser.start()
    while NetClock.now() - begin < Double(o.float("seconds", 5)), !stopRequested {
      if browser.games != last || browser.problem != problem {
        last = browser.games
        problem = browser.problem
        say("\(problem?.message ?? "") games: " + last.map { "\($0.hostName) \($0.players)/\($0.capacity)\($0.inProgress ? " playing" : "")\($0.isCompatible ? "" : " (other version)")" }.joined(separator: ", "))
      }
      usleep(5000)
    }
  }

  static func say(_ s: String) { print(String(format: "%.3f ", Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 10000)) + s) }
  static func ms(_ s: Double) -> String { String(format: "%.0f ms", s * 1000) }

  // MARK: One person

  /// Runs a session at 60 ticks per second and writes down what it shows.
  private struct Table {
    let session: NetSession
    let world: CampusWorld
    var script: ScriptedPlayer
    let isIdle: Bool, isActor: Bool
    let file: String?
    var log = NetLog()
    var next = NetClock.now()
    var ticks = 0
    var cpu = 0.0, wall = 0.0, simulated = 0.0
    var busiest = 0.0
    var endedAt = 0.0
    var lastPast: UInt32 = 0
    var roofs: [PlayerID: (car: UInt32, at: SIMD3<Float>, ticks: Int)] = [:]

    init(_ s: NetSession, _ w: CampusWorld, _ o: Options) {
      session = s
      world = w
      isIdle = o.has("idle")
      isActor = o.has("scene")
      file = o.has("log") ? o.string("log", "") : nil
      let name = o.string("name", "Ann")
      script = ScriptedPlayer(seed: name.utf8.reduce(UInt64(o.int("seed", 5))) { $0 &* 131 &+ UInt64($1) })
      log.name = name
      log.isHost = s.isHost
    }

    mutating func tick() {
      next += 1.0 / 60
      var now = NetClock.now()
      if next > now { usleep(UInt32((next - now) * 1e6)); now = NetClock.now() }
      if next < now - 0.1 { next = now }
      ticks += 1

      for n in session.poll() {
        log.notices.append("\(n)")
        switch n {
        case .matchStarted: begin()
        case .ended(let p): NetCommands.say("ended: \(p.message)")
        case .lobbyChanged: break
        default: NetCommands.say("\(n)")
        }
      }
      let s = session.state, me = s.player(session.localID)
      if me?.isAlive != true { session.watching = s.players.first(where: \.isAlive)?.id }
      var input = PlayerInput()
      if !isIdle, session.stage == .match, s.phase != .finished, let me { input = isActor ? script.act(s, me, world) : script.input(s, me, world) }
      for e in session.send(input) {
        switch e {
        case .eliminated(let p, let by, let k, let place): log.eliminations.append("\(p.rawValue) by \(by.rawValue) with \(k), place \(place)")
        case .victory(let p): log.winner = p.rawValue; NetCommands.say("\(session.state.player(p)?.name ?? "?") wins")
        case .damage(_, let by, let n, _, _, _) where by == session.localID: log.damage += n
        case .glassBroken(let pane, _, _, _): log.glass.append(pane)
        case .trainHorn: log.horns += 1
        case .elevator(_, .arrived, _): log.arrivals += 1
        default: break
        }
      }
      if session.stage == .match { record() }
      if ticks % 60 == 0 { measure() }
    }

    private mutating func begin() {
      let notices = log.notices
      log = NetLog()
      (log.name, log.isHost, log.notices) = (session.lobby.members.first(where: \.isLocal)?.name ?? "?", session.isHost, notices)
      log.localID = session.localID.rawValue
      log.seed = session.state.seed
      cpu = usedCPU()
      wall = NetClock.now()
      simulated = session.simulationTime
      endedAt = 0
      lastPast = 0
      NetCommands.say("match \(session.state.seed) with \(session.state.players.count) players, I am \(session.localID.rawValue)")
    }

    private mutating func record() {
      let s = session.state
      watchRides(s)
      if session.isHost { if (s.tick + 3) % 30 <= 4 { log.moments.append(.init(Double(s.tick), s)) } } else {
        let t = session.prediction.shownTick
        if UInt32(t) != lastPast, UInt32(t) % 30 == 0 { log.moments.append(.init(t, s)) }
        lastPast = UInt32(t)
        if s.tick % 30 == 0, let me = s.player(session.localID), me.isAlive { log.own.append(.init(tick: s.tick, place: me.position)) }
      }
      if s.phase == .finished {
        if endedAt == 0 { endedAt = NetClock.now() }
        if log.end == nil, NetClock.now() - endedAt > 2.5 { log.end = s }
      }
    }

    /// How well everybody stays on the floor of a lift or in place on the roof of a train, as this Mac shows it.
    private mutating func watchRides(_ s: MatchState) {
      let m = world.collision.movers!
      for p in s.players where p.isAlive && p.mode == .grounded {
        if let k = m.cab(at: p.position), m.elevator(k).speed != 0 {
          log.liftTicks += 1
          log.liftError = max(log.liftError, abs(p.position.y - m.elevator(k).y))
        }
        guard let c = m.cars.first(where: { abs(p.position.y - $0.position.y - $0.top) < 0.2 && simd_distance(SIMD2(p.position.x, p.position.z), SIMD2($0.position.x, $0.position.z)) < $0.halfLength && $0.speed > 1 }) else { roofs[p.id] = nil; continue }
        let q = c.transform.inverse * SIMD4(p.position, 1), at = SIMD3(q.x, q.y, q.z)
        // From the second tick on, because the picture changes from one place to the other in between.
        guard let r = roofs[p.id], r.car == c.id else { roofs[p.id] = (c.id, at, 0); continue }
        if r.ticks == 20 { roofs[p.id]!.at = at }
        roofs[p.id]!.ticks += 1
        // Later the edge of the world may hold somebody back while the train drives on.
        guard (21...300).contains(r.ticks) else { continue }
        log.roofTicks += 1
        log.roofError = max(log.roofError, simd_distance(at, r.at))
      }
    }

    private mutating func measure() {
      let now = NetClock.now()
      for (id, q) in session.statistics(now) {
        guard session.stage == .match else { continue }
        log.down["\(id.rawValue)", default: []].append(session.isHost ? q.bytesOut : q.bytesIn)
        log.up["\(id.rawValue)", default: []].append(session.isHost ? q.bytesIn : q.bytesOut)
        log.packets["\(id.rawValue)", default: []].append(session.isHost ? q.packetsOut : q.packetsIn)
        log.roundTrip["\(id.rawValue)"] = q.roundTrip
        log.loss["\(id.rawValue)"] = q.loss
      }
      guard ticks % 600 == 0, session.stage == .match else { return }
      let s = session.state, p = session.prediction
      NetCommands.say("\(s.phase) \(Int(s.phaseTime)) s, tick \(s.tick), \(s.aliveCount) left" + (session.isHost ? "" : ", displaced \(p.displaced) of \(p.compared), lead \(p.lead), others \(String(format: "%.1f", p.delay)) ticks behind"))
    }

    private func usedCPU() -> Double {
      var u = rusage()
      getrusage(RUSAGE_SELF, &u)
      return Double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + Double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6
    }

    mutating func finish() {
      guard wall > 0 else { return }
      let took = NetClock.now() - wall, p = session.prediction
      log.cpu = (usedCPU() - cpu) / took
      log.simulation = (session.simulationTime - simulated) / took
      log.seconds = took
      if log.end == nil { log.end = session.state }
      log.compared = p.compared
      log.corrected = p.corrected
      log.displaced = p.displaced
      log.meanError = p.meanError
      log.maxError = p.maxError
      log.late = Dictionary(uniqueKeysWithValues: session.substitutedInputs.map { ("\($0.key.rawValue)", $0.value) })
      func mean(_ d: [String: [Double]]) -> Double { let a = d.values.flatMap(\.self); return a.isEmpty ? 0 : a.reduce(0, +) / Double(a.count) }
      NetCommands.say(String(format: "%.0f s of match; CPU %.1f %% of a core, simulation %.1f %%; down %.1f kB/s (most in a second %.1f), up %.1f kB/s; ", took, log.cpu * 100, log.simulation * 100,
                             mean(log.down) / 1000, (log.down.values.flatMap(\.self).max() ?? 0) / 1000, mean(log.up) / 1000)
        + (session.isHost ? "late inputs \(log.late)" : String(format: "%d snapshots compared, news in %d, displaced in %d, error mean %.5f m, max %.2f m", p.compared, p.corrected, p.displaced, p.meanError, p.maxError)))
      if let file {
        do { try JSONEncoder().encode(log).write(to: URL(fileURLWithPath: file)) } catch { NetCommands.say("log: \(error)") }
      }
      wall = 0
    }
  }
}

/// What one process has seen of a match.
struct NetLog: Codable {
  struct Moment: Codable {
    /// A tick on the host, any moment between two ticks on a client.
    var time: Double
    var places: [SIMD3<Float>] = []
    var modes: [UInt8] = []
    var health: [Float] = []
    /// Everything that somebody carries, as a number.
    var bags: [UInt32] = []
    /// Items and containers.
    var things = 0

    init(_ t: Double, _ s: MatchState) {
      time = t
      things = s.items.count + s.containers.count
      for p in s.players {
        places.append(p.position)
        modes.append(p.mode.rawValue)
        health.append(p.health)
        var h: UInt32 = 2_166_136_261
        for v in p.slots.flatMap({ [Int($0.kind.rawValue), Int($0.rarity.rawValue), $0.count, $0.loaded] }) + p.reserve { h = (h ^ UInt32(truncatingIfNeeded: v)) &* 16_777_619 }
        bags.append(h)
      }
    }
  }
  struct Step: Codable { var tick: UInt32; var place: SIMD3<Float> }

  var name = "", isHost = false
  var localID = PlayerID.none.rawValue, winner = PlayerID.none.rawValue
  var seed: UInt64 = 0
  var moments: [Moment] = []
  var own: [Step] = []
  var eliminations: [String] = []
  var notices: [String] = []
  var damage: Float = 0
  var end: MatchState?
  /// Bytes and packets per second, by lobby place.
  var down: [String: [Double]] = [:], up: [String: [Double]] = [:], packets: [String: [Double]] = [:]
  var roundTrip: [String: Double] = [:], loss: [String: Double] = [:]
  /// Share of a processor core.
  var cpu = 0.0, simulation = 0.0
  var seconds = 0.0
  var compared = 0, corrected = 0, displaced = 0
  var meanError = 0.0
  var maxError: Float = 0
  var late: [String: Int] = [:]
  /// Panes in the order of their events, and other events about the world.
  var glass: [UInt32] = [], horns = 0, arrivals = 0
  var liftTicks = 0, roofTicks = 0
  var liftError: Float = 0, roofError: Float = 0
}

/// Holds what the clients saw against what happened on the host.
enum NetComparison {
  static func run(_ files: [String]) throws {
    let logs = try files.map { try JSONDecoder().decode(NetLog.self, from: Data(contentsOf: URL(fileURLWithPath: $0))) }
    guard let h = logs.first, h.isHost, let end = h.end else { throw Complaint("the first log has to be that of the host") }
    let ticks = Dictionary(h.moments.map { (Int($0.time), $0) }) { a, _ in a }
    print("host \(h.name): seed \(h.seed), \(Int(h.seconds)) s, \(h.eliminations.count) eliminations, winner \(h.winner), phase \(end.phase)")
    var allGood = true
    func check(_ ok: Bool, _ what: String) -> String { if !ok { allGood = false }; return "\(what) \(ok ? "same" : "DIFFERENT")" }
    for c in logs.dropFirst() {
      var others: [Float] = [], near: [Float] = [], bags = 0, sameBags = 0, sameHealth = 0
      for m in c.moments {
        let t = Int(m.time), f = Float(m.time - Double(t))
        guard let a = ticks[t], let b = ticks[t + 1] else { continue }
        // Somebody who jumps from one place to another does so a snapshot later here.
        let around = (t - 3...t).compactMap { ticks[$0] }
        for i in m.places.indices where i != Int(c.localID) && i < a.places.count {
          guard ![MoveMode.aboard, .eliminated].map(\.rawValue).contains(a.modes[i]), around.allSatisfy({ $0.modes[i] == b.modes[i] || simd_distance($0.places[i], b.places[i]) < 8 }) else { continue }
          let d = simd_distance(lerp(a.places[i], b.places[i], f), m.places[i])
          others.append(d)
          if Int(c.localID) < m.places.count, simd_distance(m.places[Int(c.localID)], m.places[i]) < 90 { near.append(d) }
          bags += 1
          if m.bags[i] == a.bags[i] || m.bags[i] == b.bags[i] { sameBags += 1 }
          if abs(m.health[i] - a.health[i]) < 0.02 || abs(m.health[i] - b.health[i]) < 0.02 { sameHealth += 1 }
        }
      }
      let own = c.own.compactMap { s in ticks[Int(s.tick)].map { simd_distance($0.places[Int(c.localID)], s.place) } }
      print("\(c.name) (player \(c.localID)), \(Int(c.seconds)) s:")
      print("  others as shown, against the host at that moment: \(spread(others)); within 90 m: \(spread(near))")
      print("  own player as shown, against the host at the same tick: \(spread(own))")
      print("  what others carry: equal in \(sameBags) of \(bags) samples, health in \(sameHealth)")
      print("  prediction: \(c.compared) snapshots compared, news in \(c.corrected), another place in \(c.displaced), error mean \(String(format: "%.5f", c.meanError)) m, largest \(String(format: "%.2f", c.maxError)) m")
      print("  round trip \(String(format: "%.1f", (c.roundTrip["0"] ?? 0) * 1000)) ms, loss \(String(format: "%.1f", (c.loss["0"] ?? 0) * 100)) %, CPU \(String(format: "%.1f", c.cpu * 100)) %")
      print("  corrections per minute: \(String(format: "%.1f", Double(c.corrected) * 60 / max(c.seconds, 1))), of the place \(String(format: "%.1f", Double(c.displaced) * 60 / max(c.seconds, 1)))")
      let known = c.moments.first { m in ticks[Int(m.time)].map { abs($0.things - m.things) <= 3 } ?? false }
      if let known, let first = c.moments.first { print("  all \(known.things) items and containers known \(String(format: "%.1f", (known.time - first.time) / 60 + 0.25)) s after the first picture") }
      if c.liftTicks + c.roofTicks + c.glass.count + c.horns > 0 {
        print("  glass broken in \(c.glass.count) events, \(c.horns) horns, \(c.arrivals) lifts arrived; people in moving lifts for \(c.liftTicks) ticks, off the floor by at most \(String(format: "%.3f", c.liftError)) m; on trains for \(c.roofTicks) ticks, shifted by at most \(String(format: "%.3f", c.roofError)) m")
      }
      guard let e = c.end else { print("  no final state"); allGood = false; continue }
      let still = zip(end.players, e.players).filter { !$0.0.isAlive }
      let results = [
        check(h.eliminations.sorted() == c.eliminations.sorted(), "eliminations"),
        check(h.winner == c.winner && end.winner == e.winner, "winner"),
        check(zip(end.players, e.players).allSatisfy { $0.slots == $1.slots && $0.reserve == $1.reserve && $0.armorKind == $1.armorKind && abs($0.armor - $1.armor) < 0.02 }, "inventories"),
        check(zip(end.players, e.players).allSatisfy { $0.placement == $1.placement && $0.eliminations == $1.eliminations && $0.eliminatedBy == $1.eliminatedBy && $0.cause == $1.cause && abs($0.damageDealt - $1.damageDealt) < 0.1 }, "results"),
        check(still.allSatisfy { simd_distance($0.0.position, $0.1.position) < 0.015 }, "last places"),
        check(end.items.count == e.items.count && zip(end.items, e.items).allSatisfy { $0.id == $1.id && $0.stack == $1.stack && simd_distance($0.position, $1.position) < 0.015 }, "\(end.items.count) items"),
        check(zip(end.containers, e.containers).allSatisfy { $0.id == $1.id && $0.opened == $1.opened }, "\(end.containers.count) containers"),
        check(end.brokenPanes.sorted() == e.brokenPanes.sorted() && end.doors.map(\.broken) == e.doors.map(\.broken), "\(end.brokenPanes.count) panes and \(end.doors.count { $0.broken }) doors broken"),
        check(end.elevators == e.elevators, "\(end.elevators.count) lifts"),
      ]
      print("  at the end: " + results.joined(separator: ", "))
    }
    print(allGood ? "ALL THE SAME" : "NOT THE SAME")
    if !allGood { exit(1) }
  }

  private static func spread(_ a: [Float]) -> String {
    guard !a.isEmpty else { return "no samples" }
    let s = a.sorted()
    func at(_ q: Double) -> String { String(format: "%.3f", s[min(s.count - 1, Int(Double(s.count) * q))]) }
    return "median \(at(0.5)), 95 % \(at(0.95)), 99 % \(at(0.99)), worst \(at(1)) m (\(s.count) samples)"
  }
}

/// Directs a match with --scene: people 1 and 2 break glass, ride in a lift and on a train, and are run over.
struct Stage {
  private let world: CampusWorld
  private var step = 0
  private var due: UInt32 = 0

  init(_ w: CampusWorld) { world = w }

  mutating func direct(_ sim: Simulation) {
    let now = sim.state.tick
    guard sim.state.phase != .lobby, now >= due, sim.state.players.count > 2 else { return }
    step += 1
    due = now + 60
    switch step {
    case 1:
      let window = self.window(), lift = world.elevators.indices.max { world.elevators[$0].stops.count < world.elevators[$1].stops.count }!, e = world.elevators[lift]
      NetCommands.say("scene: \(world.collision.panes.count) panes, \(world.elevators.count) lifts, one with \(e.stops.count) stops, \(world.trains.lines.count) lines")
      sim.debugEdit { s in
        s.phase = .playing
        s.airship.active = false
        s.storm.timer = 10_000
        s.elevators[lift] = ElevatorState(at: 0)
        for i in s.players.indices {
          s.players[i].mode = .grounded
          s.players[i].velocity = .zero
          s.players[i].position = i == 1 ? window.place : window.place + window.back * 3
          s.players[i].slots[0] = ItemStack(.blizzard, rarity: .junior, loaded: 4000)
        }
        s.players[2].position = SIMD3(e.position.x, e.stops[0].y + 0.02, e.position.z)
      }
      due = now + 60 * 24
    case 2:
      // Somewhere on the surface, with some way to go.
      let seconds = TrainSchedule.time(tick: now), later = Dictionary(world.trains.cars(at: seconds + 7).map { ($0.id, $0) }) { a, _ in a }
      guard let c = world.trains.cars(at: seconds).first(where: { c in c.index > 0 && c.speed > 5 && c.position.y > -3 && later[c.id].map { $0.speed > 3 && $0.position.y > -3 } ?? false }) else { step -= 1; return }
      NetCommands.say("scene: on the roof of \(world.trains.lines[c.line].name) at \(c.speed) m/s")
      sim.debugEdit { s in
        s.players[2].position = c.position + SIMD3(0, c.top + 0.02, 0)
        s.players[2].velocity = .zero
        s.players[2].mode = .grounded
      }
      due = now + 60 * 6
    case 3, 4:
      let who = step == 3 ? 1 : 2
      guard sim.state.players[who].isAlive else { return }
      let fronts = world.trains.cars(at: TrainSchedule.time(tick: now) + 6).filter { $0.index == 0 && $0.speed > 5 }.map { $0.position + forward(yaw: $0.yaw) * $0.halfLength }
      guard let p = fronts.first(where: { p in world.collision.playBounds.min.x < p.x && p.x < world.collision.playBounds.max.x && world.collision.playBounds.min.z < p.z && p.z < world.collision.playBounds.max.z
        && (world.collision.ground(below: p + SIMD3(0, 0.5, 0), lift: 0.2).map { abs($0.position.y - p.y) < 0.6 } ?? false) }) else { step -= 1; return }
      NetCommands.say("scene: \(sim.state.players[who].name) stands on the track at \(p)")
      sim.debugEdit { s in
        s.players[who].position = p + SIMD3(0, 0.05, 0)
        s.players[who].velocity = .zero
        s.players[who].mode = .grounded
      }
      due = now + 60 * 12
    default: due = .max
    }
  }

  /// A place to stand 5 m in front of a window with others beside it, and room behind.
  private func window() -> (place: SIMD3<Float>, back: SIMD3<Float>) {
    let w = world.collision
    for (i, g) in w.panes.enumerated() where abs(g.normal.y) < 0.1 && g.size > 1 && w.panes(near: g.center, radius: 9).count > 6 {
      for n in [g.normal, -g.normal] {
        guard let h = w.ground(below: g.center + n * 5, lift: 0.2), (0.4...2.5).contains(g.center.y - h.position.y), let hit = w.raycast(from: h.position + SIMD3(0, 1.5, 0), direction: simd_normalize(g.center - h.position - SIMD3(0, 1.5, 0)), maxDistance: 9),
              hit.pane == i, w.ground(below: h.position + n * 3 + SIMD3(0, 1, 0), lift: 0.2).map({ abs($0.position.y - h.position.y) < 0.3 }) ?? false else { continue }
        return (h.position + SIMD3(0, 0.05, 0), n)
      }
    }
    return (CampusWorld.TestPlaces.open, SIMD3(0, 0, 1))
  }
}

/// Plays like somebody in a hurry: jumps out early, takes what lies around, opens what is closed and shoots at whoever comes into sight.
struct ScriptedPlayer {
  private var g: SeededRandom
  private var ticks = 0
  private var jumpAt: Float
  private var goal: SIMD3<Float>?
  private var until = 0
  private var last = SIMD3<Float>(0, 0, 0)
  private var detour = 0
  private var enemy = PlayerID.none
  private var press = false
  private var shots = 0

  init(seed: UInt64) { g = SeededRandom(seed: seed); jumpAt = g.float(0.1, 0.6) }

  mutating func input(_ s: MatchState, _ me: PlayerState, _ world: CampusWorld) -> PlayerInput {
    ticks += 1
    var n = PlayerInput()
    n.yaw = me.yaw
    n.pitch = me.pitch
    n.slot = weapon(me)
    let eye = me.position + SIMD3(0, me.eyeHeight, 0)
    switch me.mode {
    case .eliminated: return n
    case .aboard:
      if s.airship.progress > jumpAt, ticks % 8 < 4 { n.buttons = .jump }
      return n
    case .skydiving, .gliding:
      let poi = world.pois.min { simd_distance($0.center, me.position) < simd_distance($1.center, me.position) }
      let v = (poi?.center ?? me.position) - me.position
      if simd_length(SIMD2(v.x, v.z)) > 4 { n.yaw = yawPitch(of: v).yaw; n.move.y = 1 }
      return n
    default: break
    }

    if ticks % 10 == 0 {
      enemy = s.players.filter { p in p.isAlive && p.id != me.id && p.mode != .aboard && simd_distance(p.position, me.position) < 60 && world.collision.lineOfSight(from: eye, to: p.position + SIMD3(0, 1.2, 0)) }
        .min { simd_distance($0.position, me.position) < simd_distance($1.position, me.position) }?.id ?? .none
    }
    if let t = s.player(enemy), t.isAlive, Int(n.slot) < 5 {
      // The crosshair is on a line past the head, not on one out of it.
      n.yaw = me.yaw
      for _ in 0..<3 {
        let look = yawPitch(of: t.position + SIMD3(0, 1.1, 0) - CameraRig.thirdPerson(feet: me.position, state: me, yaw: n.yaw, pitch: n.pitch, world: world.collision).pivot)
        n.yaw = wrapAngle(look.yaw - me.recoil.x)
        n.pitch = look.pitch - me.recoil.y
      }
      n.move = SIMD2(sin(Float(ticks) * 0.05), 0.4)
      n.buttons = .aim
      if ticks % 6 < 3 { n.buttons.insert(.fire) }
      if me.activeItem.loaded == 0 { n.buttons.insert(.reload) }
      return n
    }

    if ticks % 30 == 0 {
      if simd_distance(last, me.position) < 0.6 { detour = 40; goal = me.position + SIMD3(g.float(-12, 12), 0, g.float(-12, 12)) }
      last = me.position
    }
    detour = max(0, detour - 1)
    let away = SIMD2(me.position.x, me.position.z) - s.storm.nextCenter
    if detour == 0, ticks % 30 == 0 || ticks > until {
      until = ticks + 240
      if simd_length(away) > s.storm.nextRadius * 0.8, s.phase == .playing { goal = SIMD3(s.storm.nextCenter.x, me.position.y, s.storm.nextCenter.y) } else {
        let armed = me.slots.count { $0.kind.isWeapon } > 2
        goal = s.items.filter { abs($0.position.y - me.position.y) < 1.5 && !(armed && $0.stack.kind.isWeapon) && simd_distance($0.position, me.position) < 25 }
          .min { simd_distance($0.position, me.position) < simd_distance($1.position, me.position) }?.position ?? goal ?? me.position + SIMD3(g.float(-30, 30), 0, g.float(-30, 30))
      }
    }
    if let goal, simd_distance(goal, me.position) < 1.2 { self.goal = nil }
    if let goal {
      n.yaw = yawPitch(of: goal - me.position).yaw
      n.pitch = -0.25
      n.move.y = 1
      n.buttons = .sprint
      if detour > 0, ticks % 20 < 4 { n.buttons.insert(.jump) }
    }
    if ticks % 12 == 0 {
      press = switch Interactions.target(for: me, in: s, world: world) {
      case .item(_, let item, let old): old == nil || (item.kind.isWeapon && item.rarity > old!.rarity)
      case .container: true
      case .door(_, let open): !open
      case .callElevator, .rideElevator, nil: false
      }
    }
    if press, ticks % 12 < 5 { n.buttons.insert(.interact) }
    return n
  }

  /// What somebody does who has been put in a certain place: in a lift, go to the far end; on a track or a roof, stand;
  /// elsewhere shoot at whole windows, one after the other, for a while.
  mutating func act(_ s: MatchState, _ me: PlayerState, _ world: CampusWorld) -> PlayerInput {
    ticks += 1
    var n = PlayerInput()
    n.yaw = me.yaw
    n.pitch = me.pitch
    let m = world.collision.movers!
    if let k = m.cab(at: me.position), k < s.elevators.count {
      let at = m.elevator(k), stops = world.elevators[k].stops.count
      guard at.speed == 0, ticks % 90 < 20 else { return n }
      n.buttons = .interact
      if ticks % 90 == 10 { n.buttons.insert(.floor); n.slot = UInt8(at.floor * 2 < stops ? stops - 1 : 0) }
      return n
    }
    guard me.id.rawValue == 1, me.mode == .grounded, shots < 20, !world.trains.isOnTrack(me.position, margin: 2) else { return n }
    if ticks % 40 == 0 {
      let eye = me.position + SIMD3(0, me.eyeHeight, 0)
      goal = world.collision.panes(near: me.position, radius: 14).lazy.map { world.collision.panes[$0].center }.filter { c in world.collision.raycast(from: eye, direction: simd_normalize(c - eye), maxDistance: 20).map { simd_distance($0.position, c) < 0.5 } ?? false }
        .min { simd_distance($0, eye) < simd_distance($1, eye) }
    }
    guard let goal else { return n }
    for _ in 0..<3 {
      let look = yawPitch(of: goal - CameraRig.thirdPerson(feet: me.position, state: me, yaw: n.yaw, pitch: n.pitch, world: world.collision).pivot)
      n.yaw = wrapAngle(look.yaw - me.recoil.x)
      n.pitch = look.pitch - me.recoil.y
    }
    n.buttons = .aim
    if ticks % 40 == 36 { n.buttons.insert(.fire); shots += 1 }
    return n
  }

  /// The first weapon with something left in it. Nothing at all means fists.
  private func weapon(_ p: PlayerState) -> UInt8 {
    UInt8(p.slots.firstIndex { $0.kind.isWeapon && $0.kind != .hockeyStick && ($0.loaded > 0 || p.reserve[Int(Arsenal.weapon($0.kind).ammo.rawValue) - 50] > 0) } ?? Int(p.activeSlot))
  }
}
#else
enum NetCommands {
  static let help = "(built without the network)"
  static func run(_ args: [String]) throws { throw Complaint("this hf-tool was built without HFNet") }
}
#endif
