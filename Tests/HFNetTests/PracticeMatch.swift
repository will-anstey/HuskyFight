import Foundation
import HFCore
import HFWorld
import simd
import Testing
@testable import HFNet
@testable import HFSim

/// Somebody who runs, turns, jumps, crouches and shoots, and never does one thing for long.
struct Wanderer {
  private var g: SeededRandom
  private var input = PlayerInput()
  private var left = 0
  private var turn: Float = 0
  private var isShooter: Bool, isGreedy: Bool

  init(_ seed: UInt64, shoots: Bool = true, grabs: Bool = false) { g = SeededRandom(seed: seed); isShooter = shoots; isGreedy = grabs; input.yaw = g.float(-3, 3) }

  mutating func next() -> PlayerInput {
    if left == 0 {
      left = 8 + g.int(50)
      turn = g.chance(0.5) ? g.float(-0.06, 0.06) : 0
      input.move = g.chance(0.15) ? .zero : g.chance(0.6) ? SIMD2(0, 1) : SIMD2(g.float(-1, 1), g.float(-1, 1))
      input.pitch = g.float(-0.3, 0.2)
      input.buttons = []
      for (b, share) in [(Buttons.sprint, Float(0.5)), (.crouch, 0.15), (.jump, 0.3), (.aim, 0.2), (.reload, 0.1)] where g.chance(share) { input.buttons.insert(b) }
      if isShooter, g.chance(0.4) { input.buttons.insert(.fire) }
      if isGreedy, g.chance(0.6) { input.buttons.insert(.interact) }
      if g.chance(0.2) { input.slot = UInt8(g.int(6)) }
    }
    left -= 1
    input.yaw = wrapAngle(input.yaw + turn)
    return input
  }
}

/// What a party can play.
protocol PartyMatch: AuthoritativeMatch {
  /// Where everybody was on every tick.
  var history: [UInt32: [PlayerID: SIMD3<Float>]] { get }
  /// From now on everybody stands still.
  var isFrozen: Bool { get set }
}

/// The real simulation, with bots that can be told to stand still.
final class RealMatch: PartyMatch {
  private final class Bots: BotDriver {
    let mind: any BotDriver
    var isResting = false
    init(_ m: any BotDriver) { mind = m }
    func think(_ m: Simulation, inputs: inout [PlayerInput]) { if !isResting { mind.think(m, inputs: &inputs) } }
  }

  let simulation: Simulation
  private let bots: Bots
  private(set) var history: [UInt32: [PlayerID: SIMD3<Float>]] = [:]
  var isFrozen = false { didSet { bots.isResting = isFrozen } }
  /// A change that a test wants to make before the next tick.
  var edit: ((inout MatchState) -> Void)?

  init(_ c: MatchConfig, trains: Bool) {
    let w = CampusWorld.testWorld(trains: trains, glass: CampusWorld.testGlass)
    bots = Bots(makeBots(world: w, nav: nil, config: c))
    simulation = Simulation(world: w, nav: nil, config: c, bots: bots)
  }

  var state: MatchState { simulation.state }
  var botSkins: [String] { simulation.botSkins }
  func addPlayer(name: String, skin: String, isBot: Bool) -> PlayerID { simulation.addPlayer(name: name, skin: skin, isBot: isBot) }
  func start() { simulation.start() }
  func setConnected(_ id: PlayerID, _ c: Bool) { simulation.setConnected(id, c) }
  func removePlayer(_ id: PlayerID) { simulation.removePlayer(id) }
  func step(inputs: [PlayerID: PlayerInput]) -> [GameEvent] {
    if let edit { simulation.debugEdit(edit); self.edit = nil }
    let e = simulation.step(inputs: inputs)
    history[state.tick] = Dictionary(uniqueKeysWithValues: state.players.map { ($0.id, $0.position) })
    return e
  }
}

/// A small match with real movement and real shots, for testing the network without the rest of the simulation.
final class PracticeMatch: PartyMatch {
  struct Options {
    var items = 300
    var isDeadly = false
    var movesDoors = true
    /// Seconds in the airship before everybody jumps by themselves.
    var flight: Float = 0
    /// Bots go for the nearest player instead of wandering about.
    var hunts = false
  }

  private(set) var state = MatchState()
  let world = CampusWorld.testWorld()
  let options: Options
  private let total: Int
  private var g: SeededRandom
  private var bots: [PlayerID: Wanderer] = [:]
  /// Where everybody was on every tick.
  private(set) var history: [UInt32: [PlayerID: SIMD3<Float>]] = [:]
  /// Everybody stands still from now on, and nothing else happens.
  var isFrozen = false
  /// Changes that a test wants to make before a tick.
  var edit: ((inout MatchState) -> Void)?

  init(_ c: MatchConfig, _ o: Options) {
    options = o
    total = c.totalPlayers
    g = SeededRandom(seed: c.seed)
    state.seed = c.seed
    state.doors = world.doors.indices.map { DoorState(id: UInt32($0)) }
    state.elevators = world.elevators.map { _ in ElevatorState() }
  }

  func addPlayer(name: String, skin: String, isBot: Bool) -> PlayerID {
    var p = PlayerState(id: PlayerID(rawValue: UInt16(state.players.count)), name: name, skin: skin, isBot: isBot)
    let a = Float(state.players.count) * 0.9
    p.position = SIMD3(sin(a) * 9, 0, 60 + cos(a) * 9)
    p.mode = .grounded
    for (i, k) in [ItemKind.flurry, .snowblower, .slapshot, .slushBomb, .hockeyStick].enumerated() { p.slots[i] = ItemStack(k, rarity: .junior, count: k == .slushBomb ? 5 : 1, loaded: 8) }
    p.reserve = [500, 500, 500, 500, 500]
    state.players.append(p)
    return p.id
  }

  func start() {
    while state.players.count < total {
      let id = addPlayer(name: "Bot \(state.players.count)", skin: "husky", isBot: true)
      bots[id] = Wanderer(state.seed &+ UInt64(id.rawValue) &* 77)
    }
    for _ in 0..<options.items { drop(ItemStack(.pellets, count: 1 + g.int(60)), at: SIMD3(g.float(-150, 150), 0, g.float(-150, 150))) }
    state.phase = .playing
    guard options.flight > 0 else { return }
    state.phase = .airship
    state.airship.active = true
    state.airship.start = SIMD3(-150, 200, 10)
    state.airship.end = SIMD3(150, 200, -10)
    for i in state.players.indices { state.players[i].mode = .aboard }
  }

  private func drop(_ s: ItemStack, at p: SIMD3<Float>) { state.items.append(WorldItem(id: state.nextID, stack: s, position: p)); state.nextID += 1 }

  var botSkins: [String] { [] }
  func setConnected(_ id: PlayerID, _ c: Bool) { if let i = place(id) { state.players[i].connected = c } }
  func removePlayer(_ id: PlayerID) { if let i = place(id) { state.players[i].connected = false; state.players[i].mode = .eliminated; state.players[i].cause = .left } }
  private func place(_ id: PlayerID) -> Int? { state.players.firstIndex { $0.id == id } }

  func step(inputs: [PlayerID: PlayerInput]) -> [GameEvent] {
    edit?(&state)
    var events: [GameEvent] = []
    state.tick += 1
    state.phaseTime += tickDuration
    if state.airship.active {
      state.airship.progress = min(1, state.airship.progress + AirshipState.speed * tickDuration / simd_distance(state.airship.start, state.airship.end))
      if state.phaseTime > options.flight { state.airship.active = false; state.phase = .playing; for i in state.players.indices where state.players[i].mode == .aboard { PlayerMotor.leaveAirship(&state.players[i]) } }
    }
    if options.movesDoors, !isFrozen, state.tick % 20 == 0, let d = state.doors.indices.randomElement(using: &g) {
      state.doors[d].target = state.doors[d].target == 0 ? 1 : 0
      events.append(.door(id: UInt32(d), position: world.doors[d].position, opening: state.doors[d].target != 0))
    }
    for d in state.doors.indices where state.doors[d].angle != state.doors[d].target {
      let v = state.doors[d].target - state.doors[d].angle
      state.doors[d].angle = abs(v) < 0.05 ? state.doors[d].target : state.doors[d].angle + (v > 0 ? 0.05 : -0.05)
      world.collision.setDoor(index: d, angle: state.doors[d].angle)
    }
    world.collision.movers.pose(tick: state.tick)
    for i in state.players.indices {
      let p = state.players[i]
      var n = isFrozen || !p.connected ? PlayerInput() : p.isBot ? (options.hunts ? hunt(p) : bots[p.id]!.next()) : inputs[p.id] ?? PlayerInput()
      n.tick = state.tick
      let shot = PlayerTick.step(&state.players[i], input: n, airship: state.airship, seed: state.seed, world: world.collision, events: &events)
      if let shot { fire(shot, i, &events) }
    }
    for i in state.projectiles.indices.reversed() {
      if Ballistics.fly(&state.projectiles[i], world: world.collision, events: &events) != .flying { state.projectiles.remove(at: i) }
    }
    state.brokenPanes += world.collision.brokenPanes[state.brokenPanes.count...]
    for k in world.collision.brokenDoors { state.doors[k].broken = true }
    if !isFrozen, state.tick % 15 == 0, !state.items.isEmpty {
      state.items.remove(at: g.int(state.items.count))
      drop(ItemStack(.pucks, count: 3), at: SIMD3(g.float(-150, 150), 0, g.float(-150, 150)))
    }
    history[state.tick] = Dictionary(uniqueKeysWithValues: state.players.map { ($0.id, $0.position) })
    return events
  }

  private func hunt(_ p: PlayerState) -> PlayerInput {
    var n = PlayerInput()
    guard p.mode == .grounded, let t = state.players.filter({ $0.isAlive && $0.id != p.id }).min(by: { simd_distance($0.position, p.position) < simd_distance($1.position, p.position) }) else { return n }
    let d = t.position + SIMD3(0, 1, 0) - (p.position + SIMD3(0, 1.4, 0))
    (n.yaw, n.pitch) = yawPitch(of: d)
    let sees = world.collision.lineOfSight(from: p.position + SIMD3(0, 1.4, 0), to: t.position + SIMD3(0, 1, 0), mask: .all)
    if simd_length(d) > 12 || !sees { n.move = SIMD2(0, 1); n.buttons = [.sprint] } else { n.buttons = [.fire, .aim] }
    // Around whatever is in the way, on one side or the other.
    if !sees { n.yaw = wrapAngle(n.yaw + [0, 1.4, -1.4][Int(state.tick / 90 + UInt32(p.id.rawValue)) % 3]) }
    if p.motor.stride == 0, simd_length(d) > 12, state.tick / 30 % 3 == 0 { n.buttons.insert(.jump); n.move = SIMD2(1, 0.5) }
    return n
  }

  private func fire(_ s: FiredShot, _ i: Int, _ events: inout [GameEvent]) {
    if Ballistics.flies(s.kind) {
      var q = Ballistics.launch(s, shooter: state.players[i], world: world.collision)
      q.id = state.nextID
      state.nextID += 1
      state.projectiles.append(q)
      let id = state.players[i].id
      events.append(s.kind.isThrowable ? .thrown(player: id, kind: s.kind, position: q.position) : .shot(player: id, kind: s.kind, origin: q.position, direction: simd_normalize(q.velocity)))
      return
    }
    let trace = Ballistics.trace(s, shooter: state.players[i], world: world.collision, others: state.players)
    events += trace
    for case .tracer(_, _, _, let end) in trace {
      guard let k = state.players.indices.first(where: { $0 != i && state.players[$0].isAlive && HitBody(Pose(state.players[$0])).closest(to: end).distance < 0.02 }) else { continue }
      let amount: Float = 7.3
      events.append(.damage(target: state.players[k].id, source: state.players[i].id, amount: amount, armorHit: false, headshot: false, position: end))
      state.players[i].damageDealt += amount
      // Being hit pushes, which no client can foresee.
      state.players[k].velocity += SIMD3(1.5, 0, 0)
      guard options.isDeadly else { continue }
      state.players[k].health = max(0, state.players[k].health - amount)
      if state.players[k].health == 0 { eliminate(k, by: i, s.kind, &events) }
    }
  }

  private func eliminate(_ k: Int, by i: Int, _ kind: ItemKind, _ events: inout [GameEvent]) {
    state.players[k].placement = state.aliveCount
    state.players[k].mode = .eliminated
    state.players[k].cause = .player
    state.players[k].eliminatedBy = state.players[i].id
    state.players[k].spectating = state.players[i].id
    state.players[i].eliminations += 1
    for s in state.players[k].slots where !s.isEmpty { drop(s, at: state.players[k].position) }
    state.players[k].slots = [ItemStack](repeating: .empty, count: PlayerState.slotCount)
    events.append(.eliminated(player: state.players[k].id, by: state.players[i].id, kind: kind, placement: state.players[k].placement))
    guard state.aliveCount == 1, let w = state.players.firstIndex(where: \.isAlive) else { return }
    state.players[w].placement = 1
    state.winner = state.players[w].id
    state.phase = .finished
    events.append(.phaseChanged(.finished))
    events.append(.victory(player: state.winner))
  }
}

/// A host and its guests in one process, on a network in memory. Everybody ticks at another moment, as on real Macs.
final class Party {
  final class Guest {
    let name: String
    let session: ClientSession
    let world: CampusWorld
    fileprivate(set) var links: [TestNetwork.End] = []
    var walk: Wanderer?
    /// Decides instead of `walk` if there is one.
    var play: ((MatchState, PlayerState) -> PlayerInput)?
    /// Sees what each tick shows.
    var watch: ((MatchState, [GameEvent]) -> Void)?
    var notices: [SessionNotice] = []
    var events: [GameEvent] = []
    var hasStopped = false
    /// No way to the host, on no link old or new.
    var isOffline = false { didSet { for l in links { l.isCut = isOffline } } }
    /// Largest step of the shown local player on one tick, and of all others.
    var ownStep: Float = 0, otherStep: Float = 0
    var otherError: [Float] = []
    private var before: [PlayerID: SIMD3<Float>] = [:]

    init(_ name: String, _ p: Party, content: UInt64 = 7) {
      self.name = name
      world = CampusWorld.testWorld(trains: p.trains, glass: CampusWorld.testGlass)
      let w = world.collision
      var connect: () -> any Link = { fatalError() }
      session = ClientSession(connect: { connect() }, profile: PlayerProfile(name: name, skin: "husky"), content: content, world: w, layOut: { [world, isReal = p.isReal] in isReal ? NetSession.layOut($0, world) : nil })
      connect = { [unowned self, unowned p] in
        let l = p.network.connect(p.listener, from: "\(name) \(links.count)")
        l.isCut = isOffline
        links.append(l)
        return l
      }
    }

    var me: PlayerState? { session.state.player(session.localID) }
    func has(_ n: SessionNotice) -> Bool { notices.contains(n) }

    fileprivate func tick(_ now: Double, _ match: (any PartyMatch)?) {
      guard !hasStopped else { return }
      notices += session.poll(now)
      let input = me.flatMap { play?(session.state, $0) } ?? walk?.next() ?? PlayerInput(), new = session.send(input, now)
      events += new
      watch?(session.state, new)
      guard session.stage == .match, let match, let v = session.view else { return }
      for p in session.state.players where p.isAlive {
        if let b = before[p.id] {
          let d = simd_distance(b, p.position)
          if p.id == session.localID { ownStep = max(ownStep, d) } else { otherStep = max(otherStep, d) }
        }
        before[p.id] = p.position
        // Passengers fly with the airship as it is now.
        guard p.id != session.localID, p.mode != .aboard else { continue }
        let t = UInt32(v.pastTime), f = Float(v.pastTime - Double(t))
        if let a = match.history[t]?[p.id], let b = match.history[t + 1]?[p.id] { otherError.append(simd_distance(a + (b - a) * f, p.position)) }
      }
    }
    func resetMeasurements() { ownStep = 0; otherStep = 0; otherError = []; before = [:] }
  }

  let network: TestNetwork
  let listener = TestNetwork.Listener()
  private(set) var host: HostSession!
  private(set) var match: (any PartyMatch)?
  private(set) var guests: [Guest] = []
  var hostWalk: Wanderer?
  var hostPlay: ((MatchState) -> PlayerInput)?
  var hostNotices: [SessionNotice] = []
  var hostEvents: [GameEvent] = []
  var hostHasStopped = false
  private var frame = 0
  let trains: Bool, isReal: Bool

  init(_ c: LinkConditions = LinkConditions(), guests n: Int = 0, players: Int = 8, seed: UInt64 = 1, _ o: PracticeMatch.Options = .init(), real: Bool = false, trains: Bool = false, pace: Float = 1) {
    self.trains = trains
    isReal = real
    network = TestNetwork(c, seed: seed)
    var s = MatchSettings()
    s.totalPlayers = players
    s.stormPace = pace
    host = HostSession(listener: listener, profile: PlayerProfile(name: "Host", skin: "husky"), settings: s, content: 7, doorPositions: CampusWorld.testWorld().doors.map(\.position)) { [unowned self] in
      match = real ? RealMatch($0, trains: trains) : PracticeMatch($0, o)
      return match!
    }
    for i in 0..<n { invite("Guest \(i + 1)") }
  }

  @discardableResult func invite(_ name: String, content: UInt64 = 7) -> Guest {
    let g = Guest(name, self, content: content)
    guests.append(g)
    return g
  }

  func run(_ seconds: Double, _ each: () -> Void = {}) {
    for _ in 0..<Int(seconds * 240) {
      network.now += 1.0 / 240
      frame += 1
      if frame % 4 == 0, !hostHasStopped {
        hostNotices += host.poll(network.now)
        hostEvents += host.send(hostPlay?(host.state) ?? hostWalk?.next() ?? PlayerInput(), network.now)
      }
      for (i, g) in guests.enumerated() where (frame + i + 1) % 4 == 0 { g.tick(network.now, match) }
      each()
    }
  }

  /// Runs until something is true, or gives up. Returns the seconds it took.
  @discardableResult func run(until done: () -> Bool, atMost limit: Double = 30, at: SourceLocation = #_sourceLocation) -> Double {
    let start = network.now
    while !done() {
      if network.now - start > limit { Issue.record("still waiting after \(limit) s", sourceLocation: at); break }
      run(1.0 / 60)
    }
    return network.now - start
  }

  /// A change to the state of the real simulation before its next tick.
  func edit(_ body: @escaping (inout MatchState) -> Void) { (match as! RealMatch).edit = body }

  func start(seed: UInt64 = 5) {
    run(until: { guests.allSatisfy { $0.session.stage == .lobby } })
    host.startMatch(seed: seed)
    run(until: { guests.allSatisfy { $0.session.stage == .match } })
  }

  /// Lets everybody come to rest, so that what is shown can be compared with what is.
  func settle(_ seconds: Double = 5) {
    match?.isFrozen = true
    hostWalk = nil
    hostPlay = nil
    for g in guests { g.walk = nil; g.play = nil }
    run(seconds)
  }
}
