import Foundation
import HFCore
import HFWorld
import simd

/// Runs one match. A call of `step` is one tick of 1/60 s. The same seed and the same inputs always give the same match.
///
/// Order within a tick: inputs and bots; phase and airship; lifts and trains; doors; every player's own part (PlayerTick), with what they pick up
/// and open; shots, against the poses that the shooter saw; projectiles; the storm; and last all damage of the tick at once,
/// so that two people can knock each other out.
///
/// Only one simulation at a time may use a CampusWorld, because the doors move in its collision.
public final class Simulation {
  public let world: CampusWorld
  public let nav: NavWorld?
  public let config: MatchConfig
  public internal(set) var state = MatchState()
  /// What everybody did on the last tick, in the order of state.players.
  public internal(set) var inputs: [PlayerInput] = []
  /// Skins that bots wear, ids from roster.json. Set it before `start`.
  public var botSkins = ["husky"]
  /// How often somebody fell out of the world and had to be put back. More than 0 points to a hole in the map.
  public internal(set) var rescues = 0
  /// What the last call of `step` returned, for bots that listen.
  public private(set) var recentEvents: [GameEvent] = []

  let bots: any BotDriver
  var events: [GameEvent] = []
  var history = PoseHistory()
  private var nextPlayer: UInt16 = 0

  // Derived from the state, see `synchronize`.
  var itemGrid = SpatialGrid()
  var movingItems: [UInt32] = []
  var fallingCrates: [UInt32] = []
  var movingDoors: [Int] = []
  var liftBlocked: [Bool] = []

  // Work of one tick.
  var shots: [(player: Int, shot: FiredShot)] = []
  var wounds: [Wound] = []

  var collision: CollisionWorld { world.collision }

  /// bots drives every player with isBot. The default comes from `makeBots`.
  public init(world: CampusWorld, nav: NavWorld?, config: MatchConfig, bots: (any BotDriver)? = nil) {
    self.world = world
    self.nav = nav
    self.config = config
    self.bots = bots ?? makeBots(world: world, nav: nav, config: config)
    state.seed = config.seed
    state.random = SeededRandom(seed: config.seed).state
    state.doors = world.doors.indices.map { DoorState(id: UInt32($0)) }
    // Cabs wait on all kinds of floors.
    var g = SeededRandom(seed: config.seed ^ 0x11F7)
    state.elevators = world.elevators.map { ElevatorState(at: g.int($0.stops.count)) }
    let b = world.collision.playBounds
    state.storm.center = SIMD2(b.center.x, b.center.z)
    state.storm.radius = world.manifest.stormStartRadius
    state.storm.nextCenter = state.storm.center
    state.storm.nextRadius = state.storm.radius
    synchronize()
  }

  /// Continues a match from a saved state. Bots start with an empty memory.
  public convenience init(world: CampusWorld, nav: NavWorld?, config: MatchConfig, bots: (any BotDriver)? = nil, resuming s: MatchState) {
    self.init(world: world, nav: nav, config: config, bots: bots)
    state = s
    synchronize()
  }

  /// Rebuilds everything that is derived from the state.
  private func synchronize() {
    state.items.sort { $0.id < $1.id }
    state.containers.sort { $0.id < $1.id }
    state.projectiles.sort { $0.id < $1.id }
    let ids = [state.items.last?.id, state.containers.last?.id, state.projectiles.last?.id].compactMap { $0 }
    state.nextID = max(state.nextID, (ids.max() ?? 0) + 1)
    nextPlayer = max(nextPlayer, (state.players.map(\.id.rawValue).max() ?? 0) + (state.players.isEmpty ? 0 : 1))
    itemGrid.isStale = true
    movingItems = state.items.filter { $0.velocity != .zero }.map(\.id)
    fallingCrates = state.containers.filter { $0.fallSpeed > 0 }.map(\.id)
    movingDoors = state.doors.indices.filter { state.doors[$0].angle != 0 || state.doors[$0].target != 0 }
    for i in state.doors.indices {
      if collision.doorAngles[i] != state.doors[i].angle { collision.setDoor(index: i, angle: state.doors[i].angle) }
      collision.setDoorBroken(i, state.doors[i].broken)
    }
    collision.setBrokenPanes(state.brokenPanes)
    while state.elevators.count < world.elevators.count { state.elevators.append(ElevatorState()) }
    collision.movers.elevatorStates = state.elevators
    collision.movers.pose(tick: state.tick)
    while inputs.count < state.players.count { inputs.append(rest(inputs.count)) }
    inputs.removeSubrange(state.players.count...)
    history.reset(state.players, tick: state.tick)
  }

  /// Changes the state from outside, for tests and automation. Everything derived from it is brought up to date afterwards.
  public func debugEdit(_ body: (inout MatchState) -> Void) {
    body(&state)
    synchronize()
  }

  // MARK: Players

  /// Ids are never used twice, and players keep their order in state.players from `start` on.
  /// Whoever joins after the airship has gone can only watch.
  @discardableResult
  public func addPlayer(name: String, skin: String, isBot: Bool) -> PlayerID {
    let id = PlayerID(rawValue: nextPlayer)
    nextPlayer += 1
    var p = PlayerState(id: id, name: name, skin: skin, isBot: isBot)
    switch state.phase {
    case .lobby, .countdown:
      p.mode = .grounded
      p.position = gatheringPlace(state.players.count)
      p.yaw = withRandom { $0.float(-.pi, .pi) }
    case .airship where state.airship.active: p.position = state.airship.seat(id)
    default:
      p.mode = .eliminated
      p.health = 0
      p.spectating = state.players.first(where: \.isAlive)?.id ?? .none
    }
    state.players.append(p)
    inputs.append(rest(inputs.count))
    history.reset(state.players, tick: state.tick)
    return id
  }

  /// In the lobby the player is gone. Later on they are out, and what they carried stays behind.
  public func removePlayer(_ id: PlayerID) {
    guard let i = index(of: id) else { return }
    if state.phase == .lobby {
      state.players.remove(at: i)
      inputs.remove(at: i)
      history.reset(state.players, tick: state.tick)
      return
    }
    state.players[i].connected = false
    guard state.players[i].isAlive, state.phase != .finished else { return }
    eliminate(i, by: .none, cause: .left, kind: .none, placement: state.aliveCount)
    checkForVictory()
  }

  /// Players who are cut off stand still until they return.
  public func setConnected(_ id: PlayerID, _ connected: Bool) {
    if let i = index(of: id) { state.players[i].connected = connected }
  }

  public func index(of id: PlayerID) -> Int? { state.players.firstIndex { $0.id == id } }

  /// Where a player was some ticks ago, up to half a second. This is what shots are tested against.
  public func pose(of id: PlayerID, ticksAgo: Float) -> Pose? { index(of: id).map { pastPose($0, ticksAgo) } }

  /// Whoever rode on a train or in a lift is found at the same place in it, because that is how others see them.
  func pastPose(_ i: Int, _ ticksAgo: Float) -> Pose {
    var p = history.pose(i, ticksAgo: ticksAgo)
    if ticksAgo > 0.01 { p.position = collision.movers.carried(p.position, from: Double(state.tick) - Double(min(ticksAgo, Float(PoseHistory.length - 1))), to: Double(state.tick)) }
    return p
  }

  // MARK: The match

  /// Fills up with bots, puts the loot out and starts the countdown.
  public func start() {
    guard state.phase == .lobby else { return }
    if config.fillWithBots {
      var names = BotNames.all, k = 0
      withRandom { names.shuffle(using: &$0) }
      while state.players.count < config.totalPlayers {
        addPlayer(name: k < names.count ? names[k] : "\(names[k % names.count]) \(k / names.count + 1)", skin: withRandom { botSkins.randomElement(using: &$0) } ?? "husky", isBot: true)
        k += 1
      }
    }
    placeLoot()
    enter(.countdown, duration: config.countdown)
  }

  @discardableResult
  public func step(inputs given: [PlayerID: PlayerInput]) -> [GameEvent] {
    let dt = tickDuration
    state.tick &+= 1
    state.phaseTime += dt
    collect(given)
    runPhase(dt)
    runLifts()
    collision.movers.pose(tick: state.tick)
    carryThings()
    runTrains(dt)
    moveDoors(dt)
    let n = state.players.count
    // Nobody is always first at the loot.
    for k in 0..<n { act((k + Int(state.tick)) % n, dt) }
    history.record(state.players, tick: state.tick)
    fireShots()
    moveProjectiles(dt)
    runStorm(dt)
    moveItems(dt)
    settleDamage()
    recordGlass()
    recentEvents.removeAll(keepingCapacity: true)
    swap(&events, &recentEvents)
    return recentEvents
  }

  /// Takes over what broke in the world on this tick.
  private func recordGlass() {
    reportGlass(collision, &events)
    let n = state.brokenPanes.count
    if collision.brokenPanes.count > n { state.brokenPanes += collision.brokenPanes[n...] }
    for k in collision.brokenDoors where !state.doors[k].broken { state.doors[k].broken = true }
  }

  private func collect(_ given: [PlayerID: PlayerInput]) {
    var table: [PlayerInput] = []
    swap(&table, &inputs)
    for i in table.indices {
      guard !state.players[i].isBot, state.players[i].connected, let n = given[state.players[i].id] else { table[i] = rest(i); continue }
      table[i] = n
      if !n.viewDelay.isFinite || n.viewDelay < 0 { table[i].viewDelay = 0 }
    }
    bots.think(self, inputs: &table)
    // Shots are drawn from the input's tick, so on both sides it has to be the tick that is being simulated.
    for i in table.indices { table[i].tick = state.tick }
    inputs = table
  }

  /// The input of somebody who lets go of everything.
  private func rest(_ i: Int) -> PlayerInput {
    var n = PlayerInput()
    n.yaw = state.players[i].yaw
    n.pitch = state.players[i].pitch
    n.slot = state.players[i].activeSlot
    return n
  }

  /// Weapons hurt and loot can be taken from the jump until somebody has won.
  var isLive: Bool { state.phase == .airship || state.phase == .playing }

  func enter(_ p: MatchPhase, duration: Float = 0) {
    state.phase = p
    state.phaseTime = 0
    state.phaseDuration = duration
    events.append(.phaseChanged(p))
  }

  private func runPhase(_ dt: Float) {
    if state.airship.active {
      let s = state.airship
      state.airship.progress = min(1, s.progress + AirshipState.speed * dt / simd_distance(s.start, s.end))
      if state.airship.progress >= 1 { state.airship.active = false }
    }
    switch state.phase {
    case .lobby, .finished: break
    case .countdown: if state.phaseTime >= state.phaseDuration { launch() }
    case .airship:
      if !state.airship.active {
        for i in state.players.indices where state.players[i].mode == .aboard {
          PlayerMotor.leaveAirship(&state.players[i])
          events.append(.leftAirship(player: state.players[i].id))
        }
      }
      if !state.players.contains(where: { $0.mode == .aboard }) {
        enter(.playing)
        state.supplyTimer = 150 / config.stormPace
        announceCircle()
      }
    case .playing: callSupplyCrate(dt)
    }
  }

  /// Everybody boards the airship with empty paws.
  private func launch() {
    let b = collision.playBounds
    let route = withRandom { g -> (SIMD3<Float>, SIMD3<Float>) in
      // A random chord that passes somewhere near the middle.
      let c = SIMD2(b.center.x + g.float(-0.25, 0.25) * b.extent.x, b.center.z + g.float(-0.25, 0.25) * b.extent.z), a = g.float(-.pi, .pi)
      let d = SIMD2(sin(a), cos(a)), lo = SIMD2(b.min.x, b.min.z) + 12, hi = SIMD2(b.max.x, b.max.z) - 12
      func reach(_ d: SIMD2<Float>) -> Float {
        min(abs(d.x) < 1e-4 ? .infinity : ((d.x > 0 ? hi.x : lo.x) - c.x) / d.x, abs(d.y) < 1e-4 ? .infinity : ((d.y > 0 ? hi.y : lo.y) - c.y) / d.y)
      }
      let p = c - d * reach(-d), q = c + d * reach(d), y = collision.bounds.max.y + 170
      return (SIMD3(p.x, y, p.y), SIMD3(q.x, y, q.y))
    }
    state.airship = AirshipState()
    state.airship.active = true
    (state.airship.start, state.airship.end) = route
    for i in state.players.indices where state.players[i].isAlive {
      let old = state.players[i]
      var p = PlayerState(id: old.id, name: old.name, skin: old.skin, isBot: old.isBot)
      p.connected = old.connected
      p.position = state.airship.seat(p.id)
      p.yaw = yawPitch(of: route.1 - route.0).yaw
      // Keys that are still down from the countdown do not count as new.
      p.motor.held = old.motor.held
      p.weapon.held = old.weapon.held
      state.players[i] = p
    }
    enter(.airship, duration: simd_distance(route.0, route.1) / AirshipState.speed)
  }

  /// One player's part of the tick.
  private func act(_ i: Int, _ dt: Float) {
    guard state.players[i].isAlive else { return }
    let input = inputs[i], held = state.players[i].motor.held, pressed = input.buttons.subtracting(held), airship = state.airship, seed = state.seed
    if let shot = PlayerTick.step(&state.players[i], input: input, airship: airship, seed: seed, world: collision, events: &events) { shots.append((i, shot)) }
    state.players[i].lastAttackAge = min(state.players[i].lastAttackAge + dt, 1000)

    let m = state.players[i].motor
    if m.events.contains(.landed), m.landingSpeed > Self.safeFall {
      hurt(i, (m.landingSpeed - Self.safeFall) * Self.fallDamage, by: .none, kind: .none, cause: .fall, at: state.players[i].position)
    }
    if state.players[i].position.y < collision.bounds.min.y - 4 { rescue(i) }
    guard state.players[i].mode == .grounded || state.players[i].mode == .airborne else { return }
    if pressed.contains(.interact) { interact(i) }
    if state.players[i].liftTap || input.buttons.contains(.floor) { useLiftPanel(i, input, released: held.subtracting(input.buttons)) }
    if pressed.contains(.drop) { dropActiveItem(i) }
    openSlidingDoors(near: i)
    collectAmmo(i)
  }

  /// A storey is safe, two hurt a little, five are too many.
  static let safeFall: Float = 15
  static let fallDamage: Float = 6

  /// Puts somebody back who fell through a hole in the map.
  private func rescue(_ i: Int) {
    let p = state.players[i].position
    rescues += 1
    log.warning("sim: player \(self.state.players[i].id.rawValue) fell out of the world near \(p.x), \(p.z)")
    state.players[i].position = openGround(around: SIMD2(p.x, p.z), radius: 20) ?? openGround(around: state.storm.center, radius: 100) ?? SIMD3(p.x, collision.bounds.max.y, p.z)
    state.players[i].velocity = .zero
    state.players[i].motor.peakHeight = state.players[i].position.y
  }

  func finish(winner i: Int?) {
    if let i {
      state.players[i].placement = 1
      state.winner = state.players[i].id
    }
    enter(.finished)
    if let i { events.append(.victory(player: state.players[i].id)) }
  }

  /// The match is over when one is left. Whoever plays alone goes on until they are out.
  func checkForVictory() {
    guard isLive || state.phase == .countdown else { return }
    let alive = state.aliveCount, contenders = state.players.reduce(0) { $0 + ($1.isAlive || $1.placement > 0 ? 1 : 0) }
    if alive == 0 { finish(winner: nil) } else if alive == 1, contenders > 1, isLive { finish(winner: state.players.firstIndex(where: \.isAlive)) }
  }

  // MARK: Places

  func withRandom<T>(_ body: (inout SeededRandom) -> T) -> T {
    var g = SeededRandom(resuming: state.random)
    defer { state.random = g.state }
    return body(&g)
  }

  /// Rings of people around an open place in the middle of the campus.
  private func gatheringPlace(_ n: Int) -> SIMD3<Float> {
    let b = collision.playBounds
    var g = SeededRandom(seed: 99)
    let c = openGround(around: SIMD2(b.center.x, b.center.z), radius: 90, &g) ?? SIMD3(b.center.x, collision.skyGround(x: b.center.x, z: b.center.z)?.position.y ?? 0, b.center.z)
    for k in n..<n + 40 {
      let ring = Float(k / 10 % 6), a = Float(k) * 0.628 + ring * 0.3, p = c + SIMD3(sin(a), 0.4, cos(a)) * SIMD3(3 + ring * 1.7, 1, 3 + ring * 1.7)
      if let h = collision.ground(below: p), abs(h.position.y - c.y) < 1, !collision.overlapsCapsule(feet: h.position, height: 1.8, radius: 0.35, ignoringBelow: 0.3) { return h.position }
    }
    return c
  }

  func openGround(around c: SIMD2<Float>, radius: Float) -> SIMD3<Float>? { withRandom { openGround(around: c, radius: radius, &$0) } }

  /// Somewhere under the open sky where people can walk and stand: not on a roof, and not in a pond.
  func openGround(around c: SIMD2<Float>, radius: Float, _ g: inout SeededRandom) -> SIMD3<Float>? {
    let b = collision.playBounds
    for _ in 0..<40 {
      let a = g.float(0, 2 * .pi), r = radius * g.float().squareRoot(), x = c.x + sin(a) * r, z = c.y + cos(a) * r
      guard x > b.min.x + 4, x < b.max.x - 4, z > b.min.z + 4, z < b.max.z - 4, let h = collision.skyGround(x: x, z: z), h.normal.y > 0.85, h.surface != .water else { continue }
      if collision.overlapsCapsule(feet: h.position, height: 1.8, radius: 0.4, ignoringBelow: 0.3) { continue }
      // A roof, a car or a canopy has lower ground around it.
      var low = h.position.y
      for k in 0..<12 {
        let a = Float(k) * .pi / 6, d: Float = k % 3 == 0 ? 30 : k % 3 == 1 ? 3 : 12
        if let q = collision.skyGround(x: x + sin(a) * d, z: z + cos(a) * d) { low = min(low, q.position.y) }
      }
      if h.position.y - low > 1.6 { continue }
      if let nav, nav.randomPoint(near: h.position, radius: 5, using: &g) == nil { continue }
      return h.position
    }
    return nil
  }
}
