import Foundation
import HFCore
import HFWorld
import simd
import Testing
@testable import HFNet
@testable import HFSim

extension SeededRandom {
  mutating func pick<T>(_ a: [T]) -> T { a[int(a.count)] }
  mutating func vector(_ r: Float) -> SIMD3<Float> { SIMD3(float(-r, r), float(-r, r), float(-r, r)) }
  mutating func bytes(_ n: Int) -> [UInt8] { (0..<n).map { _ in UInt8(truncatingIfNeeded: next()) } }
  mutating func stack() -> ItemStack { ItemStack(pick(ItemKind.allCases.filter { $0 != .none }), rarity: pick(Array(Rarity.allCases.dropFirst())), count: 2 + int(300), loaded: 1 + int(40)) }
}

/// A match in which every field has a value of its own, for finding out what gets lost on the way.
func randomPlayer(_ id: UInt16, _ g: inout SeededRandom) -> PlayerState {
  var p = PlayerState(id: PlayerID(rawValue: id), name: "P\(id)", skin: "husky", isBot: g.chance(0.5))
  p.connected = false
  p.position = SIMD3(g.float(-600, 600), g.float(1, 90), g.float(-600, 600))
  p.velocity = g.vector(9)
  p.yaw = g.float(-3, 3); p.pitch = g.float(-1.4, 1.4)
  p.mode = g.pick([.skydiving, .gliding, .grounded, .airborne])
  p.crouch = g.float(0.1, 1); p.sprinting = true; p.aiming = true
  p.ground = g.pick(Array(SurfaceTag.allCases.dropFirst()))
  p.health = g.float(1, 99); p.armor = g.float(1, 100); p.armorKind = g.pick([.hoodie, .parka, .goaliePads])
  for i in 0..<5 { p.slots[i] = g.stack(); p.reserve[i] = 1 + g.int(999) }
  p.activeSlot = UInt8(1 + g.int(5))
  p.action = g.pick([.firing, .reloading, .equipping, .using, .throwing, .melee])
  p.actionRemaining = g.float(0.1, 4); p.actionDuration = g.float(4, 8)
  p.spread = g.float(0.01, 0.2); p.recoil = SIMD2(g.float(-0.1, 0.1), g.float(0.01, 0.2)); p.emote = UInt8(1 + g.int(3))
  p.motor.held = [.fire, .jump]; p.motor.events = [.landed]
  p.motor.airTime = g.float(0.1, 3); p.motor.jumpBuffer = g.float(0.01, 0.2); p.motor.jumping = true
  p.motor.groundNormal = simd_normalize(SIMD3(g.float(-0.3, 0.3), 1, g.float(-0.3, 0.3)))
  p.motor.groundHeight = g.float(1, 50); p.motor.peakHeight = g.float(1, 50); p.motor.stepOffset = g.float(-0.4, -0.1)
  p.motor.stride = g.float(0.1, 2); p.motor.landing = g.float(0.1, 1); p.motor.landingSpeed = g.float(1, 20)
  p.motor.mantle = g.float(0.1, 0.5); p.motor.mantleDuration = g.float(0.5, 1); p.motor.mantleFrom = g.vector(100); p.motor.mantleTo = g.vector(100)
  p.motor.boost = g.float(1, 9); p.motor.slow = g.float(1, 9); p.motor.tumble = g.float(1, 9)
  p.motor.shoulder = g.float(-0.9, 0.9); p.motor.boom = g.float(0.5, 2.5)
  p.weapon.held = [.aim]; p.weapon.cooldown = g.float(0.1, 1); p.weapon.burst = UInt16(1 + g.int(30)); p.weapon.sinceShot = g.float(0.1, 9)
  p.weapon.triggerBuffer = g.float(0.01, 0.2); p.weapon.strike = g.float(0.1, 0.5); p.weapon.strikeKind = .hockeyStick; p.weapon.bloom = g.float(0.01, 0.1)
  p.weapon.view = SIMD2(g.float(-3, 3), g.float(-1.4, 1.4)); p.weapon.burstAim = SIMD2(g.float(-3, 3), g.float(-1.4, 1.4))
  p.eliminations = 1 + g.int(30); p.damageDealt = g.float(1, 2000); p.placement = 1 + g.int(39)
  p.eliminatedBy = PlayerID(rawValue: UInt16(g.int(40))); p.cause = g.pick([.player, .storm, .fall, .left, .train]); p.spectating = PlayerID(rawValue: UInt16(g.int(40)))
  p.lastAttacker = PlayerID(rawValue: UInt16(g.int(40))); p.lastAttackAge = g.float(1, 9); p.inStorm = true; p.stormClock = g.float(0.1, 0.9)
  p.lastInputTick = 1 + UInt32(g.int(100_000))
  p.hornPause = g.float(0.1, 2); p.liftTap = true; p.skates = true
  return p
}

func randomState(_ g: inout SeededRandom, players: Int = 40, items: Int = 300, containers: Int = 60, projectiles: Int = 12, doors: Int = 200, elevators: Int = 30, panes: Int = 90) -> MatchState {
  var s = MatchState()
  s.tick = 1000 + UInt32(g.int(50_000)); s.phase = .playing; s.phaseTime = g.float(10, 900); s.phaseDuration = g.float(1, 90)
  s.seed = g.next(); s.winner = PlayerID(rawValue: UInt16(g.int(40))); s.random = g.next(); s.supplyTimer = g.float(1, 90)
  s.players = (0..<players).map { randomPlayer(UInt16($0), &g) }
  func id() -> UInt32 { defer { s.nextID += 1 }; return s.nextID }
  for _ in 0..<items {
    var i = WorldItem(id: id(), stack: g.stack(), position: SIMD3(g.float(-600, 600), g.float(0, 60), g.float(-600, 600)))
    i.yaw = g.float(-3, 3); i.velocity = g.vector(5)
    s.items.append(i)
  }
  for _ in 0..<containers {
    var c = ContainerState(id: id(), kind: UInt8(1 + g.int(4)), position: SIMD3(g.float(-600, 600), g.float(1, 60), g.float(-600, 600)), yaw: g.float(-3, 3))
    c.opened = true; c.fallSpeed = g.float(1, 9)
    s.containers.append(c)
  }
  for _ in 0..<projectiles {
    let k: ItemKind = g.pick([.slapshot, .teeCannon, .slushBomb, .steamCan])
    var p = Projectile(id: id(), kind: k, owner: PlayerID(rawValue: UInt16(g.int(40))), position: SIMD3(g.float(-600, 600), g.float(1, 60), g.float(-600, 600)), velocity: g.vector(60))
    p.age = g.float(0.1, 5); p.rarity = .junior; p.bounces = 3; p.resting = true; p.fuse = g.float(0.5, 9); p.lastHit = PlayerID(rawValue: 3); p.rewind = 4
    s.projectiles.append(p)
  }
  for i in 0..<doors {
    var d = DoorState(id: UInt32(i))
    d.angle = g.float(-1, 1); d.target = g.pick([-1, 1]); d.closeIn = g.float(1, 5); d.broken = true
    s.doors.append(d)
  }
  for _ in 0..<elevators {
    var e = ElevatorState(at: 1 + g.int(30))
    e.from = UInt8(1 + g.int(30)); e.start = s.tick - UInt32(g.int(900)); e.opens = s.tick + UInt32(g.int(300)); e.shut = e.opens + UInt32(1 + g.int(300))
    e.calls = 1 + UInt32(truncatingIfNeeded: g.next() >> 1) | (g.chance(0.5) ? ElevatorState.hurry : 0)
    s.elevators.append(e)
  }
  s.brokenPanes = (0..<panes).map { UInt32($0 * 211 + g.int(200)) }.shuffled(using: &g)
  s.storm.stage = 3; s.storm.center = SIMD2(g.float(-99, 99), 5); s.storm.radius = g.float(10, 500); s.storm.nextCenter = SIMD2(7, g.float(-99, 99)); s.storm.nextRadius = g.float(10, 500)
  s.storm.closing = true; s.storm.timer = g.float(1, 60); s.storm.duration = g.float(60, 90); s.storm.fromCenter = SIMD2(g.float(1, 9), 4); s.storm.fromRadius = g.float(10, 600); s.storm.damagePerSecond = g.float(2, 9)
  s.airship.active = true; s.airship.start = SIMD3(-500, 200, 30); s.airship.end = SIMD3(500, 210, -20); s.airship.progress = g.float(0.1, 0.9)
  return s
}

/// Numbers and names of everything inside a value, by "Type.field".
func flatten(_ value: Any, _ path: String = "", into out: inout [String: String]) {
  switch value {
  case let v as Float: out[path] = "\(v)"
  case let v as SIMD2<Float>: for i in 0..<2 { out["\(path)[\(i)]"] = "\(v[i])" }
  case let v as SIMD3<Float>: for i in 0..<3 { out["\(path)[\(i)]"] = "\(v[i])" }
  case let v as any BinaryInteger: out[path] = "\(v)"
  case let v as Buttons: out[path] = "\(v.rawValue)"
  case let v as MotorEvents: out[path] = "\(v.rawValue)"
  case let v as PlayerID: out[path] = "\(v.rawValue)"
  case let v as ItemStack: out[path] = "\(v)"
  case is Bool, is String, is any RawRepresentable: out[path] = "\(value)"
  default:
    let m = Mirror(reflecting: value)
    if m.displayStyle == .collection {
      for (i, c) in m.children.enumerated() { flatten(c.value, "\(path)[\(i)]", into: &out) }
    } else {
      for c in m.children { flatten(c.value, "\(type(of: value)).\(c.label ?? "?")", into: &out) }
    }
  }
}

/// The client's view of a decoded world, without interpolation.
func restore(_ w: ReplicatedWorld, like s: MatchState) -> MatchState {
  var r = MatchState()
  r.tick = w.tick; r.seed = s.seed
  w.globals.withUnsafeBufferPointer { Rows.readGlobals($0.baseAddress!, into: &r) }
  for p in s.players {
    var q = PlayerState(id: p.id, name: p.name, skin: p.skin, isBot: p.isBot)
    w.players.with(orZeros: UInt32(p.id.rawValue)) { Rows.read($0, time: Double(w.tick), into: &q); Rows.readPose($0, into: &q) }
    r.players.append(q)
  }
  w[.items].forEach { r.items.append(Rows.item($0, $1)) }
  w[.containers].forEach { r.containers.append(Rows.container($0, $1)) }
  w[.projectiles].forEach { r.projectiles.append(Rows.projectile($0, $1, time: Double(w.tick))) }
  r.doors = s.doors.map { d in
    var e = DoorState(id: d.id)
    w[.doors].with(d.id) { if let row = $0 { Rows.read(row, into: &e) } }
    return e
  }
  r.elevators = s.elevators.indices.map { i in w[.elevators].with(UInt32(i)) { $0.map { Rows.elevator($0) } ?? ElevatorState() } }
  r.brokenPanes = w.panes
  return r
}

func encodeSnapshot(_ world: ReplicatedWorld, base: ReplicatedWorld?, viewer: Viewer, count: UInt32 = 0, maxBytes: Int = 1 << 20) -> (bytes: [UInt8], view: ReplicatedWorld) {
  var w = BitWriter()
  let h = SnapshotHeader(match: 1, tick: world.tick, base: base?.tick, inputMargin: 2)
  let view = Snapshot.encode(world, header: h, base: base, viewer: viewer, count: count, doorPositions: [], maxBytes: maxBytes, to: &w)
  return (w.finish(), view)
}

/// Records an issue with the ids that differ.
func expectSame(_ a: EntityTable, _ b: EntityTable, _ what: String, at: SourceLocation = #_sourceLocation) {
  var ids: [UInt32] = []
  EntityTable.differences(from: a, to: b) { id, _ in ids.append(id) }
  if a.count != b.count || !ids.isEmpty { Issue.record("\(what): \(a.count) rows and \(b.count) rows, different: \(ids.prefix(10))", sourceLocation: at) }
}

/// A network in memory with a clock of its own, so that minutes of play take milliseconds and always go the same way.
final class TestNetwork: @unchecked Sendable {
  var now = 1000.0
  var conditions: LinkConditions
  var random: SeededRandom
  /// Everything on its way, by arrival.
  fileprivate(set) var sentPackets = 0, sentBytes = 0, lostPackets = 0

  init(_ c: LinkConditions, seed: UInt64) { conditions = c; random = SeededRandom(seed: seed) }

  final class End: Link, @unchecked Sendable {
    let network: TestNetwork
    let remote: String
    weak var peer: End?
    fileprivate var arriving: [Datagram] = []
    /// Nothing gets through in either direction while it is set.
    var isCut = false
    private(set) var isClosed = false
    var problem: SessionProblem?

    init(_ n: TestNetwork, _ remote: String) { network = n; self.remote = remote }

    func send(_ d: [UInt8]) {
      guard !isClosed, !isCut, let peer, !peer.isCut else { return }
      network.sentPackets += 1
      network.sentBytes += d.count
      let times = network.conditions.deliveries(&network.random)
      if times.isEmpty { network.lostPackets += 1 }
      for t in times { peer.arriving.append(Datagram(bytes: d, arrival: network.now + t)) }
    }

    func receive() -> [Datagram] {
      let due = arriving.filter { $0.arrival <= network.now }.sorted { $0.arrival < $1.arrival }
      arriving.removeAll { $0.arrival <= network.now }
      return isClosed || isCut ? [] : due
    }

    func flush() {}
    func close() { isClosed = true }
  }

  final class Listener: LinkListener, @unchecked Sendable {
    fileprivate var fresh: [any Link] = []
    fileprivate(set) var advertisement: Advertisement?
    private(set) var isClosed = false
    var problem: SessionProblem?
    var port: UInt16? { 1 }
    func accept() -> [any Link] { defer { fresh = [] }; return fresh }
    func advertise(_ a: Advertisement) { advertisement = a }
    func close() { isClosed = true }
  }

  /// A new flow of datagrams from somewhere to the listener.
  func connect(_ l: Listener, from address: String) -> End {
    let (a, b) = pair(address, "host")
    if !l.isClosed { l.fresh.append(b) }
    return a
  }

  func pair(_ a: String = "a", _ b: String = "b") -> (End, End) {
    let x = End(self, b), y = End(self, a)
    x.peer = y
    y.peer = x
    keep += [x, y]
    return (x, y)
  }
  private var keep: [End] = []
}
