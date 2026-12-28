import Dispatch
import HFCore
import HFWorld
import os
import simd

/// What anybody could see of a player.
struct BotBody {
  var position = SIMD3<Float>(), velocity = SIMD3<Float>()
  var eye = SIMD3<Float>(), chest = SIMD3<Float>()
  var yaw: Float = 0, pitch: Float = 0, crouch: Float = 0
  var mode = MoveMode.aboard
  var item = ItemKind.none
  var alive = false
  /// Fired within the last third of a second.
  var shooting = false
  /// Somebody to fight: alive, and out of the airship.
  var isTarget: Bool { alive && mode != .aboard }
}

struct BotNoise {
  enum Kind { case shot, blast, step, door, toy, other }
  var kind: Kind
  var position: SIMD3<Float>
  /// How far it can be heard, in metres.
  var reach: Float
  /// Index of the player who made it, or -1.
  var source: Int
}

/// What all bots share on one tick, so that it is worked out only once.
final class BotScene {
  let world: CampusWorld
  let nav: NavWorld?
  let map: BotMap?
  let planner: NavPlanner?
  private(set) var bodies: [BotBody] = []
  private(set) var noises: [BotNoise] = []
  private(set) var tick: UInt32 = 0
  /// Seconds on the clock of the trains.
  private(set) var now: Double = 0
  let hasTrains: Bool
  /// Supply crates that came down or are about to.
  private(set) var crates: [(id: UInt32, position: SIMD3<Float>)] = []
  /// How many want to land at each site of the map.
  var claims: [Int]
  /// Everything that lies about, and all boxes, by place.
  private(set) var itemGrid = SpatialGrid()
  private var boxGrid = SpatialGrid()
  private var boxes = -1, things = -1, lastID: UInt32 = 0
  private var clouds: [SIMD4<Float>] = []
  private var lastShot: [UInt32] = []

  init(world: CampusWorld, nav: NavWorld?) {
    self.world = world
    self.nav = nav
    hasTrains = !world.trains.lines.isEmpty
    map = nav.map { BotMap.shared(world, $0) }
    planner = nav.map { NavPlanner($0, slots: 128) }
    claims = [Int](repeating: 0, count: map?.sites.count ?? 0)
  }

  func update(_ state: MatchState, _ events: [GameEvent]) {
    tick = state.tick
    now = TrainSchedule.time(tick: tick)
    let n = state.players.count
    if bodies.count != n { bodies = Array(repeating: BotBody(), count: n); lastShot = Array(repeating: 0, count: n) }
    listen(state, events)
    for i in 0..<n {
      bodies[i].alive = state.players[i].isAlive
      guard bodies[i].alive else { continue }
      let p = state.players[i].position, e = state.players[i].eyeHeight
      bodies[i].position = p
      bodies[i].velocity = state.players[i].velocity
      bodies[i].eye = p + SIMD3(0, e, 0)
      bodies[i].chest = p + SIMD3(0, e - 0.42, 0)
      bodies[i].yaw = state.players[i].yaw
      bodies[i].pitch = state.players[i].pitch
      bodies[i].crouch = state.players[i].crouch
      bodies[i].mode = state.players[i].mode
      bodies[i].item = state.players[i].activeItem.kind
      bodies[i].shooting = lastShot[i] != 0 && tick &- lastShot[i] < 20
    }
    if boxes != state.containers.count { boxes = state.containers.count; boxGrid.rebuild(boxes) { state.containers[$0].position } }
    // A few ticks late, like somebody who has to see it first.
    if tick % 8 == 0, things != state.items.count || lastID != state.nextID {
      things = state.items.count
      lastID = state.nextID
      itemGrid.rebuild(things) { state.items[$0].position }
    }
    clouds.removeAll(keepingCapacity: true)
    for q in state.projectiles where q.kind == .steamCan && q.resting { clouds.append(SIMD4(q.position + SIMD3(0, 1, 0), q.steamRadius * 0.85)) }
  }

  private func listen(_ state: MatchState, _ events: [GameEvent]) {
    noises.removeAll(keepingCapacity: true)
    func index(_ id: PlayerID) -> Int { state.players.firstIndex { $0.id == id } ?? -1 }
    for e in events {
      switch e {
      case .shot(let p, let k, let at, _):
        let i = index(p)
        if i >= 0 { lastShot[i] = tick }
        noises.append(.init(kind: .shot, position: at, reach: k == .icicle ? 170 : k == .frostbite || k == .slapshot ? 95 : 130, source: i))
      case .explosion(let at, _, _): noises.append(.init(kind: .blast, position: at, reach: 130, source: -1))
      case .footstep(let p, let at, _, let loud): noises.append(.init(kind: .step, position: at, reach: loud ? 17 : 6, source: index(p)))
      case .door(_, let at, _): noises.append(.init(kind: .door, position: at, reach: 14, source: -1))
      case .glassBroken(_, let at, _, _): noises.append(.init(kind: .other, position: at, reach: 45, source: -1))
      case .containerOpened(_, let at): noises.append(.init(kind: .other, position: at, reach: 14, source: -1))
      case .noise(let at, _): noises.append(.init(kind: .toy, position: at, reach: 40, source: -1))
      case .landed(let p, let v, _) where v > 3: let i = index(p); if i >= 0 { noises.append(.init(kind: .step, position: state.players[i].position, reach: 10 + v, source: i)) }
      case .reload(let p, _): let i = index(p); if i >= 0 { noises.append(.init(kind: .step, position: state.players[i].position, reach: 9, source: i)) }
      case .melee(let p, _): let i = index(p); if i >= 0 { noises.append(.init(kind: .step, position: state.players[i].position, reach: 14, source: i)) }
      case .supplyIncoming(let id, let at): crates.append((id, at))
      default: break
      }
    }
  }

  /// Index of the box that stands at a loot spot.
  func container(at p: SIMD3<Float>, _ state: MatchState) -> Int? {
    var found: Int?
    boxGrid.visit(near: p, radius: 0.5) { if simd_distance_squared(state.containers[$0].position, p) < 0.3 { found = $0 } }
    return found
  }

  /// Walls and clouds of steam are in the way, glass is not.
  func canSee(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Bool {
    for c in clouds {
      let v = b - a, w = SIMD3(c.x, c.y, c.z) - a, t = saturate(simd_dot(w, v) / max(simd_length_squared(v), 1e-6))
      if simd_length_squared(w - v * t) < c.w * c.w, simd_length_squared(v) > 2.25 { return false }
    }
    return world.collision.lineOfSight(from: a, to: b)
  }

  /// A place where trains pass. Nobody should stop there.
  func onTrack(_ p: SIMD3<Float>) -> Bool { hasTrains && world.trains.isOnTrack(p, margin: 0.5) }

  /// How far somebody at p can walk straight into a direction, up to `limit` metres, without leaving the ground.
  func room(_ p: SIMD3<Float>, _ d: SIMD2<Float>, _ limit: Float) -> Float {
    let to = p + SIMD3(d.x, 0, d.y) * limit
    guard let nav, let e = nav.walkTowards(to, from: p) else {
      // Away from the mesh: does the ground go on there, and is the way free?
      let c = world.collision, q = p + SIMD3(d.x, 0, d.y) * min(limit, 1)
      guard let g = c.ground(below: q, lift: 0.6), p.y - g.position.y < 1.5, c.lineOfSight(from: p + SIMD3(0, 0.7, 0), to: q + SIMD3(0, 0.7, 0), mask: .all) else { return 0 }
      return min(limit, 1)
    }
    return simd_distance(SIMD2(e.x, e.z), SIMD2(p.x, p.z))
  }
}

/// What everybody knows who has been on campus for a while: where things may lie, and where one can land.
final class BotMap: @unchecked Sendable {
  struct Spot {
    /// Where to stand to look at it or to use it.
    var stand: SIMD3<Float>
    var position: SIMD3<Float>
    /// As in LootSpotKind.
    var kind: UInt8
    var tier: Float
    var site: Int32
    var valid: Bool
  }
  /// A building, or a part of the open campus.
  struct Site {
    var center = SIMD3<Float>()
    var name = ""
    var spots: [Int32] = []
    /// How much there is to find.
    var value: Float = 0
    var landings: [SIMD3<Float>] = []
  }
  let spots: [Spot]
  let sites: [Site]
  private(set) var grid = SpatialGrid()

  private struct Known { weak var world: CampusWorld?; var map: BotMap }
  private static let known = OSAllocatedUnfairLock(uncheckedState: [Known]())

  static func shared(_ world: CampusWorld, _ nav: NavWorld) -> BotMap {
    known.withLockUnchecked { list in
      list.removeAll { $0.world == nil }
      if let k = list.first(where: { $0.world === world }) { return k.map }
      let m = BotMap(world, nav)
      list.append(Known(world: world, map: m))
      return m
    }
  }

  private init(_ world: CampusWorld, _ nav: NavWorld) {
    let n = world.lootSpots.count
    let slots = UnsafeMutableBufferPointer<Spot>.allocate(capacity: max(n, 1))
    defer { slots.deallocate() }
    nonisolated(unsafe) let out = slots
    DispatchQueue.concurrentPerform(iterations: (n + 127) / 128) { b in
      for i in b * 128..<min(n, b * 128 + 128) {
        let s = world.lootSpots[i], front = s.kind == .floor ? s.position : s.position + forward(yaw: s.yaw) * 0.8
        let stand = nav.nearest(front, reach: 1.5)
        // What lies under a bed is for people to find.
        out[i] = Spot(stand: stand ?? s.position, position: s.position, kind: s.kind.rawValue, tier: s.tier, site: -1, valid: stand != nil && s.kind != .bed)
      }
    }
    var spots = Array(slots[0..<n]), sites: [Site] = []
    for c in world.chunks {
      var s = Site()
      s.name = c.meta.name
      for i in c.lootSpots where spots[i].valid {
        s.spots.append(Int32(i))
        s.center += spots[i].stand
        s.value += spots[i].tier * (spots[i].kind == 0 ? 0.7 : 1)
      }
      guard s.spots.count >= 3 else { continue }
      s.center /= Float(s.spots.count)
      for i in s.spots { spots[Int(i)].site = Int32(sites.count) }
      Self.addLandings(&s, c, spots, world, nav)
      sites.append(s)
    }
    self.spots = spots
    self.sites = sites
    grid.rebuild(n) { spots[$0].stand }
  }

  /// In front of the entrances, on roofs with a way down, and between the things that lie about outside.
  private static func addLandings(_ s: inout Site, _ c: LoadedChunk, _ spots: [Spot], _ world: CampusWorld, _ nav: NavWorld) {
    func add(_ p: SIMD3<Float>?) {
      guard let p, let q = nav.place(at: p), q.connected, q.open, !q.track, !q.water, !s.landings.contains(where: { simd_distance_squared($0, p) < 36 }) else { return }
      s.landings.append(p)
    }
    for i in c.doors where world.doors[i].exterior { let d = world.doors[i]; add(nav.nearest(d.position - forward(yaw: d.yaw) * 3, reach: 2)) }
    let b = c.meta.bounds, floor = c.meta.floors?.map(\.y).min() ?? b.min.y
    var roofs: [(Float, SIMD3<Float>)] = []
    if !c.doors.isEmpty {
      for i in nav.pieces(in: AABB(min: SIMD3(b.min.x, floor + 3, b.min.z), max: b.max)) {
        let p = nav.piece(i)
        guard p.connected, p.open, !p.indoor else { continue }
        var area: Float = 0
        for k in p.corners.indices { let u = p.corners[k], v = p.corners[(k + 1) % p.corners.count]; area += (u.x * v.z - v.x * u.z) / 2 }
        if area > 12 { roofs.append((area, p.center)) }
      }
    }
    for r in roofs.sorted(by: { $0.0 > $1.0 }).prefix(12) where s.landings.count < 40 { add(r.1) }
    for i in s.spots where s.landings.count < 24 { add(spots[Int(i)].stand) }
  }
}
