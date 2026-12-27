import Dispatch
import Foundation
import HFCore
import simd

/// Walks all over the world with the real character and lists the places that would let players down. Takes seconds, for tools.
///
/// Doors count as open here, except where a door itself is tested.
public struct WorldCheck: Sendable {
  public enum Kind: String, Codable, CaseIterable, Sendable {
    /// Somebody falls out of the world.
    case hole
    /// There is a way in, on foot or from the sky, but none out.
    case trap
    /// Nobody fits through a door.
    case doorway
    /// Stairs that do not lead up to the next floor.
    case stairs
    /// No way leads into a room.
    case room
    /// Loot that nobody can pick up.
    case loot
    /// A lift with something in its shaft, or a stop where nobody gets in or out.
    case lift
    /// Something solid stands where trains go, or a stop has no platform.
    case train
  }

  public struct Problem: Codable, Sendable {
    public var kind: Kind
    public var chunk: String
    public var position: SIMD3<Float>
    public var detail: String
  }

  public private(set) var problems: [Problem] = []
  /// Share of the level ground under the open sky that was reached. Below about 0.9 the map has gaps, and an empty list means nothing.
  public private(set) var covered: Float = 0
  /// Square metres on which somebody can stand, and how much of it hangs together on foot.
  public private(set) var area: Float = 0
  public private(set) var mainArea: Float = 0
  public private(set) var doors = 0, stairs = 0, rooms = 0, loot = 0, lifts = 0

  public init(_ world: CampusWorld) {
    let map = WalkMap(world.collision)
    let landings = Self.landings(world)
    map.explore(from: Self.seeds(world) + landings.flatMap { $0 })
    // Lifts connect their landings in both directions.
    for l in landings { for a in l { for b in l where a != b { map.link(a, b) } } }
    let ways = map.ways()
    area = Float(map.count) * WalkMap.cell * WalkMap.cell
    covered = Self.coverage(world, map)
    mainArea = Float(ways.mainCount) * WalkMap.cell * WalkMap.cell

    problems += Self.holes(world, map)
    problems += Self.traps(world, map, ways)
    problems += Self.doorways(world, &doors)
    problems += Self.staircases(world, map, &stairs)
    problems += Self.closedRooms(world, map, ways, &rooms)
    problems += Self.hiddenLoot(world, map, ways)
    problems += Self.liftStops(world)
    problems += Self.tracks(world)
    loot = world.lootSpots.count
    lifts = world.elevators.count
  }

  /// Places to start from: under the open sky everywhere, in every room, and at all loot.
  private static func seeds(_ w: CampusWorld) -> [SIMD3<Float>] {
    let c = w.collision, b = c.playBounds
    var all: [SIMD3<Float>] = []
    let nx = Int(b.max.x - b.min.x), nz = Int(b.max.z - b.min.z)
    let rows = parallel(nz) { j in
      (0..<nx).compactMap { i -> SIMD3<Float>? in
        guard let h = c.skyGround(x: b.min.x + Float(i) + 0.25, z: b.min.z + Float(j) + 0.25), h.normal.y > CollisionWorld.walkableCosine else { return nil }
        return h.position
      }
    }
    // The middle of the campus first, so that the largest part is found at once.
    for k in 0..<nz { all += rows[(k + nz / 2) % nz] }
    for r in w.chunks.flatMap({ $0.meta.rooms ?? [] }) {
      let m = r.bounds.center
      all.append(SIMD3(m.x, r.bounds.min.y + 0.05, m.z))
      for d in [SIMD2<Float>(-1, 0), SIMD2(1, 0), SIMD2(0, -1), SIMD2(0, 1)] { all.append(SIMD3(m.x + d.x * r.bounds.extent.x * 0.6, r.bounds.min.y + 0.05, m.z + d.y * r.bounds.extent.z * 0.6)) }
    }
    all += w.lootSpots.map(\.position)
    return all
  }

  private static func coverage(_ w: CampusWorld, _ map: WalkMap) -> Float {
    let c = w.collision, b = c.playBounds
    let rows = parallel(Int((b.max.z - b.min.z) / 5)) { j -> (all: Int, reached: Int) in
      var all = 0, reached = 0
      for x in stride(from: b.min.x + 2.25, to: b.max.x - 1, by: 5) {
        guard let h = c.skyGround(x: x, z: b.min.z + 2.25 + Float(j) * 5), h.normal.y > CollisionWorld.walkableCosine else { continue }
        all += 1
        if map.node(at: h.position) != nil { reached += 1 }
      }
      return (all, reached)
    }
    return Float(rows.reduce(0) { $0 + $1.reached }) / Float(max(1, rows.reduce(0) { $0 + $1.all }))
  }

  // MARK: Holes

  private static func holes(_ w: CampusWorld, _ map: WalkMap) -> [Problem] {
    var found = Clusters()
    for p in map.holes { found.add(p) }
    let b = w.collision.playBounds
    var sky = Clusters()
    for x in stride(from: b.min.x + 1, to: b.max.x, by: 2) {
      for z in stride(from: b.min.z + 1, to: b.max.z, by: 2) where w.collision.skyGround(x: x, z: z) == nil { sky.add(SIMD3(x, 0, z)) }
    }
    return found.all.map { Problem(kind: .hole, chunk: w.chunkName(at: $0.center), position: $0.center, detail: "no floor, from \($0.count) places around it one falls out of the world") }
      + sky.all.map { Problem(kind: .hole, chunk: w.chunkName(at: $0.center), position: $0.center, detail: "no ground under the sky, about \($0.count * 4) square metres") }
  }

  // MARK: Traps

  private static func traps(_ w: CampusWorld, _ map: WalkMap, _ ways: WalkMap.Ways) -> [Problem] {
    ways.parts.filter { !$0.leadsOut && ($0.isReachable || $0.underSky) }.map {
      let size = Float($0.count) * WalkMap.cell * WalkMap.cell
      return Problem(kind: .trap, chunk: w.chunkName(at: $0.sample), position: $0.sample,
                     detail: String(format: "no way out of %.1f square metres, %@", size, $0.isReachable ? "one gets in on foot" : "one lands here from the sky"))
    }
  }

  // MARK: Doors

  private static func doorways(_ w: CampusWorld, _ count: inout Int) -> [Problem] {
    count = w.doors.count
    let owner = w.chunks.flatMap { c in c.doors.map { _ in c.meta.id } }
    return parallel(w.doors.count) { i -> Problem? in
      let d = w.doors[i]
      for side in [Float(1), -1] {
        var worst: String?
        var passed = false
        for x in [Float(0), 0.1, -0.1, 0.2, -0.2] {
          switch cross(w.collision, d, side: side, offset: x) {
          case nil: passed = true
          case let s?: worst = worst ?? s
          }
          if passed { break }
        }
        if !passed, let worst { return Problem(kind: .doorway, chunk: owner[i], position: d.position, detail: "\(d.prefab), going \(side > 0 ? "in" : "out"): \(worst)") }
      }
      return nil
    }.compactMap { $0 }
  }

  /// Walks through a door that stands open. nil when it works.
  private static func cross(_ c: CollisionWorld, _ d: DoorDef, side: Float, offset: Float) -> String? {
    let f = forward(yaw: d.yaw) * side, r = right(yaw: d.yaw)
    var p = SIMD3<Float>.zero, free = false, reason = ""
    for back in [Float(0.9), 0.7, 0.5] {
      let at = d.position + r * offset - f * back
      guard let g = c.ground(below: at, lift: 0.9, mask: .withoutDoors) else { reason = "no floor in front of it"; continue }
      p = g.position
      if p.y < d.position.y - 0.5 { reason = String(format: "the floor in front of it is %.2f m lower", d.position.y - p.y); continue }
      if c.overlapsCapsule(feet: p, height: 1.8, radius: PlayerShape.radius - 0.02, ignoringBelow: 0.45, mask: .withoutDoors) { reason = "in front of it stands \(obstacle(c, p, f))"; continue }
      free = true
      break
    }
    guard free else { return reason }
    var n = worldUp
    for _ in 0..<18 {
      var m = CapsuleMove(position: p, velocity: f * 5, displacement: f * 0.1, grounded: true)
      m.groundNormal = n
      let q = c.moveCapsule(m, mask: .withoutDoors)
      if !q.grounded { return String(format: "the floor ends %.1f m behind it", max(0, simd_dot(q.position - d.position, f))) }
      p = q.position
      n = q.groundNormal
      if c.doorTouches(index: d.id, angle: side, feet: p, height: 1.8, radius: PlayerShape.radius - 0.03) { return "its own leaf is in the way" }
    }
    let far = simd_dot(p - d.position, f)
    if far > 0.6 { return nil }
    return String(format: "stopped %.2f m %@ it by %@", abs(far), far < 0 ? "in front of" : "behind", obstacle(c, p, f))
  }

  /// What stands in the way of somebody at p who wants to go towards f.
  private static func obstacle(_ c: CollisionWorld, _ p: SIMD3<Float>, _ f: SIMD3<Float>) -> String {
    let r = SIMD3(-f.z, 0, f.x)
    var best: RayHit?
    for y in [Float(0.5), 0.8, 1.2, 1.7] {
      for x in [Float(0), 0.25, -0.25] {
        if let h = c.raycast(from: p + r * x + SIMD3(0, y, 0) - f * 0.25, direction: f, maxDistance: 1, mask: .withoutDoors), h.distance < best?.distance ?? .infinity { best = h }
      }
    }
    guard let h = best else { return "something low or overhead" }
    return String(format: "%@ at height %.1f m", "\(h.surface)", h.position.y - p.y)
  }

  // MARK: Stairs

  private static func isStairs(_ r: RoomDef) -> Bool { r.type.hasPrefix("stair") }

  private static func staircases(_ w: CampusWorld, _ map: WalkMap, _ count: inout Int) -> [Problem] {
    var jobs: [(chunk: String, low: RoomDef, high: RoomDef)] = []
    for c in w.chunks {
      let all = (c.meta.rooms ?? []).filter(isStairs)
      for low in all {
        let m = low.bounds.center
        let above = all.filter { $0.floor == low.floor + 1 && abs($0.bounds.center.x - m.x) < low.bounds.extent.x && abs($0.bounds.center.z - m.z) < low.bounds.extent.z }
        if let high = above.min(by: { simd_distance_squared($0.bounds.center, m) < simd_distance_squared($1.bounds.center, m) }) { jobs.append((c.meta.id, low, high)) }
      }
    }
    count = jobs.count
    let list = jobs
    return parallel(list.count) { i -> Problem? in
      let j = list[i], from = j.low.bounds.min.y, to = j.high.bounds.min.y
      var area = AABB(min: simd_min(j.low.bounds.min, j.high.bounds.min), max: simd_max(j.low.bounds.max, j.high.bounds.max))
      area.min -= SIMD3(1, 0.6, 1)
      area.max = SIMD3(area.max.x + 1, to + 0.6, area.max.z + 1)
      let start = map.nodes(in: AABB(min: SIMD3(j.low.bounds.min.x, from - 0.3, j.low.bounds.min.z), max: SIMD3(j.low.bounds.max.x, from + 0.3, j.low.bounds.max.z)))
      let at = SIMD3(j.low.bounds.center.x, from, j.low.bounds.center.z), name = "\(j.low.name), floor \(j.low.floor) to \(j.high.floor)"
      guard !start.isEmpty else { return Problem(kind: .stairs, chunk: j.chunk, position: at, detail: "\(name): nobody can stand at the bottom") }
      let top = map.climb(from: start, within: area, until: to - 0.15)
      return top.y >= to - 0.15 ? nil : Problem(kind: .stairs, chunk: j.chunk, position: top, detail: String(format: "%@: stopped %.2f m above the lower floor, the next one is at %.2f m", name, top.y - from, to - from))
    }.compactMap { $0 }
  }

  // MARK: Lifts

  /// In front of every stop of every lift, where people wait.
  private static func landings(_ w: CampusWorld) -> [[SIMD3<Float>]] {
    w.elevators.map { e in
      e.stops.map { s in SIMD3(e.position.x, s.y, e.position.z) + forward(yaw: e.yaw) * ((s.rear == true ? -1 : 1) * (e.landingDoorPlane + 0.75)) }
    }
  }

  private static func liftStops(_ w: CampusWorld) -> [Problem] {
    let c = w.collision, m = c.movers!, own = m.elevatorStates, bare = SurfaceMask.all.subtracting(.movers).subtracting(.doors)
    defer { m.elevatorStates = own; m.pose(tick: 0) }
    var found: [Problem] = []
    var chunk: [String] = []
    for k in w.chunks { for _ in k.elevators { chunk.append(k.meta.id) } }
    // Every cab in turn at its first stop, its second, and so on, with open doors.
    for n in 0..<(w.elevators.map(\.stops.count).max() ?? 0) {
      m.elevatorStates = w.elevators.map { e in
        var s = ElevatorState(at: min(n, e.stops.count - 1))
        s.shut = 1_000_000
        return s
      }
      m.pose(tick: 1000)
      for (i, e) in w.elevators.enumerated() where n < e.stops.count {
        let s = e.stops[n], f = forward(yaw: e.yaw) * (s.rear == true ? -1 : 1), middle = SIMD3(e.position.x, s.y, e.position.z), out = middle + f * (e.landingDoorPlane + 0.9)
        func walk(_ from: SIMD3<Float>, _ to: SIMD3<Float>, _ what: String) {
          let d = simd_normalize(to - from)
          var p = from, normal = worldUp
          for _ in 0..<Int(simd_distance(from, to) / 0.1) {
            var x = CapsuleMove(position: p, velocity: d * 5, displacement: d * 0.1, grounded: true)
            x.groundNormal = normal
            let r = c.moveCapsule(x)
            guard r.grounded else { found.append(Problem(kind: .lift, chunk: chunk[i], position: r.position, detail: "\(e.name), stop \(s.name): no floor on the way \(what)")); return }
            p = r.position
            normal = r.groundNormal
          }
          if simd_distance(p, to) > 0.25 { found.append(Problem(kind: .lift, chunk: chunk[i], position: p, detail: String(format: "%@, stop %@: %.2f m short on the way %@, stopped by %@", e.name, s.name, simd_distance(p, to), what, obstacle(c, p, d)))) }
        }
        guard let g = c.ground(below: out, lift: 0.5), abs(g.position.y - s.y) < 0.25 else {
          found.append(Problem(kind: .lift, chunk: chunk[i], position: out, detail: "\(e.name), stop \(s.name): no floor in front of its doors"))
          continue
        }
        walk(g.position, middle, "in")
        walk(middle, g.position, "out")
      }
    }
    for (i, e) in w.elevators.enumerated() {
      let x = e.width / 2 - 0.3, z = e.depth / 2 - 0.3, r = right(yaw: e.yaw), f = forward(yaw: e.yaw)
      var y = e.stops[0].y + 0.02, high: Float?
      while y < e.stops[e.stops.count - 1].y + 0.05, high == nil {
        for (a, b) in [(Float(0), Float(0)), (x, z), (x, -z), (-x, z), (-x, -z)] where c.overlapsCapsule(feet: SIMD3(e.position.x, y, e.position.z) + r * a + f * b, height: e.height, radius: 0.3, ignoringBelow: 0, mask: bare) { high = y }
        y += 0.5
      }
      if let high { found.append(Problem(kind: .lift, chunk: chunk[i], position: SIMD3(e.position.x, high, e.position.z), detail: String(format: "%@: something solid in the shaft, %.1f m above the lowest stop", e.name, high - e.stops[0].y))) }
    }
    return found
  }

  // MARK: Trains

  private static func tracks(_ w: CampusWorld) -> [Problem] {
    w.trains.obstacles(w.collision).map { Problem(kind: .train, chunk: w.chunkName(at: $0.position), position: $0.position, detail: $0.detail) }
  }

  // MARK: Rooms

  private static func closedRooms(_ w: CampusWorld, _ map: WalkMap, _ ways: WalkMap.Ways, _ count: inout Int) -> [Problem] {
    let all = w.chunks.flatMap { c in (c.meta.rooms ?? []).map { (c.meta.id, $0) } }
    count = all.count
    return parallel(all.count) { i -> Problem? in
      let (chunk, r) = all[i], b = r.bounds, m = b.center
      let floor = map.nodeIndices(in: AABB(min: SIMD3(b.min.x, b.min.y - 0.3, b.min.z), max: SIMD3(b.max.x, max(b.min.y + 0.6, b.max.y - 1.7), b.max.z)))
      // The bounds of a turned room reach into its neighbours, so its middle counts most.
      let inner = floor.filter { abs(map.at[$0].x - m.x) < b.extent.x * 0.6 && abs(map.at[$0].z - m.z) < b.extent.z * 0.6 }, use = inner.isEmpty ? floor : inner
      if use.contains(where: { ways.isReachable($0) }) { return nil }
      let at = SIMD3(m.x, b.min.y, m.z), name = "\(r.name) (\(r.type), floor \(r.floor))"
      if use.isEmpty {
        // A few things are allowed to fill their room.
        let h = w.collision.ground(below: at, lift: 0.4)
        return Problem(kind: .room, chunk: chunk, position: at, detail: "\(name): " + (h == nil || h!.position.y < b.min.y - 1 ? "has no floor" : "there is no place to stand"))
      }
      return Problem(kind: .room, chunk: chunk, position: map.at[use[0]], detail: "\(name): no way leads there")
    }.compactMap { $0 }
  }

  // MARK: Loot

  private static func hiddenLoot(_ w: CampusWorld, _ map: WalkMap, _ ways: WalkMap.Ways) -> [Problem] {
    parallel(w.lootSpots.count) { i -> Problem? in
      let s = w.lootSpots[i], c = w.collision, p = s.position, chunk = w.chunks[s.chunk].meta.id
      func problem(_ t: String) -> Problem { Problem(kind: .loot, chunk: chunk, position: p, detail: "\(s.kind): \(t)") }
      if s.kind == .floor {
        guard let g = c.ground(below: p, lift: 0.3, mask: .withoutDoors) else { return problem("there is no floor below it") }
        if g.position.y < p.y - 0.15 { return problem(String(format: "floats %.2f m above the floor", p.y - g.position.y)) }
        if g.position.y > p.y + 0.15 { return problem(String(format: "is %.2f m deep in the floor", g.position.y - p.y)) }
      }
      // What the interact button asks for: near enough and in view.
      let near = map.nodeIndices(in: AABB(min: p - SIMD3(2.2, 2.2, 2.2), max: p + SIMD3(2.2, 1.2, 2.2)))
      var stands = false
      for n in near where simd_distance_squared(map.at[n] + SIMD3(0, 1.22, 0), p) < 2.2 * 2.2 {
        guard ways.isReachable(n) else { continue }
        stands = true
        let eye = map.at[n] + SIMD3(0, 1.62, 0), low = map.at[n] + SIMD3(0, 1.05, 0)
        if s.kind == .floor {
          let q = p + SIMD3(0, 0.15, 0)
          if c.lineOfSight(from: eye, to: q, mask: .withoutDoors) || c.lineOfSight(from: low, to: q, mask: .withoutDoors) { return nil }
        } else if c.lineOfSight(from: eye, to: p + SIMD3(0, 0.8, 0) + forward(yaw: s.yaw) * 0.6, mask: .withoutDoors) || c.lineOfSight(from: eye, to: p + SIMD3(0, 1.4, 0), mask: .withoutDoors) {
          return nil
        }
      }
      if stands { return problem("hidden from everywhere around it") }
      return problem(near.isEmpty ? "nobody can stand near it" : "no way leads there")
    }.compactMap { $0 }
  }
}

private enum PlayerShape {
  static let radius: Float = 0.32
  /// The highest ledge that PlayerMotor climbs.
  static let climb: Float = 1.32
}

extension CampusWorld {
  /// The building at a point, or else the terrain.
  func chunkName(at p: SIMD3<Float>) -> String {
    func size(_ b: AABB) -> Float { b.extent.x * b.extent.z }
    return chunks.filter { $0.meta.bounds.expanded(0.5).contains(p) }.min { size($0.meta.bounds) < size($1.meta.bounds) }?.meta.id ?? "outdoors"
  }
}

/// Runs a closure for every index on at most six threads.
private func parallel<T>(_ n: Int, _ body: @Sendable (Int) -> T) -> [T] {
  let out = UnsafeMutableBufferPointer<T?>.allocate(capacity: max(n, 1))
  out.initialize(repeating: nil)
  defer { out.deinitialize(); out.deallocate() }
  nonisolated(unsafe) let slots = out
  let threads = n < 48 ? 1 : 6
  DispatchQueue.concurrentPerform(iterations: threads) { t in
    var i = t
    while i < n { slots[i] = body(i); i += threads }
  }
  return (0..<n).map { slots[$0]! }
}

/// Gathers points that lie close together.
private struct Clusters {
  private(set) var all: [(center: SIMD3<Float>, count: Int)] = []
  private var cells: [SIMD3<Int32>: Int] = [:]
  mutating func add(_ p: SIMD3<Float>) {
    let k = SIMD3<Int32>((p / 4).rounded(.down))
    for x in Int32(-1)...1 {
      for z in Int32(-1)...1 {
        if let i = cells[k &+ SIMD3(x, 0, z)] { all[i].count += 1; cells[k] = i; return }
      }
    }
    cells[k] = all.count
    all.append((p, 1))
  }
}

/// Every place where somebody can stand, half a metre apart, found by walking.
final class WalkMap: @unchecked Sendable {
  static let cell: Float = 0.5

  let world: CollisionWorld
  private let low: SIMD2<Float>
  private let nx, nz: Int
  /// Places of one column of the grid are chained.
  private var heads: [Int32]
  private var next: [Int32] = []
  private(set) var at: [SIMD3<Float>] = []
  /// Places with the same root hang together on foot.
  private var parent: [Int32] = []
  private(set) var holes: [SIMD3<Float>] = []
  /// Ways that go in one direction only, or up a ledge: from a place to a point.
  private var jumps: [(from: Int32, to: SIMD3<Float>)] = []
  private var sky: Set<Int32> = []

  var count: Int { at.count }

  init(_ w: CollisionWorld) {
    world = w
    low = SIMD2(w.playBounds.min.x, w.playBounds.min.z)
    // extent is only half of the size.
    nx = Int((w.playBounds.extent.x * 2 / Self.cell).rounded(.up)) + 1
    nz = Int((w.playBounds.extent.z * 2 / Self.cell).rounded(.up)) + 1
    heads = [Int32](repeating: -1, count: nx * nz)
  }

  // MARK: Looking up

  private func column(_ x: Float, _ z: Float) -> Int? {
    let i = Int(((x - low.x) / Self.cell).rounded(.down)), j = Int(((z - low.y) / Self.cell).rounded(.down))
    return i >= 0 && j >= 0 && i < nx && j < nz ? j * nx + i : nil
  }

  /// The place that stands for a point: in the same column and at about the same height.
  func node(at p: SIMD3<Float>) -> Int? {
    guard let c = column(p.x, p.z) else { return nil }
    var i = heads[c]
    while i >= 0 {
      if abs(at[Int(i)].y - p.y) < 0.6 { return Int(i) }
      i = next[Int(i)]
    }
    return nil
  }

  func nodeIndices(in b: AABB) -> [Int] {
    var all: [Int] = []
    let x0 = max(0, Int(((b.min.x - low.x) / Self.cell).rounded(.down))), x1 = min(nx - 1, Int(((b.max.x - low.x) / Self.cell).rounded(.down)))
    let z0 = max(0, Int(((b.min.z - low.y) / Self.cell).rounded(.down))), z1 = min(nz - 1, Int(((b.max.z - low.y) / Self.cell).rounded(.down)))
    guard x0 <= x1, z0 <= z1 else { return [] }
    for z in z0...z1 {
      for x in x0...x1 {
        var i = heads[z * nx + x]
        while i >= 0 {
          if b.contains(at[Int(i)]) { all.append(Int(i)) }
          i = next[Int(i)]
        }
      }
    }
    return all
  }

  func nodes(in b: AABB) -> [SIMD3<Float>] { nodeIndices(in: b).map { at[$0] } }

  private func root(_ i: Int32) -> Int32 {
    var r = i
    while parent[Int(r)] != r { parent[Int(r)] = parent[Int(parent[Int(r)])]; r = parent[Int(r)] }
    return r
  }

  // MARK: Walking

  private enum Step { case stand(SIMD3<Float>), jump(SIMD3<Float>), void(SIMD3<Float>), none }

  private static let directions: [SIMD2<Float>] = (0..<8).map { let a = Float($0) * .pi / 4; return SIMD2(sin(a), -cos(a)) }

  /// Walks to the middle of the next cell, as a player would. Over an edge it falls, and before a ledge it climbs.
  private func step(_ p: SIMD3<Float>, _ d: SIMD2<Float>, length: Float) -> Step {
    var q = p, n = worldUp
    let v = SIMD3(d.x, 0, d.y), parts = max(1, Int((length / 0.125).rounded(.up)))
    for _ in 0..<parts {
      var m = CapsuleMove(position: q, velocity: v * 5, displacement: v * (length / Float(parts)), grounded: true)
      m.groundNormal = n
      let r = world.moveCapsule(m, mask: .withoutDoors)
      if !r.grounded { return fall(r.position) }
      q = r.position
      n = r.groundNormal
    }
    if simd_dot(q - p, v) < length * 0.4, let l = world.ledge(feet: p, direction: v, height: 1.8, radius: PlayerShape.radius, minRise: 0.46, maxRise: PlayerShape.climb) { return .jump(l.feet) }
    return .stand(q)
  }

  private func fall(_ from: SIMD3<Float>) -> Step {
    var p = from
    let depth = p.y - world.bounds.min.y + 2
    if let h = world.sweepCapsule(feet: p, height: 1.8, radius: PlayerShape.radius - 0.02, by: SIMD3(0, -depth, 0), mask: .withoutDoors) { p.y -= max(0, h.distance - 0.05) } else { return .void(from) }
    // Slides down whatever is too steep.
    var v = SIMD3<Float>(0, -4, 0)
    for _ in 0..<160 {
      let r = world.moveCapsule(CapsuleMove(position: p, velocity: v, displacement: SIMD3(v.x, -9, v.z) / 60, grounded: false), mask: .withoutDoors)
      if r.grounded { return .jump(r.position) }
      p = r.position
      v = SIMD3(r.velocity.x, max(r.velocity.y - 0.2, -9), r.velocity.z)
      if p.y < world.bounds.min.y - 1 { return .void(from) }
    }
    return .none
  }

  private func canStand(_ p: SIMD3<Float>) -> Bool { !world.overlapsCapsule(feet: p, height: 1.8, radius: PlayerShape.radius - 0.02, ignoringBelow: 0.45, mask: .withoutDoors) }

  private func add(_ p: SIMD3<Float>, to part: Int32?) -> Int32? {
    guard let c = column(p.x, p.z) else { return nil }
    let i = Int32(at.count)
    at.append(p)
    next.append(heads[c])
    heads[c] = i
    parent.append(part ?? i)
    return i
  }

  func explore(from seeds: [SIMD3<Float>]) {
    var queue = seeds, k = 0, first = seeds.count
    while k < queue.count {
      let s = queue[k]
      k += 1
      // In the middle of its cell if there is room. On the border between two cells rounding would decide where a step ends.
      guard let g = stand(at: middle(of: s)) ?? stand(at: s) else { continue }
      if let n = node(at: g) { if k <= first { markSky(n, g) }; continue }
      guard let n = add(g, to: nil) else { continue }
      if k <= first { markSky(Int(n), g) }
      let old = jumps.count
      spread(from: n)
      // Whatever lies below an edge or on top of a ledge may be somewhere new.
      for j in jumps[old...] where node(at: j.to) == nil { queue.append(j.to) }
      if first > queue.count { first = queue.count }
    }
  }

  /// A way from one place to another that has nothing to do with walking.
  func link(_ a: SIMD3<Float>, _ b: SIMD3<Float>) { if let n = node(at: a) { jumps.append((Int32(n), b)) } }

  private func middle(of p: SIMD3<Float>) -> SIMD3<Float> {
    SIMD3(low.x + (((p.x - low.x) / Self.cell).rounded(.down) + 0.5) * Self.cell, p.y, low.y + (((p.z - low.y) / Self.cell).rounded(.down) + 0.5) * Self.cell)
  }

  private func stand(at p: SIMD3<Float>) -> SIMD3<Float>? {
    guard let g = world.ground(below: p, lift: 0.3, mask: .withoutDoors), g.normal.y > CollisionWorld.walkableCosine, canStand(g.position) else { return nil }
    return g.position
  }

  private func markSky(_ n: Int, _ p: SIMD3<Float>) { if let h = world.skyGround(x: p.x, z: p.z), abs(h.position.y - p.y) < 0.3 { sky.insert(Int32(n)) } }

  private func spread(from first: Int32) {
    var front = [first]
    while !front.isEmpty {
      let now = front
      front.removeAll(keepingCapacity: true)
      let found = parallel(now.count) { [self] i -> [Step] in
        let n = now[i], p = at[Int(n)], home = rootWithoutChange(n)
        var out: [Step] = []
        var blocked = false
        for d in 0..<8 where d % 2 == 0 || blocked {
          let v = Self.directions[d], length = d % 2 == 0 ? Self.cell : Self.cell * 1.4142
          // Somebody has been there already.
          if let o = node(at: p + SIMD3(v.x, 0, v.y) * length), rootWithoutChange(Int32(o)) == home { continue }
          let s = step(p, v, length: length)
          if case .stand(let q) = s, simd_distance_squared(p, q) > length * length * 0.8 {} else { blocked = true }
          out.append(s)
        }
        return out
      }
      for (i, steps) in found.enumerated() {
        for s in steps {
          switch s {
          case .stand(let q):
            if let o = node(at: q) { join(now[i], Int32(o)) } else if let n = add(q, to: root(now[i])) { front.append(n) }
          case .jump(let q): jumps.append((now[i], q))
          case .void(let q): holes.append(q)
          case .none: break
          }
        }
      }
    }
  }

  private func rootWithoutChange(_ i: Int32) -> Int32 {
    var r = i
    while parent[Int(r)] != r { r = parent[Int(r)] }
    return r
  }

  private func join(_ a: Int32, _ b: Int32) {
    let x = root(a), y = root(b)
    if x != y { parent[Int(max(x, y))] = min(x, y) }
  }

  /// Walks from some places as long as it stays inside a box, and returns the highest place it gets to.
  func climb(from start: [SIMD3<Float>], within b: AABB, until goal: Float) -> SIMD3<Float> {
    struct Key: Hashable { var x, y, z: Int32 }
    func key(_ p: SIMD3<Float>) -> Key { Key(x: Int32((p.x / 0.3).rounded(.down)), y: Int32((p.y / 0.5).rounded(.down)), z: Int32((p.z / 0.3).rounded(.down))) }
    var seen = Set(start.map(key)), queue = start, k = 0, top = start.max { $0.y < $1.y }!
    while k < queue.count, k < 20_000 {
      let p = queue[k]
      k += 1
      for d in Self.directions {
        guard case .stand(let q) = step(p, d, length: 0.36), b.contains(q), seen.insert(key(q)).inserted else { continue }
        if q.y > top.y { top = q }
        if q.y >= goal { return q }
        queue.append(q)
      }
    }
    return top
  }

  // MARK: How the parts hang together

  struct Part {
    var sample: SIMD3<Float>
    var count: Int
    var underSky = false
    /// From the largest part one gets here, and from here to there: on foot, by climbing or by jumping down.
    var isReachable = false, leadsOut = false
  }

  struct Ways: Sendable {
    fileprivate(set) var parts: [Part]
    fileprivate(set) var partOf: [Int32]
    fileprivate(set) var mainCount: Int
    func isReachable(_ node: Int) -> Bool { parts[Int(partOf[node])].isReachable }
  }

  func ways() -> Ways {
    var number: [Int32: Int32] = [:], parts: [Part] = [], partOf = [Int32](repeating: 0, count: at.count)
    for i in at.indices {
      let r = root(Int32(i))
      let k = number[r] ?? { number[r] = Int32(parts.count); parts.append(Part(sample: at[i], count: 0)); return Int32(parts.count - 1) }()
      partOf[i] = k
      parts[Int(k)].count += 1
    }
    for n in sky { parts[Int(partOf[Int(n)])].underSky = true }
    guard let main = parts.indices.max(by: { parts[$0].count < parts[$1].count }) else { return Ways(parts: [], partOf: [], mainCount: 0) }
    var out = [Set<Int32>](repeating: [], count: parts.count), into = out
    for j in jumps {
      guard let t = node(at: j.to) else { continue }
      let a = partOf[Int(j.from)], b = partOf[t]
      if a != b { out[Int(a)].insert(b); into[Int(b)].insert(a) }
    }
    func reach(_ links: [Set<Int32>]) -> [Bool] {
      var seen = [Bool](repeating: false, count: parts.count), stack = [Int32(main)]
      seen[main] = true
      while let p = stack.popLast() { for q in links[Int(p)] where !seen[Int(q)] { seen[Int(q)] = true; stack.append(q) } }
      return seen
    }
    let there = reach(out), back = reach(into)
    for i in parts.indices { parts[i].isReachable = there[i]; parts[i].leadsOut = back[i] }
    return Ways(parts: parts, partOf: partOf, mainCount: parts[main].count)
  }
}
