import Foundation
import HFCore
import simd

/// How to get from one point of a route to the next.
public enum NavMove: UInt8, Codable, Sendable {
  case walk = 0
  /// Walk through a door, which may have to be opened first.
  case door
  /// Walk off a ledge and fall.
  case drop
  /// Jump while walking forward, which climbs onto something.
  case climb
  /// Jump over something low and land beyond it.
  case vault
  /// Jump over the edge of a roof. Too deep for falling, so the glider has to open.
  case glide
}

struct NavPoint: BitwiseCopyable, Sendable {
  var x, y, z: Float
  init(_ v: SIMD3<Float>) { x = v.x; y = v.y; z = v.z }
  @inline(__always) var simd: SIMD3<Float> { SIMD3(x, y, z) }
}

/// A convex, nearly flat piece of walkable ground.
struct NavPolygon: BitwiseCopyable, Sendable {
  static let crouch: UInt8 = 1, water: UInt8 = 2, indoor: UInt8 = 4, toMain: UInt8 = 8, fromMain: UInt8 = 16, open: UInt8 = 32, track: UInt8 = 64, ice: UInt8 = 128

  var cx, cy, cz: Float
  /// Rise per metre east and south.
  var slopeX, slopeZ: Float
  var firstVertex: UInt32
  var firstLink: UInt32
  var vertexCount: UInt8
  var flags: UInt8
  var linkCount: UInt16
  /// Index into CampusWorld.doors of the opening this is, or -1.
  var door: Int32
  /// Pieces joined by walking alone, and pieces that can all be reached from each other with jumps as well.
  var walk: UInt32
  var part: UInt32
  var area: Float

  @inline(__always) var center: SIMD3<Float> { SIMD3(cx, cy, cz) }
  @inline(__always) func height(_ x: Float, _ z: Float) -> Float { cy + slopeX * (x - cx) + slopeZ * (z - cz) }
}

/// From one polygon into another: through a part of an edge, or by a jump.
struct NavLink: BitwiseCopyable, Sendable {
  var to: UInt32
  /// Walking: edge in bits 0-7, part of it from t0 (8-15) to t1 (16-23). Jumps: index into NavMesh.jumps in bits 0-27. The move is in bits 28-31.
  var bits: UInt32

  init(to: UInt32, edge: Int, t0: Float, t1: Float) {
    self.to = to
    bits = UInt32(edge) | UInt32((saturate(t0) * 255).rounded(.down)) << 8 | UInt32((saturate(t1) * 255).rounded(.up)) << 16
  }
  init(to: UInt32, jump: Int, move: NavMove) {
    self.to = to
    bits = UInt32(jump) | UInt32(move.rawValue) << 28
  }
  @inline(__always) var move: NavMove { NavMove(rawValue: UInt8(bits >> 28)) ?? .walk }
  @inline(__always) var isJump: Bool { bits >> 28 != 0 }
  @inline(__always) var jump: Int { Int(bits & 0xFFF_FFFF) }
  @inline(__always) var edge: Int { Int(bits & 0xFF) }
  @inline(__always) var t0: Float { Float(bits >> 8 & 0xFF) / 255 }
  @inline(__always) var t1: Float { Float(bits >> 16 & 0xFF) / 255 }
}

struct NavJump: BitwiseCopyable, Sendable { var from, to: NavPoint }

/// Buckets of polygons on the plan.
struct NavGrid: Codable, Sendable, Equatable {
  static let size: Float = 4
  var x0, z0: Float
  var width, height: Int
  @inline(__always) func column(_ x: Float) -> Int { min(max(Int((x - x0) / Self.size), 0), width - 1) }
  @inline(__always) func row(_ z: Float) -> Int { min(max(Int((z - z0) / Self.size), 0), height - 1) }
}

struct NavMeta: Codable, Sendable {
  var version = NavSettings.version
  var settings = NavSettings()
  var world = ""
  /// Of all collision and doors, as hexadecimal digits.
  var fingerprint = ""
  var grid = NavGrid(x0: 0, z0: 0, width: 1, height: 1)
  /// The part that holds most of the ground.
  var main: UInt32 = 0
  var parts = 0
}

/// Walkable ground as linked convex polygons, with everything needed to search it. Immutable, so any thread may read it.
final class NavMesh: @unchecked Sendable {
  /// Reference places for lower bounds of distances: from each of them and to each of them.
  static let landmarks = 8
  static let unit: Float = 0.1

  let meta: NavMeta
  let polygons: UnsafeMutableBufferPointer<NavPolygon>
  let vertices: UnsafeMutableBufferPointer<NavPoint>
  let links: UnsafeMutableBufferPointer<NavLink>
  let jumps: UnsafeMutableBufferPointer<NavJump>
  let cellStart: UnsafeMutableBufferPointer<UInt32>
  let cellItems: UnsafeMutableBufferPointer<UInt32>
  /// Per link 8 distances from the landmarks and then 8 to them, in units of 10 cm.
  let bounds: UnsafeMutableBufferPointer<UInt16>
  /// Where a link is entered. Derived.
  let middle: UnsafeMutableBufferPointer<NavPoint>

  init(meta: NavMeta, polygons p: some Collection<NavPolygon>, vertices v: some Collection<NavPoint>, links l: some Collection<NavLink>, jumps j: some Collection<NavJump>,
       cellStart cs: some Collection<UInt32>, cellItems ci: some Collection<UInt32>, bounds b: some Collection<UInt16>) {
    func copy<T>(_ c: some Collection<T>) -> UnsafeMutableBufferPointer<T> {
      let u = UnsafeMutableBufferPointer<T>.allocate(capacity: max(c.count, 1))
      _ = u.initialize(from: c)
      return UnsafeMutableBufferPointer(rebasing: u[0..<c.count])
    }
    self.meta = meta
    polygons = copy(p); vertices = copy(v); links = copy(l); jumps = copy(j); cellStart = copy(cs); cellItems = copy(ci); bounds = copy(b)
    middle = .allocate(capacity: max(links.count, 1))
    middle.initialize(repeating: NavPoint(.zero))
    for q in polygons {
      for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) {
        let k = links[i]
        if k.isJump { middle[i] = jumps[k.jump].from } else { let (a, b) = portal(q, k); middle[i] = NavPoint((a + b) / 2) }
      }
    }
  }

  deinit {
    for p in [UnsafeMutableRawPointer(polygons.baseAddress), .init(vertices.baseAddress), .init(links.baseAddress), .init(jumps.baseAddress), .init(cellStart.baseAddress),
              .init(cellItems.baseAddress), .init(bounds.baseAddress), .init(middle.baseAddress)] { p?.deallocate() }
  }

  /// Finds the doors of a world again by their places. Their numbers change whenever any building gets more or fewer doors,
  /// so what a file or an unchanged tile says about them is only a hint. Openings whose door is gone become plain ground.
  func matchDoors(_ world: CampusWorld) {
    for i in polygons.indices where polygons[i].door >= 0 {
      let c = polygons[i].center
      var found: Int32 = -1, best: Float = 1.44
      world.doorGrid.visit(near: c, radius: 1.2) { k in
        let v = world.doors[k].position - c, d = v.x * v.x + v.z * v.z
        if abs(v.y) < 1.2, d < best { best = d; found = Int32(k) }
      }
      polygons[i].door = found
    }
  }

  // MARK: Shape

  /// The ends of the passage from polygon q through link k: right and left as seen by somebody who walks through.
  @inline(__always) func portal(_ q: NavPolygon, _ k: NavLink) -> (right: SIMD3<Float>, left: SIMD3<Float>) {
    let f = Int(q.firstVertex), n = Int(q.vertexCount), e = k.edge
    let a = vertices[f + e].simd, b = vertices[f + (e + 1 == n ? 0 : e + 1)].simd, d = b - a
    return (a + d * k.t0, a + d * k.t1)
  }

  @inline(__always) func contains(_ q: NavPolygon, _ x: Float, _ z: Float, slack: Float = 0) -> Bool {
    let f = Int(q.firstVertex), n = Int(q.vertexCount)
    var a = vertices[f + n - 1]
    for i in 0..<n {
      let b = vertices[f + i]
      if (b.x - a.x) * (z - a.z) - (x - a.x) * (b.z - a.z) < -slack { return false }
      a = b
    }
    return true
  }

  /// The nearest point of a polygon on the plan, with its height.
  func closest(_ q: NavPolygon, _ p: SIMD3<Float>) -> SIMD3<Float> {
    if contains(q, p.x, p.z) { return SIMD3(p.x, q.height(p.x, p.z), p.z) }
    let f = Int(q.firstVertex), n = Int(q.vertexCount)
    var best = Float.infinity, at = q.center, a = vertices[f + n - 1].simd
    for i in 0..<n {
      let b = vertices[f + i].simd, u = SIMD2(b.x - a.x, b.z - a.z)
      let t = saturate(simd_dot(SIMD2(p.x - a.x, p.z - a.z), u) / max(simd_length_squared(u), 1e-9)), c = a + (b - a) * t
      let d = simd_distance_squared(SIMD2(c.x, c.z), SIMD2(p.x, p.z))
      if d < best { best = d; at = c }
      a = b
    }
    return at
  }

  // MARK: Finding places

  /// The polygon somebody at p stands on, or the nearest one within reach. Ground above the feet counts for less than ground below.
  func locate(_ p: SIMD3<Float>, reach: Float, above: Float = 0.6, below: Float = 1.6, where accept: (NavPolygon) -> Bool = { _ in true }) -> (polygon: Int, point: SIMD3<Float>)? {
    let g = meta.grid
    guard p.x.isFinite, p.y.isFinite, p.z.isFinite, polygons.count > 0 else { return nil }
    var best = Float.infinity, found = -1, at = p
    for r in g.row(p.z - reach)...g.row(p.z + reach) {
      for c in g.column(p.x - reach)...g.column(p.x + reach) {
        let k = r * g.width + c
        for i in cellStart[k]..<cellStart[k + 1] {
          let index = Int(cellItems[Int(i)]), q = polygons[index]
          // Quick rejection by height at the nearest point of its plane.
          let y = q.height(min(max(p.x, q.cx - 24), q.cx + 24), min(max(p.z, q.cz - 24), q.cz + 24)) - p.y
          if y > above + 8 || y < -below - 8 { continue }
          let c = closest(q, p), dy = c.y - p.y
          if dy > above || dy < -below { continue }
          let d = simd_distance_squared(SIMD2(c.x, c.z), SIMD2(p.x, p.z))
          if d > reach * reach { continue }
          let score = d + dy * dy * 0.25
          if score < best, accept(q) { best = score; found = index; at = c }
        }
      }
    }
    return found >= 0 ? (found, at) : nil
  }

  /// Follows a straight line over the ground. Returns how far along it (0 to 1) walking is possible, and the polygon where that ends.
  func walk(_ from: SIMD3<Float>, _ start: Int, _ to: SIMD3<Float>) -> (t: Float, polygon: Int) {
    var k = start, t: Float = 0
    let ox = from.x, oz = from.z, dx = to.x - ox, dz = to.z - oz
    for _ in 0..<512 {
      let q = polygons[k], f = Int(q.firstVertex), n = Int(q.vertexCount)
      // Where the line leaves this polygon.
      var exit: Float = 1, edge = -1, share: Float = 0, a = vertices[f]
      for i in 0..<n {
        let b = vertices[f + (i + 1 == n ? 0 : i + 1)], ex = b.x - a.x, ez = b.z - a.z
        let side = ex * (oz - a.z) - (ox - a.x) * ez, rate = ex * dz - dx * ez
        if rate < -1e-9 {
          let u = side / -rate
          if u < exit || edge < 0 && u <= 1 { exit = max(u, 0); edge = i; share = ((ox + dx * exit - a.x) * ex + (oz + dz * exit - a.z) * ez) / max(ex * ex + ez * ez, 1e-9) }
        }
        a = b
      }
      // A place on another floor, right above or below, is not reached.
      if edge < 0 || exit >= 1 { return (abs(q.height(to.x, to.z) - to.y) < 1.1 ? 1 : 0.999, k) }
      t = max(t, exit)
      var next = -1
      for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) {
        let l = links[i]
        if !l.isJump, l.edge == edge, share >= l.t0 - 0.004, share <= l.t1 + 0.004, polygons[Int(l.to)].door == q.door { next = Int(l.to); break }
      }
      guard next >= 0 else { return (t, k) }
      k = next
    }
    return (t, k)
  }

  // MARK: Searching

  @inline(__always) func from(_ l: Int) -> SIMD8<UInt16> { UnsafeRawPointer(bounds.baseAddress! + l * 16).loadUnaligned(as: SIMD8<UInt16>.self) }
  @inline(__always) func to(_ l: Int) -> SIMD8<UInt16> { UnsafeRawPointer(bounds.baseAddress! + l * 16 + 8).loadUnaligned(as: SIMD8<UInt16>.self) }

  /// Where walking goes on after a link.
  @inline(__always) func landing(_ i: Int) -> SIMD3<Float> {
    let k = links[i]
    return k.isJump ? jumps[k.jump].to.simd : middle[i].simd
  }

  /// Metres of walking that a link is worth besides the way to it.
  @inline(__always) func toll(_ i: Int) -> Float {
    let k = links[i]
    var c: Float = polygons[Int(k.to)].door >= 0 ? 1.5 : 0
    if k.isJump {
      let j = jumps[k.jump]
      // Below about 6 m the glider does not open, and the fall hurts.
      let deep = k.move == .glide ? j.from.y - j.to.y : 0
      c += simd_distance(j.from.simd, j.to.simd) + (k.move == .drop ? 3 : k.move == .climb ? 6 : k.move == .vault ? 8 : deep > 6.1 ? 24 : 45 + 20 * (deep - 4.2))
    }
    return c
  }

  @inline(__always) func pace(_ q: NavPolygon) -> Float {
    if q.flags & (NavPolygon.crouch | NavPolygon.water | NavPolygon.track) == 0 { return 1 }
    return q.flags & NavPolygon.track != 0 ? 8 : q.flags & NavPolygon.crouch != 0 ? 2 : 1.5
  }
}

/// What a search should stay away from. Costs are factors on the length of the way.
public struct NavOptions: Sendable {
  public struct Area: Sendable {
    public var center: SIMD3<Float>
    public var radius: Float
    public var cost: Float
    public init(center: SIMD3<Float>, radius: Float, cost: Float) { self.center = center; self.radius = radius; self.cost = cost }
  }
  /// The circle outside which it storms. A radius of 0 means everywhere is safe.
  public var safeCenter = SIMD2<Float>(0, 0)
  public var safeRadius: Float = 0
  public var stormCost: Float = 3
  public var avoid: [Area] = []
  /// Ways that need jumping, climbing or letting oneself fall.
  public var jumps = true
  /// How many steps a search may take before it settles for the best it has.
  public var effort = 40_000
  /// 1 finds the shortest way. More finds one sooner that is at most this much longer, and hardly ever is.
  public var haste: Float = 1.3
  public init() {}
}

/// Working memory of a search. Reused, so that searching does not allocate. Only one search uses it at a time.
final class NavScratch: @unchecked Sendable {
  struct Entry { var f: Float; var node: UInt32 }
  var cost: UnsafeMutablePointer<Float>
  var parent: UnsafeMutablePointer<UInt32>
  var stamp: UnsafeMutablePointer<UInt32>
  var done: UnsafeMutablePointer<UInt32>
  var round: UInt32 = 0
  var heap: [Entry] = []
  var chain: [UInt32] = []
  let count: Int
  // The search in progress.
  var a = SIMD3<Float>(), b = SIMD3<Float>()
  var start = 0, goal = 0
  var options = NavOptions()
  var goalFrom = SIMD8<Float>(), goalTo = SIMD8<Float>()
  var nearest = Float.infinity, best = UInt32.max
  var direct = false
  var steps = 0
  /// What a metre in the storm costs more, when the way has to end inside the circle.
  var surcharge: Float = 0

  init(links: Int) {
    count = links
    cost = .allocate(capacity: links + 1)
    parent = .allocate(capacity: links + 1)
    stamp = .allocate(capacity: links + 1)
    stamp.initialize(repeating: 0, count: links + 1)
    done = .allocate(capacity: links + 1)
    done.initialize(repeating: 0, count: links + 1)
    heap.reserveCapacity(4096)
  }
  deinit { cost.deallocate(); parent.deallocate(); stamp.deallocate(); done.deallocate() }

  @inline(__always) func push(_ e: Entry) {
    var i = heap.count
    heap.append(e)
    heap.withUnsafeMutableBufferPointer { h in
      while i > 0 {
        let p = (i - 1) >> 1
        if h[p].f <= e.f { break }
        h[i] = h[p]
        i = p
      }
      h[i] = e
    }
  }

  @inline(__always) func pop() -> Entry? {
    guard let top = heap.first else { return nil }
    let last = heap.removeLast()
    guard !heap.isEmpty else { return top }
    let n = heap.count
    heap.withUnsafeMutableBufferPointer { h in
      var i = 0
      while true {
        var c = 2 * i + 1
        if c >= n { break }
        if c + 1 < n, h[c + 1].f < h[c].f { c += 1 }
        if h[c].f >= last.f { break }
        h[i] = h[c]
        i = c
      }
      h[i] = last
    }
    return top
  }
}

extension NavMesh {
  enum Progress { case running, found, failed }

  /// A* over the passages between polygons. Leaves the passages in `s.chain`, from start to goal.
  /// Returns false when the goal was not found, and then the chain leads to the place that seemed nearest to it.
  func search(from a: SIMD3<Float>, _ start: Int, to b: SIMD3<Float>, _ goal: Int, _ o: NavOptions, _ s: NavScratch) -> Bool {
    begin(from: a, start, to: b, goal, o, s)
    return advance(s, steps: .max) == .found
  }

  /// Prepares a search that `advance` carries out bit by bit.
  func begin(from a: SIMD3<Float>, _ start: Int, to b: SIMD3<Float>, _ goal: Int, _ o: NavOptions, _ s: NavScratch) {
    s.a = a; s.b = b; s.start = start; s.goal = goal; s.options = o
    // What is near is found soon or not at all.
    if o.effort <= 40_000 { s.options.effort = min(o.effort, 4000 + Int(min(simd_distance(a, b), 1000) * 150)) }
    s.steps = 0
    s.surcharge = o.safeRadius > 0 && simd_distance(SIMD2(b.x, b.z), o.safeCenter) < o.safeRadius ? o.stormCost - 1 : 0
    // Distances between the landmarks and the goal itself.
    var goalFrom = SIMD8<Float>(repeating: .infinity), goalTo = SIMD8<Float>(repeating: .infinity)
    let g = polygons[goal]
    for i in Int(g.firstLink)..<Int(g.firstLink) + Int(g.linkCount) {
      goalTo = simd_min(goalTo, SIMD8<Float>(to(i)) * Self.unit + (simd_distance(b, middle[i].simd) + toll(i)))
      let n = polygons[Int(links[i].to)]
      for j in Int(n.firstLink)..<Int(n.firstLink) + Int(n.linkCount) where Int(links[j].to) == goal {
        goalFrom = simd_min(goalFrom, SIMD8<Float>(from(j)) * Self.unit + simd_distance(b, landing(j)))
      }
    }
    goalFrom.replace(with: 0, where: goalFrom .> 1e9)
    goalTo.replace(with: 1e9, where: goalTo .> 1e9)
    s.goalFrom = goalFrom; s.goalTo = goalTo
    restart(s, direct: true)
  }

  private func restart(_ s: NavScratch, direct: Bool) {
    s.heap.removeAll(keepingCapacity: true)
    s.chain.removeAll(keepingCapacity: true)
    s.round &+= 1
    s.nearest = .infinity
    s.best = .max
    s.direct = direct
    if s.start != s.goal { expand(s, s.start, at: s.a, cost: 0, by: .max, notBack: -1) }
  }

  @inline(__always) private func estimate(_ s: NavScratch, _ l: Int) -> Float {
    let x = s.goalFrom - SIMD8<Float>(from(l)) * Self.unit, y = SIMD8<Float>(to(l)) * Self.unit - s.goalTo
    let p = landing(l), h = max(simd_reduce_max(simd_max(x, y)), simd_distance(p, s.b))
    return s.surcharge > 0 ? h + s.surcharge * max(0, simd_distance(SIMD2(p.x, p.z), s.options.safeCenter) - s.options.safeRadius) : h
  }

  @inline(__always) private func factor(_ s: NavScratch, _ p: SIMD3<Float>, _ q: NavPolygon) -> Float {
    var f = pace(q)
    if s.options.safeRadius > 0, simd_distance_squared(SIMD2(p.x, p.z), s.options.safeCenter) > s.options.safeRadius * s.options.safeRadius { f *= s.options.stormCost }
    var worst: Float = 1
    for v in s.options.avoid where simd_distance_squared(p, v.center) < v.radius * v.radius { worst = max(worst, v.cost) }
    return f * worst
  }

  /// Buildings farther than this from both ends of a way are passed by, not through.
  private static let through: Float = 90

  @inline(__always) private func expand(_ s: NavScratch, _ polygon: Int, at p: SIMD3<Float>, cost: Float, by parent: UInt32, notBack back: Int) {
    let q = polygons[polygon], round = s.round, end = links.count
    if polygon == s.goal {
      let c = cost + simd_distance(p, s.b) * factor(s, s.b, q)
      if s.stamp[end] != round || c < s.cost[end] {
        s.stamp[end] = round
        s.cost[end] = c
        s.parent[end] = parent
        s.push(.init(f: c, node: UInt32(end)))
      }
      return
    }
    for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) {
      let k = links[i], m = middle[i].simd
      if Int(k.to) == back || (k.isJump && !s.options.jumps) { continue }
      if s.direct, polygons[Int(k.to)].flags & NavPolygon.indoor != 0, max(abs(m.x - s.a.x), abs(m.z - s.a.z)) > Self.through, max(abs(m.x - s.b.x), abs(m.z - s.b.z)) > Self.through { continue }
      let c = cost + simd_distance(p, m) * factor(s, m, q) + toll(i)
      if s.stamp[i] == round, c >= s.cost[i] || s.done[i] == round { continue }
      s.stamp[i] = round
      s.cost[i] = c
      s.parent[i] = parent
      s.push(.init(f: c + estimate(s, i) * s.options.haste, node: UInt32(i)))
    }
  }

  func advance(_ s: NavScratch, steps: Int) -> Progress {
    if s.start == s.goal { return .found }
    let round = s.round, end = UInt32(links.count), none = UInt32.max, stop = steps == .max ? Int.max : s.steps + steps
    var found = false
    while let e = s.pop() {
      if e.node == end { found = true; break }
      let i = Int(e.node)
      // Each passage is left once. A shorter way to it that turns up later is not worth going through everything again.
      if s.done[i] == round { continue }
      s.done[i] = round
      let c = s.cost[i], h = estimate(s, i)
      if h < s.nearest { s.nearest = h; s.best = e.node }
      s.steps += 1
      if s.steps > s.options.effort { break }
      let p = s.parent[i], back = p == none ? s.start : Int(links[Int(p)].to)
      expand(s, Int(links[i].to), at: landing(i), cost: c, by: e.node, notBack: back)
      if s.steps >= stop { return .running }
    }
    if !found, s.direct, s.steps <= s.options.effort {
      restart(s, direct: false)
      return steps == .max ? advance(s, steps: steps) : .running
    }
    var n = found ? s.parent[Int(end)] : s.best
    while n != none { s.chain.append(n); n = s.parent[Int(n)] }
    s.chain.reverse()
    return found ? .found : .failed
  }
}

@inline(__always) func simd_reduce_max(_ v: SIMD8<Float>) -> Float { v.max() }

/// One leg of a route: go to `position` by `move`.
public struct NavStep: Sendable, Equatable {
  public var position: SIMD3<Float>
  public var move: NavMove = .walk
  /// Index into CampusWorld.doors when `move` is `door`, otherwise -1.
  public var door: Int32 = -1
  /// There is only room to crouch on the way.
  public var crouch = false
  public init(_ p: SIMD3<Float>, move: NavMove = .walk, door: Int32 = -1, crouch: Bool = false) { position = p; self.move = move; self.door = door; self.crouch = crouch }
}

public struct NavPath: Sendable {
  public var steps: [NavStep] = []
  public var length: Float = 0
  /// False when the way ends at the place nearest to the goal that could be found.
  public var complete = true
}

extension NavMesh {
  /// Turns a chain of passages into corners to walk to, with the shortest way through every stretch between two doors or jumps.
  func corners(from a: SIMD3<Float>, _ start: Int, to b: SIMD3<Float>, chain: [UInt32], into path: inout NavPath) {
    path.steps.removeAll(keepingCapacity: true)
    var origin = a, polygon = start, first = start
    var portals: [(right: SIMD3<Float>, left: SIMD3<Float>)] = []
    portals.reserveCapacity(chain.count)
    var crouch = false

    func finish(_ target: SIMD3<Float>, _ last: Int) {
      let begin = path.steps.count
      pull(origin, target, portals, crouch, &path.steps)
      straighten(origin, first, begin, last, &path.steps)
      portals.removeAll(keepingCapacity: true)
      crouch = false
    }
    for c in chain {
      let i = Int(c), k = links[i], q = polygons[polygon], next = Int(k.to)
      if polygons[next].flags & NavPolygon.crouch != 0 { crouch = true }
      if k.isJump {
        let j = jumps[k.jump]
        finish(j.from.simd, polygon)
        path.steps.append(NavStep(j.to.simd, move: k.move))
        origin = j.to.simd
        first = next
      } else if polygons[next].door >= 0, q.door < 0 {
        // Straight through the middle of the opening.
        finish(middle[i].simd, polygon)
        origin = middle[i].simd
        first = next
      } else if q.door >= 0, polygons[next].door != q.door {
        let m = middle[i].simd
        path.steps.append(NavStep(m, move: .door, door: q.door, crouch: q.flags & NavPolygon.crouch != 0))
        portals.removeAll(keepingCapacity: true)
        origin = m
        first = next
      } else {
        let (r, l) = portal(q, k), w = simd_distance(r, l), inset = min(0.1, w * 0.2) / max(w, 1e-4)
        portals.append((r + (l - r) * inset, l + (r - l) * inset))
      }
      polygon = next
    }
    finish(b, polygon)
    var p = a, sum: Float = 0
    for s in path.steps { sum += simd_distance(p, s.position); p = s.position }
    path.length = sum
  }

  /// The string pulled tight through the passages. Adds the corners and the end.
  private func pull(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ portals: [(right: SIMD3<Float>, left: SIMD3<Float>)], _ crouch: Bool, _ out: inout [NavStep]) {
    @inline(__always) func turn(_ p: SIMD3<Float>, _ q: SIMD3<Float>, _ r: SIMD3<Float>) -> Float { (q.x - p.x) * (r.z - p.z) - (r.x - p.x) * (q.z - p.z) }
    @inline(__always) func same(_ p: SIMD3<Float>, _ q: SIMD3<Float>) -> Bool { abs(p.x - q.x) < 1e-3 && abs(p.z - q.z) < 1e-3 }
    var apex = a, left = a, right = a, li = 0, ri = 0, i = 0
    let n = portals.count
    while i <= n {
      let (r, l) = i < n ? portals[i] : (b, b)
      // Seen from the apex, "right" turns clockwise, which is negative here.
      if turn(apex, right, r) >= 0 {
        if same(apex, right) || turn(apex, left, r) < 0 { right = r; ri = i } else {
          out.append(NavStep(left, crouch: crouch))
          apex = left; right = apex; i = li + 1; ri = li
          left = apex
          continue
        }
      }
      if turn(apex, left, l) <= 0 {
        if same(apex, left) || turn(apex, right, l) > 0 { left = l; li = i } else {
          out.append(NavStep(right, crouch: crouch))
          apex = right; left = apex; i = ri + 1; li = ri
          right = apex
          continue
        }
      }
      i += 1
    }
    if let last = out.last, same(last.position, b), abs(last.position.y - b.y) < 0.5, last.move == .walk { out[out.count - 1].position = b } else { out.append(NavStep(b, crouch: crouch)) }
  }

  /// Leaves out corners that can be passed by in a straight line, which happens where polygons are large.
  private func straighten(_ a: SIMD3<Float>, _ start: Int, _ begin: Int, _ last: Int, _ steps: inout [NavStep]) {
    guard steps.count - begin > 1 else { return }
    var kept: [NavStep] = [], from = a, polygon = start, i = begin
    while i < steps.count {
      var j = min(i + 5, steps.count - 1), far = (t: Float(0), polygon: polygon)
      while j > i {
        far = walk(from, polygon, steps[j].position)
        if far.t >= 1 { break }
        j -= 1
      }
      if j == i { far = walk(from, polygon, steps[i].position) }
      kept.append(steps[j])
      from = steps[j].position
      if far.t >= 1 { polygon = far.polygon } else if let l = locate(from, reach: 0.5, above: 0.8, below: 0.8) { polygon = l.polygon } else { kept += steps[(j + 1)...]; break }
      i = j + 1
    }
    steps.replaceSubrange(begin..., with: kept)
  }
}
