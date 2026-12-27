import Foundation
import HFCore
import simd

/// The walkable ground of one tile as convex polygons, before the tiles are joined.
///
/// Coordinates are whole half cells from the tile's corner, so every test of which side a point lies on is exact.
struct NavTileMesh: Sendable {
  struct Vertex: Sendable { var x, z: Int32; var y: Float }

  struct Polygon: Sendable {
    /// Counter-clockwise when x points right and z points up.
    var vertices: [Vertex]
    /// What lies beyond the edge that starts at each vertex: `wall`, `border - side` or `joined`.
    var edges: [Int32]
    var flags: UInt8
    var door: Int32
  }

  /// Walking from one polygon into another through part of an edge, from t0 to t1 along it.
  struct Link: Sendable { var from, edge, to: Int32; var t0, t1: Float }

  static let wall: Int32 = -1
  /// Minus the side of the tile, 0 to 3 as in NavSamples.steps.
  static let border: Int32 = -2
  static let joined: Int32 = -10

  var polygons: [Polygon] = []
  var links: [Link] = []
  /// Regions that could not be turned into polygons. Always 0 unless something is wrong.
  var failures = 0

  init() {}

  init(samples: NavSamples, settings: NavSettings) {
    var b = NavTileBuilder(samples, settings)
    b.run()
    self = b.out
  }
}

private struct NavTileBuilder {
  struct Region { var first, count: Int; var door: Int32; var flags: UInt8 }
  struct Point { var x, z: Int32; var y: Float; var type: Int32; var fixed = false }
  typealias Loop = [Point]

  let s: NavSamples
  let settings: NavSettings
  let side: Int
  var out = NavTileMesh()

  private var column: [Int32]
  private var region: [Int32]
  private var members: [Int32] = []
  private var regions: [Region] = []
  /// Region of every polygon, counted from 1.
  private var homes: [Int32] = []

  init(_ samples: NavSamples, _ settings: NavSettings) {
    s = samples
    self.settings = settings
    side = samples.side
    column = [Int32](repeating: 0, count: samples.y.count)
    region = [Int32](repeating: 0, count: samples.y.count)
    for c in 0..<side * side { for a in Int(s.first[c])..<Int(s.first[c + 1]) { column[a] = Int32(c) } }
  }

  mutating func run() {
    guard !s.y.isEmpty else { return }
    partition()
    var traced = [UInt8](repeating: 0, count: s.y.count)
    for k in regions.indices {
      let loops = outlines(k, &traced)
      guard !loops.isEmpty else { continue }
      var done = false
      for t in [settings.tolerance, 0.4, 0.2, 0] where t <= settings.tolerance {
        let simple = loops.compactMap { simplify($0, Double(t) * 2) }
        guard simple.contains(where: { area($0) > 0 }), isValid(simple) else { continue }
        if let pieces = polygons(simple) { add(pieces, k); done = true; break }
      }
      // Specks that vanish when simplified are no loss.
      if !done, regions[k].count > 12 { out.failures += 1 }
    }
    linkRegions()
  }

  // MARK: Regions

  @inline(__always) private func isRim(_ c: Int32) -> Bool {
    let i = Int(c) % side, j = Int(c) / side
    return i == 0 || j == 0 || i == side - 1 || j == side - 1
  }

  /// A number for every place, chosen so that places with the same number hardly ever lie above each other. Levels follow the most
  /// common heights, which keeps storeys whole and cuts only the stairs between them.
  private func labels() -> [Int32] {
    let n = s.y.count
    var label = [Int32](repeating: -1, count: n)
    let lowest = s.y.min()!, bin: Float = 0.1
    let bins = Int((s.y.max()! - lowest) / bin) + 1
    var histogram = [Int32](repeating: 0, count: bins)
    for y in s.y { histogram[Int((y - lowest) / bin)] += 1 }
    var level: Int32 = 0
    while let most = histogram.max(), most >= 30 {
      let peak = histogram.firstIndex(of: most)!
      // The band ends where there is little. It is lower than a person, so it never holds two storeys.
      func valley(_ range: [Int]) -> Int {
        var best = range.last!, least = Int32.max
        for k in range where (0..<bins).contains(k) && histogram[k] <= least { least = histogram[k]; best = k }
        return best
      }
      let lo = max(0, valley(Array(stride(from: peak - 2, through: peak - 8, by: -1)))), hi = min(bins - 1, valley(Array(peak + 2...peak + 8)))
      let y0 = lowest + Float(lo) * bin, y1 = lowest + Float(hi + 1) * bin
      for a in 0..<n where label[a] < 0 && s.y[a] >= y0 && s.y[a] < y1 { label[a] = level }
      for k in lo...hi { histogram[k] = 0 }
      level += 1
    }
    for a in 0..<n {
      if label[a] < 0 { label[a] = level + Int32((s.y[a] - lowest) / 1.6) }
      let kind = Int32(s.flags[a] & NavSamples.crouchFlag) + Int32(s.flags[a] & NavSamples.trackFlag) / 2
      label[a] = label[a] * 4 + kind
      if s.door[a] >= 0 { label[a] = 1_000_000 + s.door[a] * 4 + kind }
    }
    return label
  }

  /// Splits the places into connected regions that never overlap on the plan.
  private mutating func partition() {
    var label = labels(), fresh: Int32 = 2_000_000
    var stamp = [Int32](repeating: 0, count: side * side)
    var pending = [Int32](), queue = [Int32]()
    for c in 0..<side * side where !isRim(Int32(c)) { for a in s.first[c]..<s.first[c + 1] { pending.append(a) } }
    pending.reverse()
    var next: Int32 = 0
    while let seed = pending.popLast() {
      guard region[Int(seed)] == 0 else { continue }
      next += 1
      let r = next
      queue.removeAll(keepingCapacity: true)
      queue.append(seed)
      region[Int(seed)] = r
      stamp[Int(column[Int(seed)])] = r
      var head = 0
      while head < queue.count {
        let p = Int(queue[head])
        head += 1
        for d in 0..<4 {
          let q = s.links[p][d]
          guard q >= 0, region[Int(q)] == 0, label[Int(q)] == label[p] else { continue }
          let c = column[Int(q)]
          if isRim(c) || stamp[Int(c)] == r { continue }
          region[Int(q)] = r
          stamp[Int(c)] = r
          queue.append(q)
        }
      }
      // Two neighbouring columns of one region with a ledge between them would leave a slit in the outline. Cut at that height instead.
      if let cut = ledge(queue, r) {
        for q in queue { region[Int(q)] = 0; label[Int(q)] = s.y[Int(q)] < cut ? fresh : fresh + 1 }
        fresh += 2
        pending += queue.reversed()
        continue
      }
      let a = Int(seed)
      regions.append(Region(first: members.count, count: queue.count, door: s.door[a], flags: s.flags[a] & (NavSamples.crouchFlag | NavSamples.trackFlag)))
      members += queue
    }
    // Numbers of regions that were cut again are not in use, so count anew.
    for (k, r) in regions.enumerated() { for m in r.first..<r.first + r.count { region[Int(members[m])] = Int32(k + 1) } }
  }

  private func ledge(_ places: [Int32], _ r: Int32) -> Float? {
    for p in places {
      let c = Int(column[Int(p)])
      for d in 1...2 where s.links[Int(p)][d] < 0 {
        let n = d == 1 ? c + 1 : c + side
        for q in Int(s.first[n])..<Int(s.first[n + 1]) where region[q] == r { return (s.y[Int(p)] + s.y[q]) / 2 }
      }
    }
    return nil
  }

  // MARK: Outlines

  /// What lies beyond one side of a place, or nil for more of the same region.
  @inline(__always) private func beyond(_ p: Int32, _ d: Int, _ r: Int32) -> Int32? {
    let q = s.links[Int(p)][d]
    if q < 0 { return NavTileMesh.wall }
    if isRim(column[Int(q)]) { return NavTileMesh.border - Int32(d) }
    let o = region[Int(q)]
    return o == r ? nil : o == 0 ? NavTileMesh.wall : o
  }

  /// The outer outline and those of the holes, with the region on the left. Outlines run through the middles of the cells' sides,
  /// and through a corner where it changes what lies beyond.
  private func outlines(_ k: Int, _ traced: inout [UInt8]) -> [Loop] {
    let r = Int32(k + 1), g = regions[k]
    var loops: [Loop] = []
    for m in g.first..<g.first + g.count {
      let start = members[m]
      for d in 0..<4 where traced[Int(start)] & (1 << d) == 0 {
        guard beyond(start, d, r) != nil else { continue }
        var steps: [(p: Int32, d: Int, type: Int32)] = []
        var p = start, e = d
        while steps.count <= g.count * 4 {
          traced[Int(p)] |= 1 << e
          steps.append((p, e, beyond(p, e, r) ?? NavTileMesh.wall))
          let n = s.links[Int(p)][(e + 1) & 3]
          if n >= 0, region[Int(n)] == r {
            let q = s.links[Int(n)][e]
            if q >= 0, region[Int(q)] == r { p = q; e = (e + 3) & 3 } else { p = n }
          } else { e = (e + 1) & 3 }
          if p == start, e == d { break }
        }
        var loop = Loop()
        loop.reserveCapacity(steps.count + 8)
        for (i, a) in steps.enumerated() {
          let c = column[Int(a.p)], x = (c % Int32(side) - 1) * 2, z = (c / Int32(side) - 1) * 2, y = s.y[Int(a.p)]
          let (mx, mz, cx, cz): (Int32, Int32, Int32, Int32) = switch a.d {
          case 0: (1, 0, 2, 0)
          case 1: (2, 1, 2, 2)
          case 2: (1, 2, 0, 2)
          default: (0, 1, 0, 0)
          }
          loop.append(Point(x: x + mx, z: z + mz, y: y, type: a.type))
          let b = steps[(i + 1) % steps.count]
          if b.type != a.type { loop.append(Point(x: x + cx, z: z + cz, y: (y + s.y[Int(b.p)]) / 2, type: b.type, fixed: true)) }
        }
        loops.append(loop)
      }
    }
    return loops
  }

  /// Leaves out points as long as the line stays within the tolerance. Both regions along a border get the same result.
  private func simplify(_ loop: Loop, _ tolerance: Double) -> Loop? {
    let n = loop.count
    func before(_ a: Point, _ b: Point) -> Bool { a.x != b.x ? a.x < b.x : a.z < b.z }
    var ends = loop.indices.filter { loop[$0].fixed }
    if ends.isEmpty {
      var lo = 0, hi = 0
      for i in 1..<n { if before(loop[i], loop[lo]) { lo = i }; if before(loop[hi], loop[i]) { hi = i } }
      ends = [min(lo, hi), max(lo, hi)]
    }
    var keep = [Bool](repeating: false, count: n)
    for (k, a) in ends.enumerated() {
      keep[a] = true
      let b = ends[(k + 1) % ends.count], count = (b - a + n) % n == 0 ? n : (b - a + n) % n
      guard count > 1 else { continue }
      // Always from the smaller end, so that the way back gives the same points.
      let back = before(loop[b], loop[a])
      func at(_ i: Int) -> Int { (a + (back ? count - i : i)) % n }
      var spans = [(0, count)]
      while let (u, v) = spans.popLast() {
        guard v - u > 1 else { continue }
        let p = loop[at(u)], q = loop[at(v)], dx = Double(q.x - p.x), dz = Double(q.z - p.z), l = dx * dx + dz * dz
        var worst = tolerance * tolerance, pick = -1
        for i in u + 1..<v {
          let x = Double(loop[at(i)].x - p.x), z = Double(loop[at(i)].z - p.z)
          let t = l > 0 ? min(max((x * dx + z * dz) / l, 0), 1) : 0
          let d = (x - dx * t) * (x - dx * t) + (z - dz * t) * (z - dz * t)
          if d > worst + 1e-9 { worst = d; pick = i }
        }
        if pick >= 0 { keep[at(pick)] = true; spans.append((u, pick)); spans.append((pick, v)) }
      }
    }
    let r = loop.indices.filter { keep[$0] }.map { loop[$0] }
    return r.count >= 3 && area(r) != 0 ? r : nil
  }

  private func area(_ l: Loop) -> Int {
    var a = 0
    for i in l.indices { let p = l[i], q = l[(i + 1) % l.count]; a += Int(p.x) * Int(q.z) - Int(q.x) * Int(p.z) }
    return a
  }

  /// No two sides may cross or touch, except where they meet in a corner.
  private func isValid(_ loops: [Loop]) -> Bool {
    var a: [Point] = [], b: [Point] = []
    for l in loops { for i in l.indices { a.append(l[i]); b.append(l[(i + 1) % l.count]) } }
    let order = a.indices.sorted { min(a[$0].x, b[$0].x) < min(a[$1].x, b[$1].x) }
    for (k, i) in order.enumerated() {
      let right = max(a[i].x, b[i].x), z0 = min(a[i].z, b[i].z), z1 = max(a[i].z, b[i].z)
      for j in order[(k + 1)...] {
        if min(a[j].x, b[j].x) > right { break }
        if min(a[j].z, b[j].z) > z1 || max(a[j].z, b[j].z) < z0 { continue }
        let meet = same(a[i], a[j]) || same(a[i], b[j]) || same(b[i], a[j]) || same(b[i], b[j])
        if meet ? crosses(a[i], b[i], a[j], b[j]) : touches(a[i], b[i], a[j], b[j]) { return false }
      }
    }
    return true
  }

  // MARK: Exact geometry

  /// Twice the area of a triangle, positive when it turns left.
  @inline(__always) private func turn(_ a: Point, _ b: Point, _ c: Point) -> Int {
    Int(b.x - a.x) * Int(c.z - a.z) - Int(c.x - a.x) * Int(b.z - a.z)
  }
  @inline(__always) private func same(_ a: Point, _ b: Point) -> Bool { a.x == b.x && a.z == b.z }

  /// The segments cross in a point inside both of them.
  @inline(__always) private func crosses(_ a: Point, _ b: Point, _ c: Point, _ d: Point) -> Bool {
    let s0 = turn(a, b, c), s1 = turn(a, b, d), s2 = turn(c, d, a), s3 = turn(c, d, b)
    return ((s0 > 0 && s1 < 0) || (s0 < 0 && s1 > 0)) && ((s2 > 0 && s3 < 0) || (s2 < 0 && s3 > 0))
  }
  @inline(__always) private func between(_ a: Point, _ b: Point, _ c: Point) -> Bool {
    guard turn(a, b, c) == 0 else { return false }
    return a.x != b.x ? (a.x <= c.x && c.x <= b.x) || (a.x >= c.x && c.x >= b.x) : (a.z <= c.z && c.z <= b.z) || (a.z >= c.z && c.z >= b.z)
  }
  private func touches(_ a: Point, _ b: Point, _ c: Point, _ d: Point) -> Bool {
    crosses(a, b, c, d) || between(a, b, c) || between(a, b, d) || between(c, d, a) || between(c, d, b)
  }

  /// Does the line from v[i] to b start out inside the outline?
  private func opens(_ v: Loop, _ i: Int, _ b: Point) -> Bool {
    let a = v[i], next = v[(i + 1) % v.count], last = v[(i + v.count - 1) % v.count]
    if turn(last, a, next) >= 0 { return turn(a, b, last) > 0 && turn(b, a, next) > 0 }
    return !(turn(a, b, next) >= 0 && turn(b, a, last) >= 0)
  }

  /// Does the line stay clear of all sides that do not start or end in one of its ends?
  private func clear(_ v: Loop, _ a: Point, _ b: Point) -> Bool {
    let lo = (min(a.x, b.x), min(a.z, b.z)), hi = (max(a.x, b.x), max(a.z, b.z))
    var p = v[v.count - 1]
    for q in v {
      defer { p = q }
      if max(p.x, q.x) < lo.0 || min(p.x, q.x) > hi.0 || max(p.z, q.z) < lo.1 || min(p.z, q.z) > hi.1 { continue }
      if same(p, a) || same(q, a) || same(p, b) || same(q, b) { continue }
      if touches(a, b, p, q) { return false }
    }
    return true
  }

  // MARK: Polygons

  /// Cuts an outline with holes into convex polygons. Returns nil if that fails, which can only happen to outlines that touch themselves.
  private func polygons(_ loops: [Loop]) -> [(ids: [Int32], types: [Int32], table: [Point])]? {
    var result: [(ids: [Int32], types: [Int32], table: [Point])] = []
    let outer = loops.filter { area($0) > 0 }
    var holes = loops.filter { area($0) < 0 }
    // One region has one outer outline. More of them come from places that touch in a corner only.
    for (k, o) in outer.enumerated() {
      let own = outer.count == 1 ? holes : holes.filter { contains(o, $0[0]) }
      if outer.count > 1, k < outer.count - 1 { holes.removeAll { contains(o, $0[0]) } }
      guard let v = join(o, own), let triangles = triangulate(v) else { return nil }
      result.append(merge(v, triangles))
    }
    return result
  }

  private func contains(_ l: Loop, _ p: Point) -> Bool {
    var inside = false
    for i in l.indices {
      let a = l[i], b = l[(i + 1) % l.count]
      if (a.z > p.z) != (b.z > p.z), Double(p.x) < Double(b.x - a.x) * Double(p.z - a.z) / Double(b.z - a.z) + Double(a.x) { inside.toggle() }
    }
    return inside
  }

  /// Connects every hole to the outline by a cut that is walked twice.
  private func join(_ outer: Loop, _ holes: [Loop]) -> Loop? {
    var v = outer
    var rest = holes.sorted { a, b in
      let p = a.min { ($0.x, $0.z) < ($1.x, $1.z) }!, q = b.min { ($0.x, $0.z) < ($1.x, $1.z) }!
      return (p.x, p.z) < (q.x, q.z)
    }
    while !rest.isEmpty {
      let h = rest.removeFirst()
      var pairs: [(d: Int, i: Int, j: Int)] = []
      pairs.reserveCapacity(v.count * h.count)
      for i in v.indices { for j in h.indices { let x = Int(v[i].x - h[j].x), z = Int(v[i].z - h[j].z); pairs.append((x * x + z * z, i, j)) } }
      pairs.sort { ($0.d, $0.i, $0.j) < ($1.d, $1.i, $1.j) }
      guard let cut = pairs.first(where: { c in
        !same(v[c.i], h[c.j]) && opens(v, c.i, h[c.j]) && opens(h, c.j, v[c.i]) && clear(v, v[c.i], h[c.j]) && clear(h, v[c.i], h[c.j]) && rest.allSatisfy { clear($0, v[c.i], h[c.j]) }
      }) else { return nil }
      var around = Loop()
      for k in 0...h.count { around.append(h[(cut.j + k) % h.count]) }
      around[h.count].type = NavTileMesh.joined
      var end = v[cut.i]
      end.type = v[cut.i].type
      v[cut.i].type = NavTileMesh.joined
      v.insert(contentsOf: around + [end], at: cut.i + 1)
    }
    return v
  }

  /// Cuts off ears, always the one with the shortest cut. Every triangle knows what lies beyond its three sides.
  private func triangulate(_ v: Loop) -> [(SIMD3<Int32>, SIMD3<Int32>)]? {
    var list = v, id = (0..<Int32(v.count)).map { $0 }
    var triangles: [(SIMD3<Int32>, SIMD3<Int32>)] = []
    triangles.reserveCapacity(v.count)
    // ear[i]: vertex i can be cut off.
    func isEar(_ i: Int, _ l: Loop) -> Bool {
      let n = l.count, a = (i + n - 1) % n, c = (i + 1) % n
      return turn(l[a], l[i], l[c]) > 0 && opens(l, a, l[c]) && opens(l, c, l[a]) && clear(l, l[a], l[c])
    }
    /// Good enough when nothing else is left: it turns left and no corner lies inside.
    func isRoughEar(_ i: Int, _ l: Loop) -> Bool {
      let n = l.count, a = l[(i + n - 1) % n], b = l[i], c = l[(i + 1) % n]
      guard turn(a, b, c) > 0 else { return false }
      return !l.contains { p in !same(p, a) && !same(p, b) && !same(p, c) && turn(a, b, p) >= 0 && turn(b, c, p) >= 0 && turn(c, a, p) >= 0 }
    }
    var ear = list.indices.map { isEar($0, list) }
    while list.count > 3 {
      let n = list.count
      var pick = -1, shortest = Int.max
      for i in 0..<n where ear[i] {
        let a = list[(i + n - 1) % n], c = list[(i + 1) % n], x = Int(a.x - c.x), z = Int(a.z - c.z), d = x * x + z * z
        if d < shortest { shortest = d; pick = i }
      }
      if pick < 0 {
        // A corner in the middle of a straight line adds nothing.
        if let flat = (0..<n).first(where: { turn(list[($0 + n - 1) % n], list[$0], list[($0 + 1) % n]) == 0 && list[$0].type == NavTileMesh.joined && list[($0 + n - 1) % n].type == NavTileMesh.joined }) {
          list.remove(at: flat); id.remove(at: flat); ear.remove(at: flat)
          for i in [(flat + list.count - 1) % list.count, flat % list.count] { ear[i] = isEar(i, list) }
          continue
        }
        guard let rough = (0..<n).first(where: { isRoughEar($0, list) }) else { return nil }
        pick = rough
      }
      let a = (pick + n - 1) % n, c = (pick + 1) % n
      triangles.append((SIMD3(id[a], id[pick], id[c]), SIMD3(list[a].type, list[pick].type, NavTileMesh.joined)))
      list[a].type = NavTileMesh.joined
      list.remove(at: pick); id.remove(at: pick); ear.remove(at: pick)
      let m = list.count, u = a > pick ? a - 1 : a
      ear[u] = isEar(u, list)
      ear[(u + 1) % m] = isEar((u + 1) % m, list)
    }
    if turn(list[0], list[1], list[2]) > 0 {
      triangles.append((SIMD3(id[0], id[1], id[2]), SIMD3(list[0].type, list[1].type, list[2].type)))
    } else if turn(list[0], list[1], list[2]) < 0 { return nil }
    return triangles
  }

  private struct Side: Hashable { var a, b: Int32 }

  /// Removes sides between triangles for as long as the result stays convex, longest first.
  private func merge(_ v: Loop, _ triangles: [(SIMD3<Int32>, SIMD3<Int32>)]) -> (ids: [Int32], types: [Int32], table: [Point]) {
    struct Piece { var ids: [Int32]; var types: [Int32] }
    var known: [SIMD2<Int32>: Int32] = [:], table: [Point] = []
    let point = v.map { p -> Int32 in
      let k = SIMD2(p.x, p.z)
      if let i = known[k] { return i }
      known[k] = Int32(table.count)
      table.append(p)
      return Int32(table.count - 1)
    }
    var pieces: [Piece] = triangles.map { t, e in Piece(ids: [point[Int(t.x)], point[Int(t.y)], point[Int(t.z)]], types: [e.x, e.y, e.z]) }
    var owner: [Side: Int] = [:], cuts: [(length: Int, side: Side)] = []
    for (k, p) in pieces.enumerated() {
      for i in 0..<3 where p.types[i] == NavTileMesh.joined {
        let e = Side(a: p.ids[i], b: p.ids[(i + 1) % 3])
        owner[e] = k
        if e.a < e.b { let x = Int(table[Int(e.a)].x - table[Int(e.b)].x), z = Int(table[Int(e.a)].z - table[Int(e.b)].z); cuts.append((x * x + z * z, e)) }
      }
    }
    cuts.sort { ($0.length, $1.side.a, $1.side.b) > ($1.length, $0.side.a, $0.side.b) }
    for c in cuts {
      guard let k = owner[c.side], let m = owner[Side(a: c.side.b, b: c.side.a)], k != m else { continue }
      let p = pieces[k], q = pieces[m], np = p.ids.count, nq = q.ids.count
      guard np + nq - 2 <= 14, let i = p.ids.indices.first(where: { p.ids[$0] == c.side.a && p.ids[($0 + 1) % np] == c.side.b }),
            let j = q.ids.indices.first(where: { q.ids[$0] == c.side.b && q.ids[($0 + 1) % nq] == c.side.a }) else { continue }
      if p.ids.contains(where: { $0 != c.side.a && $0 != c.side.b && q.ids.contains($0) }) { continue }
      func at(_ x: Int32) -> Point { table[Int(x)] }
      guard turn(at(p.ids[(i + np - 1) % np]), at(c.side.a), at(q.ids[(j + 2) % nq])) >= 0,
            turn(at(q.ids[(j + nq - 1) % nq]), at(c.side.b), at(p.ids[(i + 2) % np])) >= 0 else { continue }
      var ids: [Int32] = [], types: [Int32] = []
      for n in 1...np { let x = (i + n) % np; ids.append(p.ids[x]); types.append(p.types[x]) }
      types[np - 1] = q.types[(j + 1) % nq]
      for n in 2..<nq { let x = (j + n) % nq; ids.append(q.ids[x]); types.append(q.types[x]) }
      pieces[k] = Piece(ids: ids, types: types)
      pieces[m] = Piece(ids: [], types: [])
      for n in ids.indices where types[n] == NavTileMesh.joined { owner[Side(a: ids[n], b: ids[(n + 1) % ids.count])] = k }
    }
    var ids: [Int32] = [], types: [Int32] = []
    for p in pieces where !p.ids.isEmpty { ids.append(Int32(p.ids.count)); types.append(0); ids += p.ids; types += p.types }
    return (ids, types, table)
  }

  /// Adds the polygons of one region and links them to each other.
  private mutating func add(_ parts: [(ids: [Int32], types: [Int32], table: [Point])], _ index: Int) {
    let r = regions[index]
    for part in parts {
      let base = Int32(out.polygons.count)
      var owner: [Side: (Int32, Int32)] = [:], at = 0
      while at < part.ids.count {
        let n = Int(part.ids[at]), k = Int32(out.polygons.count)
        var p = NavTileMesh.Polygon(vertices: [], edges: [], flags: r.flags, door: r.door)
        for i in 0..<n {
          let id = part.ids[at + 1 + i], q = part.table[Int(id)], type = part.types[at + 1 + i]
          p.vertices.append(.init(x: q.x, z: q.z, y: q.y))
          p.edges.append(type)
          if type == NavTileMesh.joined { owner[Side(a: id, b: part.ids[at + 1 + (i + 1) % n])] = (k, Int32(i)) }
        }
        out.polygons.append(p)
        homes.append(Int32(index + 1))
        at += n + 1
      }
      at = 0
      var k = base
      while at < part.ids.count {
        let n = Int(part.ids[at])
        for i in 0..<n where part.types[at + 1 + i] == NavTileMesh.joined {
          let e = Side(a: part.ids[at + 1 + (i + 1) % n], b: part.ids[at + 1 + i])
          if let o = owner[e], o.0 != k { out.links.append(.init(from: k, edge: Int32(i), to: o.0, t0: 0, t1: 1)) }
        }
        at += n + 1
        k += 1
      }
    }
  }

  // MARK: Between regions

  private struct Border { var polygon, edge: Int32; var a, b: SIMD2<Int32>; var from, to: Int32; var linked = false }
  private struct BorderKey: Hashable { var a, b: SIMD2<Int32>; var from, to: Int32 }

  /// Borders between regions have the same corners on both sides, so they are found by those. The rare rest is matched by where it overlaps.
  private mutating func linkRegions() {
    var borders: [Border] = []
    for (k, p) in out.polygons.enumerated() {
      for i in p.edges.indices where p.edges[i] > 0 {
        let a = p.vertices[i], b = p.vertices[(i + 1) % p.vertices.count]
        borders.append(Border(polygon: Int32(k), edge: Int32(i), a: SIMD2(a.x, a.z), b: SIMD2(b.x, b.z), from: 0, to: p.edges[i]))
      }
    }
    guard !borders.isEmpty else { return }
    for i in borders.indices { borders[i].from = homes[Int(borders[i].polygon)] }
    var table: [BorderKey: Int] = [:]
    for (i, b) in borders.enumerated() { table[BorderKey(a: b.a, b: b.b, from: b.from, to: b.to)] = i }
    for i in borders.indices {
      let b = borders[i]
      guard let j = table[BorderKey(a: b.b, b: b.a, from: b.to, to: b.from)] else { continue }
      out.links.append(.init(from: b.polygon, edge: b.edge, to: borders[j].polygon, t0: 0, t1: 1))
      out.polygons[Int(b.polygon)].edges[Int(b.edge)] = NavTileMesh.joined
      borders[i].linked = true
    }
    let open = borders.indices.filter { !borders[$0].linked }
    for i in open {
      let e = borders[i], u = SIMD2<Float>(e.b &- e.a), l = simd_length(u)
      for j in open where borders[j].from == e.to && borders[j].to == e.from {
        let f = borders[j], p = SIMD2<Float>(f.a &- e.a), q = SIMD2<Float>(f.b &- e.a)
        let tp = simd_dot(p, u) / (l * l), tq = simd_dot(q, u) / (l * l)
        let t0 = max(0, min(tp, tq)), t1 = min(1, max(tp, tq))
        guard (t1 - t0) * l > 1 else { continue }
        func away(_ t: Float) -> Float {
          let k = abs(tq - tp) < 1e-6 ? 0 : (t - tp) / (tq - tp)
          return simd_length(p + (q - p) * k - u * t)
        }
        guard max(away(t0), away(t1)) < 3 else { continue }
        out.links.append(.init(from: e.polygon, edge: e.edge, to: f.polygon, t0: t0, t1: t1))
        out.polygons[Int(e.polygon)].edges[Int(e.edge)] = NavTileMesh.joined
        borders[i].linked = true
      }
    }
    for b in borders where !b.linked { out.polygons[Int(b.polygon)].edges[Int(b.edge)] = NavTileMesh.wall }
  }

}
