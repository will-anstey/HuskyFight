import Foundation
import HFCore
import simd

/// Makes the walkable mesh of a world from its collision and its list of doors. Runs offline, or at load for small worlds.
public enum NavBaker {
  public struct Report: Sendable {
    public var tiles = 0, reused = 0, polygons = 0, links = 0, jumps = 0, parts = 0
    /// Regions that could not be turned into polygons.
    public var failures = 0
    /// Square metres that somebody can walk to from most of the campus, and all together.
    public var mainArea: Float = 0, area: Float = 0
    public var seconds: [(String, Double)] = []
  }

  // MARK: Fingerprints

  @inline(__always) private static func mix(_ h: UInt64, _ v: UInt64) -> UInt64 {
    var x = (h ^ v) &* 0x9E37_79B9_7F4A_7C15
    x ^= x >> 29
    return x &* 0xBF58_476D_1CE4_E5B9 ^ (x >> 32)
  }

  /// A number per tile for everything solid in it or near it, whatever order it is stored in, and one for the whole world.
  static func fingerprints(_ world: CollisionWorld, features: NavFeatures, settings: NavSettings) -> (tiles: [SIMD2<Int32>: UInt64], world: UInt64) {
    let size = settings.tileSize, margin: Float = 1.2, b = world.playBounds
    let t0 = SIMD2(Int32((b.min.x / size).rounded(.down)), Int32((b.min.z / size).rounded(.down))), t1 = SIMD2(Int32((b.max.x / size).rounded(.up)) - 1, Int32((b.max.z / size).rounded(.up)) - 1)
    let columns = Int(t1.x - t0.x) + 1, rows = Int(t1.y - t0.y) + 1
    var sums = [UInt64](repeating: 0, count: columns * rows), total: UInt64 = 0
    func add(_ h: UInt64, _ lo: SIMD3<Float>, _ hi: SIMD3<Float>) {
      total &+= h
      let x0 = max(Int(((lo.x - margin) / size).rounded(.down)) - Int(t0.x), 0), x1 = min(Int(((hi.x + margin) / size).rounded(.down)) - Int(t0.x), columns - 1)
      let z0 = max(Int(((lo.z - margin) / size).rounded(.down)) - Int(t0.y), 0), z1 = min(Int(((hi.z + margin) / size).rounded(.down)) - Int(t0.y), rows - 1)
      guard x0 <= x1, z0 <= z1 else { return }
      for z in z0...z1 { for x in x0...x1 { sums[z * columns + x] &+= h } }
    }
    func hash(_ v: [Float], _ tag: UInt32) -> UInt64 { v.reduce(UInt64(tag) &+ 77) { mix($0, UInt64($1.bitPattern)) } }
    for i in 0..<world.boxPacketCount {
      let p = world.boxes[i]
      for k in 0..<4 where p.bits[k] != 0 {
        let c = SIMD3(p.cx[k], p.cy[k], p.cz[k]), h = SIMD3(p.hx[k], p.hy[k], p.hz[k])
        let e = SIMD3(abs(p.cs[k]) * h.x + abs(p.sn[k]) * h.z, h.y, abs(p.sn[k]) * h.x + abs(p.cs[k]) * h.z)
        add(hash([c.x, c.y, c.z, h.x, h.y, h.z, p.cs[k], p.sn[k]], p.bits[k]), c - e, c + e)
      }
    }
    for i in 0..<world.trianglePacketCount {
      let p = world.triangles[i]
      for k in 0..<4 where p.bits[k] & SurfaceMask.all.rawValue != 0 {
        let a = p.corner(k), b = a + p.edgeU(k), c = a + p.edgeV(k)
        // Corners may come in any order.
        add(hash([a.x, a.y, a.z], p.bits[k]) &+ hash([b.x, b.y, b.z], p.bits[k]) &+ hash([c.x, c.y, c.z], p.bits[k]), simd_min(a, simd_min(b, c)), simd_max(a, simd_max(b, c)))
      }
    }
    for d in world.doors { add(hash([d.position.x, d.position.y, d.position.z, d.yaw, d.width], 99), d.position - 1, d.position + 1) }
    for e in features.shafts { add(hash([e.center.x, e.center.y, e.across.x, e.across.y, e.half.x, e.half.y, e.y0, e.y1], 98), SIMD3(e.center.x - 2, 0, e.center.y - 2), SIMD3(e.center.x + 2, 0, e.center.y + 2)) }
    for t in features.tracks { add(hash([t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z], 97), simd_min(t.a, t.b) - NavFeatures.Track.reach, simd_max(t.a, t.b) + NavFeatures.Track.reach) }
    var tiles: [SIMD2<Int32>: UInt64] = [:]
    let base = hash([settings.cell, settings.radius, settings.height, settings.crouchHeight, settings.step, settings.tolerance, Float(settings.cellsPerTile), b.min.x, b.min.z, b.max.x, b.max.z], UInt32(NavSettings.version))
    for z in 0..<rows { for x in 0..<columns where sums[z * columns + x] != 0 { tiles[SIMD2(t0.x + Int32(x), t0.y + Int32(z))] = mix(base, sums[z * columns + x]) } }
    return (tiles, mix(mix(base, total), NavSettings.jumps))
  }

  // MARK: Baking

  /// cache is a file with the finished tiles of earlier bakes. Tiles in which nothing changed are taken from it.
  static func bake(_ world: CampusWorld, settings: NavSettings = NavSettings(), cache: URL? = nil, report: inout Report, log: (String) -> Void = { _ in }) -> NavMesh {
    let clock = ContinuousClock()
    var mark = clock.now
    func lap(_ name: String, _ r: inout Report) {
      let d = clock.now - mark
      mark = clock.now
      let s = Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
      r.seconds.append((name, s))
      log(String(format: "%@ %.2f s", name, s))
    }
    let c = world.collision, features = NavFeatures(world: world)
    let prints = fingerprints(c, features: features, settings: settings)
    let tiles = prints.tiles.sorted { ($0.key.y, $0.key.x) < ($1.key.y, $1.key.x) }
    report.tiles = tiles.count

    // Doors by tile, with those just beyond its rim.
    var doors: [SIMD2<Int32>: [Int]] = [:]
    for (i, d) in c.doors.enumerated() {
      let r = d.width / 2 + 0.6
      let x0 = Int32(((d.position.x - r) / settings.tileSize).rounded(.down)), x1 = Int32(((d.position.x + r) / settings.tileSize).rounded(.down))
      let z0 = Int32(((d.position.z - r) / settings.tileSize).rounded(.down)), z1 = Int32(((d.position.z + r) / settings.tileSize).rounded(.down))
      for z in z0...z1 { for x in x0...x1 { doors[SIMD2(x, z), default: []].append(i) } }
    }

    let old = cache.flatMap { NavTileCache(url: $0) }
    let slots = UnsafeMutableBufferPointer<NavTileMesh?>.allocate(capacity: tiles.count)
    slots.initialize(repeating: nil)
    defer { slots.deinitialize(); slots.deallocate() }
    nonisolated(unsafe) let out = slots
    var todo: [Int] = []
    for (i, t) in tiles.enumerated() { if let m = old?.tiles[t.value] { out[i] = m; report.reused += 1 } else { todo.append(i) } }
    lap("fingerprints", &report)
    let work = todo, doorTable = doors
    DispatchQueue.concurrentPerform(iterations: work.count) { n in
      let i = work[n], key = tiles[i].key
      autoreleasepool {
        let s = NavSamples(world: c, settings: settings, tile: key, doors: doorTable[key] ?? [], features: features, bounds: c.playBounds)
        out[i] = NavTileMesh(samples: s, settings: settings)
      }
    }
    lap("tiles (\(work.count) of \(tiles.count))", &report)
    let meshes = slots.map { $0! }
    if let cache, !todo.isEmpty { NavTileCache.write(tiles.indices.map { (tiles[$0].value, meshes[$0]) }, to: cache) }
    report.failures = meshes.reduce(0) { $0 + $1.failures }

    var a = Assembly(settings: settings, tiles: tiles.map(\.key), meshes: meshes)
    a.joinTiles()
    a.prune()
    lap("joining", &report)
    a.addJumps(world: c)
    lap("jumps", &report)
    let mesh = a.finish(world: world, fingerprint: prints.world, report: &report)
    // Tiles from the cache know doors by the numbers of an older world.
    mesh.matchDoors(world)
    lap("parts and landmarks", &report)
    return mesh
  }

  /// Same, with the result in Assets/world/nav.hfa.
  @discardableResult
  public static func bake(_ world: CampusWorld, to url: URL, cache: URL?, log: (String) -> Void = { _ in }) throws -> Report {
    var r = Report()
    let m = bake(world, cache: cache, report: &r, log: log)
    try m.write(to: url)
    return r
  }
}

/// Puts the tiles together.
private struct Assembly {
  let settings: NavSettings
  let tiles: [SIMD2<Int32>]
  private(set) var meshes: [NavTileMesh]
  /// Number of the first polygon of every tile.
  var base: [Int32] = []
  var links: [[NavLink]]
  var jumps: [NavJump] = []
  var walls: [[Int32]] = []
  let half: Float

  init(settings: NavSettings, tiles: [SIMD2<Int32>], meshes: [NavTileMesh]) {
    self.settings = settings; self.tiles = tiles; self.meshes = meshes
    half = settings.cell / 2
    var n: Int32 = 0
    for m in meshes { base.append(n); n += Int32(m.polygons.count) }
    links = [[NavLink]](repeating: [], count: Int(n))
  }

  func world(_ tile: Int, _ v: NavTileMesh.Vertex) -> SIMD3<Float> {
    SIMD3(Float(tiles[tile].x) * settings.tileSize + Float(v.x) * half, v.y, Float(tiles[tile].y) * settings.tileSize + Float(v.z) * half)
  }

  /// Long passages are cut into pieces, because a search measures its way through their middles.
  private mutating func add(_ from: Int, _ edge: Int, _ to: Int, _ t0: Float, _ t1: Float, length: Float) {
    let n = max(1, Int(((t1 - t0) * length / 6).rounded(.up)))
    for k in 0..<n { links[from].append(NavLink(to: UInt32(to), edge: edge, t0: lerp(t0, t1, Float(k) / Float(n)), t1: lerp(t0, t1, Float(k + 1) / Float(n)))) }
  }

  mutating func joinTiles() {
    struct Seam { var polygon, edge: Int32; var lo, hi: Int32; var from, to: Int32; var y0, y1: Float }
    let index = Dictionary(uniqueKeysWithValues: tiles.enumerated().map { ($1, $0) })
    var seams = [[Seam]](repeating: [], count: tiles.count * 4)
    for (t, m) in meshes.enumerated() {
      for l in m.links {
        let p = m.polygons[Int(l.from)], a = p.vertices[Int(l.edge)], b = p.vertices[(Int(l.edge) + 1) % p.vertices.count]
        let length = simd_length(SIMD2(Float(b.x - a.x), Float(b.z - a.z))) * half
        add(Int(base[t] + l.from), Int(l.edge), Int(base[t] + l.to), l.t0, l.t1, length: length)
      }
      for (k, p) in m.polygons.enumerated() {
        for i in p.edges.indices where p.edges[i] <= NavTileMesh.border && p.edges[i] > NavTileMesh.joined {
          let s = Int(NavTileMesh.border - p.edges[i]), a = p.vertices[i], b = p.vertices[(i + 1) % p.vertices.count]
          let u = s % 2 == 0 ? a.x : a.z, v = s % 2 == 0 ? b.x : b.z
          seams[t * 4 + s].append(Seam(polygon: Int32(k), edge: Int32(i), lo: min(u, v), hi: max(u, v), from: u, to: v, y0: a.y, y1: b.y))
        }
      }
    }
    for i in seams.indices { seams[i].sort { ($0.lo, $0.polygon) < ($1.lo, $1.polygon) } }
    let steps = NavSamples.steps
    for (t, key) in tiles.enumerated() {
      for s in 0..<4 {
        guard let o = index[SIMD2(key.x + Int32(steps[s].dx), key.y + Int32(steps[s].dz))] else { continue }
        let other = seams[o * 4 + (s + 2) % 4]
        for e in seams[t * 4 + s] {
          for f in other {
            if f.lo >= e.hi { break }
            let lo = max(e.lo, f.lo), hi = min(e.hi, f.hi)
            guard hi > lo else { continue }
            func height(_ x: Seam, _ at: Float) -> Float { lerp(x.y0, x.y1, (at - Float(x.from)) / Float(x.to - x.from)) }
            let middle = Float(lo + hi) / 2
            guard abs(height(e, middle) - height(f, middle)) < settings.step + 0.15 else { continue }
            let a = (Float(lo) - Float(e.from)) / Float(e.to - e.from), b = (Float(hi) - Float(e.from)) / Float(e.to - e.from)
            add(Int(base[t] + e.polygon), Int(e.edge), Int(base[o] + f.polygon), min(a, b), max(a, b), length: Float(e.hi - e.lo) * half)
          }
        }
      }
    }
  }

  /// Smallest piece of ground worth having, in square metres. Table tops, shelves, sills and the space between two cupboards are smaller.
  static let smallest: Float = 3

  /// Leaves out pieces of ground that are too small to be of use.
  mutating func prune() {
    let n = links.count
    var root = (0..<Int32(n)).map { $0 }
    func find(_ x: Int32) -> Int32 { var i = x; while root[Int(i)] != i { root[Int(i)] = root[Int(root[Int(i)])]; i = root[Int(i)] }; return i }
    for k in 0..<n { for l in links[k] { let a = find(Int32(k)), b = find(Int32(l.to)); if a != b { root[Int(max(a, b))] = min(a, b) } } }
    var area = [Float](repeating: 0, count: n), k = 0
    for m in meshes {
      for p in m.polygons {
        var twice = 0
        for i in p.vertices.indices { let a = p.vertices[i], b = p.vertices[(i + 1) % p.vertices.count]; twice += Int(a.x) * Int(b.z) - Int(b.x) * Int(a.z) }
        // Doorways are needed however small they are.
        area[Int(find(Int32(k)))] += Float(twice) / 2 * half * half + (p.door >= 0 ? Self.smallest : 0)
        k += 1
      }
    }
    var number = [Int32](repeating: -1, count: n), next: Int32 = 0
    for k in 0..<n where area[Int(find(Int32(k)))] >= Self.smallest { number[k] = next; next += 1 }
    links = (0..<n).filter { number[$0] >= 0 }.map { k in links[k].map { var l = $0; l.to = UInt32(number[Int(l.to)]); return l } }
    k = 0
    next = 0
    for t in meshes.indices {
      base[t] = next
      let first = k
      k += meshes[t].polygons.count
      meshes[t].links = []
      meshes[t].polygons = meshes[t].polygons.enumerated().filter { number[first + $0.offset] >= 0 }.map(\.element)
      next += Int32(meshes[t].polygons.count)
    }
  }

  // MARK: Jumps

  /// Deepest fall that does not hurt.
  static let drop: Float = 4.2
  static let climb: Float = 1.3

  /// Looks beyond every wall and ledge for ground that can be reached by falling, climbing or jumping over something.
  mutating func addJumps(world: CollisionWorld) {
    // A mesh without jumps, to find the ground beyond.
    let mesh = flatten(meta: NavMeta())
    let count = meshes.count, slots = UnsafeMutableBufferPointer<[Candidate]>.allocate(capacity: count)
    slots.initialize(repeating: [])
    defer { slots.deinitialize(); slots.deallocate() }
    nonisolated(unsafe) let out = slots
    let me = self
    DispatchQueue.concurrentPerform(iterations: count) { t in out[t] = me.candidates(t, world, mesh) }
    for t in 0..<count {
      for c in slots[t] {
        links[c.from].append(NavLink(to: UInt32(c.to), jump: jumps.count, move: c.move))
        jumps.append(NavJump(from: NavPoint(c.a), to: NavPoint(c.b)))
      }
    }
  }

  struct Candidate { var from, to: Int; var a, b: SIMD3<Float>; var move: NavMove }

  func candidates(_ t: Int, _ world: CollisionWorld, _ mesh: NavMesh) -> [Candidate] {
    let mask = SurfaceMask.withoutDoors, step = settings.step, up = SIMD3<Float>(0, 1, 0)
    var found: [Candidate] = []
    func keep(_ c: Candidate) {
      // Somebody who walks gets there in a moment anyway.
      if c.from == c.to || mesh.polygons[c.from].door >= 0 || mesh.polygons[c.to].door >= 0 { return }
      let q = mesh.polygons[c.from]
      for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) where Int(mesh.links[i].to) == c.to { return }
      if found.contains(where: { $0.from == c.from && $0.move == c.move && (c.move == .glide ? simd_distance($0.a, c.a) < 7 : $0.to == c.to && simd_distance($0.a, c.a) < 2.5) }) { return }
      found.append(c)
    }
    /// The ground under a place that somebody falls to from height y.
    func fall(from p: SIMD3<Float>, _ y: Float, _ own: Int) -> (Int, SIMD3<Float>, Float)? {
      guard let h = world.raycast(from: SIMD3(p.x, y + step, p.z), direction: -up, maxDistance: step + Self.drop, mask: mask), h.normal.y > CollisionWorld.walkableCosine else { return nil }
      let drop = y - h.position.y
      guard world.sweepCapsule(feet: SIMD3(p.x, y + step, p.z), height: 1.35, radius: 0.3, by: SIMD3(0, -(drop + step - 0.12), 0), mask: mask) == nil,
            let l = mesh.locate(h.position, reach: 0.45, above: 0.3, below: 0.3) else { return nil }
      return (l.polygon, l.point, drop)
    }
    /// The ground in front of a building, seen from the edge of its roof. There has to be room for the glider.
    func glide(from p: SIMD3<Float>, _ n: SIMD3<Float>, _ y: Float) -> (Int, SIMD3<Float>)? {
      guard world.raycast(from: p + up * 0.4, direction: up, maxDistance: 90, mask: mask) == nil else { return nil }
      var gone: Float = 0
      for ahead in [Float(2.5), 5, 8.5] {
        guard world.sweepCapsule(feet: p + n * gone + up * 0.4, height: 1.6, radius: 0.35, by: n * (ahead - gone), mask: mask) == nil else { return nil }
        gone = ahead
        let q = p + n * ahead
        guard let h = world.raycast(from: q + up * 0.4, direction: -up, maxDistance: 120, mask: mask), h.normal.y > CollisionWorld.walkableCosine, y - h.position.y > Self.drop,
              let l = mesh.locate(h.position, reach: 1, above: 0.4, below: 0.4) else { continue }
        return (l.polygon, l.point)
      }
      return nil
    }
    for (k, p) in meshes[t].polygons.enumerated() where p.door < 0 && p.flags & NavSamples.crouchFlag == 0 {
      let own = Int(base[t]) + k
      for i in p.edges.indices where p.edges[i] == NavTileMesh.wall {
        let a = self.world(t, p.vertices[i]), b = self.world(t, p.vertices[(i + 1) % p.vertices.count]), d = b - a
        let l = simd_length(SIMD2(d.x, d.z))
        guard l > 0.3 else { continue }
        // The region lies to the left of its edges, so this points away from it.
        let n = SIMD3(d.z, 0, -d.x) / l, pieces = max(1, Int((l / 1.2).rounded()))
        for s in 0..<pieces {
          let along: Float = (Float(s) + 0.5) / Float(pieces), e = a + d * along
          let feet = e - n * Float(0.1)
          // Off a ledge, or over a rim that is no higher than a step.
          let q = feet + n * 0.75
          if world.sweepCapsule(feet: feet + up * (step + 0.03), height: 1.32, radius: 0.3, by: n * 0.75, mask: mask) == nil {
            if let (to, at, drop) = fall(from: q, e.y, own) { if drop > 0.55 { keep(Candidate(from: own, to: to, a: feet, b: at, move: .drop)) } } else if let (to, at) = glide(from: feet + up * step, n, e.y) {
              keep(Candidate(from: own, to: to, a: feet, b: at, move: .glide))
            }
            continue
          }
          guard let ledge = world.ledge(feet: feet, direction: n, height: 1.8, radius: 0.32, minRise: step + 0.03, maxRise: Self.climb), !ledge.low else { continue }
          if let top = mesh.locate(ledge.feet, reach: 0.35, above: 0.25, below: 0.25) {
            keep(Candidate(from: own, to: top.polygon, a: feet, b: top.point, move: .climb))
          } else {
            // Only a wall or a railing: what is on the other side?
            var ground = false
            for ahead in [Float(0.55), 0.85] {
              let over = ledge.feet + n * ahead
              guard world.sweepCapsule(feet: ledge.feet + up * 0.08, height: 1.65, radius: 0.3, by: n * ahead, mask: mask) == nil else { break }
              if let (to, at, _) = fall(from: over, ledge.feet.y, own) {
                if abs(at.y - e.y) < Self.drop { keep(Candidate(from: own, to: to, a: feet, b: at, move: .vault)) }
                ground = true
                break
              }
            }
            if !ground, let (to, at) = glide(from: ledge.feet, n, e.y) { keep(Candidate(from: own, to: to, a: feet, b: at, move: .glide)) }
          }
        }
      }
    }
    return found
  }

  // MARK: The whole

  /// Lays everything out in flat arrays. Parts and landmarks are still missing.
  private func layout(_ meta: NavMeta) -> (NavMeta, [NavPolygon], [NavPoint], [NavLink], [UInt32], [UInt32]) {
    var polygons: [NavPolygon] = [], vertices: [NavPoint] = [], flat: [NavLink] = []
    polygons.reserveCapacity(links.count)
    flat.reserveCapacity(links.reduce(0) { $0 + $1.count })
    var lo = SIMD2<Float>(repeating: .infinity), hi = SIMD2<Float>(repeating: -.infinity)
    for (t, m) in meshes.enumerated() {
      for (k, p) in m.polygons.enumerated() {
        let v = p.vertices.map { world(t, $0) }, n = v.count
        // Centre of the area on the plan, and the plane that fits best.
        var twice: Float = 0, cx: Float = 0, cz: Float = 0, nx: Float = 0, ny: Float = 0, nz: Float = 0, y: Float = 0
        for i in 0..<n {
          let a = v[i] - v[0], b = v[(i + 1) % n] - v[0], w = a.x * b.z - b.x * a.z
          twice += w
          cx += (a.x + b.x) * w
          cz += (a.z + b.z) * w
          nx += (a.y - b.y) * (a.z + b.z)
          ny += (a.z - b.z) * (a.x + b.x)
          nz += (a.x - b.x) * (a.y + b.y)
          y += v[i].y
          lo = simd_min(lo, SIMD2(v[i].x, v[i].z)); hi = simd_max(hi, SIMD2(v[i].x, v[i].z))
        }
        let c = twice > 1e-6 ? SIMD2(v[0].x + cx / (3 * twice), v[0].z + cz / (3 * twice)) : v.reduce(SIMD2<Float>.zero) { $0 + SIMD2($1.x, $1.z) } / Float(n)
        var sx: Float = 0, sz: Float = 0
        if abs(ny) > 1e-6 { sx = min(max(-nx / ny, -1.2), 1.2); sz = min(max(-nz / ny, -1.2), 1.2) }
        // The plane goes through the average corner.
        let mean = v.reduce(SIMD3<Float>.zero) { $0 + $1 } / Float(n)
        let own = links[Int(base[t]) + k]
        polygons.append(NavPolygon(cx: c.x, cy: y / Float(n) + sx * (c.x - mean.x) + sz * (c.y - mean.z), cz: c.y, slopeX: sx, slopeZ: sz, firstVertex: UInt32(vertices.count), firstLink: UInt32(flat.count),
                                   vertexCount: UInt8(n), flags: p.flags & NavSamples.crouchFlag | (p.flags & NavSamples.trackFlag != 0 ? NavPolygon.track : 0), linkCount: UInt16(min(own.count, 65_535)), door: p.door, walk: 0, part: 0, area: max(twice / 2, 0)))
        vertices += v.map(NavPoint.init)
        flat += own
      }
    }
    // Buckets.
    var m = meta
    if polygons.isEmpty { lo = .zero; hi = .one }
    let width = Int((hi.x - lo.x) / NavGrid.size) + 1, height = Int((hi.y - lo.y) / NavGrid.size) + 1
    m.grid = NavGrid(x0: lo.x, z0: lo.y, width: width, height: height)
    m.settings = settings
    var count = [UInt32](repeating: 0, count: width * height + 1)
    func cells(_ q: NavPolygon, _ body: (Int) -> Void) {
      var a = SIMD2<Float>(repeating: .infinity), b = SIMD2<Float>(repeating: -.infinity)
      for i in Int(q.firstVertex)..<Int(q.firstVertex) + Int(q.vertexCount) { a = simd_min(a, SIMD2(vertices[i].x, vertices[i].z)); b = simd_max(b, SIMD2(vertices[i].x, vertices[i].z)) }
      for r in m.grid.row(a.y - 0.01)...m.grid.row(b.y + 0.01) { for c in m.grid.column(a.x - 0.01)...m.grid.column(b.x + 0.01) { body(r * width + c) } }
    }
    for q in polygons { cells(q) { count[$0 + 1] += 1 } }
    for i in 1..<count.count { count[i] += count[i - 1] }
    var fill = count, items = [UInt32](repeating: 0, count: Int(count.last!))
    for (k, q) in polygons.enumerated() { cells(q) { items[Int(fill[$0])] = UInt32(k); fill[$0] += 1 } }
    return (m, polygons, vertices, flat, count, items)
  }

  func flatten(meta: NavMeta) -> NavMesh {
    let (m, p, v, l, cs, ci) = layout(meta)
    return NavMesh(meta: m, polygons: p, vertices: v, links: l, jumps: jumps, cellStart: cs, cellItems: ci, bounds: [])
  }

  func finish(world: CampusWorld, fingerprint: UInt64, report: inout NavBaker.Report) -> NavMesh {
    var meta = NavMeta()
    meta.world = world.manifest.name
    meta.fingerprint = String(fingerprint, radix: 16)
    var (m, polygons, vertices, flat, cs, ci) = layout(meta)

    // Pieces joined by walking.
    var root = (0..<UInt32(polygons.count)).map { $0 }
    func find(_ x: UInt32) -> UInt32 { var i = x; while root[Int(i)] != i { root[Int(i)] = root[Int(root[Int(i)])]; i = root[Int(i)] }; return i }
    for (k, q) in polygons.enumerated() { for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) where !flat[i].isJump { let a = find(UInt32(k)), b = find(flat[i].to); if a != b { root[Int(max(a, b))] = min(a, b) } } }
    for k in polygons.indices { polygons[k].walk = find(UInt32(k)) }

    let part = strongParts(polygons, flat)
    var area = [Float](repeating: 0, count: Int((part.max() ?? 0)) + 1)
    for k in polygons.indices { polygons[k].part = part[k]; area[Int(part[k])] += polygons[k].area }
    m.main = UInt32(area.indices.max { area[$0] < area[$1] } ?? 0)
    m.parts = area.count
    report.parts = area.count
    report.area = polygons.reduce(0) { $0 + $1.area }
    report.mainArea = area[Int(m.main)]

    // What leads to the main part, and what can be reached from it.
    var reverse = [[UInt32]](repeating: [], count: polygons.count)
    for (k, q) in polygons.enumerated() { for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) { reverse[Int(flat[i].to)].append(UInt32(k)) } }
    func spread(_ flag: UInt8, _ next: (Int) -> [UInt32]) {
      var queue = polygons.indices.filter { polygons[$0].part == m.main }
      for k in queue { polygons[k].flags |= flag }
      while let k = queue.popLast() { for n in next(k) where polygons[Int(n)].flags & flag == 0 { polygons[Int(n)].flags |= flag; queue.append(Int(n)) } }
    }
    spread(NavPolygon.toMain) { reverse[$0] }
    spread(NavPolygon.fromMain) { k in let q = polygons[k]; return (Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount)).map { flat[$0].to } }

    let c = world.collision
    let flags = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: max(polygons.count, 1))
    flags.initialize(repeating: 0)
    defer { flags.deallocate() }
    nonisolated(unsafe) let out = flags
    let list = polygons
    DispatchQueue.concurrentPerform(iterations: (list.count + 255) / 256) { b in
      for k in b * 256..<min(list.count, b * 256 + 256) {
        let p = SIMD3(list[k].cx, list[k].height(list[k].cx, list[k].cz) + 0.3, list[k].cz)
        if c.isIndoors(p) { out[k] |= NavPolygon.indoor }
        if c.raycast(from: p, direction: SIMD3(0, 1, 0), maxDistance: max(80, c.bounds.max.y + 5 - p.y)) == nil { out[k] |= NavPolygon.open }
        if let g = c.ground(below: p, lift: 0.3) { out[k] |= g.surface == .water ? NavPolygon.water : g.surface == .ice ? NavPolygon.ice : 0 }
      }
    }
    for k in polygons.indices { polygons[k].flags |= flags[k] }

    let bounds = landmarks(polygons, vertices, flat, m.main, cs, ci, m)
    report.polygons = polygons.count
    report.links = flat.count
    report.jumps = jumps.count
    return NavMesh(meta: m, polygons: polygons, vertices: vertices, links: flat, jumps: jumps, cellStart: cs, cellItems: ci, bounds: bounds)
  }

  /// Tarjan's algorithm without recursion.
  private func strongParts(_ polygons: [NavPolygon], _ flat: [NavLink]) -> [UInt32] {
    let n = polygons.count
    var index = [Int32](repeating: -1, count: n), low = [Int32](repeating: 0, count: n), on = [Bool](repeating: false, count: n), part = [UInt32](repeating: 0, count: n)
    var stack: [Int32] = [], work: [(v: Int32, next: Int32)] = [], counter: Int32 = 0, parts: UInt32 = 0
    for s in 0..<n where index[s] < 0 {
      work.append((Int32(s), -1))
      while let (v, k) = work.last {
        let q = polygons[Int(v)]
        if k < 0 { index[Int(v)] = counter; low[Int(v)] = counter; counter += 1; stack.append(v); on[Int(v)] = true; work[work.count - 1].next = 0; continue }
        if k > 0 { let w = flat[Int(q.firstLink) + Int(k) - 1].to; low[Int(v)] = min(low[Int(v)], low[Int(w)]) }
        var i = Int(k), pushed = false
        while i < Int(q.linkCount) {
          let w = Int(flat[Int(q.firstLink) + i].to)
          i += 1
          if index[w] < 0 { work[work.count - 1].next = Int32(i); work.append((Int32(w), -1)); pushed = true; break }
          if on[w] { low[Int(v)] = min(low[Int(v)], index[w]) }
        }
        if pushed { continue }
        if low[Int(v)] == index[Int(v)] {
          while let w = stack.popLast() { on[Int(w)] = false; part[Int(w)] = parts; if w == v { break } }
          parts += 1
        }
        work.removeLast()
      }
    }
    return part
  }

  /// Distances from and to a few places far apart from each other. A search uses them to see how far away its goal is at least.
  private func landmarks(_ polygons: [NavPolygon], _ vertices: [NavPoint], _ flat: [NavLink], _ main: UInt32, _ cs: [UInt32], _ ci: [UInt32], _ m: NavMeta) -> [UInt16] {
    let n = flat.count, k = NavMesh.landmarks
    guard n > 0 else { return [] }
    let mesh = NavMesh(meta: m, polygons: polygons, vertices: vertices, links: flat, jumps: jumps, cellStart: cs, cellItems: ci, bounds: [UInt16](repeating: 0, count: n * 16))
    // For the way back: the polygon a link starts in, and the links that lead into each polygon.
    var source = [UInt32](repeating: 0, count: n)
    for (i, q) in polygons.enumerated() { for l in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) { source[l] = UInt32(i) } }
    var into = [[UInt32]](repeating: [], count: polygons.count)
    for l in 0..<n { into[Int(flat[l].to)].append(UInt32(l)) }
    let owner = source, entries = into

    /// Metres from link `start`, or to it.
    @Sendable func spread(from start: Int, back: Bool) -> [Float] {
      var d = [Float](repeating: .infinity, count: n), heap = NavScratch(links: 0)
      d[start] = 0
      heap.push(.init(f: 0, node: UInt32(start)))
      while let e = heap.pop() {
        let l = Int(e.node)
        guard e.f <= d[l] + 1e-3 else { continue }
        if back {
          // Before arriving at l somebody crossed its polygon from any link that leads there.
          let p = Int(owner[l]), q = mesh.polygons[p], at = mesh.middle[l].simd, toll = mesh.toll(l), f = mesh.pace(q)
          for i in entries[p] {
            let c = e.f + simd_distance(mesh.landing(Int(i)), at) * f + toll
            if c < d[Int(i)] { d[Int(i)] = c; heap.push(.init(f: c, node: i)) }
          }
        } else {
          let q = mesh.polygons[Int(flat[l].to)], at = mesh.landing(l), f = mesh.pace(q)
          for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) {
            let c = e.f + simd_distance(at, mesh.middle[i].simd) * f + mesh.toll(i)
            if c < d[i] { d[i] = c; heap.push(.init(f: c, node: UInt32(i))) }
          }
        }
      }
      _ = heap
      return d
    }

    // Each new landmark is the place farthest from those there are.
    let candidates = (0..<n).filter { polygons[Int(flat[$0].to)].part == main && polygons[Int(owner[$0])].part == main }
    guard let first = candidates.first else { return [UInt16](repeating: 0, count: n * 16) }
    var chosen: [Int] = [], from: [[Float]] = []
    var far = spread(from: first, back: false)
    for _ in 0..<k {
      let pick = candidates.max { far[$0] == far[$1] ? $0 < $1 : (far[$0].isFinite ? far[$0] : -1) < (far[$1].isFinite ? far[$1] : -1) }!
      let d = spread(from: pick, back: false)
      if chosen.isEmpty { far = d } else { for i in 0..<n { far[i] = min(far[i], d[i]) } }
      chosen.append(pick)
      from.append(d)
    }
    let slots = UnsafeMutableBufferPointer<[Float]>.allocate(capacity: k)
    slots.initialize(repeating: [])
    defer { slots.deinitialize(); slots.deallocate() }
    nonisolated(unsafe) let out = slots
    let picks = chosen
    DispatchQueue.concurrentPerform(iterations: k) { out[$0] = spread(from: picks[$0], back: true) }
    var bounds = [UInt16](repeating: 0, count: n * 16)
    for l in 0..<n {
      for j in 0..<k {
        // Unreachable counts as very far, so that it does not mislead a search.
        let a = from[j][l], b = slots[j][l]
        bounds[l * 16 + j] = a.isFinite ? UInt16(min((a / NavMesh.unit).rounded(.down), 65_535)) : 65_535
        bounds[l * 16 + 8 + j] = b.isFinite ? UInt16(min((b / NavMesh.unit).rounded(.up), 65_535)) : 65_535
      }
    }
    return bounds
  }
}
