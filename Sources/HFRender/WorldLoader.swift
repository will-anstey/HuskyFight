import Foundation
import HFCore
import Metal
import Synchronization
import simd

/// One building or terrain tile, from a file or from code.
struct ChunkSource {
  struct Section { var role: ChunkSection.Role; var bounds: AABB; var drawDistance: Float; var lods: [LodSource] }
  struct Placement { var rows: Rows; var prefab: Int; var section: Int }
  var id: String
  var vertices: VertexSource
  var sections: [Section]
  var prefabs: [String]
  var placements: [Placement]
  var lights: [LightDef]
  /// How many panes of glass it has of its own. Those of its props come on top, see GlassPane.
  var panes: Int

  init(id: String, vertices: VertexSource, sections: [Section], prefabs: [String] = [], placements: [Placement] = [], lights: [LightDef] = [], panes: Int = 0) {
    (self.id, self.vertices, self.sections, self.prefabs, self.placements, self.lights, self.panes) = (id, vertices, sections, prefabs, placements, lights, panes)
  }

  init(_ f: HFAFile, id: String) throws {
    let meta = try f.meta(ChunkMeta.self)
    self.id = id
    vertices = try VertexSource(f, name: id)
    sections = meta.sections.map { s in
      Section(role: s.role, bounds: s.bounds, drawDistance: s.drawDistance ?? .infinity, lods: s.lods.map { LodSource(maxDistance: $0.maxDistance, submeshes: $0.submeshes) })
    }
    prefabs = meta.prefabs
    placements = []
    lights = []
    if f.has("inst_transform") {
      let t = try f.array("inst_transform", as: Float.self), p = try f.array("inst_prefab", as: UInt16.self), s = try f.array("inst_section", as: UInt16.self)
      let n = min(t.count / 12, p.count, s.count)
      placements = (0..<n).compactMap { i in
        guard Int(p[i]) < meta.prefabs.count else { return nil }
        let k = i * 12
        return Placement(rows: (SIMD4(t[k], t[k + 1], t[k + 2], t[k + 3]), SIMD4(t[k + 4], t[k + 5], t[k + 6], t[k + 7]), SIMD4(t[k + 8], t[k + 9], t[k + 10], t[k + 11])),
                         prefab: Int(p[i]), section: Int(s[i]))
      }
    }
    if f.has("light") { lights = Array(try f.array("light", as: LightDef.self)) }
    panes = f.has("panes") ? try f.array("panes", as: Float.self).count / 12 : 0
  }
}

/// Turns chunks into static instances, sections and lights.
struct WorldLoader {
  let scene: SceneStore

  /// - Parameters:
  ///   - meshes: files to have ready besides the world's own prefabs, by the names they are asked for later.
  ///   - chunk: called from several threads, once for each index.
  func load(count: Int, meshes extra: [(name: String, file: URL)] = [], chunk: @escaping @Sendable (Int) throws -> (source: ChunkSource, owner: AnyObject?), progress: @escaping @Sendable (Float, String) -> Void) throws {
    struct Loaded { var id: String; var meshes: [Int]; var sections: [ChunkSource.Section]; var prefabs: [String]; var placements: [ChunkSource.Placement]; var lights: [LightDef]; var panes: Int }
    let done = Atomic(0), results = Locked<[Int: Loaded]>([:])
    let builder = scene.builder, scene = scene
    let clock = ContinuousClock(), start = clock.now

    DispatchQueue.concurrentPerform(iterations: count) { i in
      autoreleasepool { do {
        let (c, owner) = try chunk(i)
        try withExtendedLifetime(owner) {
          scene.grass.add(c)
          var v = try builder.upload(c.vertices)
          builder.closeGaps(&v, c.sections.map(\.lods))
          let meshes = try c.sections.enumerated().map { k, s in try scene.add(try builder.build(v, lods: s.lods, bounds: s.bounds, turned: true), name: "chunk/\(c.id)/\(k)") }
          results.withLock { $0[i] = Loaded(id: c.id, meshes: meshes, sections: c.sections, prefabs: c.prefabs, placements: c.placements, lights: c.lights, panes: c.panes) }
        }
      } catch { Problems.shared.report("chunk \(i): \(error)") } }
      progress(0.45 * Float(done.add(1, ordering: .relaxed).newValue) / Float(count), "Building the campus")
    }
    let chunks = results.withLock { r in (0..<count).compactMap { r[$0] } }

    var files = Dictionary(extra.map { ($0.name, $0.file) }, uniquingKeysWith: { a, _ in a })
    for p in chunks.flatMap(\.prefabs) where files[p] == nil { files[p] = AssetLocator.asset("props/\(p).hfa") }
    let wanted = files.filter { scene.mesh(named: $0.key) == nil }.sorted { $0.key < $1.key }
    DispatchQueue.concurrentPerform(iterations: wanted.count) { i in
      do { try scene.load(meshFile: wanted[i].value, name: wanted[i].key) } catch { Problems.shared.report("mesh \(wanted[i].key): \(error)") }
    }
    let built = clock.now
    try scene.finishLoading { progress(0.45 + 0.35 * $0, "Hanging the pictures") }
    let textured = clock.now

    // Instances, grouped by section.
    var instances: [InstanceGPU] = [], sections: [WorldSection] = [], lights: [LightGPU] = [], street: [Bool] = [], area = AABB.empty, panes = 0
    for c in chunks {
      let own = panes, meshes = c.prefabs.map { scene.mesh(named: $0) }, glass = meshes.map { $0.map { scene.info($0).panes } ?? 0 }
      var bySection = [[Int]](repeating: [], count: c.sections.count), first: [Int] = []
      panes += c.panes
      for (i, p) in c.placements.enumerated() {
        if c.sections.indices.contains(p.section) { bySection[p.section].append(i) }
        first.append(panes)
        panes += glass[p.prefab]
      }
      var glow: [(section: Int, triangle: GlowingTriangle)] = []
      for (k, s) in c.sections.enumerated() {
        let outdoor: UInt32 = s.role == .interior ? 0 : InstanceGPU.outdoor
        var w = WorldSection(bounds: s.bounds, drawDistance: s.drawDistance, first: instances.count, count: 0)
        if !s.lods.isEmpty {
          var i = InstanceGPU()
          i.mesh = UInt32(c.meshes[k])
          i.flags |= InstanceGPU.world | outdoor
          i.vertexStart = UInt32(own)
          instances.append(i)
          glow += scene.info(c.meshes[k]).glow.map { (k, $0) }
          if s.role != .backdrop { area.grow(s.bounds) }
        }
        for n in bySection[k] {
          let p = c.placements[n]
          guard let m = meshes[p.prefab] else { continue }
          var i = InstanceGPU()
          i.mesh = UInt32(m)
          i.flags |= outdoor
          if glass[p.prefab] > 0 { i.flags |= InstanceGPU.panes; i.vertexStart = UInt32(first[n]) }
          i.rows = p.rows
          i.prevRows = p.rows
          instances.append(i)
          let info = scene.info(m)
          for g in info.glow { glow.append((k, g.transformed(p.rows))) }
        }
        w.count = instances.count - w.first
        sections.append(w)
      }
      lights += c.lights.map(LightGPU.init)
      street += c.lights.map { c.sections.indices.contains($0.section) && c.sections[$0.section].role != .interior }
      for inside in [true, false] {
        let more = Self.generated(glow.filter { (c.sections[$0.section].role == .interior) == inside }, near: c.lights)
        lights += more
        street += [Bool](repeating: !inside, count: more.count)
      }
    }
    // Shaders know the lamps out of doors by their negative colour (lightAt in LightCommon.metal). They are off by day.
    let marked = zip(lights, street).map { l, out in
      var l = l
      if out { l.color = (-l.color.0, -l.color.1, -l.color.2) }
      return l
    }
    let buildings = chunks.map { c in c.sections.reduce(into: AABB.empty) { if $1.role == .interior { $0.grow($1.bounds) } } }.filter { !$0.isEmpty }
    try scene.place(instances: instances, sections: sections, buildings: buildings, lights: marked, panes: panes)
    progress(0.85, "Switching on the lights")
    try scene.bake(bounds: area, instances: instances, lights: lights)
    scene.grass.finish(scene.materials)
    let end = clock.now
    log.info("""
      world: \(chunks.count) chunks, \(scene.triangles) triangles, \(instances.count) instances, \(lights.count) lights, \
      geometry \(built - start, privacy: .public), textures and rays \(textured - built, privacy: .public), lights \(end - textured, privacy: .public)
      """)
  }

  /// Panels without a LightDef become lights. All that share a room-sized cell and a direction merge into one, which keeps the light lists short.
  static func generated(_ glow: [(section: Int, triangle: GlowingTriangle)], near defs: [LightDef]) -> [LightGPU] {
    struct Key: Hashable { var section: Int, x: Int, y: Int, z: Int, axis: Int }
    struct Sum { var center = SIMD3<Float>(), normal = SIMD3<Float>(), power = SIMD3<Float>(), area: Float = 0, members: [GlowingTriangle] = [] }
    let known = defs.map { SIMD3($0.positionKind.x, $0.positionKind.y, $0.positionKind.z) }
    var cells: [Key: Sum] = [:]
    for (section, t) in glow {
      if known.contains(where: { simd_distance_squared($0, t.center) < 0.75 * 0.75 }) { continue }
      let a = simd_abs(t.normal), axis = a.y >= a.x && a.y >= a.z ? (t.normal.y < 0 ? 0 : 1) : a.x >= a.z ? (t.normal.x < 0 ? 2 : 3) : (t.normal.z < 0 ? 4 : 5)
      let k = Key(section: section, x: Int((t.center.x / 5).rounded(.down)), y: Int((t.center.y / 2.5).rounded(.down)), z: Int((t.center.z / 5).rounded(.down)), axis: axis)
      cells[k, default: Sum()].center += t.center * t.area
      cells[k]!.normal += t.normal * t.area
      cells[k]!.power += t.emission * t.area
      cells[k]!.area += t.area
      cells[k]!.members.append(t)
    }
    // A closed fixture shines in all directions. Keep the brightest faces of small ones.
    return cells.values.compactMap { s in
      let intensity = s.power / .pi, strength = max(intensity.x, intensity.y, intensity.z), l = simd_length(s.normal)
      if strength < 0.04 || l < 1e-5 { return nil }
      let n = s.normal / l, center = s.center / s.area
      let t = abs(n.y) > 0.9 ? SIMD3<Float>(1, 0, 0) : simd_normalize(simd_cross(SIMD3(0, 1, 0), n)), b = simd_cross(n, t)
      var half = SIMD2<Float>(0.05, 0.05)
      for m in s.members { for p in [m.corners.0, m.corners.1, m.corners.2] { half = simd_max(half, simd_abs(SIMD2(simd_dot(p - center, t), simd_dot(p - center, b)))) } }
      var g = LightGPU()
      g.position = (center + n * 0.02).tuple
      g.kind = 2
      g.direction = n.tuple
      g.range = min(12, max(3, (strength / 0.03).squareRoot()))
      g.color = intensity.tuple
      g.tangent = t.tuple
      g.size = SIMD2(Float16(half.x), Float16(half.y))
      return g
    }
  }
}

extension AABB {
  /// The box around this one after it was moved.
  func transformed(_ r: Rows) -> AABB {
    let c = SIMD4(center, 1), e = SIMD4(extent, 0)
    let p = SIMD3(simd_dot(r.0, c), simd_dot(r.1, c), simd_dot(r.2, c)), q = SIMD3(simd_dot(simd_abs(r.0), e), simd_dot(simd_abs(r.1), e), simd_dot(simd_abs(r.2), e))
    return AABB(min: p - q, max: p + q)
  }
}

extension GlowingTriangle {
  func transformed(_ r: Rows) -> GlowingTriangle {
    func point(_ p: SIMD3<Float>) -> SIMD3<Float> { let q = SIMD4(p, 1); return SIMD3(simd_dot(r.0, q), simd_dot(r.1, q), simd_dot(r.2, q)) }
    let c = (point(corners.0), point(corners.1), point(corners.2)), n = simd_cross(c.1 - c.0, c.2 - c.0), l = simd_length(n)
    return GlowingTriangle(center: (c.0 + c.1 + c.2) / 3, normal: l > 0 ? n / l : normal, corners: c, area: l * 0.5, emission: emission)
  }
}

extension LightGPU {
  init(_ d: LightDef) {
    let direction = SIMD3(d.directionRange.x, d.directionRange.y, d.directionRange.z), l = simd_length(direction), n = l > 1e-4 ? direction / l : SIMD3(0, -1, 0)
    position = (d.positionKind.x, d.positionKind.y, d.positionKind.z)
    kind = UInt32(simd_clamp(d.positionKind.w, 0, 2))
    self.direction = n.tuple
    range = max(0.5, d.directionRange.w)
    let c = SIMD3(d.colorIntensity.x, d.colorIntensity.y, d.colorIntensity.z) * d.colorIntensity.w
    color = c.tuple
    tangent = (abs(n.y) > 0.9 ? SIMD3<Float>(1, 0, 0) : simd_normalize(simd_cross(SIMD3(0, 1, 0), n))).tuple
    let s = d.sizeSection
    switch kind {
    case 1: size = SIMD2(Float16(cos(s.x)), Float16(cos(min(s.y, s.x * 0.98)))); radius = 0.06
    case 2: size = SIMD2(Float16(max(s.x, 0.05) / 2), Float16(max(s.y, 0.05) / 2))
    default: radius = s.x > 0 ? min(s.x, 0.4) : 0.08
    }
  }
}
