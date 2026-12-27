import Foundation
import HFCore
import Metal
import simd

/// Lawns of the loaded world: every triangle with a grass material, sorted into square patches. Filled by the world loader.
final class GrassField: @unchecked Sendable {
  static let materials = ["grass_lawn", "turf_field"], patch: Float = 2

  struct Triangle { var a: SIMD4<Float>, b: SIMD4<Float>, c: SIMD4<Float> }
  /// Mirror of GrassPatch in Grass.metal.
  struct Patch { var corner = SIMD2<Float>(); var low: Float = .infinity, high: Float = -.infinity; var first: UInt32 = 0, count: UInt32 = 0, kind: UInt32 = 0, seed: UInt32 = 0 }

  private let collected = Locked<[Triangle]>([])
  /// Goes up whenever the lawns change.
  private(set) var version = 0
  /// Places of the ground materials in the material table.
  private(set) var slots = SIMD2<UInt32>()
  private(set) var patches: [Patch] = []
  /// Triangles in the order of the patches. One that lies in several patches is there several times.
  private(set) var triangles: [Triangle] = []
  /// Patch at each place of a regular grid, or -1.
  private(set) var grid: [Int32] = []
  private(set) var origin = SIMD2<Int>(), size = SIMD2<Int>()

  /// Call for each chunk while it is loaded, from any thread.
  func add(_ c: ChunkSource) {
    var found: [Triangle] = []
    let v = c.vertices
    for s in c.sections where s.role != .interior && s.role != .backdrop {
      guard let lod = s.lods.first else { continue }
      for m in lod.submeshes {
        guard let kind = Self.materials.firstIndex(of: m.material) else { continue }
        for t in stride(from: m.indexOffset, to: m.indexOffset + m.indexCount - 2, by: 3) {
          let p = (v.position(Int(v.indices[t])), v.position(Int(v.indices[t + 1])), v.position(Int(v.indices[t + 2]))), n = simd_cross(p.1 - p.0, p.2 - p.0)
          // Lawns lie flat. Their edges are something else.
          if abs(n.y) < 0.7 * simd_length(n) || abs(n.y) < 1e-6 { continue }
          found.append(Triangle(a: SIMD4(p.0, Float(kind)), b: SIMD4(p.1, 0), c: SIMD4(p.2, 0)))
        }
      }
    }
    if !found.isEmpty { collected.withLock { $0 += found } }
  }

  /// Call when all chunks have been added and before the first frame.
  func finish(_ m: MaterialLibrary) {
    slots = SIMD2(UInt32(m.slot(Self.materials[0])), UInt32(m.slot(Self.materials[1])))
    sort(collected.withLock { l in defer { l = [] }; return l })
    version += 1
  }

  private func sort(_ all: [Triangle]) {
    (patches, triangles, grid, size) = ([], [], [], SIMD2())
    if all.isEmpty { return }
    let s = 1 / Self.patch
    func flat(_ v: SIMD4<Float>) -> SIMD2<Float> { SIMD2(v.x, v.z) }
    func cell(_ p: SIMD2<Float>) -> SIMD2<Int> { SIMD2(Int((p.x * s).rounded(.down)), Int((p.y * s).rounded(.down))) }
    var lo = SIMD2<Float>(repeating: 1e9), hi = -lo
    for t in all { for p in [t.a, t.b, t.c] { lo = simd_min(lo, flat(p)); hi = simd_max(hi, flat(p)) } }
    origin = cell(lo)
    size = cell(hi) &- origin &+ 1
    grid = [Int32](repeating: -1, count: size.x * size.y)

    var links: [(patch: Int32, triangle: Int32)] = []
    links.reserveCapacity(all.count * 3)
    for (i, t) in all.enumerated() {
      let p = [flat(t.a), flat(t.b), flat(t.c)], a = cell(simd_min(p[0], simd_min(p[1], p[2]))), b = cell(simd_max(p[0], simd_max(p[1], p[2])))
      for y in a.y...b.y { for x in a.x...b.x {
        let corner = SIMD2(Float(x), Float(y)) * Self.patch, middle = corner + Self.patch / 2
        // Separating axes: the sides of the triangle. Those of the square are covered by the loop.
        var apart = false
        for k in 0..<3 {
          let e = p[(k + 1) % 3] - p[k], n = SIMD2(-e.y, e.x), r = (abs(n.x) + abs(n.y)) * Self.patch / 2, m = simd_dot(middle - p[k], n), o = simd_dot(p[(k + 2) % 3] - p[k], n)
          if o > 0 ? m < -r || m > o + r : m > r || m < o - r { apart = true; break }
        }
        if apart { continue }
        let g = (y - origin.y) * size.x + x - origin.x
        if grid[g] < 0 {
          grid[g] = Int32(patches.count)
          patches.append(Patch(corner: corner, kind: UInt32(t.a.w), seed: UInt32(truncatingIfNeeded: x &* 73_856_093 ^ y &* 19_349_663)))
        }
        let q = Int(grid[g]), ys = SIMD3(t.a.y, t.b.y, t.c.y)
        // 1 only where nothing but artificial turf lies. Each blade looks up what grows under it.
        patches[q].kind = min(patches[q].kind, UInt32(t.a.w))
        patches[q].low = min(patches[q].low, ys.min())
        patches[q].high = max(patches[q].high, ys.max())
        patches[q].count += 1
        links.append((Int32(q), Int32(i)))
      } }
    }
    var next: UInt32 = 0
    for i in patches.indices { patches[i].first = next; next += patches[i].count; patches[i].count = 0 }
    triangles = [Triangle](repeating: all[0], count: links.count)
    for l in links {
      let q = Int(l.patch)
      triangles[Int(patches[q].first + patches[q].count)] = all[Int(l.triangle)]
      patches[q].count += 1
    }
  }
}

/// Draws blades and fallen leaves into the G-buffer. See Grass.metal.
final class GrassPass {
  private struct Constants {
    var wind = SIMD4<Float>(), look = SIMD4<Float>(), reach = SIMD4<Float>(), ground = SIMD4<UInt32>()
    var walkers = InlineArray<32, SIMD4<Float>>(repeating: .zero)
  }
  private static let dense: Float = 3.5, end: Float = 40, blades: Float = 3600

  private let gpu: GPU
  private let blade, leaf: any MTLRenderPipelineState
  private var version = -1
  private var patches, triangles: (any MTLBuffer)?
  /// Where people have just been. Grass gets up again behind them.
  private var trail: [(id: UInt32, at: SIMD3<Float>, time: Double)] = []
  private var visible: (count: Int, address: UInt64, constants: UInt64, leaves: Bool) = (0, 0, 0, false)

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    self.gpu = gpu
    let files = ["Geometry", "EffectsCommon", "Grass"]
    func pipeline(_ name: String, groups: Int) throws -> any MTLRenderPipelineState {
      let d = MTL4MeshRenderPipelineDescriptor()
      d.label = name
      d.objectFunctionDescriptor = try shaders.function(name + "Object", files)
      d.meshFunctionDescriptor = try shaders.function(name + "Mesh", files)
      d.fragmentFunctionDescriptor = try shaders.function("grassFragment", files)
      d.maxTotalThreadsPerObjectThreadgroup = 1
      d.maxTotalThreadsPerMeshThreadgroup = 64
      d.maxTotalThreadgroupsPerMeshGrid = groups
      for (i, f) in RenderTargets.gbufferFormats.enumerated() { d.colorAttachments[i].pixelFormat = f }
      do { return try gpu.renderPipeline(d) } catch { throw RenderError.shader("\(name): \(error.localizedDescription)") }
    }
    blade = try pipeline("grass", groups: 128)
    leaf = try pipeline("leaf", groups: 12)
  }

  /// Finds the patches in view and writes the constants of the frame.
  func prepare(_ c: EffectsContext) {
    visible.count = 0
    guard let field = c.grass, !field.patches.isEmpty else { return }
    if version != field.version {
      gpu.targets.remove([patches, triangles].compactMap { $0 })
      patches = try? gpu.buffer(field.patches.count * MemoryLayout<GrassField.Patch>.stride, "grass patches")
      triangles = try? gpu.buffer(field.triangles.count * MemoryLayout<GrassField.Triangle>.stride, "grass triangles")
      gpu.targets.commit()
      guard let p = patches, let t = triangles else { return }
      field.patches.withUnsafeBytes { p.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
      field.triangles.withUnsafeBytes { t.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
      version = field.version
    }
    let e = c.frame.environment, u = c.uniforms, camera = c.frame.camera.position, end = Self.end, s = GrassField.patch
    // Under a closed cover of snow nothing sticks out.
    if e.snowCover > 0.93 || (e.storm.active && e.storm.cameraInside > 0.98) { return }
    let lo = SIMD2(Int(((camera.x - end) / s).rounded(.down)), Int(((camera.z - end) / s).rounded(.down))) &- field.origin, n = Int(2 * end / s) + 1
    let x0 = max(0, lo.x), x1 = min(field.size.x, lo.x + n), y0 = max(0, lo.y), y1 = min(field.size.y, lo.y + n)
    guard x0 < x1, y0 < y1, let list = c.encoder.allocate((x1 - x0) * (y1 - y0), of: UInt32.self) else { return }
    let planes = [u.frustum.0, u.frustum.1, u.frustum.2, u.frustum.3].map { SIMD3($0.x, $0.y, $0.z) }
    var count = 0
    field.patches.withUnsafeBufferPointer { all in
      field.grid.withUnsafeBufferPointer { grid in
        for y in y0..<y1 { for x in x0..<x1 {
          let i = grid[y * field.size.x + x]
          if i < 0 { continue }
          let p = all[Int(i)], half = (p.high - p.low) / 2 + 0.1, d = SIMD3(p.corner.x + s / 2, p.low + half, p.corner.y + s / 2) - camera, r = 1.42 + half
          if simd_length_squared(d) > (end + r) * (end + r) || planes.contains(where: { simd_dot($0, d) < -r }) { continue }
          list.pointer[count] = UInt32(i)
          count += 1
        } }
      }
    }
    if count == 0 { return }

    var k = Constants()
    let speed = simd_length(e.wind), autumn = e.foliage, cold = saturate(e.snowCover * 2)
    k.wind = SIMD4(speed > 0.05 ? e.wind.x / speed : 1, speed > 0.05 ? e.wind.y / speed : 0, min(1.1, 0.10 + speed * 0.075), lerp(0.046, 0.080, autumn))
    let october = e.dayOfYear > 270 && e.dayOfYear < 345
    k.look = SIMD4(lerp(0.34, 0.09, autumn), lerp(0.35, 0, autumn) + 0.35 * cold, october ? 16 : 3.5, october ? 0.28 : 0.95)
    k.reach = SIMD4(Self.dense, end, Self.blades, 2 * tan(c.frame.camera.fovY / 2) / u.renderSize.y)
    var people = 0
    let now = c.frame.time, last = 2.2
    trail.removeAll { !(0..<last).contains(now - $0.time) }
    for p in c.frame.characters where people < 12 {
      let f = SIMD3(p.bounds.center.x, p.bounds.min.y, p.bounds.center.z)
      if simd_distance_squared(f, camera) > 900 { continue }
      k.walkers[people] = SIMD4(f, 0.6)
      people += 1
      if trail.count < 60, !trail.contains(where: { $0.id == p.id && simd_distance_squared($0.at, f) < 0.12 }) { trail.append((p.id, f, now)) }
      // Whoever stands still keeps the place trodden.
      for i in trail.indices where trail[i].id == p.id && simd_distance_squared(trail[i].at, f) < 0.12 { trail[i].time = now }
    }
    for t in trail.reversed() where people < 32 && t.time < now {
      k.walkers[people] = SIMD4(t.at, 0.5 * Float(1 - (now - t.time) / last))
      people += 1
    }
    k.ground = SIMD4(field.slots.x, field.slots.y, UInt32(people), 0)
    visible = (count, list.address, c.encoder.constants(k), k.look.z > 0)
  }

  /// Inside the G-buffer pass.
  func encode(_ c: EffectsContext, _ s: EffectsShared, into r: any MTL4RenderCommandEncoder) {
    guard visible.count > 0, let p = patches, let t = triangles else { return }
    r.setCullMode(.none)
    for pipeline in visible.leaves ? [blade, leaf] : [blade] {
      guard c.encoder.use(pipeline, in: r, textures: [c.targets.pyramid, s.noise], buffers: [p.gpuAddress, t.gpuAddress, visible.address], constants: visible.constants) else { return }
      r.drawMeshThreadgroups(threadgroupsPerGrid: MTLSize(width: visible.count, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
  }
}
