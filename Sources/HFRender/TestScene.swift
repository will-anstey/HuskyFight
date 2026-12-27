import Foundation
import HFCore
import Metal
import simd

/// Collects triangles in code, sorted by material.
final class MeshSketch {
  private var positions: [Float] = [], normals: [Float] = [], uvs: [Float] = [], colors: [UInt8] = []
  private var parts: [(material: String, indices: [UInt32])] = []
  private var finished: [UInt32] = []
  private var box = AABB.empty
  var color: SIMD4<UInt8> = SIMD4(255, 0, 0, 128)

  func vertex(_ p: SIMD3<Float>, _ n: SIMD3<Float>, _ uv: SIMD2<Float>) -> UInt32 {
    positions += [p.x, p.y, p.z]
    normals += [n.x, n.y, n.z]
    uvs += [uv.x, uv.y]
    colors += [color.x, color.y, color.z, color.w]
    box.grow(p)
    return UInt32(positions.count / 3 - 1)
  }

  func triangle(_ m: String, _ a: UInt32, _ b: UInt32, _ c: UInt32) {
    if let i = parts.firstIndex(where: { $0.material == m }) { parts[i].indices += [a, b, c] } else { parts.append((m, [a, b, c])) }
  }

  /// Counter-clockwise corners. UVs are metres, or 0...1 when `unit` is set.
  func quad(_ m: String, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>, unit: Bool = false) {
    let n = simd_normalize(simd_cross(b - a, d - a)), w = unit ? 1 : simd_distance(a, b), h = unit ? 1 : simd_distance(a, d)
    let i = [vertex(a, n, SIMD2(0, h)), vertex(b, n, SIMD2(w, h)), vertex(c, n, SIMD2(w, 0)), vertex(d, n, SIMD2(0, 0))]
    triangle(m, i[0], i[1], i[2])
    triangle(m, i[0], i[2], i[3])
  }

  func box(_ m: String, _ lo: SIMD3<Float>, _ hi: SIMD3<Float>, top: String? = nil, bottom: Bool = true) {
    let (a, b) = (lo, hi)
    quad(m, SIMD3(a.x, a.y, b.z), SIMD3(b.x, a.y, b.z), SIMD3(b.x, b.y, b.z), SIMD3(a.x, b.y, b.z))
    quad(m, SIMD3(b.x, a.y, a.z), SIMD3(a.x, a.y, a.z), SIMD3(a.x, b.y, a.z), SIMD3(b.x, b.y, a.z))
    quad(m, SIMD3(b.x, a.y, b.z), SIMD3(b.x, a.y, a.z), SIMD3(b.x, b.y, a.z), SIMD3(b.x, b.y, b.z))
    quad(m, SIMD3(a.x, a.y, a.z), SIMD3(a.x, a.y, b.z), SIMD3(a.x, b.y, b.z), SIMD3(a.x, b.y, a.z))
    quad(top ?? m, SIMD3(a.x, b.y, b.z), SIMD3(b.x, b.y, b.z), SIMD3(b.x, b.y, a.z), SIMD3(a.x, b.y, a.z))
    if bottom { quad(m, SIMD3(a.x, a.y, a.z), SIMD3(b.x, a.y, a.z), SIMD3(b.x, a.y, b.z), SIMD3(a.x, a.y, b.z)) }
  }

  func sphere(_ m: String, _ c: SIMD3<Float>, _ r: Float, segments: Int = 32) {
    let rings = segments / 2
    var ids = [[UInt32]]()
    for y in 0...rings {
      ids.append((0...segments).map { x in
        let a = Float(x) / Float(segments) * 2 * .pi, b = Float(y) / Float(rings) * .pi
        let n = SIMD3(sin(b) * cos(a), cos(b), sin(b) * sin(a))
        return vertex(c + n * r, n, SIMD2(Float(x) / Float(segments) * r * 6, Float(y) / Float(rings) * r * 3))
      })
    }
    for y in 0..<rings { for x in 0..<segments {
      if y > 0 { triangle(m, ids[y][x], ids[y][x + 1], ids[y + 1][x]) }
      if y < rings - 1 { triangle(m, ids[y][x + 1], ids[y + 1][x + 1], ids[y + 1][x]) }
    } }
  }

  func cylinder(_ m: String, _ base: SIMD3<Float>, _ top: SIMD3<Float>, _ r0: Float, _ r1: Float, sides: Int = 10) {
    let axis = simd_normalize(top - base), u = simd_normalize(simd_cross(axis, abs(axis.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0))), v = simd_cross(axis, u)
    let ring = (0...sides).map { i -> (UInt32, UInt32) in
      let a = Float(i) / Float(sides) * 2 * .pi, n = u * cos(a) + v * sin(a), s = Float(i) / Float(sides) * r0 * 6
      return (vertex(base + n * r0, n, SIMD2(s, simd_distance(base, top))), vertex(top + n * r1, n, SIMD2(s, 0)))
    }
    for i in 0..<sides { triangle(m, ring[i].0, ring[i + 1].0, ring[i + 1].1); triangle(m, ring[i].0, ring[i + 1].1, ring[i].1) }
  }

  /// Wall along +X or +Z with rectangular openings given as (from, to, sill, head) along its length.
  func wall(_ m: String, inside: String, from a: SIMD2<Float>, to b: SIMD2<Float>, y0: Float, y1: Float, thickness t: Float, openings: [(Float, Float, Float, Float)] = []) {
    let alongX = abs(b.x - a.x) > abs(b.y - a.y), length = alongX ? b.x - a.x : b.y - a.y
    func piece(_ s0: Float, _ s1: Float, _ h0: Float, _ h1: Float) {
      if s1 - s0 < 0.001 || h1 - h0 < 0.001 { return }
      let lo = alongX ? SIMD3(a.x + s0, h0, a.y - t / 2) : SIMD3(a.x - t / 2, h0, a.y + s0)
      let hi = alongX ? SIMD3(a.x + s1, h1, a.y + t / 2) : SIMD3(a.x + t / 2, h1, a.y + s1)
      box(m, lo, hi)
    }
    var s: Float = 0
    for o in openings.sorted(by: { $0.0 < $1.0 }) {
      piece(s, o.0, y0, y1)
      piece(o.0, o.1, y0, o.2)
      piece(o.0, o.1, o.3, y1)
      s = o.1
    }
    piece(s, length, y0, y1)
  }

  /// Ends a section or LOD and returns its submeshes.
  func finish() -> (submeshes: [Submesh], bounds: AABB) {
    var out: [Submesh] = []
    for p in parts { out.append(Submesh(material: p.material, indexOffset: finished.count, indexCount: p.indices.count)); finished += p.indices }
    parts = []
    defer { box = .empty }
    return (out, box)
  }

  /// Hands the arrays to a closure as a VertexSource.
  func withSource<R>(_ name: String, _ body: (VertexSource) throws -> R) rethrows -> R {
    try positions.withUnsafeBufferPointer { p in try normals.withUnsafeBufferPointer { n in try uvs.withUnsafeBufferPointer { t in
      try colors.withUnsafeBufferPointer { c in try finished.withUnsafeBufferPointer { i in
        try body(VertexSource(name: name, positions: p, normals: n, uvs: t, colors: c, indices: i))
      } }
    } } }
  }
}

/// A small city block with an enterable building, made in code. It needs no files in Assets, but uses the real materials when they exist.
enum TestScene {
  static func light(_ kind: Float, _ p: SIMD3<Float>, _ d: SIMD3<Float>, range: Float, _ c: SIMD3<Float>, _ i: Float, size: SIMD2<Float>) -> LightDef {
    unsafeBitCast((SIMD4(p, kind), SIMD4(d, range), SIMD4(c, i), SIMD4(size.x, size.y, 0, 0)), to: LightDef.self)
  }

  /// A spray of pointed leaves with transparency.
  private static func leaves(_ gpu: GPU) throws -> any MTLTexture {
    let n = 256, t = try gpu.texture("test leaves", .rgba8Unorm_srgb, n, n, mips: 7, usage: .shaderRead, storage: .shared, in: gpu.scene)
    var r = SeededRandom(seed: 5), px = [SIMD4<Float>](repeating: SIMD4(0.24, 0.34, 0.1, 0), count: n * n)
    for _ in 0..<26 {
      let c = SIMD2(r.float(0.16, 0.84), r.float(0.16, 0.84)), a = r.float(0, 2 * .pi), u = SIMD2(cos(a), sin(a)), l = r.float(0.1, 0.16), tone = SIMD3(r.float(0.2, 0.5), r.float(0.32, 0.46), r.float(0.05, 0.14))
      for y in 0..<n { for x in 0..<n {
        let d = SIMD2(Float(x), Float(y)) / Float(n) - c, s = simd_dot(d, u) / l, w = abs(d.x * u.y - d.y * u.x) / l
        if abs(s) < 1, w < 0.42 * (1 - s * s) * (1 - 0.35 * s) { px[y * n + x] = SIMD4(tone * (w < 0.03 ? 1.25 : 1 - 0.25 * w), 1) }
      } }
    }
    var size = n
    for level in 0..<7 {
      let bytes = px.map { SIMD4<UInt8>(simd_clamp($0 * 255 + 0.5, SIMD4(), SIMD4(repeating: 255))) }
      bytes.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: level, withBytes: $0.baseAddress!, bytesPerRow: size * 4) }
      let h = size / 2
      px = (0..<h * h).map { i in let x = i % h * 2, y = i / h * 2; return (px[y * size + x] + px[y * size + x + 1] + px[(y + 1) * size + x] + px[(y + 1) * size + x + 1]) / 4 }
      size = h
    }
    return t
  }

  /// Registers the props of the scene.
  static func props(_ scene: SceneStore) throws {
    let m = scene.materials
    var d = MaterialGuess.blank
    for i in 0..<6 {
      d.baseColor = SIMD4(0.9, 0.72, 0.45, 1)
      d.metallic = 1
      d.roughness = Float(i) * 0.18 + 0.04
      m.define("test_metal_\(i)", d)
      d.baseColor = SIMD4(0.5, 0.06, 0.05, 1)
      d.metallic = 0
      m.define("test_paint_\(i)", d)
    }

    m.define(texture: "test_leaves", try leaves(scene.gpu))
    d = MaterialGuess.blank
    d.albedo = "test_leaves"
    d.roughness = 0.7
    d.flags = ["alphaTest", "foliage"]
    m.define("leaves_test", d)

    func add(_ name: String, _ lods: [(Float, (MeshSketch) -> Void)]) throws {
      let s = MeshSketch()
      var all = AABB.empty, out: [LodSource] = []
      for (distance, draw) in lods { draw(s); let r = s.finish(); all.grow(r.bounds); out.append(LodSource(maxDistance: distance, submeshes: r.submeshes)) }
      try s.withSource(name) { v in _ = try scene.add(try scene.builder.build(try scene.builder.upload(v), lods: out, bounds: all), name: name) }
    }

    func tree(_ cards: Int, _ sides: Int) -> (MeshSketch) -> Void {
      { s in
        var r = SeededRandom(seed: 7)
        s.cylinder("bark_grey", SIMD3(0, 0, 0), SIMD3(0.1, 3.2, 0), 0.17, 0.11, sides: sides)
        for i in 0..<7 {
          let a = Float(i) * 2.4, y = 2.2 + Float(i) * 0.4, tip = SIMD3(cos(a) * 1.7, y + 1.5, sin(a) * 1.7)
          s.cylinder("bark_grey", SIMD3(0.06, y, 0), tip, 0.06, 0.02, sides: max(3, sides / 2))
        }
        for _ in 0..<cards {
          let a = r.float(0, 2 * .pi), h = r.float(-1, 1), k = pow(r.float(), 0.4) * 2.3
          let c = SIMD3(cos(a) * (1 - h * h).squareRoot() * k, 4.9 + h * k * 0.85, sin(a) * (1 - h * h).squareRoot() * k)
          let u = simd_normalize(SIMD3(r.float(-1, 1), r.float(-0.4, 0.4), r.float(-1, 1))), v = simd_normalize(simd_cross(u, SIMD3(r.float(-1, 1), r.float(-1, 1), r.float(-1, 1)))), size = r.float(0.28, 0.5)
          s.color = SIMD4(UInt8(110 + 60 * k), 0, 200, UInt8(r.int(256)))
          s.quad("leaves_test", c - u * size - v * size, c + u * size - v * size, c + u * size + v * size, c - u * size + v * size, unit: true)
        }
        s.color = SIMD4(255, 0, 0, 128)
      }
    }
    try add("test_tree", [(25, tree(420, 10)), (70, tree(140, 6)), (400, tree(50, 3))])
    try add("test_lamp", [(1e9, { s in
      s.cylinder("metal_black", SIMD3(0, 0, 0), SIMD3(0, 3.7, 0), 0.07, 0.05)
      s.sphere("light_warm", SIMD3(0, 3.95, 0), 0.22, segments: 16)
    })])
    try add("test_chair", [(30, { s in
      for x in [-0.2, 0.2] as [Float] { for z in [-0.2, 0.2] as [Float] { s.box("metal_black", SIMD3(x - 0.015, 0, z - 0.015), SIMD3(x + 0.015, 0.45, z + 0.015)) } }
      s.box("plastic_red", SIMD3(-0.23, 0.45, -0.23), SIMD3(0.23, 0.48, 0.23))
      s.box("plastic_red", SIMD3(-0.22, 0.55, 0.2), SIMD3(0.22, 0.9, 0.23))
    }), (60, { s in s.box("plastic_red", SIMD3(-0.22, 0, -0.22), SIMD3(0.22, 0.6, 0.22)) })])
    try add("test_table", [(60, { s in
      s.box("wood_oak", SIMD3(-0.9, 0.72, -0.45), SIMD3(0.9, 0.76, 0.45))
      for x in [-0.85, 0.85] as [Float] { for z in [-0.4, 0.4] as [Float] { s.box("metal_black", SIMD3(x - 0.02, 0, z - 0.02), SIMD3(x + 0.02, 0.72, z + 0.02)) } }
    })])
    try add("test_cube", [(1e9, { s in s.box("ice_blue", SIMD3(repeating: -0.4), SIMD3(repeating: 0.4)) })])
  }

  static func chunk<R>(_ body: (ChunkSource) throws -> R) rethrows -> R {
    let s = MeshSketch()
    var sections: [ChunkSource.Section] = []
    func end(_ role: ChunkSection.Role, _ draw: Float = .infinity) {
      let r = s.finish()
      sections.append(.init(role: role, bounds: r.bounds, drawDistance: draw, lods: [LodSource(maxDistance: 1e9, submeshes: r.submeshes)]))
    }

    // Ground: lawn, sidewalk and road.
    func ground(_ m: String, _ x0: Float, _ x1: Float, _ z0: Float, _ z1: Float, _ y: Float) { s.quad(m, SIMD3(x0, y, z1), SIMD3(x1, y, z1), SIMD3(x1, y, z0), SIMD3(x0, y, z0)) }
    for i in 0..<8 { for j in 0..<8 { let x = Float(i) * 20 - 80, z = Float(j) * 20 - 80; if z + 20 <= 0 || z >= 20 { ground("grass_lawn", x, x + 20, z, z + 20, 0) } } }
    ground("concrete_sidewalk", -80, 80, 0, 4, 0.0)
    ground("asphalt", -80, 80, 4, 12, -0.12)
    s.quad("granite_curb", SIMD3(-80, -0.12, 4), SIMD3(80, -0.12, 4), SIMD3(80, 0, 4), SIMD3(-80, 0, 4))
    s.quad("granite_curb", SIMD3(80, -0.12, 12), SIMD3(-80, -0.12, 12), SIMD3(-80, 0, 12), SIMD3(80, 0, 12))
    ground("concrete_sidewalk", -80, 80, 12, 20, 0.0)
    for i in 0..<20 { let x = Float(i) * 8 - 78; ground("road_marking_yellow", x, x + 3, 7.93, 8.07, -0.115) }
    end(.terrain)

    // Building with a room and a corridor behind it. The south wall faces the road.
    let x0: Float = -18, x1: Float = -4, z0: Float = -14, z1: Float = -4, top: Float = 4.2
    s.wall("brick_red", inside: "drywall_white", from: SIMD2(x0, z1), to: SIMD2(x1, z1), y0: 0, y1: top, thickness: 0.36, openings: [(1.2, 3.8, 0.8, 2.9), (4.8, 7.4, 0.8, 2.9), (10.6, 11.7, 0, 2.2)])
    s.wall("brick_red", inside: "drywall_white", from: SIMD2(x0, z0), to: SIMD2(x1, z0), y0: 0, y1: top, thickness: 0.36)
    s.wall("brick_red", inside: "drywall_white", from: SIMD2(x0, z0), to: SIMD2(x0, z1), y0: 0, y1: top, thickness: 0.36)
    s.wall("brick_red", inside: "drywall_white", from: SIMD2(x1, z0), to: SIMD2(x1, z1), y0: 0, y1: top, thickness: 0.36, openings: [(5.6, 8.6, 0.8, 2.9)])
    s.box("roof_membrane", SIMD3(x0 - 0.1, top, z0 - 0.1), SIMD3(x1 + 0.1, top + 0.3, z1 + 0.1))
    for x in [x0 + 1.2, x0 + 4.8] {
      s.quad("glass_clear", SIMD3(x, 0.8, z1), SIMD3(x + 2.6, 0.8, z1), SIMD3(x + 2.6, 2.9, z1), SIMD3(x, 2.9, z1))
      for (a, b) in [(x, x + 0.06), (x + 1.27, x + 1.33), (x + 2.54, x + 2.6)] { s.box("window_frame_dark", SIMD3(a, 0.8, z1 - 0.05), SIMD3(b, 2.9, z1 + 0.05)) }
      s.box("window_frame_dark", SIMD3(x, 0.8, z1 - 0.05), SIMD3(x + 2.6, 0.86, z1 + 0.05))
      s.box("window_frame_dark", SIMD3(x, 2.84, z1 - 0.05), SIMD3(x + 2.6, 2.9, z1 + 0.05))
    }
    s.quad("glass_clear", SIMD3(x1, 0.8, z0 + 8.6), SIMD3(x1, 0.8, z0 + 5.6), SIMD3(x1, 2.9, z0 + 5.6), SIMD3(x1, 2.9, z0 + 8.6))
    // Brick tower with recessed opaque windows.
    let tx0: Float = 6, tx1: Float = 22, tz0: Float = -26, tz1: Float = -10
    for f in 0..<7 {
      let y = Float(f) * 3.6
      let windows = (0..<6).map { (Float($0) * 2.6 + 0.6, Float($0) * 2.6 + 2.0, y + 0.9, y + 2.7) }
      s.wall("brick_tan", inside: "drywall_white", from: SIMD2(tx0, tz1), to: SIMD2(tx1, tz1), y0: y, y1: y + 3.6, thickness: 0.4, openings: windows)
      s.wall("brick_tan", inside: "drywall_white", from: SIMD2(tx0, tz0), to: SIMD2(tx0, tz1), y0: y, y1: y + 3.6, thickness: 0.4, openings: windows)
      s.box("limestone", SIMD3(tx0 - 0.3, y + 3.45, tz1 - 0.1), SIMD3(tx1 + 0.1, y + 3.6, tz1 + 0.3))
    }
    s.quad("glass_opaque", SIMD3(tx0, 0, tz1 - 0.05), SIMD3(tx1, 0, tz1 - 0.05), SIMD3(tx1, 25.2, tz1 - 0.05), SIMD3(tx0, 25.2, tz1 - 0.05))
    s.quad("glass_opaque", SIMD3(tx0 + 0.05, 0, tz0), SIMD3(tx0 + 0.05, 0, tz1), SIMD3(tx0 + 0.05, 25.2, tz1), SIMD3(tx0 + 0.05, 25.2, tz0))
    s.box("concrete_panel", SIMD3(tx1 - 0.2, 0, tz0), SIMD3(tx1, 25.2, tz1))
    s.box("concrete_panel", SIMD3(tx0, 0, tz0), SIMD3(tx1, 25.2, tz0 + 0.2))
    s.box("roof_membrane", SIMD3(tx0, 25.2, tz0), SIMD3(tx1, 25.6, tz1))
    end(.exterior)

    // Interior: a lit classroom, and a corridor that daylight never reaches directly.
    let zi: Float = -10, c: Float = 3.4, t: Float = 0.18
    s.quad("terrazzo_light", SIMD3(x0 + t, 0.01, z1), SIMD3(x1 - t, 0.01, z1), SIMD3(x1 - t, 0.01, z0 + t), SIMD3(x0 + t, 0.01, z0 + t))
    s.quad("acoustic_tile", SIMD3(x0 + t, c, z0 + t), SIMD3(x1 - t, c, z0 + t), SIMD3(x1 - t, c, z1 - t), SIMD3(x0 + t, c, z1 - t))
    s.wall("drywall_white", inside: "", from: SIMD2(x0 + t, zi), to: SIMD2(x1 - t, zi), y0: 0, y1: c, thickness: 0.14, openings: [(11, 12.1, 0, 2.2)])
    // Lining of the outer walls: red to the west, white elsewhere.
    s.quad("drywall_red", SIMD3(x0 + t + 0.01, 0, z1 - t), SIMD3(x0 + t + 0.01, 0, zi), SIMD3(x0 + t + 0.01, c, zi), SIMD3(x0 + t + 0.01, c, z1 - t))
    s.quad("drywall_white", SIMD3(x0 + t + 0.01, 0, zi), SIMD3(x0 + t + 0.01, 0, z0 + t), SIMD3(x0 + t + 0.01, c, z0 + t), SIMD3(x0 + t + 0.01, c, zi))
    s.quad("drywall_white", SIMD3(x0 + t, 0, z0 + t + 0.01), SIMD3(x1 - t, 0, z0 + t + 0.01), SIMD3(x1 - t, c, z0 + t + 0.01), SIMD3(x0 + t, c, z0 + t + 0.01))
    s.box("whiteboard", SIMD3(-14.5, 0.9, zi + 0.07), SIMD3(-10.5, 2.3, zi + 0.1))
    s.box("wood_oak", SIMD3(x0 + 0.3, 0, -9.6), SIMD3(x0 + 0.7, 2, -8))
    s.box("chrome", SIMD3(-6.2, 0, -9.6), SIMD3(-5.8, 1.1, -9.2))
    s.sphere("test_metal_0", SIMD3(-6, 1.4, -9.4), 0.28)
    func panel(_ x: Float, _ z: Float) { s.quad("light_panel", SIMD3(x - 0.6, c - 0.015, z - 0.3), SIMD3(x + 0.6, c - 0.015, z - 0.3), SIMD3(x + 0.6, c - 0.015, z + 0.3), SIMD3(x - 0.6, c - 0.015, z + 0.3)) }
    for x in [-15.5, -11, -6.5] as [Float] { for z in [-8.6, -5.8] as [Float] { panel(x, z) } }
    for x in [-15, -10.5, -6] as [Float] { panel(x, -12) }
    s.box("sign_exit", SIMD3(-7, 2.4, zi - 0.12), SIMD3(-6.5, 2.6, zi - 0.08))
    end(.interior, 60)

    // Spheres on the sidewalk to judge materials.
    for i in 0..<6 {
      s.sphere("test_metal_\(i)", SIMD3(Float(i) * 0.9 - 2, 0.4, 1.4), 0.38)
      s.sphere("test_paint_\(i)", SIMD3(Float(i) * 0.9 - 2, 0.4, 2.5), 0.38)
    }
    end(.exterior)

    let prefabs = ["test_tree", "test_lamp", "test_chair", "test_table"]
    var placements: [ChunkSource.Placement] = []
    func place(_ p: Int, _ section: Int, _ x: Float, _ y: Float, _ z: Float, yaw: Float = 0, scale: Float = 1) {
      placements.append(.init(rows: simd_float4x4(translation: SIMD3(x, y, z), rotation: yawRotation(yaw), scale: SIMD3(repeating: scale)).affineRows, prefab: p, section: section))
    }
    var r = SeededRandom(seed: 3)
    for i in 0..<9 { place(0, 0, Float(i) * 9 - 36, 0, 15 + r.float(-1, 1), yaw: r.float(0, 6), scale: r.float(0.85, 1.25)) }
    for (x, z) in [(1.5, -7), (-0.5, -12), (2.5, -16)] as [(Float, Float)] { place(0, 0, x, 0, z, yaw: x) }
    var lights: [LightDef] = []
    for i in 0..<5 {
      let x = Float(i) * 14 - 28
      place(1, 0, x, 0, 3.2)
      lights.append(light(0, SIMD3(x, 3.95, 3.2), SIMD3(0, -1, 0), range: 18, SIMD3(1, 0.74, 0.46), 14, size: SIMD2(0.22, 0)))
    }
    for x in [-15, -12.4, -9.8] as [Float] { for z in [-8.4, -6.2] as [Float] { place(3, 2, x, 0.01, z); for k in [-0.5, 0.5] as [Float] { place(2, 2, x + k, 0.01, z + 0.75, yaw: r.float(-0.2, 0.2)) } } }
    // Real lights for the classroom. The corridor relies on generated ones.
    for x in [-15.5, -11, -6.5] as [Float] { for z in [-8.6, -5.8] as [Float] { lights.append(light(2, SIMD3(x, c - 0.03, z), SIMD3(0, -1, 0), range: 10, SIMD3(1, 0.97, 0.9), 3, size: SIMD2(1.2, 0.6))) } }

    return try s.withSource("test") { try body(ChunkSource(id: "test", vertices: $0, sections: sections, prefabs: prefabs, placements: placements, lights: lights)) }
  }
}
