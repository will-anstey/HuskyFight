import Foundation
import HFCore
import Metal
import simd

/// Vertex and index arrays as they come from a file or from code. The memory belongs to the caller.
struct VertexSource {
  var name: String
  var positions: UnsafeBufferPointer<Float>
  var normals: UnsafeBufferPointer<Float>
  var uvs: UnsafeBufferPointer<Float>
  var tangents: UnsafeBufferPointer<Float>?
  var colors: UnsafeBufferPointer<UInt8>?
  var joints: UnsafeBufferPointer<UInt8>?
  var weights: UnsafeBufferPointer<UInt8>?
  var indices: UnsafeBufferPointer<UInt32>
  var vertexCount: Int { positions.count / 3 }

  init(_ f: HFAFile, name: String) throws {
    self.name = name
    positions = try f.array("position")
    normals = try f.array("normal")
    uvs = try f.array("uv")
    indices = try f.array("index")
    tangents = f.has("tangent") ? try f.array("tangent") : nil
    colors = f.has("color") ? try f.array("color") : nil
    joints = f.has("joints") ? try f.array("joints") : nil
    weights = f.has("weights") ? try f.array("weights") : nil
    let n = vertexCount
    guard normals.count >= n * 3, uvs.count >= n * 2, (tangents?.count ?? n * 4) >= n * 4, (colors?.count ?? n * 4) >= n * 4,
      (joints?.count ?? n * 4) >= n * 4, (weights?.count ?? n * 4) >= n * 4 else { throw HFAFile.Failure.badType("\(name): vertex arrays differ in length") }
  }

  init(name: String, positions: UnsafeBufferPointer<Float>, normals: UnsafeBufferPointer<Float>, uvs: UnsafeBufferPointer<Float>,
       colors: UnsafeBufferPointer<UInt8>?, indices: UnsafeBufferPointer<UInt32>) {
    (self.name, self.positions, self.normals, self.uvs, self.colors, self.indices) = (name, positions, normals, uvs, colors, indices)
  }

  @inline(__always) func position(_ i: Int) -> SIMD3<Float> { SIMD3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]) }
  @inline(__always) func normal(_ i: Int) -> SIMD3<Float> { SIMD3(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]) }
  @inline(__always) func uv(_ i: Int) -> SIMD2<Float> { SIMD2(uvs[i * 2], uvs[i * 2 + 1]) }
}

struct LodSource { var maxDistance: Float; var submeshes: [Submesh] }

/// Acceleration structure to be built: triangles of one LOD and class.
struct BLASRequest {
  var mesh = 0
  var lod: Int
  var geometry: GeometryClass
  var parts: [(indexStart: Int, indexCount: Int)]
  var positions: MTL4BufferRange
  var indices: UInt64
  /// Address of a matrix that the vertices are multiplied with, or 0.
  var transform: UInt64 = 0
  /// Leaves have three vertices for each triangle and no indices, and more triangles than they are drawn with. See SceneStore.buildLeaves.
  var pieces = 0
}

/// Light that a mesh gives off through light_panel and light_warm surfaces, before panels are merged.
struct GlowingTriangle { var center: SIMD3<Float>; var normal: SIMD3<Float>; var corners: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>); var area: Float; var emission: SIMD3<Float> }

/// Turns vertex arrays and submeshes into meshlets and ray tracing geometry.
final class MeshBuilder: @unchecked Sendable {
  struct Vertices {
    var positions: BufferArena.Block, attributes: BufferArena.Block, indices: BufferArena.Block
    var source: VertexSource
    var positionRange: MTL4BufferRange { MTL4BufferRange(bufferAddress: positions.address, length: UInt64(source.vertexCount * 12)) }
  }
  struct Result { var gpu: MeshGPU; var blas: [BLASRequest]; var geometry: [RTGeometry]; var glow: [GlowingTriangle]; var triangles: Int }

  private let arena: BufferArena
  private let materials: MaterialLibrary

  init(arena: BufferArena, materials: MaterialLibrary) { self.arena = arena; self.materials = materials }

  // MARK: Vertices

  func upload(_ s: VertexSource) throws -> Vertices {
    let n = s.vertexCount
    let p = try arena.allocate(n * 12), a = try arena.allocate(n * 20), i = try arena.allocate(s.indices.count * 4)
    p.pointer.copyMemory(from: s.positions.baseAddress!, byteCount: n * 12)
    // An index outside the arrays would hang the GPU, so replace it.
    let out = i.pointer.bindMemory(to: UInt32.self, capacity: s.indices.count)
    var bad = 0
    for k in 0..<s.indices.count { let v = s.indices[k]; if v < n { out[k] = v } else { out[k] = 0; bad += 1 } }
    if bad > 0 { Problems.shared.report("\(s.name): \(bad) indices are out of range") }

    let derived = s.tangents == nil ? Self.tangents(s) : nil
    let row = a.pointer.bindMemory(to: VertexAttributes.self, capacity: n)
    for k in 0..<n {
      let normal = s.normal(k)
      let t: SIMD4<Float>
      if let f = s.tangents { t = SIMD4(f[k * 4], f[k * 4 + 1], f[k * 4 + 2], f[k * 4 + 3]) } else { t = derived![k] }
      var color: UInt32 = 0x8000_00ff
      if let c = s.colors { color = UInt32(c[k * 4]) | UInt32(c[k * 4 + 1]) << 8 | UInt32(c[k * 4 + 2]) << 16 | UInt32(c[k * 4 + 3]) << 24 }
      row[k] = VertexAttributes(normal: packNormal(normal), tangent: packTangent(SIMD3(t.x, t.y, t.z), negative: t.w < 0), u: s.uvs[k * 2], v: s.uvs[k * 2 + 1], color: color)
    }
    return Vertices(positions: p, attributes: a, indices: i, source: s)
  }

  private static func tangents(_ s: VertexSource) -> [SIMD4<Float>] {
    let n = s.vertexCount
    var t = [SIMD3<Float>](repeating: SIMD3(), count: n), b = t
    for k in stride(from: 0, to: s.indices.count - 2, by: 3) {
      let i = (Int(s.indices[k]), Int(s.indices[k + 1]), Int(s.indices[k + 2]))
      if i.0 >= n || i.1 >= n || i.2 >= n { continue }
      let p = s.position(i.0), e1 = s.position(i.1) - p, e2 = s.position(i.2) - p
      let u = s.uv(i.0), d1 = s.uv(i.1) - u, d2 = s.uv(i.2) - u, det = d1.x * d2.y - d2.x * d1.y
      if abs(det) < 1e-12 { continue }
      // v runs downwards in the image, and normal maps have +Y up.
      let tangent = (e1 * d2.y - e2 * d1.y) / det, bitangent = (e1 * d2.x - e2 * d1.x) / det
      let w = simd_length(simd_cross(e1, e2))
      let tn = simd_normalize(tangent) * w, bn = simd_normalize(bitangent) * w
      if !tn.x.isFinite || !bn.x.isFinite { continue }
      for v in [i.0, i.1, i.2] { t[v] += tn; b[v] += bn }
    }
    return (0..<n).map { v in
      let normal = s.normal(v)
      var x = t[v] - normal * simd_dot(normal, t[v])
      if simd_length_squared(x) < 1e-12 { x = simd_cross(normal, abs(normal.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)) }
      x = simd_normalize(x)
      return SIMD4(x, simd_dot(simd_cross(normal, x), b[v]) < 0 ? -1 : 1)
    }
  }

  // MARK: Gaps

  /// Joins pieces of the same wall, floor or ceiling that end up to 2.5 mm short of each other.
  ///
  /// Through such a gap one sees single pixels of what lies behind, and they sparkle when the camera moves. Where the ends of two edges face
  /// each other in one plane, the corners get the same position. Edges with the same ends leave out no pixel and let no ray through.
  /// Everything else at such a corner moves along. Edges are not made longer: then the sides of slabs would stick out of the floor.
  /// - Returns: how many corners were moved
  @discardableResult func closeGaps(_ v: inout Vertices, _ sections: [[LodSource]]) -> Int {
    let reach: Float = 0.0025, cell: Float = 0.02, shortest: Float = 0.08
    let index = UnsafePointer(v.indices.pointer.assumingMemoryBound(to: UInt32.self)), indexCount = v.source.indices.count, n = v.source.vertexCount
    let positions = v.positions.pointer.assumingMemoryBound(to: Float.self)
    func position(_ i: UInt32) -> SIMD3<Float> { let p = positions + Int(i) * 3; return SIMD3(p[0], p[1], p[2]) }
    var parts: [Int: Int] = [:]
    for lod in sections.joined() { for sub in lod.submeshes where materials.geometryClass(materials.slot(sub.material)) == .opaque {
      let start = max(0, min(sub.indexOffset, indexCount))
      parts[start] = max(parts[start] ?? 0, min(sub.indexCount, indexCount - start) / 3 * 3)
    } }
    let ranges = parts.map { $0.key..<$0.key + $0.value }
    if n == 0 || ranges.isEmpty { return 0 }

    // The corner that follows each corner, for all triangles around it. An edge is open if none runs the other way.
    var first = [UInt32](repeating: 0, count: n + 1)
    for r in ranges { for k in r { first[Int(index[k]) + 1] += 1 } }
    for k in 0..<n { first[k + 1] += first[k] }
    var next = [UInt32](repeating: 0, count: Int(first[n])), fill = first
    for r in ranges { for k in stride(from: r.lowerBound, to: r.upperBound, by: 3) { for c in 0..<3 {
      let a = Int(index[k + c])
      next[Int(fill[a])] = index[k + (c + 1) % 3]
      fill[a] += 1
    } } }
    struct End { var at, normal, out, along: SIMD3<Float>; var next: Int32 = -1 }
    var ends: [End] = []
    for r in ranges { for k in stride(from: r.lowerBound, to: r.upperBound, by: 3) {
      let p = position(index[k]), across = simd_cross(position(index[k + 1]) - p, position(index[k + 2]) - p), twice = simd_length(across)
      if !(twice > 1e-6) { continue }
      for c in 0..<3 {
        let a = index[k + c], b = index[k + (c + 1) % 3], pa = position(a), pb = position(b), edge = pb - pa, length = simd_length(edge)
        if length < shortest { continue }
        var open = true
        for q in Int(first[Int(b)])..<Int(first[Int(b) + 1]) where next[q] == a { open = false; break }
        if !open { continue }
        let normal = across / twice, along = edge / length, out = simd_cross(along, normal)
        ends.append(End(at: pa, normal: normal, out: out, along: along))
        ends.append(End(at: pb, normal: normal, out: out, along: along))
      }
    } }

    // A grid that finds the ends near a point.
    let size = max(1024, (ends.count * 2).nextPowerOfTwo), mask = size - 1
    var heads = [Int32](repeating: -1, count: size)
    func slot(_ c: SIMD3<Int32>) -> Int { Int(truncatingIfNeeded: (UInt32(bitPattern: c.x) &* 0x9e37_79b1 ^ UInt32(bitPattern: c.y) &* 0x85eb_ca77 ^ UInt32(bitPattern: c.z) &* 0xc2b2_ae3d) >> 3) & mask }
    func place(_ p: SIMD3<Float>) -> SIMD3<Int32> { SIMD3<Int32>((p / cell).rounded(.down)) }
    for i in ends.indices { let s = slot(place(ends[i].at)); ends[i].next = heads[s]; heads[s] = Int32(i) }
    func before(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Bool { a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z }
    var moves: [SIMD3<Float>: SIMD3<Float>] = [:]
    ends.withUnsafeBufferPointer { ends in for e in ends {
      let low = place(e.at - reach), high = place(e.at + reach)
      for x in low.x...high.x { for y in low.y...high.y { for z in low.z...high.z {
        var j = heads[slot(SIMD3(x, y, z))]
        while j >= 0 {
          let o = ends.baseAddress! + Int(j), d = o.pointee.at - e.at
          j = o.pointee.next
          // Of the two corners the later one moves, so that both pieces come to the same result.
          if simd_length_squared(d) > reach * reach || !before(o.pointee.at, e.at) || simd_dot(e.normal, o.pointee.normal) < 0.99 { continue }
          if simd_dot(e.out, o.pointee.out) > -0.95 || abs(simd_dot(e.along, o.pointee.along)) < 0.99 || simd_dot(d, e.out) < -0.0002 { continue }
          if let known = moves[e.at], !before(o.pointee.at, known) { continue }
          moves[e.at] = o.pointee.at
        }
      } } }
    } }
    if moves.isEmpty { return 0 }
    // Most corners are nowhere near a gap. A small table says so without asking the dictionary.
    var near = [Bool](repeating: false, count: 1 << 16)
    func mark(_ p: SIMD3<Float>) -> Int { Int((p.x.bitPattern &* 0x9e37_79b1 ^ p.y.bitPattern &* 0x85eb_ca77 ^ p.z.bitPattern &* 0xc2b2_ae3d) >> 16) }
    for p in moves.keys { near[mark(p)] = true }
    for k in 0..<n {
      let old = position(UInt32(k))
      if !near[mark(old)] { continue }
      guard var new = moves[old] else { continue }
      for _ in 0..<4 { if let further = moves[new] { new = further } else { break } }
      for x in 0..<3 { positions[k * 3 + x] = new[x] }
    }
    v.source.positions = UnsafeBufferPointer(start: positions, count: n * 3)
    return moves.count
  }

  // MARK: Meshlets

  private struct Scratch {
    var stamp: [UInt32]
    var local: [UInt8]
    var generation: UInt32 = 0
    var keys: [UInt64] = []
    var meshlets: [MeshletGPU] = []
    var vertices: [UInt32] = []
    var triangles: [UInt32] = []
  }

  /// The angle in the ground plane at which most walls of a mesh stand, between 0 and 90 degrees, as cosine and sine.
  ///
  /// The boxes of an acceleration structure follow the axes. Around a long wall that stands at an angle they are huge, all of them overlap,
  /// and rays have to look into each. The campus stands at 28 to 62 degrees, so its chunks are built turned back by this angle, and their
  /// instances turn them forward again. In Matthews Arena that makes the boxes five times smaller.
  private static func wallDirection(_ s: VertexSource, _ index: UnsafePointer<UInt32>, _ parts: [(indexStart: Int, indexCount: Int)]) -> SIMD2<Float> {
    var weights = [Float](repeating: 0, count: 90), sums = weights
    for p in parts {
      let step = max(1, p.indexCount / 3 / 40_000) * 3
      for t in stride(from: p.indexStart, to: p.indexStart + p.indexCount - 2, by: step) {
        let a = s.position(Int(index[t])), e1 = s.position(Int(index[t + 1])) - a, e2 = s.position(Int(index[t + 2])) - a, n = simd_cross(e1, e2), l = simd_length(n)
        if !(l > 1e-5) || abs(n.y) > l * 0.2 { continue }
        var angle = atan2(n.z, n.x) * (180 / .pi)
        angle -= (angle / 90).rounded(.down) * 90
        // Long triangles do the damage.
        let k = min(89, max(0, Int(angle))), w = l * max(simd_length(e1), simd_length(e2))
        weights[k] += w; sums[k] += w * (angle - Float(k))
      }
    }
    // The fullest three degrees, and the average in there.
    var best = -1, most: Float = 0
    for k in 0..<90 { let w = weights[(k + 89) % 90] + weights[k] + weights[(k + 1) % 90]; if w > most { (most, best) = (w, k) } }
    guard best >= 0 else { return SIMD2(1, 0) }
    let below = (best + 89) % 90, above = (best + 1) % 90
    let offset = (sums[best] + sums[below] - weights[below] + sums[above] + weights[above]) / most, angle = (Float(best) + offset) * (.pi / 180)
    return SIMD2(cos(angle), sin(angle))
  }

  /// Builds one mesh, which is a prop, a skin or one section of a chunk.
  /// - Parameter turned: choose the direction in which boxes for rays fit best. Only for meshes in world space.
  func build(_ v: Vertices, lods all: [LodSource], bounds: AABB, skinned: Bool = false, turned: Bool = false) throws -> Result {
    let lods = all.count <= 4 ? all : Array(all[0..<3]) + [all.last!]
    let s = v.source, index = UnsafePointer(v.indices.pointer.assumingMemoryBound(to: UInt32.self)), indexCount = s.indices.count
    var g = MeshGPU()
    g.positions = v.positions.address
    g.attributes = v.attributes.address
    g.indices = v.indices.address
    g.indexCount = UInt32(indexCount)
    g.lodCount = UInt32(lods.count)
    g.boundsMin = bounds.min.tuple
    g.boundsMax = bounds.max.tuple
    var r = Result(gpu: g, blas: [], geometry: [], glow: [], triangles: 0), leaves = 0, falling = 0
    var w = Scratch(stamp: [UInt32](repeating: 0, count: s.vertexCount), local: [UInt8](repeating: 0, count: s.vertexCount))

    withUnsafeMutablePointer(to: &r.gpu.lods) { tuple in
      tuple.withMemoryRebound(to: LodGPU.self, capacity: 4) { out in
        for (l, lod) in lods.enumerated() {
          out[l].maxDistance = lod.maxDistance
          var low = UInt32.max, high: UInt32 = 0
          for c in GeometryClass.allCases {
            let first = w.meshlets.count, geometry = r.geometry.count
            var parts: [(indexStart: Int, indexCount: Int)] = []
            for sub in lod.submeshes {
              let slot = materials.slot(sub.material)
              var kind = materials.geometryClass(slot)
              if skinned { kind = .opaque }   // characters have one pipeline and one acceleration structure
              if kind != c { continue }
              if kind == .alpha { leaves += 1; if materials.flags(slot).contains(.seasonal) { falling += 1 } }
              let start = max(0, min(sub.indexOffset, indexCount)), count = min(sub.indexCount, indexCount - start) / 3 * 3
              if count <= 0 { continue }
              Self.meshlets(s, index + start, count / 3, UInt16(slot), flat: c != .opaque, &w)
              parts.append((start, count))
              r.geometry.append(RTGeometry(indexStart: UInt32(start), material: UInt32(slot)))
              r.triangles += l == 0 ? count / 3 : 0
              if skinned { for k in start..<start + count { low = min(low, index[k]); high = max(high, index[k]) } }
              if l == 0, materials.flags(slot).contains(.light) {
                let e = materials.emissive(slot)
                for t in stride(from: start, to: start + count, by: 3) {
                  let a = s.position(Int(index[t])), b = s.position(Int(index[t + 1])), d = s.position(Int(index[t + 2]))
                  let n = simd_cross(b - a, d - a), area = simd_length(n) * 0.5
                  if area > 1e-6 { r.glow.append(GlowingTriangle(center: (a + b + d) / 3, normal: n / (area * 2), corners: (a, b, d), area: area, emission: e)) }
                }
              }
            }
            let count = w.meshlets.count - first
            withUnsafeMutablePointer(to: &out[l].start) { $0.withMemoryRebound(to: UInt32.self, capacity: 3) { $0[c.rawValue] = UInt32(first) } }
            withUnsafeMutablePointer(to: &out[l].count) { $0.withMemoryRebound(to: UInt32.self, capacity: 3) { $0[c.rawValue] = UInt32(count) } }
            // Relative for now. SceneStore adds the start of this mesh in the global table.
            withUnsafeMutablePointer(to: &out[l].rtGeometry) { $0.withMemoryRebound(to: UInt32.self, capacity: 3) { $0[c.rawValue] = UInt32(geometry) } }
            if !parts.isEmpty { r.blas.append(BLASRequest(lod: l, geometry: c, parts: parts, positions: v.positionRange, indices: v.indices.address)) }
          }
          if skinned && low <= high { out[l].vertexStart = low; out[l].vertexCount = high - low + 1 }
        }
      }
    }

    func store<T>(_ a: [T]) throws -> UInt64 {
      let b = try arena.allocate(a.count * MemoryLayout<T>.stride)
      a.withUnsafeBytes { if let p = $0.baseAddress { b.pointer.copyMemory(from: p, byteCount: $0.count) } }
      return b.address
    }
    r.gpu.flags = leaves > 0 && falling == leaves ? 1 : 0
    if turned, let first = r.blas.first {
      let t = Self.wallDirection(s, index, first.parts)
      r.gpu.rayTurn = t
      let matrix = try store([t.x, 0, -t.y, 0, 1, 0, t.y, 0, t.x, 0, 0, 0] as [Float])
      for i in r.blas.indices { r.blas[i].transform = matrix }
    }
    r.gpu.meshlets = try store(w.meshlets)
    r.gpu.meshletVertices = try store(w.vertices)
    r.gpu.meshletTriangles = try store(w.triangles)
    return r
  }

  @inline(__always) private static func spread(_ x: UInt32) -> UInt64 {
    var v = UInt64(x & 0x3ff)
    v = (v | v << 16) & 0x0300_00ff
    v = (v | v << 8) & 0x0300_f00f
    v = (v | v << 4) & 0x030c_30c3
    return (v | v << 2) & 0x0924_9249
  }

  /// Sorts triangles by facing direction and position, then fills meshlets in that order.
  private static func meshlets(_ s: VertexSource, _ index: UnsafePointer<UInt32>, _ count: Int, _ material: UInt16, flat: Bool, _ w: inout Scratch) {
    var box = AABB.empty
    for k in 0..<count * 3 { box.grow(s.position(Int(index[k]))) }
    let scale = 1023 / simd_max(box.max - box.min, SIMD3(repeating: 1e-4)), split = count > 256 && !flat
    w.keys.removeAll(keepingCapacity: true)
    w.keys.reserveCapacity(count)
    for t in 0..<count {
      let a = s.position(Int(index[t * 3])), b = s.position(Int(index[t * 3 + 1])), c = s.position(Int(index[t * 3 + 2]))
      let q = SIMD3<UInt32>(simd_clamp(((a + b + c) / 3 - box.min) * scale, SIMD3(), SIMD3(repeating: 1023)))
      var key = spread(q.x) | spread(q.y) << 1 | spread(q.z) << 2
      if split {
        let n = simd_cross(b - a, c - a), m = simd_abs(n)
        let axis: UInt64 = m.y >= m.x && m.y >= m.z ? (n.y < 0 ? 1 : 0) : m.x >= m.z ? (n.x < 0 ? 3 : 2) : (n.z < 0 ? 5 : 4)
        key |= axis << 30
      }
      w.keys.append(key << 31 | UInt64(t))
    }
    if count > 124 { w.keys.sort() }

    w.stamp.withUnsafeMutableBufferPointer { stamp in
      w.local.withUnsafeMutableBufferPointer { local in
        var m = MeshletGPU(), vertexCount = 0, triangleCount = 0
        func begin() {
          w.generation += 1
          m = MeshletGPU()
          m.material = material
          m.vertexStart = UInt32(w.vertices.count)
          m.triangleStart = UInt32(w.triangles.count)
          vertexCount = 0
          triangleCount = 0
        }
        func finish() {
          if triangleCount == 0 { return }
          m.vertexCount = UInt8(vertexCount)
          m.triangleCount = UInt8(triangleCount)
          bound(s, w.vertices, w.triangles, flat: flat, &m)
          w.meshlets.append(m)
        }
        begin()
        for key in w.keys {
          let t = Int(key & 0x7fff_ffff) * 3
          let i = (Int(index[t]), Int(index[t + 1]), Int(index[t + 2]))
          if i.0 == i.1 || i.1 == i.2 || i.0 == i.2 { continue }
          let new = (stamp[i.0] != w.generation ? 1 : 0) + (stamp[i.1] != w.generation ? 1 : 0) + (stamp[i.2] != w.generation ? 1 : 0)
          if vertexCount + new > 64 || triangleCount == 124 { finish(); begin() }
          @inline(__always) func corner(_ v: Int) -> UInt32 {
            if stamp[v] != w.generation {
              stamp[v] = w.generation
              local[v] = UInt8(vertexCount)
              vertexCount += 1
              w.vertices.append(UInt32(v))
            }
            return UInt32(local[v])
          }
          let a = corner(i.0), b = corner(i.1), c = corner(i.2)
          w.triangles.append(a | b << 8 | c << 16)
          triangleCount += 1
        }
        finish()
      }
    }
  }

  /// Bounding sphere, and the cone of directions from which every triangle faces away.
  private static func bound(_ s: VertexSource, _ vertices: [UInt32], _ triangles: [UInt32], flat: Bool, _ m: inout MeshletGPU) {
    let first = Int(m.vertexStart), n = Int(m.vertexCount), t0 = Int(m.triangleStart), count = Int(m.triangleCount)
    var box = AABB.empty
    for k in first..<first + n { box.grow(s.position(Int(vertices[k]))) }
    let c = box.center
    var r2: Float = 0
    for k in first..<first + n { r2 = max(r2, simd_distance_squared(c, s.position(Int(vertices[k])))) }
    m.center = c.tuple
    m.radius = r2.squareRoot()
    if flat { return }
    func normal(_ t: UInt32) -> SIMD3<Float> {
      let a = s.position(Int(vertices[first + Int(t & 255)])), b = s.position(Int(vertices[first + Int(t >> 8 & 255)])), c = s.position(Int(vertices[first + Int(t >> 16 & 255)]))
      let n = simd_cross(b - a, c - a), l = simd_length(n)
      return l > 1e-12 ? n / l : SIMD3()
    }
    var axis = SIMD3<Float>()
    for k in t0..<t0 + count { axis += normal(triangles[k]) }
    let l = simd_length(axis)
    if l < 1e-4 { return }
    axis /= l
    var least: Float = 1
    for k in t0..<t0 + count { let n = normal(triangles[k]); if n != SIMD3() { least = min(least, simd_dot(n, axis)) } }
    if least <= 0.12 { return }
    let q = SIMD3<Int8>(axis * 127, rounding: .toNearestOrAwayFromZero)
    // The stored axis is rounded, so widen the cone by the error.
    let error = simd_length(axis - SIMD3<Float>(q) / 127), cutoff = (1 - least * least).squareRoot() + error
    m.cone = SIMD4(q.x, q.y, q.z, Int8(min(127, (cutoff * 127).rounded(.up) + 1)))
  }
}

private extension Int {
  var nextPowerOfTwo: Int { self <= 1 ? 1 : 1 << (Int.bitWidth - (self - 1).leadingZeroBitCount) }
}
