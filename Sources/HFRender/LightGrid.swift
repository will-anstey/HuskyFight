import Foundation
import HFCore
import Metal
import simd

/// Static lights by world cell. A list holds only lights that something inside the cell can see, so rooms do not
/// waste samples on lights behind their walls.
struct LightGrid {
  static let cell = SIMD3<Float>(2.5, 2, 2.5)
  static let maxPerCell = 24

  let cells: any MTLBuffer
  let indices: any MTLBuffer
  let origin: SIMD3<Float>
  let size: SIMD3<Int>

  private struct Pair { var origin: (Float, Float, Float); var light: UInt32 }

  init(_ gpu: GPU, shaders: ShaderLibrary, lights: [LightGPU], lightBuffer: any MTLBuffer, world: any MTLAccelerationStructure) throws {
    var box = AABB.empty
    for l in lights { let p = SIMD3(l.position); box.grow(p - l.range); box.grow(p + l.range) }
    let extent = box.max - box.min
    let n = SIMD3<Int>(max(1, Int((extent.x / Self.cell.x).rounded(.up))), max(1, Int((extent.y / Self.cell.y).rounded(.up))), max(1, Int((extent.z / Self.cell.z).rounded(.up))))
    origin = box.min
    size = n
    let low = box.min

    // All cells within reach of each light.
    struct Candidate { var cell: UInt32; var light: UInt32; var weight: Float }
    let lists = UnsafeMutableBufferPointer<[Candidate]>.allocate(capacity: lights.count)
    lists.initialize(repeating: [])
    defer { lists.deinitialize(); lists.deallocate() }
    nonisolated(unsafe) let out = lists
    DispatchQueue.concurrentPerform(iterations: lights.count) { i in
      let l = lights[i], p = SIMD3(l.position), d = SIMD3(l.direction), r = l.range
      let a = simd_max(SIMD3<Int>((p - r - low) / Self.cell, rounding: .down), SIMD3(0, 0, 0)), b = simd_min(SIMD3<Int>((p + r - low) / Self.cell, rounding: .down), n &- 1)
      let half = simd_length(Self.cell) * 0.5, brightness = max(l.color.0, l.color.1, l.color.2)
      var list: [Candidate] = []
      if a.x > b.x || a.y > b.y || a.z > b.z { return }
      for y in a.y...b.y { for z in a.z...b.z { for x in a.x...b.x {
        let c = low + (SIMD3(Float(x), Float(y), Float(z)) + 0.5) * Self.cell, v = c - p, dist = simd_length(v)
        if dist > r + half { continue }
        if l.kind == 2 && simd_dot(v, d) < -half { continue }
        if l.kind == 1 && dist > half * 2 {
          // Outside the cone, allowing for the size of the cell.
          let angle = acos(simd_clamp(simd_dot(v, d) / dist, -1, 1)), outer = acos(simd_clamp(Float(l.size.x), -1, 1))
          if angle > outer + asin(min(1, half / dist)) { continue }
        }
        list.append(Candidate(cell: UInt32((y * n.z + z) * n.x + x), light: UInt32(i), weight: brightness / max(dist * dist, 0.5)))
      } } }
      out[i] = list
    }
    var candidates: [Candidate] = []
    candidates.reserveCapacity(lists.reduce(0) { $0 + $1.count })
    for l in lists { candidates += l }

    // Which of them survive the walls.
    let pipeline = try shaders.compute("bakeLightCells", ["Loading"]), t = try gpu.argumentTable("light cells", buffers: 8, textures: 1)
    let pairs = try gpu.buffer(candidates.count * MemoryLayout<Pair>.stride, "light pairs"), seen = try gpu.buffer(candidates.count, "light visibility")
    let constants = try gpu.buffer(16, "cell size")
    defer { gpu.targets.remove([pairs, seen, constants], idle: true) }
    constants.contents().storeBytes(of: SIMD4(Self.cell, 0), as: SIMD4<Float>.self)
    let row = pairs.contents().bindMemory(to: Pair.self, capacity: candidates.count)
    for (i, c) in candidates.enumerated() {
      let k = Int(c.cell), x = k % n.x, z = k / n.x % n.z, y = k / (n.x * n.z)
      row[i] = Pair(origin: (low + SIMD3(Float(x), Float(y), Float(z)) * Self.cell).tuple, light: c.light)
    }
    t.setAddress(constants.gpuAddress, index: 0)
    t.setResource(world.gpuResourceID, bufferIndex: 1)
    t.setAddress(pairs.gpuAddress, index: 2)
    t.setAddress(lightBuffer.gpuAddress, index: 3)
    t.setAddress(seen.gpuAddress, index: 4)
    try gpu.run("light cells") { try $0.dispatch(pipeline, t, SIMD3(candidates.count, 1, 1), group: SIMD3(64, 1, 1)) }
    let visible = seen.contents().bindMemory(to: UInt8.self, capacity: candidates.count)

    var byCell: [UInt32: [Candidate]] = [:]
    for (i, c) in candidates.enumerated() where visible[i] != 0 { byCell[c.cell, default: []].append(c) }
    let total = n.x * n.y * n.z
    cells = try gpu.buffer(total * 4, "light grid", in: gpu.scene)
    let table = cells.contents().bindMemory(to: UInt32.self, capacity: total)
    memset(table, 0, total * 4)
    var flat: [UInt32] = []
    for (cell, var list) in byCell {
      list.sort { $0.weight > $1.weight }
      if list.count > Self.maxPerCell { list.removeLast(list.count - Self.maxPerCell) }
      table[Int(cell)] = UInt32(flat.count) << 8 | UInt32(list.count)
      flat += list.map(\.light)
    }
    indices = try gpu.buffer(max(1, flat.count) * 4, "light lists", in: gpu.scene)
    flat.withUnsafeBytes { if let p = $0.baseAddress { indices.contents().copyMemory(from: p, byteCount: $0.count) } }
  }
}
