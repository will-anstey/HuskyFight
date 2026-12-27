import Foundation
import HFCore
import Metal
import simd

/// Poses all characters on the GPU before anything is drawn, now and as they were in the previous frame. Those near enough to cast
/// shadows or to show in a mirror also get an acceleration structure, refitted in every frame.
final class SkinningPass {
  /// A structure addresses its vertices from the start of the mesh, which lies before the ones that are written here.
  private static let headroom = 100_000, maxVertices = 700_000
  static let rows = headroom + maxVertices
  /// Rays do not see characters that are farther away. Their shadows are a few pixels by then.
  private static let rayDistance: Float = 90
  /// So many people can be seen in full detail. In a crowd those behind them change to simpler models sooner.
  private static let closest = 8

  private struct Constants {
    var positions: UInt64, attributes: UInt64, influences: UInt64, palette: UInt64, prevPalette: UInt64
    var outPositions: UInt64, outPrevPositions: UInt64, outFrames: UInt64
    var first: UInt32, count: UInt32, pad = SIMD2<UInt32>()
  }
  private struct Key: Hashable { var mesh: Int, lod: Int }
  private final class Body {
    let structure: any MTLAccelerationStructure
    let descriptor: MTL4PrimitiveAccelerationStructureDescriptor
    let scratch: Int
    init(_ s: any MTLAccelerationStructure, _ d: MTL4PrimitiveAccelerationStructureDescriptor, scratch: Int) { (structure, descriptor, self.scratch) = (s, d, scratch) }
  }
  private struct Pool { var bodies: [Body] = []; var taken = 0 }
  private struct Job { var constants: UInt64; var count: Int; var body: Body?; var template: (any MTLAccelerationStructure)?; var scratch: Int }

  private let gpu: GPU
  private let pipeline: any MTLComputePipelineState
  let positions, prevPositions, frames: any MTLBuffer
  private var scratch: any MTLBuffer
  private var pools: [Key: Pool] = [:]
  private var jobs: [Job] = []
  private var order: [(distance: Float, index: Int)] = []
  private var oldPalettes: [simd_float4x4] = [], oldRanges: [UInt32: (offset: Int, count: Int)] = [:]
  private var bodyBytes = 0
  private(set) var vertices = 0

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    self.gpu = gpu
    pipeline = try shaders.compute("skinVertices", ["Skinning"])
    let n = Self.rows
    positions = try gpu.buffer(n * 12, "posed positions", .storageModePrivate)
    prevPositions = try gpu.buffer(n * 12, "posed positions before", .storageModePrivate)
    frames = try gpu.buffer(n * 8, "posed normals", .storageModePrivate)
    scratch = try gpu.buffer(4 << 20, "refit scratch", .storageModePrivate)
  }

  /// Memory of the characters' acceleration structures.
  var bytes: Int { bodyBytes + scratch.length }

  /// Prepares this frame's characters and hands over an instance for each of them.
  /// - Parameter mesh: finds the mesh of a skin.
  func gather(_ frame: RenderFrame, _ e: FrameEncoder, scene: SceneStore, lodScale: Float, cut: Bool, mesh: (String) -> Int?, append: (InstanceGPU) -> Bool) {
    jobs.removeAll(keepingCapacity: true)
    order.removeAll(keepingCapacity: true)
    for k in pools.keys { pools[k]!.taken = 0 }
    let camera = frame.camera.position
    for (i, c) in frame.characters.enumerated() where c.visibility > 0 { order.append((c.bounds.distance(to: camera) * lodScale, i)) }
    order.sort { $0.distance < $1.distance }

    var next = Self.headroom, scratchUsed = 0, grew = false
    for (rank, (distance, i)) in order.enumerated() {
      let c = frame.characters[i], n = c.jointCount, reach = distance * (1 + 0.1 * Float(max(0, rank - Self.closest)))
      guard n > 0, c.paletteOffset >= 0, c.paletteOffset + n <= frame.palettes.count, let m = mesh(c.skin), let skin = scene.info(m).skin, !skin.lods.isEmpty else { continue }
      let level = skin.lods.firstIndex { reach < $0.maxDistance } ?? skin.lods.count - 1, lod = skin.lods[level]
      guard lod.vertexCount > 0, lod.vertexStart <= Self.headroom, next + lod.vertexCount <= Self.rows,
        let palette = e.allocate(n * 6, of: SIMD4<Float>.self) else { continue }
      let old = cut ? nil : oldRanges[c.id].flatMap { $0.count == n ? $0.offset : nil }
      for j in 0..<n {
        let now = frame.palettes[c.paletteOffset + j].affineRows, before = old.map { oldPalettes[$0 + j].affineRows } ?? now, k = j * 3, p = (n + j) * 3
        (palette.pointer[k], palette.pointer[k + 1], palette.pointer[k + 2]) = now
        (palette.pointer[p], palette.pointer[p + 1], palette.pointer[p + 2]) = before
      }
      let constants = Constants(positions: skin.positions, attributes: skin.attributes, influences: skin.influences, palette: palette.address, prevPalette: palette.address + UInt64(n * 48),
                                outPositions: positions.gpuAddress + UInt64(next * 12), outPrevPositions: prevPositions.gpuAddress + UInt64(next * 12), outFrames: frames.gpuAddress + UInt64(next * 8),
                                first: UInt32(lod.vertexStart), count: UInt32(lod.vertexCount))
      var job = Job(constants: e.constants(constants), count: lod.vertexCount, scratch: scratchUsed)

      var g = InstanceGPU()
      g.rows = (SIMD4(c.bounds.center, 0), SIMD4(c.bounds.extent, 0), .zero)
      g.prevRows = g.rows
      g.mesh = UInt32(m)
      g.vertexStart = UInt32(next)
      g.hitFlash = Float16(min(max(c.hitFlash, 0), 1))
      g.flags = InstanceGPU.skinned | InstanceGPU.moving | UInt32(level) << InstanceGPU.lodShift
      g.flags |= c.presence < 1 ? InstanceGPU.thinned(to: min(c.presence, c.visibility)) : UInt32(min(max(c.visibility, 0), 1) * 255) << InstanceGPU.visibilityShift
      if distance < Self.rayDistance, c.visibility > 0.5, let request = lod.request, let template = lod.template, let b = body(Key(mesh: m, lod: level), request, template, &grew) {
        let range = MTL4BufferRange(bufferAddress: positions.gpuAddress + UInt64((next - lod.vertexStart) * 12), length: UInt64((lod.vertexStart + lod.vertexCount) * 12))
        for d in b.descriptor.geometryDescriptors ?? [] { (d as? MTL4AccelerationStructureTriangleGeometryDescriptor)?.vertexBuffer = range }
        g.blas = unsafeBitCast(b.structure.gpuResourceID, to: UInt64.self)
        (job.body, job.template) = (b, template)
        scratchUsed += b.scratch
      }
      if !append(g) { break }
      jobs.append(job)
      next += lod.vertexCount
    }
    vertices = next - Self.headroom
    if scratchUsed > scratch.length, let larger = try? gpu.buffer(scratchUsed * 3 / 2, "refit scratch", .storageModePrivate) {
      gpu.targets.remove([scratch])
      scratch = larger
      grew = true
    }
    if grew { gpu.targets.commit() }

    // Remember the pose for the motion vectors of the next frame. The game may reuse its array, so this is a copy.
    oldPalettes.removeAll(keepingCapacity: true)
    oldPalettes.append(contentsOf: frame.palettes)
    oldRanges.removeAll(keepingCapacity: true)
    for c in frame.characters where c.paletteOffset >= 0 && c.paletteOffset + c.jointCount <= frame.palettes.count { oldRanges[c.id] = (c.paletteOffset, c.jointCount) }
  }

  private func body(_ k: Key, _ r: BLASRequest, _ template: any MTLAccelerationStructure, _ grew: inout Bool) -> Body? {
    let used = pools[k]?.taken ?? 0
    if let p = pools[k], used < p.bodies.count { pools[k]!.taken += 1; return p.bodies[used] }
    let d = AccelerationStore.descriptor(r, refit: true), sizes = gpu.device.accelerationStructureSizes(descriptor: d)
    guard let a = gpu.device.makeAccelerationStructure(size: template.size) else { return nil }
    a.label = "posed character"
    gpu.targets.add(a)
    bodyBytes += a.size
    grew = true
    let b = Body(a, d, scratch: (sizes.refitScratchBufferSize + 255) & ~255)
    pools[k, default: Pool()].bodies.append(b)
    pools[k]!.taken += 1
    return b
  }

  func encode(_ e: FrameEncoder) {
    if jobs.isEmpty { return }
    e.pass("skinning")
    for j in jobs { e.dispatch(pipeline, SIMD2(j.count, 1), group: SIMD2(64, 1), constants: j.constants) }
    e.barrier()
  }

  /// Makes the bodies that rays meet follow the pose. That only has to be done before `encodeRayScene`, so it runs while the GPU rasterises:
  /// for 40 people in full detail it takes 2 ms.
  func encodeBodies(_ e: FrameEncoder) {
    if jobs.isEmpty { return }
    for j in jobs {
      guard let b = j.body, let t = j.template, j.scratch + b.scratch <= scratch.length else { continue }
      e.compute.refit(sourceAccelerationStructure: t, descriptor: b.descriptor, destinationAccelerationStructure: b.structure,
                      scratchBuffer: MTL4BufferRange(scratch, offset: j.scratch, length: max(b.scratch, 256)), options: .vertexData)
    }
    e.barrier()
  }
}
