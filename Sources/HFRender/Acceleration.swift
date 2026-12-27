import Foundation
import HFCore
import Metal

extension MTL4BufferRange {
  init(_ b: any MTLBuffer, offset: Int = 0, length: Int? = nil) {
    self.init(bufferAddress: b.gpuAddress + UInt64(offset), length: UInt64(length ?? b.length - offset))
  }
}

/// Builds bottom-level acceleration structures in batches and keeps the compacted copies in a few heaps.
final class AccelerationStore: @unchecked Sendable {
  private let gpu: GPU
  private var heap: (any MTLHeap)?
  private var heapOffset = 0
  /// Every structure that was handed out. Instances name them by a small number, and as soon as an object is gone Metal gives its number
  /// to the next one. Rays would then run into something else, or into memory that is not theirs.
  private var kept: [any MTLAccelerationStructure] = []
  private(set) var bytes = 0

  init(_ gpu: GPU) { self.gpu = gpu }

  static func descriptor(_ r: BLASRequest, refit: Bool) -> MTL4PrimitiveAccelerationStructureDescriptor {
    let d = MTL4PrimitiveAccelerationStructureDescriptor()
    d.geometryDescriptors = r.parts.map { part in
      let g = MTL4AccelerationStructureTriangleGeometryDescriptor()
      g.vertexFormat = .float3
      g.vertexStride = 12
      g.triangleCount = part.indexCount / 3 * max(r.pieces, 1)
      g.opaque = true
      if r.pieces > 0 { g.vertexBuffer = MTL4BufferRange(bufferAddress: r.positions.bufferAddress + UInt64(part.indexStart * r.pieces * 12), length: UInt64(part.indexCount * r.pieces * 12)) } else {
        g.vertexBuffer = r.positions
        g.indexBuffer = MTL4BufferRange(bufferAddress: r.indices + UInt64(part.indexStart * 4), length: UInt64(part.indexCount * 4))
        g.indexType = .uint32
      }
      if r.transform != 0 { g.transformationMatrixBuffer = MTL4BufferRange(bufferAddress: r.transform, length: 48) }
      return g
    }
    d.usage = refit ? .refit : .preferFastIntersection
    return d
  }

  private func place(_ size: Int) throws -> any MTLAccelerationStructure {
    let need = gpu.device.heapAccelerationStructureSizeAndAlign(size: size)
    var start = (heapOffset + need.align - 1) / need.align * need.align
    if heap == nil || start + need.size > heap!.size {
      heap = try makeHeap(max(64 << 20, need.size), "acceleration structures")
      start = 0
    }
    heapOffset = start + need.size
    bytes += need.size
    guard let a = heap!.makeAccelerationStructure(size: size, offset: start) else { throw RenderError.resource("acceleration structure") }
    a.label = "mesh for rays"
    return a
  }

  private func makeHeap(_ size: Int, _ label: String) throws -> any MTLHeap {
    let d = MTLHeapDescriptor()
    d.type = .placement
    d.storageMode = .private
    d.size = size
    guard let h = gpu.device.makeHeap(descriptor: d) else { throw RenderError.resource(label) }
    h.label = label
    gpu.scene.add(h)
    return h
  }

  func build(_ requests: [BLASRequest], refit: Bool = false, progress: (Float) -> Void = { _ in }) throws -> [any MTLAccelerationStructure] {
    var out: [any MTLAccelerationStructure] = []
    out.reserveCapacity(requests.count)
    var next = 0
    while next < requests.count {
      // Collect a batch that fits a temporary heap.
      var batch: [(d: MTL4PrimitiveAccelerationStructureDescriptor, sizes: MTLAccelerationStructureSizes, offset: Int)] = [], total = 0, first = next
      while next < requests.count, batch.count < 4096, total < 160 << 20 {
        let d = Self.descriptor(requests[next], refit: refit), s = gpu.device.accelerationStructureSizes(descriptor: d)
        let need = gpu.device.heapAccelerationStructureSizeAndAlign(size: s.accelerationStructureSize)
        let start = (total + need.align - 1) / need.align * need.align
        batch.append((d, s, start))
        total = start + need.size
        next += 1
      }
      first = next - batch.count
      let temporary = try makeHeap(total, "acceleration structure build")
      let scratch = try gpu.buffer(max(32 << 20, batch.map(\.sizes.buildScratchBufferSize).max()! + 256), "build scratch", .storageModePrivate, in: gpu.scene)
      let sizes = try gpu.buffer(batch.count * 8, "compacted sizes", in: gpu.scene)
      defer { gpu.scene.remove([temporary, scratch, sizes], idle: true) }
      let large = try batch.map { b -> any MTLAccelerationStructure in
        guard let a = temporary.makeAccelerationStructure(size: b.sizes.accelerationStructureSize, offset: b.offset) else { throw RenderError.resource("acceleration structure") }
        a.label = "draft"
        return a
      }
      if Residency.keepsEverything { kept += large }
      try gpu.run("build acceleration structures") { e in
        var used = 0
        for (i, b) in batch.enumerated() {
          let need = (b.sizes.buildScratchBufferSize + 255) & ~255
          if used + need > scratch.length { e.barrier(afterEncoderStages: .accelerationStructure, beforeEncoderStages: .accelerationStructure); used = 0 }
          e.build(destinationAccelerationStructure: large[i], descriptor: b.d, scratchBuffer: MTL4BufferRange(scratch, offset: used, length: need))
          used += need
        }
        e.barrier(afterEncoderStages: .accelerationStructure, beforeEncoderStages: .accelerationStructure)
        for i in batch.indices { e.writeCompactedSize(sourceAccelerationStructure: large[i], destinationBuffer: MTL4BufferRange(sizes, offset: i * 8, length: 8)) }
      }
      let compacted = sizes.contents().bindMemory(to: UInt64.self, capacity: batch.count)
      let small = try batch.indices.map { try place(Int(compacted[$0])) }
      try gpu.run("compact acceleration structures") { e in
        for i in batch.indices { e.copyAndCompact(sourceAccelerationStructure: large[i], destinationAccelerationStructure: small[i]) }
      }
      out += small
      kept += small
      progress(Float(first + batch.count) / Float(requests.count))
    }
    return out
  }
}

/// The scene that rays see, rebuilt every frame from instances that the GPU writes.
final class TopLevelStructure {
  let structure: any MTLAccelerationStructure
  let instances: any MTLBuffer
  private let descriptor: MTL4AccelerationStructureDescriptor
  private let scratch: any MTLBuffer
  var bytes: Int { structure.size + instances.length + scratch.length }

  /// - Parameter counter: address of a u32 with the number of instances, or nil to build exactly `capacity`.
  init(_ gpu: GPU, capacity: Int, counter: UInt64?, fast: Bool = true) throws {
    // The build keeps to the count. Apple's shader validation does not: it checks 32 times as many rows as `maxInstanceCount`, runs out of
    // the buffer, and calls what it finds there a structure that is not resident. While it is on, those rows exist and are zero.
    instances = try gpu.buffer(capacity * RayInstance.stride * (Residency.keepsEverything ? 32 : 1), "ray instances")
    let range = MTL4BufferRange(instances, length: capacity * RayInstance.stride)
    if let counter {
      let d = MTL4IndirectInstanceAccelerationStructureDescriptor()
      d.maxInstanceCount = capacity
      d.instanceCountBuffer = MTL4BufferRange(bufferAddress: counter, length: 4)
      d.instanceDescriptorBuffer = range
      d.instanceDescriptorType = .indirect
      d.instanceDescriptorStride = RayInstance.stride
      if fast { d.usage = .preferFastBuild }
      descriptor = d
    } else {
      let d = MTL4InstanceAccelerationStructureDescriptor()
      d.instanceCount = capacity
      d.instanceDescriptorBuffer = range
      d.instanceDescriptorType = .indirect
      d.instanceDescriptorStride = RayInstance.stride
      descriptor = d
    }
    let s = gpu.device.accelerationStructureSizes(descriptor: descriptor)
    guard let a = gpu.device.makeAccelerationStructure(size: s.accelerationStructureSize) else { throw RenderError.resource("top level structure") }
    structure = a
    a.label = counter == nil ? "world for baking" : "scene for rays"
    gpu.targets.add(a)
    scratch = try gpu.buffer(s.buildScratchBufferSize, "top level scratch", .storageModePrivate)
  }

  func encode(_ e: any MTL4ComputeCommandEncoder) {
    e.build(destinationAccelerationStructure: structure, descriptor: descriptor, scratchBuffer: MTL4BufferRange(scratch))
  }

  func release(_ gpu: GPU) { gpu.targets.remove([structure, instances, scratch], idle: true) }
}
