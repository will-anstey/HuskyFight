import Foundation
import HFCore
import Metal
import simd

/// Barriers that also make results visible. Metal's own versions only put work in order when `visibilityOptions` is left out, and what a
/// pass wrote may then stay in caches where the next one does not find it: rays met half-written scenes, meshlets were missing for a frame.
/// Swift prefers these to Metal's, because they need no default value.
extension MTL4CommandEncoder {
  func barrier(afterQueueStages a: MTLStages, beforeStages b: MTLStages) { barrier(afterQueueStages: a, beforeStages: b, visibilityOptions: .device) }
  func barrier(afterStages a: MTLStages, beforeQueueStages b: MTLStages) { barrier(afterStages: a, beforeQueueStages: b, visibilityOptions: .device) }
  func barrier(afterEncoderStages a: MTLStages, beforeEncoderStages b: MTLStages) { barrier(afterEncoderStages: a, beforeEncoderStages: b, visibilityOptions: .device) }
}

/// Encodes the passes of one frame. Resources are bound by position:
/// buffer 0 is FrameUniforms, 1 is Scene, 2 holds the pass's own constants, and `buffers` follow from 3. Textures start at 0.
///
/// Compute passes share one encoder until a render pass or MetalFX needs its own. Dispatches run at the same time unless there is
/// a `barrier()` between them. Everything that comes after an encoder waits for all of it. With `sideBySide`, passes that do not need each
/// other overlap, see `besideRendering` and `together`.
final class FrameEncoder {
  let gpu: GPU
  private let table: ArgumentTable
  private(set) var commands: any MTL4CommandBuffer
  private var open: (any MTL4ComputeCommandEncoder)?
  private(set) var upload: UploadRing
  var uniforms: UInt64 = 0
  var scene: UInt64 = 0
  let timer: FrameTimer
  /// Why this frame must not go to the GPU, see ShaderInputs.
  private(set) var refusal: String?
  /// The upload memory is full. A shader without its constants would take whatever lies there for addresses, so this frame must not go to
  /// the GPU either.
  private(set) var overflowed = false
  /// Whether passes that do not need each other may run at the same time. Never while they are measured.
  let sideBySide: Bool

  init(_ gpu: GPU, commands: any MTL4CommandBuffer, upload: UploadRing, table: ArgumentTable, timer: FrameTimer, overlapping: Bool) {
    (self.gpu, self.commands, self.upload, self.table, self.timer) = (gpu, commands, upload, table, timer)
    sideBySide = overlapping && !timer.enabled
  }

  // MARK: Memory

  /// Copies a value into this frame's upload memory and returns its GPU address.
  func constants<T>(_ value: T) -> UInt64 {
    if let a = upload.upload(value) { return a }
    overflowed = true
    return 0
  }
  func allocate<T>(_ count: Int, of _: T.Type = T.self) -> (pointer: UnsafeMutablePointer<T>, address: UInt64)? {
    let a = upload.allocate(count, of: T.self)
    if a == nil { overflowed = true }
    return a
  }

  // MARK: Compute

  var compute: any MTL4ComputeCommandEncoder {
    if let open { return open }
    let e = commands.makeComputeCommandEncoder()!
    e.barrier(afterQueueStages: .all, beforeStages: .all)
    e.setArgumentTable(table.raw)
    open = e
    return e
  }

  func endCompute() { open?.endEncoding(); open = nil }

  private static let work: MTLStages = [.dispatch, .blit, .accelerationStructure]

  /// Opens a compute encoder that waits for earlier compute work only, so that it runs beside the render passes that were encoded last.
  /// Does nothing without `sideBySide`.
  func besideRendering() {
    if !sideBySide { return }
    endCompute()
    let e = commands.makeComputeCommandEncoder()!
    e.barrier(afterQueueStages: Self.work, beforeStages: Self.work)
    e.setArgumentTable(table.raw)
    open = e
  }

  /// Runs sequences of steps at the same time. Each step waits for the one before it, and everything after this waits for all of them.
  func together(_ sequences: [(name: String, steps: [() -> Void])]) {
    if !sideBySide {
      for s in sequences { pass(s.name); for step in s.steps { step(); barrier() } }
      return
    }
    for i in 0..<(sequences.map(\.steps.count).max() ?? 0) {
      for s in sequences where i < s.steps.count { s.steps[i]() }
      barrier()
    }
  }

  /// Later dispatches, copies and builds wait for earlier ones.
  func barrier() { open?.barrier(afterEncoderStages: Self.work, beforeEncoderStages: Self.work) }

  /// The same for dispatches only. Copies and builds go on meanwhile.
  func dispatchBarrier() { open?.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch) }

  /// Marks the start of a named pass for the timings. It ends where the next one starts.
  func pass(_ name: String) {
    guard let i = timer.next(name) else { return }
    if let open { open.writeTimestamp(granularity: .precise, counterHeap: timer.heap, index: i) } else { commands.writeTimestamp(counterHeap: timer.heap, index: i) }
  }

  private func bind(textures: [any MTLTexture], buffers: [UInt64], constants: UInt64?) {
    table.forget()
    table.setAddress(uniforms, index: 0)
    table.setAddress(scene, index: 1)
    if let constants { table.setAddress(constants, index: 2) }
    for (i, b) in buffers.enumerated() { table.setAddress(b, index: 3 + i) }
    for (i, t) in textures.enumerated() { table.setTexture(t.gpuResourceID, index: i) }
  }

  /// False when the shader would read something that it did not get. The frame is dropped then, because later passes may rely on this one.
  private func allows(_ p: AnyObject) -> Bool {
    if refusal != nil || overflowed { return false }
    refusal = ShaderInputs.shared.complaint(p, buffers: table.buffers, textures: table.textures) { upload.lengths[table.addresses[$0]] }
    return refusal == nil
  }

  /// Prepares a draw: pipeline and resources. Draw only if this returns true.
  func use(_ p: any MTLRenderPipelineState, in r: any MTL4RenderCommandEncoder, textures: [any MTLTexture] = [], buffers: [UInt64] = [], constants: UInt64? = nil) -> Bool {
    bind(textures: textures, buffers: buffers, constants: constants)
    guard allows(p) else { return false }
    r.setRenderPipelineState(p)
    return true
  }

  /// Runs one thread per element of `size`, which is usually a pixel.
  func dispatch(_ p: any MTLComputePipelineState, _ size: SIMD2<Int>, group: SIMD2<Int> = SIMD2(8, 8), textures: [any MTLTexture] = [], buffers: [UInt64] = [],
                constants: UInt64? = nil) {
    dispatch(p, volume: SIMD3(size.x, size.y, 1), group: SIMD3(group.x, group.y, 1), textures: textures, buffers: buffers, constants: constants)
  }

  /// Like the other `dispatch`, for volumes.
  func dispatch(_ p: any MTLComputePipelineState, volume size: SIMD3<Int>, group: SIMD3<Int> = SIMD3(8, 8, 1), textures: [any MTLTexture] = [], buffers: [UInt64] = [],
                constants: UInt64? = nil) {
    let e = compute
    bind(textures: textures, buffers: buffers, constants: constants)
    guard allows(p), size.min() > 0 else { return }
    e.setComputePipelineState(p)
    e.dispatchThreads(threadsPerGrid: MTLSize(width: size.x, height: size.y, depth: size.z), threadsPerThreadgroup: MTLSize(width: group.x, height: group.y, depth: group.z))
  }

  /// Runs as many threadgroups as three u32 at `arguments` say.
  func dispatch(_ p: any MTLComputePipelineState, indirect arguments: UInt64, group: SIMD2<Int> = SIMD2(64, 1), textures: [any MTLTexture] = [], buffers: [UInt64] = [],
                constants: UInt64? = nil) {
    let e = compute
    bind(textures: textures, buffers: buffers, constants: constants)
    guard allows(p) else { return }
    e.setComputePipelineState(p)
    e.dispatchThreadgroups(indirectBuffer: arguments, threadsPerThreadgroup: MTLSize(width: group.x, height: group.y, depth: 1))
  }

  // MARK: Rendering

  /// Opens a render pass. The argument table is shared with compute: call `use` before each draw.
  func render(_ d: MTL4RenderPassDescriptor, _ label: String, after: MTLStages = .all, _ body: (any MTL4RenderCommandEncoder) -> Void) {
    endCompute()
    guard let e = commands.makeRenderCommandEncoder(descriptor: d, options: []) else { log.fault("render pass \(label) failed"); return }
    e.label = label
    e.barrier(afterQueueStages: after, beforeStages: .all)
    e.setArgumentTable(table.raw, stages: [.vertex, .fragment, .object, .mesh])
    body(e)
    e.endEncoding()
  }

  /// For encoders that Metal makes itself, such as MetalFX. They do not wait for anything on their own.
  func external(_ body: (any MTL4CommandBuffer) -> Void) {
    compute.barrier(afterStages: .all, beforeQueueStages: .all)
    endCompute()
    body(commands)
  }
}

/// GPU timestamps: always for the whole frame, and by pass if somebody asks, because those split encoders and cost a little.
final class FrameTimer: @unchecked Sendable {
  static let capacity = 64
  /// The first entries are the start and end of the three command buffers of a frame, and of the interpolation inside the first one.
  enum Mark: Int { case main, first, second, between }
  private static let first = 8
  let heap: any MTL4CounterHeap
  private let frequency: Double
  private var names: [String] = []
  var enabled = false

  init(_ gpu: GPU) throws {
    let d = MTL4CounterHeapDescriptor()
    d.type = .timestamp
    d.count = Self.capacity
    heap = try gpu.device.makeCounterHeap(descriptor: d)
    frequency = Double(gpu.device.queryTimestampFrequency())
  }

  func begin() { names.removeAll(keepingCapacity: true); heap.invalidateCounterRange(0..<Self.capacity) }
  func start(_ m: Mark, _ c: any MTL4CommandBuffer) { c.writeTimestamp(counterHeap: heap, index: m.rawValue * 2) }
  func end(_ m: Mark, _ c: any MTL4CommandBuffer) { c.writeTimestamp(counterHeap: heap, index: m.rawValue * 2 + 1) }
  func start(_ m: Mark, _ c: any MTL4ComputeCommandEncoder) { c.writeTimestamp(granularity: .precise, counterHeap: heap, index: m.rawValue * 2) }
  func end(_ m: Mark, _ c: any MTL4ComputeCommandEncoder) { c.writeTimestamp(granularity: .precise, counterHeap: heap, index: m.rawValue * 2 + 1) }

  func next(_ name: String) -> Int? {
    if !enabled || names.count + Self.first >= Self.capacity { return nil }
    names.append(name)
    return names.count - 1 + Self.first
  }

  /// Milliseconds in total, by pass, and what only the picture in between cost, of the frame that used this timer. Call when the GPU has finished it.
  func resolve() -> (total: Double, extra: Double, passes: [String: Double]) {
    guard let data = try? heap.resolveCounterRange(0..<Self.first + names.count) else { return (0, 0, [:]) }
    let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }, ms = 1000 / frequency
    func span(_ a: Int, _ b: Int) -> Double { b < t.count && t[a] != 0 && t[b] >= t[a] ? Double(t[b] - t[a]) * ms : 0 }
    var out: [String: Double] = [:]
    for i in names.indices.dropLast() where names[i] != "end" { out[names[i], default: 0] += span(Self.first + i, Self.first + i + 1) }
    return (span(0, 1) + span(2, 3) + span(4, 5), span(4, 5) + span(6, 7), out)
  }
}
