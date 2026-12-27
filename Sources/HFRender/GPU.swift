import Foundation
import HFCore
import Metal

public enum RenderError: Error, CustomStringConvertible {
  case unsupported(String), resource(String), shader(String)
  public var description: String {
    switch self {
    case .unsupported(let s): "this Mac cannot run the renderer: \(s)"
    case .resource(let s): "could not create \(s)"
    case .shader(let s): "shader error: \(s)"
    }
  }
}

/// Things that are missing or broken in the assets. Each is logged once, and tools can list them.
final class Problems: @unchecked Sendable {
  static let shared = Problems()
  private let lines = Locked<(order: [String], seen: Set<String>)>(([], []))
  var all: [String] { lines.withLock { $0.order } }
  func report(_ s: String) {
    if lines.withLock({ l in let new = l.seen.insert(s).inserted; if new { l.order.append(s) }; return new }) { log.error("\(s, privacy: .public)") }
  }
}

/// State behind a lock. Unlike Mutex it may hold Metal objects, which are safe to share but not marked Sendable.
final class Locked<State>: @unchecked Sendable {
  private var state: State
  private let lock = NSLock()

  init(_ state: State) { self.state = state }

  func withLock<R>(_ body: (inout State) throws -> R) rethrows -> R {
    lock.lock()
    defer { lock.unlock() }
    return try body(&state)
  }
}

/// A residency set that several threads may change, and the last owner of everything that leaves it.
final class Residency: @unchecked Sendable {
  let set: any MTLResidencySet
  private let work: GPUWork?
  private let lock = NSLock()
  private var leaving = Releases<[any MTLAllocation]>()
  /// Apple's shader validation keeps looking at heaps after they left the set, so they must not go away while it is on. It also takes a
  /// new acceleration structure for an old one that had the same number, so numbers must not be used twice.
  static let keepsEverything = ProcessInfo.processInfo.environment["MTL_SHADER_VALIDATION"] == "1"
  private var retired: [any MTLAllocation] = []

  /// - Parameter work: everything that may use the memory. Nil for tools that wait for the GPU before they change anything.
  init(_ device: any MTLDevice, _ work: GPUWork?, _ label: String) throws {
    self.work = work
    let d = MTLResidencySetDescriptor()
    d.label = label
    d.initialCapacity = 1024
    set = try device.makeResidencySet(descriptor: d)
    // From now on each `commit` brings what is new into memory: bit by bit while a world loads, and not all of it before the first picture.
    set.requestResidency()
  }

  func add(_ a: any MTLAllocation) { lock.withLock { set.addAllocation(a) } }

  /// Takes memory out as soon as the GPU is done with everything that may use it.
  /// - Parameter idle: only work uses it that has been handed over, like that of `GPU.run`, and not the frame that is being encoded
  func remove(_ list: [any MTLAllocation], idle: Bool = false) { lock.withLock { leaving.keep(list, after: idle ? work?.latest ?? 0 : nil); release() } }

  /// Makes changes visible to the GPU.
  func commit() { lock.withLock { release(); set.commit() } }

  /// Call when a new frame begins, before anything of it is encoded. Frees what earlier frames left behind and the GPU no longer needs.
  func nextFrame() { lock.withLock { leaving.seal(work?.latest ?? 0); if release() { set.commit() } } }

  /// Frees nothing more, see `Renderer.failure`.
  func stop() { lock.withLock { leaving.stop() } }

  @discardableResult
  private func release() -> Bool {
    let free = leaving.take(done: work?.done ?? 0)
    for list in free { for a in list { set.removeAllocation(a) }; if Self.keepsEverything { retired += list } }
    return !free.isEmpty
  }
}

/// The Metal 4 objects that all passes share, and a blocking path for work at load time.
final class GPU: @unchecked Sendable {
  static let framesInFlight = 2

  let device: any MTLDevice
  let work: GPUWork
  var queue: any MTL4CommandQueue { work.queue }
  let compiler: any MTL4Compiler
  /// World data. Changes only when something is loaded.
  let scene: Residency
  /// Render targets and per-frame buffers.
  let targets: Residency
  private let lock = Locked(())
  private let oneShot: (allocator: any MTL4CommandAllocator, buffer: any MTL4CommandBuffer)
  private var oneShotNumber: UInt64 = 0
  /// Something small to write to, see `settle`.
  private let touched: any MTLBuffer

  init(device: any MTLDevice) throws {
    guard device.supportsFamily(.metal4), device.supportsFamily(.apple9) else { throw RenderError.unsupported("\(device.name) lacks Metal 4 mesh shading or ray tracing") }
    self.device = device
    guard let a = device.makeCommandAllocator(), let b = device.makeCommandBuffer(), let t = device.makeBuffer(length: 256, options: .storageModePrivate) else {
      throw RenderError.resource("command buffer")
    }
    oneShot = (a, b)
    touched = t
    work = try GPUWork(device)
    compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
    scene = try Residency(device, work, "scene")
    targets = try Residency(device, work, "targets")
    targets.add(t)
    queue.addResidencySets([scene.set, targets.set])
  }

  // MARK: Resources

  func buffer(_ length: Int, _ label: String, _ options: MTLResourceOptions = .storageModeShared, in set: Residency? = nil) throws -> any MTLBuffer {
    guard let b = device.makeBuffer(length: max(length, 16), options: options) else { throw RenderError.resource("\(label) (\(length >> 20) MB)") }
    b.label = label
    (set ?? targets).add(b)
    return b
  }

  func texture(_ label: String, _ format: MTLPixelFormat, _ width: Int, _ height: Int, mips: Int = 1, usage: MTLTextureUsage = [.shaderRead, .shaderWrite],
               storage: MTLStorageMode = .private, in set: Residency? = nil) throws -> any MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: max(width, 1), height: max(height, 1), mipmapped: false)
    d.mipmapLevelCount = mips
    d.usage = usage
    d.storageMode = storage
    guard let t = device.makeTexture(descriptor: d) else { throw RenderError.resource(label) }
    t.label = label
    (set ?? targets).add(t)
    return t
  }

  /// One view for each mip, for shaders that write them.
  func mipViews(_ t: any MTLTexture) throws -> [any MTLTexture] {
    try (0..<t.mipmapLevelCount).map {
      guard let v = t.makeTextureView(pixelFormat: t.pixelFormat, textureType: .type2D, levels: $0..<$0 + 1, slices: 0..<1) else { throw RenderError.resource("mip view") }
      return v
    }
  }

  func argumentTable(_ label: String, buffers: Int = 24, textures: Int = 32) throws -> ArgumentTable {
    let d = MTL4ArgumentTableDescriptor()
    d.label = label
    d.maxBufferBindCount = buffers
    d.maxTextureBindCount = textures
    return ArgumentTable(try device.makeArgumentTable(descriptor: d), buffers: buffers)
  }

  /// All pipelines are made here, so that ShaderInputs knows what they read.
  func pipeline(_ d: MTL4ComputePipelineDescriptor) throws -> any MTLComputePipelineState {
    ShaderInputs.ask(d)
    let p = try compiler.makeComputePipelineState(descriptor: d)
    ShaderInputs.shared.learn(p)
    return p
  }
  func renderPipeline(_ d: MTL4PipelineDescriptor) throws -> any MTLRenderPipelineState {
    ShaderInputs.ask(d)
    let p = try compiler.makeRenderPipelineState(descriptor: d)
    ShaderInputs.shared.learn(p)
    return p
  }

  /// Encodes compute work, submits it and waits. For loading only. Callable from any thread.
  func run(_ label: String, seconds: Double = 60, _ body: (any MTL4ComputeCommandEncoder) throws -> Void) throws {
    try lock.withLock { _ in
      // Should the last job have taken too long, then the GPU may still read its commands.
      if work.done < oneShotNumber { throw RenderError.resource("\(label): the GPU is still busy with an earlier job") }
      scene.commit()
      targets.commit()
      oneShot.allocator.reset()
      oneShot.buffer.beginCommandBuffer(allocator: oneShot.allocator)
      guard let e = oneShot.buffer.makeComputeCommandEncoder() else { throw RenderError.resource("encoder") }
      e.label = label
      e.barrier(afterQueueStages: .all, beforeStages: .all)
      do { try body(e) } catch { e.endEncoding(); oneShot.buffer.endCommandBuffer(); throw error }
      e.endEncoding()
      oneShot.buffer.endCommandBuffer()
      let failure = Locked<String?>(nil)
      guard let number = work.commit([oneShot.buffer], failed: { e in failure.withLock { $0 = e } }) else { throw RenderError.resource("\(label): the program is ending") }
      oneShotNumber = number
      if !work.waitForReports(seconds: seconds) { throw RenderError.resource("\(label): the GPU did not finish within \(Int(seconds)) seconds") }
      if let f = failure.withLock({ $0 }) { throw RenderError.resource("\(label): \(f)") }
    }
  }

  /// Brings everything into memory and waits until the GPU has seen it. It does not start even the smallest job before all memory of the queue
  /// is there. On a Mac that is short of memory that can take long, and belongs to the loading screen and not to the first picture.
  func settle() throws { try run("bringing everything into memory", seconds: 180) { $0.fill(buffer: touched, range: 0..<touched.length, value: 0) } }
}

/// Bump allocator over one shared buffer, reset every frame.
struct UploadRing {
  let buffer: any MTLBuffer
  private(set) var offset = 0
  /// Bytes of everything in it, by address.
  private(set) var lengths: [UInt64: Int] = [:]

  init(_ buffer: any MTLBuffer) { self.buffer = buffer; lengths.reserveCapacity(128) }

  mutating func allocate<T>(_ count: Int, of _: T.Type = T.self) -> (pointer: UnsafeMutablePointer<T>, address: UInt64)? {
    let start = (offset + 255) & ~255, bytes = max(1, count) * MemoryLayout<T>.stride
    guard start + bytes <= buffer.length else { log.fault("upload ring is full"); return nil }
    offset = start + bytes
    lengths[buffer.gpuAddress + UInt64(start)] = bytes
    return ((buffer.contents() + start).bindMemory(to: T.self, capacity: count), buffer.gpuAddress + UInt64(start))
  }

  mutating func upload<T>(_ value: T) -> UInt64? {
    guard let a = allocate(1, of: T.self) else { return nil }
    a.pointer.initialize(to: value)
    return a.address
  }
}

/// Packs many small arrays into large shared buffers. Safe to use from several threads.
final class BufferArena: @unchecked Sendable {
  struct Block { var pointer: UnsafeMutableRawPointer; var address: UInt64; var buffer: any MTLBuffer; var offset: Int }

  private let gpu: GPU
  private let label: String
  private let blockSize: Int
  private let state = Locked<(buffer: (any MTLBuffer)?, offset: Int, total: Int)>((nil, 0, 0))
  var bytes: Int { state.withLock { $0.total } }

  init(_ gpu: GPU, _ label: String, blockSize: Int = 64 << 20) { self.gpu = gpu; self.label = label; self.blockSize = blockSize }

  func allocate(_ bytes: Int, align: Int = 16) throws -> Block {
    try state.withLock { s in
      var start = (s.offset + align - 1) & ~(align - 1)
      if s.buffer == nil || start + bytes > s.buffer!.length {
        s.buffer = try gpu.buffer(max(blockSize, bytes), label, in: gpu.scene)
        s.total += s.buffer!.length
        start = 0
      }
      s.offset = start + bytes
      let b = s.buffer!
      return Block(pointer: b.contents() + start, address: b.gpuAddress + UInt64(start), buffer: b, offset: start)
    }
  }
}
