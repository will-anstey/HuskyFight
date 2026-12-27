import Foundation
import HFCore
import Metal
import MetalFX
import simd

/// Compute pipelines by name, compiled together.
struct Pipelines {
  private var states: [String: any MTLComputePipelineState]

  init(_ shaders: ShaderLibrary, _ list: [(name: String, files: [String])]) throws {
    let found = UnsafeMutablePointer<(any MTLComputePipelineState)?>.allocate(capacity: list.count)
    found.initialize(repeating: nil, count: list.count)
    defer { found.deinitialize(count: list.count); found.deallocate() }
    nonisolated(unsafe) let out = found
    let batch = PipelineBatch()
    for (i, p) in list.enumerated() { batch.add { out[i] = try shaders.compute(p.name, p.files) } }
    try batch.run()
    states = Dictionary(uniqueKeysWithValues: list.indices.map { (list[$0].name, found[$0]!) })
  }

  subscript(_ name: String) -> any MTLComputePipelineState { states[name]! }
}

// MARK: Geometry

/// Culls on the GPU, writes the ray tracing instances and rasterises the G-buffer.
final class GeometryPass {
  static let taskCapacity = 40_960, rayCapacity = 65_536

  private let pipelines: Pipelines
  private let draws: [any MTLRenderPipelineState]
  private let background: any MTLRenderPipelineState
  private let depthState, noDepth: any MTLDepthStencilState
  private let counters, tasks: any MTLBuffer
  let rays: TopLevelStructure

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let g = ["Geometry"]
    pipelines = try Pipelines(shaders, ["depthFootprint", "depthReproject", "depthFill", "depthMips", "cullInstances", "cullFinish"].map { ($0, g) })
    let object = try shaders.function("meshletCull", g)
    func pipeline(_ label: String, moving: Bool, discards: Bool, skinned: Bool, fragment: String = "gbufferFragment", formats: [MTLPixelFormat] = RenderTargets.gbufferFormats) throws -> any MTLRenderPipelineState {
      let c = [moving, discards, skinned]
      return try shaders.mesh(label, object: object, mesh: try shaders.function("meshletMesh", g, constants: c), fragment: try shaders.function(fragment, g, constants: c), formats: formats)
    }
    draws = [
      try pipeline("opaque", moving: false, discards: false, skinned: false),
      try pipeline("moving", moving: true, discards: true, skinned: false),
      try pipeline("alpha", moving: true, discards: true, skinned: false),
      try pipeline("skinned", moving: true, discards: true, skinned: true),
      try pipeline("glass", moving: false, discards: false, skinned: false, fragment: "glassFragment", formats: RenderTargets.glassFormats),
    ]
    let b = MTL4RenderPipelineDescriptor()
    b.label = "background motion"
    b.vertexFunctionDescriptor = try shaders.function("backgroundVertex", g)
    b.fragmentFunctionDescriptor = try shaders.function("backgroundFragment", g)
    b.inputPrimitiveTopology = .triangle
    for (i, f) in RenderTargets.gbufferFormats.enumerated() { b.colorAttachments[i].pixelFormat = f }
    background = try gpu.renderPipeline(b)

    func depth(_ f: MTLCompareFunction, write: Bool) -> any MTLDepthStencilState {
      let d = MTLDepthStencilDescriptor()
      d.depthCompareFunction = f
      d.isDepthWriteEnabled = write
      return gpu.device.makeDepthStencilState(descriptor: d)!
    }
    depthState = depth(.greater, write: true)
    noDepth = depth(.always, write: false)
    counters = try gpu.buffer(MemoryLayout<DrawCounters>.stride, "draw counters", .storageModePrivate)
    tasks = try gpu.buffer(DrawList.allCases.count * Self.taskCapacity * MemoryLayout<TaskGPU>.stride, "meshlet tasks", .storageModePrivate)
    let offset = MemoryLayout<DrawCounters>.offset(of: \.rayInstances)!
    rays = try TopLevelStructure(gpu, capacity: Self.rayCapacity, counter: counters.gpuAddress + UInt64(offset))
  }

  /// - Parameters:
  ///   - candidates: indices of all instances that might matter, on screen or to rays.
  ///   - vacated: where things disappeared or left since the last frame.
  ///   - home: the building around the camera, empty out of doors.
  func encodeCulling(_ e: FrameEncoder, _ t: RenderTargets, scene: SceneStore, candidates: UInt64, count: Int, vacated: VacatedGPU, home: AABB) {
    e.pass("cull")
    guard let zero = e.allocate(1, of: DrawCounters.self) else { return }
    zero.pointer.initialize(to: DrawCounters())
    let c = e.compute, bytes = MemoryLayout<DrawCounters>.stride
    c.copy(sourceBuffer: e.upload.buffer, sourceOffset: Int(zero.address - e.upload.buffer.gpuAddress), destinationBuffer: counters, destinationOffset: 0, size: bytes)
    c.fill(buffer: t.depthCells, range: 0..<t.depthCells.length, value: 0xff)
    e.barrier()
    // Occlusion pyramid from the previous frame's depth, seen from the new camera.
    let size = SIMD2(t.pyramid.width, t.pyramid.height)
    e.dispatch(pipelines["depthReproject"], size, textures: [t.footprint], buffers: [t.depthCells.gpuAddress], constants: e.constants(vacated))
    e.barrier()
    e.dispatch(pipelines["depthFill"], size, textures: [t.pyramidViews[0]], buffers: [t.depthCells.gpuAddress])
    e.barrier()
    c.setThreadgroupMemoryLength(1024, index: 0)
    let v = t.pyramidViews
    e.dispatch(pipelines["depthMips"], size / 2, group: SIMD2(16, 16), textures: [v[0], v[1], v[2], v[3], v[4], v[5]])
    e.barrier()
    e.dispatch(pipelines["depthMips"], SIMD2(16, 8), group: SIMD2(16, 16), textures: [v[5], v[6], v[7], v[8], v[9], v[10]])
    e.barrier()
    let k = e.constants(CullConstants(candidates: UInt32(count), taskCapacity: UInt32(Self.taskCapacity), rayCapacity: UInt32(Self.rayCapacity), fixedInstances: UInt32(scene.staticInstances),
                                       homeMin: SIMD4(home.min, 0), homeMax: SIMD4(home.max, 0)))
    let buffers = [candidates, counters.gpuAddress, tasks.gpuAddress, rays.instances.gpuAddress, scene.levels.gpuAddress]
    if count > 0 { e.dispatch(pipelines["cullInstances"], SIMD2(count, 1), group: SIMD2(32, 1), textures: [t.pyramid], buffers: buffers, constants: k) }
    e.barrier()
    e.dispatch(pipelines["cullFinish"], SIMD2(1, 1), group: SIMD2(1, 1), buffers: buffers, constants: k)
    e.barrier()
  }

  /// Builds the scene for rays from what `encodeCulling` chose. The first rays need a barrier.
  func encodeRayScene(_ e: FrameEncoder) {
    e.pass("ray scene")
    rays.encode(e.compute)
  }

  private func descriptor(_ colors: [any MTLTexture], depth: any MTLTexture, size: SIMD2<Int>) -> MTL4RenderPassDescriptor {
    let d = MTL4RenderPassDescriptor()
    for (i, c) in colors.enumerated() {
      d.colorAttachments[i].texture = c
      d.colorAttachments[i].loadAction = .clear
      d.colorAttachments[i].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
      d.colorAttachments[i].storeAction = .store
    }
    d.depthAttachment.texture = depth
    d.depthAttachment.loadAction = .clear
    d.depthAttachment.clearDepth = 0
    d.depthAttachment.storeAction = .store
    d.renderTargetWidth = size.x
    d.renderTargetHeight = size.y
    return d
  }

  private func draw(_ e: FrameEncoder, _ r: any MTL4RenderCommandEncoder, _ lists: [DrawList], textures: [any MTLTexture]) {
    r.setDepthStencilState(depthState)
    r.setFrontFacing(.counterClockwise)
    for l in lists {
      r.setCullMode(l == .opaque || l == .moving ? .back : .none)
      guard e.use(draws[l.rawValue], in: r, textures: textures, buffers: [tasks.gpuAddress + UInt64(l.rawValue * Self.taskCapacity * MemoryLayout<TaskGPU>.stride), counters.gpuAddress]) else { return }
      r.drawMeshThreadgroups(indirectBuffer: counters.gpuAddress + UInt64(l.rawValue * MemoryLayout<DrawCounters.Arguments>.stride),
                             threadsPerObjectThreadgroup: MTLSize(width: 32, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
  }

  /// - Parameters:
  ///   - beside: compute work that waits for the culling but not for the picture. It runs while the GPU rasterises.
  ///   - more: draws into the same attachments, with depth test and writing on.
  func encodeGBuffer(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>, beside: () -> Void, more: (any MTL4RenderCommandEncoder) -> Void) {
    let view = MTLViewport(originX: 0, originY: 0, width: Double(size.x), height: Double(size.y), znear: 0, zfar: 1)
    e.endCompute()
    e.pass("G-buffer")
    e.render(descriptor([t.albedo, t.normal, t.material, t.emissive, t.motion], depth: t.depth, size: size), "G-buffer", after: [.dispatch, .blit]) { r in
      r.setViewport(view)
      r.setDepthStencilState(noDepth)
      r.setCullMode(.none)
      if e.use(background, in: r) { r.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3) }
      draw(e, r, [.opaque, .moving, .alpha, .skinned], textures: [t.pyramid])
      more(r)
    }
    e.besideRendering()
    beside()
    e.endCompute()
    e.pass("glass layer")
    e.render(descriptor([t.glassTint, t.glassNormal], depth: t.glassDepth, size: size), "glass", after: e.sideBySide ? .fragment : .all) { r in
      r.setViewport(view)
      draw(e, r, [.glass], textures: [t.pyramid, t.depth])
    }
  }

  /// Prepares next frame's occlusion test and copies the counters to where the CPU can read them.
  func encodeAfter(_ e: FrameEncoder, _ t: RenderTargets, statistics: any MTLBuffer) {
    e.dispatch(pipelines["depthFootprint"], SIMD2(t.footprint.width, t.footprint.height), textures: [t.depth, t.material, t.footprint])
    e.compute.copy(sourceBuffer: counters, sourceOffset: 0, destinationBuffer: statistics, destinationOffset: 0, size: MemoryLayout<DrawCounters>.stride)
  }
}

// MARK: Light

final class SunShadowPass {
  private let pipelines: Pipelines

  init(_ shaders: ShaderLibrary) throws {
    let files = ["RayCommon", "Temporal", "Shadows"]
    pipelines = try Pipelines(shaders, ["traceSun", "shadowTiles", "shadowFilter", "shadowTemporal"].map { ($0, files) })
  }

  func rays(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) {
    e.dispatch(pipelines["traceSun"], size, textures: [t.depth, t.material, t.shadowRaw, t.motion, t.previousDepth, t.previousShadowTiles])
  }

  func filter(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) -> [() -> Void] {
    [{ [self] in e.dispatch(pipelines["shadowTiles"], (size &+ 7) / 8, textures: [t.shadowRaw, t.shadowTiles, t.motion, t.previousShadowTiles]) },
     { [self] in e.dispatch(pipelines["shadowFilter"], size, textures: [t.shadowRaw, t.shadowTiles, t.depth, t.material, t.shadowFiltered]) },
     { [self] in e.dispatch(pipelines["shadowTemporal"], size, textures: [t.shadowFiltered, t.previousShadow, t.motion, t.depth, t.material, t.previousDepth, t.previousMaterial, t.shadow]) }]
  }
}

/// Bounced light and lamps at half size, with the radiance cache behind them. See RadianceCache.metal and Indirect.metal.
final class IndirectPass {
  private struct FilterConstants { var step: Int32; var tolerance: Float; var pad = SIMD2<Float>() }
  /// Must match CACHE_SIZE, CACHE_QUEUE, CACHE_BLOCKS and CACHE_CHOSEN.
  private static let cells = 1 << 19, queued = 1 << 17, blocks = 1 << 17, chosen = 16_384
  /// How many cells are updated in each frame when there is time, and when there is not. With fewer, light needs longer to follow what happens.
  static let effort: (full: Float, least: Float) = (14_336, 7_168)

  private let pipelines: Pipelines
  private let cache: any MTLBuffer
  private let asked, queue, work: any MTLBuffer
  private let noMap: any MTLTexture
  /// Set when the world changes, because the cache then describes places that no longer exist.
  var needsClear = true

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let cache = ["RayCommon", "LightCommon", "RadianceCache"], all = cache + ["Temporal", "Indirect"], mirrors = cache + ["Temporal", "Reflections"]
    pipelines = try Pipelines(shaders, [("cacheStart", cache), ("cacheInsert", cache), ("cachePrepare", cache), ("cacheChoose", cache), ("cacheArguments", cache), ("cacheUpdate", cache), ("cacheStore", cache), ("traceIndirect", all), ("indirectTemporal", all), ("indirectFilter", all),
                                        ("traceReflections", mirrors), ("filterReflections", mirrors), ("temporalReflections", mirrors), ("resolveGlass", mirrors)])
    self.cache = try gpu.buffer(Self.cells * 32, "radiance cache", .storageModePrivate)
    asked = try gpu.buffer((Self.blocks * 3 + Self.chosen) * 16, "radiance cache requests", .storageModePrivate)
    queue = try gpu.buffer(16 + Self.queued * 4, "radiance cache queue", .storageModePrivate)
    work = try gpu.buffer(32 + Self.chosen * 12, "radiance cache work", .storageModePrivate)
    noMap = try gpu.texture("no sun map", .r16Unorm, 1, 1)
  }

  private var buffers: [UInt64] { [cache.gpuAddress, asked.gpuAddress, queue.gpuAddress, work.gpuAddress] }

  /// How many blocks of pixels the picture has. One ray in each asks for light. See cachePlace.
  private static func blocks(_ size: SIMD2<Int>) -> Int {
    let n = size.x * size.y, side = n <= 2_000_000 ? 4 : n <= 8_000_000 ? 8 : 16
    return min(((size.x + side - 1) / side) * ((size.y + side - 1) / side), blocks)
  }

  /// Comes before everything else in a frame that uses the cache.
  func prepare(_ e: FrameEncoder) {
    if !needsClear { return }
    needsClear = false
    for b in [cache, asked] { e.compute.fill(buffer: b, range: 0..<b.length, value: 0) }
    e.barrier()
  }

  /// Mirror images on smooth opaque surfaces.
  func mirrorRays(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) {
    e.dispatch(pipelines["traceReflections"], SIMD2((size.x + 1) / 2, size.y), textures: [t.depth, t.normal, t.material, t.mirrorRaw], buffers: buffers)
  }

  func mirrorFilter(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) -> [() -> Void] {
    [{ [self] in e.dispatch(pipelines["filterReflections"], size, textures: [t.depth, t.normal, t.material, t.mirrorRaw, t.mirrorFiltered]) },
     { [self] in e.dispatch(pipelines["temporalReflections"], size, textures: [t.depth, t.material, t.motion, t.mirrorFiltered, t.previousReflection, t.reflection]) }]
  }

  /// Panes in front of the finished opaque image.
  func encodeGlass(_ e: FrameEncoder, _ t: RenderTargets, sunlight: (map: any MTLTexture, axes: SunAxes)?, size: SIMD2<Int>) {
    e.pass("glass")
    e.dispatch(pipelines["resolveGlass"], size, textures: [t.glassDepth, t.glassTint, t.glassNormal, t.lit, t.wideMotion, sunlight?.map ?? noMap], buffers: buffers,
               constants: e.constants(sunlight?.axes ?? SunAxes()))
    e.barrier()
  }

  /// Bounced light and lamps.
  func bounceRays(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) {
    e.dispatch(pipelines["traceIndirect"], (size &+ 1) / 2, textures: [t.depth, t.material, t.rawDiffuse, t.rawDirection, t.guide], buffers: buffers)
  }

  func bounceFilter(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) -> [() -> Void] {
    let half = (size &+ 1) / 2
    // The first step goes into the history, which makes it converge faster.
    let steps = [(t.scratchDiffuse, t.scratchDirection, t.keptDiffuse, t.keptDirection), (t.keptDiffuse, t.keptDirection, t.diffuse, t.direction),
                 (t.diffuse, t.direction, t.scratchDiffuse, t.scratchDirection), (t.scratchDiffuse, t.scratchDirection, t.diffuse, t.direction)]
    let first = { [self] in
      e.dispatch(pipelines["indirectTemporal"], half, textures: [t.rawDiffuse, t.rawDirection, t.guide, t.motion, t.previousDepth, t.previousMaterial, t.previousDiffuse, t.previousDirection,
                                                                 t.scratchDiffuse, t.scratchDirection, t.material], buffers: buffers)
    }
    return [first] + steps.enumerated().map { i, s in
      { [self] in e.dispatch(pipelines["indirectFilter"], half, textures: [s.0, s.1, t.guide, s.2, s.3], constants: e.constants(FilterConstants(step: 1 << i, tolerance: 4 / Float(1 << i) + 1))) }
    }
  }

  /// Refreshes the parts of the cache that the rays of the last frame asked for. Its own rays need this frame's scene, which may still be
  /// under construction when this starts.
  func encodeUpdate(_ e: FrameEncoder, size: SIMD2<Int>) {
    let one = SIMD2(1, 1), n = Self.blocks(size)
    e.pass("light cache")
    e.dispatch(pipelines["cacheStart"], one, group: one, buffers: buffers)
    e.dispatchBarrier()
    for (first, count) in [(0, n), (Self.blocks, n), (Self.blocks * 2, n), (Self.blocks * 3, Self.chosen)] {
      e.dispatch(pipelines["cacheInsert"], SIMD2(count, 1), group: SIMD2(64, 1), buffers: buffers, constants: e.constants(SIMD4(UInt32(first), UInt32(count), 0, 0)))
    }
    e.dispatchBarrier()
    e.dispatch(pipelines["cachePrepare"], one, group: one, buffers: buffers)
    e.dispatchBarrier()
    e.dispatch(pipelines["cacheChoose"], indirect: work.gpuAddress, buffers: buffers)
    e.dispatchBarrier()
    e.dispatch(pipelines["cacheArguments"], one, group: one, buffers: buffers)
    e.barrier()
    e.dispatch(pipelines["cacheUpdate"], indirect: work.gpuAddress + 16, buffers: buffers)
    e.barrier()
    e.dispatch(pipelines["cacheStore"], indirect: work.gpuAddress + 16, buffers: buffers)
    e.barrier()
  }
}

final class LightingPass {
  private let pipelines: Pipelines
  private let bins, exposureState: any MTLBuffer

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    pipelines = try Pipelines(shaders, [("resolveLighting", ["LightCommon", "Temporal", "Lighting"]), ("dilateMotion", ["LightCommon", "Temporal", "Lighting"]), ("exposureHistogram", ["Exposure"]), ("exposureResolve", ["Exposure"]), ("debugView", ["Debug"])])
    bins = try gpu.buffer(2 * 64 * 4, "exposure histogram")
    exposureState = try gpu.buffer(16, "exposure")
    memset(bins.contents(), 0, bins.length)
    memset(exposureState.contents(), 0, exposureState.length)
  }

  func encodeResolve(_ e: FrameEncoder, _ t: RenderTargets, frame: RenderFrame, size: SIMD2<Int>) {
    e.pass("lighting")
    e.dispatch(pipelines["resolveLighting"], size, textures: [t.albedo, t.normal, t.material, t.emissive, t.depth, t.shadow, t.diffuse, t.direction, t.reflection, t.lit, t.reactive],
               constants: shades(frame, e))
    e.dispatch(pipelines["dilateMotion"], size, textures: [t.depth, t.motion, t.wideMotion])
    e.barrier()
  }

  private static let bodies = 16

  /// The number of people nearby, then feet and legs of each, nearest first. `Bodies` in Lighting.metal.
  private func shades(_ frame: RenderFrame, _ e: FrameEncoder) -> UInt64 {
    let row = MemoryLayout<BodyShade>.stride / 16
    guard let out = e.allocate(1 + Self.bodies * row, of: SIMD4<UInt32>.self) else { return 0 }
    let eye = frame.camera.position
    func distance(_ b: BodyShade) -> Float { simd_length(SIMD3(b.bounds.x, b.bounds.y, b.bounds.z) - eye) }
    let near = frame.shades.lazy.map { (distance($0), $0) }.filter { $0.0 < 60 }.sorted { $0.0 < $1.0 }.prefix(Self.bodies)
    out.pointer[0] = SIMD4(UInt32(near.count), 0, 0, 0)
    for (i, b) in near.enumerated() { (out.pointer + 1 + i * row).withMemoryRebound(to: BodyShade.self, capacity: 1) { $0.pointee = b.1 } }
    return out.address
  }

  func encodeExposure(_ e: FrameEncoder, _ t: RenderTargets) {
    e.pass("exposure")
    e.dispatch(pipelines["exposureHistogram"], SIMD2(160, 96), textures: [t.lit, t.albedo, t.depth], buffers: [bins.gpuAddress])
    e.barrier()
    e.dispatch(pipelines["exposureResolve"], SIMD2(1, 1), group: SIMD2(1, 1), textures: [t.exposure], buffers: [bins.gpuAddress, exposureState.gpuAddress])
    e.barrier()
  }

  func encodeDebug(_ e: FrameEncoder, _ t: RenderTargets, view: DebugView, size: SIMD2<Int>) {
    e.dispatch(pipelines["debugView"], size, textures: [t.albedo, t.normal, t.material, t.emissive, t.motion, t.depth, t.shadow, t.diffuse, t.direction, t.reflection, t.glassTint,
                                                        t.glassDepth, t.pyramid, t.exposure, t.lit], constants: e.constants(UInt32(DebugView.allCases.firstIndex(of: view)!)))
    e.barrier()
  }

  /// Exposure of the latest finished frame, for tools.
  var exposure: (value: Float, average: Float) { let p = exposureState.contents().bindMemory(to: Float.self, capacity: 2); return (p[0], p[1]) }
}

// MARK: Upscaling

/// MetalFX temporal upscaling, with an input size that may change from frame to frame.
final class Upscaler {
  let scaler: any MTL4FXTemporalScaler

  init(_ gpu: GPU, _ t: RenderTargets, dynamic: Bool) throws {
    let d = MTLFXTemporalScalerDescriptor()
    d.colorTextureFormat = t.lit.pixelFormat
    d.depthTextureFormat = t.depth.pixelFormat
    d.motionTextureFormat = t.motion.pixelFormat
    d.outputTextureFormat = t.output.pixelFormat
    d.inputWidth = t.size.x
    d.inputHeight = t.size.y
    d.outputWidth = t.output.width
    d.outputHeight = t.output.height
    d.isAutoExposureEnabled = false
    d.isReactiveMaskTextureEnabled = true
    d.reactiveMaskTextureFormat = t.reactive.pixelFormat
    if dynamic {
      d.isInputContentPropertiesEnabled = true
      d.inputContentMinScale = Float(t.output.width) / Float(t.size.x)
      d.inputContentMaxScale = 3
    }
    guard let s = d.makeTemporalScaler(device: gpu.device, compiler: gpu.compiler) else { throw RenderError.resource("temporal scaler") }
    scaler = s
    s.isDepthReversed = true
    s.preExposure = 1
  }

  /// - Parameter jitter: where the camera was moved, in internal pixels to the right and down.
  func encode(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>, jitter: SIMD2<Float>, reset: Bool) {
    e.pass("upscale")
    scaler.colorTexture = t.lit
    scaler.depthTexture = t.depth
    scaler.motionTexture = t.wideMotion
    scaler.reactiveMaskTexture = t.reactive
    scaler.exposureTexture = t.exposure
    scaler.outputTexture = t.output
    scaler.inputContentWidth = size.x
    scaler.inputContentHeight = size.y
    scaler.motionVectorScaleX = Float(size.x)
    scaler.motionVectorScaleY = Float(size.y)
    // Measured against a supersampled picture, still and moving, with and without wind: these signs give half the error of any other.
    scaler.jitterOffsetX = jitter.x
    scaler.jitterOffsetY = jitter.y
    scaler.reset = reset
    e.external { scaler.encode(commandBuffer: $0) }
  }
}
