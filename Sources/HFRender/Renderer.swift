import AppKit
import Foundation
import HFCore
import ImageIO
import Metal
import QuartzCore
import simd
import Synchronization
import UniformTypeIdentifiers

/// Intermediate images for development.
public enum DebugView: String, CaseIterable, Sendable { case albedo, normal, geometric, roughness, metallic, occlusion, emissive, motion, depth, shadow, diffuse, direction, reflection, glass, moving, pyramid, gaps }

/// Draws RenderFrames with Metal 4: GPU-driven mesh shading, ray-traced light, temporal upscaling. See Shaders/Common.metal for units.
///
/// `render`, `settings` and `stats` belong to one thread, the game thread. `loadWorld` may run on another one before the first frame.
public final class Renderer: @unchecked Sendable {
  public let device: any MTLDevice
  public var settings: GraphicsSettings
  public private(set) var stats = RenderStats()
  /// Measures every pass. Costs a little GPU time, so it is off by default. The total is always measured.
  public var detailedTimings = false
  /// Shows one of the renderer's intermediate images instead of the final one. See `DebugView`.
  public var debugView: DebugView?
  /// What was missing or broken in the assets so far.
  public var problems: [String] { Problems.shared.all }
  /// Why drawing has stopped for good, if it has. After an error on the GPU nothing more is sent to it: a program that goes on after
  /// a fault can take the whole Mac down with it. The same goes for a GPU that does not answer for ten seconds.
  public private(set) var failure: String?
  /// Encodes and checks frames without sending them to the GPU, for tests.
  public var rehearsing = false
  /// Draws pictures between the real frames, so that the display gets one for each refresh while the GPU draws half of them. Stops by itself
  /// where the GPU is fast enough. The two pictures of a frame are shown in the two refreshes after the one that it was drawn in, see `showNext`.
  /// That gives a frame the time of three refreshes instead of two, and one that takes longer than usual is still there in time.
  public var interpolation = false
  /// Seconds between two refreshes of the display.
  public var refresh = 1.0 / 120
  /// Runs passes that do not need each other at the same time, which saves 0.4 to 1.2 ms of GPU time.
  public var overlapping = true
  /// How many frames were left out so far because the GPU was still busy with older ones.
  public private(set) var leftOut = 0

  let gpu: GPU
  let shaders: ShaderLibrary
  let scene: SceneStore
  private let effects: any EffectsModule
  private let skinning: SkinningPass
  private let geometry: GeometryPass
  private let decals: DecalPass
  private let sunShadows: SunShadowPass
  private let indirect: IndirectPass
  private let lighting: LightingPass
  private let inBetween: BetweenPass
  private let blueNoise: any MTLTexture
  private let table: ArgumentTable
  private var huds: [UInt: HUDRenderer] = [:]

  private weak var layer: CAMetalLayer?
  private var layerHDR = false
  private let headroom = Atomic<UInt32>(Float(1).bitPattern)
  private let drawing = Atomic<Bool>(false)
  private let collisions = Atomic<Int>(0)
  private var headroomAge = 0

  private var slots: [FrameSlot] = []
  private var ring = FrameRing(count: GPU.framesInFlight)
  /// Since when no frame could be handed over.
  private var stalled: CFTimeInterval?

  private struct Allocation: Equatable { var display, output, render: SIMD2<Int>; var dynamic, interpolated: Bool }
  private var allocation: Allocation?
  private var targets: RenderTargets!
  private var upscaler: Upscaler!
  private var pacing = Pacing()
  /// A picture that only lacks the final pass and the HUD.
  private struct Picture { var frame: RenderFrame; var uniforms: FrameUniforms; var addresses: (uniforms: UInt64, scene: UInt64); var slot: Int; var between = false }
  /// The pictures of the latest frame that have not been shown yet, in their order: the one in between, then the real one.
  private var waiting: [Picture] = []
  /// Whether the latest frame has two pictures.
  private var paired = false
  /// The drawable of this refresh, once it has its picture.
  private var taken: Int?
  private lazy var presenter = Presenter()
  private var lastCamera = CameraState()

  private var uniforms = FrameUniforms()
  private var frameIndex: UInt32 = 0
  private var needsReset = true
  /// Where the props were in the last frame, and are in this one.
  private struct Placed { var rows: Rows; var mesh: Int; var moving: Bool }
  private var transforms: [UInt64: Placed] = [:], nextTransforms: [UInt64: Placed] = [:]
  private var vacated = VacatedGPU()
  /// Mesh index of each skin and prop that a frame asked for, or nil where there is none.
  private var skins: [String: Int?] = [:], props: [String: Int?] = [:]
  private lazy var skinFiles = roster()

  private var captureRequest: (url: URL, done: @Sendable (Bool) -> Void)?

  /// The first error that the GPU reported. Written by Metal, at any time.
  private let fault = Locked<String?>(nil)
  /// The GPU was restarted because of another program. The frame is lost, and nothing is wrong with this one.
  private let interrupted = Atomic<Bool>(false)

  /// Everything that one frame in flight needs for itself.
  private final class FrameSlot: @unchecked Sendable {
    let index: Int
    let allocator, finalAllocator: any MTL4CommandAllocator
    /// The final passes of its one or two pictures have command buffers of their own, so that only they wait for the display.
    let main, first, second: any MTL4CommandBuffer
    let upload, statistics: any MTLBuffer
    let timer: FrameTimer
    var used = false
    /// What its latest frame has put into `upload` so far.
    var constants: UploadRing
    /// The kind of target that the HUD of its latest frame has been prepared for.
    var hud: MTLPixelFormat?

    init(_ gpu: GPU, index: Int) throws {
      guard let a = gpu.device.makeCommandAllocator(), let b = gpu.device.makeCommandAllocator(), let m = gpu.device.makeCommandBuffer(), let l = gpu.device.makeCommandBuffer(),
        let s = gpu.device.makeCommandBuffer() else { throw RenderError.resource("command buffers") }
      self.index = index
      (allocator, finalAllocator, main, first, second) = (a, b, m, l, s)
      upload = try gpu.buffer(12 << 20, "upload \(index)", [.storageModeShared, .cpuCacheModeWriteCombined])
      constants = UploadRing(upload)
      statistics = try gpu.buffer(MemoryLayout<DrawCounters>.stride, "statistics \(index)")
      timer = try FrameTimer(gpu)
    }
  }

  // MARK: Set-up

  /// Draws into a layer. Call on the main thread. The layer gets its device, format and colour space from the renderer.
  public convenience init(layer: CAMetalLayer, settings: GraphicsSettings) throws {
    try self.init(settings: settings)
    self.layer = layer
    layer.device = device
    layer.framebufferOnly = true
    layer.maximumDrawableCount = 3
    configureLayer(hdr: settings.hdr)
    gpu.queue.addResidencySet(layer.residencySet)
  }

  /// Draws into textures only, for tools and tests.
  public init(settings: GraphicsSettings) throws {
    guard let d = MTLCreateSystemDefaultDevice() else { throw RenderError.unsupported("no Metal device") }
    device = d
    self.settings = settings
    try ShaderInputs.checkAge()
    let gpu = try GPU(device: d), shaders = ShaderLibrary(gpu)
    self.gpu = gpu
    self.shaders = shaders
    try Self.checkLayouts(gpu, shaders)
    scene = try SceneStore(gpu, shaders: shaders)

    // Most of the start-up time is shader compilation, so all of it runs side by side.
    let made = Locked<(GeometryPass?, SunShadowPass?, LightingPass?, (any EffectsModule)?, (any MTLTexture)?, IndirectPass?, SkinningPass?, DecalPass?, BetweenPass?)>((nil, nil, nil, nil, nil, nil, nil, nil, nil))
    let batch = PipelineBatch()
    batch.add { let p = try GeometryPass(gpu, shaders); made.withLock { $0.0 = p } }
    batch.add { let p = try SunShadowPass(shaders); made.withLock { $0.1 = p } }
    batch.add { let p = try LightingPass(gpu, shaders); made.withLock { $0.2 = p } }
    batch.add { let p = try Self.makeEffects(gpu, shaders); made.withLock { $0.3 = p } }
    batch.add { let t = try BlueNoise.texture(gpu); made.withLock { $0.4 = t } }
    batch.add { let p = try IndirectPass(gpu, shaders); made.withLock { $0.5 = p } }
    batch.add { let p = try SkinningPass(gpu, shaders); made.withLock { $0.6 = p } }
    batch.add { let p = try DecalPass(gpu, shaders); made.withLock { $0.7 = p } }
    batch.add { let p = try BetweenPass(shaders); made.withLock { $0.8 = p } }
    try batch.run()
    let m = made.withLock { $0 }
    (geometry, sunShadows, lighting, effects, blueNoise, indirect, skinning, decals, inBetween) = (m.0!, m.1!, m.2!, m.3!, m.4!, m.5!, m.6!, m.7!, m.8!)

    table = try gpu.argumentTable("passes")
    slots = try (0..<GPU.framesInFlight).map { try FrameSlot(gpu, index: $0) }
    gpu.scene.commit()
    gpu.targets.commit()
  }

  /// Everything that the GPU may still use after its renderer is gone, or has stopped. It stays until the program ends.
  private static let kept = Locked<[Any]>([])

  deinit {
    if !gpu.work.waitForReports(seconds: 10) { let parts = Mirror(reflecting: self).children.map(\.value); Self.kept.withLock { $0 += parts } }
  }

  /// The one place that decides which effects module runs.
  private static func makeEffects(_ gpu: GPU, _ shaders: ShaderLibrary) throws -> any EffectsModule { try EffectsFactory.make(gpu, shaders) }

  /// Compares the Swift mirrors with the structs that the shaders were compiled with.
  private static func checkLayouts(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let b = try gpu.buffer(64, "layouts"), t = try gpu.argumentTable("layouts", buffers: 1, textures: 1), p = try shaders.compute("structSizes", ["Loading"])
    defer { gpu.targets.remove([b], idle: true) }
    t.setAddress(b.gpuAddress, index: 0)
    try gpu.run("layouts") { try $0.dispatch(p, t, SIMD3(1, 1, 1), group: SIMD3(1, 1, 1)) }
    func size<T>(_: T.Type) -> Int { MemoryLayout<T>.stride }
    let expected = [size(FrameUniforms.self), size(VertexAttributes.self), size(MeshletGPU.self), size(LodGPU.self), size(MeshGPU.self), size(InstanceGPU.self),
                    size(RTGeometry.self), size(MaterialGPU.self), size(LightGPU.self), size(SceneGPU.self)]
    let found = b.contents().bindMemory(to: UInt32.self, capacity: 16)
    for (i, e) in expected.enumerated() where e != Int(found[i]) { throw RenderError.shader("struct \(i) has \(found[i]) bytes in the shaders and \(e) in Swift") }
  }

  // MARK: Loading

  public func loadWorld(_ manifest: CampusManifest, progress: @escaping @Sendable (Float, String) -> Void) throws {
    let files = manifest.chunks
    // Items, weapons and characters appear at any time, so all of them are ready before the match starts.
    let props = (try? FileManager.default.contentsOfDirectory(at: AssetLocator.asset("props"), includingPropertiesForKeys: nil)) ?? []
    var meshes = props.filter { $0.pathExtension == "hfa" }.map { (name: $0.deletingPathExtension().lastPathComponent, file: $0) }
    meshes += roster().map { (name: SceneStore.skinName($0.key), file: AssetLocator.asset("characters/\($0.value).hfa")) }
    // Building acceleration structures needs large temporary heaps, which should not outlive this.
    try autoreleasepool {
      try WorldLoader(scene: scene).load(count: files.count, meshes: meshes, chunk: { i in
        let f = try HFAFile(url: AssetLocator.asset("world/chunks/\(files[i]).hfa"))
        return (try ChunkSource(f, id: files[i]), f)
      }, progress: progress)
    }
    worldChanged()
    progress(0.95, "Clearing the paths")
    // Everything that the first picture needs has to be in memory by then. Where the size of the pictures is known, that includes their own.
    if let size = layer?.drawableSize, min(size.width, size.height) >= 64 {
      if try !prepareTargets(display: SIMD2(Int(size.width), Int(size.height)), patient: true) { throw RenderError.resource("the first picture: \(Self.silence)") }
    } else { try gpu.settle() }
    progress(1, "Ready")
  }

  private func worldChanged() { needsReset = true; indirect.needsClear = true; props = [:]; skins = [:]; decals.removeAll() }

  /// Removes the glass that broke, from the picture and for rays. Pass `MatchState.brokenPanes` before every frame: panes are numbered
  /// through all chunks in the order of the manifest, and `PropInstance.firstPane` tells those of trains and lifts. Costs nothing while the
  /// list stays the same.
  public func setBrokenPanes(_ panes: [UInt32]) { scene.setBroken(panes) }

  /// Loads the built-in test scene, which needs no assets.
  public func loadTestScene() throws {
    try TestScene.props(scene)
    try TestScene.chunk { source in
      nonisolated(unsafe) let s = source
      try WorldLoader(scene: scene).load(count: 1, chunk: { _ in (s, nil) }, progress: { _, _ in })
    }
    worldChanged()
  }

  /// Megabytes of GPU memory by use, for tools.
  public var memory: [(use: String, megabytes: Double)] {
    let list = [("textures", scene.materials.textureBytes), ("geometry", scene.arena.bytes), ("static acceleration structures", scene.acceleration.bytes), ("characters in rays", skinning.bytes),
                ("top level structure", geometry.rays.bytes), ("render targets", (targets?.all ?? []).reduce(0) { $0 + $1.allocatedSize }), ("everything", device.currentAllocatedSize)]
    return list.map { ($0.0, Double($0.1) / 1_048_576) }
  }

  /// How close the latest finished frame came to the limits of the culling, for tools.
  public private(set) var limits = ""

  /// What is loaded, in one line.
  public var contents: String { "\(scene.triangles) triangles, \(scene.staticInstances) instances, \(scene.sections.count) sections, \(scene.staticLights) lights, \(scene.materials.count) materials" }

  // MARK: Output

  /// Writes the next frame to a PNG file, in standard dynamic range.
  public func capture(to url: URL, completion: @escaping @Sendable (Bool) -> Void) { captureRequest = (url, completion) }

  /// Shows the finished picture whose turn it is, if there is one. Call first in every refresh. Costs next to nothing.
  /// - Parameter time: when macOS should get it. The two pictures of a frame are ready at nearly the same time, see `Presenter`.
  /// - Returns: whether this refresh also needs a new frame, see `render(_:to:)`. If not, the game stands still until the next one.
  public func showNext(to drawable: any CAMetalDrawable, at time: CFTimeInterval = 0) -> Bool {
    var wanted = false
    alone {
      let shown = !waiting.isEmpty && show(into: drawable.texture, display(drawable), drawable: drawable, at: paired ? time : 0)
      taken = shown ? drawable.drawableID : nil
      // A single picture that had to wait is a remnant of a time with two for each frame. One refresh without a new frame, and none waits any more.
      wanted = waiting.isEmpty && (paired || !shown)
    }
    return wanted
  }

  /// Draws a frame, and shows it in this refresh if that has no picture yet. With `interpolation` its pictures wait for the next two instead.
  public func render(_ frame: RenderFrame, to drawable: any CAMetalDrawable) {
    alone {
      updateLayer()
      let t = drawable.texture
      if encode(frame, for: SIMD2(t.width, t.height), patient: false), !paired, taken != drawable.drawableID { _ = show(into: t, display(drawable), drawable: drawable) }
    }
  }

  /// Nothing in here can stand two threads at a time: one would write over what the GPU still reads for the other. Whoever comes second leaves
  /// their picture out.
  private func alone(_ work: () -> Void) {
    if drawing.exchange(true, ordering: .acquiring) {
      collisions.add(1, ordering: .relaxed)
      return log.fault("two threads wanted to draw at the same time")
    }
    work()
    drawing.store(false, ordering: .releasing)
  }

  /// How often two threads wanted to draw at the same time.
  public var crowded: Int { collisions.load(ordering: .relaxed) }

  private func display(_ d: any CAMetalDrawable) -> DisplayTarget {
    let hdr = d.texture.pixelFormat == .rgba16Float
    return DisplayTarget(format: d.texture.pixelFormat, peak: hdr ? min(max(Float(bitPattern: headroom.load(ordering: .relaxed)), 1), 8) : 1, wideGamut: hdr)
  }

  /// Draws a frame into a texture. `waitUntilCompleted` shows when it is done.
  /// - Parameter peak: brightest value relative to white. Above 1 only for floating point textures, which then hold linear Display P3.
  public func render(_ frame: RenderFrame, to texture: any MTLTexture, peak: Float = 1) {
    alone { if encode(frame, for: SIMD2(texture.width, texture.height), patient: true) { _ = show(into: texture, DisplayTarget(format: texture.pixelFormat, peak: peak, wideGamut: peak > 1)) } }
  }

  /// Draws the second picture of the same frame into a texture, if it has one. For tools. See `interpolation`.
  public func renderSecond(to texture: any MTLTexture, peak: Float = 1) {
    alone { if !waiting.isEmpty { _ = show(into: texture, DisplayTarget(format: texture.pixelFormat, peak: peak, wideGamut: peak > 1)) } }
  }

  /// Waits until the GPU is done with everything, and takes in what it reported. False if it does not answer. Then `failure` says so.
  @discardableResult
  public func waitUntilCompleted() -> Bool {
    if !gpu.work.waitForReports(seconds: Self.patience) { stop(Self.silence) }
    checkFault()
    return failure == nil
  }

  private static let patience = 10.0, silence = "the GPU did not finish its work within ten seconds", full = "the memory for the constants of a frame is full"

  /// Whether the GPU is done with everything up to this number, so that its memory can be used again. If not, the frame is left out, and
  /// nothing of it may have changed anything yet.
  /// - Parameter patient: waits as long as it may take. For tools, which do not ask for the same picture again, but not for the display.
  private func isThrough(_ number: UInt64, patient: Bool) -> Bool {
    if gpu.work.wait(for: number, seconds: patient ? Self.patience : 0.25) { return true }
    leaveOut(Self.silence, patient: patient)
    return false
  }

  /// Notes that a frame is left out. Drawing stops when that goes on for too long, or when there will not be another attempt.
  private func leaveOut(_ reason: String, patient: Bool) {
    let now = CACurrentMediaTime(), since = stalled ?? now
    stalled = since
    leftOut += 1
    log.error("a frame is left out: \(reason == Self.silence ? "the GPU is still busy with earlier ones" : reason, privacy: .public)")
    if patient || now - since > Self.patience { stop(reason) }
  }

  /// A texture that `render(_:to:)` can draw into and `writePNG` can read.
  public func makeImage(width: Int, height: Int, hdr: Bool = false) throws -> any MTLTexture {
    let t = try gpu.texture("image", hdr ? .rgba16Float : .bgra8Unorm_srgb, width, height, usage: [.renderTarget, .shaderRead], storage: .shared)
    gpu.targets.commit()
    return t
  }

  private func configureLayer(hdr: Bool) {
    guard let layer else { return }
    layerHDR = hdr
    layer.pixelFormat = hdr ? .rgba16Float : .bgra8Unorm_srgb
    layer.colorspace = CGColorSpace(name: hdr ? CGColorSpace.extendedLinearDisplayP3 : CGColorSpace.sRGB)
    layer.wantsExtendedDynamicRangeContent = hdr
  }

  private func updateLayer() {
    if settings.hdr != layerHDR {
      layerHDR = settings.hdr
      let hdr = settings.hdr
      DispatchQueue.main.async { self.configureLayer(hdr: hdr) }
    }
    headroomAge += 1
    if headroomAge > 30 {
      headroomAge = 0
      DispatchQueue.main.async {
        let h = NSScreen.main?.maximumExtendedDynamicRangeColorComponentValue ?? 1
        self.headroom.store(Float(h).bitPattern, ordering: .relaxed)
      }
    }
  }

  // MARK: Frame

  /// Upscaling costs more than anything else and goes by the pixels it writes. For more than 60 pictures a second it writes no more than this,
  /// and the final pass enlarges the picture. The HUD and particles are always drawn at the size of the display.
  private static let mostOutput: Float = 3_400_000

  /// False when the GPU still uses the old ones. Then nothing has changed.
  private func prepareTargets(display: SIMD2<Int>, patient: Bool) throws -> Bool {
    let native = settings.upscaler == .native, factor = native ? 1 : min(max(settings.upscaleFactor, 1), 3), dynamic = settings.dynamicResolution && !native
    // With dynamic resolution there has to be room to go up from the starting point.
    let smallest = dynamic ? Pacing.range(around: factor).lowerBound : factor
    let render = SIMD2(max(16, Int(Float(display.x) / smallest) & ~1), max(16, Int(Float(display.y) / smallest) & ~1))
    let share = dynamic && settings.targetFPS > 60 ? min(1, max((Self.mostOutput / Float(display.x * display.y)).squareRoot(), 1 / smallest)) : 1
    // MetalFX enlarges three times at most. A little less, because sizes are rounded.
    if dynamic { pacing.set(factor, most: 2.97 / share) }
    let output = share < 0.98 ? SIMD2(Int(Float(display.x) * share) & ~1, Int(Float(display.y) * share) & ~1) : display
    let wanted = Allocation(display: display, output: output, render: render, dynamic: dynamic, interpolated: interpolation)
    if wanted == allocation { return true }
    if !isThrough(gpu.work.latest, patient: patient) { return false }
    // The old ones go first, so that there are never two sets in memory.
    if let t = targets { gpu.targets.remove(t.all, idle: true) }
    (targets, upscaler, allocation, waiting) = (nil, nil, nil, [])
    gpu.targets.commit()
    targets = try RenderTargets(gpu, display: display, output: output, render: render, interpolated: interpolation)
    upscaler = try Upscaler(gpu, targets, dynamic: dynamic)
    if rehearsing { gpu.targets.commit() } else { try gpu.settle() }
    allocation = wanted
    needsReset = true
    return true
  }

  private func renderSize() -> SIMD2<Int> {
    guard let a = allocation, a.dynamic else { return targets.size }
    // In steps of eight pixels, so that small corrections change nothing.
    let x = min(a.render.x, max(16, Int((Float(a.display.x) / pacing.factor / 8).rounded()) * 8))
    return SIMD2(x, min(a.render.y, max(16, Int((Float(x) * Float(a.display.y) / Float(a.display.x) / 2).rounded()) * 2)))
  }

  /// Turns an error that has been reported meanwhile into `failure`. Every frame does this, and so does `waitUntilCompleted`.
  public func checkFault() { if let f = fault.withLock({ $0 }) { stop(f) } }

  /// Stops drawing for good. Nobody knows what the GPU still does, so nothing is freed any more either.
  private func stop(_ reason: String) {
    if failure != nil { return }
    failure = reason
    gpu.scene.stop()
    gpu.targets.stop()
    Self.kept.withLock { $0.append(self) }
    log.fault("drawing stopped: \(reason, privacy: .public)")
    captureRequest?.done(false)
    captureRequest = nil
  }

  /// Behaves as if the GPU had reported a fault, for tests.
  public func pretendFault() { stop("a fault was asked for") }

  /// A frame was lost after it had been encoded, so what it should have left behind for the next one is not there.
  private func forget() { needsReset = true; indirect.needsClear = true }

  /// Draws everything of a frame but the final pass, and hands it to the GPU. Its pictures are in `waiting` then.
  /// - Parameters:
  ///   - output: size of what it will be shown in
  ///   - patient: see `isThrough`
  /// - Returns: false if it was left out
  private func encode(_ frame: RenderFrame, for output: SIMD2<Int>, patient: Bool) -> Bool {
    checkFault()
    if failure != nil { return false }
    if interrupted.exchange(false, ordering: .relaxed) { forget() }
    let slotIndex = ring.next, slot = slots[slotIndex], old = allocation
    // Everything after this writes over memory of an earlier frame. Nothing has changed so far, so this frame can be left out.
    do {
      if try !isThrough(ring.blocker, patient: patient) || !prepareTargets(display: output, patient: patient) { needsReset = needsReset || frame.camera.cut; return false }
    } catch { stop("\(error)"); return false }
    waiting.removeAll()
    collect(slot)
    gpu.scene.nextFrame()
    gpu.targets.nextFrame()
    for h in huds.values { h.begin(slot: slotIndex) }

    let began = DispatchTime.now().uptimeNanoseconds
    slot.allocator.reset()
    slot.finalAllocator.reset()
    slot.hud = nil
    slot.timer.enabled = detailedTimings
    slot.timer.begin()
    frameIndex &+= 1
    targets.frame = Int(frameIndex)
    let size = renderSize(), cut = frame.camera.cut || needsReset
    needsReset = false
    if cut { stats.resets += 1 }

    let e = FrameEncoder(gpu, commands: slot.main, upload: UploadRing(slot.upload), table: table, timer: slot.timer, overlapping: overlapping)
    let sky = effects.lighting(for: frame)
    let candidates = gather(frame, slot: slotIndex, e, cut: cut)
    updateUniforms(frame, sky, size: size, output: output, cut: cut)
    uniforms.dynamicLightCount = UInt32(placeLights(frame, slot: slotIndex))
    e.uniforms = e.constants(uniforms)
    e.scene = e.constants(sceneConstants())
    let context = EffectsContext(frame: frame, uniforms: uniforms, encoder: e, targets: targets, settings: settings, grass: scene.grass)

    slot.main.beginCommandBuffer(allocator: slot.allocator)
    slot.timer.start(.main, slot.main)
    e.pass("sky")
    effects.encodeSky(context)
    skinning.encode(e)
    let bounced = uniforms.flags.contains(.globalIllumination), mirrors = uniforms.flags.contains(.reflections)
    geometry.encodeCulling(e, targets, scene: scene, candidates: candidates.address, count: candidates.count, vacated: vacated, home: scene.building(around: frame.camera.position))
    effects.encodeCulling(context)
    // No ray before `encodeRayScene`. The scene of the last frame names rows of moving things that the CPU has written over since.
    geometry.encodeGBuffer(e, targets, size: size, beside: {
      indirect.prepare(e)
      skinning.encodeBodies(e)
      geometry.encodeRayScene(e)
      if bounced || mirrors { indirect.encodeUpdate(e, size: size) }
    }) { effects.encodeGeometry(context, into: $0) }
    decals.encode(e, targets, frame: frame, size: size)
    effects.encodeRays(context)
    var rays = [(name: "sun rays", steps: [{ [self] in sunShadows.rays(e, targets, size: size) }])], filters = [(name: "shadow filter", steps: sunShadows.filter(e, targets, size: size))]
    if bounced {
      rays.append((name: "bounce rays", steps: [{ [self] in indirect.bounceRays(e, targets, size: size) }]))
      filters.append((name: "light filter", steps: indirect.bounceFilter(e, targets, size: size)))
    }
    if mirrors {
      rays.append((name: "mirror rays", steps: [{ [self] in indirect.mirrorRays(e, targets, size: size) }]))
      filters.append((name: "mirror filter", steps: indirect.mirrorFilter(e, targets, size: size)))
    }
    e.together(rays)
    e.together(filters)
    lighting.encodeResolve(e, targets, frame: frame, size: size)
    e.pass("background")
    effects.encodeBackground(context)
    e.barrier()
    indirect.encodeGlass(e, targets, sunlight: effects.sunlight, size: size)
    e.pass("atmosphere")
    effects.encodeAtmosphere(context)
    e.barrier()
    lighting.encodeExposure(e, targets)
    if let v = debugView { lighting.encodeDebug(e, targets, view: v, size: size) }
    geometry.encodeAfter(e, targets, statistics: slot.statistics)
    let j = uniforms.jitter * SIMD2(Float(size.x), -Float(size.y)) * 0.5
    upscaler.encode(e, targets, size: size, jitter: j, reset: cut)
    // After a cut there is nothing in between, and the new picture is shown twice. After a change of size it is shown at once: while somebody
    // drags the edge of the window, what waits for the next refresh would have the wrong size every time.
    let filled = interpolation && pacing.interpolates && allocation == old, between = filled && !cut
    if between {
      slot.timer.start(.between, e.compute)
      inBetween.encode(e, targets, size: size)
      slot.timer.end(.between, e.compute)
    }
    e.pass("post")
    effects.encodePost(context)
    let request = captureRequest, image = request == nil ? nil : try? makeImage(width: output.x, height: output.y)
    if let image { composite(context, into: image, DisplayTarget(format: image.pixelFormat), slot) }
    e.pass("end")
    e.endCompute()
    slot.timer.end(.main, slot.main)
    slot.main.endCommandBuffer()

    let real = Picture(frame: frame, uniforms: uniforms, addresses: (e.uniforms, e.scene), slot: slotIndex)
    var pictures = filled ? [real, real] : [real]
    if between {
      let h = halfway(frame)
      pictures[0] = Picture(frame: h.frame, uniforms: h.uniforms, addresses: (e.constants(h.uniforms), e.scene), slot: slotIndex, between: true)
    }
    lastCamera = frame.camera
    if let r = e.refusal ?? fault.withLock({ $0 }) { stop(r); return false }
    if e.overflowed {
      if let image { gpu.targets.remove([image]) }
      forget()
      leaveOut(Self.full, patient: patient)
      return false
    }
    slot.constants = e.upload
    (waiting, paired) = (pictures, filled)
    if rehearsing { return true }
    guard let number = gpu.work.commit([slot.main], failed: note) else { waiting = []; return false }
    ring.use(slotIndex, by: number)
    ring.advance()
    stalled = nil
    slot.used = true
    swap(&transforms, &nextTransforms)

    stats.cpuEncodeMilliseconds = Double(DispatchTime.now().uptimeNanoseconds - began) * 1e-6
    (stats.internalWidth, stats.internalHeight, stats.outputWidth, stats.outputHeight) = (size.x, size.y, output.x, output.y)

    if let request {
      captureRequest = nil
      nonisolated(unsafe) let picture = image
      let gpu = gpu
      DispatchQueue.global(qos: .userInitiated).async {
        let ok = gpu.work.wait(for: number, seconds: Self.patience)
        request.done(ok && picture != nil && Renderer.writePNG(picture!, to: request.url))
        if let picture { gpu.targets.remove([picture]) }
      }
    }
    return true
  }

  /// Gives the next one of `waiting` its final pass and the HUD, and hands it to the display if there is one.
  /// - Returns: false if nothing was shown
  private func show(into target: any MTLTexture, _ display: DisplayTarget, drawable: (any CAMetalDrawable)? = nil, at time: CFTimeInterval = 0) -> Bool {
    if failure != nil || SIMD2(target.width, target.height) != targets.display { waiting = []; return false }
    let p = waiting.removeFirst(), slot = slots[p.slot], again = paired && waiting.isEmpty
    let commands = again ? slot.second : slot.first, mark = again ? FrameTimer.Mark.second : .first
    let f = FrameEncoder(gpu, commands: commands, upload: slot.constants, table: table, timer: slot.timer, overlapping: overlapping)
    (f.uniforms, f.scene) = p.addresses
    commands.beginCommandBuffer(allocator: slot.finalAllocator)
    slot.timer.start(mark, commands)
    f.pass(again ? "second picture" : "composite")
    targets.showsBetween = p.between
    composite(EffectsContext(frame: p.frame, uniforms: p.uniforms, encoder: f, targets: targets, settings: settings, grass: scene.grass), into: target, display, slot)
    targets.showsBetween = false
    f.pass("end")
    slot.timer.end(mark, commands)
    commands.endCommandBuffer()
    slot.constants = f.upload
    if let r = f.refusal ?? fault.withLock({ $0 }) { stop(r); return false }
    if f.overflowed { leaveOut(Self.full, patient: drawable == nil); return false }
    if rehearsing { return true }
    if let drawable { gpu.queue.waitForDrawable(drawable) }
    guard let number = gpu.work.commit([commands], failed: note) else { return false }
    ring.use(p.slot, by: number)
    if let drawable {
      gpu.queue.signalDrawable(drawable)
      if time > 0 { presenter.present(drawable, at: time) } else { drawable.present() }
    }
    return true
  }

  /// Takes in an error of the GPU, on a thread of Metal's.
  @Sendable private func note(_ error: String) {
    if error.localizedCaseInsensitiveContains("innocent") { interrupted.store(true, ordering: .relaxed) } else {
      fault.withLock { if $0 == nil { $0 = "the GPU reported an error: \(error)" } }
    }
  }

  /// The camera and the time in the middle between the last frame and this one, for what the final pass draws into the picture in between.
  private func halfway(_ frame: RenderFrame) -> (frame: RenderFrame, uniforms: FrameUniforms) {
    var f = frame, u = uniforms
    let a = lastCamera, b = frame.camera
    f.time -= Double(frame.deltaTime) / 2
    f.camera.position = (a.position + b.position) / 2
    f.camera.yaw = b.yaw - wrapAngle(b.yaw - a.yaw) / 2
    f.camera.pitch = (a.pitch + b.pitch) / 2
    f.camera.roll = b.roll - wrapAngle(b.roll - a.roll) / 2
    f.camera.fovY = (a.fovY + b.fovY) / 2
    u.time -= frame.deltaTime / 2
    place(f.camera, aspect: u.outputSize.x / u.outputSize.y, in: &u)
    return (f, u)
  }

  private func composite(_ c: EffectsContext, into target: any MTLTexture, _ display: DisplayTarget, _ slot: FrameSlot) {
    let d = MTL4RenderPassDescriptor()
    d.colorAttachments[0].texture = target
    d.colorAttachments[0].loadAction = .dontCare
    d.colorAttachments[0].storeAction = .store
    var hud: HUDRenderer?
    if !c.frame.hud.commands.isEmpty {
      hud = hudRenderer(for: display)
      // It is the same for both pictures of a frame.
      if slot.hud != display.format { hud?.prepare(c.frame.hud, width: target.width, height: target.height, slot: slot.index) }
      slot.hud = display.format
    }
    c.encoder.render(d, "composite") { r in
      effects.encodeComposite(c, into: r, target: display)
      hud?.encode(into: r)
    }
  }

  private func hudRenderer(for display: DisplayTarget) -> HUDRenderer? {
    if let h = huds[display.format.rawValue] { return h }
    do {
      let h = try HUDRenderer(device: device, pixelFormat: display.format, slots: GPU.framesInFlight, resident: gpu.targets, compiler: gpu.compiler)
      h.gamut = display.wideGamut ? .displayP3 : .sRGB
      huds[display.format.rawValue] = h
      return h
    } catch { log.error("HUD: \(error)"); return nil }
  }

  /// What does not fit into a table is not drawn, and nothing else tells of it: on Dec 26, 2026 the doors of the West Village left no room for people.
  private func check(_ n: Int, _ room: Int, _ what: String) {
    if n > room { Problems.shared.report("there are more \(what) than the \(room) that fit") }
  }

  /// Reads the measurements of a frame that the GPU has finished.
  private func collect(_ slot: FrameSlot) {
    if !slot.used { return }
    let t = slot.timer.resolve()
    stats.gpuMilliseconds = t.total
    if allocation?.dynamic == true { pacing.finished(total: t.total, extra: t.extra, rhythm: 1000 * max(1 / Double(max(settings.targetFPS, 24)), refresh), mayInterpolate: interpolation) }
    let c = slot.statistics.contents().load(as: DrawCounters.self)
    stats.visibleInstances = Int(c.visibleInstances)
    stats.visibleTriangles = Int(c.visibleTriangles)
    check(Int(c.wantedRayInstances), GeometryPass.rayCapacity, "instances for rays")
    check(Int(c.wantedTasks), GeometryPass.taskCapacity, "tasks in one draw list")
    limits = "\(c.wantedRayInstances) of \(GeometryPass.rayCapacity) instances for rays, \(c.wantedTasks) of \(GeometryPass.taskCapacity) tasks in the longest draw list"
      + ", \(stats.movingInstances) of \(SceneStore.maxDynamic) movable things, \(slot.constants.offset / 1024) of \(slot.upload.length / 1024) KB for constants"
    if slot.timer.enabled { stats.passMilliseconds = t.passes }
  }

  // MARK: Scene for the GPU

  private func sceneConstants() -> SceneGPU {
    var s = SceneGPU()
    s.meshes = scene.meshTable.gpuAddress
    s.instances = scene.instanceBuffer.gpuAddress
    s.materials = scene.materials.table.gpuAddress
    s.rtGeometries = scene.geometryTable.gpuAddress
    s.lights = scene.lightBuffer.gpuAddress
    if let g = scene.grid { (s.lightGrid, s.lightIndices) = (g.cells.gpuAddress, g.indices.gpuAddress) }
    (s.skinnedPositions, s.skinnedPrevPositions, s.skinnedFrames) = (skinning.positions.gpuAddress, skinning.prevPositions.gpuAddress, skinning.frames.gpuAddress)
    s.tlas = geometry.rays.structure.gpuResourceID
    s.openSky = (scene.openSky?.map ?? targets.footprint).gpuResourceID
    s.sky = targets.sky.gpuResourceID
    s.blueNoise = blueNoise.gpuResourceID
    s.brokenPanes = scene.brokenPanes.gpuAddress
    let used = scene.used
    func last(_ count: Int) -> UInt32 { UInt32(max(count, 1) - 1) }
    (s.lastMesh, s.lastGeometry, s.lastMaterial) = (last(used.meshes), last(used.geometries), last(scene.materials.count))
    (s.lastInstance, s.lastPosed) = (last(scene.dynamicBase(slot: GPU.framesInFlight)), last(SkinningPass.rows))
    return s
  }

  /// Writes the moving instances of this frame, and the list of all instances that are near enough to matter.
  private func gather(_ frame: RenderFrame, slot: Int, _ e: FrameEncoder, cut: Bool) -> (address: UInt64, count: Int) {
    let base = scene.dynamicBase(slot: slot)
    let rows = scene.instanceBuffer.contents().bindMemory(to: InstanceGPU.self, capacity: base + SceneStore.maxDynamic)
    var dynamic = 0
    let camera = frame.camera.position, scale = lodScale(frame.camera)
    // People come first. However many other things there are, nobody may be the one who is left out.
    skinning.gather(frame, e, scene: scene, lodScale: scale, cut: cut, mesh: skinMesh) { i in
      if dynamic >= SceneStore.maxDynamic { return false }
      rows[base + dynamic] = i
      dynamic += 1
      return true
    }
    nextTransforms.removeAll(keepingCapacity: true)
    vacated = VacatedGPU()
    var known = 0
    func leave(_ p: Placed) { vacated.add(scene.info(p.mesh).bounds.transformed(p.rows).expanded(0.05)) }
    for p in frame.props where dynamic < SceneStore.maxDynamic {
      guard let mesh = propMesh(p.mesh) else { continue }
      var i = InstanceGPU()
      i.rows = p.transform.affineRows
      let old = transforms[p.id]
      i.prevRows = old?.rows ?? i.rows
      i.mesh = UInt32(mesh)
      let moving = i.rows.0 != i.prevRows.0 || i.rows.1 != i.prevRows.1 || i.rows.2 != i.prevRows.2
      if moving { i.flags |= InstanceGPU.moving }
      if scene.info(mesh).panes > 0 { i.flags |= InstanceGPU.panes; i.vertexStart = p.firstPane }
      nextTransforms[p.id] = Placed(rows: i.rows, mesh: mesh, moving: moving)
      if let old {
        known += 1
        // What moved before did not hide anything.
        if (moving && !old.moving) || old.mesh != mesh { leave(old) }
      }
      if p.presence < 1 { i.flags = i.flags & 0xffff | InstanceGPU.thinned(to: p.presence) }
      i.tint = packColor(p.tint)
      i.glow = (Float16(p.glow.x), Float16(p.glow.y), Float16(p.glow.z))
      rows[base + dynamic] = i
      dynamic += 1
    }

    if known < transforms.count { for (id, p) in transforms where nextTransforms[id] == nil { leave(p) } }
    stats.movingInstances = frame.props.count + frame.characters.count
    check(stats.movingInstances, SceneStore.maxDynamic, "movable things")
    guard let list = e.allocate(scene.staticInstances + dynamic, of: UInt32.self) else { return (0, 0) }
    var n = 0
    for s in scene.sections where s.count > 0 && (s.drawDistance == .infinity || s.bounds.distance(to: camera) * scale < s.drawDistance) {
      for i in s.first..<s.first + s.count { list.pointer[n] = UInt32(truncatingIfNeeded: i); n += 1 }
    }
    for i in 0..<dynamic { list.pointer[n] = UInt32(base + i); n += 1 }
    return (list.address, n)
  }

  private func propMesh(_ name: String) -> Int? {
    if let known = props[name] { return known }
    let i = scene.prop(name)
    props[name] = .some(i)
    return i
  }

  private func skinMesh(_ id: String) -> Int? {
    if let known = skins[id] { return known }
    let i = scene.skin(id, mesh: skinFiles[id] ?? id)
    skins[id] = .some(i)
    return i
  }

  private func placeLights(_ frame: RenderFrame, slot: Int) -> Int {
    let base = scene.dynamicLightBase(slot: slot), out = scene.lightBuffer.contents().bindMemory(to: LightGPU.self, capacity: base + SceneStore.maxDynamicLights)
    var n = 0
    for l in frame.lights + effects.lights(for: frame) where n < SceneStore.maxDynamicLights && l.intensity > 0 {
      var g = LightGPU()
      g.position = l.position.tuple
      g.range = max(l.range, 0.1)
      g.color = (l.color * l.intensity).tuple
      g.radius = 0.08
      out[base + n] = g
      n += 1
    }
    uniforms.lightGridSize.w = UInt32(base)
    return n
  }

  /// What a distance has to be multiplied by before it is compared with one that was authored, which are meant for a vertical field of view of 70 degrees.
  public func lodScale(_ c: CameraState) -> Float { tan(c.fovY * 0.5) / tan(radians(35)) / max(settings.viewDistance, 0.25) }

  private static func halton(_ i: UInt32, _ base: UInt32) -> Float {
    var f: Float = 1, r: Float = 0, i = i
    while i > 0 { f /= Float(base); r += f * Float(i % base); i /= base }
    return r
  }

  /// Everything that follows from the camera alone.
  private func place(_ c: CameraState, aspect: Float, in u: inout FrameUniforms) {
    let ty = tan(c.fovY * 0.5), tx = ty * aspect
    let forward = direction(yaw: c.yaw, pitch: c.pitch), level = right(yaw: c.yaw), up0 = simd_cross(level, forward)
    let side = level * cos(c.roll) + up0 * sin(c.roll), up = simd_cross(side, forward)
    u.view = .lookAt(eye: c.position, direction: forward, up: up)
    u.viewProj = .perspectiveReversedZ(fovY: c.fovY, aspect: aspect, near: c.near) * u.view
    u.rayX = SIMD4(side * tx, 0)
    u.rayY = SIMD4(up * ty, 0)
    u.rayZ = SIMD4(forward, 0)
    u.camera = SIMD4(c.position, c.near)
    u.frustum = (SIMD4(simd_normalize(side + forward * tx), 0), SIMD4(simd_normalize(forward * tx - side), 0), SIMD4(simd_normalize(up + forward * ty), 0), SIMD4(simd_normalize(forward * ty - up), 0))
    (u.lens.x, u.lens.y) = (1 / tx, 1 / ty)
  }

  private func updateUniforms(_ frame: RenderFrame, _ sky: SkyLighting, size: SIMD2<Int>, output: SIMD2<Int>, cut: Bool) {
    let old = uniforms, c = frame.camera, env = frame.environment
    var u = FrameUniforms()
    place(c, aspect: Float(output.x) / Float(output.y), in: &u)
    let w = SIMD2(Float(size.x), Float(size.y)), o = SIMD2(Float(output.x), Float(output.y)), t = SIMD2(Float(targets.size.x), Float(targets.size.y))
    (u.renderSize, u.invRenderSize) = (w, 1 / w)
    (u.outputSize, u.invOutputSize) = (o, 1 / o)
    (u.textureSize, u.invTextureSize) = (t, 1 / t)
    let upscaled = Float(targets.output.width), ratio = upscaled / w.x, phases = UInt32(max(8, (8 * ratio * ratio).rounded())), i = frameIndex % phases + 1
    let pixel = SIMD2(Self.halton(i, 2) - 0.5, Self.halton(i, 3) - 0.5)
    u.jitter = pixel * SIMD2(2, -2) / w

    let first = cut || old.frameIndex == 0
    u.prevViewProj = first ? u.viewProj : old.viewProj
    (u.prevRayX, u.prevRayY, u.prevRayZ) = first ? (u.rayX, u.rayY, u.rayZ) : (old.rayX, old.rayY, old.rayZ)
    u.prevCamera = first ? u.camera : old.camera
    (u.prevRenderSize, u.invPrevRenderSize) = first ? (w, 1 / w) : (old.renderSize, old.invRenderSize)
    u.prevJitter = first ? u.jitter : old.jitter

    u.sunDirection = SIMD4(sky.direction, cos(sky.angularRadius))
    u.sunColor = SIMD4(sky.color, sky.isSun ? 1 : 0)
    u.skyAmbient = sky.ambient
    u.time = Float(frame.time.truncatingRemainder(dividingBy: 3600))
    u.deltaTime = frame.deltaTime
    u.wind = SIMD4(env.wind.x, env.wind.y, u.time, first ? u.time : old.time)
    u.storm = SIMD4(env.storm.center.x, env.storm.center.y, env.storm.active ? env.storm.radius : 1e6, env.storm.cameraInside)
    (u.snowCover, u.snowfall, u.wetness, u.foliage) = (env.snowCover, env.snowfall, env.wetness, env.foliage)
    (u.indoors, u.cloudCover) = (env.indoors, env.cloudCover)
    u.frameIndex = frameIndex
    u.lodScale = lodScale(c)
    u.mipBias = log2(w.x / upscaled) - 0.25
    (u.fogDensity, u.fogHeight, u.fogColor) = (sky.fogDensity, sky.fogHeight, SIMD4(sky.fogColor, 0))
    (u.lens.z, u.lens.w) = (Float(targets.pyramid.mipmapLevelCount), 0.45)
    u.effort.x = lerp(IndirectPass.effort.full, IndirectPass.effort.least, allocation?.dynamic == true ? pacing.thrift : 0)

    if cut { u.flags.insert(.cut) }
    if settings.rtShadows { u.flags.insert(.shadows) }
    if settings.rtGlobalIllumination { u.flags.insert(.globalIllumination) }
    if settings.rtReflections { u.flags.insert(.reflections) }
    if settings.volumetrics { u.flags.insert(.volumetrics) }
    if let s = scene.openSky {
      u.flags.insert(.skyMap)
      u.openSkyMap = SIMD4(s.area.x, s.area.y, 1 / s.area.z, 1 / s.area.w)
    }
    if let g = scene.grid {
      u.flags.insert(.lights)
      u.lightGridOrigin = SIMD4(g.origin, 1 / LightGrid.cell.x)
      u.lightGridSize = SIMD4(UInt32(g.size.x), UInt32(g.size.y), UInt32(g.size.z), 0)
    }
    uniforms = u
  }

  // MARK: Images

  /// Writes a shared bgra8 texture as PNG.
  @discardableResult
  public static func writePNG(_ t: any MTLTexture, to url: URL) -> Bool {
    var px = [UInt8](repeating: 0, count: t.width * t.height * 4)
    t.getBytes(&px, bytesPerRow: t.width * 4, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0)
    let info = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    guard let ctx = CGContext(data: &px, width: t.width, height: t.height, bitsPerComponent: 8, bytesPerRow: t.width * 4,
                              space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info), let image = ctx.makeImage(),
      let dst = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return false }
    CGImageDestinationAddImage(dst, image, nil)
    return CGImageDestinationFinalize(dst)
  }
}

// MARK: Single assets, for tools

extension Renderer {
  /// Loads a prop by name or a mesh file by path. Use the same string as `PropInstance.mesh`. Returns its bounds.
  public func loadMesh(_ name: String) throws -> AABB {
    let path = name.hasSuffix(".hfa") ? URL(fileURLWithPath: name) : AssetLocator.asset("props/\(name).hfa")
    let i = try scene.load(meshFile: path, name: name)
    try scene.finishLoading()
    return scene.info(i).bounds
  }

  /// Loads a character. Returns the name of its mesh file.
  public func loadSkin(_ id: String) throws -> String {
    let file = roster()[id] ?? id
    guard scene.skin(id, mesh: file) != nil else { throw RenderError.resource("character \(id)") }
    return file
  }

  /// Loads chunks by id or path. Returns their bounds.
  public func loadChunks(_ names: [String]) throws -> AABB {
    var box = AABB.empty
    for n in names {
      let f = try HFAFile(url: Self.chunkURL(n)), meta = try f.meta(ChunkMeta.self)
      box.grow(meta.bounds)
    }
    try WorldLoader(scene: scene).load(count: names.count, chunk: { i in
      let f = try HFAFile(url: Self.chunkURL(names[i]))
      return (try ChunkSource(f, id: names[i]), f)
    }, progress: { _, _ in })
    return box
  }

  private static func chunkURL(_ name: String) -> URL { name.hasSuffix(".hfa") ? URL(fileURLWithPath: name) : AssetLocator.asset("world/chunks/\(name).hfa") }

  /// A sphere, a wall and a floor for each material, side by side. Texture coordinates are metres, as on buildings. Returns the bounds.
  public func loadMaterials(_ names: [String], stage: Bool = true) throws -> AABB {
    let s = MeshSketch(), columns = names.count <= 5 ? names.count : Int(Float(names.count).squareRoot().rounded(.up))
    for (i, n) in names.enumerated() {
      let x = Float(i % columns) * 1.7, z = -Float(i / columns) * 2.6
      s.quad(n, SIMD3(x - 0.8, 0, z + 1), SIMD3(x + 0.8, 0, z + 1), SIMD3(x + 0.8, 0, z - 0.8), SIMD3(x - 0.8, 0, z - 0.8))
      s.box(n, SIMD3(x - 0.8, 0, z - 0.95), SIMD3(x + 0.8, 1.5, z - 0.8))
      s.sphere(n, SIMD3(x, 0.52, z), 0.5, segments: 64)
    }
    let part = s.finish()
    if stage { floor(s, radius: 14 + simd_length(part.bounds.extent), y: -0.01) }
    let ground = s.finish()
    try s.withSource("materials") { v in
      func section(_ p: (submeshes: [Submesh], bounds: AABB)) -> ChunkSource.Section { .init(role: .exterior, bounds: p.bounds, drawDistance: .infinity, lods: [LodSource(maxDistance: 1e9, submeshes: p.submeshes)]) }
      let c = ChunkSource(id: "materials", vertices: v, sections: stage ? [section(part), section(ground)] : [section(part)])
      nonisolated(unsafe) let source = c
      try WorldLoader(scene: scene).load(count: 1, chunk: { _ in (source, nil) }, progress: { _, _ in })
    }
    return part.bounds
  }

  private func floor(_ s: MeshSketch, radius r: Float, y: Float) {
    var d = MaterialGuess.blank
    d.baseColor = SIMD4(0.32, 0.32, 0.33, 1)
    d.roughness = 0.75
    scene.materials.define("stage_floor", d)
    s.quad("stage_floor", SIMD3(-r, y, r), SIMD3(r, y, r), SIMD3(r, y, -r), SIMD3(-r, y, -r))
  }

  /// A plain floor to stand a single asset on.
  public func loadStage(radius r: Float, y: Float) throws {
    let s = MeshSketch()
    floor(s, radius: r, y: y)
    let part = s.finish()
    try s.withSource("stage") { v in
      let c = ChunkSource(id: "stage", vertices: v, sections: [.init(role: .terrain, bounds: part.bounds, drawDistance: .infinity, lods: [LodSource(maxDistance: 1e9, submeshes: part.submeshes)])])
      nonisolated(unsafe) let source = c
      try WorldLoader(scene: scene).load(count: 1, chunk: { _ in (source, nil) }, progress: { _, _ in })
    }
  }

  /// Mesh file of each character id.
  func roster() -> [String: String] {
    guard let d = try? Data(contentsOf: AssetLocator.asset("characters/roster.json")), let list = try? JSONDecoder().decode([SkinDef].self, from: d) else { return [:] }
    return Dictionary(list.map { ($0.id, $0.mesh) }, uniquingKeysWith: { a, _ in a })
  }
}
