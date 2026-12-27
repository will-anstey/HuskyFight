import Foundation
import HFCore
import Metal
import simd

/// Mirror of `Finish` in EffectsTone.metal, where the fields are explained.
struct FinishConstants {
  var tone = SIMD4<Float>(1, 0.72, 1, 1), balance = SIMD4<Float>(1, 1, 1, 1)
  var shadows = SIMD4<Float>(1, 1, 1, 0.05), lights = SIMD4<Float>(1, 1, 1, 0.1)
  var screen = SIMD4<Float>()
  var gamutX = SIMD4<Float>(1, 0, 0, 0), gamutY = SIMD4<Float>(0, 1, 0, 0), gamutZ = SIMD4<Float>(0, 0, 1, 1)
  var size = SIMD4<Float>()
}

/// Everything after upscaling: motion blur, bloom, the blur behind menus, and the final image. See EffectsFinish.metal.
final class FinishPass {
  private let gpu: GPU
  private let first, down, up, tiles, motion: any MTLComputePipelineState
  private let finals: [UInt: any MTLRenderPipelineState]
  private let frost: any MTLTexture

  // Textures that depend on the size of the output.
  private var built = SIMD2(0, 0)
  /// Smaller and smaller copies of the image, and what is blurred back together from them.
  private var small: [any MTLTexture] = [], bloom: [any MTLTexture] = [], wide: [any MTLTexture] = []
  private var moved: (tiles: any MTLTexture, image: any MTLTexture)?
  private var usesMotion = false

  static let files = ["EffectsCommon", "EffectsTone", "EffectsFinish"]
  static let formats: [MTLPixelFormat] = [.bgra8Unorm_srgb, .rgba16Float]

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    self.gpu = gpu
    let p = try Pipelines(shaders, ["bloomFirst", "bloomDown", "bloomUp", "motionTiles", "motionBlur", "frostSeed", "frostGrow", "frostBake"].map { ($0, Self.files) })
    (first, down, up, tiles, motion) = (p["bloomFirst"], p["bloomDown"], p["bloomUp"], p["motionTiles"], p["motionBlur"])
    finals = Dictionary(uniqueKeysWithValues: try Self.formats.map { ($0.rawValue, try shaders.fullScreen("finishFragment", Self.files, format: $0, vertex: "finishVertex")) })
    frost = try Self.growFrost(gpu, p)
  }

  /// Lets ice crystals grow in from the rim of a small lattice, and keeps when each place froze.
  private static func growFrost(_ gpu: GPU, _ p: Pipelines) throws -> any MTLTexture {
    let w = 640, h = 400, steps = 520
    let states = try (0..<2).map { try gpu.texture("frost \($0)", .r32Float, w, h) }, time = try gpu.texture("frost time", .r32Float, w, h)
    let out = try gpu.texture("frost", .rgba8Unorm, w, h, mips: 4), clock = try gpu.buffer(steps * 16, "frost steps")
    for i in 0..<steps { (clock.contents() + i * 16).storeBytes(of: SIMD2<Float>(Float(i) / Float(steps), 0), as: SIMD2<Float>.self) }
    func table(_ t: [any MTLTexture]) throws -> ArgumentTable {
      let a = try gpu.argumentTable("frost", buffers: 3, textures: 4)
      for (i, x) in t.enumerated() { a.setTexture(x.gpuResourceID, index: i) }
      return a
    }
    let seed = try table([states[0], time]), grow = [try table([states[0], states[1], time]), try table([states[1], states[0], time])], bake = try table([states[steps & 1], time, out])
    let size = SIMD3(w, h, 1)
    try gpu.run("frost") { e in
      try e.dispatch(p["frostSeed"], seed, size)
      for i in 0..<steps {
        e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch)
        grow[i & 1].setAddress(clock.gpuAddress + UInt64(i * 16), index: 2)
        try e.dispatch(p["frostGrow"], grow[i & 1], size)
      }
      e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch)
      try e.dispatch(p["frostBake"], bake, size)
      e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .blit)
      e.generateMipmaps(texture: out)
    }
    gpu.targets.remove(states + [time, clock], idle: true)
    return out
  }

  private func resize(_ size: SIMD2<Int>) throws {
    if size == built { return }
    gpu.targets.remove(small + bloom + wide + (moved.map { [$0.tiles, $0.image] } ?? []))
    (built, small, bloom, wide, moved) = (size, [], [], [], nil)
    var s = size
    while small.count < 7, min(s.x, s.y) >= 12 {
      s = (s &+ 1) / 2
      small.append(try gpu.texture("small \(small.count)", .rg11b10Float, s.x, s.y))
    }
    bloom = try small.dropLast().enumerated().map { try gpu.texture("bloom \($0.offset)", .rg11b10Float, $0.element.width, $0.element.height) }
    wide = try small.dropFirst().prefix(3).enumerated().map { try gpu.texture("wide \($0.offset)", .rg11b10Float, $0.element.width, $0.element.height) }
    gpu.targets.commit()
  }

  func encode(_ c: EffectsContext) {
    let e = c.encoder, output = c.targets.output
    do { try resize(SIMD2(output.width, output.height)) } catch { log.error("\(error)"); return }
    func area(_ t: any MTLTexture) -> SIMD2<Int> { SIMD2(t.width, t.height) }

    usesMotion = c.settings.motionBlur && c.frame.menuBlur <= 0 && !c.frame.camera.cut
    if usesMotion {
      let size = (c.targets.size &+ 15) / 16
      if moved == nil, let a = try? gpu.texture("motion tiles", .rg16Float, size.x, size.y), let b = try? gpu.texture("motion blur", .rgba16Float, output.width, output.height) {
        moved = (a, b)
        gpu.targets.commit()
      }
      if let m = moved {
        e.pass("motion blur")
        e.dispatch(tiles, size, textures: [c.targets.motion, m.tiles])
        e.barrier()
        // The shutter is open for half of the time between two pictures at 60 Hz.
        let shutter = min(1, 0.5 / 60 / max(c.frame.deltaTime, 1e-3))
        e.dispatch(motion, area(output), textures: [output, c.targets.motion, c.targets.depth, m.tiles, m.image], constants: e.constants(shutter))
        e.barrier()
      }
    }

    e.pass("bloom")
    e.dispatch(first, area(small[0]), textures: [image(c), c.targets.exposure, small[0]])
    for i in 1..<small.count { e.barrier(); e.dispatch(down, area(small[i]), textures: [small[i - 1], small[i]]) }
    var last = small[small.count - 1]
    for i in bloom.indices.reversed() {
      e.barrier()
      e.dispatch(up, area(bloom[i]), textures: [last, small[i], bloom[i]], constants: e.constants(Float(i == 0 ? 0.72 : 0.62)))
      last = bloom[i]
    }
    if c.frame.menuBlur > 0, small.count > 4 {
      last = small[4]
      for i in wide.indices.reversed() { e.barrier(); e.dispatch(up, area(wide[i]), textures: [last, small[i + 1], wide[i]], constants: e.constants(Float(1))); last = wide[i] }
    }
    e.barrier()
  }

  private func image(_ c: EffectsContext) -> any MTLTexture { usesMotion ? moved?.image ?? c.targets.output : c.targets.output }

  /// The look for the light and the weather of a frame.
  func constants(_ c: EffectsContext, _ light: SkyLighting, target: DisplayTarget) -> FinishConstants {
    var k = FinishConstants()
    let f = c.frame, e = f.environment, storm = e.storm.active ? e.storm.cameraInside : 0
    let height = light.isSun ? light.direction.y : -0.2, day = smoothstep01((height - 0.06) / 0.2), night = light.isSun ? smoothstep01(-height / 0.05) : 1, gold = max(0, 1 - day - night)
    // Snow is white, not grey.
    let snow = saturate(e.snowCover * 1.2) * (1 - night), lift = 1 + 0.30 * snow + 0.12 * day - 0.25 * storm
    func mix(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> { a + (b - a) * t }
    k.tone = SIMD4(max(target.peak, 1), 0.64, lift, 1.10)
    k.balance = SIMD4(mix(mix(SIMD3(1, 1, 1), SIMD3(0.95, 1, 1.10), gold), SIMD3(0.92, 1, 1.08), storm), 1.08 - 0.10 * night - 0.18 * storm)
    k.shadows = SIMD4(mix(SIMD3(0.97, 1, 1.05), SIMD3(0.92, 0.99, 1.10), max(night, storm)), 0.050 + 0.025 * night + 0.03 * storm)
    k.lights = SIMD4(mix(SIMD3(1.015, 1, 0.985), SIMD3(1, 1, 1), storm), 0.10)
    k.screen = SIMD4(saturate(f.damageVignette), saturate(f.frost), saturate(f.menuBlur), saturate(f.fade))
    // In gamma 2 space the steps of an 8 bit display are about 1 / 255 wide, those of an extended range display much smaller.
    let dither: Float = target.format == .rgba16Float ? 0.001 : 0.0042
    if target.wideGamut { (k.gamutX, k.gamutY, k.gamutZ) = (SIMD4(0.82246, 0.17754, 0, 0), SIMD4(0.03319, 0.96681, 0, 0), SIMD4(0.01708, 0.07240, 0.91052, 0)) }
    let size = SIMD2(Float(c.targets.display.x), Float(c.targets.display.y))
    (k.gamutX.w, k.gamutY.w, k.gamutZ.w) = (dither, Float(f.time.truncatingRemainder(dividingBy: 3600)), size.x / size.y)
    k.size = SIMD4(lowHalf: size, highHalf: 1 / size)
    return k
  }

  func encodeFinal(_ c: EffectsContext, into e: any MTL4RenderCommandEncoder, target: DisplayTarget, constants k: UInt64) {
    guard let p = finals[target.format.rawValue], small.count > 4 else { return }
    guard c.encoder.use(p, in: e, textures: [image(c), c.targets.exposure, bloom[0], wide[0], bloom[3], frost], constants: k) else { return }
    e.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
  }
}
