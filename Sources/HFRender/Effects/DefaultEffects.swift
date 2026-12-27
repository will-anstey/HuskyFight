import Foundation
import HFCore
import Metal
import simd

/// A plain working version of every effect: clear or grey sky, distance haze, bloom and a neutral tone map. No particles or storm wall.
final class DefaultEffects: EffectsModule {
  private struct SkyConstants { var sun = SIMD4<Float>(), sunLight = SIMD4<Float>(), ground = SIMD4<Float>(), night = SIMD4<Float>(), overcast = SIMD4<Float>() }
  private struct PostConstants {
    var peak: Float = 1, bloom: Float = 0.045, vignette: Float = 0.12, damage: Float = 0, frost: Float = 0, blur: Float = 0, fade: Float = 0, dither: Float = 1 / 255
    var gamutX = SIMD4<Float>(1, 0, 0, 0), gamutY = SIMD4<Float>(0, 1, 0, 0), gamutZ = SIMD4<Float>(0, 0, 1, 0)
  }

  private let gpu: GPU
  private let shaders: ShaderLibrary
  private let skyMap, background, fog, prefilter, down, up: any MTLComputePipelineState
  private var composite: [UInt: any MTLRenderPipelineState] = [:]
  private var skyViews: [any MTLTexture] = []
  private var levels: [any MTLTexture] = []
  private var levelsFor = SIMD2<Int>()

  private var key = SIMD4<Float>(repeating: -1)
  private var state = SkyLighting()
  private var constants = SkyConstants()
  private var changed = true

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    self.gpu = gpu
    self.shaders = shaders
    skyMap = try shaders.compute("skyMap", ["EffectsSky"])
    background = try shaders.compute("skyBackground", ["EffectsSky"])
    fog = try shaders.compute("applyFog", ["EffectsSky"])
    prefilter = try shaders.compute("bloomPrefilter", ["EffectsPost"])
    down = try shaders.compute("bloomDown", ["EffectsPost"])
    up = try shaders.compute("bloomUp", ["EffectsPost"])
  }

  func lighting(for frame: RenderFrame) -> SkyLighting {
    let e = frame.environment
    let k = SIMD4((e.timeOfDay * 600).rounded(), e.dayOfYear.rounded(), (e.cloudCover * 100).rounded(), (e.snowCover * 50).rounded())
    if k != key {
      key = k
      changed = true
      let sun = SunModel.direction(hour: e.timeOfDay, day: e.dayOfYear), top = SIMD3<Float>(23.5, 23, 22.5), cloud = saturate(e.cloudCover)
      let thick = smoothstep01((cloud - 0.35) / 0.55)
      let direct = sun.y > -0.02 ? top * SunModel.transmittance(sun) * lerp(1, 0.02, thick) : SIMD3()
      let night = 1 - smoothstep01((sun.y + 0.16) / 0.16)
      let moonDirection = simd_normalize(SIMD3<Float>(0.45, 0.62, 0.5)), moon = SIMD3<Float>(0.055, 0.075, 0.12) * lerp(1, 0.15, thick)
      state.isSun = sun.y > -0.02
      state.direction = state.isSun ? sun : moonDirection
      state.color = state.isSun ? direct : moon * night
      state.angularRadius = lerp(0.00465, 0.03, thick)
      let nightSky = SIMD3<Float>(0.010, 0.013, 0.024) * night + SIMD3<Float>(0.012, 0.009, 0.006) * night * (0.5 + cloud)
      // Clouds spread the light that they take from the sun.
      let day = top * SunModel.transmittance(simd_normalize(SIMD3(sun.x, max(sun.y, 0.05), sun.z))) * smoothstep01((sun.y + 0.12) / 0.5)
      let overcast = (day * 0.22 + simd_reduce_add(day) / 3 * 0.12) * SIMD3(0.95, 1, 1.06)
      let clear = SunModel.clearSky(SIMD3(0.3, 0.8, 0.3), sun: sun, light: top)
      let up = simd_mix(clear * 1.3, overcast, SIMD3(repeating: smoothstep01(cloud))) + nightSky
      let albedo = lerp(SIMD3<Float>(0.16, 0.15, 0.13), SIMD3<Float>(0.75, 0.78, 0.8), e.snowCover)
      let ground = albedo * (direct * max(sun.y, 0) + up)
      constants = SkyConstants(sun: SIMD4(sun, cloud), sunLight: SIMD4(top, 0), ground: SIMD4(ground, 0), night: SIMD4(nightSky, 0), overcast: SIMD4(overcast, 0))
      state.ambient = SunModel.harmonics { d in
        if d.y < 0 { return ground }
        return simd_mix(SunModel.clearSky(d, sun: sun, light: top), overcast * (0.65 + 0.35 * d.y), SIMD3(repeating: smoothstep01(cloud))) + nightSky
      }
      let c = state.ambient.c
      state.fogColor = SIMD3(c.0.x, c.0.y, c.0.z) * 0.95
    }
    let storm = e.storm.active ? e.storm.cameraInside : 0
    state.fogDensity = 0.00022 + 0.0012 * e.wetness * 0.5 + 0.006 * e.snowfall + 0.05 * storm
    state.fogHeight = lerp(90, 400, max(storm, e.snowfall))
    return state
  }

  func encodeSky(_ c: EffectsContext) {
    let sky = c.targets.sky
    if skyViews.isEmpty { skyViews = (try? gpu.mipViews(sky)) ?? [] }
    if !changed || skyViews.isEmpty { return }
    changed = false
    c.encoder.dispatch(skyMap, SIMD2(sky.width, sky.height), textures: [skyViews[0]], constants: c.encoder.constants(constants))
    c.encoder.barrier()
    c.encoder.compute.generateMipmaps(texture: sky)
    c.encoder.barrier()
  }

  func encodeBackground(_ c: EffectsContext) {
    c.encoder.dispatch(background, c.renderSize, textures: [c.targets.depth, c.targets.lit])
  }

  func encodeAtmosphere(_ c: EffectsContext) {
    c.encoder.dispatch(fog, c.renderSize, textures: [c.targets.depth, c.targets.lit])
  }

  func encodePost(_ c: EffectsContext) {
    let e = c.encoder, output = c.targets.output, size = SIMD2(output.width, output.height)
    if levelsFor != size {
      gpu.targets.remove(levels)
      levelsFor = size
      levels = []
      var s = size / 4
      while levels.count < 6, min(s.x, s.y) >= 4 { levels.append(try! gpu.texture("bloom \(levels.count)", .rg11b10Float, s.x, s.y)); s = s / 2 }
      gpu.targets.commit()
    }
    if levels.isEmpty { return }
    func area(_ t: any MTLTexture) -> SIMD2<Int> { SIMD2(t.width, t.height) }
    e.dispatch(prefilter, area(levels[0]), textures: [output, c.targets.exposure, levels[0]])
    for i in 1..<levels.count { e.barrier(); e.dispatch(down, area(levels[i]), textures: [levels[i - 1], levels[i]]) }
    for i in (0..<levels.count - 1).reversed() { e.barrier(); e.dispatch(up, area(levels[i]), textures: [levels[i + 1], levels[i]]) }
    e.barrier()
  }

  func encodeComposite(_ c: EffectsContext, into e: any MTL4RenderCommandEncoder, target: DisplayTarget) {
    if composite[target.format.rawValue] == nil {
      do { composite[target.format.rawValue] = try shaders.fullScreen("compositeFragment", ["EffectsPost"], format: target.format) } catch { log.error("composite: \(error)") }
    }
    guard let p = composite[target.format.rawValue], !levels.isEmpty else { return }
    var k = PostConstants()
    k.peak = target.peak
    k.damage = c.frame.damageVignette
    k.frost = c.frame.frost
    k.blur = c.frame.menuBlur
    k.fade = c.frame.fade
    if target.format == .rgba16Float { k.dither = 0 }
    if target.wideGamut { (k.gamutX, k.gamutY, k.gamutZ) = (SIMD4(0.82246, 0.17754, 0, 0), SIMD4(0.03319, 0.96681, 0, 0), SIMD4(0.01708, 0.07240, 0.91052, 0)) }
    guard c.encoder.use(p, in: e, textures: [c.targets.output, c.targets.exposure, levels[0], levels[min(2, levels.count - 1)]], constants: c.encoder.constants(k)) else { return }
    e.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
  }
}
