import Foundation
import HFCore
import Metal
import simd

/// Snowfall, and the snow in the storm. See EffectsSnow.metal.
final class SnowPass {
  private struct Layer {
    var box = SIMD4<Float>(), shift = (SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>()), speed = SIMD4<Float>(), look = SIMD4<Float>(), info = SIMD4<UInt32>()
  }
  /// Side of the box and radius of a flake in metres, and flakes at full strength. Flakes far away are lumps, or nobody would see them.
  private static let sizes: [(side: Float, radius: Float, count: Float)] = [(11, 0.0058, 6400), (34, 0.013, 16000), (100, 0.042, 18000)]
  private static let falls: [Double] = [0.8, 1.05, 1.3, 1.6]

  private let draw: [UInt: any MTLRenderPipelineState]
  private var calm = SIMD3<Double>(), wild = SIMD3<Double>()      // way of the air so far, y: seconds
  private var camera = SIMD3<Float>(), moving = SIMD3<Float>(), calmWind = SIMD3<Float>(), wildWind = SIMD3<Float>()
  private var layers: [(layer: Layer, groups: Int)] = []

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    draw = try FinePipelines.make(gpu, shaders, "snow", ["LightCommon", "EffectsCommon", "EffectsTone", "EffectsFine", "EffectsSnow"])
    layers.reserveCapacity(Self.sizes.count * 2)
  }

  /// Once for each frame.
  func prepare(_ f: RenderFrame) {
    let e = f.environment, dt = Double(min(max(f.deltaTime, 0), 0.1)), p = f.camera.position, t = f.time
    moving = f.camera.cut || f.deltaTime <= 0 ? .zero : (p - camera) / f.deltaTime
    if simd_length(moving) > 90 { moving = .zero }
    camera = p
    calmWind = SIMD3(e.wind.x * 0.9, 0, e.wind.y * 0.9)
    // Along the wall in the direction in which it turns, and a little inwards. It comes in gusts.
    let out = SIMD2(p.x, p.z) - e.storm.center, d = simd_length(out), n = d > 1 ? out / d : SIMD2(1, 0)
    let gust = Float(15 + 3 * sin(t * 0.9) + 2 * sin(t * 2.3 + 1)), way = SIMD2(-n.y, n.x) * gust - n * 4
    wildWind = SIMD3(way.x, 0, way.y)
    calm += SIMD3(Double(calmWind.x) * dt, dt, Double(calmWind.z) * dt)
    wild += SIMD3(Double(wildWind.x) * dt, dt, Double(wildWind.z) * dt)

    layers.removeAll(keepingCapacity: true)
    let ahead = direction(yaw: f.camera.yaw, pitch: f.camera.pitch), toWall = e.storm.active ? e.storm.radius - d : .infinity
    let shutter = min(Float(max(f.deltaTime, 1.0 / 240)), 1.0 / 60) * 0.6
    for (i, s) in Self.sizes.enumerated() {
      func add(_ way: SIMD3<Double>, _ wind: SIMD3<Float>, fall: Double, strength: Float, swing: Float, storm: Bool) {
        let groups = Int((s.count * strength / 64).rounded(.up))
        if groups < 1 { return }
        var l = Layer()
        let side = Double(s.side)
        func moved(_ c: Int) -> SIMD4<Float> {
          let m = SIMD3(way.x, -way.y * Self.falls[c] * fall, way.z)
          return SIMD4(Float(m.x.truncatingRemainder(dividingBy: side)), Float(m.y.truncatingRemainder(dividingBy: side)), Float(m.z.truncatingRemainder(dividingBy: side)), 0)
        }
        l.box = SIMD4(p + ahead * s.side * 0.36, s.side)
        l.shift = (moved(0), moved(1), moved(2), moved(3))
        l.speed = SIMD4(wind - SIMD3(0, Float(1.15 * fall), 0) - moving, swing)
        l.look = SIMD4(s.radius * (storm ? 0.95 : 1), storm ? 1 : 0.95, storm ? 1 : 0, shutter)
        l.info = SIMD4(UInt32(i * 2 + (storm ? 1 : 0) + 1) &* 7919, 0, 0, 0)
        layers.append((l, groups))
      }
      if e.snowfall > 0.02 && toWall > -s.side { add(calm, calmWind, fall: 1, strength: pow(saturate(e.snowfall), 0.7), swing: 0.12 + 0.04 * simd_length(e.wind), storm: false) }
      if toWall < s.side * 0.86 { add(wild, wildWind, fall: 1.7, strength: 1.6, swing: 0.35, storm: true) }
    }
  }

  func encode(_ c: EffectsContext, _ s: EffectsShared, sun: any MTLTexture, air: any MTLTexture, into r: any MTL4RenderCommandEncoder, target: DisplayTarget, constants k: UInt64) {
    guard !layers.isEmpty, let pipeline = draw[target.format.rawValue] else { return }
    for (layer, groups) in layers {
      guard c.encoder.use(pipeline, in: r, textures: [c.targets.depth, c.targets.exposure, sun, air, s.noise], buffers: [s.address, c.encoder.constants(layer)], constants: k) else { return }
      r.setCullMode(.none)
      r.drawMeshThreadgroups(threadgroupsPerGrid: MTLSize(width: groups, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
  }
}
