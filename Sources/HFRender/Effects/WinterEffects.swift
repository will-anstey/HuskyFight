import Foundation
import HFCore
import Metal
import simd

/// Sky, weather, storm, particles and the final image of the game.
final class WinterEffects: EffectsModule {
  private let shared: EffectsShared
  private let sky: SkyPass
  private let air: AirPass
  private let finish: FinishPass
  private let grass: GrassPass
  private let shards: ShardPass
  private let snow: SnowPass
  private let bursts: BurstPass
  private var light = SkyLighting()

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    shared = try EffectsShared(gpu, shaders)
    sky = try SkyPass(gpu, shaders)
    air = try AirPass(gpu, shaders)
    finish = try FinishPass(gpu, shaders)
    grass = try GrassPass(gpu, shaders)
    shards = try ShardPass(gpu, shaders)
    snow = try SnowPass(gpu, shaders)
    bursts = try BurstPass(gpu, shaders)
  }

  func lighting(for frame: RenderFrame) -> SkyLighting {
    light = sky.light(frame.environment, &shared.k)
    let e = frame.environment, storm = e.storm.active ? e.storm.cameraInside : 0
    // For rays of the renderer: mirror images and glass have to fade like the rest of the picture.
    light.fogDensity = 0.0004 + 0.0004 * e.wetness + 0.0026 * e.snowfall + 0.05 * storm
    light.fogHeight = lerp(90, 400, max(storm, e.snowfall))
    return light
  }

  func lights(for frame: RenderFrame) -> [DynamicLight] {
    bursts.prepare(frame)
    return bursts.lights
  }

  var sunlight: (map: any MTLTexture, axes: SunAxes)? {
    let k = shared.k
    return (air.sun.map, SunAxes(x: k.mapX, y: k.mapY, z: k.mapZ, scale: k.mapScale))
  }

  func encodeSky(_ c: EffectsContext) {
    sky.advance(c.frame, &shared.k)
    shards.prepare(c.frame)
    snow.prepare(c.frame)
    air.prepare(c, light, &shared.k)
    shared.upload(c.encoder)
    sky.encode(c, shared)
  }

  func encodeCulling(_ c: EffectsContext) { grass.prepare(c) }
  func encodeGeometry(_ c: EffectsContext, into r: any MTL4RenderCommandEncoder) { grass.encode(c, shared, into: r) }

  func encodeRays(_ c: EffectsContext) {
    shards.encodePaths(c.encoder)
    bursts.encodeFloors(c.encoder)
  }

  func encodeBackground(_ c: EffectsContext) { sky.encodeBackground(c, shared) }

  func encodeAtmosphere(_ c: EffectsContext) {
    air.encodeGrid(c, shared)
    air.encodeApply(c, shared, sky: sky.tables)
  }

  func encodePost(_ c: EffectsContext) { finish.encode(c) }

  func encodeComposite(_ c: EffectsContext, into e: any MTL4RenderCommandEncoder, target: DisplayTarget) {
    let address = c.encoder.constants(finish.constants(c, light, target: target))
    finish.encodeFinal(c, into: e, target: target, constants: address)
    // Small things are drawn at full resolution over the picture. Behind a blurred menu they would stay sharp.
    if c.frame.menuBlur > 0 { return }
    shards.encode(c, shared, sun: air.sun.map, into: e, target: target, constants: address)
    bursts.encode(c, shared, sun: air.sun.map, air: air.volume, into: e, target: target, constants: address)
    snow.encode(c, shared, sun: air.sun.map, air: air.volume, into: e, target: target, constants: address)
  }
}
