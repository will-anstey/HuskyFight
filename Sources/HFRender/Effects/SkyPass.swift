import Foundation
import HFCore
import Metal
import simd

/// Air, clouds, sun, moon and stars. See EffectsAtmosphere.metal.
///
/// Costs next to nothing while the light stands still: tables are redrawn only when the sun or the weather changes, and clouds are drawn
/// one tile at a time into a map that is shown when it is finished.
final class SkyPass {
  private static let cloudSize = 1536, tile = 64, period: Float = 6

  private let transmittance, multiple, scattered, forward: any MTLTexture
  private let clouds: [any MTLTexture]
  private let table, tiles, map, background, measure: any MTLComputePipelineState
  private var mapView: (texture: any MTLTexture, view: any MTLTexture)?

  // Light, worked out when the key changes.
  private var key = SIMD8<Float>(repeating: .nan)
  private(set) var state = SkyLighting()
  private var tableChanged = true, mapAge = 1000

  // Clouds. `order` holds the maps that are shown first and second, then the one being drawn.
  private var order = [0, 1, 2]
  private var drawnAt = [SIMD2<Float>](repeating: SIMD2(), count: 3)
  private var moved = SIMD2<Float>()
  private var blend: Float = 0
  private var nextTile = 0
  /// `hurry` until a map in the new light is finished, `restart` for the one frame in which it begins.
  private var empty = true, hurry = false, restart = false

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let files = ["EffectsCommon", "EffectsAtmosphere"]
    transmittance = try gpu.texture("transmittance", .rgba16Float, 256, 64)
    multiple = try gpu.texture("multiple scattering", .rgba16Float, 32, 32)
    scattered = try gpu.texture("sky table", .rgba16Float, 256, 128)
    forward = try gpu.texture("sky glow", .rgba16Float, 256, 128)
    clouds = try (0..<3).map { try gpu.texture("clouds \($0)", .rgba16Float, Self.cloudSize, Self.cloudSize) }
    let p = try Pipelines(shaders, ["makeTransmittance", "makeMultiple", "makeSkyTable", "drawClouds", "drawSkyMap", "drawBackground", "measureSky"].map { ($0, files) })
    (table, tiles, map, background, measure) = (p["makeSkyTable"], p["drawClouds"], p["drawSkyMap"], p["drawBackground"], p["measureSky"])
    let t = try gpu.argumentTable("sky tables", buffers: 1, textures: 2)
    t.setTexture(transmittance.gpuResourceID, index: 0)
    t.setTexture(multiple.gpuResourceID, index: 1)
    try gpu.run("sky tables") { e in
      try e.dispatch(p["makeTransmittance"], t, SIMD3(256, 64, 1))
      e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch)
      try e.dispatch(p["makeMultiple"], t, SIMD3(32, 32, 1))
    }
  }

  // MARK: Light

  /// Works out all colours of the sky. Returns what the renderer needs to know about them.
  func light(_ e: EnvironmentState, _ k: inout EffectsUniforms) -> SkyLighting {
    let storm = e.storm.active ? e.storm.cameraInside : 0
    let now = SIMD8<Float>((e.timeOfDay * 600).rounded(), e.dayOfYear.rounded(), (e.cloudCover * 100).rounded(), (e.snowCover * 50).rounded(), (storm * 50).rounded(), (e.snowfall * 50).rounded(), 0, 0)
    if now == key { return state }
    let sameSky = now.lowHalf == key.lowHalf
    key = now
    mapAge = 1000
    if !sameSky { tableChanged = true; hurry = true; restart = true }

    let sky = SunModel.place(clock: e.timeOfDay, day: e.dayOfYear), sun = sky.sun, moon = sky.moon
    let top = SIMD3<Float>(23.5, 23, 22.4), cloud = saturate(e.cloudCover), grey = smoothstep01((cloud - 0.5) / 0.4)
    // The eye adapts to dusk. The gain does the same, so that twilight does not drown in black.
    let dusk = smoothstep01((0.05 - sun.y) / 0.24), gain = exp(dusk * 4.6), night = smoothstep01((-0.015 - sun.y) / 0.17)
    let high = smoothstep01((moon.y - 0.01) / 0.2), moonColor = SIMD3<Float>(0.066, 0.084, 0.120) * (0.35 + 0.65 * sky.phase) * high * night
    let isSun = sun.y > -0.018, through = SunModel.transmittance(sun)
    // Clouds and falling snow take direct light away. In the storm next to nothing is left.
    let direct = lerp(1, 0.015, grey) * lerp(1, 0.3, saturate(e.snowfall)) * lerp(1, 0.05, storm)

    state.isSun = isSun
    state.direction = isSun ? sun : moon.y > 0.03 ? moon : simd_normalize(SIMD3(moon.x, 0.4, moon.z))
    state.color = (isSun ? top * through : moonColor) * direct
    state.angularRadius = lerp(0.00465, 0.05, max(grey, storm))

    // Radiance of the sky by night: moonlight in the air is part of the tables, this is the rest.
    let airglow = SIMD3<Float>(0.0042, 0.0052, 0.0088) * night, city = SIMD3<Float>(0.030, 0.0215, 0.0135) * night * (1 + 1.2 * cloud)
    let light = top * gain
    let clear = SunModel.clearSky(SIMD3(0.35, 0.75, 0.35), sun: sun, light: light) + SunModel.clearSky(SIMD3(0.35, 0.75, 0.35), sun: moon, light: moonColor) + airglow
    let atClouds = top * SunModel.transmittance(sun, height: 2) * gain * smoothstep01((sun.y + 0.075) / 0.075) + moonColor
    let skyAtClouds = clear * lerp(1.1, 0.75, grey) + city * 0.7

    let source = isSun ? sun : moon, lift = max(source.y, 0.06)
    let overcast = (atClouds * lift * 0.36 + skyAtClouds * 0.8) * SIMD3(0.97, 1, 1.03)
    let overhead = simd_mix(clear * 1.25, overcast, SIMD3(repeating: smoothstep01(cloud))) + city * 0.25
    let albedo = lerp(SIMD3<Float>(0.13, 0.125, 0.115), SIMD3<Float>(0.62, 0.65, 0.68), saturate(e.snowCover))
    let ground = albedo * (state.color * max(state.direction.y, 0) + overhead)

    k.sun = SIMD4(sun, sun.y > -0.03 ? 420 * (1 - grey) : 0)
    k.sunLight = SIMD4(light, lerp(1.0, 2.2, max(grey, saturate(e.snowfall))))
    k.moon = SIMD4(moon, moon.y > -0.03 && sun.y < 0.12 ? lerp(0.25, 1.1, night) * (1 - grey) : 0)
    k.moonLight = SIMD4(moonColor, smoothstep01((-0.07 - sun.y) / 0.13) * 0.34 * (1 - 0.55 * sky.phase * high) * (1 - grey))
    k.night = SIMD4(airglow, 0)
    k.city = SIMD4(city, 5.5)
    k.ground = SIMD4(ground, 0)
    k.cloud = SIMD4(cloud, lerp(1.25, 0.75, grey), lerp(0.95, 1.2, grey), lerp(26, 18, grey))
    k.cloudLight = SIMD4(atClouds, 1 - smoothstep01((cloud - 0.5) / 0.25))
    k.cloudSky = SIMD4(skyAtClouds, 0.65 * (1 - grey) * smoothstep01(cloud / 0.2))
    k.star = (SIMD4(sky.stars.0, 0), SIMD4(sky.stars.1, 0), SIMD4(sky.stars.2, 0))

    state.ambient = SunModel.harmonics { d in
      if d.y < 0 { return ground }
      let open = SunModel.clearSky(d, sun: sun, light: light) + SunModel.clearSky(d, sun: moon, light: moonColor) + airglow
      return simd_mix(open, overcast * (0.75 + 0.25 * d.y), SIMD3(repeating: smoothstep01(cloud))) + city * exp(-5.5 * d.y)
    }
    let c = state.ambient.c
    state.fogColor = SIMD3(c.0.x, c.0.y, c.0.z)
    return state
  }

  // MARK: Clouds

  /// Moves the clouds and decides what has to be drawn in this frame.
  func advance(_ f: RenderFrame, _ k: inout EffectsUniforms) {
    let w = f.environment.wind, speed = simd_length(w), along = speed > 0.05 ? w / speed : SIMD2(1, 0)
    moved += along * (5 + speed * 2) * 0.001 * f.deltaTime
    blend += f.deltaTime / Self.period
    let total = Self.tileCount
    if !empty, blend >= 1, nextTile >= total {
      order = [order[1], order[2], order[0]]
      blend = 0
      nextTile = 0
      drawnAt[order[2]] = moved
      restart = false
    } else if restart, !empty {
      // The light has changed: start over with what is being drawn, once.
      nextTile = 0
      drawnAt[order[2]] = moved
      blend = min(blend, 1)
      restart = false
    }
    if empty { drawnAt = [moved, moved, moved]; blend = 0; nextTile = 0 }
    let a = moved - drawnAt[order[0]], b = moved - drawnAt[order[1]]
    k.cloudDrift = SIMD4(a.x, a.y, b.x, b.y)
    k.cloudMix = SIMD4(smoothstep01(blend), 1, 0, 0)
  }

  private static var tileCount: Int { (cloudSize / tile) * (cloudSize / tile) }

  func encode(_ c: EffectsContext, _ s: EffectsShared) {
    let e = c.encoder
    if tableChanged {
      tableChanged = false
      e.dispatch(table, SIMD2(scattered.width, scattered.height), textures: [transmittance, multiple, scattered, forward], constants: s.address)
      e.barrier()
    }

    let sources = [s.noise, transmittance, scattered, forward]
    if empty || (hurry && c.frame.camera.cut) {
      // Nothing to show yet: draw a whole map at once and use it twice.
      for i in order.prefix(2) {
        drawnAt[i] = moved
        e.dispatch(tiles, SIMD2(Self.cloudSize, Self.cloudSize), textures: sources + [clouds[i]], buffers: [e.constants(SIMD4<Float>(0, 0, moved.x, moved.y))], constants: s.address)
      }
      (empty, hurry, restart, nextTile, blend) = (false, false, false, 0, 0)
      drawnAt[order[2]] = moved
      e.barrier()
    } else if nextTile < Self.tileCount {
      let columns = Self.cloudSize / Self.tile, rate = Float(Self.tileCount) * c.frame.deltaTime / Self.period
      let n = min(Self.tileCount - nextTile, hurry ? 48 : max(1, Int((rate * 1.05).rounded(.up)))), from = drawnAt[order[2]]
      for i in nextTile..<nextTile + n {
        let origin = SIMD4<Float>(Float(i % columns * Self.tile), Float(i / columns * Self.tile), from.x, from.y)
        e.dispatch(tiles, SIMD2(Self.tile, Self.tile), textures: sources + [clouds[order[2]]], buffers: [e.constants(origin)], constants: s.address)
      }
      nextTile += n
      if nextTile >= Self.tileCount, hurry { hurry = false; blend = 1 }
    }

    mapAge += 1
    let sky = c.targets.sky
    if mapView?.texture !== sky, let v = sky.makeTextureView(pixelFormat: sky.pixelFormat, textureType: .type2D, levels: 0..<1, slices: 0..<1) { mapView = (sky, v); mapAge = 1000 }
    if mapAge >= 8, let v = mapView?.view {
      mapAge = 0
      e.dispatch(map, SIMD2(sky.width, sky.height), textures: [scattered, forward, clouds[order[0]], clouds[order[1]], v], constants: s.address)
      e.barrier()
      e.compute.generateMipmaps(texture: sky)
      e.barrier()
      e.dispatch(measure, SIMD2(1, 1), group: SIMD2(1, 1), textures: [sky], buffers: [s.ambient.gpuAddress])
      e.barrier()
    }
  }

  func encodeBackground(_ c: EffectsContext, _ s: EffectsShared) {
    c.encoder.dispatch(background, c.renderSize, textures: [c.targets.depth, c.targets.lit, scattered, forward, clouds[order[0]], clouds[order[1]], transmittance, c.targets.exposure], constants: s.address)
  }

  /// Tables of the clear sky, for passes that need its colour in some direction.
  var tables: [any MTLTexture] { [scattered, forward] }
}
