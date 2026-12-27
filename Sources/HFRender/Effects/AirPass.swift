import Foundation
import HFCore
import Metal
import simd

/// What the sun reaches in the whole world, as a depth map seen from the sun. Rays trace it once when the light changes, and a small tile of
/// it in each later frame, so that it follows a world that is still loading.
final class SunMap {
  static let size = SIMD2(4096, 2048), tile = 128

  private struct Job { var corner, stepX, stepY, direction: SIMD4<Float> }
  private struct Axes { var x = SIMD4<Float>(), y = SIMD4<Float>(), z = SIMD4<Float>(), scale = SIMD4<Float>(), job = Job(corner: .zero, stepX: .zero, stepY: .zero, direction: .zero) }

  private let maps: [any MTLTexture]
  private let trace: any MTLComputePipelineState
  private var axes = [Axes(), Axes()]
  /// The map in use, and the one that is being traced if the light has moved.
  private var current = 0, next: Int?
  private var progress = 0, refresh = 0, empty = true
  private var direction = SIMD3<Float>(), bounds = SIMD4<Float>()
  private var tiles: [(origin: SIMD2<Int>, size: SIMD2<Int>, map: Int)] = []

  init(_ gpu: GPU, _ shaders: ShaderLibrary, _ files: [String]) throws {
    maps = try (0..<2).map { try gpu.texture("sun map \($0)", .r16Unorm, Self.size.x, Self.size.y) }
    trace = try shaders.compute("traceSunMap", files)
  }

  var map: any MTLTexture { maps[current] }

  private static func axes(_ sun: SIMD3<Float>, _ bounds: SIMD4<Float>) -> Axes {
    let z = sun, x = simd_normalize(simd_cross(abs(z.y) > 0.999 ? SIMD3(1, 0, 0) : worldUp, z)), y = simd_cross(z, x)
    var lo = SIMD3<Float>(repeating: 1e9), hi = -lo
    for i in 0..<8 {
      let p = SIMD3(i & 1 == 0 ? bounds.x : bounds.x + bounds.z, i & 2 == 0 ? -12 : 110, i & 4 == 0 ? bounds.y : bounds.y + bounds.w)
      let q = SIMD3(simd_dot(p, x), simd_dot(p, y), simd_dot(p, z))
      (lo, hi) = (simd_min(lo, q), simd_max(hi, q))
    }
    let e = hi - lo, corner = x * lo.x + y * lo.y + z * hi.z
    let job = Job(corner: SIMD4(corner, 0), stepX: SIMD4(x * (e.x / Float(size.x)), 0), stepY: SIMD4(y * (e.y / Float(size.y)), 0), direction: SIMD4(-z, e.z))
    return Axes(x: SIMD4(x, -lo.x), y: SIMD4(y, -lo.y), z: SIMD4(z, -lo.z), scale: SIMD4(1 / e, 0.25 / e.z), job: job)
  }

  /// Decides what to trace in this frame. `bounds`: xz corner and size of the world.
  func prepare(sun: SIMD3<Float>, bounds b: SIMD4<Float>, _ k: inout EffectsUniforms) {
    tiles.removeAll(keepingCapacity: true)
    let moved = simd_dot(sun, direction) < 0.99998, all = SIMD2(Self.size.x, Self.size.y)
    if empty || b != bounds || simd_dot(sun, direction) < 0.985 {
      (direction, bounds, empty, next) = (sun, b, false, nil)
      axes[current] = Self.axes(sun, b)
      tiles = [(SIMD2(0, 0), all, current)]
    } else if moved, next == nil {
      direction = sun
      next = 1 - current
      progress = 0
      axes[1 - current] = Self.axes(sun, b)
    }
    if let n = next {
      let rows = 32, height = all.y / rows
      tiles.append((SIMD2(0, progress * height), SIMD2(all.x, height), n))
      progress += 1
      if progress == rows { current = n; next = nil }
    } else if tiles.isEmpty {
      let columns = all.x / Self.tile, count = columns * (all.y / Self.tile)
      // A stride that shares no factor with the count visits every tile.
      refresh = (refresh + 163) % count
      tiles = [(SIMD2(refresh % columns, refresh / columns) &* Self.tile, SIMD2(Self.tile, Self.tile), current)]
    }
    let a = axes[current]
    (k.mapX, k.mapY, k.mapZ, k.mapScale) = (a.x, a.y, a.z, a.scale)
  }

  func encode(_ e: FrameEncoder) {
    for t in tiles {
      e.dispatch(trace, t.size, textures: [maps[t.map]], buffers: [e.constants(SIMD2<UInt32>(UInt32(t.origin.x), UInt32(t.origin.y)))], constants: e.constants(axes[t.map].job))
    }
  }
}

/// Haze, shafts of light, halos around lamps and the storm. See EffectsAir.metal.
final class AirPass {
  private static let cells = SIMD3(160, 104, 64), first: Float = 0.3, last: Float = 240

  let sun: SunMap
  private let grid: any MTLTexture
  private let kept: [any MTLTexture]
  private let fill, apply, march, blocks: any MTLComputePipelineState
  private let gpu: GPU
  /// Two of each: this frame's and the last one's.
  private var stormColor, stormShape: [any MTLTexture]
  /// How far the farthest thing is in each block of their pixels.
  private var stormBlocks: any MTLTexture
  /// The frame that last drew the storm.
  private var stormy = -1
  private var turn: Float = 0, rise: Float = 0
  private var frame = 0

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let files = ["RayCommon", "LightCommon", "EffectsCommon", "EffectsAir"]
    self.gpu = gpu
    sun = try SunMap(gpu, shaders, files)
    grid = try gpu.volume("air", .rgba16Float, Self.cells)
    kept = try (0..<2).map { try gpu.volume("air history \($0)", .rgba16Float, Self.cells) }
    let p = try Pipelines(shaders, ["fillAir", "applyAir", "marchStorm", "stormBlocks"].map { ($0, files) })
    (fill, apply, march, blocks) = (p["fillAir"], p["applyAir"], p["marchStorm"], p["stormBlocks"])
    stormColor = try (0..<2).map { try gpu.texture("storm \($0)", .rgba16Float, 16, 16) }
    stormShape = try (0..<2).map { try gpu.texture("storm shape \($0)", .rg16Float, 16, 16) }
    stormBlocks = try gpu.texture("storm blocks", .r32Float, 2, 2)
  }

  /// The grid of this frame, for things that are drawn over the air.
  var volume: any MTLTexture { grid }

  func prepare(_ c: EffectsContext, _ light: SkyLighting, _ k: inout EffectsUniforms) {
    let e = c.frame.environment, u = c.uniforms, dt = c.frame.deltaTime, camera = c.frame.camera.position
    let known = u.flags.contains(.skyMap), b = known ? SIMD4(u.openSkyMap.x, u.openSkyMap.y, 1 / u.openSkyMap.z, 1 / u.openSkyMap.w) : SIMD4<Float>(-150, -150, 300, 300)
    sun.prepare(sun: light.direction, bounds: b, &k)

    // The lower the sun, the more its light is seen in the air.
    let low = light.isSun ? 1 - smoothstep01((light.direction.y - 0.08) / 0.3) : 0.35, snow = saturate(e.snowfall)
    let rain = e.snowfall <= 0 ? smoothstep01((e.wetness - 0.6) / 0.3) * smoothstep01((e.cloudCover - 0.6) / 0.2) : 0
    let haze: Float = 0.0003 + 0.0005 * low + 0.0004 * e.wetness + 0.0026 * snow + 0.0018 * rain
    k.air = SIMD4(haze, 1 / lerp(70, 260, max(snow, rain)), 0.0016 + 0.0010 * low, 0.0012 * low * (1 - snow) * saturate(e.wetness * 2 + 0.25))
    k.airLight = SIMD4(1, 1, 1, lerp(0.72, 0.6, snow))
    k.grid = SIMD4(Self.first, Self.last, Float(Self.cells.z - 1) / log(Self.last / Self.first), Float(Self.cells.z))
    k.gridSize = SIMD4(Float(Self.cells.x), Float(Self.cells.y), 1 / Float(Self.cells.x), 1 / Float(Self.cells.y))

    let wind = simd_length(e.wind)
    k.weather = SIMD4(snow, rain, saturate(e.snowCover * 1.5) * smoothstep01((wind - 4) / 7), rise)
    if e.storm.active {
      turn += dt * 0.018
      rise += dt * 1.6
      let outside = e.storm.radius - simd_distance(SIMD2(camera.x, camera.z), e.storm.center), near = 1 - smoothstep01((outside - 6) / 30)
      let average = SIMD3(light.ambient.c.0.x, light.ambient.c.0.y, light.ambient.c.0.z)
      k.storm = SIMD4(e.storm.center.x, e.storm.center.y, e.storm.radius, 175)
      k.stormShape = SIMD4(turn, 0.052, near, 1 - near)
      k.stormLight = SIMD4((average * 0.5 + SIMD3(repeating: simd_dot(average, SIMD3(0.2126, 0.7152, 0.0722)) * 0.5)) * SIMD3(1.02, 1.12, 1.22), 0.6)
    } else {
      k.storm = SIMD4(0, 0, 1e6, 175)
      k.stormShape = .zero
    }
  }

  /// Fills the grid. After it, everything can ask what the sun reaches and how much air lies in front of it.
  func encodeGrid(_ c: EffectsContext, _ s: EffectsShared) {
    let e = c.encoder, storm = s.k.stormShape.w > 0, size = (c.targets.size &+ 3) / 4
    frame += 1
    e.pass("sun map")
    sun.encode(e)
    if storm {
      if stormColor[0].width != size.x || stormColor[0].height != size.y { makeStorm(size) }
      let pixels = SIMD2(Float(c.renderSize.x), Float(c.renderSize.y)) / SIMD2(Float(size.x), Float(size.y))
      e.dispatch(blocks, SIMD2(stormBlocks.width, stormBlocks.height), textures: [c.targets.depth, stormBlocks], constants: e.constants(pixels * 8))
    }
    e.barrier()
    e.pass("air grid")
    let now = kept[frame & 1], before = kept[(frame + 1) & 1]
    e.dispatch(fill, SIMD2(Self.cells.x, Self.cells.y), textures: [grid, now, before, sun.map, s.noise], buffers: [s.ambient.gpuAddress], constants: s.address)
    if storm {
      e.pass("storm")
      let i = frame & 1
      e.dispatch(march, size, textures: [stormColor[i], stormShape[i], s.noise, stormColor[1 - i], stormShape[1 - i], stormBlocks],
                 buffers: [s.ambient.gpuAddress, e.constants(UInt32(stormy == frame - 1 ? 0 : 1))], constants: s.address)
      stormy = frame
    }
    e.barrier()
  }

  private func makeStorm(_ size: SIMD2<Int>) {
    do {
      let color = try (0..<2).map { try gpu.texture("storm \($0)", .rgba16Float, size.x, size.y) }, shape = try (0..<2).map { try gpu.texture("storm shape \($0)", .rg16Float, size.x, size.y) }
      let far = try gpu.texture("storm blocks", .r32Float, (size.x + 7) / 8, (size.y + 7) / 8)
      gpu.targets.remove(stormColor + stormShape + [stormBlocks])
      (stormColor, stormShape, stormBlocks) = (color, shape, far)
    } catch { Problems.shared.report("storm: \(error)") }
    gpu.targets.commit()
    stormy = -1
  }

  func encodeApply(_ c: EffectsContext, _ s: EffectsShared, sky: [any MTLTexture]) {
    c.encoder.pass("air")
    c.encoder.dispatch(apply, c.renderSize, textures: [c.targets.depth, c.targets.lit, grid] + sky + [stormColor[frame & 1], stormShape[frame & 1]], buffers: [s.ambient.gpuAddress], constants: s.address)
    c.encoder.barrier()
  }
}
