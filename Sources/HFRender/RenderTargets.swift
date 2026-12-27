import HFCore
import Metal
import simd

/// Textures that live as long as the output size. Internal ones are allocated for the largest render size and used in part.
final class RenderTargets {
  /// The upscaled picture of this frame and the last one, and with frame interpolation the one between them.
  private let outputs: [any MTLTexture]
  let between, nearMotion, farMotion, spreadMotion: (any MTLTexture)?
  /// While this is set, `output` is the picture in between.
  var showsBetween = false
  /// Size of the final image. `output` can be smaller, then the final pass enlarges it.
  let display: SIMD2<Int>
  /// Largest internal size.
  let size: SIMD2<Int>
  let half: SIMD2<Int>

  let albedo, normal, emissive, motion: any MTLTexture
  private let materials, depths: [any MTLTexture]
  let lit, reactive, wideMotion: any MTLTexture
  let shadowRaw, shadowFiltered: any MTLTexture
  private let tiles: [any MTLTexture]
  private let shadows: [any MTLTexture]
  /// Half-size light that is neither sun nor mirror: irradiance / pi, and the direction that it comes from times its luminance.
  let diffuse, direction: any MTLTexture
  /// Unfiltered samples, intermediate results, and normal and depth for the filter. See Indirect.metal.
  let rawDiffuse, rawDirection, scratchDiffuse, scratchDirection, guide: any MTLTexture
  private let diffuseHistory, directionHistory: [any MTLTexture]
  let mirrorRaw, mirrorFiltered: any MTLTexture
  private let reflections: [any MTLTexture]
  let glassTint, glassNormal, glassDepth: any MTLTexture
  let footprint, pyramid: any MTLTexture
  let pyramidViews: [any MTLTexture]
  let depthCells: any MTLBuffer
  /// Octahedral radiance of the sky, y up, with mips. Written by the effects module.
  let sky: any MTLTexture
  let exposure: any MTLTexture
  /// Swaps the textures that hold the current and the previous frame.
  var frame = 0

  var output: any MTLTexture { showsBetween ? between ?? outputs[0] : outputs[frame % outputs.count] }
  var previousOutput: any MTLTexture { outputs[(frame + 1) % outputs.count] }
  var material: any MTLTexture { materials[frame & 1] }
  var previousMaterial: any MTLTexture { materials[(frame + 1) & 1] }
  var depth: any MTLTexture { depths[frame & 1] }
  var previousDepth: any MTLTexture { depths[(frame + 1) & 1] }
  var shadow: any MTLTexture { shadows[frame & 1] }
  var previousShadow: any MTLTexture { shadows[(frame + 1) & 1] }
  var shadowTiles: any MTLTexture { tiles[frame & 1] }
  var previousShadowTiles: any MTLTexture { tiles[(frame + 1) & 1] }
  /// Radiance of mirror images, and how much of the reflection they stand for.
  var reflection: any MTLTexture { reflections[frame & 1] }
  var previousReflection: any MTLTexture { reflections[(frame + 1) & 1] }
  var keptDiffuse: any MTLTexture { diffuseHistory[frame & 1] }
  var previousDiffuse: any MTLTexture { diffuseHistory[(frame + 1) & 1] }
  var keptDirection: any MTLTexture { directionHistory[frame & 1] }
  var previousDirection: any MTLTexture { directionHistory[(frame + 1) & 1] }

  private(set) var all: [any MTLAllocation] = []

  static let gbufferFormats: [MTLPixelFormat] = [.rgba8Unorm_srgb, .rg16Snorm, .rgba8Unorm, .rg11b10Float, .rg16Float]
  static let glassFormats: [MTLPixelFormat] = [.rgba8Unorm, .rgba16Snorm]

  init(_ gpu: GPU, display: SIMD2<Int>, output out: SIMD2<Int>, render: SIMD2<Int>, interpolated: Bool) throws {
    self.display = display
    size = render
    half = (render &+ 1) / 2
    var list: [any MTLAllocation] = []
    func make(_ label: String, _ f: MTLPixelFormat, _ s: SIMD2<Int>, mips: Int = 1, usage: MTLTextureUsage = [.shaderRead, .shaderWrite]) throws -> any MTLTexture {
      let t = try gpu.texture(label, f, s.x, s.y, mips: mips, usage: usage)
      list.append(t)
      return t
    }
    let target: MTLTextureUsage = [.renderTarget, .shaderRead]
    let full: MTLTextureUsage = [.shaderRead, .shaderWrite, .renderTarget]
    outputs = try (0..<(interpolated ? 2 : 1)).map { try make("output \($0)", .rgba16Float, out, usage: full) }
    between = interpolated ? try make("between", .rgba16Float, out, usage: full) : nil
    let squares = (render &+ 15) / 16
    nearMotion = interpolated ? try make("near motion", .rgba16Float, squares) : nil
    farMotion = interpolated ? try make("far motion", .rg16Float, squares) : nil
    spreadMotion = interpolated ? try make("spread motion", .rgba16Float, squares) : nil
    albedo = try make("albedo", Self.gbufferFormats[0], render, usage: target)
    normal = try make("normal", Self.gbufferFormats[1], render, usage: target)
    materials = [try make("material 0", Self.gbufferFormats[2], render, usage: target), try make("material 1", Self.gbufferFormats[2], render, usage: target)]
    emissive = try make("emissive", Self.gbufferFormats[3], render, usage: target)
    motion = try make("motion", Self.gbufferFormats[4], render, usage: target)
    depths = [try make("depth 0", .depth32Float, render, usage: target), try make("depth 1", .depth32Float, render, usage: target)]
    lit = try make("lit", .rgba16Float, render, usage: [.shaderRead, .shaderWrite, .renderTarget])
    wideMotion = try make("wide motion", Self.gbufferFormats[4], render)
    reactive = try make("reactive", .r8Unorm, render, usage: [.shaderRead, .shaderWrite, .renderTarget])
    shadowRaw = try make("shadow raw", .r8Unorm, render)
    tiles = try (0..<2).map { try make("shadow tiles \($0)", .rgba8Unorm, (render &+ 7) / 8) }
    shadowFiltered = try make("shadow filtered", .rg8Unorm, render)
    shadows = [try make("shadow 0", .rg16Float, render), try make("shadow 1", .rg16Float, render)]
    diffuse = try make("diffuse", .rgba16Float, half)
    direction = try make("direction", .rgba16Float, half)
    rawDiffuse = try make("raw diffuse", .rgba16Float, half)
    rawDirection = try make("raw direction", .rgba16Float, half)
    scratchDiffuse = try make("scratch diffuse", .rgba16Float, half)
    scratchDirection = try make("scratch direction", .rgba16Float, half)
    guide = try make("guide", .rgba16Float, half)
    diffuseHistory = [try make("diffuse 0", .rgba16Float, half), try make("diffuse 1", .rgba16Float, half)]
    directionHistory = [try make("direction 0", .rgba16Float, half), try make("direction 1", .rgba16Float, half)]
    mirrorRaw = try make("mirror raw", .rgba16Float, render)
    mirrorFiltered = try make("mirror filtered", .rgba16Float, render)
    reflections = [try make("reflection 0", .rgba16Float, render), try make("reflection 1", .rgba16Float, render)]
    glassTint = try make("glass tint", Self.glassFormats[0], render, usage: target)
    glassNormal = try make("glass normal", Self.glassFormats[1], render, usage: target)
    glassDepth = try make("glass depth", .depth32Float, render, usage: target)
    footprint = try make("depth footprint", .r32Float, SIMD2(1024, 512))
    pyramid = try make("depth pyramid", .r32Float, SIMD2(1024, 512), mips: 11)
    pyramidViews = try gpu.mipViews(pyramid)
    depthCells = try gpu.buffer(1024 * 512 * 4, "depth cells", .storageModePrivate)
    list.append(depthCells)
    sky = try make("sky", .rgba16Float, SIMD2(256, 256), mips: 8, usage: [.shaderRead, .shaderWrite, .renderTarget])
    exposure = try make("exposure", .r16Float, SIMD2(1, 1))
    all = list
  }
}
