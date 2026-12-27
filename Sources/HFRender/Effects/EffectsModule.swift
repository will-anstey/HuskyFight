import Foundation
import HFCore
import Metal
import simd

/// Light from outside: sun or moon, sky and haze. The effects module works it out on the CPU for each frame.
struct SkyLighting {
  /// Towards the sun by day and the moon at night. Whichever it is casts the ray-traced shadows.
  var direction = SIMD3<Float>(0, 1, 0)
  /// Irradiance / pi at normal incidence, after clouds. About 20 at noon.
  var color = SIMD3<Float>(20, 19, 17)
  var isSun = true
  /// In radians. A larger disc softens shadows, for example behind thin clouds.
  var angularRadius: Float = 0.00465
  /// Irradiance / pi of the sky for any normal. Only the fallback without ray-traced light uses it, and fog.
  var ambient = SkyHarmonics()
  var fogDensity: Float = 0
  var fogHeight: Float = 60
  var fogColor = SIMD3<Float>(1, 1, 1)
}

/// What a pass of the effects module can see.
struct EffectsContext {
  let frame: RenderFrame
  let uniforms: FrameUniforms
  let encoder: FrameEncoder
  let targets: RenderTargets
  var settings = GraphicsSettings()
  /// Where grass grows in the loaded world.
  var grass: GrassField?
  /// Pixels in use at internal resolution. Textures can be larger.
  var renderSize: SIMD2<Int> { SIMD2(Int(uniforms.renderSize.x), Int(uniforms.renderSize.y)) }
}

/// Properties of the image that is finally shown.
struct DisplayTarget {
  var format: MTLPixelFormat
  /// Brightest value relative to SDR white: 1 for SDR, the current headroom for an EDR layer.
  var peak: Float = 1
  var wideGamut = false
}

/// Sky, weather, fog, particles, bloom and the final look. All methods run on the thread that renders, in this order.
///
/// `encoder.dispatch` binds FrameUniforms at buffer 0 and Scene at buffer 1, so shaders can trace rays through `scene.tlas` and read the
/// sky map, open-sky map, light grid and blue noise. Shader files named in a module are appended to Common.metal, for example
/// `shaders.compute("skyMap", ["EffectsSky"])`, or `["RayCommon", "MyEffect"]` to use the ray tracing helpers.
protocol EffectsModule: AnyObject {
  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws
  /// CPU only.
  func lighting(for frame: RenderFrame) -> SkyLighting
  /// Lights that effects cast themselves, such as explosions. They are ray traced like all others.
  func lights(for frame: RenderFrame) -> [DynamicLight]
  /// What the sun reaches, for sunReaches in shaders. Without it the sun is taken to be everywhere.
  var sunlight: (map: any MTLTexture, axes: SunAxes)? { get }
  /// Before any ray is traced. Fills `targets.sky`: octahedral, y up in the centre, all mips.
  func encodeSky(_ c: EffectsContext)
  /// After culling: compute work for what `encodeGeometry` draws. No rays, because they would still meet the scene of the last frame. Its hits
  /// name rows of tables that hold something else by now.
  func encodeCulling(_ c: EffectsContext)
  /// Inside the G-buffer pass, after all meshes. Attachments as in `RenderTargets.gbufferFormats`, with depth.
  func encodeGeometry(_ c: EffectsContext, into r: any MTL4RenderCommandEncoder)
  /// The first rays of the frame, for things that are drawn later.
  func encodeRays(_ c: EffectsContext)
  /// `targets.lit` holds the opaque surfaces at internal resolution. Fill it where depth is 0.
  func encodeBackground(_ c: EffectsContext)
  /// After glass. Blends fog, volumetric light and particles into `targets.lit`. For things that move against the background, also raise
  /// `targets.reactive`, which tells the upscaler to trust its history less.
  func encodeAtmosphere(_ c: EffectsContext)
  /// After upscaling. `targets.output` is the image at native size, before exposure (`targets.exposure`, one texel).
  func encodePost(_ c: EffectsContext)
  /// Covers attachment 0 with the final image. The HUD follows in the same render pass.
  func encodeComposite(_ c: EffectsContext, into e: any MTL4RenderCommandEncoder, target: DisplayTarget)
}

extension EffectsModule {
  func lights(for _: RenderFrame) -> [DynamicLight] { [] }
  var sunlight: (map: any MTLTexture, axes: SunAxes)? { nil }
  func encodeCulling(_: EffectsContext) {}
  func encodeRays(_: EffectsContext) {}
  func encodeGeometry(_: EffectsContext, into _: any MTL4RenderCommandEncoder) {}
}

/// Chooses the effects of the game. Falls back to the plain ones if a shader of the real ones does not compile.
enum EffectsFactory {
  static func make(_ gpu: GPU, _ shaders: ShaderLibrary) throws -> any EffectsModule {
    if ProcessInfo.processInfo.environment["HF_PLAIN_EFFECTS"] != nil { return try DefaultEffects(gpu, shaders) }
    do { return try WinterEffects(gpu, shaders) } catch {
      Problems.shared.report("effects: \(error)")
      return try DefaultEffects(gpu, shaders)
    }
  }
}
