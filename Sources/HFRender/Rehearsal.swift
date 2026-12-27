import Foundation
import HFCore
import Metal
import simd

extension Renderer {
  /// Checks that the shaders fit this program without drawing anything: compiles everything, then encodes frames with every feature on
  /// and never sends them to the GPU. Only the small jobs of loading run there. Throws what is wrong. See ShaderInputs.
  public static func rehearse() throws {
    for upscaler in [UpscalerMode.temporal, .native] {
      var s = GraphicsSettings()
      s.upscaler = upscaler
      let r = try Renderer(settings: s)
      r.rehearsing = true
      r.interpolation = true
      try r.loadTestScene()
      let image = try r.makeImage(width: 960, height: 600), wide = try r.makeImage(width: 960, height: 600, hdr: true)
      var f = RenderFrame()
      f.camera.position = SIMD3(-4, 1.7, 8)
      for i in 0..<12 {
        f.time = 100 + Double(i) / 120
        f.camera.cut = i == 0
        // From the plain picture to everything at once.
        if i >= 2 {
          f.effects = EffectKind.allCases.map { EffectEvent($0, at: SIMD3(-4, 1, 0), vector: worldUp, scale: 1.5, surface: i & 1 == 0 ? .brick : .glass) }
          f.lights = [DynamicLight(position: SIMD3(-4, 2, 2), range: 6, color: SIMD3(1, 0.8, 0.5), intensity: 60)]
          f.environment.snowfall = 0.6
          f.environment.wetness = 0.5
        }
        if i >= 4 {
          f.environment.storm.active = true
          f.environment.storm.radius = 30
          f.environment.storm.cameraInside = i & 1 == 0 ? 0 : 0.7
          f.environment.snowCover = 0.5
          (f.damageVignette, f.frost, f.menuBlur, f.fade) = (0.5, 0.5, i & 1 == 0 ? 0 : 0.5, 0.2)
          f.hud.rect(SIMD2(20, 20), SIMD2(200, 80), radius: 8, color: SIMD4(0, 0, 0, 0.5))
          f.hud.text("37", SIMD2(40, 40), size: 24)
        }
        if i >= 8 { f.environment.timeOfDay = 22.5; f.environment.foliage = 0 }
        r.debugView = i == 11 ? .albedo : nil
        // Measured passes run one after the other.
        (r.detailedTimings, r.overlapping) = (i & 1 == 0, i & 1 == 1)
        r.render(f, to: i % 3 == 2 ? wide : image, peak: i % 3 == 2 ? 4 : 1)
        r.renderSecond(to: i % 3 == 2 ? wide : image, peak: i % 3 == 2 ? 4 : 1)
        if let e = r.failure { throw RenderError.shader(e) }
      }
      r.checkFault()
      if let e = r.failure { throw RenderError.shader(e) }
    }
  }
}
