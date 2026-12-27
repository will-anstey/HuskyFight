import Foundation
import HFCore
import Metal
import simd

/// Mirror of `Effects` in EffectsCommon.metal, where the fields are explained.
struct EffectsUniforms {
  var sun = SIMD4<Float>(0, 1, 0, 1), sunLight = SIMD4<Float>()
  var moon = SIMD4<Float>(0, 1, 0, 0), moonLight = SIMD4<Float>()
  var night = SIMD4<Float>(), city = SIMD4<Float>(), ground = SIMD4<Float>()
  var cloud = SIMD4<Float>(), cloudLight = SIMD4<Float>(), cloudSky = SIMD4<Float>(), cloudDrift = SIMD4<Float>(), cloudMix = SIMD4<Float>()
  var star = (SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>())
  var mapX = SIMD4<Float>(), mapY = SIMD4<Float>(), mapZ = SIMD4<Float>(), mapScale = SIMD4<Float>()
  var air = SIMD4<Float>(), airLight = SIMD4<Float>(), grid = SIMD4<Float>(), gridSize = SIMD4<Float>()
  var storm = SIMD4<Float>(), stormShape = SIMD4<Float>(), stormLight = SIMD4<Float>()
  var weather = SIMD4<Float>()
}

/// What all effects use: noise made at start-up, and the constants of the frame.
final class EffectsShared {
  /// 128^3, see noise3 in EffectsCommon.metal.
  let noise: any MTLTexture
  /// 64^3 turbulence in rgb, a scalar in a.
  let curl: any MTLTexture
  /// Irradiance of the sky as nine coefficients, measured on the GPU from the sky map.
  let ambient: any MTLBuffer
  var k = EffectsUniforms()
  /// Of `k` in this frame's upload memory.
  private(set) var address: UInt64 = 0

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    noise = try gpu.volume("effects noise", .rgba8Unorm, SIMD3(128, 128, 128), mips: 6)
    curl = try gpu.volume("effects turbulence", .rgba8Snorm, SIMD3(64, 64, 64))
    ambient = try gpu.buffer(9 * 16, "sky harmonics", .storageModePrivate)
    let files = ["EffectsCommon", "EffectsNoise"], table = try gpu.argumentTable("effects noise", buffers: 1, textures: 1)
    for (name, target) in [("makeNoise", noise), ("makeCurl", curl)] {
      let p = try shaders.compute(name, files)
      table.setTexture(target.gpuResourceID, index: 0)
      try gpu.run(name) { e in
        try e.dispatch(p, table, SIMD3(target.width, target.height, target.depth), group: SIMD3(8, 8, 4))
        if target.mipmapLevelCount > 1 {
          e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .blit)
          e.generateMipmaps(texture: target)
        }
      }
    }
  }

  func upload(_ e: FrameEncoder) { address = e.constants(k) }
}

extension GPU {
  func volume(_ label: String, _ format: MTLPixelFormat, _ size: SIMD3<Int>, mips: Int = 1) throws -> any MTLTexture {
    let d = MTLTextureDescriptor()
    d.textureType = .type3D
    d.pixelFormat = format
    (d.width, d.height, d.depth) = (size.x, size.y, size.z)
    d.mipmapLevelCount = mips
    d.usage = [.shaderRead, .shaderWrite]
    d.storageMode = .private
    guard let t = device.makeTexture(descriptor: d) else { throw RenderError.resource(label) }
    t.label = label
    targets.add(t)
    return t
  }
}
