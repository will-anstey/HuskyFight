import Foundation
import HFCore
import Metal
import simd

/// Marks that impacts leave on walls and floors. They come from the frame's one-shot effects, stay for a while and melt.
final class DecalPass {
  private static let capacity = 192

  private struct DecalGPU {
    var position: (Float, Float, Float), radius: Float
    var normal: (Float, Float, Float), seed: UInt32
    var color: (Float, Float, Float), amount: Float
    var kind: UInt32, pad: (UInt32, UInt32, UInt32) = (0, 0, 0)
  }
  private struct Mark { var gpu: DecalGPU; var birth: Double; var life: Double }

  private let pipeline: any MTLRenderPipelineState
  private let depthState: any MTLDepthStencilState
  private var marks: [Mark] = []
  private var next = 0
  private var random = SystemRandomNumberGenerator()

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let d = MTL4RenderPipelineDescriptor()
    d.label = "decals"
    d.vertexFunctionDescriptor = try shaders.function("decalVertex", ["Decals"])
    d.fragmentFunctionDescriptor = try shaders.function("decalFragment", ["Decals"])
    d.inputPrimitiveTopology = .triangle
    for i in 0..<3 { d.colorAttachments[i].pixelFormat = RenderTargets.gbufferFormats[i] }
    pipeline = try gpu.renderPipeline(d)
    let s = MTLDepthStencilDescriptor()
    s.depthCompareFunction = .always
    depthState = gpu.device.makeDepthStencilState(descriptor: s)!
  }

  func removeAll() { marks.removeAll(keepingCapacity: true); next = 0 }

  private func collect(_ frame: RenderFrame) {
    for e in frame.effects {
      let radius: Float, kind: UInt32, life: Double
      switch e.kind {
      case .impact where e.surface != .flesh && e.surface != .glass && e.surface != .water && e.surface != .foliage: (radius, kind, life) = (0.16 * e.scale, 0, 24)
      case .snowBurst: (radius, kind, life) = (0.7 * e.scale, 0, 30)
      case .explosion: (radius, kind, life) = (2.2 * e.scale, 1, 40)
      default: continue
      }
      let l = simd_length(e.vector), n = l > 0.01 ? e.vector / l : worldUp, seed = random.next(upperBound: UInt32(1 << 20))
      // Snow keeps a hint of the effect's colour.
      let c = simd_mix(SIMD3<Float>(0.82, 0.86, 0.92), simd_clamp(e.color, SIMD3(), SIMD3(repeating: 1)), SIMD3(repeating: 0.12))
      let g = DecalGPU(position: e.position.tuple, radius: min(max(radius, 0.05), 6), normal: n.tuple, seed: seed, color: c.tuple, amount: 1, kind: kind)
      let m = Mark(gpu: g, birth: frame.time, life: life)
      if marks.count < Self.capacity { marks.append(m) } else { marks[next] = m; next = (next + 1) % Self.capacity }
    }
  }

  /// Takes in this frame's impacts and draws every mark that is near enough to see.
  func encode(_ e: FrameEncoder, _ t: RenderTargets, frame: RenderFrame, size: SIMD2<Int>) {
    collect(frame)
    if marks.isEmpty { return }
    guard let out = e.allocate(marks.count, of: DecalGPU.self) else { return }
    let camera = frame.camera.position, ahead = direction(yaw: frame.camera.yaw, pitch: frame.camera.pitch)
    var n = 0
    for m in marks {
      let age = frame.time - m.birth, v = SIMD3(m.gpu.position) - camera, d = simd_length(v)
      if age < 0 || age >= m.life || d > 60 + m.gpu.radius * 30 || simd_dot(v, ahead) < -m.gpu.radius * 1.5 { continue }
      var g = m.gpu
      // Whole for the first half of its life, then it melts.
      g.amount = Float(min(1, 2 * (1 - age / m.life)))
      out.pointer[n] = g
      n += 1
    }
    if n == 0 { return }
    e.endCompute()
    e.pass("decals")
    let p = MTL4RenderPassDescriptor()
    for (i, c) in [t.albedo, t.normal, t.material].enumerated() {
      p.colorAttachments[i].texture = c
      p.colorAttachments[i].loadAction = .load
      p.colorAttachments[i].storeAction = .store
    }
    p.renderTargetWidth = size.x
    p.renderTargetHeight = size.y
    e.render(p, "decals", after: e.sideBySide ? .fragment : .all) { r in
      r.setViewport(MTLViewport(originX: 0, originY: 0, width: Double(size.x), height: Double(size.y), znear: 0, zfar: 1))
      r.setDepthStencilState(depthState)
      // The far sides, so that it also works from within the box.
      r.setCullMode(.front)
      r.setFrontFacing(.counterClockwise)
      if e.use(pipeline, in: r, textures: [t.depth], buffers: [out.address]) { r.drawPrimitives(primitiveType: .triangleStrip, vertexStart: 0, vertexCount: 14, instanceCount: n) }
    }
  }
}
