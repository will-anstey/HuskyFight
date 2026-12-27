import Foundation
import HFCore
import Metal
import simd

/// Shape of every pane in the world, looked up by the place of its middle. Read from the chunks in the background.
final class PaneIndex: @unchecked Sendable {
  private let panes = Locked<[GlassPane]>([])      // sorted by the x of the middle

  init() {
    DispatchQueue.global(qos: .utility).async { [self] in
      struct Listing: Decodable { var chunks: [String] }
      struct Prefabs: Decodable { var prefabs: [String] }
      guard let data = try? Data(contentsOf: AssetLocator.asset("world/campus.json")), let list = try? JSONDecoder().decode(Listing.self, from: data) else { return }
      var found: [GlassPane] = [], props: [String: [GlassPane]] = [:]
      for c in list.chunks {
        guard let f = try? HFAFile(url: AssetLocator.asset("world/chunks/\(c).hfa")) else { continue }
        found += (try? GlassPane.list(f)) ?? []
        guard f.has("inst_transform"), let names = try? f.meta(Prefabs.self).prefabs, let m = try? f.array("inst_transform", as: Float.self), let k = try? f.array("inst_prefab", as: UInt16.self) else { continue }
        for n in names where props[n] == nil { props[n] = (try? HFAFile(url: AssetLocator.asset("props/\(n).hfa"))).flatMap { try? GlassPane.list($0) } ?? [] }
        let glass = names.map { props[$0] ?? [] }
        for i in 0..<min(m.count / 12, k.count) where Int(k[i]) < glass.count {
          let o = i * 12
          for g in glass[Int(k[i])] {
            found.append(g.placed(SIMD3(m[o], m[o + 4], m[o + 8]), SIMD3(m[o + 1], m[o + 5], m[o + 9]), SIMD3(m[o + 2], m[o + 6], m[o + 10]), SIMD3(m[o + 3], m[o + 7], m[o + 11])))
          }
        }
      }
      found.sort { $0.center.x < $1.center.x }
      panes.withLock { [found] in $0 = found }
    }
  }

  func find(at p: SIMD3<Float>) -> GlassPane? {
    panes.withLock { all in
      let reach: Float = 0.06
      var low = 0, high = all.count
      while low < high { let m = (low + high) / 2; if all[m].center.x < p.x - reach { low = m + 1 } else { high = m } }
      var best: GlassPane?, distance = reach * reach
      while low < all.count, all[low].center.x <= p.x + reach {
        let d = simd_distance_squared(all[low].center, p)
        if d < distance { best = all[low]; distance = d }
        low += 1
      }
      return best
    }
  }
}

/// Glass that has just been broken. See EffectsShards.metal.
final class ShardPass {
  private struct PaneGPU { var center = SIMD4<Float>(), u = SIMD4<Float>(), v = SIMD4<Float>(), side = SIMD4<Float>(), info = SIMD4<UInt32>() }
  /// rests: whether jagged pieces stay in the frame.
  private struct Slot { var pane: PaneGPU; var birth: Double; var rests: Bool }
  private static let capacity = 48, cells = 192, life: Float = 13, pathBytes = 64

  private let paths: any MTLBuffer
  private let find: any MTLComputePipelineState
  private let draw: [UInt: any MTLRenderPipelineState]
  private let index = PaneIndex()
  private var slots = [Slot?](repeating: nil, count: capacity)
  private var next = 0
  private var fresh: [Int] = []
  private var time = 0.0

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let files = ["RayCommon", "LightCommon", "EffectsCommon", "EffectsTone", "EffectsFine", "EffectsShards"]
    find = try shaders.compute("shardPaths", files)
    draw = try FinePipelines.make(gpu, shaders, "shard", files)
    paths = try gpu.buffer(Self.capacity * Self.cells * 2 * Self.pathBytes, "shards", .storageModePrivate)
  }

  func prepare(_ f: RenderFrame) {
    time = f.time
    fresh.removeAll(keepingCapacity: true)
    for i in slots.indices { if let s = slots[i], !(0...Double(Self.life)).contains(time - s.birth) { slots[i] = nil } }
    for e in f.effects where e.kind == .glassBreak && fresh.count < Self.capacity {
      let l = simd_length(e.vector), side = l > 1e-4 ? e.vector / l : SIMD3<Float>(0, 0, 1)
      // Pieces in a frame would stay behind when a train drives on.
      var p = PaneGPU(), u: SIMD3<Float>, v: SIMD3<Float>, half: SIMD2<Float>, rests = e.surface != .metal
      if let known = index.find(at: e.position) {
        (u, v, half, rests) = (known.u, known.v, SIMD2(known.halfWidth, known.halfHeight), !known.isOnSomething)
      } else {
        // An unknown pane, of a door, a train or a lift, is a square that stands upright.
        u = abs(side.y) > 0.9 ? SIMD3(1, 0, 0) : simd_normalize(simd_cross(worldUp, side))
        v = simd_cross(side, u)
        half = SIMD2(repeating: max(e.scale, 0.1) / 2)
      }
      // Pieces of about 16 cm, but never more than the buffer holds.
      var size: Float = 0.15, n = SIMD2(1, 1)
      repeat { n = SIMD2(Int((half.x * 2 / size).rounded()).clamped(3, 40), Int((half.y * 2 / size).rounded()).clamped(3, 40)); size *= 1.08 } while n.x * n.y > Self.cells
      p.center = SIMD4(e.position, 0)
      (p.u, p.v, p.side) = (SIMD4(u * half.x, half.x), SIMD4(v * half.y, half.y), SIMD4(side, Self.life))
      p.info = SIMD4(UInt32.random(in: 0...0xffff_ffff), UInt32(next * Self.cells * 2), UInt32(n.x), UInt32(n.y))
      slots[next] = Slot(pane: p, birth: time, rests: rests)
      fresh.append(next)
      next = (next + 1) % Self.capacity
    }
  }

  /// Needs the ray tracing structure of the frame.
  func encodePaths(_ e: FrameEncoder) {
    if fresh.isEmpty { return }
    e.pass("shard paths")
    for i in fresh { if let s = slots[i] { e.dispatch(find, SIMD2(Int(s.pane.info.z * s.pane.info.w) * 2, 1), group: SIMD2(64, 1), buffers: [paths.gpuAddress], constants: e.constants(s.pane)) } }
    e.barrier()
  }

  /// In the last render pass, over the picture.
  func encode(_ c: EffectsContext, _ s: EffectsShared, sun: any MTLTexture, into r: any MTL4RenderCommandEncoder, target: DisplayTarget, constants k: UInt64) {
    let camera = c.frame.camera, ahead = direction(yaw: camera.yaw, pitch: camera.pitch)
    let alive = slots.compactMap { s -> (pane: PaneGPU, rests: Bool)? in
      guard let s else { return nil }
      let d = SIMD3(s.pane.center.x, s.pane.center.y, s.pane.center.z) - camera.position, reach = s.pane.u.w + s.pane.v.w + 5
      if simd_length(d) > 140 || (simd_dot(d, ahead) < -reach) { return nil }
      var p = s.pane
      p.center.w = Float(time - s.birth)
      return (p, s.rests)
    }
    guard !alive.isEmpty, let pipeline = draw[target.format.rawValue], let list = c.encoder.allocate(alive.count, of: PaneGPU.self), let tasks = c.encoder.allocate(alive.count * 10, of: UInt32.self) else { return }
    var n = 0
    func add(_ pane: Int, _ kind: Int, _ groups: Int) { for g in 0..<groups { tasks.pointer[n] = UInt32(pane | kind << 8 | g << 12); n += 1 } }
    for (i, (p, rests)) in alive.enumerated() {
      list.pointer[i] = p
      add(i, 0, (Int(p.info.z * p.info.w) * 2 + 63) / 64)
      if rests { add(i, 1, 2) }
      if p.center.w < 1.5 { add(i, 2, 2) }
    }
    guard c.encoder.use(pipeline, in: r, textures: [c.targets.depth, c.targets.exposure, sun], buffers: [s.address, list.address, paths.gpuAddress, tasks.address], constants: k) else { return }
    r.setCullMode(.none)
    r.drawMeshThreadgroups(threadgroupsPerGrid: MTLSize(width: n, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  }
}

/// Pipelines for what is drawn over the finished picture: a mesh and a fragment function, with premultiplied colour.
enum FinePipelines {
  static func make(_ gpu: GPU, _ shaders: ShaderLibrary, _ name: String, _ files: [String]) throws -> [UInt: any MTLRenderPipelineState] {
    var out: [UInt: any MTLRenderPipelineState] = [:]
    for format in FinishPass.formats {
      let d = MTL4MeshRenderPipelineDescriptor()
      d.label = name
      d.meshFunctionDescriptor = try shaders.function(name + "Mesh", files)
      d.fragmentFunctionDescriptor = try shaders.function(name + "Fragment", files)
      d.maxTotalThreadsPerMeshThreadgroup = 64
      let a = d.colorAttachments[0]!
      a.pixelFormat = format
      blend(a)
      do { out[format.rawValue] = try gpu.renderPipeline(d) } catch { throw RenderError.shader("\(name): \(error.localizedDescription)") }
    }
    return out
  }

  static func blend(_ a: MTL4RenderPipelineColorAttachmentDescriptor) {
    a.blendingState = .enabled
    (a.sourceRGBBlendFactor, a.destinationRGBBlendFactor) = (.one, .oneMinusSourceAlpha)
    (a.sourceAlphaBlendFactor, a.destinationAlphaBlendFactor) = (.one, .oneMinusSourceAlpha)
  }
}

private extension Int { func clamped(_ a: Int, _ b: Int) -> Int { Swift.min(Swift.max(self, a), b) } }
