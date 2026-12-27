import Foundation
import HFCore
import HFRender
import simd

/// A character that plays one clip in place. Evaluates clips itself, so that it works before and without the animation system.
final class Actor {
  /// How freshly they were hit, 0 to 1.
  var flash: Float = 0
  private let skin: String
  private let joints: [SkeletonMeta.Joint]
  private let inverseBind: [simd_float4x4]
  private let translations: [SIMD3<Float>]
  private let hipsHeight: Float
  private let base: simd_float4x4
  private var clip: (frames: Int, fps: Float, loop: Bool, rows: [Float])?

  init(skin id: String, clip name: String?, turn: Float, renderer: Renderer) throws {
    base = simd_float4x4(translation: SIMD3(), rotation: yawRotation(turn))
    skin = id
    let mesh = try renderer.loadSkin(id)
    let file = try HFAFile(url: AssetLocator.asset("characters/\(mesh).hfa")), meta = try file.meta(MeshMeta.self)
    let skeleton = try HFAFile(url: AssetLocator.asset("characters/skeleton.hfa"))
    joints = try skeleton.meta(SkeletonMeta.self).joints
    let m = try (file.has("inverse_bind") ? file : skeleton).array("inverse_bind", as: Float.self)
    guard m.count >= joints.count * 16 else { throw Failure("\(mesh): inverse_bind is too short") }
    inverseBind = joints.indices.map { j in
      func column(_ c: Int) -> SIMD4<Float> { let k = j * 16 + c * 4; return SIMD4(m[k], m[k + 1], m[k + 2], m[k + 3]) }
      return simd_float4x4(columns: (column(0), column(1), column(2), column(3)))
    }
    translations = meta.bindTranslations ?? joints.map(\.translation)
    hipsHeight = meta.hipsHeight ?? translations[min(1, translations.count - 1)].y
    if let name {
      let set = try HFAFile(url: AssetLocator.asset("characters/anims.hfa")), clips = try set.meta(AnimationSetMeta.self).clips
      guard let c = clips.first(where: { $0.name == name }) else { throw Failure("no clip \(name). There are: \(clips.map(\.name).joined(separator: " "))") }
      clip = (c.frames, c.fps, c.loop, Array(try set.array(name, as: Float.self)))
    }
  }

  func pose(time: Double, into frame: inout RenderFrame) {
    let n = joints.count, columns = n * 4 + 3
    var rotations = joints.map { simd_quatf(vector: $0.rotation) }, hips: SIMD3<Float>?
    if let c = clip, c.rows.count >= c.frames * columns, c.frames > 0 {
      let length = Double(max(1, c.loop ? c.frames : c.frames - 1)) / Double(c.fps), t = c.loop ? time.truncatingRemainder(dividingBy: length) : min(time, length)
      let x = Float(t) * c.fps, a = min(Int(x), c.frames - 1), b = c.loop ? (a + 1) % c.frames : min(a + 1, c.frames - 1), k = x - Float(a)
      func q(_ f: Int, _ j: Int) -> simd_quatf { let i = f * columns + j * 4; return simd_quatf(vector: SIMD4(c.rows[i], c.rows[i + 1], c.rows[i + 2], c.rows[i + 3])) }
      func h(_ f: Int) -> SIMD3<Float> { let i = f * columns + n * 4; return SIMD3(c.rows[i], c.rows[i + 1], c.rows[i + 2]) }
      for j in 0..<n { rotations[j] = simd_slerp(simd_normalize(q(a, j)), simd_normalize(q(b, j)), k) }
      hips = lerp(h(a), h(b), k) * hipsHeight
    }
    var world = [simd_float4x4](), box = AABB.empty
    for (j, joint) in joints.enumerated() {
      let t = joint.name == "hips" ? hips ?? translations[j] : translations[j], local = simd_float4x4(translation: t, rotation: rotations[j])
      world.append(joint.parent >= 0 ? world[joint.parent] * local : base * local)
      box.grow(world[j].translation)
    }
    frame.palettes = (0..<n).map { world[$0] * inverseBind[$0] }
    frame.characters = [CharacterInstance(id: 1, skin: skin, paletteOffset: 0, jointCount: n, bounds: box.expanded(0.3))]
    frame.characters[0].hitFlash = flash
  }
}
