import Foundation
import HFCore
import Synchronization
import simd

/// Joints in the order of docs/ARCHITECTURE.md, section 9.
enum Joint {
  static let count = 44
  static let root = 0, hips = 1, spine1 = 2, spine2 = 3, chest = 4, neck = 5, head = 6, jaw = 7, earL = 8, earR = 9
  /// Clavicle, upper arm, forearm, hand, then six finger bones.
  static let armL = 10, armR = 20
  /// Thigh, shin, foot, toes.
  static let legL = 30, legR = 34
  static let tail = 38, weapon = 42, back = 43
}

/// Every clip of the contract, plus extras that have a substitute when they are missing.
enum ClipID: Int, CaseIterable {
  case idle, idle_armed, walk_f, walk_r, walk_b, walk_l, run_f, run_r, run_b, run_l, sprint, crouch_idle, crouch_f, crouch_r, crouch_b, crouch_l
  case jump, fall, land, skydive, glide, aim_rifle, aim_pistol, aim_launcher, aim_melee, reload_rifle, reload_pistol, reload_shell
  case `throw`, melee, drink, eat, apply, open, hit, knocked_out, victory, emote_wave, emote_dance, emote_howl, menu_idle
  case punch_l, punch_r, mantle, hold_one, hold_box
  case skate_f, skate_r, skate_b, skate_l, skate_sprint, skate_crouch, skate_idle, skate_stop_l, skate_stop_r
  /// What a skin does when nobody asks anything of it, and in the menus. Found by the name of its mesh.
  case idle_hockey, idle_husky, idle_aoun, idle_cos, idle_coe, idle_khoury, idle_bouve, idle_dmsb, idle_camd, idle_cssh, idle_cps, idle_law, idle_mills
  case menu_hockey, menu_husky, menu_aoun, menu_cos, menu_coe, menu_khoury, menu_bouve, menu_dmsb, menu_camd, menu_cssh, menu_cps, menu_law, menu_mills

  var substitute: ClipID? {
    switch self {
    case .punch_l, .punch_r: .melee
    case .mantle: .jump
    case .hold_one: .drink
    case .hold_box: .apply
    case .skate_f, .skate_sprint: .run_f
    case .skate_r: .run_r
    case .skate_b: .run_b
    case .skate_l: .run_l
    case .skate_crouch: .crouch_idle
    case .skate_idle, .skate_stop_l, .skate_stop_r: .idle
    default: rawValue >= Self.menu_hockey.rawValue ? .menu_idle : rawValue >= Self.idle_hockey.rawValue ? .idle : nil
    }
  }
}

struct Clip {
  var row = 0
  var frames = 1
  var fps: Float = 30
  var loop = false
  /// Metres covered by one cycle on the reference body.
  var stride: Float = 0
  /// Time of the first event: the blow lands, the ball leaves the hand.
  var mark: Float = 0
  var duration: Float { Float(loop ? frames : frames - 1) / fps }
}

/// All clips and the measurements of every body. Load it once and share it between all animators and threads.
public final class AnimationLibrary: Sendable {
  /// One row per frame: the rotations of all joints, then the position of the hips.
  static let columns = Joint.count + 1
  let parents: [Int]
  private let clips: [Clip]
  nonisolated(unsafe) private let rows: UnsafeMutablePointer<Quat>
  let hipsHeight: Float
  /// From the hips down to the ankle with straight legs, and how high the ankle is in the clips while the foot stands flat.
  let legLength: Float
  let ankle: Float
  /// There is a pose for carrying something small in one hand.
  let holdsOne: Bool
  /// Half the distance between the hands on the bar of the glider.
  let gliderBar: Float

  private struct Cache { var rigs: [String: SkinRig] = [:]; var items: [String: HeldItem] = [:]; var nextItem = 1 }
  private let cache = Mutex(Cache())

  static func legs(_ t: [SIMD3<Float>]) -> Float { simd_length(t[Joint.legL + 1]) + simd_length(t[Joint.legL + 2]) - t[Joint.legL].y }

  public init() throws {
    let skeleton = try HFAFile(url: AssetLocator.asset("characters/skeleton.hfa")).meta(SkeletonMeta.self)
    guard skeleton.joints.count == Joint.count else { throw HFAFile.Failure.badFile("skeleton.hfa has \(skeleton.joints.count) joints instead of \(Joint.count)") }
    parents = skeleton.joints.map(\.parent)
    hipsHeight = skeleton.joints[Joint.hips].translation.y
    let bones = skeleton.joints.map(\.translation)
    legLength = Self.legs(bones)

    let file = try HFAFile(url: AssetLocator.asset("characters/anims.hfa"))
    let list = Dictionary(try file.meta(AnimationSetMeta.self).clips.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
    var table = [Clip](repeating: Clip(), count: ClipID.allCases.count), total = 0
    var sources: [(ClipID, UnsafeBufferPointer<Float>)] = []
    for id in ClipID.allCases {
      guard let m = list[String(describing: id)] else {
        guard id.substitute != nil else { throw HFAFile.Failure.missingArray("anims.hfa: clip \(id)") }
        continue
      }
      let a = try file.array(m.name, as: Float.self)
      guard m.frames > 0, m.fps > 0, a.count == m.frames * (Joint.count * 4 + 3) else { throw HFAFile.Failure.badType("anims.hfa: clip \(m.name)") }
      var c = Clip(row: total, frames: m.frames, fps: m.fps, loop: m.loop)
      c.stride = (m.speed ?? 0) * c.duration
      c.mark = m.events?.first?.time ?? c.duration / 2
      table[id.rawValue] = c
      sources.append((id, a))
      total += m.frames + 1
    }
    for id in ClipID.allCases where table[id.rawValue].row == 0 && list[String(describing: id)] == nil { table[id.rawValue] = table[id.substitute!.rawValue] }
    clips = table
    holdsOne = list[String(describing: ClipID.hold_one)] != nil
    gliderBar = (try? HFAFile(url: AssetLocator.asset("props/glider.hfa")).meta(MeshMeta.self))?.sockets?["grip"].map { abs($0.position.x) } ?? 0.22
    let columns = Self.columns
    rows = .allocate(capacity: total * columns)
    rows.initialize(repeating: .zero, count: total * columns)
    for (id, a) in sources {
      let c = table[id.rawValue], w = Joint.count * 4 + 3, out = rows + c.row * columns
      // One more row than there are frames: the first one again for loops, the last one again otherwise.
      for f in 0...c.frames {
        let s = (f < c.frames ? f : c.loop ? 0 : c.frames - 1) * w
        for j in 0..<Joint.count {
          var q = Quat(a[s + j * 4], a[s + j * 4 + 1], a[s + j * 4 + 2], a[s + j * 4 + 3]).unit
          if f > 0, simd_dot(q, out[(f - 1) * columns + j]) < 0 { q = -q }
          out[f * columns + j] = q
        }
        let h = s + Joint.count * 4
        out[f * columns + Joint.count] = Quat(a[h], a[h + 1], a[h + 2], 0)
      }
    }
    let stand = rows + table[ClipID.idle.rawValue].row * columns
    var at = stand[Joint.count].xyz * hipsHeight, r = stand[Joint.hips]
    for j in Joint.legL...Joint.legL + 2 { at += turn(r, bones[j]); r = turn(r, stand[j]) }
    ankle = at.y
    // The flinch is added to other poses, so it is kept as the difference from its first frame.
    let h = table[ClipID.hit.rawValue], first = rows + h.row * columns
    for f in (0...h.frames).reversed() { for j in 0..<Joint.count { first[f * columns + j] = turn(first[j].inverse, first[f * columns + j]) } }
  }

  deinit { rows.deallocate() }

  @inline(__always) func clip(_ id: ClipID) -> Clip { clips[id.rawValue] }

  /// Adds a weighted pose to q and hips. Normalise afterwards.
  @inline(__always)
  func add(_ id: ClipID, at time: Float, weight w: Float, to q: UnsafeMutablePointer<Quat>, _ hips: inout SIMD3<Float>, joints: Range<Int> = 0..<Joint.count) {
    let (a, b, t) = frames(id, time), s = w * (1 - t), u = w * t
    for j in joints {
      let r = a[j] * s + b[j] * u
      q[j] += simd_dot(q[j], r) < 0 ? -r : r
    }
    hips += (a[Joint.count] * s + b[Joint.count] * u).xyz
  }

  @inline(__always) func rotation(_ id: ClipID, _ j: Int, at time: Float) -> Quat {
    let (a, b, t) = frames(id, time)
    return (a[j] * (1 - t) + b[j] * t).unit
  }

  @inline(__always) private func frames(_ id: ClipID, _ time: Float) -> (UnsafeMutablePointer<Quat>, UnsafeMutablePointer<Quat>, Float) {
    let c = clips[id.rawValue], last = Float(c.loop ? c.frames : c.frames - 1)
    var x = time * c.fps
    if c.loop { x -= (x / last).rounded(.down) * last }
    x = min(max(x, 0), last)
    let f = min(Int(x), c.frames - 1), a = rows + (c.row + f) * Self.columns
    return (a, a + Self.columns, x - Float(f))
  }

  /// Body of a skin. `mesh` is SkinDef.mesh.
  public func rig(_ mesh: String) throws -> SkinRig {
    if let r = cache.withLock({ $0.rigs[mesh] }) { return r }
    let r = try SkinRig(mesh: mesh, library: self)
    return cache.withLock { let k = $0.rigs[mesh] ?? r; $0.rigs[mesh] = k; return k }
  }

  /// An item that can be held. `mesh` is the name of its model in Assets/props, which is also the name of the ItemKind case.
  /// Keep the result while the same thing is in the hands: looking it up costs a lock and a dictionary access.
  public func item(_ mesh: String) -> HeldItem {
    cache.withLock { c in
      if let i = c.items[mesh] { return i }
      let i = HeldItem(mesh: mesh, id: c.nextItem)
      c.nextItem += 1
      c.items[mesh] = i
      return i
    }
  }
}

/// Proportions of one skin.
public final class SkinRig: Sendable {
  /// How parts that hang from the body without a muscle of their own move. Written by the exporter as `anim` in the mesh meta.
  struct Loose: Decodable, Sendable {
    /// Takes its base pose from the clips (a real tail, real ears) instead of hanging where it was modelled.
    var alive = false
    var stiffness: Float = 60
    var damping: Float = 6
    /// Metres from the joint to the middle of the mass.
    var length: Float = 0.2
    /// Largest swing in radians.
    var limit: Float = 0.7
    /// 1 hangs like cloth, 0 holds its shape against gravity.
    var gravity: Float = 1
    enum CodingKeys: String, CodingKey { case alive, stiffness, damping, length, limit, gravity }
    init(from d: any Decoder) throws {
      let c = try d.container(keyedBy: CodingKeys.self)
      alive = try c.decodeIfPresent(Bool.self, forKey: .alive) ?? false
      stiffness = try c.decodeIfPresent(Float.self, forKey: .stiffness) ?? 60
      damping = try c.decodeIfPresent(Float.self, forKey: .damping) ?? 6
      length = max(try c.decodeIfPresent(Float.self, forKey: .length) ?? 0.2, 0.02)
      limit = try c.decodeIfPresent(Float.self, forKey: .limit) ?? 0.7
      gravity = try c.decodeIfPresent(Float.self, forKey: .gravity) ?? 1
    }
  }
  private struct Extra: Decodable { struct Anim: Decodable { var ears: Loose?; var tail: Loose?; var back: Loose?; var style: String?; var hide: String?; var menu: String? }; var anim: Anim? }

  let offsets: [SIMD3<Float>]
  let inverseRotation: [Quat]
  let inversePosition: [SIMD3<Float>]
  /// Local rotations in which the skin was modelled.
  let rest: [Quat]
  let hipsHeight: Float
  /// Height and leg length relative to the body that the clips were made for.
  let tall: Float
  let scale: Float
  /// Height of the ankle and of the ball of the foot while the sole, or the blade, lies flat on the ground.
  let ankle: Float
  let ball: Float
  fileprivate let rise: Float
  fileprivate let reach: Float
  let ears: Loose?
  let tail: Loose?
  let back: Loose?
  /// Glides on blades instead of running.
  let skates: Bool
  /// Carries a stick of its own on the back, which goes away while a real one is around.
  let ownStick: Bool
  /// What hangs on the back is in the hands in the menu.
  let takesFromBack: Bool
  let idle: ClipID
  let menu: ClipID

  init(mesh: String, library: AnimationLibrary) throws {
    let file = try HFAFile(url: AssetLocator.asset("characters/\(mesh).hfa")), meta = try file.meta(MeshMeta.self)
    let m = try file.array("inverse_bind", as: Float.self), n = Joint.count
    guard m.count == n * 16, let t = meta.bindTranslations, t.count == n else { throw HFAFile.Failure.badFile("\(mesh).hfa does not fit the skeleton") }
    offsets = t
    var r: [Quat] = [], p: [SIMD3<Float>] = []
    for j in 0..<n {
      func column(_ c: Int) -> SIMD4<Float> { let k = j * 16 + c * 4; return SIMD4(m[k], m[k + 1], m[k + 2], m[k + 3]) }
      r.append(quat(simd_float4x4(columns: (column(0), column(1), column(2), column(3)))))
      p.append(column(3).xyz)
    }
    inverseRotation = r
    inversePosition = p
    rest = (0..<n).map { j in library.parents[j] < 0 ? r[j].inverse : turn(r[library.parents[j]], r[j].inverse).unit }
    hipsHeight = meta.hipsHeight ?? t[Joint.hips].y
    tall = hipsHeight / library.hipsHeight
    func height(_ j: Int) -> Float { -turn(r[j].inverse, p[j]).y }
    ankle = height(Joint.legL + 2)
    ball = height(Joint.legL + 3)
    scale = AnimationLibrary.legs(t) / library.legLength
    reach = library.hipsHeight * scale
    rise = ankle - library.ankle * scale
    let e = try? file.meta(Extra.self)
    ears = e?.anim?.ears
    tail = e?.anim?.tail
    back = e?.anim?.back
    skates = e?.anim?.style == "skates"
    ownStick = e?.anim?.hide == "stick"
    takesFromBack = e?.anim?.menu == "back"
    idle = ClipID.allCases.first { String(describing: $0) == "idle_\(mesh)" } ?? .idle
    menu = ClipID.allCases.first { String(describing: $0) == "menu_\(mesh)" } ?? .menu_idle
  }
}

extension SkinRig {
  /// Where the hips are, from their place in a clip. Thick soles and blades only lift the body, they do not make the legs longer.
  func hips(_ h: SIMD3<Float>) -> SIMD3<Float> { h * reach + SIMD3(0, rise, 0) }
}

/// Something in the right hand, and how it is carried.
public struct HeldItem: Sendable {
  enum Style: UInt8, Sendable { case rifle, pistol, launcher, stick, one, box }

  public let mesh: String
  let id: Int
  let style: Style
  /// Where the hands go, and where shots leave, in the axes of the model.
  let grip: SIMD3<Float>
  let gripTurn: Quat
  let foregrip: SIMD3<Float>?
  let muzzle: SIMD3<Float>
  /// How it is used up.
  let use: ClipID
  let reload: ClipID
  /// Metres and radians per shot.
  let kick: SIMD2<Float>

  init(mesh: String, id: Int) {
    self.mesh = mesh
    self.id = id
    let sockets = (try? HFAFile(url: AssetLocator.asset("props/\(mesh).hfa")).meta(MeshMeta.self))?.sockets ?? [:]
    grip = sockets["grip"]?.position ?? SIMD3()
    gripTurn = (sockets["grip"]?.rotation ?? .still).unit
    foregrip = sockets["foregrip"]?.position
    muzzle = sockets["muzzle"]?.position ?? SIMD3(0, 0.05, -0.3)
    (style, reload, kick) = switch mesh {
    case "hockeyStick": (.stick, .reload_rifle, SIMD2(0, 0))
    case "frostbite": (.pistol, .reload_pistol, SIMD2(0.022, 0.16))
    case "flurry": (.rifle, .reload_rifle, SIMD2(0.010, 0.022))
    case "blizzard": (.rifle, .reload_rifle, SIMD2(0.016, 0.03))
    case "snowblower": (.rifle, .reload_shell, SIMD2(0.055, 0.16))
    case "slapshot": (.rifle, .reload_rifle, SIMD2(0.035, 0.08))
    case "icicle": (.rifle, .reload_rifle, SIMD2(0.06, 0.15))
    case "teeCannon": (.launcher, .reload_shell, SIMD2(0.07, 0.17))
    case "carePackage": (.box, .reload_rifle, SIMD2(0, 0))
    default: (.one, .reload_rifle, SIMD2(0, 0))
    }
    use = switch mesh { case "icedCoffee": .drink; case "pizzaSlice": .eat; default: .apply }
  }

  /// Both hands are on it, and it points somewhere.
  var isGun: Bool { style == .rifle || style == .pistol || style == .launcher }
}
