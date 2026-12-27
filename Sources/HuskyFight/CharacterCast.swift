import Foundation
import HFAnim
import HFCore
import HFSim
import HFWorld
import simd

/// Poses everybody who is in view and hands them to the renderer, together with what they hold and hang from.
final class CharacterCast {
  let roster: [SkinDef]
  private let library: AnimationLibrary
  private let meshes: [String: String]
  private var people: [PlayerID: Person] = [:]
  private var extras: [Int: Person] = [:]
  private var frameNumber = 0

  private final class Person {
    let animator: Animator
    var skin: String
    var kind = ItemKind.none
    var item: HeldItem?
    var flash: Float = 0
    /// Seconds since this player was knocked out.
    var out: Float = 0
    /// Whether they stand in the camera's way, and how much of them is still drawn.
    var blocks = false, presence: Float = 1
    /// The way they last moved, and the hockey stop that throws up ice right now.
    var heading = SIMD3<Float>(0, 0, 1)
    var brake: (power: Float, left: Float, next: Float) = (0, 0, 0)
    var posed = 0
    init(_ a: Animator, skin: String) { animator = a; self.skin = skin }
  }

  /// offset takes the pose from where it was computed to where it is drawn, for passengers of the airship.
  private struct Job { var person: Person; var input: CharacterInput; var detail: Animator.Detail; var id: PlayerID; var offset: SIMD3<Float>? }
  private var jobs: [Job] = []

  init() throws {
    let url = AssetLocator.asset("characters/roster.json")
    roster = try JSONDecoder().decode([SkinDef].self, from: Data(contentsOf: url))
    meshes = Dictionary(roster.map { ($0.id, $0.mesh) }, uniquingKeysWith: { a, _ in a })
    library = try AnimationLibrary()
    // Reading a body takes a moment, so it happens while loading instead of in the first frame of a match.
    for s in roster { _ = try library.rig(s.mesh) }
    for k in ItemKind.allCases where k != .none { _ = library.item(SceneBuilder.mesh(for: k)) }
  }

  func reset() { people.removeAll() }

  /// Unknown skins, for example from a newer version on the network, are drawn as the first one.
  private func known(_ skin: String) -> String { meshes[skin] == nil ? roster.first?.id ?? skin : skin }

  private func make(_ skin: String, seed: UInt32) -> Person? {
    guard let m = meshes[skin], let a = try? Animator(library: library, mesh: m, seed: seed) else { return nil }
    return Person(a, skin: skin)
  }

  // MARK: Menus

  /// Somebody who stands in front of the camera in the menus. slot tells several of them apart.
  func addMenuCharacter(slot: Int = 0, skin wanted: String, at p: SIMD3<Float>, yaw: Float, eye: SIMD3<Float>, dt: Float, to f: inout RenderFrame) {
    let skin = known(wanted)
    if extras[slot] == nil { extras[slot] = make(skin, seed: UInt32(slot) &* 7919 &+ 3) }
    guard let c = extras[slot] else { return }
    if c.skin != skin, let m = meshes[skin], (try? c.animator.wear(m)) != nil { c.skin = skin }
    var i = CharacterInput()
    (i.position, i.yaw, i.emote, i.lookAt) = (p, yaw, .menu, eye)
    c.animator.update(i, dt: dt)
    c.animator.append(to: &f, id: 60_000 + UInt32(slot), skin: c.skin)
  }

  // MARK: Match

  /// Where the weapon of somebody ends, if they were posed in this frame.
  func muzzle(of id: PlayerID) -> SIMD3<Float>? { people[id].flatMap { $0.posed == frameNumber ? $0.animator.pose.muzzle : nil } }

  /// Everybody in the match who can be seen. localYaw and localPitch are fresher than the state for the player at this Mac.
  /// ship is the place of the airship.
  func add(_ s: MatchState, viewed: PlayerID, localYaw: Float?, localPitch: Float?, camera: CameraState, ship: simd_float4x4?, events: [GameEvent],
           position: (PlayerState) -> SIMD3<Float>, world: CollisionWorld, dt: Float, to f: inout RenderFrame) {
    frameNumber += 1
    for case .damage(let target, let source, let amount, let armor, _, let p) in events {
      guard let c = people[target] else { continue }
      let from = s.player(source).map { p - $0.position } ?? SIMD3(0, 0, 0)
      c.animator.flinch(strength: amount / (armor ? 60 : 40), direction: simd_length(from) > 0.1 ? simd_normalize(from) : SIMD3(0, -1, 0))
      c.flash = source == .none ? 0.35 : 1
    }

    let ahead = direction(yaw: camera.yaw, pitch: camera.pitch)
    // Half the diagonal of the view, plus a little.
    let edge = cos(min(atan(tan(camera.fovY / 2) * 2.05) + 0.06, 1.5)), zoom = camera.fovY / radians(50)
    jobs.removeAll(keepingCapacity: true)
    for p in s.players {
      let aboard = p.mode == .aboard
      // Passengers are posed as if the ship stood still, otherwise their feet would try to stay behind.
      let seat = p.position - s.airship.position
      guard !aboard || ship != nil else { continue }
      let feet = aboard ? ship!.columns.3.xyz + seat : position(p), d = feet + SIMD3(0, 1, 0) - camera.position, n = simd_length(d)
      // Those behind the camera still throw a shadow into the picture.
      guard p.id == viewed || n < 30 || (n < 600 && simd_dot(d, ahead) > n * edge - 1.5) else { continue }
      let skin = known(p.skin)
      if people[p.id] == nil { people[p.id] = make(skin, seed: UInt32(p.id.rawValue) &* 977 &+ 1) }
      guard let c = people[p.id] else { continue }
      if c.skin != skin, let m = meshes[skin], (try? c.animator.wear(m)) != nil { c.skin = skin }
      c.out = p.isAlive ? 0 : c.out + dt
      guard c.out < 6 else { continue }
      let me = p.id == viewed
      var i = input(p, c, at: aboard ? seat : feet, yaw: me ? localYaw : nil, pitch: me ? localPitch : nil, s)
      if aboard { (i.mode, i.velocity, i.item) = (.grounded, SIMD3(0, 0, 0), nil) }
      jobs.append(Job(person: c, input: i, detail: me && !aboard ? .full : .init(distance: max(n * zoom, aboard ? 26 : 0)), id: p.id, offset: aboard ? feet - seat : nil))
    }

    for j in jobs {
      let c = j.person, before = f.characters.count
      c.animator.update(j.input, dt: dt, detail: j.detail) { world.hold(ankle: $0, ball: $1, stands: $2) }
      let pose = c.animator.pose
      c.posed = frameNumber
      let flat = SIMD3(j.input.velocity.x, 0, j.input.velocity.z)
      if simd_length(flat) > 0.8 { c.heading = simd_normalize(flat) }
      if pose.stop > 0 { c.brake = (pose.stop, 0.3, 0) }
      if c.brake.left > 0 {
        (c.brake.left, c.brake.next) = (c.brake.left - dt, c.brake.next - dt)
        if c.brake.next <= 0 {
          c.brake.next += 0.1
          f.effects.append(EffectEvent(.skateSpray, at: j.input.position, vector: c.heading, scale: c.brake.power * (0.3 + max(c.brake.left, 0) / 0.3 * 0.7)))
        }
      }
      c.flash = max(0, c.flash - dt * 5)
      c.animator.append(to: &f, id: UInt32(j.id.rawValue), skin: c.skin)
      guard f.characters.count > before else { continue }
      if let o = j.offset {
        for k in f.characters[before].paletteOffset..<f.palettes.count { f.palettes[k].columns.3 += SIMD4(o, 0) }
        f.characters[before].bounds.min += o
        f.characters[before].bounds.max += o
        f.shades[f.shades.count - 1].move(by: o)
        c.flash = 0
        continue
      }
      c.blocks = inTheWay(c, of: camera, ahead: ahead, viewed: j.id == viewed)
      c.presence = min(max(c.presence + (c.blocks ? -dt : dt) * 8, 0), 1)
      f.characters[before].presence = c.presence
      f.characters[before].hitFlash = c.flash
      if pose.visibility > 0.5 {
        func carry(_ tag: SceneBuilder.Tag, _ mesh: String, _ t: simd_float4x4) {
          var p = PropInstance(id: SceneBuilder.id(tag, UInt64(j.id.rawValue)), mesh: mesh, transform: t)
          p.presence = c.presence
          f.props.append(p)
        }
        if let t = pose.item, let item = c.item { carry(.held, item.mesh, t) }
        if let t = pose.glider { carry(.glider, "glider", t) }
      }
    }
    if people.count > s.players.count { let ids = Set(s.players.map(\.id)); people = people.filter { ids.contains($0.key) } }
  }

  /// Whether somebody would fill the view: a wall pushes the camera into the neck of the player it follows, or others walk into it.
  /// Once that is so, it takes a little more room to end it, otherwise they would come and go.
  private func inTheWay(_ c: Person, of camera: CameraState, ahead: SIMD3<Float>, viewed: Bool) -> Bool {
    let head = c.animator.pose.eyes, hips = c.animator.joint(1).columns.3.xyz, trunk = head - hips
    let t = saturate(simd_dot(camera.position - hips, trunk) / max(simd_length_squared(trunk), 1e-4))
    if simd_distance(camera.position, hips + trunk * t) < (c.blocks ? 0.55 : 0.42) { return true }
    guard viewed else { return false }
    // With a wall right behind them the camera is beside the head, and only an ear and an elbow would stick into the picture.
    // In a narrow corner it is close behind the head, which then covers what the player aims at.
    let to = head - camera.position, far = simd_dot(to, ahead), aside = simd_length(to - ahead * far)
    if aside < 1, far < (c.blocks ? 0.6 : 0.45) { return true }
    return far < (c.blocks ? 1.1 : 0.95) && aside < (c.blocks ? 0.24 : 0.17)
  }

  private func input(_ p: PlayerState, _ c: Person, at feet: SIMD3<Float>, yaw: Float?, pitch: Float?, _ s: MatchState) -> CharacterInput {
    var i = CharacterInput()
    i.position = feet
    i.velocity = p.velocity
    i.yaw = (yaw ?? p.yaw) + p.recoil.x
    i.pitch = min(max((pitch ?? p.pitch) + p.recoil.y, -radians(88)), radians(88))
    i.mode = CharacterInput.Mode(rawValue: p.mode.rawValue) ?? .grounded
    (i.crouch, i.sprinting, i.aiming) = (p.crouch, p.sprinting, p.aiming)
    (i.groundNormal, i.landingSpeed) = (p.motor.groundNormal, p.motor.landingSpeed)
    if p.activeItem.kind != c.kind {
      c.kind = p.activeItem.kind
      c.item = c.kind == .none ? nil : library.item(SceneBuilder.mesh(for: c.kind))
    }
    i.item = c.item
    i.action = CharacterInput.Action(rawValue: p.action.rawValue) ?? .ready
    (i.actionRemaining, i.actionDuration, i.strike) = (p.actionRemaining, p.actionDuration, p.weapon.strike)
    i.emote = s.phase == .finished && s.winner == p.id && p.mode == .grounded ? .victory : CharacterInput.Emote(rawValue: p.emote) ?? .none
    if p.motor.mantle > 0, p.motor.mantleDuration > 0 {
      i.climb = saturate(1 - p.motor.mantle / p.motor.mantleDuration)
      i.climbTarget = p.motor.mantleTo
    }
    return i
  }
}
