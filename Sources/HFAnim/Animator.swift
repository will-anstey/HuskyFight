import HFCore
import simd

/// Turns what one character does into a pose. Keep one per character and call `update` once per frame, then `append`.
///
/// Not thread safe, but different animators can be updated on different threads. `update` does not allocate.
///
/// The pose is built in this order: legs and body from the gait clips, arms from what is carried or done, then in world space
/// the chest and head towards the aim, the item, both hands onto it, the feet onto the ground, and loose parts last.
public final class Animator {
  /// How much work a character is worth.
  public enum Detail: Sendable {
    /// Feet feel the ground one by one, ears and scarves swing.
    case full
    /// Feet follow the slope only.
    case medium
    /// Every second frame reuses the last pose.
    case low
    public init(distance d: Float) { self = d < 25 ? .full : d < 60 ? .medium : .low }
  }

  /// What a foot stands on, given the places of its ankle and its ball, and whether it stands or is in motion: how high that is, whether it is level
  /// although the body is on a slope, as on stairs, and how far a standing foot has to move to fit on there.
  public typealias Ground = (_ ankle: SIMD3<Float>, _ ball: SIMD3<Float>, _ stands: Bool) -> (height: Float, level: Bool, shift: SIMD2<Float>)?

  public let library: AnimationLibrary
  public private(set) var pose = CharacterPose()

  private var rig: SkinRig
  // One allocation. World rotations and positions, local rotations, a second local pose for blending, the pose shown last,
  // and what is left of the difference between two poses that did not fit together.
  private let block: UnsafeMutablePointer<Quat>
  private let q: UnsafeMutablePointer<Quat>
  private let p: UnsafeMutablePointer<SIMD3<Float>>
  private let l: UnsafeMutablePointer<Quat>
  private let u: UnsafeMutablePointer<Quat>
  private let shown: UnsafeMutablePointer<Quat>
  private let gap: UnsafeMutablePointer<Quat>
  private let palette: UnsafeMutablePointer<simd_float4x4>

  // Body
  private var fresh = true
  private var tick: UInt32
  private var clock: Float
  private var last = CharacterInput()
  private var hips = SIMD3<Float>()
  private var speed: Float = 0
  private var moving: Float = 0
  private var travel: Float = 0          // direction of movement relative to the aim, positive to the right
  private var ways = SIMD4<Float>(1, 0, 0, 0)   // forwards, right, backwards, left
  private var legYaw: Float = 0
  private var bodyYaw: Float = 0
  private var turning = false
  private var restless: Float = 0
  private var phase: Float = 0
  private var lean = SIMD2<Float>()
  private var pull = SIMD2<Float>()
  private var drive: Float = 1           // how much aim and gaze steer the upper body

  // Air
  private var air: Float = 0
  private var airTime: Float = 0
  private var launched = false
  private var landTime: Float = 10
  private var cruise: Float = 0          // speed a moment ago
  private var stopTime: Float = 10
  private var stopPower: Float = 0
  private var stopRight = false
  private var stopAngle: Float = 0
  private var landPower: Float = 0

  // Scenes that take over the whole body
  private enum Scene: Equatable { case play, dive, glide, climb, out, emote(ClipID) }
  private var scene = Scene.play
  private var sceneTime: Float = 0
  private var finished = false

  // Hands
  private enum Carry: Equatable { case none, swing, rifle, launcher, pistol, stick, one, box }
  private var carry = Carry.none
  private var aim: Float = 0
  private var raise: Float = 0           // linear version of aim
  private var sinceShot: Float = 10
  private var deed: ClipID?              // clip of the current action
  private var deedTime: Float = 0
  private var deedCycles: Float = 1
  private var strikeAt: Float = 0
  private var followThrough = false
  private var leftPunch = false
  private var draw: Float = 0            // 1 while an item is still being pulled out
  private var gripR: Float = 0
  private var gripL: Float = 0
  private var kick = Spring<SIMD2<Float>>()
  private var flinch = Spring<SIMD2<Float>>()
  private var hitTime: Float = 10
  private var hitPower: Float = 0
  private var itemPosition = SIMD3<Float>()   // relative to the chest
  private var itemTurn = Quat.still
  private var itemGap = SIMD3<Float>()
  private var itemGapTurn = Quat.still

  // Smoothing of jumps between poses
  private var jolted = false
  private var joltLength: Float = 0.2
  private var joltTime: Float = 10
  private var shownOnce = false
  private var hipsShown = SIMD3<Float>()
  private var hipsGap = SIMD3<Float>()
  private var hipsTurnShown = Quat.still
  private var hipsTurnGap = Quat.still
  private var stanceShown = Quat.still
  private var stanceGap = Quat.still

  private struct Foot {
    var held = false
    var position = SIMD3<Float>()
    var rotation = Quat.still
    var from = SIMD3<Float>()
    var fromRotation = Quat.still
    var step: Float = 1
    var stepLength: Float = 0.24
    var hold: Float = 0
    var ground: Float = 0
    /// The same height in the world, and where the floor was looked for last.
    var level: Float = 0, under = SIMD3<Float>()
    /// Moves a standing foot fully onto one step.
    var shift = SIMD2<Float>()
    var out = SIMD3<Float>()
    var outRotation = Quat.still
  }
  private var left = Foot()
  private var right = Foot()
  private var sink: Float = 0

  private struct Dangle { var swing = Spring<SIMD2<Float>>(); var anchor = SIMD3<Float>(); var speed = SIMD3<Float>(); var known = false }
  private var dangles = [Dangle](repeating: Dangle(), count: 7)   // ears, four tail joints, back

  /// `mesh` is SkinDef.mesh. Different seeds keep idle characters from breathing in step.
  public init(library: AnimationLibrary, mesh: String, seed: UInt32) throws {
    self.library = library
    rig = try library.rig(mesh)
    let n = Joint.count
    block = .allocate(capacity: n * 10)
    block.initialize(repeating: .still, count: n * 10)
    q = block
    l = block + n
    u = block + n * 2
    shown = block + n * 3
    gap = block + n * 4
    p = UnsafeMutableRawPointer(block + n * 5).bindMemory(to: SIMD3<Float>.self, capacity: n)
    palette = UnsafeMutableRawPointer(block + n * 6).bindMemory(to: simd_float4x4.self, capacity: n)
    tick = seed
    clock = Float((seed &* 2_654_435_761) >> 20) * 0.013
  }

  deinit { block.deallocate() }

  /// Forgets everything that was moving, for a new match or after a cut.
  public func reset() { fresh = true }

  /// Puts on another skin and carries on.
  public func wear(_ mesh: String) throws { rig = try library.rig(mesh); fresh = true }

  // MARK: One-off reactions

  /// Somebody or something hit this character. direction is the way the blow travels.
  public func flinch(strength: Float, direction d: SIMD3<Float>) {
    let f = forward(yaw: bodyYaw), r = HFCore.right(yaw: bodyYaw), s = min(max(strength, 0), 1.5)
    flinch.speed += SIMD2(-simd_dot(d, f), -simd_dot(d, r)) * (5.5 * s)
    if hitTime > 0.12 { hitTime = 0; hitPower = min(0.35 + s * 0.5, 1) }
  }

  // MARK: Update

  /// ground is only asked for characters in full detail that stand or walk.
  public func update(_ i: CharacterInput, dt step: Float, detail: Detail = .full, ground: Ground = { _, _, _ in nil }) {
    let dt = min(max(step, 1e-4), 0.05)
    tick &+= 1
    pose.step = nil
    pose.stop = 0
    if fresh || simd_distance_squared(i.position, last.position) > 16 { start(i) }

    if detail == .low, tick & 1 == 0, scene == .play, i.mode == last.mode {
      slide(by: i.position - last.position)
      last.position = i.position
      clock += dt
      phase += simd_length(SIMD2(i.velocity.x, i.velocity.z)) * dt / (rig.skates ? 6.2 : 2.6)
      return
    }

    clock += dt
    chooseScene(i, dt)
    choosePose(i, dt)
    move(i, dt)
    if case .play = scene { layBody(i, dt) } else { playScene(i) }
    react(dt)
    let fade = smooth(dt)
    stand(i, dt, fade)
    if scene == .play { steer(i, dt, fade) } else { follow(from: 2, to: Joint.armL) }
    carryItem(i, dt, fade)
    plant(i, dt, detail, ground)
    remember()
    if detail != .low { dangle(dt) }
    finish(i)
    last = i
  }

  /// Hands the pose to the renderer. `skin` is SkinDef.id.
  public func append(to frame: inout RenderFrame, id: UInt32, skin: String) {
    guard pose.visibility > 0 else { return }
    var c = CharacterInstance(id: id, skin: skin, paletteOffset: frame.palettes.count, jointCount: Joint.count, bounds: pose.bounds)
    c.visibility = pose.visibility
    frame.palettes.append(contentsOf: UnsafeBufferPointer(start: palette, count: Joint.count))
    frame.characters.append(c)
    // From the heel to the ball of the foot, and from the knee to the ankle.
    func foot(_ leg: Int) -> (SIMD3<Float>, SIMD3<Float>) { (p[leg + 2] + simd_normalize(p[leg + 2] - p[leg + 1] + SIMD3(0, -1e-4, 0)) * 0.03, p[leg + 3]) }
    func shin(_ leg: Int) -> (SIMD3<Float>, SIMD3<Float>) { (p[leg + 1], p[leg + 2]) }
    frame.shades.append(BodyShade(footL: foot(Joint.legL), footR: foot(Joint.legR), shinL: shin(Joint.legL), shinR: shin(Joint.legR),
                                  trunk: (p[Joint.hips], p[Joint.chest]), middle: (p[Joint.legL + 2] + p[Joint.legR + 2]) / 2))
  }

  /// World transform of a joint, in the order of docs/ARCHITECTURE.md. 6 is the head, 13 and 23 the hands, 32 and 36 the feet, 43 the back.
  public func joint(_ index: Int) -> simd_float4x4 { matrix(q[index], p[index]) }

  private func start(_ i: CharacterInput) {
    fresh = false
    last = i
    bodyYaw = i.yaw
    speed = simd_length(SIMD2(i.velocity.x, i.velocity.z))
    (moving, air, legYaw, lean, pull, sink) = (speed > 0.5 ? 1 : 0, i.mode == .airborne ? 1 : 0, 0, SIMD2(), SIMD2(), 0)
    (joltTime, joltLength, jolted, shownOnce, turning, restless) = (10, 0.2, false, false, false, 0)
    (landTime, hitTime, sinceShot, deed, followThrough, draw) = (10, 10, 10, nil, false, 0)
    raise = i.aiming && i.item?.isGun == true ? 1 : 0
    (aim, gripL, gripR) = (raise, 1, i.item == nil ? 0 : 1)
    (kick, flinch, left, right) = (Spring(), Spring(), Foot(), Foot())
    (scene, sceneTime, finished, airTime, launched) = (.play, 0, false, 1, false)
    for k in dangles.indices { dangles[k] = Dangle() }
  }

  /// Moves the finished pose along without computing a new one.
  private func slide(by d: SIMD3<Float>) {
    let t = SIMD4(d, 0)
    for j in 0..<Joint.count { palette[j].columns.3 += t; p[j] += d }
    pose.bounds.min += d
    pose.bounds.max += d
    pose.muzzle += d
    pose.eyes += d
    if pose.item != nil { pose.item!.columns.3 += t }
    if pose.glider != nil { pose.glider!.columns.3 += t }
    for k in dangles.indices { dangles[k].anchor += d }
    left.out += d
    right.out += d
  }

  /// The next pose will not continue the last one. The difference fades out over this many seconds.
  private func jolt(_ seconds: Float) { jolted = true; joltLength = seconds }

  // MARK: What to play

  private func chooseScene(_ i: CharacterInput, _ dt: Float) {
    let next: Scene = switch i.mode {
    case .eliminated: .out
    case .skydiving, .aboard: .dive
    case .gliding: .glide
    case .grounded, .airborne:
      if i.climb != nil { .climb } else {
        switch i.emote {
        case .none: .play
        case .wave: .emote(.emote_wave)
        case .dance: .emote(.emote_dance)
        case .howl: .emote(.emote_howl)
        case .victory: .emote(.victory)
        case .menu: .emote(rig.menu)
        }
      }
    }
    if i.emote != last.emote { finished = false }
    // An emote that plays once ends by itself, even while the state still names it.
    if case .emote(let c) = next, scene != next || !finished {
      if scene == next, !library.clip(c).loop, sceneTime >= library.clip(c).duration { finished = true; change(to: .play, 0.3) } else { change(to: next, 0.25) }
    } else if case .emote = next { change(to: .play, 0.3) } else {
      change(to: next, next == .climb ? 0.1 : next == .out ? 0.12 : scene == .climb ? 0.2 : 0.32)
    }
    sceneTime += dt
  }

  private func change(to s: Scene, _ seconds: Float) {
    guard s != scene else { return }
    jolt(seconds)
    scene = s
    sceneTime = 0
  }

  private func choosePose(_ i: CharacterInput, _ dt: Float) {
    sinceShot += dt
    let shot = i.action == .firing && (last.action != .firing || i.actionRemaining > last.actionRemaining + 1e-4)
    if shot {
      sinceShot = 0
      if let k = i.item?.kick { kick.speed += SIMD2(k.x * 26, k.y * 26) }
    }

    // Arms
    let running = i.sprinting && speed > 5.6
    let hold: Carry = switch i.item?.style {
    case nil: .none
    case .rifle: .rifle
    case .launcher: .launcher
    case .pistol: running ? .swing : .pistol
    case .stick: running ? .swing : .stick
    case .one: .one
    case .box: .box
    }
    if hold != carry { carry = hold; jolt(0.22) }
    if i.item?.id != last.item?.id { draw = i.item == nil ? 0 : 1; gripL = 0; jolt(0.2) }
    // Pulls the item out within the first part of the time that it takes to get ready.
    draw = max(0, draw - dt / (i.action == .equipping ? max(i.actionDuration * 0.9, 0.12) : 0.22))

    let guns = i.item?.isGun ?? false
    let wanted = guns && (i.aiming || i.action == .firing || sinceShot < 0.9) && i.action != .reloading
    raise = min(max(raise + (wanted ? 7.5 : -3.6) * dt, 0), 1)
    aim = smoothstep01(raise)

    // Actions
    let elapsed = max(0, i.actionDuration - i.actionRemaining), progress = i.actionDuration > 0 ? saturate(elapsed / i.actionDuration) : 1
    var next: ClipID?
    if scene == .play {
      switch i.action {
      case .reloading: next = i.item?.reload
      case .using: next = i.item?.use
      case .throwing: next = .throw
      case .melee: next = i.item?.style == .stick || last.action == .melee && deed == .melee ? .melee : leftPunch ? .punch_l : .punch_r
      default: break
      }
    }
    let began = next != nil && (i.action != last.action || i.actionRemaining > last.actionRemaining + 1e-4)
    if began, i.action == .melee {
      if next != .melee, i.action != last.action || deed != nil { leftPunch.toggle(); next = leftPunch ? .punch_l : .punch_r }
      strikeAt = 0
    }
    if next == nil, deed == .throw, last.action == .throwing, i.action != .throwing, last.actionRemaining <= 1e-4, scene == .play {
      // The button was let go: the arm comes forward.
      followThrough = true
      deedTime = max(deedTime, library.clip(.throw).duration * 0.42)
      jolt(0.06)
    }
    if followThrough {
      deedTime += dt
      if next != nil || deedTime >= library.clip(.throw).duration * 0.92 || scene != .play { followThrough = false; if next == nil { deed = nil; draw = i.item == nil ? 0 : 1; jolt(0.2) } }
      if followThrough { return }
    }
    if next != deed { deed = next; jolt(next == nil ? 0.2 : 0.14) }
    guard let d = deed else { return }
    let c = library.clip(d)
    switch i.action {
    case .throwing: deedTime = progress * c.duration * 0.36
    case .melee:
      // The clip connects at the moment when the simulation does.
      let mark = library.clip(d).mark
      if i.strike > 0 { strikeAt = elapsed + i.strike }
      deedTime = elapsed < strikeAt || i.strike > 0 ? mark * saturate(elapsed / max(strikeAt, 0.01))
        : mark + (c.duration - mark) * saturate((elapsed - strikeAt) / max(i.actionDuration - strikeAt, 0.05))
    default:
      // Long actions repeat the clip a whole number of times.
      deedCycles = max(1, (i.actionDuration / max(c.duration * 1.25, 0.1)).rounded())
      let x = progress * deedCycles
      deedTime = (x >= deedCycles ? 1 : x - x.rounded(.down)) * c.duration
    }
  }

  // MARK: Movement

  private static let walks: [ClipID] = [.walk_f, .walk_r, .walk_b, .walk_l]
  private static let runs: [ClipID] = [.run_f, .run_r, .run_b, .run_l]
  private static let creeps: [ClipID] = [.crouch_f, .crouch_r, .crouch_b, .crouch_l]
  private static let glides: [ClipID] = [.skate_f, .skate_r, .skate_b, .skate_l]

  private func strides(_ c: [ClipID]) -> SIMD4<Float> {
    SIMD4(library.clip(c[0]).stride, library.clip(c[1]).stride, library.clip(c[2]).stride, library.clip(c[3]).stride)
  }

  private var run: Float { saturate((speed - 1.9) / 2.8) }
  private var fast: Float { last.sprinting ? saturate((speed - 5.4) / 1.7) : 0 }

  private func move(_ i: CharacterInput, _ dt: Float) {
    let v = SIMD2(i.velocity.x, i.velocity.z), s = simd_length(v), grounded = i.mode == .grounded && scene == .play
    speed += (s - speed) * damp(16, dt)
    moving += ((scene == .play ? smoothstep01(s / 0.8) : 0) - moving) * damp(s > 0.4 ? 17 : 11, dt)
    last.sprinting = i.sprinting

    // Which way the legs go. Up to about 50 degrees off straight the hips simply turn; beyond that the sideways and backward gaits take over.
    if s > 0.35 { travel = wrapAngle(atan2(v.x, -v.y) - i.yaw) }
    let a = abs(travel), f = 1 - ramp(a, radians(52), radians(82)), b = ramp(a, radians(104), radians(130)), side = max(0, 1 - f - b)
    let goal = SIMD4(f, travel > 0 ? side : 0, b, travel > 0 ? 0 : side)
    ways = moving < 0.06 ? goal : ways + (goal - ways) * damp(13, dt)
    func rest(_ centre: Float, _ limit: Float) -> Float { HFAnim.clamp(wrapAngle(travel - centre), limit) }
    let legs = ways.x * rest(0, 1.1) + ways.y * rest(.pi / 2, 0.75) + ways.z * rest(.pi, 1.1) + ways.w * rest(-.pi / 2, 0.75)
    // While they brake, blades stay across the way they came.
    let across = rig.skates ? stopAngle * (1 - moving) * (1 - ramp(stopTime, 0.45, 0.8)) : 0
    legYaw += (legs * moving + across - legYaw) * damp(15, dt)

    // Which way the body faces. Standing, the feet stay put until the twist gets uncomfortable.
    let off = wrapAngle(i.yaw - bodyYaw)
    switch scene {
    case .emote, .out: turning = false
    case .dive, .glide: bodyYaw = wrapAngle(bodyYaw + off * damp(9, dt))
    case .climb: bodyYaw = wrapAngle(bodyYaw + off * damp(14, dt))
    case .play:
      if moving > 0.2 || !grounded { bodyYaw = wrapAngle(bodyYaw + off * damp(17, dt)); (turning, restless) = (false, 0) } else {
        restless = abs(off) > radians(14) ? restless + dt : 0
        if abs(off) > radians(lerp(58, 42, aim)) || restless > 1.3 { turning = true }
        if turning {
          bodyYaw = wrapAngle(bodyYaw + off * damp(9, dt))
          if abs(off) < radians(3) { (turning, restless) = (false, 0) }
        }
        let far = wrapAngle(i.yaw - bodyYaw)
        if abs(far) > radians(85) { bodyYaw = wrapAngle(i.yaw - (far > 0 ? 1 : -1) * radians(85)) }
      }
    }

    // One clock for all gaits, so that they can be mixed at any time. The feet cover the ground that the body does.
    let c = i.crouch
    let stride = rig.skates ? (simd_dot(ways, strides(Self.glides)) * (1 - fast) + library.clip(.skate_sprint).stride * fast) * rig.scale : (simd_dot(ways, strides(Self.creeps)) * c
      + ((simd_dot(ways, strides(Self.walks)) * (1 - run) + (simd_dot(ways, strides(Self.runs)) * (1 - fast) + library.clip(.sprint).stride * fast) * run)) * (1 - c)) * rig.scale
    let before = phase
    phase += s * dt / max(stride, 0.6) * (i.mode == .airborne ? 0.35 : 1)
    if grounded, moving > 0.45 {
      if before < 0.5, phase >= 0.5 { pose.step = .right } else if phase >= 1 { pose.step = .left }
    }
    phase -= phase.rounded(.down)

    // Leans into acceleration and into curves.
    let change = (v - SIMD2(last.velocity.x, last.velocity.z)) / dt
    let fwd = SIMD2(sin(bodyYaw), -cos(bodyYaw)), rt = SIMD2(cos(bodyYaw), sin(bodyYaw))
    pull += (SIMD2(simd_dot(change, fwd), simd_dot(change, rt)) - pull) * damp(7, dt)
    let tilt = !grounded ? SIMD2<Float>() : rig.skates ? SIMD2(HFAnim.clamp(pull.x * 0.0085, 0.17), HFAnim.clamp(pull.y * 0.021, 0.46)) : SIMD2(HFAnim.clamp(pull.x * 0.0075, 0.16), HFAnim.clamp(pull.y * 0.0075, 0.14))
    if rig.skates { brake(s, grounded, v, dt) }
    lean += (tilt - lean) * damp(10, dt)

    // Take-off and touchdown
    let flying = i.mode == .airborne && scene == .play
    if flying {
      if last.mode != .airborne { airTime = 0; launched = i.velocity.y > 2 }
      airTime += dt
    } else if i.mode == .grounded, last.mode == .airborne || last.mode == .gliding || last.mode == .skydiving {
      landTime = 0
      landPower = saturate((i.landingSpeed - 2.2) / 7)
    }
    landTime += dt
    let up: Float = flying ? (launched ? 1 : ramp(airTime, 0.05, 0.2)) : 0
    air += (up - air) * damp(flying ? 22 : 17, dt)
  }

  /// The hockey stop: whoever comes in fast and lets go throws both blades across the ice.
  private func brake(_ s: Float, _ grounded: Bool, _ v: SIMD2<Float>, _ dt: Float) {
    stopTime += dt
    cruise = max(s, cruise - 7 * dt)
    if grounded, s < cruise * 0.55, cruise > 3.4, stopTime > 0.7, abs(travel) < 1.2, s < 2.4 {
      stopTime = 0
      stopPower = ramp(cruise, 2, 4.8)
      stopRight = lean.y != 0 ? lean.y < 0 : !stopRight
      stopAngle = travel
      cruise = 0
      pose.stop = stopPower
      pose.stepPosition = p[Joint.legL + 3]
    }
  }

  // MARK: Local poses

  @inline(__always) private func clear(_ x: UnsafeMutablePointer<Quat>) { x.update(repeating: .zero, count: Joint.count) }
  @inline(__always) private func tidy(_ x: UnsafeMutablePointer<Quat>, _ joints: Range<Int> = 0..<Joint.count) { for j in joints { x[j] = x[j].unit } }

  /// Everything in normal play, before aim and items have their say.
  private func layBody(_ i: CharacterInput, _ dt: Float) {
    clear(l)
    var h = SIMD3<Float>(), total: Float = 0
    @inline(__always) func put(_ c: ClipID, _ t: Float, _ w: Float) {
      guard w > 0.004 else { return }
      library.add(c, at: t, weight: w, to: l, &h)
      total += w
    }
    let c = saturate(i.crouch), still = 1 - moving
    if rig.skates {
      // Deep curves are ridden on both blades.
      let carve = moving * 0.55 * smoothstep01((abs(pull.y) - 9) / 16)
      put(.skate_idle, clock, still * (1 - c))
      put(.skate_crouch, clock, max(c, carve))
      let w = moving * (1 - c) * (1 - carve)
      for k in 0..<4 { put(Self.glides[k], phase * library.clip(Self.glides[k]).duration, w * ways[k] * (k == 0 ? 1 - fast : 1)) }
      put(.skate_sprint, phase * library.clip(.skate_sprint).duration, w * ways.x * fast)
      tidy(l)
      hips = rig.hips(h / max(total, 1e-4))
      let braking = stopPower * ramp(stopTime, 0, 0.09) * (1 - ramp(stopTime, 0.5, 0.85)) * still * (1 - c)
      if braking > 0.01 { blend(braking, [(stopRight ? .skate_stop_r : .skate_stop_l, stopTime, 1)]) }
      rise()
      layArms(i)
      return
    }
    put(carry == .none ? rig.idle : carry == .one ? .idle : .idle_armed, clock, still * (1 - c))
    put(.crouch_idle, clock, still * c)
    let r = run, f = fast
    for k in 0..<4 {
      let w = moving * ways[k]
      guard w > 0.004 else { continue }
      @inline(__always) func gait(_ id: ClipID, _ w: Float) { put(id, phase * library.clip(id).duration, w) }
      gait(Self.walks[k], w * (1 - c) * (1 - r))
      gait(Self.runs[k], w * (1 - c) * r * (k == 0 ? 1 - f : 1))
      if k == 0 { gait(.sprint, w * (1 - c) * r * f) }
      gait(Self.creeps[k], w * c)
    }
    tidy(l)
    hips = rig.hips(h / max(total, 1e-4))
    rise()
    layArms(i)
  }

  /// Jumps, falls and landings on top of the gait.
  private func rise() {
    if air > 0.01 {
      let rise: Float = launched ? 1 - ramp(airTime, 0.32, 0.52) : 0
      blend(air, [(.jump, airTime, rise), (.fall, clock, 1 - rise)])
    }
    let land = library.clip(.land)
    if landTime < land.duration, landPower > 0.02, scene == .play {
      blend(landPower * (1 - 0.6 * moving) * (1 - ramp(landTime, land.duration * 0.35, land.duration)), [(.land, landTime, 1)])
    }
  }

  /// Mixes a few clips and blends the result over the whole body.
  @inline(__always) private func blend(_ w: Float, _ clips: InlineArray<2, (ClipID, Float, Float)>) { mixIn(w, clips[0], clips[1]) }
  @inline(__always) private func blend(_ w: Float, _ clip: InlineArray<1, (ClipID, Float, Float)>) { mixIn(w, clip[0], (.idle, 0, 0)) }

  private func mixIn(_ w: Float, _ a: (ClipID, Float, Float), _ b: (ClipID, Float, Float)) {
    guard w > 0.005 else { return }
    clear(u)
    var h = SIMD3<Float>()
    if a.2 > 0.004 { library.add(a.0, at: a.1, weight: a.2, to: u, &h) }
    if b.2 > 0.004 { library.add(b.0, at: b.1, weight: b.2, to: u, &h) }
    for j in 0..<Joint.count { l[j] = mix(l[j], u[j].unit, w) }
    hips = lerp(hips, rig.hips(h / max(a.2 + b.2, 1e-4)), w)
  }

  /// Rotation of the chest relative to the feet in the pose of the arms, and how much of it to use.
  private var bearing = Quat.still
  private var bearingWeight: Float = 0

  private func layArms(_ i: CharacterInput) {
    bearingWeight = 0
    var hold: ClipID?, time = clock, arms = Joint.armL..<Joint.legL
    var second: ClipID?
    if let d = deed { hold = d; time = deedTime } else {
      switch carry {
      case .none, .swing: return
      case .rifle: hold = .idle_armed; second = .aim_rifle
      case .launcher: hold = .idle_armed; second = .aim_launcher
      case .pistol: hold = .aim_pistol
      case .stick: hold = .aim_melee
      case .box: hold = .hold_box; time = 0
      case .one: hold = library.holdsOne ? .hold_one : i.item?.use == .eat ? .eat : i.item?.use == .drink ? .drink : .throw; time = 0; arms = Joint.armR..<Joint.legL
      }
    }
    guard let hold else { return }
    clear(u)
    var h = SIMD3<Float>()
    let k = second == nil ? 0 : aim
    if k < 0.996 { library.add(hold, at: time, weight: 1 - k, to: u, &h, joints: 1..<Joint.legL) }
    if let second, k > 0.004 { library.add(second, at: clock, weight: k, to: u, &h, joints: 1..<Joint.legL) }
    tidy(u, 1..<Joint.legL)
    for j in arms { l[j] = u[j] }
    if carry == .one, deed == nil { return }
    bearing = turn(turn(u[Joint.hips], u[Joint.spine1]), turn(u[Joint.spine2], u[Joint.chest]))
    let quiet = 1 - moving
    bearingWeight = deed != nil ? lerp(0.7, 1, quiet) : lerp(lerp(0.3, 0.85, quiet), 0.92, aim)
    if deed != nil {
      // The clip also knows where the head goes: tipped back to drink, down to the hands to reload.
      for j in Joint.neck...Joint.jaw { l[j] = u[j] }
    }
  }

  private func playScene(_ i: CharacterInput) {
    clear(l)
    var h = SIMD3<Float>()
    let c: ClipID, t: Float
    switch scene {
    case .dive: (c, t) = (.skydive, clock)
    case .glide: (c, t) = (.glide, clock)
    case .out: (c, t) = (.knocked_out, sceneTime)
    case .climb: (c, t) = (.mantle, saturate(i.climb ?? 1) * library.clip(.mantle).duration)
    case .emote(let e): (c, t) = (e, sceneTime)
    case .play: return
    }
    library.add(c, at: t, weight: 1, to: l, &h)
    tidy(l)
    hips = rig.hips(h)
    bearingWeight = 0
  }

  /// Flinching when hit.
  private func react(_ dt: Float) {
    flinch.step(stiffness: 190, damping: 17, dt: dt)
    kick.step(stiffness: 420, damping: 30, dt: dt)
    hitTime += dt
    let d = library.clip(.hit).duration
    guard hitTime < d, scene == .play || scene == .glide || scene == .dive else { return }
    clear(u)
    var h = SIMD3<Float>()
    library.add(.hit, at: hitTime, weight: 1, to: u, &h, joints: 1..<Joint.legL)
    for j in 1..<Joint.legL { l[j] = turn(l[j], share(u[j].unit, hitPower * (j < Joint.armL ? 1 : 0.6))) }
  }

  /// Carries the difference between what was on screen and a pose that does not fit to it over into the new pose, where it fades.
  /// Returns how much of the difference is left. The hips, the chest and the item have their own, because they are placed in the world.
  private func smooth(_ dt: Float) -> Float {
    if jolted {
      jolted = false
      guard shownOnce else { return 0 }
      for j in 2..<Joint.count { gap[j] = turn(shown[j], l[j].inverse) }
      joltTime = 0
    } else { joltTime += dt }
    guard joltTime < joltLength else { return 0 }
    let k = 1 - smoothstep01(joltTime / joltLength)
    for j in 2..<Joint.count { l[j] = turn(share(gap[j], k), l[j]) }
    return k
  }

  /// Local rotations of the finished pose, hands on the item and feet on the ground included.
  private func remember() {
    for j in 2..<Joint.count { shown[j] = turn(q[library.parents[j]].inverse, q[j]) }
    let away = heading(bodyYaw).inverse
    hipsShown = turn(away, p[1] - last.position)
    hipsTurnShown = turn(away, q[1])
    shownOnce = true
  }

  // MARK: World space

  @inline(__always) private func link(_ j: Int) {
    let a = library.parents[j]
    q[j] = turn(q[a], l[j])
    p[j] = p[a] + turn(q[a], rig.offsets[j])
  }

  private func follow(from a: Int, to b: Int) { for j in a..<b { link(j) } }

  /// Puts the hips where they belong. Everything else hangs from them.
  private func stand(_ i: CharacterInput, _ dt: Float, _ fade: Float) {
    let on = scene == .play ? 1 as Float : 0
    drive += (on - drive) * damp(on > drive ? 9 : 14, dt)
    pose.glider = nil
    q[0] = heading(bodyYaw)
    p[0] = i.position
    switch scene {
    case .play, .climb, .out, .emote:
      q[0] = turn(q[0], turn(aboutX(-lean.x), aboutZ(-lean.y)))
      p[1] = p[0] + turn(q[0], turn(heading(legYaw), hips)) + SIMD3(0, sink, 0)
      q[1] = turn(q[0], turn(heading(legYaw * 0.6), l[1]))
    case .dive:
      // Belly down, and head first when looking down. Leans into turns.
      let steep = smoothstep01((-i.pitch - radians(20)) / radians(50)), centre = SIMD3<Float>(0, 1, 0)
      let side = simd_dot(i.velocity, HFCore.right(yaw: bodyYaw))
      lean += (SIMD2(steep * 0.95, HFAnim.clamp(side * 0.028, 0.5)) - lean) * damp(4, dt)
      let tip = turn(aboutZ(-lean.y), aboutX(-lean.x))
      q[0] = turn(q[0], tip)
      p[0] = i.position + centre - turn(q[0], centre)
      p[1] = p[0] + turn(q[0], hips)
      q[1] = turn(q[0], l[1])
    case .glide:
      // Bar and body swing around the canopy. The body lags behind the bar.
      let side = simd_dot(i.velocity, HFCore.right(yaw: bodyYaw)), ahead = simd_dot(i.velocity, forward(yaw: bodyYaw))
      lean += (SIMD2(HFAnim.clamp((ahead - 11) * 0.02, 0.2), HFAnim.clamp(side * 0.05, 0.38)) - lean) * damp(3.5, dt)
      let bar = i.position + SIMD3(0, Self.barHeight, 0), wing = turn(q[0], turn(aboutZ(-lean.y), aboutX(-lean.x * 0.5)))
      pose.glider = matrix(wing, bar)
      q[0] = turn(q[0], turn(aboutZ(-lean.y * 0.7), aboutX(lean.x)))
      p[0] = bar - turn(q[0], SIMD3(0, Self.barHeight * rig.tall, -0.06))
      p[1] = p[0] + turn(q[0], hips)
      q[1] = turn(q[0], l[1])
    }
    if fade > 0 {
      let body = heading(bodyYaw), o = turn(body.inverse, p[1] - i.position), r = turn(body.inverse, q[1])
      if fade == 1 { hipsGap = hipsShown - o; hipsTurnGap = turn(hipsTurnShown, r.inverse) }
      p[1] = i.position + turn(body, o + hipsGap * fade)
      q[1] = turn(body, turn(share(hipsTurnGap, fade), r))
    }
  }

  /// Height of the glider's bar above the feet.
  static let barHeight: Float = 2.05

  /// Turns chest and head towards the aim and spreads the turn over the spine.
  private func steer(_ i: CharacterInput, _ dt: Float, _ fade: Float) {
    let armed = bearingWeight
    // Chest: from the gait or from the pose of the arms, turned to where the player aims.
    let a = turn(turn(l[1], l[2]), turn(l[3], l[4]))
    var stance = mix(a, bearing, armed)
    if fade == 1 { stanceGap = turn(stanceShown, stance.inverse) }
    if fade > 0 { stance = turn(share(stanceGap, fade), stance) }
    stanceShown = stance
    let loose = (1 - aim) * (deed == nil && (carry == .none || carry == .swing || carry == .one) ? 1 : 0.25)
    let twist = wrapAngle(i.yaw - bodyYaw)
    let yaw = bodyYaw + twist * lerp(1, 0.7, loose) + legYaw * 0.5 * loose
    let pitch = i.pitch * lerp(fast > 0.5 ? 0.08 : 0.2, 0.6, aim)
    var goal = turn(turn(heading(yaw), aboutX(pitch)), stance)
    goal = turn(turn(heading(bodyYaw), turn(aboutX(-lean.x * 0.7 + flinch.value.x), aboutZ(-lean.y * 0.7 + flinch.value.y))), turn(heading(bodyYaw).inverse, goal))

    let s1 = turn(q[1], l[2]), s2 = turn(s1, l[3]), s3 = turn(s2, l[4])
    let fix = limited(share(turn(goal, s3.inverse), drive), 1.7)
    q[2] = turn(share(fix, 1.0 / 3), s1)
    q[3] = turn(share(fix, 2.0 / 3), s2)
    q[4] = turn(fix, s3)
    p[2] = p[1] + turn(q[1], rig.offsets[2])
    p[3] = p[2] + turn(q[2], rig.offsets[3])
    p[4] = p[3] + turn(q[3], rig.offsets[4])

    // Head
    var look = turn(heading(i.yaw), aboutX(HFAnim.clamp(i.pitch * 0.85, 0.9)))
    if let t = i.lookAt {
      let d = t - (p[4] + SIMD3(0, 0.3, 0)), a = yawPitch(of: d)
      look = turn(heading(bodyYaw + HFAnim.clamp(wrapAngle(a.yaw - bodyYaw), 1.35)), aboutX(HFAnim.clamp(a.pitch, 0.7)))
    }
    let want: Float = deed == nil ? lerp(0.82, 0.95, aim) : deed == .throw || deed == .melee || deed == .punch_l || deed == .punch_r ? 0.8 : 0.25
    gaze += (want - gaze) * damp(9, dt)
    let neck = turn(q[4], l[5]), head = turn(neck, l[6])
    // Cocks the head a little with the stock of a rifle.
    if carry == .rifle { look = turn(look, aboutZ(-0.07 * aim)) }
    var goalHead = mix(head, look, gaze * drive)
    // In the menu the clip leads. Whenever it looks about ahead, the eyes stay with whoever watches, and the tilt of the head stays.
    if showsProp, i.lookAt != nil {
      let a = turn(head, SIMD3<Float>(0, 0, -1)), b = turn(look, SIMD3<Float>(0, 0, -1)), d = simd_dot(a, b), n = simd_cross(a, b)
      watching += (ramp(d, 0.86, 0.97) - watching) * damp(5, dt)
      goalHead = turn(share(Quat(n.x, n.y, n.z, 1 + d).unit, 0.9 * watching), head)
    }
    let reachable = limited(turn(q[4].inverse, goalHead), 1.45)
    goalHead = turn(q[4], reachable)
    let nod = turn(goalHead, head.inverse)
    q[5] = turn(share(nod, 0.45), neck)
    p[5] = p[4] + turn(q[4], rig.offsets[5])
    q[6] = goalHead
    p[6] = p[5] + turn(q[5], rig.offsets[6])
    follow(from: 7, to: Joint.armL)
  }
  private var gaze: Float = 0.8
  private var watching: Float = 0

  // MARK: Hands and what they hold

  private func carryItem(_ i: CharacterInput, _ dt: Float, _ fade: Float) {
    for a in [Joint.armL, Joint.armR] as InlineArray<2, Int> { follow(from: a, to: a + 4) }
    link(Joint.weapon)
    link(Joint.back)
    pose.item = nil

    if scene == .glide, let g = pose.glider {
      let bar = library.gliderBar
      hang(Joint.armL, g.transformPoint(SIMD3(-bar, 0, 0)))
      hang(Joint.armR, g.transformPoint(SIMD3(bar, 0, 0)))
    }
    if scene == .climb { grab(i) }

    guard let item = i.item else {
      // The empty palm is remembered as well, because the next item starts there.
      let away = q[Joint.chest].inverse
      itemTurn = turn(away, q[Joint.weapon])
      itemPosition = turn(away, p[Joint.weapon] - p[Joint.chest])
      (gripR, gripL) = (0, 0)
      follow(from: Joint.armL + 4, to: Joint.armR)
      follow(from: Joint.armR + 4, to: Joint.legL)
      return
    }

    // Where the clip has it: in the palm.
    var turnTo = q[Joint.weapon], place = p[Joint.weapon]
    let palm = (turnTo, place), shoulder = p[Joint.armR + 1]
    let busy = deed != nil
    var inHand = scene == .play || (scene == .climb && item.isGun)
    if inHand, !busy, item.isGun, carry != .swing {
      let exact = turn(heading(i.yaw), aboutX(i.pitch))
      let low = turn(heading(i.yaw + 0.12), aboutX(-0.72 + i.pitch * 0.25))
      let goal = item.style == .pistol ? mix(low, exact, aim) : exact
      var c = share(turn(goal, turnTo.inverse), item.style == .pistol ? 1 : aim)
      if draw > 0 { c = turn(turn(heading(i.yaw), turn(aboutX(-1.0 * smoothstep01(draw)), heading(i.yaw).inverse)), c) }
      turnTo = turn(c, turnTo)
      place = shoulder + turn(c, place - shoulder)
      // Kicks back and up around the grip, and bobs with the steps.
      let steady = heading(i.yaw), bob = moving * (0.4 + 0.6 * run)
      place += turn(turnTo, SIMD3(0, 0, kick.value.x)) + turn(steady, SIMD3(0.007 * sin(2 * .pi * phase), 0.006 * cos(4 * .pi * phase), 0) * bob) - SIMD3(0, 0.16 * smoothstep01(draw), 0)
      turnTo = turn(turnTo, aboutX(kick.value.y))
    } else if inHand, !busy, draw > 0 {
      place -= SIMD3(0, 0.22 * smoothstep01(draw), 0)
    }
    if !inHand, item.isGun || item.style == .stick {
      // Slung across the back while the hands are needed.
      let b = q[Joint.back]
      turnTo = turn(b, turn(aboutZ(0.62), aboutX(.pi / 2)))
      place = p[Joint.back] + turn(b, SIMD3(0.02, -0.16, 0.07))
      inHand = false
    }

    // A change of place becomes a short flight, measured from the chest.
    let chest = q[Joint.chest], toChest = chest.inverse
    let r = turn(toChest, turnTo), o = turn(toChest, place - p[Joint.chest])
    if fade == 1 { itemGap = itemPosition - o; itemGapTurn = turn(itemTurn, r.inverse) }
    itemTurn = fade > 0 ? turn(share(itemGapTurn, fade), r) : r
    itemPosition = o + itemGap * fade
    turnTo = turn(chest, itemTurn)
    place = p[Joint.chest] + turn(chest, itemPosition)

    // Both hands go where the item is.
    let both = inHand && item.foregrip != nil && item.style != .one && carry != .swing
    var free: Float = both ? 0 : 1
    if both, let d = deed, d != .melee {
      let c = library.clip(d)
      free = d == .reload_shell || d == .reload_rifle || d == .reload_pistol ? ramp(deedTime, 0, 0.14) * (1 - ramp(deedTime, c.duration - 0.22, c.duration - 0.04)) : 1
    }
    gripR += ((inHand ? 1 : 0) - gripR) * damp(inHand ? 30 : 24, dt)
    gripL += ((1 - free) - gripL) * damp(17, dt)
    let handTurn = turn(turnTo, turn(item.gripTurn, l[Joint.weapon].inverse))
    let grip = place
    let rel = turn(palm.0.inverse, q[Joint.armL + 3])
    if gripR > 0.01 { hand(Joint.armR, handTurn, grip - turn(handTurn, rig.offsets[Joint.weapon]), gripR) }
    if gripL > 0.01, let f = item.foregrip {
      let t = turn(turnTo, rel), o = rig.offsets[Joint.weapon]
      let spot = place + turn(turnTo, f - item.grip)
      hand(Joint.armL, t, spot - turn(t, SIMD3(-o.x, o.y, o.z)), gripL)
    }
    link(Joint.weapon)
    follow(from: Joint.armL + 4, to: Joint.armR)
    follow(from: Joint.armR + 4, to: Joint.legL)

    if !followThrough, inHand || item.isGun || item.style == .stick {
      pose.item = matrix(turnTo, place - turn(turnTo, item.grip))
      pose.muzzle = place + turn(turnTo, item.muzzle - item.grip)
    } else { pose.muzzle = p[Joint.weapon] }
  }

  /// Brings a hand to a place. The elbow stays in the plane in which the pose bends it, and the forearm takes half of the twist of the wrist.
  private func hand(_ a: Int, _ goal: Quat, _ place: SIMD3<Float>, _ w: Float) {
    let t = mix(q[a + 3], goal, w)
    reach(q, p, a + 1, a + 2, a + 3, to: lerp(p[a + 3], place, w), hinge: 1)
    q[a + 3] = t
    let wrist = twist(turn(q[a + 2].inverse, t)), arm = twist(turn(q[a + 1].inverse, q[a + 2]))
    q[a + 2] = turn(q[a + 2], aboutY(HFAnim.clamp((wrist - arm) * 0.5, 1.2)))
  }

  private func hang(_ a: Int, _ bar: SIMD3<Float>) {
    let o = rig.offsets[Joint.weapon], side: Float = a == Joint.armL ? -1 : 1, t = q[a + 3]
    hand(a, t, bar - turn(t, SIMD3(o.x * side, o.y, o.z)), 1)
  }

  /// Climbing: the hands push down on the edge while the body goes up.
  private func grab(_ i: CharacterInput) {
    let t = saturate(i.climb ?? 1), w = ramp(t, 0, 0.3) * (1 - ramp(t, 0.68, 0.95))
    guard w > 0.01 else { return }
    let f = forward(yaw: bodyYaw), r = HFCore.right(yaw: bodyYaw), edge = i.climbTarget - f * 0.24 + SIMD3(0, 0.035, 0)
    let flat = turn(q[0], aboutX(1.25))
    hand(Joint.armL, turn(flat, aboutY(-0.35)), edge - r * 0.2, w)
    if i.item?.isGun != true { hand(Joint.armR, turn(flat, aboutY(0.35)), edge + r * 0.2, w) }
  }

  // MARK: Feet

  private func plant(_ i: CharacterInput, _ dt: Float, _ detail: Detail, _ ground: Ground) {
    let turnLeg = heading(legYaw * 0.4)
    for a in [Joint.legL, Joint.legR] as InlineArray<2, Int> {
      q[a] = turn(turnLeg, turn(q[1], l[a]))
      p[a] = p[1] + turn(q[1], rig.offsets[a])
      link(a + 1)
      link(a + 2)
    }
    let stands = i.mode == .grounded && (scene == .play || { if case .emote = scene { true } else { false } }())
    let standing = stands && scene == .play && moving < 0.35 && air < 0.4 && !rig.skates
    var lowest: Float = 0
    let slope = i.groundNormal.y > 0.4 ? i.groundNormal : worldUp
    choose(&left, &right, standing, dt)
    for side in 0..<2 {
      let a = side == 0 ? Joint.legL : Joint.legR
      var foot = side == 0 ? left : right
      let ideal = p[a + 2], idealTurn = q[a + 2]
      // Height of the ground at the foot. It follows slopes without delay, and only edges are smoothed.
      let at = foot.held ? lerp(ideal, foot.position, foot.hold) : ideal
      var n = slope, shift = SIMD2<Float>()
      if stands {
        let d = at - i.position
        var h = -(n.x * d.x + n.z * d.z) / n.y
        if detail == .full {
          let ball = at + turn(foot.held ? mix(idealTurn, foot.rotation, foot.hold) : idealTurn, rig.offsets[a + 3])
          if let k = ground(SIMD3(at.x, i.position.y, at.z), SIMD3(ball.x, i.position.y, ball.z), foot.held), abs(k.height - i.position.y) < 0.5 {
            h = k.height - i.position.y
            if k.level { (n, shift) = (worldUp, k.shift) }
          }
        }
        h = i.position.y + HFAnim.clamp(h, 0.42)
        let way = simd_length(SIMD2(at.x - foot.under.x, at.z - foot.under.z)), change = h - foot.under.y
        var y = foot.level + (abs(change) <= 1.2 * way + 0.004 ? change : 0)
        if abs(h - y) > 0.6 { y = h }
        foot.level = y + (h - y) * damp(20, dt)
        foot.under = SIMD3(at.x, h, at.z)
        foot.ground = foot.level - i.position.y
      } else {
        foot.ground -= foot.ground * damp(12, dt)
        foot.level = i.position.y + foot.ground
        foot.under = SIMD3(at.x, foot.level, at.z)
      }
      foot.shift += (shift - foot.shift) * damp(16, dt)
      lowest = min(lowest, foot.ground)

      var goal = ideal, goalTurn = idealTurn
      if foot.hold > 0.01 {
        // A standing foot stays on its spot in the world and takes a step when the body has moved on.
        let lift = foot.step < 1 ? sin(.pi * foot.step) * 0.055 : 0
        goal = lerp(goal, SIMD3(foot.position.x, ideal.y + lift, foot.position.z), foot.hold)
        goalTurn = mix(goalTurn, foot.rotation, foot.hold)
      }
      goal += SIMD3(foot.shift.x, foot.ground - sink, foot.shift.y)
      if stands {
        let near = 1 - saturate((ideal.y - sink - i.position.y - 0.10) / 0.12)
        // Stairs collide as smooth ramps, but their treads are level: from 17 to 23 degrees on, feet no longer follow the slope.
        let tilt = 1 - saturate((0.955 - n.y) / 0.035)
        if near > 0, tilt > 0, n.y < 0.9995 { goalTurn = turn(share(arc(worldUp, n), 0.8 * near * tilt), goalTurn) }
        // Neither ankle nor ball goes lower than on a flat sole: a mixture of two gaits would press the toes into the ground.
        let toe = turn(goalTurn, rig.offsets[a + 3]), high = goal.y - i.position.y - foot.ground
        goal.y += max(0, rig.ankle - high, rig.ball - high - toe.y - (n.x * toe.x + n.z * toe.z) / n.y)
      }
      if stands || abs(foot.ground) > 0.002 || foot.hold > 0.01 {
        reach(q, p, a, a + 1, a + 2, to: goal, hinge: -1)
        q[a + 2] = goalTurn
      }
      link(a + 3)
      foot.out = p[a + 2]
      foot.outRotation = q[a + 2]
      if side == 0 { left = foot } else { right = foot }
    }
    // The hips come down far enough for the lower foot to reach. This takes effect with the next frame.
    sink += ((stands ? max(lowest, -0.4) : 0) - sink) * damp(13, dt)
    if let s = pose.step { pose.stepPosition = s == .left ? p[Joint.legL + 3] : p[Joint.legR + 3] }
  }

  /// Decides which foot stays and which one steps.
  private func choose(_ a: inout Foot, _ b: inout Foot, _ standing: Bool, _ dt: Float) {
    func prepare(_ f: inout Foot, _ leg: Int) -> Float {
      f.hold += ((standing ? 1 : 0) - f.hold) * damp(standing ? 18 : 26, dt)
      if !standing { f.held = false; f.step = 1; return 0 }
      if !f.held { f.held = true; f.position = f.out; f.rotation = f.outRotation; f.step = 1; f.hold = 1 }
      let d = p[leg + 2] - f.position, w = min(abs(simd_dot(q[leg + 2], f.rotation)), 1)
      return simd_length(SIMD2(d.x, d.z)) / 0.085 + 2 * acos(w) / 0.42
    }
    let ea = prepare(&a, Joint.legL), eb = prepare(&b, Joint.legR)
    guard standing else { return }
    func begin(_ f: inout Foot, _ error: Float) {
      f.from = f.position
      f.fromRotation = f.rotation
      f.step = 0
      f.stepLength = lerp(0.27, 0.16, saturate((error - 1) / 5))
      }
    let still = a.step >= 1 && b.step >= 1
    if still { if ea >= eb, ea > 1 { begin(&a, ea) } else if eb > 1 { begin(&b, eb) } } else if a.step >= 1, b.step > 0.7, ea > 1 { begin(&a, ea) } else if b.step >= 1, a.step > 0.7, eb > 1 { begin(&b, eb) }
    func advance(_ f: inout Foot, _ leg: Int) {
      guard f.step < 1 else { return }
      f.step = min(1, f.step + dt / f.stepLength)
      let k = smoothstep01(f.step)
      f.position = lerp(f.from, p[leg + 2], k)
      f.rotation = mix(f.fromRotation, q[leg + 2], k)
      if f.step >= 1, pose.step == nil { pose.step = leg == Joint.legL ? .left : .right }
    }
    advance(&a, Joint.legL)
    advance(&b, Joint.legR)
  }

  // MARK: Loose parts

  private func dangle(_ dt: Float) {
    if let e = rig.ears { swing(Joint.earL, 0, e, up: true, dt); swing(Joint.earR, 1, e, up: true, dt) }
    if let t = rig.tail { for k in 0..<4 { swing(Joint.tail + k, 2 + k, t, up: false, dt) } } else { follow(from: Joint.tail, to: Joint.tail + 4) }
    if let b = rig.back { swing(Joint.back, 6, b, up: false, dt) }
  }

  /// A damped pendulum on a joint, driven by the way its anchor is thrown about.
  private func swing(_ j: Int, _ k: Int, _ c: SkinRig.Loose, up: Bool, _ dt: Float) {
    let a = library.parents[j], base = turn(q[a], c.alive ? l[j] : rig.rest[j])
    p[j] = p[a] + turn(q[a], rig.offsets[j])
    var d = dangles[k]
    if !d.known { d.known = true; d.anchor = p[j]; d.speed = SIMD3() }
    let v = (p[j] - d.anchor) / dt
    var push = (d.speed - v) / dt
    let hard = simd_length(push)
    if hard > 70 { push *= 70 / hard }
    d.anchor = p[j]
    d.speed += (v - d.speed) * 0.6
    if c.gravity > 0 {
      // What hangs keeps hanging when the body bends. In the pose it was modelled in, it is at rest.
      let upright = heading(bodyYaw), at = turn(upright, rig.inverseRotation[j].inverse)
      push += (SIMD3<Float>(0, -9.81, 0) - turn(base, turn(at.inverse, SIMD3<Float>(0, -9.81, 0)))) * c.gravity
    }
    let f = turn(base.inverse, push) / c.length, s: Float = up ? 1 : -1
    d.swing.step(stiffness: c.stiffness, damping: c.damping, push: SIMD2(f.z, -f.x) * s, dt: dt)
    d.swing.value = simd_clamp(d.swing.value, SIMD2(repeating: -c.limit), SIMD2(repeating: c.limit))
    dangles[k] = d
    q[j] = turn(base, Quat(d.swing.value.x * 0.5, 0, d.swing.value.y * 0.5, 1).unit)
  }

  // MARK: Output

  /// Shrinks everything that hangs on a joint to a point.
  private static func gone(_ at: SIMD3<Float>) -> simd_float4x4 { simd_float4x4(columns: (SIMD4(), SIMD4(), SIMD4(), SIMD4(at, 1))) }

  private var showsProp: Bool { if case .emote(let c) = scene { c == rig.menu } else { false } }

  private func finish(_ i: CharacterInput) {
    if rig.tail == nil { follow(from: Joint.tail, to: Joint.tail + 4) }
    var lo = p[1], hi = p[1]
    for j in 0..<Joint.count {
      palette[j] = matrix(turn(q[j], rig.inverseRotation[j]), p[j] + turn(q[j], rig.inversePosition[j]))
      if j > 0 { lo = simd_min(lo, p[j]); hi = simd_max(hi, p[j]) }
    }
    // What the skin brings along itself: a stick on the back while no other is around, and something in the hand when there is time for it.
    if rig.ownStick, i.item?.style == .stick { palette[Joint.back] = Self.gone(p[Joint.back]) }
    if !showsProp { palette[Joint.weapon] = Self.gone(p[Joint.weapon]) } else if rig.takesFromBack { palette[Joint.back] = Self.gone(p[Joint.back]) }
    pose.bounds = AABB(min: lo - 0.3, max: hi + 0.3)
    pose.eyes = p[Joint.head] + turn(q[Joint.head], SIMD3(0, 0.07, -0.09))
    pose.visibility = scene == .out ? 1 - ramp(sceneTime, 0.75, 1.75) : i.mode == .aboard ? 0 : 1
  }
}
