import HFCore
import HFWorld
import simd

/// Things WeaponMotor did on one tick, for sounds and the HUD.
public struct WeaponEvents: OptionSet, Sendable, Hashable {
  public let rawValue: UInt16
  public init(rawValue: UInt16) { self.rawValue = rawValue }
  public static let equipped = WeaponEvents(rawValue: 1 << 0)
  public static let reload = WeaponEvents(rawValue: 1 << 1)
  public static let reloadStep = WeaponEvents(rawValue: 1 << 2)
  public static let dryFire = WeaponEvents(rawValue: 1 << 3)
  public static let useStarted = WeaponEvents(rawValue: 1 << 4)
  public static let useCancelled = WeaponEvents(rawValue: 1 << 5)
  public static let used = WeaponEvents(rawValue: 1 << 6)
  public static let emote = WeaponEvents(rawValue: 1 << 7)
  /// A swing began. Its hit follows as a FiredShot.
  public static let swing = WeaponEvents(rawValue: 1 << 8)
}

/// One pull of the trigger, one throw, or the moment a swing connects. Contains everything that decides where it goes,
/// so that a client that predicts it draws the same rays as the host.
public struct FiredShot: Sendable, Equatable {
  public var player: PlayerID
  /// none for fists.
  public var kind: ItemKind
  public var rarity: Rarity
  /// Half angle of the cone for this shot.
  public var spread: Float = 0
  public var pellets = 1
  /// From the match seed, the player and the input tick.
  public var seed: UInt64
  /// Recoil at the moment of firing. By the end of the tick the player's own has grown by the kick of this very round.
  public var recoil: SIMD2<Float>

  /// Unit direction of one pellet around the aim. Pellets are spread evenly over the cone rather than clumped.
  public func direction(_ pellet: Int, around d: SIMD3<Float>) -> SIMD3<Float> {
    guard spread > 1e-6 else { return d }
    var g = SeededRandom(seed: seed &+ UInt64(pellet) &* 0x9E37_79B9)
    let turn = pellets > 1 ? Float(pellet) * 2.39996 + SeededRandomTurn.first(seed) : g.float(0, 2 * .pi)
    let distance = pellets > 1 ? ((Float(pellet) + g.float()) / Float(pellets)).squareRoot() : g.float().squareRoot()
    let side = simd_normalize(simd_cross(d, abs(d.y) > 0.99 ? SIMD3(1, 0, 0) : worldUp)), up = simd_cross(side, d)
    let r = tan(spread * distance)
    return simd_normalize(d + side * (r * cos(turn)) + up * (r * sin(turn)))
  }

  private enum SeededRandomTurn {
    static func first(_ seed: UInt64) -> Float { var g = SeededRandom(seed: seed); return g.float(0, 2 * .pi) }
  }
}

public struct WeaponOutput: Sendable {
  public var events: WeaponEvents = []
  /// What the events are about.
  public var kind: ItemKind = .none
  public var shot: FiredShot?
}

/// Handles what is in the hands: switching, firing, reloading, swinging, throwing, eating and emotes.
///
/// A pure function of state and input like PlayerMotor, so clients can predict it. What a shot hits is not decided here.
public enum WeaponMotor {
  static let triggerMemory: Float = 0.14
  static let throwWindup: Float = 0.28

  public static func step(_ p: inout PlayerState, input: PlayerInput, seed: UInt64, dt: Float = tickDuration) -> WeaponOutput {
    var out = WeaponOutput()
    let held = input.buttons, pressed = held.subtracting(p.weapon.held)
    p.weapon.held = held
    p.weapon.sinceShot = min(p.weapon.sinceShot + dt, 10)
    p.weapon.cooldown = max(p.weapon.cooldown - dt, -dt)
    // A press is remembered for a moment, and while something is being drawn for as long as the button is held.
    if pressed.contains(.fire) { p.weapon.triggerBuffer = triggerMemory } else if p.action != .equipping || !held.contains(.fire) {
      p.weapon.triggerBuffer = max(0, p.weapon.triggerBuffer - dt)
    }

    guard p.mode == .grounded || p.mode == .airborne, p.motor.mantle == 0 else {
      // Hands are full with the glider or the ledge.
      cancel(&p, &out)
      p.weapon.strike = 0
      if p.mode != .eliminated, held.isDisjoint(with: [.emote, .floor]) { p.activeSlot = min(input.slot, UInt8(PlayerState.slotCount)) }
      p.emote = 0
      relax(&p, dt)
      return out
    }

    emote(&p, input, pressed, &out)
    let wanted = min(input.slot, UInt8(PlayerState.slotCount))
    if wanted != p.activeSlot, held.isDisjoint(with: [.emote, .floor]) {
      cancel(&p, &out)
      p.weapon.strike = 0
      p.activeSlot = wanted
      equip(&p, &out)
    }

    advance(&p, held, &out, dt)
    swing(&p, input, seed, &out, dt)
    let item = p.activeItem
    if pressed.contains(.melee), p.weapon.strike == 0, p.weapon.cooldown <= 0 || p.weapon.strikeKind == .none, p.action != .melee {
      // The stick if there is one in the bag, otherwise fists.
      startSwing(&p, p.slots.contains { $0.kind == .hockeyStick } ? .hockeyStick : .none, &out)
    } else if item.kind.isWeapon, item.kind != .hockeyStick {
      shoot(&p, item, held, pressed, input, seed, &out)
    } else if item.kind.isThrowable {
      toss(&p, item, held, pressed, input, seed, &out)
    } else if item.kind.isHealing {
      if pressed.contains(.fire), p.action == .ready, canUse(item.kind, p) {
        begin(&p, .using, Arsenal.healing(item.kind).duration)
        out.events.insert(.useStarted)
        out.kind = item.kind
      }
    } else if held.contains(.fire), p.weapon.cooldown <= 0, p.action == .ready {
      startSwing(&p, item.kind == .hockeyStick ? .hockeyStick : .none, &out)
    }
    relax(&p, dt)
    return out
  }

  /// Whether a healing item would do anything now.
  public static func canUse(_ k: ItemKind, _ p: PlayerState) -> Bool {
    let h = Arsenal.healing(k)
    return (h.health > 0 && p.health < 100) || (h.armor > 0 && p.armor < Arsenal.armorCapacity(p.armorKind)) || (h.boost > 0 && p.motor.boost < 1)
  }

  /// Puts whatever the active slot holds into the hands. The simulation calls it after picking something up into it.
  static func equip(_ p: inout PlayerState, _ out: inout WeaponOutput) {
    let k = p.activeItem.kind
    begin(&p, .equipping, k.isWeapon || k == .none ? Arsenal.weapon(k).equip : 0.25)
    p.weapon.burst = 0
    p.weapon.bloom = 0
    p.weapon.cooldown = 0
    out.events.insert(.equipped)
    out.kind = k
  }

  /// Stops reloading, eating or throwing without its effect.
  static func cancel(_ p: inout PlayerState, _ out: inout WeaponOutput) {
    if p.action == .using { out.events.insert(.useCancelled); out.kind = p.activeItem.kind }
    if p.action != .melee || p.weapon.strike == 0 { finish(&p) }
  }

  private static func begin(_ p: inout PlayerState, _ a: WeaponAction, _ duration: Float) {
    p.action = a
    p.actionDuration = duration
    p.actionRemaining = duration
  }

  private static func finish(_ p: inout PlayerState) {
    p.action = .ready
    p.actionRemaining = 0
    p.actionDuration = 0
  }

  // MARK: Timed actions

  private static func advance(_ p: inout PlayerState, _ held: Buttons, _ out: inout WeaponOutput, _ dt: Float) {
    guard p.action != .ready else { return }
    p.actionRemaining = max(0, p.actionRemaining - dt)
    guard p.actionRemaining == 0 else { return }
    let i = Int(p.activeSlot)
    switch p.action {
    case .reloading:
      guard p.activeItem.kind.isWeapon else { finish(&p); break }
      let w = Arsenal.weapon(p.slots[i].kind, p.slots[i].rarity), a = Int(w.ammo.rawValue) - 50
      let n = min(w.singleLoad ? 1 : w.magazine - p.slots[i].loaded, p.reserve[a])
      p.slots[i].loaded += n
      p.reserve[a] -= n
      if w.singleLoad {
        out.events.insert(.reloadStep)
        out.kind = w.kind
        if p.slots[i].loaded < w.magazine, p.reserve[a] > 0 { begin(&p, .reloading, w.reload); break }
      }
      finish(&p)
    case .using:
      let k = p.activeItem.kind
      if k.isHealing {
        let h = Arsenal.healing(k)
        p.health = min(100, p.health + h.health)
        if h.armor > 0 { p.armor = min(Arsenal.armorCapacity(p.armorKind), p.armor + h.armor) }
        if h.boost > 0 { p.motor.boost = h.boost }
        take(&p, i)
        out.events.insert(.used)
        out.kind = k
      }
      finish(&p)
    case .throwing: break
    default: finish(&p)
    }
  }

  private static func take(_ p: inout PlayerState, _ i: Int) {
    p.slots[i].count -= 1
    if p.slots[i].count <= 0 { p.slots[i] = .empty }
  }

  // MARK: Shooting

  private static func shoot(_ p: inout PlayerState, _ item: ItemStack, _ held: Buttons, _ pressed: Buttons, _ input: PlayerInput, _ seed: UInt64, _ out: inout WeaponOutput) {
    let w = Arsenal.weapon(item.kind, item.rarity), i = Int(p.activeSlot), a = Int(w.ammo.rawValue) - 50
    let trigger = w.trigger == .automatic ? held.contains(.fire) || p.weapon.triggerBuffer > 0 : p.weapon.triggerBuffer > 0
    if !held.contains(.fire), p.weapon.sinceShot > w.interval * 1.5 { p.weapon.burst = 0 }

    // A round is always ready to interrupt loading one by one.
    if p.action == .reloading, w.singleLoad, item.loaded > 0, trigger { finish(&p) }
    guard p.action == .ready || p.action == .firing else { return }

    if trigger, p.weapon.cooldown <= 0, item.loaded > 0 {
      p.slots[i].loaded -= 1
      // Carries the fraction of a tick over, so that the rate of fire is exact on average.
      p.weapon.cooldown += w.interval
      p.weapon.triggerBuffer = 0
      out.shot = FiredShot(player: p.id, kind: w.kind, rarity: item.rarity, spread: p.spread, pellets: w.pellets, seed: shotSeed(seed, p.id, input.tick), recoil: p.recoil)
      begin(&p, .firing, min(w.interval, 0.25))

      if p.weapon.burst == 0 { p.weapon.burstAim = SIMD2(p.yaw, p.pitch) + p.recoil }
      let n = Int(p.weapon.burst), index = n < w.recoil.count ? n : w.recoilLoop + (n - w.recoilLoop) % max(w.recoil.count - w.recoilLoop, 1)
      if index < w.recoil.count { p.recoil += w.recoil[index] * ((p.aiming ? 0.85 : 1) * lerp(1, 0.8, p.crouch)) }
      p.weapon.burst = UInt16(min(n + 1, 60_000))
      p.weapon.bloom = min(w.bloomLimit, p.weapon.bloom + w.bloom)
      p.weapon.sinceShot = 0
      p.emote = 0
      return
    }
    let empty = item.loaded == 0
    if empty, trigger, p.reserve[a] == 0, pressed.contains(.fire) { out.events.insert(.dryFire); out.kind = w.kind }
    if p.weapon.cooldown <= 0, item.loaded < w.magazine, p.reserve[a] > 0, pressed.contains(.reload) || (empty && (trigger || p.weapon.sinceShot > 0.35)) {
      begin(&p, .reloading, w.reload)
      p.weapon.burst = 0
      p.weapon.triggerBuffer = 0
      out.events.insert(.reload)
      out.kind = w.kind
    }
  }

  private static func shotSeed(_ match: UInt64, _ id: PlayerID, _ tick: UInt32) -> UInt64 {
    var g = SeededRandom(seed: match ^ UInt64(id.rawValue) << 40 ^ UInt64(tick) &* 0xD6E8_FEB8_6659_FD93)
    return g.next()
  }

  /// Spread and recoil settle by themselves.
  private static func relax(_ p: inout PlayerState, _ dt: Float) {
    let item = p.activeItem
    var target: Float = 0
    if item.kind.isWeapon, item.kind != .hockeyStick {
      let w = Arsenal.weapon(item.kind, item.rarity)
      let speed = simd_length(SIMD2(p.velocity.x, p.velocity.z)) / PlayerMotor.runSpeed
      target = p.aiming ? w.aimed : w.hip
      target *= 1 + min(speed, 1.4) * (p.aiming ? 0.5 : 0.35)
      target *= lerp(1, 0.75, p.crouch)
      if p.mode != .grounded { target = target * 1.6 + radians(1.2) }
      if p.weapon.sinceShot > min(w.interval, 0.15) { p.weapon.bloom = max(0, p.weapon.bloom - w.settle * dt) }
      // Firing from the hip gets wild, aimed bursts stay together.
      target += p.weapon.bloom * (p.aiming ? 0.35 : 1)
    }
    p.spread += (target - p.spread) * damp(target > p.spread ? 30 : 16, dt)
    settleRecoil(&p, dt)
  }

  private static func settleRecoil(_ p: inout PlayerState, _ dt: Float) {
    let view = SIMD2(p.yaw, p.pitch), turned = SIMD2(wrapAngle(view.x - p.weapon.view.x), view.y - p.weapon.view.y)
    p.weapon.view = view
    guard p.recoil != .zero else { return }
    if p.weapon.sinceShot < 0.22 {
      // A burst climbs.
      p.recoil *= 1 - damp(0.6, dt)
    } else if p.weapon.sinceShot < 0.7 {
      // Back to where the burst began. The share that the player has pulled against by then stays, or the aim would sink.
      let back = SIMD2(wrapAngle(p.weapon.burstAim.x - view.x), p.weapon.burstAim.y - view.y)
      let keep = simd_clamp(back, simd_min(p.recoil, .zero), simd_max(p.recoil, .zero))
      p.recoil = keep + (p.recoil - keep) * (1 - damp(10, dt))
    }
    // What stayed goes away while the view turns, where nobody notices.
    if p.weapon.sinceShot > 0.22 { p.recoil *= max(0, 1 - 4 * simd_length(turned)) }
    if simd_length_squared(p.recoil) < 1e-8 { p.recoil = .zero }
  }

  // MARK: Melee, throwing, emotes

  private static func startSwing(_ p: inout PlayerState, _ k: ItemKind, _ out: inout WeaponOutput) {
    let w = Arsenal.weapon(k)
    if p.action == .using { cancel(&p, &out) }
    begin(&p, .melee, w.interval)
    p.weapon.cooldown = w.interval
    p.weapon.strike = w.windup
    p.weapon.strikeKind = k
    p.weapon.triggerBuffer = 0
    p.emote = 0
    out.events.insert(.swing)
    out.kind = k
  }

  private static func swing(_ p: inout PlayerState, _ input: PlayerInput, _ seed: UInt64, _ out: inout WeaponOutput, _ dt: Float) {
    guard p.weapon.strike > 0 else { return }
    p.weapon.strike = max(0, p.weapon.strike - dt)
    guard p.weapon.strike == 0 else { return }
    let k = p.weapon.strikeKind, rarity = p.slots.first { $0.kind == k }?.rarity ?? .sophomore
    out.shot = FiredShot(player: p.id, kind: k, rarity: k == .none ? .sophomore : rarity, seed: shotSeed(seed, p.id, input.tick), recoil: p.recoil)
  }

  private static func toss(_ p: inout PlayerState, _ item: ItemStack, _ held: Buttons, _ pressed: Buttons, _ input: PlayerInput, _ seed: UInt64, _ out: inout WeaponOutput) {
    if p.action == .ready, p.weapon.cooldown <= 0, pressed.contains(.fire) || p.weapon.triggerBuffer > 0 {
      begin(&p, .throwing, throwWindup)
      p.weapon.triggerBuffer = 0
      p.emote = 0
    }
    guard p.action == .throwing else { return }
    if pressed.contains(.reload) { finish(&p); return }
    // Held back for as long as the button is down, which leaves time to aim the arc.
    if p.actionRemaining == 0, !held.contains(.fire) {
      out.shot = FiredShot(player: p.id, kind: item.kind, rarity: item.rarity, seed: shotSeed(seed, p.id, input.tick), recoil: p.recoil)
      take(&p, Int(p.activeSlot))
      p.weapon.cooldown = 0.45
      finish(&p)
    }
  }

  private static func emote(_ p: inout PlayerState, _ input: PlayerInput, _ pressed: Buttons, _ out: inout WeaponOutput) {
    let still = simd_length_squared(input.move) < 0.01 && p.mode == .grounded
    if pressed.contains(.emote), still, p.action == .ready {
      p.emote = 1 + input.slot % 3
      out.events.insert(.emote)
    } else if p.emote != 0, !still || p.action != .ready || !input.buttons.isDisjoint(with: [.fire, .aim, .jump, .crouch, .melee]) { p.emote = 0 }
  }
}
