import Foundation
import HFCore
import HFSim
import HFUI

/// Turns raw keyboard and mouse state into PlayerInput. Runs every frame; the simulation consumes it at 60 Hz.
struct InputMapper {
  private(set) var yaw: Float = 0
  private(set) var pitch: Float = 0
  private var slot: UInt8 = 0
  private var crouchOn = false
  private var aimOn = false
  private var rightWasDown = false
  /// An emote that was picked and goes out with the next tick. Holding the emote key and pressing 1 to 3 picks one, a tap waves.
  private var emoteChoice: UInt8?
  private var emotePicked = false
  private var scroll: Float = 0
  /// Buttons tapped since the last tick, so that a press shorter than a tick is not lost.
  private var latched: Buttons = []
  private var held: Buttons = []
  private var move = SIMD2<Float>(0, 0)

  /// The floor marked in the list that opens when interact is held in a lift. Letting go picks it.
  private(set) var markedFloor: Int?
  private var liftHeld: Float = 0
  private var floorChoice: UInt8?
  /// The keys 1 to 9 and 0, whatever they are bound to.
  private static let digits: [UInt16] = [18, 19, 20, 21, 23, 22, 26, 28, 25, 29]

  private(set) var showMap = false
  private(set) var showScoreboard = false
  /// The emote key is held, so the number keys pick an emote.
  private(set) var showEmotes = false
  private(set) var shoulder: Float = 1

  /// Counts per radian were chosen so that sensitivity 1 turns 360 degrees in roughly 20 cm on a typical mouse.
  private static let radiansPerCount: Float = 0.0021

  mutating func face(yaw: Float, pitch: Float) { self.yaw = yaw; self.pitch = pitch }
  mutating func reset() { let y = yaw, p = pitch; self = InputMapper(); yaw = y; pitch = p }

  /// zoom is the current field of view divided by the normal one.
  /// lift names the stops of the lift that the player stands in and says at which one it is.
  mutating func update(_ s: InputState.Snapshot, settings: GameSettings, aiming: Bool, zoom: Float, lift: (stops: [String], current: Int)? = nil, dt: Float = 0) {
    let b = settings.bindings
    func down(_ a: GameAction) -> Bool { b[a].map { s.keys.contains($0) || s.pressed.contains($0) } ?? false }
    func hit(_ a: GameAction) -> Bool { b[a].map { s.pressed.contains($0) } ?? false }

    let k = Self.radiansPerCount * settings.mouseSensitivity * (aiming ? settings.aimSensitivity * zoom : 1)
    yaw = wrapAngle(yaw + s.mouseDelta.x * k)
    pitch = min(max(pitch - s.mouseDelta.y * k * (settings.invertY ? -1 : 1), -radians(85)), radians(85))

    move = SIMD2((down(.right) ? 1 : 0) - (down(.left) ? 1 : 0), (down(.forward) ? 1 : 0) - (down(.back) ? 1 : 0))
    let l = (move * move).sum()
    if l > 1 { move /= l.squareRoot() }

    if settings.toggleCrouch { if hit(.crouch) { crouchOn.toggle() }; if hit(.jump) || down(.sprint) { crouchOn = false } } else { crouchOn = down(.crouch) }
    if settings.toggleAim { if s.right, !rightWasDown { aimOn.toggle() } } else { aimOn = s.right }
    rightWasDown = s.right

    if hit(.swapShoulder) { shoulder = -shoulder }
    held = []
    if down(.jump) { held.insert(.jump) }
    if crouchOn { held.insert(.crouch) }
    if down(.sprint) { held.insert(.sprint) }
    if s.left { held.insert(.fire) }
    if aimOn { held.insert(.aim) }
    if down(.reload) { held.insert(.reload) }
    if down(.interact) { held.insert(.interact) }
    if down(.drop) { held.insert(.drop) }
    if down(.melee) { held.insert(.melee) }
    latched.formUnion(held)

    let choosing = lift != nil && b[.interact].map { s.keys.contains($0) } ?? false
    if choosing, let l = lift {
      liftHeld += dt
      if liftHeld > 0.25, markedFloor == nil, floorChoice == nil { markedFloor = l.current }
      if let m = markedFloor, s.scroll != 0 { scroll += s.scroll; if abs(scroll) >= 1 { markedFloor = min(max(m + (scroll > 0 ? 1 : -1), 0), l.stops.count - 1); scroll = 0 } }
      for (i, k) in Self.digits.enumerated() where s.pressed.contains(k) {
        let named = l.stops.firstIndex(of: "\((i + 1) % 10)")
        if let n = named ?? (i < l.stops.count ? i : nil) { (floorChoice, markedFloor, liftHeld) = (UInt8(n), nil, -.infinity) }
      }
    } else {
      if let m = markedFloor, let l = lift, m != l.current { floorChoice = UInt8(m) }
      (markedFloor, liftHeld) = (nil, 0)
    }

    let emoting = down(.emote)
    if emoting, !showEmotes { emotePicked = false }
    if showEmotes, !emoting, !emotePicked { emoteChoice = 0 }
    showEmotes = emoting
    for (i, a) in [GameAction.slot1, .slot2, .slot3, .slot4, .slot5].enumerated() where hit(a) && !choosing {
      if !emoting { slot = UInt8(i) } else if i < 3 { (emoteChoice, emotePicked) = (UInt8(i), true) }
    }
    if !choosing { scroll += s.scroll }
    while !choosing, abs(scroll) >= 1 {
      let n = PlayerState.slotCount
      slot = UInt8((Int(slot) + (scroll > 0 ? n - 1 : 1)) % n)
      scroll -= scroll > 0 ? 1 : -1
    }
    if hit(.map) { showMap.toggle() }
    showScoreboard = down(.scoreboard)
  }

  /// Input for one tick. Call once per tick.
  mutating func take(tick: UInt32) -> PlayerInput {
    var i = PlayerInput()
    i.tick = tick
    i.move = move
    i.yaw = yaw
    i.pitch = pitch
    i.buttons = latched
    if shoulder < 0 { i.buttons.insert(.leftShoulder) }
    i.slot = slot
    if let e = emoteChoice { i.buttons.insert(.emote); i.slot = e; emoteChoice = nil }
    // While interact still counts as held, so that letting go is not taken for a tap.
    if let n = floorChoice { i.buttons.formUnion([.floor, .interact]); i.slot = n; floorChoice = nil }
    latched = held
    return i
  }
}
