import HFCore
import simd

/// What a character is doing right now. Copy it from the game state every frame. Only `position` has to be smooth:
/// everything else may jump, and the animator turns the jump into a movement.
public struct CharacterInput: Sendable {
  /// Raw values as in HFSim.MoveMode.
  public enum Mode: UInt8, Sendable { case aboard = 0, skydiving, gliding, grounded, airborne, eliminated }
  /// Raw values as in HFSim.WeaponAction.
  public enum Action: UInt8, Sendable { case ready = 0, firing, reloading, equipping, using, throwing, melee }
  /// The first four have the raw values of PlayerState.emote. `victory` is for the winner, `menu` for the character screen.
  public enum Emote: UInt8, Sendable { case none = 0, wave, dance, howl, victory, menu }

  /// Where the feet are drawn.
  public var position = SIMD3<Float>(0, 0, 0)
  public var velocity = SIMD3<Float>(0, 0, 0)
  /// Where the player aims, recoil included.
  public var yaw: Float = 0
  public var pitch: Float = 0
  public var mode = Mode.grounded
  /// 0 standing, 1 fully crouched.
  public var crouch: Float = 0
  public var sprinting = false
  public var aiming = false
  public var groundNormal = SIMD3<Float>(0, 1, 0)
  /// Downward speed of the last touchdown.
  public var landingSpeed: Float = 0

  /// From AnimationLibrary.item(_:). nil for fists.
  public var item: HeldItem?
  public var action = Action.ready
  /// Seconds left and in total.
  public var actionRemaining: Float = 0
  public var actionDuration: Float = 0
  /// Seconds until a swing connects, 0 when none is under way.
  public var strike: Float = 0
  public var emote = Emote.none

  /// 0...1 while climbing onto a ledge, otherwise nil, and where the feet will stand.
  public var climb: Float?
  public var climbTarget = SIMD3<Float>(0, 0, 0)
  /// Something in the world to look at instead of along the aim.
  public var lookAt: SIMD3<Float>?

  public init() {}
}

/// Where everything ended up. Valid after Animator.update.
public struct CharacterPose: Sendable {
  public enum Side: Sendable { case left, right }
  /// World transform of the model of the held item. nil when there is none, or when it should not be drawn
  /// (a snack during an emote, something that has just been thrown).
  public var item: simd_float4x4?
  /// World transform of the glider's model while gliding.
  public var glider: simd_float4x4?
  /// Where shots leave the held weapon.
  public var muzzle = SIMD3<Float>(0, 0, 0)
  /// Between the eyes.
  public var eyes = SIMD3<Float>(0, 0, 0)
  /// Foot that touched the ground during this update, for prints and puffs of snow, and where.
  public var step: Side?
  public var stepPosition = SIMD3<Float>(0, 0, 0)
  /// Above 0 during the one update in which somebody on skates starts a hockey stop: how hard it is, up to 1. For the spray of snow at
  /// `stepPosition` and the scraping sound.
  public var stop: Float = 0
  /// Falls to 0 while somebody who was knocked out is swept away. Copied into CharacterInstance.
  public var visibility: Float = 1
  public var bounds = AABB(min: SIMD3(repeating: 0), max: SIMD3(repeating: 0))
  public init() {}
}
