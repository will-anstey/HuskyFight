import Foundation
import HFCore
import HFWorld
import simd

// The simulation's data model, shared by gameplay, bots, networking, HUD and audio.
// Fields may be added. Renaming or removing one breaks other modules, so avoid it.

public let tickRate = 60
public let tickDuration: Float = 1 / 60

public struct PlayerID: RawRepresentable, Hashable, Codable, Sendable {
  public var rawValue: UInt16
  public init(rawValue: UInt16) { self.rawValue = rawValue }
  public static let none = PlayerID(rawValue: .max)
}

/// The model of an item is Assets/props/<case name>.hfa
public enum ItemKind: UInt8, Codable, Sendable, CaseIterable {
  case none = 0
  case hockeyStick = 1, frostbite, flurry, blizzard, snowblower, slapshot, icicle, teeCannon
  case slushBomb = 20, steamCan, squeakyToy
  case icedCoffee = 30, pizzaSlice, carePackage, handWarmers
  case hoodie = 40, parka, goaliePads
  case pellets = 50, slush, pucks, icicles, shirts

  public var isWeapon: Bool { (1...8).contains(rawValue) }
  public var isThrowable: Bool { (20...22).contains(rawValue) }
  public var isHealing: Bool { (30...33).contains(rawValue) }
  public var isArmor: Bool { (40...42).contains(rawValue) }
  public var isAmmo: Bool { (50...54).contains(rawValue) }
}

/// Class year stands in for rarity.
public enum Rarity: UInt8, Codable, Sendable, CaseIterable, Comparable {
  case freshman = 0, sophomore, junior, senior, legend
  public static func < (a: Rarity, b: Rarity) -> Bool { a.rawValue < b.rawValue }
}

public struct ItemStack: Codable, Sendable, Equatable {
  public var kind: ItemKind
  public var rarity: Rarity
  public var count: Int
  /// Rounds in the magazine, for weapons.
  public var loaded: Int
  public init(_ kind: ItemKind, rarity: Rarity = .freshman, count: Int = 1, loaded: Int = 0) {
    self.kind = kind; self.rarity = rarity; self.count = count; self.loaded = loaded
  }
  public static let empty = ItemStack(.none, count: 0)
  public var isEmpty: Bool { kind == .none }
}

public struct Buttons: OptionSet, Codable, Sendable, Hashable {
  public var rawValue: UInt32
  public init(rawValue: UInt32) { self.rawValue = rawValue }
  public static let jump = Buttons(rawValue: 1 << 0)
  public static let crouch = Buttons(rawValue: 1 << 1)
  public static let sprint = Buttons(rawValue: 1 << 2)
  public static let fire = Buttons(rawValue: 1 << 3)
  public static let aim = Buttons(rawValue: 1 << 4)
  public static let reload = Buttons(rawValue: 1 << 5)
  public static let interact = Buttons(rawValue: 1 << 6)
  public static let drop = Buttons(rawValue: 1 << 7)
  public static let melee = Buttons(rawValue: 1 << 8)
  /// While it is held, `slot` picks the emote (0 wave, 1 dance, 2 howl) instead of an inventory slot.
  public static let emote = Buttons(rawValue: 1 << 9)
  /// Set while the camera looks over the left shoulder. Aiming starts from the camera, so the host has to know.
  public static let leftShoulder = Buttons(rawValue: 1 << 10)
  /// Set on the ticks on which a number key picks a floor in a lift, while interact is held. `slot` is then an index into
  /// ElevatorDef.stops, counted from the bottom, instead of an inventory slot.
  public static let floor = Buttons(rawValue: 1 << 11)
}

/// One tick of intent from a person, a bot or the network. Held state, not edges.
public struct PlayerInput: Codable, Sendable, Equatable {
  public var tick: UInt32 = 0
  /// x is strafe right, y is forward, each -1 to 1.
  public var move = SIMD2<Float>(0, 0)
  public var yaw: Float = 0
  public var pitch: Float = 0
  public var buttons: Buttons = []
  /// Wanted inventory slot, 0 to 4. Anything higher puts everything away and fights with fists.
  public var slot: UInt8 = 0
  /// How many ticks in the past the sender saw the other players. 0 for bots and for the host's own player.
  /// Shots are tested against the poses of that moment.
  public var viewDelay: Float = 0
  public init() {}
}

public enum MoveMode: UInt8, Codable, Sendable { case aboard = 0, skydiving, gliding, grounded, airborne, eliminated }

public enum WeaponAction: UInt8, Codable, Sendable { case ready = 0, firing, reloading, equipping, using, throwing, melee }

/// What PlayerMotor did on one tick. The host turns these into GameEvents, a client can play them at once.
public struct MotorEvents: OptionSet, Codable, Sendable, Hashable {
  public var rawValue: UInt16
  public init(rawValue: UInt16) { self.rawValue = rawValue }
  public static let jumped = MotorEvents(rawValue: 1 << 0)
  public static let landed = MotorEvents(rawValue: 1 << 1)
  public static let footstep = MotorEvents(rawValue: 1 << 2)
  public static let mantled = MotorEvents(rawValue: 1 << 3)
  public static let gliderOpened = MotorEvents(rawValue: 1 << 4)
  public static let gliderClosed = MotorEvents(rawValue: 1 << 5)
  public static let leftAirship = MotorEvents(rawValue: 1 << 6)
}

/// What movement and the camera have to remember between ticks. PlayerMotor owns it.
public struct MotorState: Codable, Sendable, Equatable {
  /// Buttons of the previous tick, to find presses.
  public var held: Buttons = []
  public var events: MotorEvents = []
  /// Seconds since the feet last touched the ground.
  public var airTime: Float = 0
  /// Seconds for which an early press of jump is still remembered.
  public var jumpBuffer: Float = 0
  /// In the air because of a jump, so there is no coyote time.
  public var jumping = false
  public var groundNormal = SIMD3<Float>(0, 1, 0)
  /// Height of the last ground that was stood on, or the highest point since then.
  public var groundHeight: Float = 0
  public var peakHeight: Float = 0
  /// Drawn height minus real height. Hides the jump of a kerb or step and fades to 0. See PlayerState.visualPosition.
  public var stepOffset: Float = 0
  /// Metres walked since the last footstep.
  public var stride: Float = 0
  /// Seconds of slow recovery left after a hard landing, and the downward speed of the last touchdown.
  public var landing: Float = 0
  public var landingSpeed: Float = 0
  /// Seconds left of climbing onto a ledge, 0 when not climbing.
  public var mantle: Float = 0
  public var mantleDuration: Float = 0
  public var mantleFrom = SIMD3<Float>(0, 0, 0)
  public var mantleTo = SIMD3<Float>(0, 0, 0)
  /// Seconds left of coffee, of slush in the shoes, and of tumbling after a blast (weak control, no braking).
  public var boost: Float = 0
  public var slow: Float = 0
  public var tumble: Float = 0
  /// Camera: how much of the shoulder offset fits (-1 left to 1 right), and metres behind the shoulder.
  public var shoulder: Float = 1
  public var boom: Float = 2.6
  public init() {}
}

/// What handling an item has to remember between ticks. WeaponMotor owns it.
public struct WeaponState: Codable, Sendable, Equatable {
  /// Buttons of the previous tick, to find presses.
  public var held: Buttons = []
  /// Seconds until the next shot.
  public var cooldown: Float = 0
  /// Rounds since the trigger was pulled, the index into the recoil pattern.
  public var burst: UInt16 = 0
  public var sinceShot: Float = 10
  /// Seconds for which an early press of fire is still remembered.
  public var triggerBuffer: Float = 0
  /// Seconds until a swing connects, 0 when none is under way, and what it swings.
  public var strike: Float = 0
  public var strikeKind: ItemKind = .none
  /// Bloom from firing alone. PlayerState.spread is the total.
  public var bloom: Float = 0
  /// Yaw and pitch of the previous tick, and the aim with which the burst began. When recoil settles, it leaves out
  /// what the player has already pulled against, so the crosshair does not sink below its target.
  public var view = SIMD2<Float>(0, 0)
  public var burstAim = SIMD2<Float>(0, 0)
  public init() {}
}

/// What knocked somebody out.
public enum EliminationCause: UInt8, Codable, Sendable { case none = 0, player, storm, fall, left, train }

public struct PlayerState: Codable, Sendable, Identifiable, Equatable {
  public static let slotCount = 5

  public var id: PlayerID
  public var name: String
  public var skin: String
  public var isBot: Bool
  public var connected = true

  /// Feet position.
  public var position = SIMD3<Float>(0, 0, 0)
  public var velocity = SIMD3<Float>(0, 0, 0)
  public var yaw: Float = 0
  public var pitch: Float = 0
  public var mode: MoveMode = .aboard
  /// 0 standing, 1 fully crouched.
  public var crouch: Float = 0
  public var sprinting = false
  public var aiming = false
  public var ground: SurfaceTag = .concrete
  /// Has a firm grip on ice. Follows from the skin, so it does not have to be sent.
  public var skates = false
  /// Skins with SkinDef.style "skates", from Assets/characters/roster.json.
  public static let skaters: Set<String> = {
    guard let d = try? Data(contentsOf: AssetLocator.asset("characters/roster.json")), let all = try? JSONDecoder().decode([SkinDef].self, from: d) else { return [] }
    return Set(all.filter { $0.style == "skates" }.map(\.id))
  }()

  public var health: Float = 100
  public var armor: Float = 0
  public var armorKind: ItemKind = .none

  public var slots = [ItemStack](repeating: .empty, count: PlayerState.slotCount)
  public var activeSlot: UInt8 = 0
  /// Reserve rounds, indexed by ItemKind.rawValue - 50.
  public var reserve = [Int](repeating: 0, count: 5)

  public var action: WeaponAction = .ready
  /// Seconds left and total for the current action.
  public var actionRemaining: Float = 0
  public var actionDuration: Float = 0
  /// Half angle of the cone that the next shot falls in, in radians: stance, movement and bloom. Drives the crosshair.
  public var spread: Float = 0
  /// Added to yaw (x) and pitch (y) by firing, in radians. It moves the view and the aim alike, and settles by itself.
  public var recoil = SIMD2<Float>(0, 0)
  /// 0 none, 1 wave, 2 dance, 3 howl.
  public var emote: UInt8 = 0

  public var motor = MotorState()
  public var weapon = WeaponState()

  public var eliminations = 0
  public var damageDealt: Float = 0
  public var placement = 0
  public var eliminatedBy: PlayerID = .none
  public var cause: EliminationCause = .none
  /// Whom an eliminated player watches by default: whoever knocked them out, then whoever knocked that one out.
  public var spectating: PlayerID = .none
  /// Who hurt this player last and how many seconds ago. Falls and the storm are credited to a recent attacker.
  public var lastAttacker: PlayerID = .none
  public var lastAttackAge: Float = 0
  public var inStorm = false
  /// Seconds until the storm bites again.
  public var stormClock: Float = 1
  /// Seconds until a train may sound its horn at this player again. Host only.
  public var hornPause: Float = 0
  /// Interact went down in a lift, and no floor has been picked since. Host only.
  public var liftTap = false
  /// Last input tick applied by the host, for client reconciliation.
  public var lastInputTick: UInt32 = 0

  public init(id: PlayerID, name: String, skin: String, isBot: Bool) {
    (self.id, self.name, self.skin, self.isBot) = (id, name, skin, isBot)
    skates = Self.skaters.contains(skin)
  }

  public var isAlive: Bool { mode != .eliminated }
  /// Empty when the player fights with fists.
  public var activeItem: ItemStack { Int(activeSlot) < slots.count ? slots[Int(activeSlot)] : .empty }
  /// Where to draw the feet. Differs from `position` for a moment after a step up or down.
  public var visualPosition: SIMD3<Float> { SIMD3(position.x, position.y + motor.stepOffset, position.z) }
  /// Aim including recoil.
  public var aimYaw: Float { yaw + recoil.x }
  public var aimPitch: Float { min(max(pitch + recoil.y, -radians(88)), radians(88)) }
  public var isMantling: Bool { motor.mantle > 0 }
  public var eyeHeight: Float { lerp(1.62, 1.05, crouch) }
  public var height: Float { lerp(1.80, 1.25, crouch) }
  public static let radius: Float = 0.32
}

public struct WorldItem: Codable, Sendable, Identifiable, Equatable {
  public var id: UInt32
  public var stack: ItemStack
  public var position: SIMD3<Float>
  public var velocity = SIMD3<Float>(0, 0, 0)
  public var yaw: Float = 0
  public init(id: UInt32, stack: ItemStack, position: SIMD3<Float>) { self.id = id; self.stack = stack; self.position = position }
}

public struct ContainerState: Codable, Sendable, Identifiable, Equatable {
  public var id: UInt32
  /// 1 bin, 2 locker, 3 vending, 5 bed, as in LootSpotKind, and 4 supply crate.
  public var kind: UInt8
  public var position: SIMD3<Float>
  public var yaw: Float
  public var opened = false
  /// Downward speed while a supply crate hangs from its parachute, 0 once it stands.
  public var fallSpeed: Float = 0
  public static let supplyCrate: UInt8 = 4
  /// The bed itself belongs to the building, this is only what lies under it.
  public static let bed = LootSpotKind.bed.rawValue
  public init(id: UInt32, kind: UInt8, position: SIMD3<Float>, yaw: Float) { self.id = id; self.kind = kind; self.position = position; self.yaw = yaw }
}

public struct Projectile: Codable, Sendable, Identifiable, Equatable {
  public var id: UInt32
  /// The weapon or throwable that launched it.
  public var kind: ItemKind
  public var owner: PlayerID
  public var position: SIMD3<Float>
  public var velocity: SIMD3<Float>
  /// Seconds since it was launched, or since it came to rest.
  public var age: Float = 0
  public var rarity: Rarity = .freshman
  public var bounces: UInt8 = 0
  /// Lies still. A steam can hisses and a squeaky toy squeaks from here on.
  public var resting = false
  /// Seconds until it bursts or disappears.
  public var fuse: Float = 0
  /// Already pierced or bounced off, so not hit twice.
  public var lastHit: PlayerID = .none
  /// Ticks by which targets are still rewound for the thrower's latency. Shrinks to 0 in flight.
  public var rewind: Float = 0
  /// Radius of the cloud that blocks sight, for a steam can that has gone off. It grows and fades.
  public var steamRadius: Float { kind == .steamCan && resting ? Self.steamRadius * saturate(age * 1.4) * saturate(fuse * 0.7) : 0 }
  public static let steamRadius: Float = 4.5
  public init(id: UInt32, kind: ItemKind, owner: PlayerID, position: SIMD3<Float>, velocity: SIMD3<Float>) {
    self.id = id; self.kind = kind; self.owner = owner; self.position = position; self.velocity = velocity
  }
}

public struct DoorState: Codable, Sendable, Identifiable, Equatable {
  /// Index into CampusWorld.doors.
  public var id: UInt32
  /// -1 fully open outwards, 0 closed, 1 fully open inwards.
  public var angle: Float = 0
  public var target: Float = 0
  /// Seconds until an open door closes by itself.
  public var closeIn: Float = 0
  /// Its glass is gone. The way through a glass door is free then, see CollisionWorld.breakDoor.
  public var broken = false
  public init(id: UInt32) { self.id = id }
}

/// The Nor'easter that closes in on campus.
public struct StormState: Codable, Sendable, Equatable {
  /// 0 before the first circle is announced, then 1 to 7.
  public var stage = 0
  public var center = SIMD2<Float>(0, 0)
  public var radius: Float = 700
  public var nextCenter = SIMD2<Float>(0, 0)
  public var nextRadius: Float = 700
  public var closing = false
  /// Seconds until closing starts, or until it ends.
  public var timer: Float = 0
  /// Full length of what `timer` counts down.
  public var duration: Float = 0
  /// Where the edge was when it started closing.
  public var fromCenter = SIMD2<Float>(0, 0)
  public var fromRadius: Float = 700
  public var damagePerSecond: Float = 1
  public init() {}
}

public struct AirshipState: Codable, Sendable, Equatable {
  public var active = false
  public var start = SIMD3<Float>(0, 0, 0)
  public var end = SIMD3<Float>(0, 0, 0)
  /// 0 to 1 along the route.
  public var progress: Float = 0
  public init() {}
  public var position: SIMD3<Float> { start + (end - start) * progress }
}

public enum MatchPhase: UInt8, Codable, Sendable { case lobby = 0, countdown, airship, playing, finished }

public struct MatchState: Codable, Sendable, Equatable {
  /// Grows by exactly 1 per step.
  public var tick: UInt32 = 0
  public var phase: MatchPhase = .lobby
  /// Seconds since the phase began.
  public var phaseTime: Float = 0
  /// Length of a phase that ends by itself (countdown, airship), otherwise 0.
  public var phaseDuration: Float = 0
  public var seed: UInt64 = 0
  public var players: [PlayerState] = []
  public var items: [WorldItem] = []
  public var containers: [ContainerState] = []
  public var projectiles: [Projectile] = []
  public var doors: [DoorState] = []
  /// In the order of CampusWorld.elevators. Heights and doors follow from it, see ElevatorState.
  public var elevators: [ElevatorState] = []
  /// Numbers of the panes of glass that are gone, in the order in which they broke. It only ever gets longer.
  public var brokenPanes: [UInt32] = []
  public var storm = StormState()
  public var airship = AirshipState()
  public var winner: PlayerID = .none
  /// Items, containers and projectiles share this counter, and an id is never used twice in a match.
  public var nextID: UInt32 = 1
  /// Generator state for loot, crates and the storm. Shots do not use it, see FiredShot.
  public var random: UInt64 = 0
  /// Seconds until the next supply crate.
  public var supplyTimer: Float = 0
  public init() {}
  public var aliveCount: Int { players.reduce(0) { $0 + ($1.isAlive ? 1 : 0) } }
  public func player(_ id: PlayerID) -> PlayerState? { players.first { $0.id == id } }
}

public struct MatchConfig: Codable, Sendable {
  public var seed: UInt64 = 1
  public var totalPlayers = 40
  public var fillWithBots = true
  /// 0 is gentle, 1 is ruthless.
  public var botSkill: Float = 0.5
  public var countdown: Float = 8
  /// Above 1 the storm moves faster.
  public var stormPace: Float = 1
  public init() {}
}

public enum GameEvent: Codable, Sendable {
  case shot(player: PlayerID, kind: ItemKind, origin: SIMD3<Float>, direction: SIMD3<Float>)
  /// end is where a hitscan round stopped.
  case tracer(player: PlayerID, kind: ItemKind, from: SIMD3<Float>, end: SIMD3<Float>)
  case impact(position: SIMD3<Float>, normal: SIMD3<Float>, surface: SurfaceTag, kind: ItemKind)
  case damage(target: PlayerID, source: PlayerID, amount: Float, armorHit: Bool, headshot: Bool, position: SIMD3<Float>)
  case eliminated(player: PlayerID, by: PlayerID, kind: ItemKind, placement: Int)
  case explosion(position: SIMD3<Float>, kind: ItemKind, radius: Float)
  case pickup(player: PlayerID, stack: ItemStack)
  case containerOpened(id: UInt32, position: SIMD3<Float>)
  case door(id: UInt32, position: SIMD3<Float>, opening: Bool)
  case jumped(player: PlayerID)
  case landed(player: PlayerID, speed: Float, surface: SurfaceTag)
  case footstep(player: PlayerID, position: SIMD3<Float>, surface: SurfaceTag, loud: Bool)
  case reload(player: PlayerID, kind: ItemKind)
  case dryFire(player: PlayerID)
  case melee(player: PlayerID, hit: Bool)
  case used(player: PlayerID, kind: ItemKind)
  case armorBroken(player: PlayerID)
  case gliderOpened(player: PlayerID)
  case noise(position: SIMD3<Float>, kind: ItemKind)
  case stormWarning(stage: Int, seconds: Float)
  case stormClosing(stage: Int)
  case phaseChanged(MatchPhase)
  case victory(player: PlayerID)
  case thrown(player: PlayerID, kind: ItemKind, position: SIMD3<Float>)
  /// kind is none for fists.
  case equipped(player: PlayerID, kind: ItemKind)
  case dropped(player: PlayerID, stack: ItemStack, position: SIMD3<Float>)
  /// Started eating, drinking or putting something on. `used` follows if it is finished.
  case useStarted(player: PlayerID, kind: ItemKind)
  case useCancelled(player: PlayerID, kind: ItemKind)
  /// One round went into a magazine that is filled by hand.
  case reloadStep(player: PlayerID, kind: ItemKind)
  case leftAirship(player: PlayerID)
  case gliderClosed(player: PlayerID)
  case mantled(player: PlayerID)
  case emote(player: PlayerID, emote: UInt8)
  /// A supply crate appeared high above this point, and later touched down.
  case supplyIncoming(id: UInt32, position: SIMD3<Float>)
  case supplyLanded(id: UInt32, position: SIMD3<Float>)
  /// Something about a lift: a button was pressed, it departed or arrived, its doors begin to open or to close.
  case elevator(id: UInt32, event: ElevatorEvent, position: SIMD3<Float>)
  /// A train comes towards somebody on its track and is this many seconds away. Again every two seconds while they stay.
  /// line is an index into CampusWorld.trains.lines, position is the front of the train.
  case trainHorn(line: Int, position: SIMD3<Float>, player: PlayerID, seconds: Float)
  /// position is the middle of the pane, normal the side to which the pieces fly, size the side in metres of a square as large.
  /// pane is CollisionWorld.noPane for the glass of a door, whose DoorState.broken is set.
  case glassBroken(pane: UInt32, position: SIMD3<Float>, normal: SIMD3<Float>, size: Float)
}

/// What the interact button would do right now. See Simulation.interaction(for:).
public enum InteractionTarget: Sendable, Equatable {
  /// replacing is what would be dropped because every slot is full.
  case item(id: UInt32, stack: ItemStack, replacing: ItemStack?)
  case container(id: UInt32, kind: UInt8)
  case door(id: UInt32, open: Bool)
  /// Calls the cab to the landing in front of somebody. stop is the name of this floor, called is true while the cab is on its way.
  case callElevator(id: UInt32, stop: String, called: Bool)
  /// Inside a cab. A tap goes to stops[next]; with the button held, a number key picks any of the stops, counted from the bottom.
  case rideElevator(id: UInt32, current: Int, next: Int, stops: [String])
}
