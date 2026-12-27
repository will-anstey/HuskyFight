import HFCore
import simd

/// How a weapon behaves at one rarity. All angles are in radians, distances in metres, times in seconds.
public struct WeaponSpec: Sendable {
  public enum Trigger: Sendable { case automatic, semi, swing }

  /// Weapons whose rounds can be seen flying. The others hit at once.
  public struct Flight: Sendable {
    public var speed: Float
    public var gravity: Float
    public var radius: Float
    public var bounces: UInt8 = 0
    public var pierces = false
    public var life: Float
  }

  public struct Blast: Sendable {
    public var radius: Float
    /// At the centre and at the rim.
    public var damage: Float
    public var edgeDamage: Float
    /// Speed given to somebody at the centre.
    public var knockback: Float
    /// Seconds of slush in the shoes.
    public var slow: Float = 0
  }

  public var kind: ItemKind
  public var trigger: Trigger
  public var ammo: ItemKind = .none
  /// Per pellet, puck or swing, to the body at close range.
  public var damage: Float
  public var pellets = 1
  public var headFactor: Float = 1.5
  public var legFactor: Float = 0.8
  /// Between two shots or swings.
  public var interval: Float
  public var magazine = 0
  /// For the whole magazine, or for one round when they go in one by one.
  public var reload: Float = 0
  public var singleLoad = false
  public var equip: Float = 0.45
  /// Full damage up to `near`, falling to `farShare` of it at `far`. Nothing beyond `range`.
  public var near: Float
  public var far: Float
  public var farShare: Float = 1
  public var range: Float
  /// Half angle of the cone from the hip and when aiming, standing still.
  public var hip: Float = 0
  public var aimed: Float = 0
  /// Growth per shot, its limit, and what is lost per second.
  public var bloom: Float = 0
  public var bloomLimit: Float = 0
  public var settle: Float = 0
  /// Kick of each round, yaw and pitch. It is always the same, so it can be learned. Later rounds start over from `recoilLoop`.
  public var recoil: [SIMD2<Float>] = []
  public var recoilLoop = 0
  public var flight: Flight?
  public var blast: Blast?
  /// Push given to whoever is hit.
  public var knockback: Float = 0
  /// Swings: seconds until the hit, how many people it can hit, and half the angle it covers.
  public var windup: Float = 0
  public var targets = 1
  public var arc: Float = 0
  /// How much aiming narrows the field of view.
  public var zoom: Float = 1.3
  /// Movement speed with it in the hands.
  public var pace: Float = 1

  /// Damage per second if everything hits the body at close range.
  public var damagePerSecond: Float { damage * Float(pellets) / interval }

  /// Share of the damage that is left at a distance.
  public func share(at d: Float) -> Float { d >= range ? 0 : lerp(1, farShare, saturate((d - near) / max(far - near, 0.01))) }

  func factor(_ part: HitBody.Part) -> Float { switch part { case .head: headFactor; case .torso: 1; case .legs: legFactor } }

  /// Seconds from the first hit to the last one that uses up `health`, if every shot hits the body. nil if it never does.
  public func timeToEliminate(health: Float, distance: Float) -> Float? {
    let hit = damage * share(at: distance) * Float(pellets) + (blast?.damage ?? 0)
    guard hit > 0 else { return nil }
    let shots = (health / hit).rounded(.up)
    let reloads = magazine > 0 ? ((shots - 1) / Float(magazine)).rounded(.down) : 0
    return (shots - 1) * interval + reloads * reload
  }
}

public struct ThrowableSpec: Sendable {
  public var kind: ItemKind
  public var stack: Int
  public var speed: Float = 17
  public var gravity: Float = 14
  public var radius: Float = 0.09
  /// Seconds until it bursts or gives up in the air. Once it lies still it lasts for `rest` seconds instead.
  public var fuse: Float
  public var rest: Float = 0
  /// Speed kept when bouncing.
  public var bounce: Float = 0.42
  /// Bursts on contact.
  public var blast: WeaponSpec.Blast?
}

public struct HealingSpec: Sendable {
  public var kind: ItemKind
  public var stack: Int
  public var duration: Float
  public var health: Float = 0
  public var armor: Float = 0
  /// Seconds of faster running afterwards.
  public var boost: Float = 0
}

public struct ArmorSpec: Sendable {
  public var kind: ItemKind
  /// Damage that it takes before the health suffers.
  public var capacity: Float
}

/// Every number about items in one place. Words for them are in HFUI.
public enum Arsenal {
  // By class year.
  static let damageFactor: [Float] = [0.93, 1, 1.07, 1.14, 1.21]
  static let reloadFactor: [Float] = [1.08, 1, 0.94, 0.88, 0.8]
  static let spreadFactor: [Float] = [1.1, 1, 0.92, 0.85, 0.78]

  private static func deg(_ x: Float) -> Float { radians(x) }
  private static func pattern(_ p: [(Float, Float)]) -> [SIMD2<Float>] { p.map { SIMD2(deg($0.0), deg($0.1)) } }

  private static let base: [WeaponSpec] = [
    // Fists. Always there. Five hits.
    WeaponSpec(kind: .none, trigger: .swing, damage: 21, headFactor: 1, legFactor: 1, interval: 0.42, equip: 0.15, near: 2, far: 2, range: 1.5, knockback: 2,
               windup: 0.1, arc: deg(40), pace: 1.04),
    // Melee. Hits up to three people in a wide swing and shoves them back.
    WeaponSpec(kind: .hockeyStick, trigger: .swing, damage: 44, headFactor: 1, legFactor: 1, interval: 0.66, equip: 0.3, near: 3, far: 3, range: 2.1, knockback: 6.5,
               windup: 0.16, targets: 3, arc: deg(65), pace: 1.02),
    // Sidearm. Quick to draw and precise, for close to medium range.
    WeaponSpec(kind: .frostbite, trigger: .semi, ammo: .pellets, damage: 20, headFactor: 1.6, interval: 0.185, magazine: 14, reload: 1.25, equip: 0.28,
               near: 16, far: 45, farShare: 0.55, range: 140, hip: deg(1.5), aimed: deg(0.45), bloom: deg(0.55), bloomLimit: deg(2.4), settle: deg(5),
               recoil: pattern([(0.1, 0.8), (-0.15, 0.85), (0.2, 0.8), (-0.1, 0.8)]), zoom: 1.25, pace: 1.02),
    // Fast pellet blaster. Melts people up close and scatters beyond 20 m.
    WeaponSpec(kind: .flurry, trigger: .automatic, ammo: .pellets, damage: 10.5, headFactor: 1.35, interval: 0.075, magazine: 32, reload: 1.7, equip: 0.36,
               near: 9, far: 30, farShare: 0.42, range: 110, hip: deg(2.1), aimed: deg(1.2), bloom: deg(0.16), bloomLimit: deg(1.8), settle: deg(5),
               recoil: pattern([(0, 0.34), (0.06, 0.34), (0.12, 0.32), (0.18, 0.3), (0.2, 0.28), (0.14, 0.26), (0.02, 0.26), (-0.12, 0.26), (-0.22, 0.26),
                                (-0.26, 0.26), (-0.22, 0.26), (-0.1, 0.26)]), recoilLoop: 2, zoom: 1.2, pace: 1),
    // Automatic frost rifle. The all-rounder at medium range.
    WeaponSpec(kind: .blizzard, trigger: .automatic, ammo: .slush, damage: 13, interval: 0.15, magazine: 28, reload: 2.1, equip: 0.48,
               near: 32, far: 85, farShare: 0.6, range: 260, hip: deg(2.3), aimed: deg(0.32), bloom: deg(0.17), bloomLimit: deg(1.5), settle: deg(3.4),
               recoil: pattern([(0, 0.5), (0.04, 0.6), (0.1, 0.62), (0.2, 0.58), (0.3, 0.5), (0.34, 0.42), (0.24, 0.38), (0.04, 0.36), (-0.2, 0.36),
                                (-0.36, 0.36), (-0.42, 0.36), (-0.36, 0.36), (-0.2, 0.36), (0.02, 0.36)]), recoilLoop: 4, zoom: 1.45, pace: 0.97),
    // Ten lumps of snow at once. Decides fights in corridors and is useless outside.
    WeaponSpec(kind: .snowblower, trigger: .semi, ammo: .slush, damage: 9.6, pellets: 10, headFactor: 1.2, legFactor: 0.9, interval: 0.86, magazine: 6, reload: 0.48,
               singleLoad: true, equip: 0.5, near: 4.5, far: 16, farShare: 0.12, range: 32, hip: deg(4.4), aimed: deg(3.6), settle: deg(4),
               recoil: pattern([(0.3, 2.6), (-0.3, 2.6)]), knockback: 0.35, zoom: 1.15, pace: 0.96),
    // Fires hockey pucks. Hits hard, needs leading, and bounces once around corners and off glass.
    WeaponSpec(kind: .slapshot, trigger: .semi, ammo: .pucks, damage: 35, interval: 0.37, magazine: 8, reload: 1.9, equip: 0.5, near: 60, far: 160, farShare: 0.8, range: 400,
               hip: deg(1.6), aimed: deg(0.2), bloom: deg(0.5), bloomLimit: deg(1.6), settle: deg(3), recoil: pattern([(0.25, 1.3), (-0.3, 1.35), (0.1, 1.4), (-0.15, 1.4)]),
               flight: .init(speed: 82, gravity: 6.5, radius: 0.05, bounces: 1, life: 4), knockback: 1.2, zoom: 1.5, pace: 0.96),
    // Long-range lance. Slow, but one to the head nearly settles it, and it goes through people.
    WeaponSpec(kind: .icicle, trigger: .semi, ammo: .icicles, damage: 80, headFactor: 1.9, interval: 1.35, magazine: 4, reload: 2.7, equip: 0.7, near: 500, far: 500, range: 600,
               hip: deg(4), aimed: deg(0.02), settle: deg(5), recoil: pattern([(0.3, 3.4)]), flight: .init(speed: 210, gravity: 4, radius: 0.04, pierces: true, life: 3),
               knockback: 1.5, zoom: 3.6, pace: 0.92),
    // Lobs bundles of T-shirts over cover. They burst and throw people about, the shooter included.
    WeaponSpec(kind: .teeCannon, trigger: .semi, ammo: .shirts, damage: 12, headFactor: 1, legFactor: 1, interval: 1.0, magazine: 4, reload: 2.8, equip: 0.62,
               near: 500, far: 500, range: 500, hip: deg(1.4), aimed: deg(0.5), settle: deg(4), recoil: pattern([(0.4, 3.6), (-0.4, 3.6)]),
               flight: .init(speed: 31, gravity: 12.5, radius: 0.14, life: 4), blast: .init(radius: 3.8, damage: 66, edgeDamage: 18, knockback: 11), zoom: 1.25, pace: 0.9),
  ]

  /// Weapons by ItemKind.rawValue (0 is fists), then by rarity.
  private static let weapons: [WeaponSpec] = base.flatMap { b in
    Rarity.allCases.map { r in
      var w = b
      let i = Int(r.rawValue)
      w.damage *= damageFactor[i]
      w.reload *= reloadFactor[i]
      w.hip *= spreadFactor[i]
      w.aimed *= spreadFactor[i]
      if var x = w.blast { x.damage *= damageFactor[i]; x.edgeDamage *= damageFactor[i]; w.blast = x }
      return w
    }
  }

  /// `.none` stands for fists, and so does everything else that is no weapon.
  public static func weapon(_ k: ItemKind, _ r: Rarity = .sophomore) -> WeaponSpec {
    weapons[(k.isWeapon ? Int(k.rawValue) : 0) * Rarity.allCases.count + Int(r.rawValue)]
  }

  public static let throwables: [ThrowableSpec] = [
    // Bursts on contact, hurts, and slows whoever stands in it.
    ThrowableSpec(kind: .slushBomb, stack: 4, fuse: 2.5, blast: .init(radius: 4.2, damage: 48, edgeDamage: 14, knockback: 3.5, slow: 3.5)),
    // A cloud that nobody can see through.
    ThrowableSpec(kind: .steamCan, stack: 3, fuse: 6, rest: 11),
    // Squeaks for a while and draws people in.
    ThrowableSpec(kind: .squeakyToy, stack: 3, speed: 19, fuse: 9, rest: 9, bounce: 0.6),
  ]
  public static func throwable(_ k: ItemKind) -> ThrowableSpec { throwables[k.isThrowable ? Int(k.rawValue) - 20 : 0] }

  public static let healing: [HealingSpec] = [
    HealingSpec(kind: .icedCoffee, stack: 4, duration: 1.8, health: 18, boost: 8),
    HealingSpec(kind: .pizzaSlice, stack: 4, duration: 3.2, health: 45),
    HealingSpec(kind: .carePackage, stack: 2, duration: 7, health: 100),
    HealingSpec(kind: .handWarmers, stack: 4, duration: 2.6, armor: 40),
  ]
  public static func healing(_ k: ItemKind) -> HealingSpec { healing[k.isHealing ? Int(k.rawValue) - 30 : 0] }

  public static let armor: [ArmorSpec] = [ArmorSpec(kind: .hoodie, capacity: 35), ArmorSpec(kind: .parka, capacity: 65), ArmorSpec(kind: .goaliePads, capacity: 100)]
  /// Armour points that fit on somebody. Without any armour, hand warmers still give as much as a hoodie.
  public static func armorCapacity(_ k: ItemKind) -> Float { k.isArmor ? armor[Int(k.rawValue) - 40].capacity : armor[0].capacity }

  /// Pellets, slush, pucks, icicles, shirts: how many somebody can carry in reserve, and how many lie in one pack.
  public static let ammoLimit = [180, 150, 48, 20, 12]
  public static let ammoPack = [32, 28, 10, 4, 3]

  /// How many of an item share one slot.
  public static func stackLimit(_ k: ItemKind) -> Int { k.isThrowable ? throwable(k).stack : k.isHealing ? healing(k).stack : 1 }

  private static let paces: [Float] = base.map(\.pace)
  static func pace(of k: ItemKind) -> Float { k.isWeapon ? paces[Int(k.rawValue)] : k == .none ? paces[0] : 1 }

  /// The field of view is divided by this while aiming.
  public static func aimZoom(_ k: ItemKind) -> Float { k.isWeapon ? base[Int(k.rawValue)].zoom : 1.15 }
}
