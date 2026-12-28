import HFCore

/// What can be found where. `tier` is that of the place: 1 is average, above it rare things become more likely.
enum LootTable {
  /// Chance that a spot on the floor holds anything.
  static func chance(tier: Float) -> Float { min(0.92, 0.5 + 0.25 * tier) }

  static let weapons: [(kind: ItemKind, weight: Float)] = [
    (.frostbite, 20), (.flurry, 18), (.blizzard, 18), (.snowblower, 14), (.slapshot, 12), (.hockeyStick, 8), (.icicle, 5), (.teeCannon, 5),
  ]
  static let healing: [(kind: ItemKind, weight: Float)] = [(.icedCoffee, 35), (.pizzaSlice, 30), (.handWarmers, 25), (.carePackage, 10)]
  static let throwables: [(kind: ItemKind, weight: Float)] = [(.slushBomb, 55), (.steamCan, 25), (.squeakyToy, 20)]

  /// One find on the floor: a weapon with ammunition for it, or something else.
  static func floor(tier: Float, _ g: inout SeededRandom) -> [ItemStack] {
    switch g.weighted([38, 20, 18, 13, 11]) {
    case 0: return armed(tier: tier, &g)
    case 1: return [anyAmmo(&g)]
    case 2: return [heal(&g)]
    case 3: return [armor(tier: tier, &g)]
    default: return [throwable(&g)]
    }
  }

  /// What falls out of a container. Kinds as in ContainerState.
  static func contents(of kind: UInt8, tier: Float, _ g: inout SeededRandom) -> [ItemStack] {
    var out: [ItemStack] = []
    switch kind {
    case 1:
      // People throw the strangest things away.
      out.append(anyAmmo(&g))
      if g.chance(0.45) { out.append(throwable(&g)) }
      if g.chance(0.4) { out.append(heal(&g)) }
      if g.chance(0.22) { out += armed(tier: tier * 0.7, &g) }
    case 2:
      if g.chance(0.55) { out += armed(tier: tier * 1.15, &g) } else { out.append(anyAmmo(&g)) }
      if g.chance(0.5) { out.append(armor(tier: tier * 1.15, &g)) }
      if g.chance(0.35) { out.append(ItemStack(.handWarmers, rarity: .sophomore, count: 2)) }
    case 3:
      out.append(ItemStack(.icedCoffee, rarity: .sophomore, count: 1 + g.int(2)))
      out.append(ItemStack(.pizzaSlice, rarity: .sophomore, count: 1 + g.int(2)))
      if g.chance(0.3) { out.append(ItemStack(.handWarmers, rarity: .sophomore, count: 1 + g.int(2))) }
      if g.chance(0.12) { out.append(ItemStack(.carePackage, rarity: .senior)) }
    default:
      let k = pick([(.blizzard, 30), (.icicle, 22), (.slapshot, 18), (.teeCannon, 15), (.snowblower, 15)], &g)
      let w = weapon(k, g.chance(0.45) ? .legend : .senior)
      out += [w, pack(for: k), pack(for: k), ItemStack(.carePackage, rarity: .senior), fullArmor(.goaliePads)]
      if g.chance(0.5) { out.append(ItemStack(.slushBomb, rarity: .junior, count: 2)) }
    }
    return out
  }

  /// What somebody has been hiding under their bed: the best of everything, and plenty of it. The best comes first.
  static let hoard: [ItemStack] = {
    func full(_ k: ItemKind) -> ItemStack { ItemStack(k, rarity: .legend, count: Arsenal.stackLimit(k)) }
    let arms = [ItemKind.icicle, .teeCannon, .blizzard, .slapshot, .snowblower, .flurry, .frostbite, .hockeyStick].map { weapon($0, .legend) }
    let pads = ItemStack(.goaliePads, rarity: .legend, loaded: Int(Arsenal.armorCapacity(.goaliePads)))
    let care = [ItemKind.carePackage, .handWarmers, .icedCoffee, .pizzaSlice].map(full), fun = [ItemKind.slushBomb, .steamCan, .squeakyToy].map(full)
    let ammo = Arsenal.ammoLimit.indices.map { ItemStack(ItemKind(rawValue: UInt8(50 + $0))!, count: Arsenal.ammoLimit[$0]) }
    return arms + [pads, care[0], care[0]] + arms + [pads, care[0], pads] + care + fun + ammo + fun + ammo
  }()

  static func weapon(_ k: ItemKind, _ r: Rarity) -> ItemStack { ItemStack(k, rarity: r, loaded: Arsenal.weapon(k, r).magazine) }
  static func fullArmor(_ k: ItemKind) -> ItemStack {
    ItemStack(k, rarity: k == .hoodie ? .sophomore : k == .parka ? .junior : .senior, loaded: Int(Arsenal.armorCapacity(k)))
  }

  private static func pick(_ t: [(kind: ItemKind, weight: Float)], _ g: inout SeededRandom) -> ItemKind { t[g.weighted(t.map(\.weight))].kind }

  static func rarity(tier: Float, _ g: inout SeededRandom) -> Rarity {
    var w: [Float] = [42, 30, 17, 8, 3], f: Float = 1
    for i in w.indices { w[i] *= f; f *= tier }
    return Rarity(rawValue: UInt8(g.weighted(w))) ?? .freshman
  }

  private static func armed(tier: Float, _ g: inout SeededRandom) -> [ItemStack] {
    let k = pick(weapons, &g), w = weapon(k, rarity(tier: tier, &g))
    guard Arsenal.weapon(k).ammo != .none else { return [w] }
    return g.chance(0.5) ? [w, pack(for: k), pack(for: k)] : [w, pack(for: k)]
  }

  private static func pack(for k: ItemKind) -> ItemStack {
    let a = Arsenal.weapon(k).ammo
    return ItemStack(a, count: Arsenal.ammoPack[Int(a.rawValue) - 50])
  }

  /// In the proportions in which the weapons turn up.
  private static func anyAmmo(_ g: inout SeededRandom) -> ItemStack {
    let k = pick(weapons, &g)
    return pack(for: k == .hockeyStick ? .frostbite : k)
  }
  private static func heal(_ g: inout SeededRandom) -> ItemStack {
    let k = pick(healing, &g)
    return ItemStack(k, rarity: k == .carePackage ? .senior : .sophomore, count: k == .carePackage ? 1 : 1 + g.int(2))
  }
  private static func throwable(_ g: inout SeededRandom) -> ItemStack { ItemStack(pick(throwables, &g), rarity: .sophomore, count: 1 + g.int(2)) }
  private static func armor(tier: Float, _ g: inout SeededRandom) -> ItemStack {
    fullArmor(pick([(.hoodie, 55), (.parka, 32 * tier), (.goaliePads, 9 * tier * tier)], &g))
  }
}
