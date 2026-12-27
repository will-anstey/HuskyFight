import HFCore
import HFSim

// Numbers that the HUD shows about items. All of them come from the simulation's Arsenal.

struct WeaponFacts {
  var ammo: ItemKind
  var magazine: Int
  /// Of one shot or swing if all of it hits.
  var damage: Float
  /// Shots or swings per second.
  var perSecond: Float
  /// Metres up to which it is worth using.
  var range: Float

  /// The largest values in the game, for bars.
  static let best = (damage: Float(118), perSecond: Float(13.5), range: Float(190))

  init?(_ s: ItemStack) {
    guard s.kind.isWeapon else { return nil }
    let w = Arsenal.weapon(s.kind, s.rarity)
    ammo = w.ammo
    magazine = w.magazine
    damage = w.damage * Float(w.pellets) + (w.blast?.damage ?? 0)
    perSecond = 1 / w.interval
    // Whatever flies can be dodged, so what counts is how far it gets in nine tenths of a second.
    range = min(w.far, w.flight.map { $0.speed * 0.9 } ?? w.range)
  }
}

extension ItemKind {
  /// What it does in numbers, nil for weapons.
  var effect: String? {
    func n(_ x: Float) -> String { x == x.rounded() ? "\(Int(x))" : "\((x * 10).rounded() / 10)" }
    if isHealing {
      let h = Arsenal.healing(self)
      let what = [h.health > 0 ? "+\(n(h.health)) health" : nil, h.armor > 0 ? "+\(n(h.armor)) armour" : nil].compactMap { $0 }.joined(separator: ", ")
      return what + " in \(n(h.duration)) s" + (h.boost > 0 ? ", then \(n(h.boost)) s faster" : "")
    }
    if isArmor { return "Takes \(n(Arsenal.armorCapacity(self))) damage for you" }
    switch self {
    case .slushBomb: return "Up to \(n(Arsenal.throwable(self).blast?.damage ?? 0)) damage, and slow feet"
    case .steamCan: return "Hides everything for \(n(Arsenal.throwable(self).rest)) s"
    case .squeakyToy: return "Squeaks for \(n(Arsenal.throwable(self).rest)) s"
    default: return nil
    }
  }

  /// Most that one player can carry: of an ammunition in total, of everything else in one slot.
  var limit: Int { isAmmo ? Arsenal.ammoLimit[Int(rawValue) - 50] : Arsenal.stackLimit(self) }
}
