import HFCore
import HFSim

// Words for the simulation's items. The simulation itself has no display text.

extension ItemKind {
  public var title: String {
    switch self {
    case .none: "Mittens"
    case .hockeyStick: "Hockey Stick"
    case .frostbite: "Frostbite"
    case .flurry: "Flurry"
    case .blizzard: "Blizzard"
    case .snowblower: "Snowblower"
    case .slapshot: "Slapshot"
    case .icicle: "Icicle"
    case .teeCannon: "T-Shirt Cannon"
    case .slushBomb: "Slush Bomb"
    case .steamCan: "Steam Can"
    case .squeakyToy: "Squeaky Toy"
    case .icedCoffee: "Iced Coffee"
    case .pizzaSlice: "Pizza Slice"
    case .carePackage: "Care Package"
    case .handWarmers: "Hand Warmers"
    case .hoodie: "Hoodie"
    case .parka: "Parka"
    case .goaliePads: "Goalie Pads"
    case .pellets: "Snow Pellets"
    case .slush: "Slush"
    case .pucks: "Pucks"
    case .icicles: "Icicles"
    case .shirts: "Rolled T-Shirts"
    }
  }

  /// One line for the pickup card.
  public var hint: String {
    switch self {
    case .none: "Better than nothing"
    case .hockeyStick: "Swings wide, needs no ammo"
    case .frostbite: "Quick sidearm"
    case .flurry: "Fast and close"
    case .blizzard: "Steady at medium range"
    case .snowblower: "Clears a hallway"
    case .slapshot: "Launches pucks that bounce"
    case .icicle: "One sharp shot, goes through people"
    case .teeCannon: "Free shirts, big knockback"
    case .slushBomb: "Splashes and slows"
    case .steamCan: "Hides you in steam"
    case .squeakyToy: "Draws them in with noise"
    case .icedCoffee: "Restores health, adds speed"
    case .pizzaSlice: "Restores some health"
    case .carePackage: "Restores all health"
    case .handWarmers: "Thaws your armour"
    case .hoodie: "Light armour"
    case .parka: "Warm, solid armour"
    case .goaliePads: "The best armour on campus"
    case .pellets, .slush, .pucks, .icicles, .shirts: "Ammo"
    }
  }

  /// What the player is doing while the item is in use.
  public var verb: String {
    switch self {
    case .icedCoffee: "Sipping iced coffee"
    case .pizzaSlice: "Eating pizza"
    case .carePackage: "Opening a care package"
    case .handWarmers: "Warming up"
    case .hoodie: "Pulling on the hoodie"
    case .parka: "Zipping up the parka"
    case .goaliePads: "Strapping on the pads"
    default: "Using \(title.lowercased())"
    }
  }

  /// Image in Assets/ui.
  public var icon: String { "items/\(self)" }
}

/// How somebody left the match. The names go around the words: "<by> <middle> <player> <end>".
struct EliminationPhrase {
  var middle: String
  var end: String

  static func make(kind: ItemKind, cause: EliminationCause, seed: Int) -> EliminationPhrase {
    func pick(_ o: [(String, String)]) -> EliminationPhrase { let p = o[Int(seed.magnitude % UInt(o.count))]; return EliminationPhrase(middle: p.0, end: p.1) }
    switch kind {
    case .hockeyStick: return pick([("checked", "into the boards"), ("sent", "to the penalty box")])
    case .frostbite: return pick([("sent", "on co-op"), ("gave", "frostbite")])
    case .flurry: return pick([("sent", "on co-op"), ("snowed", "in")])
    case .blizzard: return pick([("sent", "on co-op"), ("buried", "before finals"), ("called a snow day on", "")])
    case .snowblower: return pick([("plowed", "off the quad"), ("cleared", "off the sidewalk")])
    case .slapshot: return pick([("went top shelf on", ""), ("scored on", "")])
    case .icicle: return pick([("iced", ""), ("put", "on ice")])
    case .teeCannon: return pick([("gave", "a free T-shirt"), ("outfitted", "")])
    case .slushBomb: return pick([("slushed", ""), ("soaked", "")])
    default: return pick([("sent", "on co-op"), ("out-mittened", "")])
    }
  }

  /// Nobody to blame. The player's name comes first.
  static func alone(_ cause: EliminationCause, seed: Int) -> String {
    let o: [String]
    switch cause {
    case .fall: o = ["forgot about gravity", "missed the last step"]
    case .train: o = ["caught the T the hard way", "stood past the yellow line"]
    case .left: o = ["caught the Green Line home"]
    default: o = ["got lost in the Nor’easter", "is taking a snow day"]
    }
    return o[Int(seed.magnitude % UInt(o.count))]
  }
}
