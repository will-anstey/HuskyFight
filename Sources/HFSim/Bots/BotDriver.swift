import HFCore
import HFWorld
import simd

/// Decides what the bots do. The simulation calls it once per tick, before anybody moves.
///
/// It must be deterministic: decide from the match, from its own memory and from a generator seeded with MatchConfig.seed,
/// never from the clock or from the order of a dictionary.
public protocol BotDriver: AnyObject {
  /// Writes the input of every player with isBot. `inputs` is in the order of `match.state.players` and holds neutral inputs
  /// that keep the yaw, pitch and slot; `match.recentEvents` is what could be heard and seen on the previous tick.
  func think(_ match: Simulation, inputs: inout [PlayerInput])
}

/// The bots that a match uses when nobody asks for others.
func makeBots(world: CampusWorld, nav: NavWorld?, config: MatchConfig) -> any BotDriver { Bots(world: world, nav: nav, config: config) }

/// One brain for every bot, and what they share.
public final class Bots: BotDriver {
  private let scene: BotScene
  private let config: MatchConfig
  /// In the order of the players, nil for people.
  public private(set) var brains: [BotBrain?] = []

  public init(world: CampusWorld, nav: NavWorld?, config: MatchConfig) {
    scene = BotScene(world: world, nav: nav)
    self.config = config
  }

  public func think(_ match: Simulation, inputs: inout [PlayerInput]) {
    let state = match.state
    if brains.count != state.players.count { brains = Array(repeating: nil, count: state.players.count) }
    scene.update(state, match.recentEvents)
    if let q = scene.planner { q.advance(steps: min(2000 + 700 * q.waiting, 6000)) }
    for i in state.players.indices where state.players[i].isBot {
      if brains[i] == nil { brains[i] = make(state.players[i].id) }
      inputs[i] = brains[i]!.act(i, state, scene)
    }
  }

  /// All of them run errands instead of playing, to test the ways.
  public var walkOnly = false

  /// How good the bots of a level are. Nobody gets far against 39 opponents of the same grade, so the upper levels stay below what their number says:
  /// Fair is meant for people of average skill, and somebody very good can win on the highest level.
  static func average(level: Float) -> Float { level < 0.2 ? level : 0.2 + 0.65 * pow((level - 0.2) / 0.8, 1.25) }

  private func make(_ id: PlayerID) -> BotBrain {
    var g = SeededRandom(seed: config.seed ^ UInt64(id.rawValue) &* 0x9E37_79B9_7F4A_7C15 ^ 0xB07)
    let average = Self.average(level: config.botSkill)
    // Most are near the average, a few are much better or worse. On the gentle levels nobody stands out too far.
    let spread = (g.float() + g.float() + g.float() - 1.5) * lerp(0.15, 0.3, min(average * 2, 1))
    let b = BotBrain(seed: g.next(), skill: min(max(average + spread, 0.02), 1))
    b.walksOnly = walkOnly
    return b
  }

  /// Finds the routes of all of them.
  public var planner: NavPlanner? { scene.planner }
  /// What every bot did so far, in the order of the players. nil for people.
  public var reports: [BotBrain.Stats?] { brains.map { $0?.stats } }
  public var tempers: [BotTemper?] { brains.map { $0?.temper } }
  public var skills: [Float?] { brains.map { $0?.skill } }
}
