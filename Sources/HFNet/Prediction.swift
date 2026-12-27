import Foundation
import HFCore
import HFSim
import HFWorld
import simd

/// How well the prediction of the local player works.
public struct PredictionStatistics: Sendable, Equatable {
  /// Snapshots that were compared, and how many of them did not match bit for bit. Damage and loot count as well,
  /// because only the host decides about them.
  public var compared = 0
  public var corrected = 0
  /// How many had the player in another place, by more than a millimetre.
  public var displaced = 0
  /// Distance in metres between where the player was predicted and where the host had it at the same tick.
  public var lastError: Float = 0
  public var maxError: Float = 0
  public var totalError = 0.0
  public var meanError: Double { compared == 0 ? 0 : totalError / Double(compared) }
  /// Ticks by which the local player is ahead of the newest snapshot, and by which the others are shown behind it.
  public var lead = 0
  public var delay = 0.0
  /// The moment at which the others are shown, in ticks of the host.
  public var shownTick = 0.0
}

/// The local player, ahead of what the host has confirmed. It runs the same rules as the host, in a world without the others.
struct Prediction {
  private static let size: UInt32 = 128
  /// A larger correction than this many metres is not hidden.
  private static let maxOffset: Float = 3

  private let world: CollisionWorld
  private let seed: UInt64
  private var steps = [(input: PlayerInput, state: PlayerState)?](repeating: nil, count: Int(size))
  /// The exact state at `tick`.
  private(set) var player: PlayerState
  private(set) var tick: UInt32
  /// From the exact place to the one that is shown. Hides corrections and fades quickly.
  private var offset = SIMD3<Float>(0, 0, 0)
  private(set) var statistics = PredictionStatistics()

  /// Starts from a confirmed state.
  init(_ truth: PlayerState, tick: UInt32, seed: UInt64, world: CollisionWorld) {
    self.world = world
    self.seed = seed
    self.tick = tick
    player = truth
  }

  var shown: PlayerState {
    var p = player
    p.position += offset
    return p
  }

  /// Runs one more tick. Returns the shot if one was fired, and adds what can be seen and heard of the rest.
  mutating func advance(_ input: PlayerInput, airship: AirshipState, events: inout [GameEvent]) -> FiredShot? {
    tick &+= 1
    // With the precision that the host will get to see.
    let i = PackedInput(input).input(tick: tick)
    world.movers.pose(tick: tick)
    let shot = PlayerTick.step(&player, input: i, airship: airship, seed: seed, world: world, events: &events)
    steps[Int(tick % Prediction.size)] = (i, player)
    return shot
  }

  /// Keeps the motion on the screen even when the number of ticks in it is not.
  mutating func hide(ticks: Int) { if player.isAlive { offset -= player.velocity * (Float(ticks) / 60) } }
  mutating func fade() { offset = simd_length_squared(offset) < 1e-7 ? .zero : offset * exp(-12.0 / 60) }

  /// Newest first, without what the host has already done.
  func inputs(after done: UInt32) -> [PlayerInput] {
    var list: [PlayerInput] = [], t = tick
    while t > done, list.count < InputFrame.maxInputs, let s = steps[Int(t % Prediction.size)], s.input.tick == t { list.append(s.input); t -= 1 }
    return list
  }

  /// Compares the prediction for an earlier tick with what the host says about it, and repeats everything after it if they differ.
  /// `shards` gets the glass that breaks only now. Everything else that a repeated tick looks and sounds like has been shown already.
  mutating func correct(_ confirmed: PlayerState, at t: UInt32, airship: (UInt32) -> AirshipState, shards: inout [GameEvent]) {
    var truth = confirmed
    guard t <= tick, tick - t < Prediction.size, let step = steps[Int(t % Prediction.size)], step.input.tick == t else {
      restart(truth, at: t)
      return
    }
    let guess = step.state
    // Health travels in hundredths. A difference that small is only rounding.
    if abs(truth.health - guess.health) < 0.006 { truth.health = guess.health }
    if abs(truth.armor - guess.armor) < 0.006 { truth.armor = guess.armor }
    var comparable = guess
    Prediction.takeOver(truth, into: &comparable)
    comparable.yaw = truth.yaw   // set anew by every input
    comparable.pitch = truth.pitch
    comparable.motor.events = truth.motor.events
    // Nobody can foresee where the airship will be when everybody boards it.
    let isForeseeable = truth.mode != .aboard || guess.mode == .aboard
    if isForeseeable {
      let error = simd_distance(guess.position, truth.position)
      statistics.compared += 1
      statistics.lastError = error
      statistics.maxError = max(statistics.maxError, error)
      statistics.totalError += Double(error)
      if error > 0.001 { statistics.displaced += 1 }
    }
    if comparable == truth { Prediction.takeOver(truth, into: &player); return }

    if isForeseeable { statistics.corrected += 1 }
    let before = player.position
    truth.yaw = guess.yaw
    truth.pitch = guess.pitch
    player = truth
    steps[Int(t % Prediction.size)] = (step.input, truth)
    if t < tick {
      for u in (t + 1)...tick {
        guard let s = steps[Int(u % Prediction.size)], s.input.tick == u else { continue }
        var again: [GameEvent] = []
        world.movers.pose(tick: u)
        _ = PlayerTick.step(&player, input: s.input, airship: airship(u), seed: seed, world: world, events: &again)
        shards += again.filter(\.isShards)
        steps[Int(u % Prediction.size)] = (s.input, player)
      }
    }
    offset += before - player.position
    if simd_length(offset) > Prediction.maxOffset { offset = .zero }
  }

  /// Moves on to the state at `t` and forgets everything else.
  mutating func restart(_ truth: PlayerState, at t: UInt32) {
    steps = [(input: PlayerInput, state: PlayerState)?](repeating: nil, count: Int(Prediction.size))
    player = truth
    offset = .zero
    tick = t
  }

  /// What only the host decides and prediction does not depend on.
  private static func takeOver(_ truth: PlayerState, into p: inout PlayerState) {
    p.connected = truth.connected
    p.eliminations = truth.eliminations
    p.damageDealt = truth.damageDealt
    p.placement = truth.placement
    p.eliminatedBy = truth.eliminatedBy
    p.cause = truth.cause
    p.spectating = truth.spectating
    p.lastAttacker = truth.lastAttacker
    p.lastAttackAge = truth.lastAttackAge
    p.inStorm = truth.inStorm
    p.stormClock = truth.stormClock
  }
}
