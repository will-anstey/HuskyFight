import HFCore
import HFWorld
import simd

extension Simulation {
  /// One circle of the Nor'easter: seconds to get ready, seconds in which it closes, its size compared with the one before,
  /// and the damage per second outside from then on.
  struct StormStage {
    var wait, close, share, damage: Float
  }

  /// 16 minutes together. The wall moves at half the speed of the first version, as asked for after the first playtest.
  static let storm: [StormStage] = [
    StormStage(wait: 100, close: 140, share: 0.60, damage: 1), StormStage(wait: 60, close: 110, share: 0.60, damage: 1.5), StormStage(wait: 50, close: 100, share: 0.58, damage: 2.5),
    StormStage(wait: 45, close: 90, share: 0.55, damage: 4), StormStage(wait: 35, close: 80, share: 0.50, damage: 6), StormStage(wait: 30, close: 60, share: 0.45, damage: 8),
    StormStage(wait: 20, close: 60, share: 0, damage: 10),
  ]

  /// Shows where the next circle will be.
  func announceCircle() {
    let k = state.storm.stage
    guard k < Self.storm.count else { return }
    let s = Self.storm[k]
    state.storm.stage = k + 1
    state.storm.closing = false
    state.storm.duration = s.wait / config.stormPace
    state.storm.timer = state.storm.duration
    state.storm.damagePerSecond = s.damage
    let r = state.storm.radius * s.share
    state.storm.nextRadius = r
    // Inside the circle there is now, around a place that can be reached on foot.
    let room = state.storm.radius - r
    if let p = openGround(around: state.storm.center, radius: room * 0.9) { state.storm.nextCenter = SIMD2(p.x, p.z) } else { state.storm.nextCenter = state.storm.center }
    events.append(.stormWarning(stage: k + 1, seconds: state.storm.duration))
  }

  func runStorm(_ dt: Float) {
    guard state.phase == .playing else { return }
    if state.storm.timer > 0 {
      state.storm.timer = max(0, state.storm.timer - dt)
      if state.storm.closing {
        let t = 1 - state.storm.timer / state.storm.duration
        state.storm.center = state.storm.fromCenter + (state.storm.nextCenter - state.storm.fromCenter) * t
        state.storm.radius = lerp(state.storm.fromRadius, state.storm.nextRadius, t)
      }
      if state.storm.timer == 0 {
        if state.storm.closing {
          state.storm.center = state.storm.nextCenter
          state.storm.radius = state.storm.nextRadius
          state.storm.closing = false
          announceCircle()
        } else {
          state.storm.closing = true
          state.storm.duration = Self.storm[state.storm.stage - 1].close / config.stormPace
          state.storm.timer = state.storm.duration
          state.storm.fromCenter = state.storm.center
          state.storm.fromRadius = state.storm.radius
          events.append(.stormClosing(stage: state.storm.stage))
        }
      }
    }
    let c = state.storm.center, r2 = state.storm.radius * state.storm.radius, damage = state.storm.damagePerSecond
    for i in state.players.indices where state.players[i].isAlive {
      let v = SIMD2(state.players[i].position.x, state.players[i].position.z) - c, outside = simd_length_squared(v) > r2
      state.players[i].inStorm = outside
      if outside {
        state.players[i].stormClock -= dt
        if state.players[i].stormClock <= 0 {
          state.players[i].stormClock += 1
          hurt(i, damage, by: .none, kind: .none, cause: .storm, at: state.players[i].position + SIMD3(0, 1, 0))
        }
      } else {
        // Recovers slowly, so that nobody escapes the bites by stepping in and out.
        state.players[i].stormClock = min(1, state.players[i].stormClock + dt * 0.5)
      }
    }
  }
}
