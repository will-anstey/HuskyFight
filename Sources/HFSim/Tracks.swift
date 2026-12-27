import HFCore
import HFWorld
import simd

extension Simulation {
  static let hornSeconds: Double = 4.5
  static let hornPause: Float = 2

  /// Trains run over whoever they touch, and warn before that.
  func runTrains(_ dt: Float) {
    let m = collision.movers!
    guard !m.cars.isEmpty else { return }
    let now = TrainSchedule.time(tick: state.tick)
    for i in state.players.indices where state.players[i].isAlive && state.players[i].mode != .aboard {
      state.players[i].hornPause = max(0, state.players[i].hornPause - dt)
      let p = state.players[i].position
      if isLive, let c = m.touching(p, height: state.players[i].height), c.speed > Movers.deadlySpeed {
        hurt(i, 10_000, by: .none, kind: .none, cause: .train, at: p + SIMD3(0, 1, 0))
        continue
      }
      guard state.players[i].hornPause == 0, let n = m.trains.nextTrain(at: p, time: now), n.arrives > 0, n.arrives < Self.hornSeconds, n.speed > Movers.deadlySpeed,
            let c = m.cars.first(where: { $0.line == n.line && $0.train == n.train && $0.index == 0 }), c.speed > Movers.deadlySpeed else { continue }
      state.players[i].hornPause = Self.hornPause
      events.append(.trainHorn(line: n.line, position: c.position + forward(yaw: c.yaw) * c.halfLength + SIMD3(0, 2, 0), player: state.players[i].id, seconds: Float(n.arrives)))
    }
  }
}
