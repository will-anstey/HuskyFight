import HFCore
import HFWorld
import simd

// The decisions of the lifts, on the host. What follows from them (where a cab is, whom it carries) is in HFWorld's Movers and in
// PlayerTick, and is the same on every machine.

extension Simulation {
  /// Before `movers.pose`: every lift decides what it does on this tick.
  func runLifts() {
    let m = collision.movers!, n = m.elevators.count
    guard n > 0 else { return }
    if liftBlocked.count != n { liftBlocked = [Bool](repeating: false, count: n) }
    var blocked = false
    m.elevatorStates = state.elevators
    for i in state.players.indices where state.players[i].isAlive && state.players[i].mode != .aboard {
      let p = state.players[i].position
      m.visitElevators(near: p) { k in
        if m.elevatorDoorsTouch(k, tick: state.tick, feet: p, height: state.players[i].height, radius: PlayerState.radius + 0.01) { liftBlocked[k] = true; blocked = true }
      }
      // Bots do not know what a lift is. If one got in, the doors stay open for it.
      if state.players[i].isBot, let k = m.cab(at: p), m.elevator(k).doors == 0, let here = m.elevator(k).stop { state.elevators[k].calls |= 1 << UInt32(here) }
      // Nobody should ever be above or below a cab. If it happens all the same, they end up inside.
      if let k = m.shaft(at: p) {
        let e = m.elevators[k]
        state.players[i].position = SIMD3(e.position.x, m.elevator(k).y, e.position.z)
        state.players[i].velocity = .zero
        state.players[i].motor.peakHeight = state.players[i].position.y
        log.warning("sim: player \(self.state.players[i].id.rawValue) was in the shaft of lift \(k)")
      }
    }
    for k in 0..<n {
      var s = state.elevators[k]
      let event = s.advance(to: state.tick, m.elevators[k], blocked: blocked && liftBlocked[k])
      if s != state.elevators[k] { state.elevators[k] = s }
      if let event { tell(k, event) }
    }
    if blocked { for k in 0..<n { liftBlocked[k] = false } }
    m.elevatorStates = state.elevators
  }

  /// After `movers.pose`: things that lie or fly in a cab go with it.
  func carryThings() {
    let m = collision.movers!
    for k in m.elevators.indices where m.elevator(k).stop == nil || state.elevators[k].from != state.elevators[k].to {
      let e = m.elevators[k], now = m.elevator(k).y, old = e.pose(state.elevators[k], tick: state.tick - 1).y, rise = now - old
      guard rise != 0 else { continue }
      func isIn(_ p: SIMD3<Float>) -> Bool { let l = m.inElevator(k, p - SIMD3(0, old - now, 0)); return abs(l.x) < e.width / 2 + 0.05 && abs(l.z) < e.depth / 2 + 0.05 && l.y > -0.2 && l.y < e.height }
      if itemGrid.isStale { itemGrid.rebuild(state.items.count) { state.items[$0].position } }
      itemGrid.visit(near: e.position, radius: 1.5) { i in if isIn(state.items[i].position) { state.items[i].position.y += rise } }
      for i in state.projectiles.indices where isIn(state.projectiles[i].position) { state.projectiles[i].position.y += rise }
    }
  }

  private func tell(_ k: Int, _ e: ElevatorEvent) {
    let d = world.elevators[k]
    events.append(.elevator(id: UInt32(k), event: e, position: SIMD3(d.position.x, collision.movers.elevator(k).y + 1.2, d.position.z)))
  }

  // MARK: Buttons

  /// Sends a cab to a stop. Takes effect on the next tick.
  func callLift(_ k: Int, to stop: Int, inside: Bool) {
    guard state.elevators.indices.contains(k), world.elevators[k].stops.indices.contains(stop) else { return }
    let old = state.elevators[k].calls, new = old | 1 << UInt32(stop) | (inside ? ElevatorState.hurry : 0)
    guard new != old else { return }
    state.elevators[k].calls = new
    if old >> UInt32(stop) & 1 == 0 { tell(k, .called) }
  }

  /// The panel in a cab. A tap on interact goes one floor up, and it counts when the button comes up again, because with the
  /// button held a number key can pick any floor.
  func useLiftPanel(_ i: Int, _ input: PlayerInput, released: Buttons) {
    if input.buttons.contains(.floor) {
      state.players[i].liftTap = false
      if let k = collision.movers.cab(at: state.players[i].position) { callLift(k, to: Int(input.slot), inside: true) }
    }
    if released.contains(.interact), state.players[i].liftTap {
      state.players[i].liftTap = false
      if let k = collision.movers.cab(at: state.players[i].position) { callLift(k, to: world.elevators[k].next(state.elevators[k]), inside: true) }
    }
  }
}

extension Interactions {
  /// The panel in the cab around somebody, or the call button of the landing in front of them. `consider` takes a target with its score.
  static func lift(for p: PlayerState, _ state: MatchState, _ world: CampusWorld, eye: SIMD3<Float>, chest: SIMD3<Float>, score: (SIMD3<Float>) -> Float,
                   _ consider: (Float, () -> InteractionTarget?) -> Void) {
    let m = world.collision.movers!
    guard !m.elevators.isEmpty, state.elevators.count == m.elevators.count else { return }
    if let k = m.cab(at: p.position) {
      let e = m.elevators[k], now = m.elevator(k)
      consider(1.6) { .rideElevator(id: UInt32(k), current: now.floor, next: e.next(state.elevators[k]), stops: e.stops.map(\.name)) }
      return
    }
    m.visitElevators(near: chest) { k in
      let e = m.elevators[k], now = m.elevator(k), l = m.inElevator(k, p.position)
      guard abs(l.x) < e.width / 2 + 0.6, let n = e.stops.indices.first(where: { abs(e.stops[$0].y - p.position.y) < 1 }) else { return }
      let s: Float = e.stops[n].rear == true ? 1 : -1, ahead = s * l.z - e.landingDoorPlane
      // Nothing to do where the doors are open.
      guard ahead > 0, ahead < reach, now.stop != n || now.doors < 0.9 else { return }
      let q = SIMD3(e.position.x, e.stops[n].y + 1.2, e.position.z) + (s > 0 ? -1 : 1) * forward(yaw: e.yaw) * (e.landingDoorPlane + 0.05)
      consider(score(q) + 0.3) {
        guard world.collision.lineOfSight(from: eye, to: q, mask: .all) else { return nil }
        let here = Int(state.elevators[k].to) == n && now.stop == nil
        return .callElevator(id: UInt32(k), stop: e.stops[n].name, called: here || state.elevators[k].calls >> UInt32(n) & 1 != 0)
      }
    }
  }
}
