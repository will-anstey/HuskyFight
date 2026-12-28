import HFCore
import HFWorld
import simd

/// What the interact button does. A function of state and world, so that a client can ask it about its own copy of the state.
public enum Interactions {
  /// How far away from the chest things can be used.
  static let reach: Float = 2.2

  /// What the button would do for somebody right now, nil for nothing. Something that is looked at wins over something nearer.
  public static func target(for p: PlayerState, in state: MatchState, world: CampusWorld) -> InteractionTarget? {
    guard p.mode == .grounded || p.mode == .airborne, p.motor.mantle == 0 else { return nil }
    let eye = p.position + SIMD3(0, p.eyeHeight, 0), chest = eye - SIMD3(0, 0.4, 0), look = direction(yaw: p.yaw, pitch: p.pitch), c = world.collision
    var best: InteractionTarget?, lowest = Float.infinity
    @inline(__always) func score(_ q: SIMD3<Float>) -> Float {
      let v = q - eye, l = max(simd_length(v), 0.01)
      return l * (1.5 - simd_dot(look, v) / l)
    }
    if state.phase == .airship || state.phase == .playing {
      for i in state.items.indices where simd_distance_squared(state.items[i].position, chest) < reach * reach {
        let item = state.items[i], q = item.position + SIMD3(0, 0.15, 0), s = score(q)
        guard s < lowest, let place = Bag.place(for: item.stack, in: p), c.lineOfSight(from: eye, to: q, mask: .all) else { continue }
        lowest = s
        let old: ItemStack? = switch place {
        case .swap(let slot): p.slots[slot]
        case .wear where p.armorKind != .none && p.armor >= 1: ItemStack(p.armorKind, rarity: LootTable.fullArmor(p.armorKind).rarity, loaded: Int(p.armor))
        default: nil
        }
        best = .item(id: item.id, stack: item.stack, replacing: old)
      }
      for i in state.containers.indices where !state.containers[i].opened && state.containers[i].fallSpeed == 0 {
        let k = state.containers[i], isBed = k.kind == ContainerState.bed, q = k.position + SIMD3(0, isBed ? 0.45 : 0.8, 0)
        guard simd_distance_squared(q, chest) < (reach + 0.3) * (reach + 0.3) else { continue }
        // Nobody gets a hint about a bed who does not look at it.
        if isBed, simd_dot(look, simd_normalize(q - eye)) < 0.7 { continue }
        let s = score(q)
        // A container may be solid itself, so look at the space in front of it and above it.
        guard s < lowest, c.lineOfSight(from: eye, to: q + forward(yaw: k.yaw) * 0.6, mask: .all) || c.lineOfSight(from: eye, to: k.position + SIMD3(0, 1.4, 0), mask: .all) else { continue }
        lowest = s
        best = .container(id: k.id, kind: k.kind)
      }
    }
    lift(for: p, state, world, eye: eye, chest: chest, score: score) { s, make in
      if s < lowest, let t = make() { (lowest, best) = (s, t) }
    }
    world.doorGrid.visit(near: chest, radius: reach) { i in
      let q = world.doors[i].position + SIMD3(0, 1.1, 0), v = q - chest
      guard i < state.doors.count, v.x * v.x + v.z * v.z < reach * reach, abs(v.y) < 1.4, world.doors[i].kind != .sliding else { return }
      // Nobody opens a frame without glass.
      if state.doors[i].broken, world.doors[i].isGlass { return }
      let s = score(q) + 0.3
      guard s < lowest, c.lineOfSight(from: eye, to: q, mask: .withoutDoors) else { return }
      lowest = s
      best = .door(id: UInt32(i), open: state.doors[i].target != 0)
    }
    return best
  }
}

extension Simulation {
  public func interaction(for id: PlayerID) -> InteractionTarget? {
    index(of: id).flatMap { Interactions.target(for: state.players[$0], in: state, world: world) }
  }

  // MARK: Doors

  static let doorSpeed: Float = 3.2
  /// Seconds until a door closes by itself.
  static let doorStaysOpen: Float = 6

  func useDoor(_ k: Int, by i: Int) {
    if state.doors[k].target != 0 { swing(k, to: 0); return }
    // Away from whoever opens it, unless nobody would get past the leaf over there.
    let d = world.doors[k], inside = simd_dot(state.players[i].position - d.position, forward(yaw: d.yaw)) > 0, away: Float = inside ? -1 : 1
    swing(k, to: nav?.swing(door: k, away: away) ?? away)
  }

  private func swing(_ k: Int, to target: Float) {
    guard state.doors[k].target != target else { return }
    state.doors[k].target = target
    state.doors[k].closeIn = target == 0 ? 0 : world.doors[k].kind == .sliding ? 1.2 : Self.doorStaysOpen
    if !movingDoors.contains(k) { movingDoors.append(k) }
    events.append(.door(id: UInt32(k), position: world.doors[k].position + SIMD3(0, 1, 0), opening: target != 0))
  }

  /// They notice whoever comes near.
  func openSlidingDoors(near i: Int) {
    let p = state.players[i].position
    world.doorGrid.visit(near: p, radius: 2.4) { k in
      guard world.doors[k].kind == .sliding, !state.doors[k].broken else { return }
      let v = p - world.doors[k].position
      guard v.x * v.x + v.z * v.z < 2.4 * 2.4, abs(v.y) < 2 else { return }
      if state.doors[k].target == 0 { swing(k, to: 1) } else { state.doors[k].closeIn = max(state.doors[k].closeIn, 1.2) }
    }
  }

  func moveDoors(_ dt: Float) {
    var k = 0
    while k < movingDoors.count {
      let i = movingDoors[k], angle = state.doors[i].angle
      if state.doors[i].target != 0, angle == state.doors[i].target {
        state.doors[i].closeIn -= dt
        // Not while somebody stands in it.
        if state.doors[i].closeIn <= 0 { if isOccupied(i) { state.doors[i].closeIn = 0.5 } else { swing(i, to: 0) } }
      }
      let target = state.doors[i].target
      if angle != target {
        let step = Self.doorSpeed * dt * (target == 0 ? 0.75 : 1), next = abs(target - angle) <= step ? target : angle + (target > angle ? step : -step)
        // A door never pushes anybody. It waits until the way is clear.
        if !isBlocked(i, at: next, from: angle) {
          state.doors[i].angle = next
          collision.setDoor(index: i, angle: next)
          if target != 0, state.doors[i].closeIn < 0 { state.doors[i].closeIn = Self.doorStaysOpen }
        } else if angle != 0, target != (angle > 0 ? 1 : -1) {
          // It cannot get past somebody. After a moment it swings open again, or it could hold them in the corner behind it forever.
          state.doors[i].closeIn = min(state.doors[i].closeIn, 0) - dt
          if state.doors[i].closeIn < -0.5 { swing(i, to: angle > 0 ? 1 : -1) }
        }
      }
      if state.doors[i].angle == 0, state.doors[i].target == 0 { movingDoors.remove(at: k) } else { k += 1 }
    }
  }

  /// A leaf that moves away from somebody goes on although it still touches them. Otherwise it could hold them in a corner forever.
  private func isBlocked(_ k: Int, at next: Float, from angle: Float) -> Bool {
    let d = world.doors[k].position, w = world.doors[k].width * 1.6 + 0.5, h = world.doors[k].height + 2
    return state.players.contains { p in
      let v = p.position - d
      return v.x * v.x + v.z * v.z < w * w && abs(v.y) < h && p.isAlive && p.mode != .aboard
        && collision.doorTouches(index: k, angle: next, feet: p.position, height: p.height, radius: PlayerState.radius)
        && collision.doorGap(index: k, angle: next, feet: p.position, height: p.height) <= collision.doorGap(index: k, angle: angle, feet: p.position, height: p.height)
    }
  }

  private func isOccupied(_ k: Int) -> Bool {
    let d = world.doors[k].position, w = world.doors[k].width / 2 + 0.6
    return state.players.contains { p in
      let v = p.position - d
      return v.x * v.x + v.z * v.z < w * w && abs(v.y) < 2 && p.isAlive
    }
  }
}
