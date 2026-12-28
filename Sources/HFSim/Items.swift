import HFCore
import HFWorld
import simd

/// Where something goes that is picked up.
enum Bag {
  enum Place: Equatable {
    /// So many rounds still fit into the pocket.
    case ammo(Int)
    case wear
    /// On top of what the slot holds already.
    case stack(slot: Int)
    case empty(slot: Int)
    case swap(slot: Int)
  }

  /// nil when it would be of no use.
  static func place(for s: ItemStack, in p: PlayerState) -> Place? {
    let k = s.kind
    if k == .none { return nil }
    if k.isAmmo {
      let a = Int(k.rawValue) - 50, n = min(s.count, Arsenal.ammoLimit[a] - p.reserve[a])
      return n > 0 ? .ammo(n) : nil
    }
    if k.isArmor {
      // Better kit, or the same with more left in it.
      return k.rawValue > p.armorKind.rawValue || p.armorKind == .none || (k == p.armorKind && Float(s.loaded) > p.armor + 0.5) ? .wear : nil
    }
    let limit = Arsenal.stackLimit(k)
    if limit > 1, let i = p.slots.firstIndex(where: { $0.kind == k && $0.count < limit }) { return .stack(slot: i) }
    let active = Int(p.activeSlot)
    if active < p.slots.count, p.slots[active].isEmpty { return .empty(slot: active) }
    if let i = p.slots.firstIndex(where: \.isEmpty) { return .empty(slot: i) }
    return .swap(slot: min(active, p.slots.count - 1))
  }
}

extension Simulation {
  func takeID() -> UInt32 {
    defer { state.nextID += 1 }
    return state.nextID
  }

  // MARK: Loot at the start

  func placeLoot() {
    withRandom { g in
      for s in world.lootSpots {
        guard s.kind == .floor else {
          state.containers.append(ContainerState(id: takeID(), kind: s.kind.rawValue, position: s.position, yaw: s.yaw))
          continue
        }
        guard g.chance(LootTable.chance(tier: s.tier)) else { continue }
        for (k, stack) in LootTable.floor(tier: s.tier, &g).enumerated() {
          var p = s.position
          if k > 0 {
            // Ammunition lies beside its weapon, if there is room.
            let a = s.yaw + Float(k) * 2.2, q = p + SIMD3(sin(a), 0, cos(a)) * 0.42
            if collision.lineOfSight(from: p + SIMD3(0, 0.2, 0), to: q + SIMD3(0, 0.2, 0), mask: .all), let h = collision.ground(below: q, lift: 0.2), abs(h.position.y - p.y) < 0.1 { p = h.position }
          }
          state.items.append(item(stack, at: p, yaw: g.float(-.pi, .pi)))
        }
      }
    }
    itemGrid.isStale = true
  }

  private func item(_ s: ItemStack, at p: SIMD3<Float>, yaw: Float, velocity: SIMD3<Float> = .zero) -> WorldItem {
    var i = WorldItem(id: takeID(), stack: s, position: p)
    i.yaw = yaw
    i.velocity = velocity
    return i
  }

  func toss(_ s: ItemStack, from p: SIMD3<Float>, velocity v: SIMD3<Float>, yaw: Float) {
    let i = item(s, at: p, yaw: yaw, velocity: v)
    state.items.append(i)
    movingItems.append(i.id)
    itemGrid.isStale = true
  }

  private func removeItem(_ k: Int) {
    state.items.remove(at: k)
    itemGrid.isStale = true
  }

  // MARK: Taking and dropping

  func pickUp(_ i: Int, item k: Int) {
    let item = state.items[k], s = item.stack, id = state.players[i].id
    guard let place = Bag.place(for: s, in: state.players[i]) else { return }
    var taken = s, left: ItemStack?, active = false
    switch place {
    case .ammo(let n):
      state.players[i].reserve[Int(s.kind.rawValue) - 50] += n
      taken.count = n
      if n < s.count { left = s; left!.count -= n }
    case .wear:
      let old = state.players[i].armorKind, points = state.players[i].armor
      if old != .none, points >= 1 { left = ItemStack(old, rarity: LootTable.fullArmor(old).rarity, loaded: Int(points)) }
      state.players[i].armorKind = s.kind
      state.players[i].armor = Float(s.loaded)
    case .stack(let slot):
      let n = min(s.count, Arsenal.stackLimit(s.kind) - state.players[i].slots[slot].count)
      state.players[i].slots[slot].count += n
      taken.count = n
      if n < s.count {
        var more = s
        more.count -= n
        if let free = state.players[i].slots.firstIndex(where: \.isEmpty) {
          state.players[i].slots[free] = more
          taken.count = s.count
          active = free == Int(state.players[i].activeSlot)
        } else { left = more }
      }
    case .empty(let slot):
      state.players[i].slots[slot] = s
      active = slot == Int(state.players[i].activeSlot)
    case .swap(let slot):
      left = state.players[i].slots[slot]
      state.players[i].slots[slot] = s
      active = slot == Int(state.players[i].activeSlot)
    }
    events.append(.pickup(player: id, stack: taken))
    switch (place, left) {
    case (.ammo, let l?), (.stack, let l?): state.items[k].stack = l
    case (_, let l?):
      // What was carried until now lies where the new thing was.
      removeItem(k)
      events.append(.dropped(player: id, stack: l, position: item.position))
      state.items.append(self.item(l, at: item.position, yaw: item.yaw))
    case (_, nil): removeItem(k)
    }
    if active { equip(i) }
  }

  private func equip(_ i: Int) {
    var out = WeaponOutput()
    WeaponMotor.cancel(&state.players[i], &out)
    WeaponMotor.equip(&state.players[i], &out)
    events.append(.equipped(player: state.players[i].id, kind: out.kind))
  }

  func dropActiveItem(_ i: Int) {
    let slot = Int(state.players[i].activeSlot)
    guard isLive, slot < state.players[i].slots.count, !state.players[i].slots[slot].isEmpty else { return }
    let p = state.players[i], s = p.slots[slot], f = forward(yaw: p.yaw), chest = p.position + SIMD3(0, p.eyeHeight - 0.5, 0)
    state.players[i].slots[slot] = .empty
    let free = collision.sphereCast(from: chest, direction: f, radius: 0.12, maxDistance: 0.5) == nil
    let from = chest + f * (free ? 0.5 : 0)
    // Near enough to change one's mind.
    toss(s, from: from, velocity: f * (free ? 1.7 : 0) + SIMD3(p.velocity.x, 1.4, p.velocity.z), yaw: p.yaw)
    events.append(.dropped(player: p.id, stack: s, position: from))
    equip(i)
  }

  /// Everything somebody carried flies out in a ring.
  func dropEverything(_ i: Int) {
    let p = state.players[i]
    var all = p.slots.filter { !$0.isEmpty }
    if p.armorKind != .none, p.armor >= 1 { all.append(ItemStack(p.armorKind, rarity: LootTable.fullArmor(p.armorKind).rarity, loaded: Int(p.armor))) }
    for a in p.reserve.indices where p.reserve[a] > 0 { all.append(ItemStack(ItemKind(rawValue: UInt8(50 + a))!, count: p.reserve[a])) }
    state.players[i].slots = [ItemStack](repeating: .empty, count: PlayerState.slotCount)
    state.players[i].reserve = [0, 0, 0, 0, 0]
    state.players[i].armor = 0
    state.players[i].armorKind = .none
    let turn = withRandom { $0.float(0, 2 * .pi) }
    for (k, s) in all.enumerated() {
      let a = turn + Float(k) * 2 * .pi / Float(all.count), r = 1.3 + 0.5 * Float(k % 3)
      toss(s, from: p.position + SIMD3(0, 0.9, 0), velocity: SIMD3(sin(a) * r, 2.6, cos(a) * r), yaw: a)
    }
  }

  /// Ammunition is picked up in passing.
  func collectAmmo(_ i: Int) {
    guard isLive else { return }
    if itemGrid.isStale { itemGrid.rebuild(state.items.count) { state.items[$0].position } }
    let p = state.players[i].position
    var found = -1, nearest: Float = 1.2 * 1.2
    itemGrid.visit(near: p, radius: 1.2) { k in
      guard state.items[k].stack.kind.isAmmo, state.items[k].velocity == .zero else { return }
      let v = state.items[k].position - p, d = v.x * v.x + v.z * v.z
      guard v.y > -0.7, v.y < 1.5, d < nearest else { return }
      let a = Int(state.items[k].stack.kind.rawValue) - 50
      guard state.players[i].reserve[a] < Arsenal.ammoLimit[a] else { return }
      nearest = d
      found = k
    }
    guard found >= 0, collision.lineOfSight(from: p + SIMD3(0, 0.9, 0), to: state.items[found].position + SIMD3(0, 0.15, 0), mask: .all) else { return }
    pickUp(i, item: found)
  }

  func interact(_ i: Int) {
    switch Interactions.target(for: state.players[i], in: state, world: world) {
    case .item(let id, _, _): if let k = state.items.index(ofID: id) { pickUp(i, item: k) }
    case .container(let id, _): if let k = state.containers.index(ofID: id) { open(k, by: i) }
    case .door(let id, _): useDoor(Int(id), by: i)
    case .callElevator(let id, let stop, _): callLift(Int(id), to: world.elevators[Int(id)].stops.firstIndex { $0.name == stop } ?? 0, inside: false)
    case .rideElevator: state.players[i].liftTap = true
    case nil: break
    }
  }

  // MARK: Containers

  private func open(_ k: Int, by i: Int) {
    let c = state.containers[k]
    state.containers[k].opened = true
    events.append(.containerOpened(id: c.id, position: c.position))
    if c.kind == ContainerState.bed { emptyBed(c); return }
    // Things fly towards whoever opens it, where there is certainly room.
    let to = state.players[i].position - c.position, l = simd_length(SIMD2(to.x, to.z))
    let d = l > 0.1 ? SIMD3(to.x / l, 0, to.z / l) : forward(yaw: c.yaw), from = c.position + d * min(0.5, l * 0.5) + SIMD3(0, 0.95, 0)
    withRandom { g in
      let all = LootTable.contents(of: c.kind, tier: world.manifest.lootTier(at: c.position), &g)
      for (n, s) in all.enumerated() {
        let side = (Float(n) - Float(all.count - 1) / 2) * 0.75, r = SIMD3(-d.z, 0, d.x)
        toss(s, from: from, velocity: d * g.float(1.1, 1.7) + r * side + SIMD3(0, 2.4, 0), yaw: g.float(-.pi, .pi))
      }
    }
  }

  /// Everything pours out from under the open side of a bed and covers the floor beside it.
  private func emptyBed(_ c: ContainerState) {
    let out = forward(yaw: c.yaw), along = right(yaw: c.yaw), edge = c.position + out * 0.65 + SIMD3(0, 0.3, 0)
    // How far the floor goes on towards the head and the foot of the bed.
    func room(_ d: SIMD3<Float>) -> Float { max((collision.sphereCast(from: edge + out * 0.4, direction: d, radius: 0.2, maxDistance: 3.4)?.distance ?? 3.4) - 0.15, 0.6) }
    let low = -room(-along), high = room(along), all = LootTable.hoard, rows = 4, columns = (all.count + rows - 1) / rows
    var places = (0..<rows * columns).map { SIMD2(low + (high - low) * (Float($0 / rows) + 0.5) / Float(columns), 0.15 + 0.36 * Float($0 % rows)) }
    // The best things stay closest to the bed.
    places.sort { simd_length_squared($0) < simd_length_squared($1) }
    withRandom { g in
      for (s, p) in zip(all, places) {
        let start = simd_clamp(p.x, -0.8, 0.8), from = edge + along * start, up = g.float(2.2, 3), time = (up + (up * up + 28 * 0.3).squareRoot()) / 14
        let way = along * (p.x - start + g.float(-0.06, 0.06)) + out * (p.y + g.float(-0.06, 0.06))
        toss(s, from: from, velocity: way / time + SIMD3(0, up, 0), yaw: g.float(-.pi, .pi))
      }
    }
  }

  /// Now and then a crate with excellent things comes down inside the next circle.
  func callSupplyCrate(_ dt: Float) {
    state.supplyTimer -= dt
    guard state.supplyTimer <= 0, state.storm.stage < 6 else { return }
    state.supplyTimer = 110 / config.stormPace
    guard let p = openGround(around: state.storm.nextCenter, radius: max(state.storm.nextRadius * 0.85, 10)) else { return }
    var c = ContainerState(id: takeID(), kind: ContainerState.supplyCrate, position: p + SIMD3(0, 95, 0), yaw: withRandom { $0.float(-.pi, .pi) })
    c.fallSpeed = 7
    state.containers.append(c)
    fallingCrates.append(c.id)
    events.append(.supplyIncoming(id: c.id, position: p))
  }

  // MARK: Falling things

  func moveItems(_ dt: Float) {
    fallingCrates.removeAll { id in
      guard let k = state.containers.index(ofID: id) else { return true }
      let p = state.containers[k].position, step = state.containers[k].fallSpeed * dt
      guard let h = collision.raycast(from: p + SIMD3(0, 0.2, 0), direction: SIMD3(0, -1, 0), maxDistance: step + 0.2) else {
        state.containers[k].position.y -= step
        return p.y < collision.bounds.min.y - 20
      }
      state.containers[k].position = h.position
      state.containers[k].fallSpeed = 0
      events.append(.supplyLanded(id: id, position: h.position))
      return true
    }
    guard !movingItems.isEmpty else { return }
    itemGrid.isStale = true
    movingItems.removeAll { id in
      guard let k = state.items.index(ofID: id) else { return true }
      return fall(k, dt)
    }
    state.items.removeAll { $0.position.y < collision.bounds.min.y - 10 }
  }

  /// Moves one item and returns true once it lies still.
  private func fall(_ k: Int, _ dt: Float) -> Bool {
    let radius: Float = 0.1, lift = SIMD3<Float>(0, radius, 0)
    var p = state.items[k].position + lift, v = state.items[k].velocity
    let step = v * dt - SIMD3(0, 7 * dt * dt, 0), l = simd_length(step)
    v.y -= 14 * dt
    var done = false
    if let h = collision.sphereCast(from: p, direction: step, radius: radius, maxDistance: l) {
      p = h.position + h.normal * 0.004
      if h.normal.y > 0.6 || (h.distance < 1e-3 && h.normal.y > 0.15) {
        done = true
        if let g = collision.ground(below: p, lift: 0), p.y - g.position.y < 0.5 { p = g.position + lift }
      } else {
        let into = simd_dot(v, h.normal)
        v = (v - h.normal * into * 1.3) * 0.8
      }
    } else { p += step }
    state.items[k].position = p - lift
    state.items[k].velocity = done ? .zero : v
    return done || p.y < collision.bounds.min.y - 10
  }
}
