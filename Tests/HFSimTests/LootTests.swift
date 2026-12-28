import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct LootTests {
  static let here = Places.open

  /// Puts something on the ground in front of the first player.
  func lay(_ a: Arena, _ s: ItemStack, _ ahead: Float = 1) {
    a.sim.debugEdit { m in m.items.append(WorldItem(id: m.nextID, stack: s, position: a[0].position + forward(yaw: a[0].yaw) * ahead)); m.nextID += 1 }
  }

  @Test func firstWeaponGoesIntoTheHands() {
    let a = Arena([Self.here])
    lay(a, Arena.gun(.blizzard, .junior))
    #expect(a.sim.interaction(for: a.ids[0]) == .item(id: a.sim.state.items[0].id, stack: Arena.gun(.blizzard, .junior), replacing: nil))
    a.tap(0, .interact)
    #expect(a[0].slots[0] == Arena.gun(.blizzard, .junior) && a.sim.state.items.isEmpty && a[0].action == .equipping)
    #expect(a.events.contains { if case .pickup(_, let s) = $0 { s.kind == .blizzard } else { false } })
    #expect(a.events.contains { if case .equipped(_, .blizzard) = $0 { true } else { false } })
    // The next one goes into an empty slot and leaves the hands alone.
    a.step(60)
    lay(a, Arena.gun(.frostbite))
    a.tap(0, .interact)
    #expect(a[0].slots[1].kind == .frostbite && a[0].action == .ready)
  }

  @Test func holdingTheButtonTakesOnlyOneThing() {
    let a = Arena([Self.here])
    for k in [ItemKind.blizzard, .frostbite, .flurry] { lay(a, Arena.gun(k)) }
    a.hold(0, .interact, 60)
    #expect(a.sim.state.items.count == 2)
  }

  @Test func fullBagsSwap() {
    let a = Arena([Self.here])
    a.give(0, Arena.gun(.blizzard), Arena.gun(.frostbite), Arena.gun(.flurry), ItemStack(.slushBomb, count: 4), ItemStack(.pizzaSlice, count: 1))
    a.input(0) { $0.slot = 1 }
    a.step(30)
    lay(a, Arena.gun(.icicle, .legend))
    if case .item(_, _, let old)? = a.sim.interaction(for: a.ids[0]) { #expect(old?.kind == .frostbite) } else { Issue.record("no prompt") }
    a.tap(0, .interact)
    #expect(a[0].slots[1].kind == .icicle && a.sim.state.items.map(\.stack.kind) == [.frostbite])
    // Stacks fill up, and what does not fit stays.
    a.sim.debugEdit { $0.items = [] }
    lay(a, ItemStack(.pizzaSlice, count: 4))
    a.tap(0, .interact)
    #expect(a[0].slots[4].count == 4 && a.sim.state.items.map(\.stack.count) == [1])
    // With a full stack and no room it is a swap like any other.
    a.sim.debugEdit { $0.items = [] }
    lay(a, ItemStack(.slushBomb, count: 2))
    a.tap(0, .interact)
    #expect(a[0].slots[1] == ItemStack(.slushBomb, count: 2) && a.sim.state.items.map(\.stack.kind) == [.icicle])
  }

  @Test func ammunitionIsPickedUpInPassing() {
    let a = Arena([Self.here])
    lay(a, ItemStack(.slush, count: 28), 4)
    lay(a, ItemStack(.pellets, count: 32), 5)
    a.edit(0) { $0.reserve[0] = Arsenal.ammoLimit[0] - 5 }
    a.input(0) { $0.move = SIMD2(0, 1) }
    a.step(90)
    #expect(a[0].reserve[1] == 28 && a[0].reserve[0] == Arsenal.ammoLimit[0])
    #expect(a.sim.state.items.map(\.stack.count) == [27])
    // Nobody reaches through a wall.
    let b = Arena([Places.inside(0, 0, 0, -1.65)])
    b.sim.debugEdit { $0.items = [WorldItem(id: 900, stack: ItemStack(.slush, count: 28), position: Places.inside(0, 0, 0, -0.95))] }
    b.step(5)
    #expect(b[0].reserve[1] == 0)
    if case .item? = b.sim.interaction(for: b.ids[0]) { Issue.record("offered through a wall") }
  }

  @Test func onlyBetterArmourIsWorn() {
    let a = Arena([Self.here])
    lay(a, LootTable.fullArmor(.parka))
    a.tap(0, .interact)
    #expect(a[0].armor == 65 && a[0].armorKind == .parka)
    lay(a, LootTable.fullArmor(.hoodie))
    #expect(a.sim.interaction(for: a.ids[0]) == nil)
    a.sim.debugEdit { $0.items = []; $0.players[0].armor = 20 }
    lay(a, LootTable.fullArmor(.goaliePads))
    a.tap(0, .interact)
    #expect(a[0].armor == 100 && a.sim.state.items.map(\.stack) == [ItemStack(.parka, rarity: .junior, loaded: 20)])
    // The same kit, but less worn out.
    a.sim.debugEdit { $0.items = []; $0.players[0].armor = 40 }
    lay(a, LootTable.fullArmor(.goaliePads))
    a.tap(0, .interact)
    #expect(a[0].armor == 100)
  }

  @Test func droppingAndPickingUpAgain() {
    let a = Arena([Self.here])
    a.give(0, ItemStack(.blizzard, rarity: .senior, loaded: 11))
    a.tap(0, .drop)
    #expect(a[0].slots[0].isEmpty && a.sim.state.items.count == 1)
    a.step(90)
    let i = a.sim.state.items[0]
    #expect(i.velocity == .zero && abs(i.position.y) < 0.02 && simd_distance(i.position, a[0].position) < 2.5, "\(i)")
    a.input(0) { $0.pitch = -0.8 }
    a.tap(0, .interact)
    #expect(a[0].slots[0] == ItemStack(.blizzard, rarity: .senior, loaded: 11))
    // Against a wall nothing ends up on the other side of it.
    let b = Arena([Places.inside(0, 0, 0, -1.62)])
    b.input(0) { $0.yaw = .pi }
    b.give(0, Arena.gun(.flurry))
    b.tap(0, .drop)
    b.step(120)
    let q = b.sim.state.items[0].position
    #expect(q.z < Places.inside(0, 0, 0, -1.2).z && abs(q.y - Places.sill) < 0.02, "\(q)")
  }

  @Test func containersOpenOnceAndEverythingLandsWithinReach() {
    for kind in UInt8(1)...4 {
      for seed in 1...8 {
        let a = Arena([Places.inside(0, -9.7, 0, 4.5)], seed: UInt64(seed))
        // Where the locker of that room stands.
        let at = Places.inside(0, -11, 0, 4.5)
        a.sim.debugEdit { $0.containers = [ContainerState(id: 500, kind: kind, position: at, yaw: .pi / 2)]; $0.nextID = 501 }
        a.input(0) { $0.yaw = -.pi / 2 }
        a.step(1)
        #expect(a.sim.interaction(for: a.ids[0]) == .container(id: 500, kind: kind))
        a.tap(0, .interact)
        #expect(a.sim.state.containers[0].opened && a.events.contains { if case .containerOpened(500, _) = $0 { true } else { false } })
        let n = a.sim.state.items.count
        #expect(n >= 1)
        a.step(150)
        for i in a.sim.state.items {
          #expect(i.velocity == .zero && simd_distance(i.position, a[0].position) < 4, "\(kind): \(i.stack.kind) at \(i.position)")
          #expect(a.sim.collision.lineOfSight(from: a.head(0), to: i.position + SIMD3(0, 0.2, 0), mask: .all) || i.position.y > 0.3, "\(i.position) is behind something")
        }
        if case .container? = a.sim.interaction(for: a.ids[0]) { Issue.record("it can be opened twice") }
      }
    }
  }

  @Test func theBestThingsLieUnderABed() {
    let a = Arena([Self.here]), at = Self.here + SIMD3(0, 0, -1.1)
    a.sim.debugEdit { $0.containers = [ContainerState(id: 500, kind: ContainerState.bed, position: at, yaw: .pi)]; $0.nextID = 501 }
    // It gives nothing away to somebody who looks elsewhere.
    a.input(0) { $0.yaw = .pi; $0.pitch = -0.8 }
    a.step(1)
    #expect(a.sim.interaction(for: a.ids[0]) == nil)
    a.input(0) { $0.yaw = 0 }
    a.step(1)
    #expect(a.sim.interaction(for: a.ids[0]) == .container(id: 500, kind: ContainerState.bed))
    a.tap(0, .interact)
    let found = a.sim.state.items.map(\.stack)
    #expect(found.count >= 40 && found.allSatisfy { $0.kind.isAmmo || $0.rarity == .legend })
    #expect(Set(found.map(\.kind).filter(\.isWeapon)).count == 8 && found.contains { $0.kind == .goaliePads })
    a.step(150)
    #expect(a.sim.state.items.allSatisfy { $0.velocity == .zero && simd_distance($0.position, at) < 4.5 })
    #expect(a.sim.interaction(for: a.ids[0]) != .container(id: 500, kind: ContainerState.bed))
  }

  @Test func whoIsOutLeavesEverythingBehind() {
    let a = Arena([Self.here, Self.here + SIMD3(20, 0, 0), Self.here + SIMD3(30, 0, 0)])
    a.give(1, Arena.gun(.blizzard, .senior), ItemStack(.pizzaSlice, count: 3), reserve: 7)
    a.edit(1) { $0.armorKind = .parka; $0.armor = 30; $0.health = 1; $0.position.y = 0 }
    a.sim.hurt(1, 500, by: a.ids[0], kind: .blizzard, at: .zero)
    a.step(120)
    let kinds = a.sim.state.items.map(\.stack.kind)
    #expect(Set(kinds) == [.blizzard, .pizzaSlice, .pellets, .slush, .pucks, .icicles, .shirts] && kinds.count == 7, "\(kinds)")
    #expect(a.sim.state.items.allSatisfy { $0.velocity == .zero && simd_distance($0.position, Self.here + SIMD3(20, 0, 0)) < 4 && abs($0.position.y) < 0.02 })
    #expect(a[1].slots.allSatisfy(\.isEmpty) && a[1].reserve == [0, 0, 0, 0, 0] && a[1].armorKind == .none)
    #expect(a.sim.state.items.map(\.id) == a.sim.state.items.map(\.id).sorted())
  }

  @Test func lootIsPlentyVariedAndSeeded() {
    func loot(_ seed: UInt64) -> [WorldItem] {
      var c = MatchConfig()
      c.seed = seed
      let s = Simulation(world: testCampusFor(seed), nav: nil, config: c)
      s.start()
      return s.state.items
    }
    let one = loot(1)
    #expect(one == loot(1) && one != loot(2))
    let kinds = Set((1...6).flatMap { loot($0).map(\.stack.kind) })
    #expect(ItemKind.allCases.allSatisfy { $0 == .none || kinds.contains($0) }, "never found: \(ItemKind.allCases.filter { !kinds.contains($0) })")
    let guns = one.filter { $0.stack.kind.isWeapon }
    #expect(guns.count > 20 && guns.allSatisfy { $0.stack.kind == .hockeyStick || $0.stack.loaded > 0 })
    #expect(one.allSatisfy { $0.position.y > -0.01 })
  }

  /// Better places have better things.
  @Test func tierDecidesAboutRarity() {
    var g = SeededRandom(seed: 5)
    func share(_ tier: Float) -> Float { Float((0..<4000).reduce(0) { n, _ in n + (LootTable.rarity(tier: tier, &g) >= .senior ? 1 : 0) }) / 4000 }
    let poor = share(0.7), average = share(1), rich = share(1.6)
    #expect(poor < average && average < rich && average < 0.15 && rich > 0.2, "\(poor) \(average) \(rich)")
  }

  @Test func supplyCratesComeDownInsideTheNextCircle() throws {
    let a = Arena([Self.here])
    a.sim.debugEdit { $0.supplyTimer = 0.01; $0.storm.nextRadius = 60; $0.storm.nextCenter = SIMD2(20, 40) }
    a.step(2)
    let c = try #require(a.sim.state.containers.first)
    #expect(c.kind == ContainerState.supplyCrate && c.fallSpeed > 0 && c.position.y > 80)
    #expect(simd_distance(SIMD2(c.position.x, c.position.z), SIMD2(20, 40)) < 60)
    a.edit(0) { $0.position = SIMD3(c.position.x + 1.2, 0.1, c.position.z) }
    #expect(a.sim.interaction(for: a.ids[0]) == nil)
    a.step(60 * 15)
    let landed = a.sim.state.containers[0]
    #expect(landed.fallSpeed == 0 && landed.position.y < 0.2 && a.events.contains { if case .supplyLanded = $0 { true } else { false } })
    a.input(0) { $0.yaw = -.pi / 2 }
    a.tap(0, .interact)
    #expect(a.sim.state.items.contains { $0.stack.kind.isWeapon && $0.stack.rarity >= .senior } && a.sim.state.items.contains { $0.stack.kind == .goaliePads })
  }
}

/// Worlds of their own for simulations that run at the same time, because each one moves its doors.
func testCampusFor(_ n: UInt64) -> CampusWorld { .testWorld() }

@Suite struct DoorTests {
  /// Door of the first room in the corridor of building 0: local x = -7.75, z = -1.2, leading north into the room.
  static func room(_ w: CampusWorld) -> Int { w.doors.firstIndex { $0.kind == .single && simd_distance($0.position, Places.inside(0, -7.75, 0, -1.2)) < 0.6 }! }

  @Test func opensAwayFromWhoeverUsesIt() {
    for (z, sign) in [(Float(0), Float(1)), (-2.4, -1)] {
      let a = Arena([Places.inside(0, -7.75, 0, z)]), k = Self.room(a.sim.world)
      a.input(0) { $0.yaw = z == 0 ? 0 : .pi }
      a.step(1)
      #expect(a.sim.interaction(for: a.ids[0]) == .door(id: UInt32(k), open: false))
      a.tap(0, .interact)
      a.step(40)
      #expect(a.sim.state.doors[k].angle == sign && a.sim.collision.doorAngles[k] == sign, "from z \(z): \(a.sim.state.doors[k].angle)")
      #expect(a.events.contains { if case .door(UInt32(k), _, true) = $0 { true } else { false } })
      #expect(a.sim.interaction(for: a.ids[0]) == .door(id: UInt32(k), open: true))
      // It closes again by itself.
      a.step(60 * 8)
      #expect(a.sim.state.doors[k].angle == 0 && a.events.contains { if case .door(UInt32(k), _, false) = $0 { true } else { false } })
    }
  }

  @Test func letsPeopleThroughAtARunWhileItOpens() {
    let a = Arena([Places.inside(0, -7.75, 0, 0.4)])
    a.input(0) { $0.move = SIMD2(0, 1) }
    a.step(8)
    a.tap(0, .interact)
    a.step(70)
    #expect(a[0].position.z < Places.inside(0, 0, 0, -3).z, "stuck at \(a[0].position)")
  }

  /// A closing door stops at whoever stands in its way, on either side, and never ends up inside them.
  @Test func neverCrushesAnybody() {
    var g = SeededRandom(seed: 8)
    for _ in 0..<60 {
      let a = Arena([Places.inside(0, -7.75, 0, 0), Places.inside(0, -7.75 + g.float(-0.5, 0.5), 0, -1.2 + g.float(-1.3, 0.4))]), k = Self.room(a.sim.world)
      a.input(0) { $0.yaw = 0 }
      if a.sim.collision.overlapsCapsule(feet: a[1].position, height: 1.8, radius: 0.33) { continue }
      a.tap(0, .interact)
      a.input(1) { $0.yaw = g.float(-3, 3); $0.move = SIMD2(0, g.chance(0.5) ? 1 : 0) }
      for t in 0..<700 {
        if t == 60 || t == 200 { a.input(0) { $0.buttons.formSymmetricDifference(.interact) } }
        a.step()
        #expect(!a.sim.collision.doorTouches(index: k, angle: a.sim.state.doors[k].angle, feet: a[1].position, height: 1.8, radius: 0.29), "tick \(t), angle \(a.sim.state.doors[k].angle), at \(a[1].position)")
      }
    }
  }

  @Test func waitsWhileSomebodyStandsInIt() {
    let a = Arena([Places.inside(0, -7.75, 0, 0.3)]), k = Self.room(a.sim.world)
    a.tap(0, .interact)
    a.step(30)
    a.edit(0) { $0.position = Places.inside(0, -7.75, 0, -1.2) }
    a.step(60 * 12)
    #expect(abs(a.sim.state.doors[k].angle) == 1)
    a.edit(0) { $0.position = Places.inside(0, 3, 0, 0) }
    a.step(120)
    #expect(a.sim.state.doors[k].angle == 0)
  }

  @Test func slidingDoorsOpenByThemselves() {
    let a = Arena([Places.inside(0, 7, 0, 0)]), k = a.sim.world.doors.firstIndex { $0.kind == .sliding && simd_distance($0.position, Places.inside(0, 11.9, 0, 0)) < 1 }!
    a.input(0) { $0.yaw = .pi / 2; $0.move = SIMD2(0, 1); $0.buttons = .sprint }
    a.step(90)
    #expect(a[0].position.x > Places.inside(0, 13.5, 0, 0).x, "stopped at \(a[0].position)")
    a.step(240)
    #expect(a.sim.state.doors[k].angle == 0)
  }
}
