import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct HitBodyTests {
  @Test func raysMeetTheRightPart() {
    var p = Pose()
    p.mode = .grounded
    func part(_ y: Float, _ p: Pose) -> HitBody.Part? { HitBody(p).raycast(from: SIMD3(0, y, -10), direction: SIMD3(0, 0, 1), maxDistance: 50)?.part }
    #expect(part(1.68, p) == .head && part(1.2, p) == .torso && part(0.4, p) == .legs && part(1.9, p) == nil)
    p.crouch = 1
    #expect(part(1.68, p) == nil && part(1.1, p) == .head && part(0.75, p) == .torso && part(0.3, p) == .legs)
    p.mode = .skydiving
    #expect(HitBody(p).raycast(from: SIMD3(0, 1.1, -10), direction: SIMD3(0, 0, 1), maxDistance: 50)?.part == .head)
    #expect(HitBody(p).raycast(from: SIMD3(0, 1, 10), direction: SIMD3(0, 0, -1), maxDistance: 50)?.part == .legs)
  }

  /// Compared with stepping along the ray. Rays that only graze a body may disagree.
  @Test func distancesAgreeWithBruteForce() {
    var g = SeededRandom(seed: 3), hits = 0, grazing = 0
    for _ in 0..<3000 {
      var p = Pose()
      p.mode = g.chance(0.3) ? .skydiving : .grounded
      p.crouch = g.float()
      p.yaw = g.float(-3, 3)
      let b = HitBody(p), o = SIMD3(g.float(-3, 3), g.float(0, 2), g.float(-3, 3)), d = simd_normalize(SIMD3(g.float(-1, 1), g.float(0.3, 1.5), g.float(-1, 1)) - o)
      let h = b.raycast(from: o, direction: d, maxDistance: 8)?.distance
      var slow: Float?, t: Float = 0
      while t < 8 { let c = b.closest(to: o + d * t).distance; if c == 0 { slow = t; break }; t += max(c * 0.9, 1e-3) }
      switch (h, slow) {
      case (nil, nil): break
      case (let h?, let s?) where abs(h - s) < 0.01: hits += 1
      default: grazing += 1
      }
    }
    #expect(hits > 500 && grazing < 8, "\(hits) agree, \(grazing) do not")
  }
}

@Suite struct CombatTests {
  static let here = Places.open

  /// Two people on open ground, the second one straight ahead of the first.
  func duel(_ distance: Float, _ gun: ItemStack, reserve: Int = 40) -> Arena {
    let a = Arena([Self.here, Self.here - SIMD3(0, 0, distance)])
    a.give(0, gun, reserve: reserve)
    a.look(0, at: a.chest(1))
    a.hold(0, .aim, 70)
    a.look(0, at: a.chest(1))
    a.step(2)
    a.events = []
    return a
  }

  @Test func everyGunHurtsAtItsRange() {
    for (k, distance) in [(ItemKind.frostbite, Float(12)), (.flurry, 7), (.blizzard, 30), (.snowblower, 4), (.slapshot, 30), (.icicle, 60)] {
      let a = duel(distance, Arena.gun(k)), w = Arsenal.weapon(k)
      a.hold(0, .fire, 1)
      a.release(0, .fire, 60)
      let hits = a.damage(to: 1)
      #expect(hits.count == 1, "\(k): \(hits.count) hits")
      // A puck or an icicle may drop to the legs or stay on the chest.
      let most = w.damage * Float(w.pellets) * 1.01, least = w.damage * Float(w.pellets) * w.legFactor * (k == .snowblower ? 0.4 : 0.99)
      #expect(hits.first.map { $0.amount <= most && $0.amount >= least } == true, "\(k): \(String(describing: hits.first?.amount)) of \(w.damage)")
      #expect(abs(a[1].health - (100 - (hits.first?.amount ?? 0))) < 0.01)
      #expect(a[0].damageDealt == hits.first?.amount)
      #expect(a.events.count { if case .shot(_, k, _, _) = $0 { true } else { false } } == 1)
    }
  }

  @Test func headshotsHurtMoreAndLegsLess() {
    for (point, factor, head) in [(Float(1.66), Float(1.5), true), (1.15, 1, false), (0.35, 0.8, false)] {
      let a = duel(20, Arena.gun(.blizzard))
      a.look(0, at: a[1].position + SIMD3(0, point, 0))
      a.step(2)
      a.hold(0, .fire, 1)
      a.release(0, .fire, 5)
      let h = a.damage(to: 1)
      #expect(h.count == 1 && h[0].head == head && abs(h[0].amount - 13 * factor) < 0.01, "\(h)")
    }
  }

  /// The numbers in the table hold in a real match, with spread, recoil that is held down, and somebody who strafes.
  @Test func realFightAtMediumRange() {
    var times: [Float] = []
    for seed in 1...12 {
      let a = Arena([Self.here, Self.here - SIMD3(0, 0, 28)], seed: UInt64(seed))
      a.give(0, Arena.gun(.blizzard), reserve: 100)
      a.edit(1) { $0.armorKind = .hoodie; $0.armor = 35 }
      a.hold(0, .aim, 60)
      a.events = []
      var first: UInt32?, last: UInt32 = 0
      a.input(0) { $0.buttons.insert(.fire) }
      for t in 0..<400 where a[1].isAlive {
        a.input(1) { $0.move = SIMD2(t / 40 % 2 == 0 ? 0.6 : -0.6, 0) }
        a.look(0, at: a.chest(1))
        a.step()
        if first == nil, !a.damage(to: 1).isEmpty { first = a.sim.state.tick }
        last = a.sim.state.tick
      }
      #expect(!a[1].isAlive)
      times.append(Float(last - (first ?? 0)) / 60)
    }
    let mean = times.reduce(0, +) / Float(times.count)
    #expect(mean > 1.2 && mean < 2.2, "\(mean) s on average: \(times)")
  }

  @Test func armourTakesTheDamageFirst() {
    let a = duel(15, Arena.gun(.blizzard))
    a.edit(1) { $0.armorKind = .hoodie; $0.armor = 35 }
    a.input(0) { $0.buttons.insert(.fire) }
    while a[1].armor > 0 { a.look(0, at: a.chest(1)); a.step() }
    #expect(a[1].health > 90 && a.events.contains { if case .armorBroken = $0 { true } else { false } })
    #expect(a.damage(to: 1).allSatisfy(\.armor) && a[1].armorKind == .hoodie)
  }

  @Test func wallsStopShotsAndGlassWeakensThem() {
    // Through a window of the first building: room windows are at local x = -8, 0, 8 in the outer walls at z = +-7.875.
    let inside = Places.inside(0, 0, 0, -6.2), outside = Places.inside(0, 0, 0, -14) - SIMD3(0, Places.sill, 0)
    let a = Arena([outside, inside])
    a.give(0, Arena.gun(.blizzard))
    a.look(0, at: a.chest(1) + SIMD3(0, 0.2, 0))
    a.hold(0, .aim, 70)
    a.look(0, at: a.chest(1) + SIMD3(0, 0.2, 0))
    a.step(2)
    a.events = []
    a.hold(0, .fire, 1)
    a.release(0, .fire, 5)
    #expect(a.damage(to: 1).map(\.amount) == [13 * 0.8], "\(a.damage(to: 1))")
    #expect(a.events.contains { if case .impact(_, _, .glass, .blizzard) = $0 { true } else { false } })
    // One step to the side there is brick.
    a.edit(1) { $0.position = Places.inside(0, 2.2, 0, -6.2) }
    a.look(0, at: a.chest(1))
    a.step(2)
    a.events = []
    a.hold(0, .fire, 1)
    a.release(0, .fire, 5)
    #expect(a.damage(to: 1).isEmpty)
    #expect(a.events.contains { if case .impact(_, _, .brick, .blizzard) = $0 { true } else { false } })
  }

  @Test func pucksBounceOnceAroundACorner() throws {
    // Fired at an angle at the outer wall of a building, whose face is at z = -53.
    let a = Arena([SIMD3(-6, 0, -66), SIMD3(60, 0, 60)])
    a.give(0, Arena.gun(.slapshot))
    a.hold(0, .aim, 70)
    a.look(0, at: SIMD3(-1, 1.6, -53))
    a.step(2)
    func fire() { a.events = []; a.hold(0, .fire, 1); a.release(0, .fire, 1) }
    fire()
    var way: [SIMD3<Float>] = []
    a.step(40) { if let q = a.sim.state.projectiles.first, q.bounces == 1 { way.append(q.position) } }
    #expect(a.events.contains { if case .impact(_, _, .brick, .slapshot) = $0 { true } else { false } })
    // Somebody stands where it came past.
    let there = try #require(way.min { abs($0.z + 66) < abs($1.z + 66) })
    #expect(there.x > 2 && abs(there.z + 66) < 1)
    a.edit(1) { $0.position = SIMD3(there.x, 0, there.z) }
    fire()
    a.step(40)
    let hits = a.damage(to: 1)
    #expect(hits.count == 1 && hits[0].amount < 35 * 0.71 * 1.5 && hits[0].amount > 35 * 0.69 * 0.8, "\(hits)")
    #expect(a.sim.state.projectiles.isEmpty)
  }

  @Test func iciclesGoThroughPeople() {
    let a = Arena([Self.here, Self.here - SIMD3(0, 0, 15), Self.here - SIMD3(0, 0, 20)])
    a.give(0, Arena.gun(.icicle))
    let q = (a.chest(1) + a.chest(2)) / 2
    a.look(0, at: q)
    a.hold(0, .aim, 90)
    a.look(0, at: q)
    a.step(2)
    a.events = []
    a.hold(0, .fire, 1)
    a.release(0, .fire, 30)
    let first = a.damage(to: 1).map(\.amount), second = a.damage(to: 2).map(\.amount)
    #expect(first.count == 1 && second.count == 1, "\(first) \(second)")
    #expect(second.first.map { $0 <= 80 * 0.75 * 1.01 } == true)
  }

  @Test func bundlesBurstAndThrowPeopleAbout() {
    let a = duel(12, Arena.gun(.teeCannon))
    a.hold(0, .fire, 1)
    a.release(0, .fire, 40)
    #expect(a.damage(to: 1).reduce(0) { $0 + $1.amount } > 40, "\(a.damage(to: 1))")
    #expect(a.events.contains { if case .explosion(_, .teeCannon, let r) = $0 { r > 3 } else { false } })
    #expect(simd_distance(a[1].position, Self.here - SIMD3(0, 0, 12)) > 1.5, "nobody moved: \(a[1].position)")
    // At one's own feet it is a big jump, and costs some health.
    let b = Arena([Self.here])
    b.give(0, Arena.gun(.teeCannon))
    b.input(0) { $0.pitch = radians(-80) }
    b.step(60)
    b.events = []
    b.hold(0, .fire, 1)
    var top: Float = 0
    b.step(70) { top = max(top, b[0].position.y) }
    #expect(top > 1.5 && top < 6, "\(top) m")
    #expect(b[0].health < 85 && b[0].health > 55, "\(b[0].health)")
  }

  @Test func wallsProtectFromBlasts() {
    let a = Arena([Places.inside(0, 0, 0, -4.4), Places.inside(0, 0, 0, 0)])
    let q = SIMD3<Float>(0, 1, 0) + Places.inside(0, 0.4, 0, -1.8)
    a.sim.debugEdit { s in
      var p = Projectile(id: 900, kind: .slushBomb, owner: .none, position: q, velocity: SIMD3(0, -1, 0))
      p.fuse = 0.001
      s.projectiles = [p]
      s.nextID = 901
    }
    a.step(2)
    #expect(a.damage(to: 0).count == 1 && a.damage(to: 1).isEmpty, "\(a.events)")
    #expect(a[0].motor.slow > 3 && a[1].motor.slow == 0)
  }

  @Test func slushBombSlows() {
    let a = Arena([Self.here, Self.here - SIMD3(0, 0, 10)])
    a.give(0, ItemStack(.slushBomb, count: 2))
    a.input(1) { $0.move = SIMD2(1, 0) }
    a.look(0, at: a[1].position + SIMD3(0.8, 0.5, 0))
    a.step(20)
    a.hold(0, .fire, 20)
    a.release(0, .fire, 1)
    #expect(a.events.contains { if case .thrown(_, .slushBomb, _) = $0 { true } else { false } } && a.sim.state.projectiles.count == 1)
    a.edit(1) { $0.position = Self.here - SIMD3(0, 0, 10) }
    a.input(1) { $0.move = .zero }
    a.step(80)
    #expect(a.sim.state.projectiles.isEmpty && a.events.contains { if case .explosion(_, .slushBomb, _) = $0 { true } else { false } })
    #expect(!a.damage(to: 1).isEmpty && a[1].motor.slow > 1, "\(a[1].position) \(a.events.suffix(4))")
    a.input(1) { $0.move = SIMD2(0, 1); $0.buttons = .sprint }
    a.step(30)
    #expect(simd_length(a[1].velocity) < 4)
  }

  @Test func steamHidesAndToysSqueak() throws {
    let a = Arena([Self.here, Self.here - SIMD3(0, 0, 26)])
    a.give(0, ItemStack(.steamCan, count: 1), ItemStack(.squeakyToy, count: 1))
    #expect(a.sim.canSee(from: a.head(0), to: a.head(1)))
    // Pressed while it is still being drawn.
    a.input(0) { $0.pitch = radians(-6) }
    a.hold(0, .fire, 40)
    a.release(0, .fire, 1)
    var opened: UInt32 = 0
    for _ in 0..<300 where opened == 0 { a.step(); if a.sim.state.projectiles.first?.resting == true { opened = a.sim.state.tick } }
    #expect(opened > 0)
    a.step(60)
    let cloud = try #require(a.sim.state.projectiles.first)
    #expect(cloud.steamRadius > 4 && abs(cloud.position.y) < 0.2 && cloud.position.z < 50 && cloud.position.z > 38, "\(cloud)")
    #expect(!a.sim.canSee(from: a.head(0), to: a.head(1)))
    #expect(a.sim.canSee(from: a.head(0) + SIMD3(12, 0, 0), to: a.head(1) + SIMD3(12, 0, 0)))
    a.step(11 * 60)
    #expect(a.sim.state.projectiles.isEmpty && a.sim.canSee(from: a.head(0), to: a.head(1)))
    a.input(0) { $0.slot = 1 }
    a.step(30)
    a.hold(0, .fire, 20)
    a.release(0, .fire, 1)
    a.events = []
    a.step(12 * 60)
    let squeaks = a.events.count { if case .noise(_, .squeakyToy) = $0 { true } else { false } }
    #expect(squeaks >= 8 && squeaks <= 11, "\(squeaks)")
    #expect(a.sim.state.projectiles.isEmpty)
  }

  @Test func throwablesBounceOffPeopleOnceAndFallDown() throws {
    let a = Arena([Self.here, Self.here - SIMD3(0, 0, 8)])
    a.give(0, ItemStack(.squeakyToy, count: 1))
    a.look(0, at: a.chest(1) - SIMD3(0, 1, 0))
    a.hold(0, .fire, 40)
    a.release(0, .fire, 200)
    let toy = try #require(a.sim.state.projectiles.first)
    #expect(toy.resting && toy.position.y < 0.15 && toy.lastHit == a.ids[1] && abs(toy.position.z - a[1].position.z) < 3, "\(toy)")
    #expect(a.damage(to: 1).isEmpty)
  }

  @Test func arcShowsWhereAThrowLands() {
    let a = Arena([Self.here])
    a.give(0, ItemStack(.slushBomb, count: 1))
    a.hold(0, .fire, 30)
    let end = Ballistics.arc(.slushBomb, by: a[0], world: a.sim.collision, points: 80).last!
    a.release(0, .fire, 1)
    a.events = []
    a.step(200)
    let burst = a.events.compactMap { if case .explosion(let p, _, _) = $0 { p } else { nil } }.first
    #expect(burst != nil && simd_distance(burst!, end) < 0.6, "\(String(describing: burst)) and \(end)")
  }

  @Test func meleeHitsWhatIsInFront() {
    // One in front, one behind, one behind a wall.
    let a = Arena([Self.here, Self.here - SIMD3(0, 0, 1.4), Self.here + SIMD3(0, 0, 1.4)])
    a.input(0) { $0.slot = 5 }
    a.step(20)
    a.hold(0, .fire, 12)
    a.release(0, .fire, 1)
    #expect(a.damage(to: 1).map(\.amount) == [21] && a.damage(to: 2).isEmpty)
    #expect(a.events.contains { if case .melee(_, true) = $0 { true } else { false } })
    // The stick gets several at once, but no more than three.
    let b = Arena([Self.here] + (0..<5).map { Self.here + SIMD3(Float($0) * 0.5 - 1, 0, -1.6) })
    b.give(0, ItemStack(.hockeyStick, rarity: .sophomore))
    b.step(30)
    b.hold(0, .fire, 14)
    #expect((1...5).reduce(0) { $0 + b.damage(to: $1).count } == 3)
    #expect((1...5).contains { b[$0].velocity.z < -3 || b[$0].position.z < Self.here.z - 1.9 }, "nobody was pushed")
    // Too far.
    let c = Arena([Self.here, Self.here - SIMD3(0, 0, 4)])
    c.hold(0, .melee, 20)
    #expect(c.damage(to: 1).isEmpty && c.events.contains { if case .melee(_, false) = $0 { true } else { false } })
  }

  @Test func shotsAreJudgedByWhatTheShooterSaw() {
    // Somebody runs across at 5.2 m/s. A player whose picture is 12 ticks old aims at where they were.
    for (delay, hits) in [(Float(0), false), (12, true)] {
      let a = duel(20, Arena.gun(.icicle))
      a.input(1) { $0.move = SIMD2(1, 0) }
      a.step(40)
      // 12 ticks ago, and a lead for the flight of 6 ticks, in which the picture catches up by a quarter.
      let seen = a.sim.pose(of: a.ids[1], ticksAgo: 12 - 1 - 7.5)!
      a.look(0, at: seen.position + SIMD3(0, 1.15, 0))
      a.input(0) { $0.viewDelay = delay }
      a.hold(0, .fire, 1)
      a.release(0, .fire, 10)
      #expect(!a.damage(to: 1).isEmpty == hits, "delay \(delay)")
    }
    for (delay, hits) in [(Float(0), false), (11, true)] {
      let a = duel(20, Arena.gun(.blizzard))
      a.input(1) { $0.move = SIMD2(1, 0) }
      a.step(40)
      a.look(0, at: a.sim.pose(of: a.ids[1], ticksAgo: 10)!.position + SIMD3(0, 1.15, 0))
      a.input(0) { $0.viewDelay = delay }
      a.hold(0, .fire, 1)
      #expect(!a.damage(to: 1).isEmpty == hits, "delay \(delay)")
    }
  }

  @Test func historyIsLimitedAndSurvivesNonsense() {
    let a = Arena([Self.here])
    a.input(0) { $0.move = SIMD2(1, 0) }
    a.step(60)
    let id = a.ids[0], oldest = a.sim.pose(of: id, ticksAgo: 31)!
    #expect(a.sim.pose(of: id, ticksAgo: 500) == oldest && a.sim.pose(of: id, ticksAgo: .nan)!.position == a[0].position)
    #expect(a.sim.pose(of: id, ticksAgo: 0)!.position == a[0].position)
    let between = a.sim.pose(of: id, ticksAgo: 1.5)!.position.x, one = a.sim.pose(of: id, ticksAgo: 1)!.position.x, two = a.sim.pose(of: id, ticksAgo: 2)!.position.x
    #expect(between < one && between > two)
    #expect(a.sim.pose(of: PlayerID(rawValue: 77), ticksAgo: 0) == nil)
  }

  @Test func fallsHurtFromTheThirdStoreyOn() {
    func fall(_ h: Float) -> Float {
      let a = Arena([Self.here])
      a.edit(0) { $0.position.y = h; $0.mode = .airborne; $0.motor.jumping = true }
      a.step(300)
      return a[0].isAlive ? 100 - a[0].health : 100
    }
    #expect(fall(3.6) == 0 && fall(4) == 0)
    #expect(fall(7.2) > 10 && fall(7.2) < 40, "\(fall(7.2))")
    #expect(fall(25) == 100)
  }
}
