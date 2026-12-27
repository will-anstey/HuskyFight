import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct ArsenalTests {
  @Test func everyKindHasSensibleNumbers() {
    for k in ItemKind.allCases where k.isWeapon {
      var last: WeaponSpec?
      for r in Rarity.allCases {
        let w = Arsenal.weapon(k, r)
        #expect(w.kind == k && w.damage > 0 && w.interval > 0 && w.equip > 0 && w.range > 1)
        if k != .hockeyStick { #expect(w.ammo.isAmmo && w.magazine > 0 && w.reload > 0 && !w.recoil.isEmpty && w.recoilLoop < w.recoil.count && w.hip > w.aimed) }
        if let l = last { #expect(w.damage > l.damage && w.reload <= l.reload && w.hip <= l.hip, "\(k): \(r) is no better than the year before") }
        last = w
      }
    }
    #expect(Arsenal.weapon(.none).trigger == .swing)
    #expect(Arsenal.weapon(.pizzaSlice).kind == .none)
    for k in ItemKind.allCases {
      if k.isThrowable { #expect(Arsenal.throwable(k).kind == k) }
      if k.isHealing { #expect(Arsenal.healing(k).kind == k) }
      if k.isArmor { #expect(Arsenal.armor[Int(k.rawValue) - 40].kind == k) }
    }
  }

  /// Medium range means 25 to 35 m, and by then people wear a hoodie or a parka.
  @Test func aFairFightAtMediumRangeTakesOneToTwoSeconds() {
    let w = Arsenal.weapon(.blizzard)
    for (armor, distance) in [(Float(35), Float(25)), (35, 35), (65, 25), (65, 35)] {
      let t = w.timeToEliminate(health: 100 + armor, distance: distance)!
      #expect(t >= 1.2 && t <= 2, "\(armor) armour at \(distance) m: \(t) s")
    }
  }

  @Test func everyGunHasARangeWhereItIsBest() {
    // Seconds of hits against a hoodie. Rate of fire and falloff only; aim, spread and flight time come on top.
    func time(_ k: ItemKind, _ d: Float) -> Float { Arsenal.weapon(k).timeToEliminate(health: 135, distance: d) ?? 99 }
    #expect(time(.snowblower, 3) <= 0.9 && time(.snowblower, 18) > 4)
    #expect(time(.flurry, 8) < time(.blizzard, 8) && time(.flurry, 35) > time(.blizzard, 35))
    #expect(time(.frostbite, 10) < 1.4 && time(.frostbite, 50) > time(.blizzard, 50))
    #expect(Arsenal.weapon(.icicle).damage * Arsenal.weapon(.icicle).headFactor > 135)
  }
}

@Suite struct WeaponMotorTests {
  func actor(_ s: ItemStack..., reserve: Int = 100) -> Actor {
    var a = Actor(at: Places.open)
    for (i, x) in s.enumerated() { a.state.slots[i] = x }
    a.state.reserve = [Int](repeating: reserve, count: 5)
    a.step(60)
    a.shots = []
    a.weaponEvents = []
    return a
  }

  @Test func automaticGunsKeepTheirRateOfFire() {
    for k in [ItemKind.flurry, .blizzard] {
      let w = Arsenal.weapon(k)
      var a = actor(Arena.gun(k))
      let ticks = Int(w.interval * 20 / tickDuration)
      a.hold(.fire, ticks + 1)
      #expect(abs(a.shots.count - 21) <= 1, "\(k): \(a.shots.count) shots in the time for 21")
      #expect(a.state.slots[0].loaded == w.magazine - a.shots.count)
    }
  }

  @Test func semiAutomaticGunsFireOncePerPull() {
    for k in [ItemKind.frostbite, .slapshot, .icicle, .teeCannon, .snowblower] {
      var a = actor(Arena.gun(k))
      a.hold(.fire, 100)
      #expect(a.shots.count == 1, "\(k)")
      a.release(.fire, 5)
      a.hold(.fire, 3)
      #expect(a.shots.count == 2, "\(k)")
    }
    // A pull slightly too early is remembered.
    var a = actor(Arena.gun(.frostbite))
    a.tap(.fire)
    a.step(5)
    a.tap(.fire)
    a.step(10)
    #expect(a.shots.count == 2)
  }

  @Test func reloadsAndRunsDry() {
    let w = Arsenal.weapon(.blizzard)
    var a = actor(ItemStack(.blizzard, rarity: .sophomore, loaded: 3), reserve: 10)
    a.tap(.reload)
    #expect(a.state.action == .reloading && a.weaponEvents.contains(.reload))
    a.step(Int(w.reload * 60) + 2)
    #expect(a.state.slots[0].loaded == 13 && a.state.reserve[1] == 0 && a.state.action == .ready)
    a.hold(.fire, 200)
    #expect(a.shots.count == 13 && a.state.slots[0].loaded == 0)
    a.release(.fire, 5)
    a.weaponEvents = []
    a.tap(.fire)
    #expect(a.weaponEvents.contains(.dryFire) && a.shots.count == 13)
    // With rounds in reserve an empty magazine is filled without asking.
    a.state.reserve[1] = 50
    a.step(Int(w.reload * 60) + 30)
    #expect(a.state.slots[0].loaded == w.magazine)
  }

  @Test func switchingStopsAReload() {
    var a = actor(ItemStack(.blizzard, rarity: .sophomore, loaded: 3), Arena.gun(.frostbite))
    a.tap(.reload)
    a.step(30)
    a.input.slot = 1
    a.step(2)
    #expect(a.state.action == .equipping && a.weaponEvents.contains(.equipped) && a.state.slots[0].loaded == 3)
    // Nothing fires until it is drawn.
    a.hold(.fire, 5)
    #expect(a.shots.isEmpty)
    a.release(.fire, 30)
    a.tap(.fire)
    #expect(a.shots.count == 1 && a.shots[0].kind == .frostbite)
  }

  @Test func shellsGoInOneByOneAndAShotInterrupts() {
    var a = actor(ItemStack(.snowblower, rarity: .sophomore, loaded: 1))
    a.tap(.reload)
    a.step(Int(0.48 * 60 * 2) + 4)
    #expect(a.state.slots[0].loaded == 3 && a.state.action == .reloading && a.weaponEvents.contains(.reloadStep))
    a.hold(.fire, 2)
    #expect(a.shots.count == 1 && a.shots[0].pellets == 10 && a.state.slots[0].loaded == 2)
    a.release(.fire, 60)
    a.tap(.reload)
    a.step(400)
    #expect(a.state.slots[0].loaded == 6 && a.state.action == .ready)
  }

  @Test func recoilClimbsTheSameWayEveryTimeAndSettles() {
    func climb() -> [SIMD2<Float>] {
      var a = actor(Arena.gun(.blizzard)), path: [SIMD2<Float>] = []
      a.input.buttons = [.fire, .aim]
      a.step(150) { path.append($0.recoil) }
      return path
    }
    let first = climb()
    #expect(first == climb())
    #expect(first.last!.y > radians(1.5) && first.last!.y < radians(14), "\(degrees(first.last!.y)) degrees after 2.5 s")
    // Without any help the aim comes back to where it was.
    var a = actor(Arena.gun(.blizzard))
    a.hold(.fire, 60)
    a.release(.fire, 60)
    #expect(simd_length(a.state.recoil) < radians(0.05))
  }

  /// Whoever holds the crosshair on the target during a burst still has it there afterwards.
  @Test func settlingRecoilDoesNotUndoWhatThePlayerDid() {
    var a = actor(Arena.gun(.blizzard)), worst: Float = 0
    a.input.buttons = [.aim, .fire]
    for i in 0..<150 {
      if i == 90 { a.input.buttons = .aim }
      if i < 90 { a.input.pitch = -a.state.recoil.y; a.input.yaw = -a.state.recoil.x }
      a.step()
      if i > 95 { worst = max(worst, abs(a.state.aimPitch), abs(a.state.aimYaw)) }
    }
    #expect(a.input.pitch < radians(-1))
    #expect(worst < radians(0.35), "the aim wandered off by \(degrees(worst)) degrees")
    // A turn of the view wipes out the rest.
    for _ in 0..<30 { a.input.yaw += 0.05; a.step() }
    #expect(simd_length(a.state.recoil) < radians(0.1))
  }

  @Test func spreadFollowsStanceAndMovement() {
    var a = actor(Arena.gun(.blizzard))
    let hip = a.state.spread
    a.hold(.aim, 60)
    let aimed = a.state.spread
    a.release(.aim, 60)
    a.hold(.crouch, 60)
    let low = a.state.spread
    a.release(.crouch, 60)
    a.input.move = SIMD2(1, 0)
    a.step(60)
    let running = a.state.spread
    a.hold(.jump, 12)
    let flying = a.state.spread
    #expect(aimed < hip / 4 && low < hip && running > hip && flying > running)
    #expect(abs(hip - Arsenal.weapon(.blizzard).hip) < radians(0.05))
  }

  @Test func pelletsCoverTheCone() {
    let s = FiredShot(player: .none, kind: .snowblower, rarity: .sophomore, spread: radians(4.4), pellets: 10, seed: 77, recoil: .zero), d = SIMD3<Float>(0, 0, -1)
    let angles = (0..<10).map { acos(min(1, simd_dot(s.direction($0, around: d), d))) }
    #expect(angles.max()! <= radians(4.41) && angles.max()! > radians(3.5) && angles.min()! < radians(1.5))
    #expect((0..<10).map { s.direction($0, around: d) } == (0..<10).map { s.direction($0, around: d) })
  }

  @Test func healingTakesTimeAndCanBeCancelled() {
    var a = actor(ItemStack(.pizzaSlice, count: 2), ItemStack(.icedCoffee, count: 1), ItemStack(.handWarmers, count: 1), ItemStack(.carePackage, count: 1))
    a.tap(.fire)
    #expect(a.state.action == .ready, "nobody eats with full health")
    a.state.health = 30
    a.tap(.fire)
    #expect(a.state.action == .using)
    a.input.move = SIMD2(0, 1)
    a.step(60)
    #expect(a.speed < 3)
    a.input.slot = 1
    a.step(1)
    #expect(a.weaponEvents.contains(.useCancelled) && a.state.health == 30 && a.state.slots[0].count == 2)
    a.input.slot = 0
    a.step(30)
    a.tap(.fire)
    a.step(Int(3.2 * 60) + 2)
    #expect(a.state.health == 75 && a.state.slots[0].count == 1 && a.weaponEvents.contains(.used))
    // Coffee works at any time, because it makes people faster.
    a.input.slot = 1
    a.state.health = 100
    a.step(30)
    a.tap(.fire)
    a.step(Int(1.8 * 60) + 40)
    #expect(a.state.motor.boost > 6 && a.state.slots[1].isEmpty && a.speed > PlayerMotor.runSpeed * 1.2)
    a.input.slot = 2
    a.step(30)
    a.tap(.fire)
    a.step(Int(2.6 * 60) + 2)
    #expect(a.state.armor == Arsenal.armorCapacity(.none))
  }

  @Test func throwsOnRelease() {
    var a = actor(ItemStack(.slushBomb, count: 2))
    a.hold(.fire, 60)
    #expect(a.shots.isEmpty && a.state.action == .throwing)
    a.release(.fire)
    #expect(a.shots.count == 1 && a.shots[0].kind == .slushBomb && a.state.slots[0].count == 1)
    // Reload puts it away again.
    a.step(60)
    a.hold(.fire, 20)
    a.tap(.reload)
    a.release(.fire, 5)
    #expect(a.shots.count == 1 && a.state.slots[0].count == 1)
    // A quick tap throws as soon as the arm is back.
    a.step(30)
    a.tap(.fire)
    a.step(30)
    #expect(a.shots.count == 2 && a.state.slots[0].isEmpty)
  }

  @Test func fistsAndStick() {
    var a = actor()
    a.hold(.fire, 60)
    #expect(a.shots.count >= 2 && a.shots.allSatisfy { $0.kind == .none })
    a = actor(Arena.gun(.blizzard), ItemStack(.hockeyStick))
    a.tap(.melee)
    a.step(20)
    #expect(a.shots.count == 1 && a.shots.first?.kind == .hockeyStick, "the melee button swings the stick from the bag")
    a.step(60)
    a.shots = []
    a.input.slot = 9
    a.step(40)
    #expect(a.state.activeSlot == 5 && a.state.activeItem.isEmpty)
    a.hold(.fire, 20)
    #expect(a.shots.first?.kind == ItemKind.none)
  }

  @Test func emotesUntilSomethingElseHappens() {
    var a = actor()
    a.input.slot = 1
    a.hold(.emote, 2)
    #expect(a.state.emote == 2 && a.state.activeSlot != 1, "slot picks the emote while its key is held")
    a.input.slot = 0
    a.release(.emote, 60)
    #expect(a.state.emote == 2)
    a.input.move = SIMD2(0, 1)
    a.step(2)
    #expect(a.state.emote == 0)
  }
}
