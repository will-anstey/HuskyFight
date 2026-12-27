import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct StormTests {
  /// A match on the first circle, as after the airship.
  static func fresh(_ places: [SIMD3<Float>], seed: UInt64 = 1, pace: Float = 1) -> Arena {
    let a = Arena(places, seed: seed, pace: pace)
    a.sim.debugEdit { s in
      s.storm = StormState()
      s.storm.radius = a.sim.world.manifest.stormStartRadius
      s.storm.nextRadius = s.storm.radius
    }
    a.sim.announceCircle()
    return a
  }

  /// 340 s of waiting and 640 s of closing.
  @Test func takesSixteenMinutesInSevenStages() {
    let a = Self.fresh([Places.open])
    var closed: Float?, stages: Set<Int> = [], radius = Float.infinity
    var tick = 0
    while closed == nil, tick < 60 * 60 * 20 {
      a.edit(0) { $0.health = 100 }
      a.step(30)
      tick += 30
      let s = a.sim.state.storm
      stages.insert(s.stage)
      #expect(s.radius <= radius + 1e-3)
      radius = s.radius
      if s.radius == 0 { closed = Float(tick) / 60 }
    }
    #expect(abs((closed ?? 0) - 980) < 2, "closed after \(closed ?? -1) s")
    #expect(stages == Set(1...7))
    #expect(a.events.count { if case .stormWarning = $0 { true } else { false } } == 7)
    #expect(a.events.count { if case .stormClosing = $0 { true } else { false } } == 7)
  }

  /// Every circle lies inside the one before, and in its middle one can stand.
  @Test func circlesAreNestedAndCentredOnOpenGround() {
    var last: Set<Int> = []
    for seed in 1...25 as ClosedRange<UInt64> {
      let a = Self.fresh([Places.open], seed: seed, pace: 60)
      var seen = 0
      while a.sim.state.storm.radius > 0 {
        a.edit(0) { $0.health = 100 }
        a.step()
        let s = a.sim.state.storm
        guard s.stage != seen else { continue }
        seen = s.stage
        #expect(simd_distance(s.center, s.nextCenter) + s.nextRadius <= s.radius + 0.01, "seed \(seed), stage \(s.stage)")
        let c = a.sim.collision.skyGround(x: s.nextCenter.x, z: s.nextCenter.y)
        #expect(c != nil && c!.normal.y > 0.8, "seed \(seed), stage \(s.stage): \(s.nextCenter)")
        let feet = SIMD3(s.nextCenter.x, c?.position.y ?? 0, s.nextCenter.y)
        #expect(!a.sim.collision.overlapsCapsule(feet: feet, height: 1.8, radius: 0.35, ignoringBelow: 0.3))
      }
      #expect(seen == 7)
      last.insert(Int(a.sim.state.storm.center.x / 20) * 100 + Int(a.sim.state.storm.center.y / 20))
    }
    #expect(last.count > 12, "it always ends in the same places: \(last.count) of 25")
  }

  @Test func coldGoesThroughArmour() {
    let a = Arena([Places.open])
    a.edit(0) { $0.armorKind = .parka; $0.armor = 65 }
    a.sim.debugEdit { $0.storm.radius = 10; $0.storm.center = SIMD2(0, -100); $0.storm.damagePerSecond = 4 }
    a.step(60 * 10 + 5)
    #expect(a[0].armor == 65 && a[0].inStorm && abs(a[0].health - 60) < 4.5, "\(a[0].health)")
    #expect(a.damage(to: 0).allSatisfy { $0.amount == 4 && $0.source == .none && !$0.armor })
    // Stepping in and out for a moment does not save anybody.
    let b = Arena([Places.open])
    b.sim.debugEdit { $0.storm.radius = 10; $0.storm.center = SIMD2(0, -100); $0.storm.damagePerSecond = 4 }
    for _ in 0..<20 {
      b.sim.debugEdit { $0.storm.center.y = -100 }
      b.step(45)
      b.sim.debugEdit { $0.storm.center.y = 60 }
      b.step(15)
      #expect(!b[0].inStorm)
    }
    #expect(b[0].health < 65, "\(b[0].health)")
  }

  /// The storm takes everybody who stays, and the last one standing in it has still won.
  @Test func aLoneSurvivorWinsEvenInTheStorm() {
    let a = Arena([Places.open, Places.open + SIMD3(30, 0, 0)])
    a.sim.debugEdit { $0.storm.radius = 0; $0.storm.nextRadius = 0; $0.storm.damagePerSecond = 10; $0.players[1].health = 35 }
    a.step(60 * 5)
    #expect(a.sim.state.phase == .finished && a.sim.state.winner == a.ids[0] && a[0].placement == 1 && a[1].placement == 2 && a[1].cause == .storm)
    let h = a[0].health
    a.step(60 * 20)
    #expect(a[0].health == h && a[0].isAlive, "nobody is hurt after the end")
    // Whoever is alone from the start stays in the match until the cold has got them.
    let b = Arena([Places.open])
    b.step(60)
    #expect(b.sim.state.phase == .playing)
    b.sim.debugEdit { $0.storm.radius = 0; $0.storm.nextRadius = 0; $0.storm.damagePerSecond = 10 }
    b.step(60 * 11)
    #expect(b.sim.state.phase == .finished && b.sim.state.winner == .none && b[0].placement == 1 && !b[0].isAlive)
  }

  @Test func bothFreezeOnTheSameTick() {
    let a = Arena([Places.open, Places.open + SIMD3(30, 0, 0)])
    a.sim.debugEdit { $0.storm.radius = 0; $0.storm.nextRadius = 0; $0.storm.damagePerSecond = 10 }
    a.edit(1) { $0.eliminations = 3 }
    a.step(60 * 12)
    // Equal in everything but their eliminations.
    #expect(a.sim.state.winner == a.ids[1] && a[1].isAlive && a[0].placement == 2)
  }
}
