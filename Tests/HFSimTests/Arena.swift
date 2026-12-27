import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

/// A match in full swing with people who do only what the test tells them. No storm, no loot, and nobody else around.
final class Arena {
  let sim: Simulation
  let ids: [PlayerID]
  var inputs: [PlayerID: PlayerInput] = [:]
  /// Everything that happened so far, and what happened on the last tick.
  var events: [GameEvent] = []
  var latest: [GameEvent] = []

  init(_ places: [SIMD3<Float>], world: CampusWorld = .testWorld(), seed: UInt64 = 1, pace: Float = 1) {
    var c = MatchConfig()
    c.seed = seed
    c.stormPace = pace
    c.fillWithBots = false
    sim = Simulation(world: world, nav: nil, config: c)
    let sim = sim
    ids = places.indices.map { sim.addPlayer(name: "P\($0)", skin: "husky", isBot: false) }
    sim.start()
    sim.debugEdit { s in
      s.phase = .playing
      s.phaseTime = 0
      s.items = []
      s.containers = []
      s.supplyTimer = 1e6
      s.storm.stage = 1
      s.storm.timer = 1e6
      s.storm.duration = 1e6
      s.storm.radius = 1000
      for i in s.players.indices {
        s.players[i].position = places[i]
        s.players[i].mode = .grounded
        s.players[i].yaw = 0
        s.players[i].pitch = 0
      }
    }
    for id in ids { inputs[id] = PlayerInput() }
  }

  subscript(_ i: Int) -> PlayerState { sim.state.players[i] }

  func input(_ i: Int, _ body: (inout PlayerInput) -> Void) { body(&inputs[ids[i]]!) }

  @discardableResult func step(_ n: Int = 1, each: (() -> Void)? = nil) -> Arena {
    for _ in 0..<n {
      latest = sim.step(inputs: inputs)
      events += latest
      each?()
    }
    return self
  }

  func hold(_ i: Int, _ b: Buttons, _ n: Int = 1) { input(i) { $0.buttons.insert(b) }; step(n) }
  func release(_ i: Int, _ b: Buttons, _ n: Int = 1) { input(i) { $0.buttons.remove(b) }; step(n) }
  func tap(_ i: Int, _ b: Buttons) { hold(i, b); release(i, b) }

  func edit(_ i: Int, _ body: (inout PlayerState) -> Void) { sim.debugEdit { body(&$0.players[i]) } }

  /// Puts things into the slots and draws the first one.
  func give(_ i: Int, _ s: ItemStack..., reserve: Int = 40) {
    edit(i) { p in
      for (k, x) in s.enumerated() { p.slots[k] = x }
      p.reserve = [Int](repeating: reserve, count: 5)
    }
    input(i) { $0.slot = 0 }
    step(2)
  }

  /// Full magazine.
  static func gun(_ k: ItemKind, _ r: Rarity = .sophomore) -> ItemStack { ItemStack(k, rarity: r, loaded: Arsenal.weapon(k, r).magazine) }

  /// Puts the crosshair exactly on a point.
  func look(_ i: Int, at q: SIMD3<Float>) {
    let p = self[i]
    var yaw = inputs[ids[i]]!.yaw, pitch = inputs[ids[i]]!.pitch
    for _ in 0..<6 {
      var s = p
      s.recoil = .zero
      let c = CameraRig.thirdPerson(feet: p.visualPosition, state: s, yaw: yaw, pitch: pitch, world: sim.collision), a = yawPitch(of: q - c.pivot)
      yaw = a.yaw
      pitch = a.pitch
    }
    input(i) { $0.yaw = wrapAngle(yaw - p.recoil.x); $0.pitch = pitch - p.recoil.y }
  }

  func chest(_ i: Int) -> SIMD3<Float> { let b = HitBody(Pose(self[i])); return (b.torso.a + b.torso.b) / 2 }
  func head(_ i: Int) -> SIMD3<Float> { let b = HitBody(Pose(self[i])); return (b.head.a + b.head.b) / 2 }

  /// Damage events with this target.
  func damage(to i: Int) -> [(amount: Float, head: Bool, armor: Bool, source: PlayerID)] {
    events.compactMap { if case .damage(let t, let s, let a, let k, let h, _) = $0, t == ids[i] { (a, h, k, s) } else { nil } }
  }
}

extension [GameEvent] {
  func count(_ test: (GameEvent) -> Bool) -> Int { reduce(0) { $0 + (test($1) ? 1 : 0) } }
}
