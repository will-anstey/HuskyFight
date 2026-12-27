import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

typealias Places = CampusWorld.TestPlaces

/// Only read by the tests that use it. Tests that move doors make their own world.
let testCampus = CampusWorld.testWorld()

/// One player on their own, driven by PlayerMotor and WeaponMotor like the host does.
struct Actor {
  let world: CollisionWorld
  var state: PlayerState
  var input = PlayerInput()
  var events: MotorEvents = []
  var weaponEvents: WeaponEvents = []
  var shots: [FiredShot] = []

  init(_ w: CollisionWorld = testCampus.collision, at p: SIMD3<Float>, yaw: Float = 0) {
    world = w
    state = PlayerState(id: PlayerID(rawValue: 0), name: "Tester", skin: "husky", isBot: false)
    state.position = p
    state.mode = .grounded
    state.yaw = yaw
    input.yaw = yaw
  }

  mutating func step(_ ticks: Int = 1, each: ((PlayerState) -> Void)? = nil) {
    for _ in 0..<ticks {
      input.tick += 1
      PlayerMotor.step(&state, input: input, world: world)
      events.formUnion(state.motor.events)
      let out = WeaponMotor.step(&state, input: input, seed: 1)
      weaponEvents.formUnion(out.events)
      if let s = out.shot { shots.append(s) }
      each?(state)
    }
  }

  mutating func hold(_ b: Buttons, _ ticks: Int = 1) { input.buttons.insert(b); step(ticks) }
  mutating func release(_ b: Buttons, _ ticks: Int = 1) { input.buttons.remove(b); step(ticks) }
  mutating func tap(_ b: Buttons) { hold(b); release(b) }

  var speed: Float { simd_length(SIMD2(state.velocity.x, state.velocity.z)) }
}
