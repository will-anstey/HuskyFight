import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

@Suite struct IceTests {
  /// Runs east for some ticks, lets go, and says how fast it got and how far it slid.
  static func dash(_ from: SIMD3<Float>, skates: Bool = false, _ b: Buttons = [], ticks: Int = 120) -> (after15: Float, top: Float, slid: Float, end: Actor) {
    var a = Actor(at: from, yaw: .pi / 2)
    a.state.skates = skates
    a.input.move = SIMD2(0, 1)
    a.input.buttons = b
    a.step(15)
    let early = a.speed
    a.step(ticks - 15)
    let top = a.speed, x = a.state.position.x
    a.input.move = .zero
    a.input.buttons = []
    a.step(240)
    return (early, top, a.state.position.x - x, a)
  }
  static let west = Places.rink + SIMD3(-17, 0, 0), firm = Places.open + SIMD3(-10, 0, 0)

  @Test func shoesSlide() {
    let ice = Self.dash(Self.west), ground = Self.dash(Self.firm)
    #expect(ice.end.state.ground == .ice && ground.end.state.ground != .ice)
    // Equally fast in the end.
    #expect(abs(ice.top - ground.top) < 0.01 && ground.top >= PlayerMotor.runSpeed)
    #expect(ice.after15 < 3.2 && ground.after15 > 5.1, "\(ice.after15) and \(ground.after15) after a quarter of a second")
    #expect(ice.slid > 4.5 && ice.slid < 6 && ground.slid < 0.4 && ice.end.speed == 0, "slid \(ice.slid) and \(ground.slid) m")
    let sprint = Self.dash(Self.west, .sprint, ticks: 90), free = Self.dash(Self.firm, .sprint, ticks: 90)
    #expect(abs(sprint.top - free.top) < 0.01 && free.top >= PlayerMotor.sprintSpeed, "\(sprint.top) and \(free.top)")
  }

  @Test func skatesGrip() {
    let ice = Self.dash(Self.west, skates: true, .sprint), ground = Self.dash(Self.firm, .sprint)
    #expect(abs(ice.top - ground.top) < 1e-3 && abs(ice.slid - ground.slid) < 1e-3 && ice.after15 == ground.after15)
  }

  /// Turning around takes about a second, and whoever slides makes no steps.
  @Test func turningIsSlow() {
    var a = Actor(at: Self.west, yaw: .pi / 2), back = 0, steps = 0
    a.input.move = SIMD2(0, 1)
    a.step(90)
    a.input.yaw = -.pi / 2
    while a.state.velocity.x > 0, back < 500 { a.step(); back += 1 }
    #expect(back > 25 && back < 45, "\(back) ticks")
    a.step(60)
    a.input.move = .zero
    a.step(100) { p in if p.motor.events.contains(.footstep) { steps += 1 } }
    #expect(steps == 0)
  }

  @Test func offTheIceIsFirmAgain() {
    // Slides off the sheet and stops within a step.
    var a = Actor(at: Places.rink + SIMD3(14, 0, 0), yaw: .pi / 2)
    a.input.move = SIMD2(0, 1)
    a.step(60)
    a.input.move = .zero
    a.step(200)
    #expect(a.state.position.x > Places.rink.x + 18 - 0.4 && a.state.position.x < Places.rink.x + 18.7 && a.speed == 0, "\(a.state.position.x - Places.rink.x - 18)")
  }

  /// The skin decides, on the host and on every client that knows the skin.
  @Test(.enabled(if: FileManager.default.fileExists(atPath: AssetLocator.asset("characters/roster.json").path))) func theSkinDecides() {
    #expect(!PlayerState.skaters.isEmpty)
    for s in PlayerState.skaters { #expect(PlayerState(id: .none, name: "", skin: s, isBot: false).skates) }
    #expect(!PlayerState(id: .none, name: "", skin: "husky", isBot: false).skates)
    let sim = Simulation(world: .testWorld(), nav: nil, config: MatchConfig()), id = sim.addPlayer(name: "Skater", skin: PlayerState.skaters.first!, isBot: false)
    sim.start()
    for _ in 0..<600 { sim.step(inputs: [:]) }
    #expect(sim.state.phase == .airship && sim.state.player(id)!.skates)
  }
}
