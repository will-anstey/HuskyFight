import Foundation
import HFCore
import HFNet
import HFSim
import HFWorld

/// One running match as the game loop sees it: solo, hosting, or joined over the network.
protocol MatchDriver: AnyObject {
  var state: MatchState { get }
  /// Nobody for a spectator who came in late.
  var localID: PlayerID { get }
  /// Others take part, so it cannot be paused.
  var isShared: Bool { get }
  /// What the interact key would do right now.
  var interaction: InteractionTarget? { get }
  /// Whom the camera follows, if that is not the local player.
  func watch(_ id: PlayerID?)
  /// Advances 1/60 s and returns what happened.
  func tick(_ input: PlayerInput) -> [GameEvent]
  func leave()
}

/// A match on this machine against bots.
final class SoloDriver: MatchDriver {
  let simulation: Simulation
  let localID: PlayerID
  let isShared = false
  var state: MatchState { simulation.state }

  init(world: CampusWorld, nav: NavWorld?, name: String, skin: String, botSkins: [String], config: MatchConfig) {
    simulation = Simulation(world: world, nav: nav, config: config)
    if !botSkins.isEmpty { simulation.botSkins = botSkins }
    localID = simulation.addPlayer(name: name, skin: skin, isBot: false)
    simulation.start()
  }

  var interaction: InteractionTarget? { simulation.interaction(for: localID) }
  func watch(_: PlayerID?) {}
  func tick(_ input: PlayerInput) -> [GameEvent] { simulation.step(inputs: [localID: input]) }
  func leave() {}
}

/// A match with others on the local network, as its host or as a guest. The game loop polls the session itself.
final class LANDriver: MatchDriver {
  private let session: NetSession
  private let world: CampusWorld
  let isShared = true

  init(_ session: NetSession, world: CampusWorld) { self.session = session; self.world = world }

  var state: MatchState { session.state }
  var localID: PlayerID { session.localID }
  var interaction: InteractionTarget? {
    let s = session.state
    return s.player(session.localID).flatMap { Interactions.target(for: $0, in: s, world: world) }
  }
  func watch(_ id: PlayerID?) { session.watching = id }
  func tick(_ input: PlayerInput) -> [GameEvent] { session.send(input) }
  func leave() { session.leave() }
}
