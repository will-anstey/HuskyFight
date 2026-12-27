import Foundation
import HFCore
import HFSim
import HFWorld
import Network
import simd

// Playing together on a local network.
//
// One Mac hosts: it runs the simulation, and its player takes part like everybody else. The others join. Everything that a
// game loop needs is in `NetSession`, with the same few calls for both roles. `LANBrowser` lists the sessions on the network.
//
//     // Menu: find a session, or open one.
//     let browser = LANBrowser()
//     browser.start { DispatchQueue.main.async { model.lanGames = browser.games.map(...) } }
//     session = NetSession.join(browser.games[i], world: world, profile: me)
//     session = NetSession.host(world: world, nav: nav, profile: me, settings: settings)
//
//     // Game thread, 60 times per second from the moment the session exists, in the menus as well as in a match:
//     for n in session.poll() {
//       switch n {
//       case .lobbyChanged: show(session.lobby)
//       case .matchStarted: enterMatch()              // session.state is valid from here on
//       case .backInLobby: showLobby()
//       case .interrupted, .restored: showBanner(session.isInterrupted)
//       case .ended(let problem): session = nil; showError(problem.message)
//       default: break                                 // joined, left, dropped, returned, trouble
//       }
//     }
//     let events = session.send(input)                 // one tick; ignored in the lobby
//     render(session.state, localPlayer: session.localID, events)
//
//     // Host only: session.startMatch(), session.returnToLobby(), session.settings, session.remove(member)
//     // When the camera follows somebody else: session.watching = id
//     // On the way out: session.leave()
//
// Rules for the caller:
// - Use a session from one thread. It never blocks and does not care which thread that is.
// - Call `poll` and `send` once per tick, also when the window is hidden or a menu is open. If the host stops, everybody stops;
//   after three seconds without a sign of life a player counts as gone.
// - A spectator has the localID `PlayerID.none`. That is anybody who joins during a match.
// - A client changes doors, glass, trains and lifts in `world.collision` and nothing else in the world. After every `send` they are
//   as they were at `state.tick`, so `Interactions.target` and the camera can use them.
//
// What `state` contains on a client: its own player as the prediction has it, a few ticks ahead of the host. The other players about
// 100 ms in the past, where two snapshots lie around the moment. Items, containers and the storm as the host last described them.
// Events of the local player come at once, those of others when their moment is shown. `tick` is that of the local player.
// Trains and lifts have no positions here: they follow from `tick` and `elevators`, for drawing as well as for the prediction.
// Whoever rides on one is already at the place that belongs to `tick`, so `players[i].position` can be drawn as it is.
// `brokenPanes` and `doors[i].broken` contain what the local player breaks at once, and everything else from the tick on whose
// events have the `glassBroken` for it. If the host does not confirm a pane within a second, it is whole again.
// Fields that no client needs keep their default values, they are listed in `Rows.hostOnly`.
//
// How it works, from the network upwards:
//   Link        datagrams of Network.framework, or of a network in memory for tests
//   Handshake   who may join; keys for the packets
//   Channel     sequence numbers, acknowledgements, reliable messages, authentication
//   Messages    lobby, start of a match, events, inputs
//   Rows, EntityTable, Snapshot   the state of a match as differences to what the receiver has confirmed, or to the loot at its
//               beginning, which every Mac lays out by itself from the seed
//   HostSession, ClientSession, MatchView   the two roles, and what a client makes of the snapshots

/// Where a session is in its life.
public enum SessionStage: Sendable, Equatable { case joining, lobby, match, ended }

protocol SessionRole: AnyObject {
  var stage: SessionStage { get }
  var lobby: SessionLobby { get }
  var state: MatchState { get }
  var localID: PlayerID { get }
  var watching: PlayerID? { get set }
  var isInterrupted: Bool { get }
  func poll(_ now: Double) -> [SessionNotice]
  func send(_ input: PlayerInput, _ now: Double) -> [GameEvent]
  func setProfile(_ p: PlayerProfile)
  func leave()
  func statistics(_ now: Double) -> [PlayerID: LinkStatistics]
}

/// A game with others on the local network, as its host or as somebody who joined. See the top of this file.
public final class NetSession {
  private let role: any SessionRole
  private let hosting: HostSession?

  init(_ r: any SessionRole) { role = r; hosting = r as? HostSession }

  var hosted: (any AuthoritativeMatch)? { hosting?.match }

  public static func join(_ game: LANBrowser.Game, world: CampusWorld, profile: PlayerProfile, conditions: LinkConditions? = nil) -> NetSession {
    join(game.endpoint, world, profile, conditions)
  }

  /// Joins by name or address, for networks that keep Bonjour from working.
  public static func join(address: String, port: UInt16 = NetProtocol.port, world: CampusWorld, profile: PlayerProfile, conditions: LinkConditions? = nil) -> NetSession {
    join(.hostPort(host: NWEndpoint.Host(address), port: NWEndpoint.Port(rawValue: port) ?? .any), world, profile, conditions)
  }

  private static func join(_ endpoint: NWEndpoint, _ world: CampusWorld, _ profile: PlayerProfile, _ conditions: LinkConditions?) -> NetSession {
    NetSession(ClientSession(connect: { UDPLink(to: endpoint, conditions: conditions) }, profile: profile, content: fingerprint(world),
                             world: world.collision) { layOut($0, world) })
  }

  /// Two Macs can only play together on the same campus. Checked before anything else.
  static func fingerprint(_ w: CampusWorld) -> UInt64 {
    var h: UInt64 = 0xCBF2_9CE4_8422_2325
    func add(_ v: UInt64) { h = (h ^ v) &* 0x100_0000_01B3; h ^= h >> 29 }
    for c in w.chunks { for b in c.meta.id.utf8 { add(UInt64(b)) } }
    for d in w.doors { for v in [d.position.x, d.position.y, d.position.z, d.yaw, d.width] { add(UInt64(v.bitPattern)) } }
    for s in w.lootSpots { for v in [s.position.x, s.position.y, s.position.z] { add(UInt64(v.bitPattern)) } }
    // Panes, lifts and trains go by their numbers and by the clock.
    for g in w.collision.panes { for v in [g.center.x, g.center.y, g.center.z, g.halfWidth] { add(UInt64(v.bitPattern)) } }
    add(UInt64(w.collision.paneCount))
    for e in w.elevators { for v in [e.position.x, e.position.z] + e.stops.map(\.y) { add(UInt64(v.bitPattern)) } }
    let json = JSONEncoder()
    json.outputFormatting = .sortedKeys
    for b in (try? json.encode(w.manifest.trains)) ?? Data() { add(UInt64(b)) }
    return h
  }

  // MARK: Every tick

  /// Takes in what has arrived. Call it before `send`.
  public func poll(_ now: Double = NetClock.now()) -> [SessionNotice] { role.poll(now) }

  /// Advances the session by one tick of 1/60 s with the input of the local player, and returns what happened in it.
  public func send(_ input: PlayerInput, _ now: Double = NetClock.now()) -> [GameEvent] { role.send(input, now) }

  /// Ends the session for this Mac, and for everybody if it is the host. Blocks for a few milliseconds at most.
  public func leave() { role.leave() }

  // MARK: State

  public var isHost: Bool { hosting != nil }
  public var stage: SessionStage { role.stage }
  public var lobby: SessionLobby { role.lobby }
  /// The match to show. Empty outside of one.
  public var state: MatchState { role.state }
  /// The local player in `state`, or none for a spectator.
  public var localID: PlayerID { role.localID }
  /// A client that has not heard from the host for two seconds and is trying to reach it. The local player stands still meanwhile.
  public var isInterrupted: Bool { role.isInterrupted }
  /// Whom the camera follows once the local player is out. The host sends more about that player.
  public var watching: PlayerID? {
    get { role.watching }
    set { role.watching = newValue }
  }

  // MARK: Lobby

  /// Changes the name or the character. During a match it only shows in the next one.
  public func setProfile(_ p: PlayerProfile) { role.setProfile(p) }

  /// Everybody sees them, the host changes them.
  public var settings: MatchSettings {
    get { role.lobby.settings }
    set { hosting?.setSettings(newValue) }
  }

  /// Host only. People who joined take part, bots fill the rest.
  public func startMatch(seed: UInt64 = .random(in: 1...UInt64(UInt32.max))) { hosting?.startMatch(seed: seed) }
  /// Host only. Ends the match for everybody.
  public func returnToLobby() { hosting?.returnToLobby() }
  /// Host only. `id` is that of a lobby member.
  public func remove(_ id: PlayerID) { hosting?.remove(member: id) }

  // MARK: Diagnostics

  /// Quality of the connection by lobby place: to every client for the host, to the host (place 0) for a client.
  public func statistics(_ now: Double = NetClock.now()) -> [PlayerID: LinkStatistics] { role.statistics(now) }
  /// Clients only.
  public var prediction: PredictionStatistics { (role as? ClientSession)?.prediction ?? PredictionStatistics() }
  /// Port of a host once it is open, for joining by address.
  public var port: UInt16? { hosting?.port }
  /// Host only: seconds spent in the simulation so far.
  public var simulationTime: Double { hosting?.simulationTime ?? 0 }
  /// Host only: ticks on which somebody's input had not arrived in time, by lobby place.
  public var substitutedInputs: [PlayerID: Int] { hosting?.substitutedInputs ?? [:] }
}
