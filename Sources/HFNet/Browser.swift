import Foundation
import HFCore
import Network
import Synchronization

/// What a host tells the whole network in its Bonjour TXT record.
struct Advertisement: Sendable, Equatable {
  /// Random, so that two hosts with the same name stay apart.
  var session: String
  var hostName: String
  var players: Int
  var capacity: Int
  var inProgress: Bool
  var version = NetProtocol.version
  var content: UInt64

  var service: NWListener.Service {
    var t = NWTXTRecord()
    t["v"] = "\(version)"
    t["id"] = session
    t["n"] = hostName
    t["p"] = "\(players)"
    t["c"] = "\(capacity)"
    t["s"] = inProgress ? "match" : "lobby"
    t["w"] = String(content, radix: 16)
    return NWListener.Service(name: "\(hostName) \(session.prefix(4))", type: NetProtocol.service, txtRecord: t)
  }

  init(session: String, hostName: String, players: Int, capacity: Int, inProgress: Bool, content: UInt64) {
    self.session = session; self.hostName = hostName; self.players = players; self.capacity = capacity; self.inProgress = inProgress; self.content = content
  }

  /// Anything on the network can publish such a record, so everything in it is checked.
  init?(_ t: NWTXTRecord) {
    guard let v = t["v"].flatMap(UInt16.init), let id = t["id"], !id.isEmpty, id.utf8.count <= 32, id.utf8.allSatisfy({ $0 > 47 && $0 < 123 }) else { return nil }
    version = v
    session = id
    hostName = PlayerName.clean(t["n"] ?? "")
    capacity = min(max(t["c"].flatMap { Int($0) } ?? NetProtocol.maxPeople, 1), 99)
    players = min(max(t["p"].flatMap { Int($0) } ?? 1, 0), capacity)
    inProgress = t["s"] == "match"
    content = t["w"].flatMap { UInt64($0, radix: 16) } ?? 0
  }
}

/// Finds sessions on the local network. `games` is current from about a tenth of a second after `start`.
///
///     let browser = LANBrowser()
///     browser.start { DispatchQueue.main.async { model.show(browser.games, browser.problem) } }
///     ...
///     let session = NetSession.join(browser.games[0], world: world, profile: profile)
///     browser.stop()
public final class LANBrowser: Sendable {
  public struct Game: Identifiable, Sendable, Equatable {
    public let id: String
    public let hostName: String
    public let players: Int
    public let capacity: Int
    public let inProgress: Bool
    /// False if the host runs another version of the game. Joining would fail with a message that says so.
    public let isCompatible: Bool
    let endpoint: NWEndpoint
  }

  private struct State {
    var browser: NWBrowser?
    var games: [Game] = []
    var problem: SessionProblem?
    var changed: (@Sendable () -> Void)?
  }

  private let state = Mutex(State())

  public init() {}
  deinit { stop() }

  /// Sorted by name, joinable ones first.
  public var games: [Game] { state.withLock { $0.games } }
  /// Set while macOS denies access to the network. It clears by itself once the player allows it.
  public var problem: SessionProblem? { state.withLock { $0.problem } }

  /// `changed` is called on a private queue whenever `games` or `problem` has changed.
  public func start(changed: (@Sendable () -> Void)? = nil) {
    stop()
    state.withLock { $0.changed = changed }
    browse()
  }

  public func stop() {
    let b = state.withLock { s in
      let b = s.browser
      s = State()
      return b
    }
    b?.cancel()
  }

  private func browse() {
    let b = NWBrowser(for: .bonjourWithTXTRecord(type: NetProtocol.service, domain: nil), using: LinkSetup.parameters)
    b.browseResultsChangedHandler = { [weak self, weak b] results, _ in
      guard let self, let b else { return }
      let games = LANBrowser.games(results)
      update(b) { $0.games = games }
    }
    b.stateUpdateHandler = { [weak self, weak b] s in
      guard let self, let b else { return }
      switch s {
      case .ready: update(b) { $0.problem = nil }
      case .waiting(let e): update(b) { $0.problem = LinkSetup.problem(e, nil) == .notPermitted ? .notPermitted : .noNetwork }
      case .failed(let e):
        log.error("network browser failed: \(e)")
        LinkSetup.queue.asyncAfter(deadline: .now() + 1) { [weak self, weak b] in
          if let self, let b, state.withLock({ $0.browser === b }) { b.cancel(); browse() }
        }
      default: break
      }
    }
    state.withLock { $0.browser = b }
    b.start(queue: LinkSetup.queue)
  }

  /// Ignores what a browser reports after it has been replaced.
  private func update(_ b: NWBrowser, _ change: (inout State) -> Void) {
    let notify = state.withLock { s -> (@Sendable () -> Void)? in
      guard s.browser === b else { return nil }
      let before = (s.games, s.problem)
      change(&s)
      return before.0 == s.games && before.1 == s.problem ? nil : s.changed
    }
    notify?()
  }

  static func games(_ results: Set<NWBrowser.Result>) -> [Game] {
    var found: [String: Game] = [:]
    for r in results.prefix(200) {
      // A service that is just disappearing is reported once more without its record.
      guard case .bonjour(let t) = r.metadata, let a = Advertisement(t) else { continue }
      found[a.session] = Game(id: a.session, hostName: a.hostName, players: a.players, capacity: a.capacity, inProgress: a.inProgress,
                              isCompatible: a.version == NetProtocol.version, endpoint: r.endpoint)
    }
    return found.values.sorted { ($0.isCompatible ? 0 : 1, $0.hostName, $0.id) < ($1.isCompatible ? 0 : 1, $1.hostName, $1.id) }
  }
}
