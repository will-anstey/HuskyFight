import Foundation
import HFSim

/// How a player appears to the others.
public struct PlayerProfile: Sendable, Equatable {
  public var name: String
  public var skin: String
  public init(name: String, skin: String) { self.name = name; self.skin = skin }

  var cleaned: PlayerProfile { PlayerProfile(name: PlayerName.clean(name), skin: PlayerName.identifier(skin, fallback: "husky")) }
}

/// Chosen by the host in the lobby and the same for everybody.
public struct MatchSettings: Sendable, Equatable {
  public init() {}

  public var totalPlayers = 40
  /// 0 is gentle, 1 is ruthless.
  public var botSkill: Float = 0.5
  /// Above 1 the storm moves faster. At most 7.9.
  public var stormPace: Float = 1
  /// Raw values of Season and DayTime, which this module does not know, so that everybody plays in the same light.
  public var season = "autumn"
  public var dayTime = "goldenHour"
}

public struct SessionLobby: Sendable, Equatable {
  public init() {}

  public struct Member: Sendable, Equatable, Identifiable {
    /// Place in the lobby, 0 for the host. During a match players have other ids, see `NetSession.localID`.
    public var id: PlayerID
    public var name: String
    public var skin: String
    public var isHost: Bool
    public var isLocal: Bool
    /// False while somebody has dropped out of a match and may still come back.
    public var connected: Bool
  }

  public var hostName = ""
  public var members: [Member] = []
  public var settings = MatchSettings()
}

/// Why something does not work, in words for the person at the screen.
public enum SessionProblem: Error, Sendable, Equatable {
  case notPermitted, noNetwork, noAnswer, hostLeft, hostLost, removed, full, tooSlow
  case differentVersion(hostIsNewer: Bool), differentCampus
  case cannotHost(String)

  /// A few words that go above the message.
  public var title: String {
    switch self {
    case .hostLeft: "The session is over"
    case .hostLost: "Connection lost"
    case .removed: "You are out of the session"
    default: "That did not work"
    }
  }

  public var message: String {
    switch self {
    case .notPermitted: "macOS is keeping HuskyFight off the local network. Open System Settings > Privacy & Security > Local Network, switch on HuskyFight and try again."
    case .noNetwork: "This Mac is not connected to a network. Join the same Wi-Fi or Ethernet network as the other players."
    case .noAnswer: "The host does not answer. The match may be over, or a firewall or the network itself keeps the two Macs apart."
    case .hostLeft: "The host has left, so this session is over."
    case .hostLost: "The connection to the host is gone. That Mac may have quit the game, gone to sleep or left the network."
    case .removed: "The host has removed you from the session."
    case .full: "This session is full."
    case .tooSlow: "The connection is too slow to play."
    case .differentVersion(let newer): newer ? "The host has a newer version of HuskyFight. Update the game on this Mac to join." : "The host has an older version of HuskyFight. Both Macs need the same version."
    case .differentCampus: "The host's campus map differs from yours. Both Macs need the same version of HuskyFight."
    case .cannotHost(let why): "HuskyFight cannot open a session on this network (\(why))."
    }
  }
}

/// What happened to the session since the last `poll`. The new state is in the session's properties.
public enum SessionNotice: Sendable, Equatable {
  /// Members, names or settings changed.
  case lobbyChanged
  case joined(String), left(String)
  /// Somebody lost the connection in the middle of a match, and came back.
  case dropped(String), returned(String)
  case matchStarted
  case backInLobby
  /// Client: nothing was heard from the host for a while, and it is back.
  case interrupted, restored
  /// The session goes on, but others may not find it. Nil when the problem is solved.
  case trouble(SessionProblem?)
  /// The session is over. Does not come after `leave`.
  case ended(SessionProblem)
}

/// Current quality of the connection to one peer.
public struct LinkStatistics: Sendable, Equatable {
  /// Seconds.
  public var roundTrip = 0.0
  /// Share of packets that got lost, 0 to 1.
  public var loss = 0.0
  /// Bytes and packets per second over the last second, without the 28 to 48 bytes of IP and UDP headers per packet.
  public var bytesIn = 0.0, bytesOut = 0.0, packetsIn = 0.0, packetsOut = 0.0
}

public enum NetClock {
  /// Seconds since the Mac started, without sleep. All times in this module use this clock.
  public static func now() -> Double { Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9 }
}

/// Lets `rate` units per second through, and up to `burst` at once.
struct TokenBucket: Sendable {
  let rate: Double, burst: Double
  private var tokens: Double
  private var last = 0.0

  init(rate: Double, burst: Double) { self.rate = rate; self.burst = burst; tokens = burst }

  mutating func available(_ now: Double) -> Double {
    if last > 0 { tokens = min(burst, tokens + max(0, now - last) * rate) }
    last = now
    return tokens
  }

  /// Takes the tokens if there are enough.
  mutating func take(_ n: Double, _ now: Double) -> Bool {
    guard available(now) >= n else { return false }
    tokens -= n
    return true
  }

  /// Takes them in any case, so that later requests wait.
  mutating func spend(_ n: Double) { tokens -= n }
}
