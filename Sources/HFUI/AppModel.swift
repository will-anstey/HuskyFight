import Foundation
import HFCore
import HFSim
import Observation

/// A match that somebody on the local network is hosting.
public struct LANGame: Identifiable, Sendable, Equatable {
  public init(id: String, hostName: String, players: Int, capacity: Int, inProgress: Bool) {
    self.id = id; self.hostName = hostName; self.players = players; self.capacity = capacity; self.inProgress = inProgress
  }

  public var id: String
  public var hostName: String
  public var players: Int
  public var capacity: Int
  public var inProgress: Bool
  /// False if the host runs another version of the game, so that joining would fail.
  public var isCompatible = true
}

public struct LobbyPlayer: Identifiable, Sendable, Equatable {
  public init(id: PlayerID, name: String, skin: String, isHost: Bool, isLocal: Bool) {
    self.id = id; self.name = name; self.skin = skin; self.isHost = isHost; self.isLocal = isLocal
  }

  public var id: PlayerID
  public var name: String
  public var skin: String
  public var isHost: Bool
  public var isLocal: Bool
}

public struct Lobby: Sendable, Equatable {
  public init() {}

  public var isHost = false
  public var hostName = ""
  public var players: [LobbyPlayer] = []
  public var totalPlayers = 40
  public var botSkill: Float = 0.5
  /// The host's choice, the same light for everybody.
  public var season = Season.autumn
  public var dayTime = DayTime.goldenHour
}

/// What the LAN screen shows besides the matches it has found.
public enum LANState: Sendable, Equatable {
  case searching
  /// Waiting for the answer of this host. The screen sets it when the player joins.
  case joining(String)
  /// macOS keeps the app off the local network. The screen explains where to allow it.
  case notPermitted
  /// A sentence for the player.
  case failed(String)
}

/// Short sounds that the menus ask for with `Command.sound`. The raw values are the names in Tools/audio/feedback.py.
public enum InterfaceSound: String, CaseIterable, Sendable {
  case move = "ui.hover", select = "ui.click", back = "ui.back", change = "ui.tick", start = "ui.confirm", refuse = "ui.error"
}

public struct MatchResults: Sendable, Equatable {
  public init(placement: Int, totalPlayers: Int, eliminations: Int, damage: Int, survivedSeconds: Int, winnerName: String, won: Bool) {
    self.placement = placement; self.totalPlayers = totalPlayers; self.eliminations = eliminations; self.damage = damage; self.survivedSeconds = survivedSeconds; self.winnerName = winnerName; self.won = won
  }

  public var placement: Int
  public var totalPlayers: Int
  public var eliminations: Int
  public var damage: Int
  public var survivedSeconds: Int
  public var winnerName: String
  public var won: Bool
}

/// What the SwiftUI menus show and what they can ask for. Menus only read these properties and call these methods.
/// The game fills in the handlers.
@MainActor @Observable
public final class AppModel {
  public init() {}

  /// For previews and tests: starts from the given settings and never writes to disk.
  public init(preview s: GameSettings) {
    savesSettings = false
    settings = s
  }

  public enum Screen: Equatable, Sendable { case loading, mainMenu, skins, solo, lan, lobby, settings, credits, inGame, paused, results }

  public var screen = Screen.loading
  public var loadingProgress: Float = 0
  public var loadingMessage = "Shovelling the quad"
  public var settings = GameSettings.load() {
    didSet {
      guard settings != oldValue else { return }
      if savesSettings { settings.save() }
      settingsChanged?(settings)
    }
  }
  public var roster: [SkinDef] = []
  public var lanGames: [LANGame] = []
  public var lanState = LANState.searching
  public var lobby: Lobby?
  public var results: MatchResults?
  public var errorMessage: String?
  /// Goes above `errorMessage`. Set it first.
  public var errorTitle = "That did not work"
  /// The renderer has stopped for good after an error on the GPU. All that is left is to quit.
  public var graphicsFailed = false
  /// One short line at the top of the screen, over everything, for as long as it is set. For example that the connection is interrupted.
  public var notice: String?

  @ObservationIgnored private var savesSettings = true
  @ObservationIgnored public var settingsChanged: ((GameSettings) -> Void)?
  @ObservationIgnored public var command: ((Command) -> Void)?

  public enum Command: Sendable, Equatable {
    case startSolo(players: Int, botSkill: Float)
    case browseLAN, stopBrowsingLAN
    case hostLAN(players: Int, botSkill: Float)
    case joinLAN(LANGame)
    case startLobbyMatch
    /// Host only, while everybody is in the lobby.
    case lobbySettings(players: Int, botSkill: Float)
    case leave
    case resume
    case spectateNext
    /// Short interface sound, named as in the audio engine.
    case sound(String)
    case quit
  }

  public func send(_ c: Command) { command?(c) }
  func play(_ s: InterfaceSound) { command?(.sound(s.rawValue)) }
}
