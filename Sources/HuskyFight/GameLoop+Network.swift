import Foundation
import HFCore
import HFNet
import HFSim
import HFUI
import HFWorld

/// Finding, hosting and joining matches on the local network. Everything here runs on the game thread.
extension GameLoop {
  private var profile: PlayerProfile { PlayerProfile(name: settings.playerName, skin: settings.skin) }

  func network(_ c: AppModel.Command) {
    switch c {
    case .browseLAN:
      guard browser == nil else { return }
      let b = LANBrowser()
      browser = b
      b.start { [weak self] in guard let self else { return }; perform { self.gamesChanged() } }
    case .stopBrowsingLAN: stopBrowsing()
    case .hostLAN(let players, let skill):
      endSession()
      var s = MatchSettings()
      (s.totalPlayers, s.botSkill, s.season, s.dayTime) = (players, skill, settings.season.rawValue, settings.dayTime.rawValue)
      session = NetSession.host(world: world, nav: nav, profile: profile, settings: s, botSkins: cast.roster.map(\.id))
      showLobby()
    case .joinLAN(let g):
      guard let game = lanGames[g.id] else { return fail("That did not work", "That match is no longer there.") }
      endSession()
      session = NetSession.join(game, world: world, profile: profile)
    case .lobbySettings(let players, let skill):
      guard let s = session, s.isHost else { return }
      var new = s.settings
      (new.totalPlayers, new.botSkill) = (players, skill)
      if new != s.settings { s.settings = new }
    case .startLobbyMatch: session?.startMatch()
    default: break
    }
  }

  private func stopBrowsing() {
    browser?.stop()
    browser = nil
    lanGames = [:]
    ui { $0.lanGames = [] }
  }

  private func gamesChanged() {
    guard let b = browser else { return }
    let games = b.games
    lanGames = Dictionary(games.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
    let list = games.map { g in
      var l = LANGame(id: g.id, hostName: g.hostName, players: g.players, capacity: g.capacity, inProgress: g.inProgress)
      l.isCompatible = g.isCompatible
      return l
    }
    let state: LANState = switch b.problem { case nil: .searching; case .notPermitted: .notPermitted; case let p?: .failed(p.message) }
    ui {
      $0.lanGames = list
      if case .joining = $0.lanState { return }
      $0.lanState = state
    }
  }

  /// Tells the others about a new name or character, and as the host about a new season or time of day.
  func updateSession() {
    guard let s = session else { return }
    s.setProfile(profile)
    guard s.isHost, s.stage == .lobby else { return }
    var new = s.settings
    (new.season, new.dayTime) = (settings.season.rawValue, settings.dayTime.rawValue)
    if new != s.settings { s.settings = new }
  }

  func endSession() {
    session?.leave()
    session = nil
    returnIn = nil
    ui { $0.lobby = nil; $0.notice = nil }
  }

  /// Takes in what has arrived. Can start or end the match.
  func pollSession() {
    guard let s = session else { return }
    for n in s.poll() {
      switch n {
      case .lobbyChanged: if driver == nil, s.stage == .lobby { showLobby() } else { publishLobby(s) }
      case .matchStarted:
        returnIn = nil
        begin(LANDriver(s, world: world))
      case .backInLobby:
        endMatch()
        returnIn = nil
        // Results stay up until the player moves on.
        if screen != .results { showLobby() } else { publishLobby(s) }
      case .interrupted: ui { $0.notice = "Connection to the host interrupted. Trying again..." }
      case .restored: ui { $0.notice = nil }
      case .joined(let name): announce("\(name) joined")
      case .left(let name): announce("\(name) left")
      case .dropped(let name): announce("\(name) lost the connection")
      case .returned(let name): announce("\(name) is back")
      case .trouble(let p): let text = p?.message; ui { $0.notice = text }
      case .ended(let p):
        session = nil
        returnIn = nil
        endMatch()
        fail(p.title, p.message)
        return
      }
    }
  }

  /// A host brings everybody back to the lobby a while after the last elimination.
  func returnToLobbyLater(_ dt: Float) {
    guard let s = session, s.isHost else { return }
    returnIn = (returnIn ?? 15) - dt
    if returnIn! <= 0 { returnIn = nil; s.returnToLobby() }
  }

  private func showLobby() {
    guard let s = session else { return }
    publishLobby(s)
    ui { $0.screen = .lobby }
  }

  private func publishLobby(_ s: NetSession) {
    let l = s.lobby
    var out = Lobby()
    (out.isHost, out.hostName, out.totalPlayers, out.botSkill) = (s.isHost, l.hostName, l.settings.totalPlayers, l.settings.botSkill)
    if let s = Season(rawValue: l.settings.season) { out.season = s }
    if let d = DayTime(rawValue: l.settings.dayTime) { out.dayTime = d }
    out.players = l.members.map { LobbyPlayer(id: $0.id, name: $0.name, skin: $0.skin, isHost: $0.isHost, isLocal: $0.isLocal) }
    ui { [out] in $0.lobby = out }
  }

  /// A line that disappears by itself.
  private func announce(_ text: String) {
    ui { model in
      model.notice = text
      DispatchQueue.main.asyncAfter(deadline: .now() + 3) { MainActor.assumeIsolated { if model.notice == text { model.notice = nil } } }
    }
  }

  private func fail(_ title: String, _ text: String) {
    ui {
      ($0.lobby, $0.notice, $0.lanState) = (nil, nil, .searching)
      ($0.errorTitle, $0.errorMessage) = (title, text)
      // Stay in the list of matches when joining did not work out.
      if $0.screen != .lan { $0.screen = .mainMenu }
    }
  }
}
