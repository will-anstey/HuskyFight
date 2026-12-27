import AppKit
import HFCore
import SwiftUI

// MARK: Against bots

struct SoloScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @ViewState private var starting = false

  var body: some View {
    @Bindable var m = model
    let s = model.settings, skill = BotSkill.nearest(s.botSkill), w: CGFloat = stage.width < 1400 ? 340 : 390
    MenuPage("Play against bots", "One match, one airship, last one standing.",
             hints: [Hint("↑", "↓", label: "Choose"), Hint("←", "→", label: "Change"), Hint("Return", label: "Select"), Hint("Esc", label: "Back")]) {
      VStack(alignment: .leading, spacing: 0) {
        VStack(spacing: 4 * u) {
          SliderRow("players", "Players", "You and \(s.matchPlayers - 1) bots.", $m.settings.matchPlayers.float, 10...40, step: 5, width: w) { "\(Int($0))" }
          OptionRow("skill", "Bots", skill.note, BotSkill.allCases.map { ($0, $0.title) }, Binding(get: { skill }, set: { model.settings.botSkill = $0.value }), width: w)
          Hairline(alpha: 0.2).padding(.horizontal, 20 * u).padding(.vertical, 6 * u)
          OptionRow("season", "Season", s.season.note, Season.allCases.map { ($0, $0.title) }, $m.settings.season, width: w)
          OptionRow("time", "Time of day", nil, DayTime.allCases.map { ($0, $0.title) }, $m.settings.dayTime, width: w)
        }
        .padding(10 * u).glass()
        MenuButton("start", starting ? "Boarding" : "Start the match", main: true, enabled: !starting) {
          starting = true
          model.play(.start)
          model.send(.startSolo(players: s.matchPlayers, botSkill: s.botSkill))
        }
        .padding(.top, 26 * u)
        Spacer(minLength: 0)
        if stage.height > 800 { MatchPlan() }
      }
      .frame(width: min(800, stage.width * 0.55) * u)
    }
    // If the game stays here after all, the button works again.
    .task(id: starting) { if starting { try? await Task.sleep(for: .seconds(6)); starting = false } }
  }
}

/// What a match is about, for those who play the first time.
private struct MatchPlan: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u

  var body: some View {
    func key(_ a: GameAction) -> String { model.settings.bindings[a].map(KeyNames.label) ?? "None" }
    return HStack(alignment: .top, spacing: 26 * u) {
      step(1, "Jump", key(.jump), "Leave the airship above a place that you like. The same key opens the glider.")
      step(2, "Search", key(.interact), "Snow weapons, armour and coffee lie in the rooms. Take what you find.")
      step(3, "Survive", key(.map), "The nor’easter closes in. Stay inside the circle and be the last one standing.")
    }
    .padding(.horizontal, 24 * u).padding(.vertical, 20 * u).frame(maxWidth: .infinity, alignment: .leading)
    .glass(strength: 0.7)
  }

  private func step(_ n: Int, _ title: String, _ key: String, _ text: String) -> some View {
    VStack(alignment: .leading, spacing: 9 * u) {
      HStack(spacing: 10 * u) {
        Words("\(n)", .heading, size: 17).frame(width: 34 * u, height: 26 * u).background(SkateCut().fill(Theme.red.color))
        Words(title, .heading, size: 21).lineLimit(1)
        Spacer(minLength: 0)
        KeyCap(key, size: 12)
      }
      Words(text, .note, Theme.mist).lineSpacing(3 * u).fixedSize(horizontal: false, vertical: true)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}

extension Binding where Value == Int {
  /// For sliders.
  var float: Binding<Float> { Binding<Float>(get: { Float(wrappedValue) }, set: { wrappedValue = Int($0.rounded()) }) }
}

extension Season {
  var note: String {
    switch self {
    case .autumn: "Red maples, dry paths, long views."
    case .winter: "Bare trees and old snow at the kerbs. The sun sets early."
    case .snowDay: "Everything is white, and it keeps falling. Classes are cancelled."
    }
  }
}

// MARK: LAN

struct LANScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFocus.self) private var focus
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  /// Set after a few seconds without a result.
  @ViewState private var waited = false

  var body: some View {
    let joining: String? = if case .joining(let host) = model.lanState { host } else { nil }
    MenuPage("Play on the LAN", "For Macs on the same Wi-Fi or cable.",
             hints: [Hint("↑", "↓", label: "Choose"), Hint("←", "→", label: "Change"), Hint("Return", label: "Join or host"), Hint("Esc", label: joining == nil ? "Back" : "Cancel")]) {
      HStack(alignment: .top, spacing: 30 * u) {
        VStack(alignment: .leading, spacing: 0) {
          HStack(spacing: 12 * u) {
            Words("Matches near you", .heading)
            Spacer()
            if model.lanState == .searching { Waiting(text: "Searching") }
          }
          .frame(height: 40 * u)
          Group { if let joining { join(joining) } else { games } }.padding(.top, 10 * u)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        VStack(alignment: .leading, spacing: 0) {
          Words("Host a match", .heading).frame(height: 40 * u)
          VStack(alignment: .leading, spacing: 4 * u) {
            StepRow.players(model.settings.matchPlayers) { model.settings.matchPlayers = $0 }
            StepRow.skill(model.settings.botSkill) { model.settings.botSkill = $0 }
            StepRow.season(model)
            StepRow.dayTime(model)
            MenuButton("host", "Open a lobby", main: true, enabled: joining == nil) {
              model.play(.start)
              model.send(.hostLAN(players: model.settings.matchPlayers, botSkill: model.settings.botSkill))
            }
            .padding(.top, 16 * u).padding(.leading, 12 * u).padding(.bottom, 10 * u)
          }
          .padding(12 * u).glass().padding(.top, 10 * u)
          Words("Your Mac runs the match, so keep it awake and close to the router.", .note, Theme.mist).fixedSize(horizontal: false, vertical: true).padding(.top, 14 * u).padding(.leading, 4 * u)
        }
        .frame(width: min(480, stage.width * 0.37) * u)
      }
    }
    .onAppear {
      if joining != nil { model.lanState = .searching }
      model.send(.browseLAN)
    }
    .onDisappear {
      model.send(.stopBrowsingLAN)
      model.lanState = .searching
    }
    .onChange(of: model.errorMessage) { if joining != nil, model.errorMessage != nil { model.lanState = .searching } }
    .onChange(of: joining) { focus.focus(joining == nil ? "host" : "cancel") }
    .task { try? await Task.sleep(for: .seconds(5)); waited = true }
  }

  private func join(_ host: String) -> some View {
    VStack(alignment: .leading, spacing: 20 * u) {
      Waiting(text: "Joining \(host)", size: 20)
      Words("This takes a second or two. If nothing happens, the host may have closed the lobby.", .body, size: 15.5, Theme.mist).lineSpacing(4 * u).fixedSize(horizontal: false, vertical: true)
      MenuButton("cancel", "Cancel") { model.play(.back); model.lanState = .searching; model.send(.leave) }
    }
    .padding(26 * u).frame(maxWidth: .infinity, alignment: .leading).glass()
  }

  @ViewBuilder private var games: some View {
    switch model.lanState {
    case .notPermitted:
      Notice(icon: "lock.shield", title: "macOS keeps HuskyFight off your network",
             text: "Open System Settings, go to Privacy & Security, then Local Network, and switch on HuskyFight. The search goes on by itself afterwards.", ink: Theme.amber) {
        MenuButton("privacy", "Open System Settings") {
          if let l = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_LocalNetwork") { NSWorkspace.shared.open(l) }
        }
      }
    case .failed(let text):
      Notice(icon: "exclamationmark.triangle", title: "No connection", text: text, ink: Theme.amber) {
        MenuButton("retry", "Try again") { model.lanState = .searching; model.send(.stopBrowsingLAN); model.send(.browseLAN) }
      }
    case .searching, .joining:
      if model.lanGames.isEmpty {
        Notice(icon: "wifi", title: waited ? "Nobody is hosting yet" : "Looking around",
               text: waited
                 ? "Everybody has to be on the same network, without a VPN. Guest and campus networks often keep devices apart. A phone’s hotspot or a cable helps. Or open a lobby yourself and let the others find you."
                 : "Matches appear here as soon as somebody opens a lobby.", ink: Theme.ice) { EmptyView() }
      } else {
        MenuScroll {
          VStack(spacing: 8 * u) { ForEach(model.lanGames) { GameCard(game: $0) } }.padding(.vertical, 4 * u)
        }
      }
    }
  }
}

/// A value between two arrows.
struct StepRow: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(AppModel.self) private var model
  @Environment(\.menuScope) private var scope
  @Environment(\.unit) private var u
  let id: String
  let title: String
  let value: String
  let less: Bool, more: Bool
  let change: (Int) -> Void

  /// One of a list, in its order.
  private init<T: Equatable>(_ id: String, _ title: String, _ all: [T], _ now: T, _ name: (T) -> String, set: @escaping (T) -> Void) {
    let i = all.firstIndex(of: now) ?? 0
    self.id = id; self.title = title; value = name(now); less = i > 0; more = i < all.count - 1
    change = { set(all[min(max(i + $0, 0), all.count - 1)]) }
  }

  static func players(_ n: Int, atLeast: Int = 10, set: @escaping (Int) -> Void) -> StepRow {
    StepRow("players", "Players", Array(stride(from: max(10, (atLeast + 4) / 5 * 5), through: 40, by: 5)), n, { "\($0)" }, set: set)
  }
  static func skill(_ v: Float, set: @escaping (Float) -> Void) -> StepRow { StepRow("skill", "Bots", BotSkill.allCases, BotSkill.nearest(v), \.title) { set($0.value) } }
  @MainActor static func season(_ m: AppModel) -> StepRow { StepRow("season", "Season", Season.allCases, m.settings.season, \.title) { m.settings.season = $0 } }
  @MainActor static func dayTime(_ m: AppModel) -> StepRow { StepRow("time", "Time of day", DayTime.allCases, m.settings.dayTime, \.title) { m.settings.dayTime = $0 } }

  private func turn(_ d: Int) {
    guard d < 0 ? less : more else { return }
    change(d)
    model.play(.change)
  }

  var body: some View {
    let on = focus.has(id, in: scope)
    HStack(spacing: 0) {
      Words(title, .strong)
      Spacer(minLength: 8 * u)
      arrow("chevron.left", -1, less, on)
      Words(value, .strong, size: 17).lineLimit(1).minimumScaleFactor(0.8).frame(width: 118 * u)
      arrow("chevron.right", 1, more, on)
    }
    .padding(.leading, 18 * u).padding(.trailing, 10 * u)
    .frame(height: 50 * u)
    .background { RowGlow(on: on) }
    .contentShape(Rectangle())
    .focusable(id, adjust: turn, act: { turn(1) })
    .accessibilityElement(children: .ignore).accessibilityLabel(title).accessibilityValue(value)
    .accessibilityAdjustableAction { turn($0 == .increment ? 1 : -1) }
  }

  private func arrow(_ icon: String, _ d: Int, _ can: Bool, _ on: Bool) -> some View {
    Button { focus.focus(id); turn(d) } label: {
      Image(systemName: icon).font(.system(size: 14 * u, weight: .heavy)).foregroundStyle((can ? Theme.snow : Theme.haze).color(can ? 1 : 0.4))
        .frame(width: 34 * u, height: 32 * u)
        .background(SkateCut().fill(can ? (on ? Theme.red.color : Theme.raised.color) : Theme.raised.color(0.4)))
        .contentShape(Rectangle())
    }
    .buttonStyle(.plain).focusEffectDisabled()
  }
}

/// Three flakes that light up one after the other.
struct Waiting: View {
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  let text: String
  var size: CGFloat = 14
  var body: some View {
    HStack(spacing: 10 * u) {
      TimelineView(.periodic(from: .now, by: 0.35)) { t in
        let k = Int(t.date.timeIntervalSinceReferenceDate / 0.35) % 3
        HStack(spacing: 6 * u) {
          ForEach(0..<3) { i in
            Flake().stroke(Theme.ice.color(calm || i == k ? 1 : 0.35), style: StrokeStyle(lineWidth: max(1, 1.4 * u), lineCap: .round)).frame(width: 14 * u, height: 14 * u)
          }
        }
      }
      Words(text, size > 15 ? .strong : .note, size: size, size > 15 ? Theme.snow : Theme.mist).lineLimit(1)
    }
  }
}

struct Notice<Actions: View>: View {
  @Environment(\.unit) private var u
  let icon: String
  let title: String
  let text: String
  let ink: Ink
  @ViewBuilder let actions: Actions

  var body: some View {
    HStack(alignment: .top, spacing: 20 * u) {
      Image(systemName: icon).font(.system(size: 28 * u, weight: .semibold)).foregroundStyle(ink.color).frame(width: 40 * u)
      VStack(alignment: .leading, spacing: 8 * u) {
        Words(title, .strong, size: 19).fixedSize(horizontal: false, vertical: true)
        Words(text, .body, size: 15.5, Theme.mist).lineSpacing(4 * u).fixedSize(horizontal: false, vertical: true)
        actions.padding(.top, 12 * u)
      }
      Spacer(minLength: 0)
    }
    .padding(26 * u).glass()
  }
}

private struct GameCard: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  let game: LANGame

  var body: some View {
    let full = game.players >= game.capacity, open = game.isCompatible && !full
    let state = !game.isCompatible ? "Runs another version of HuskyFight" : full ? "Full" : game.inProgress ? "Match is on. You can watch until the next one." : "Waiting in the lobby"
    Press("game-\(game.id)", enabled: open, action: {
      model.play(.select)
      model.lanState = .joining(game.hostName)
      model.send(.joinLAN(game))
    }) { s in
      HStack(spacing: 16 * u) {
        VStack(alignment: .leading, spacing: 3 * u) {
          Words(game.hostName, .strong, size: 19, Theme.snow, open ? 1 : 0.6).lineLimit(1)
          Words(state, .note, game.isCompatible ? Theme.mist : Theme.amber).lineLimit(1)
        }
        Spacer(minLength: 8 * u)
        VStack(alignment: .trailing, spacing: 2 * u) {
          Words("\(game.players) / \(game.capacity)", .number, size: 24, Theme.snow, open ? 1 : 0.6)
          Words("people", .caps, size: 10.5, Theme.mist)
        }
        if open {
          Words(game.inProgress ? "Watch" : "Join", .heading, size: 18).lineLimit(1).fixedSize().frame(width: 96 * u, height: 36 * u)
            .background(SkateCut().fill(s.focused ? Theme.red.color : Theme.raised.color))
        }
      }
      .padding(.leading, 22 * u).padding(.trailing, 18 * u)
      .frame(height: 74 * u)
      .background { RowGlow(on: s.focused) }
      .glass(radius: 6, strength: 0.8)
    }
    .accessibilityLabel("\(game.hostName), \(state)")
  }
}

// MARK: Lobby

struct LobbyScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFlow.self) private var flow
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @ViewState private var starting = false

  var body: some View {
    let l = model.lobby ?? Lobby(), bots = max(0, l.totalPlayers - l.players.count)
    let panel = min(420, stage.width * 0.32), wide = stage.width - 2 * MenuMargin.side(stage) - panel - 30
    let columns = Array(repeating: GridItem(.flexible(), spacing: 12 * u), count: max(2, Int(wide / 265)))
    MenuPage(l.isHost ? "Your lobby" : "\(l.hostName)’s lobby", l.isHost ? "The others find it under Play on the LAN." : "The host starts the match.",
             hints: l.isHost ? [Hint("↑", "↓", label: "Choose"), Hint("←", "→", label: "Change"), Hint("Return", label: "Start"), Hint("Esc", label: "Close")] : [Hint("Esc", label: "Leave")]) {
      HStack(alignment: .top, spacing: 30 * u) {
        VStack(alignment: .leading, spacing: 10 * u) {
          HStack(alignment: .firstTextBaseline, spacing: 12 * u) {
            Words("On board", .heading)
            Words((l.players.count == 1 ? "1 person" : "\(l.players.count) people") + (bots == 0 ? ", no bots" : bots == 1 ? " and 1 bot" : " and \(bots) bots"), .body, Theme.mist)
          }
          .frame(height: 40 * u)
          MenuScroll {
            LazyVGrid(columns: columns, spacing: 12 * u) { ForEach(l.players) { PassengerCard(player: $0) } }.padding(.vertical, 4 * u)
          }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        VStack(alignment: .leading, spacing: 0) {
          Words("The match", .heading).frame(height: 40 * u)
          VStack(spacing: 4 * u) {
            if l.isHost {
              StepRow.players(l.totalPlayers, atLeast: l.players.count) { rules($0, l.botSkill) }
              StepRow.skill(l.botSkill) { rules(l.totalPlayers, $0) }
              StepRow.season(model)
              StepRow.dayTime(model)
            } else {
              fact("Players", "\(l.totalPlayers)")
              fact("Bots", BotSkill.nearest(l.botSkill).title)
              fact("Season", l.season.title)
              fact("Time of day", l.dayTime.title)
            }
          }
          .padding(10 * u).glass().padding(.top, 10 * u)
          if l.isHost {
            MenuButton("start", starting ? "Boarding" : "Start the match", main: true, enabled: !starting, width: panel) {
              starting = true
              model.play(.start)
              model.send(.startLobbyMatch)
            }
            .padding(.top, 24 * u)
          } else {
            Waiting(text: "Waiting for \(l.hostName)", size: 17).padding(.top, 28 * u).padding(.leading, 6 * u)
          }
          MenuButton("leave", l.isHost ? "Close the lobby" : "Leave", width: panel) { model.play(.select); flow.question = .leaveLobby(model) }.padding(.top, 18 * u)
        }
        .frame(width: panel * u)
      }
    }
    .task(id: starting) { if starting { try? await Task.sleep(for: .seconds(8)); starting = false } }
  }

  /// Shown at once, and kept for the next match.
  private func rules(_ players: Int, _ skill: Float) {
    model.lobby?.totalPlayers = players
    model.lobby?.botSkill = skill
    model.settings.matchPlayers = players
    model.settings.botSkill = skill
    model.send(.lobbySettings(players: players, botSkill: skill))
  }

  private func fact(_ name: String, _ value: String) -> some View {
    HStack { Words(name, .body, Theme.mist); Spacer(); Words(value, .strong, size: 17) }.padding(.horizontal, 18 * u).frame(height: 44 * u)
  }
}

private struct PassengerCard: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  let player: LobbyPlayer
  var body: some View {
    let skin = model.roster.first { $0.id == player.skin }
    HStack(spacing: 14 * u) {
      Badge(skin: skin).frame(width: 60 * u, height: 52 * u)
      VStack(alignment: .leading, spacing: 3 * u) {
        Words(player.name, .strong, size: 17).lineLimit(1)
        Words(skin?.name ?? "Student", .note, Theme.mist).lineLimit(1)
      }
      Spacer(minLength: 0)
      if player.isHost { Tag(text: "Host", ink: Theme.amber) } else if player.isLocal { Tag(text: "You", ink: Theme.ice) }
    }
    .padding(.horizontal, 14 * u).frame(height: 80 * u)
    .glass(radius: 8, strength: player.isLocal ? 0.95 : 0.8)
    .overlay { if player.isLocal { RoundedRectangle(cornerRadius: 8 * u, style: .continuous).strokeBorder(Theme.ice.color(0.7), lineWidth: max(1, 1.5 * u)) } }
  }
}

struct Tag: View {
  @Environment(\.unit) private var u
  let text: String
  let ink: Ink
  var body: some View {
    Words(text, .caps, size: 10.5, Theme.night).fixedSize().padding(.horizontal, 8 * u).frame(height: 19 * u).background(SkateCut().fill(ink.color))
  }
}
