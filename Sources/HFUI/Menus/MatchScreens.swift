import HFCore
import SwiftUI

// MARK: Pause

struct PauseScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFlow.self) private var flow
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @Namespace private var slab

  var body: some View {
    let shared = model.lobby != nil
    HStack(alignment: .top, spacing: 40 * u) {
      VStack(alignment: .leading, spacing: 0) {
        Words("Paused", .title, size: 84)
        Words(shared ? "The match goes on without you." : "The match waits for you.", .body, size: 17, shared ? Theme.amber : Theme.mist).padding(.top, 2 * u)
        Spacer(minLength: 16 * u)
        VStack(alignment: .leading, spacing: 4 * u) {
          SlabItem(id: "resume", title: "Resume", slab: slab) { model.play(.select); model.send(.resume) }
          SlabItem(id: "settings", title: "Settings", slab: slab) { model.play(.select); model.screen = .settings }
          SlabItem(id: "leave", title: "Leave the match", slab: slab) { model.play(.select); flow.question = .leaveMatch(model) }
        }
        Spacer(minLength: 16 * u)
        Spacer(minLength: 16 * u)
        HintBar(hints: [Hint("↑", "↓", label: "Choose"), Hint("Return", label: "Select"), Hint("Esc", label: "Resume")])
      }
      .frame(width: 480 * u, alignment: .leading)
      Spacer(minLength: 0)
      KeyCard().frame(maxHeight: .infinity, alignment: .center)
    }
    .padding(.horizontal, MenuMargin.side(stage) * u).padding(.top, 60 * u).padding(.bottom, 30 * u)
  }
}

/// The keys as they are bound now.
private struct KeyCard: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u

  var body: some View {
    let b = model.settings.bindings
    func k(_ a: GameAction) -> String { b[a].map(KeyNames.label) ?? "None" }
    let lines: [(name: String, keys: [String])] = [
      ("Move", [k(.forward), k(.left), k(.back), k(.right)]), ("Sprint", [k(.sprint)]), ("Jump, open the glider", [k(.jump)]), ("Crouch", [k(.crouch)]),
      ("Fire", ["Left button"]), ("Aim", ["Right button"]), ("Reload", [k(.reload)]), ("Pick up, open", [k(.interact)]),
      ("Change item", ["Wheel", "\(k(.slot1)) – \(k(.slot5))"]), ("Drop item", [k(.drop)]), ("Swap shoulder", [k(.swapShoulder)]),
      ("Campus map", [k(.map)]), ("Mark a spot", [k(.mark)]), ("Emote", [k(.emote)]), ("Scoreboard", [k(.scoreboard)]),
    ]
    return VStack(alignment: .leading, spacing: 0) {
      Words("Your keys", .heading).padding(.bottom, 10 * u)
      ForEach(lines.indices, id: \.self) { i in
        HStack(spacing: 6 * u) {
          Words(lines[i].name, .body, size: 15, Theme.mist)
          Spacer(minLength: 16 * u)
          ForEach(lines[i].keys, id: \.self) { KeyCap($0, size: 12) }
        }
        .frame(height: 35 * u)
        .overlay(alignment: .bottom) { if i < lines.count - 1 { Theme.frost.color(0.08).frame(height: max(1, u)) } }
      }
    }
    .padding(26 * u).frame(width: 430 * u).glass(strength: 0.8)
  }
}

// MARK: Results

struct ResultsScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @ViewState private var starting = false

  var body: some View {
    let r = model.results ?? MatchResults(placement: 1, totalPlayers: 1, eliminations: 0, damage: 0, survivedSeconds: 0, winnerName: "Nobody", won: false)
    let size: CGFloat = r.won ? 128 : 104
    VStack(alignment: .leading, spacing: 0) {
      Spacer(minLength: 0)
      Words(r.won ? "Top dog" : "Sent on co-op", .title, size: size).lineLimit(1).fixedSize()
        .padding(.horizontal, 40 * u).frame(height: size * 0.98 * u)
        .background(Slab(stripes: 3, ink: r.won ? Theme.red : Theme.iceDeep.mixed(Theme.night, 0.35)))
      Words(headline(r), .body, size: 20, Theme.snow, 0.92).padding(.top, 22 * u)
      HStack(spacing: 0) {
        figure("Place", "#\(r.placement)", "of \(r.totalPlayers)")
        figure("Knockouts", "\(r.eliminations)", r.eliminations == 1 ? "student" : "students")
        figure("Damage", "\(r.damage)", "points")
        figure("Survived", String(format: "%d:%02d", r.survivedSeconds / 60, r.survivedSeconds % 60), "minutes", last: true)
      }
      .padding(.vertical, 24 * u).glass()
      .padding(.top, 34 * u)
      HStack(spacing: 18 * u) {
        if model.lobby != nil {
          MenuButton("again", "Back to lobby", main: true) { model.play(.select); model.screen = .lobby }
          MenuButton("menu", "Leave") { model.play(.back); model.send(.leave) }
        } else {
          MenuButton("again", starting ? "Boarding" : "Play again", main: true, enabled: !starting) {
            starting = true
            model.play(.start)
            model.send(.startSolo(players: model.settings.matchPlayers, botSkill: model.settings.botSkill))
          }
          MenuButton("menu", "Main menu") { model.play(.back); model.send(.leave) }
        }
      }
      .padding(.top, 34 * u)
      Spacer(minLength: 0)
      Spacer(minLength: 0)
      HintBar(hints: [Hint("←", "→", label: "Choose"), Hint("Return", label: "Select"), Hint("Esc", label: model.lobby == nil ? "Main menu" : "Leave")])
    }
    .frame(maxWidth: 1240 * u, maxHeight: .infinity, alignment: .leading)
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, MenuMargin.side(stage) * u).padding(.top, 50 * u).padding(.bottom, 30 * u)
    .task(id: starting) { if starting { try? await Task.sleep(for: .seconds(6)); starting = false } }
  }

  private func headline(_ r: MatchResults) -> String {
    if r.won { return r.eliminations == 0 ? "Not a single knockout, and still the last one in the snow." : "Last one standing. The campus is yours until Monday." }
    if r.placement == 2 { return "\(r.winnerName) took the title. One snowball made the difference." }
    if r.placement <= 10 { return "\(r.winnerName) is Top Dog. You made the dean’s list." }
    return "\(r.winnerName) is Top Dog. See you after the next work term."
  }

  private func figure(_ name: String, _ value: String, _ unit: String, last: Bool = false) -> some View {
    VStack(spacing: 2 * u) {
      Words(name, .caps, Theme.ice)
      Words(value, .number, size: 60).lineLimit(1).minimumScaleFactor(0.6)
      Words(unit, .note, Theme.mist)
    }
    .frame(maxWidth: .infinity)
    .overlay(alignment: .trailing) { if !last { Theme.frost.color(0.16).frame(width: max(1, u)).padding(.vertical, 8 * u) } }
  }
}
