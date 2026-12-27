import AppKit
import HFCore
import SwiftUI

/// State that outlives a single screen.
@MainActor @Observable
final class MenuFlow {
  var question: Question?
  var tab = SettingsTab.graphics
  /// Settings can be opened from the main menu and from a paused match.
  @ObservationIgnored var settingsFrom = AppModel.Screen.mainMenu
}

/// Every menu of the game, drawn over the live scene. Shows nothing while `model.screen` is `.inGame`.
/// Put it into a `MenuHost`, which lets the pointer through to the game during play.
public struct MenuRoot: View {
  @Environment(\.accessibilityReduceMotion) private var systemCalm
  @ViewState private var focus = MenuFocus()
  @ViewState private var flow = MenuFlow()
  private let model: AppModel

  public init(model: AppModel) { self.model = model }

  public var body: some View {
    GeometryReader { g in
      let u = MenuScale.unit(g.size), calm = systemCalm || model.settings.reduceMotion
      ZStack {
        if model.screen != .inGame {
          Backdrop(screen: model.screen)
          screen.environment(\.menuScope, "\(model.screen)").id("\(model.screen)")
            .transition(calm ? .opacity : .asymmetric(insertion: .opacity.combined(with: .offset(x: 22 * u)), removal: .opacity.animation(.easeOut(duration: 0.08))))
        }
        if let q = flow.question { DialogView(question: q) { answer($0) }.id(q.id).transition(.opacity) }
        if let n = model.notice { NoticeLine(text: n, playing: model.screen == .inGame).transition(.opacity) }
      }
      .frame(width: g.size.width, height: g.size.height)
      .environment(\.unit, u)
      .environment(\.stage, CGSize(width: g.size.width / u, height: g.size.height / u))
      .environment(\.calm, calm)
      .animation(.easeOut(duration: calm ? 0.1 : 0.2), value: model.screen)
      .animation(.easeOut(duration: 0.12), value: flow.question != nil)
      .animation(.easeOut(duration: 0.15), value: model.notice)
    }
    .ignoresSafeArea()
    .environment(model).environment(focus).environment(flow)
    .environment(\.colorScheme, .dark)
    .background(KeyCatcher(model: model, focus: focus))
    .onAppear {
      KeyNames.refresh()
      focus.sound = { [model] in model.play($0) }
      enter(from: nil)
      showError()
    }
    .onChange(of: model.screen) { old, _ in
      // A question belongs to the screen that asked it.
      flow.question = nil
      enter(from: old)
      showError()
    }
    .onChange(of: model.errorMessage) { showError() }
    .onChange(of: model.graphicsFailed) { flow.question = nil; showError() }
    .onChange(of: flow.question?.id) {
      if flow.question != nil { enterQuestion() } else { enter(from: model.screen, again: true); showError() }
    }
  }

  @ViewBuilder private var screen: some View {
    switch model.screen {
    case .loading: LoadingScreen()
    case .mainMenu: TitleScreen()
    case .skins: SkinScreen()
    case .solo: SoloScreen()
    case .lan: LANScreen()
    case .lobby: LobbyScreen()
    case .settings: SettingsScreen()
    case .credits: CreditsScreen()
    case .paused: PauseScreen()
    case .results: ResultsScreen()
    case .inGame: EmptyView()
    }
  }

  // MARK: Focus and the way back

  /// again: a dialog was closed, so the focus goes back to where it was.
  private func enter(from old: AppModel.Screen?, again: Bool = false) {
    let s = model.screen
    if s == .settings, let old, old != .settings { flow.settingsFrom = old == .inGame ? .paused : old }
    let first = switch s {
    case .loading: "quit"
    case .mainMenu: "solo"
    case .skins: "done"
    case .solo: "start"
    case .lan: "host"
    case .lobby: model.lobby?.isHost == true ? "start" : "leave"
    case .settings: "tab"
    case .credits: "back"
    case .paused: "resume"
    case .results: "again"
    case .inGame: ""
    }
    if s == .paused || s == .settings { KeyNames.refresh() }
    focus.enter("\(s)", first: first, remembers: again || s == .mainMenu || (s == .paused && old == .settings))
    focus.back = { back() }
  }

  private func enterQuestion() {
    guard let q = flow.question else { return }
    focus.enter(q.scope, first: q.yesFirst || q.no == nil ? "yes" : "no", remembers: false)
    focus.back = { answer(false) }
  }

  private func answer(_ yes: Bool) {
    guard let q = flow.question else { return }
    flow.question = nil
    if yes || q.no == nil { model.play(.select); q.action() } else { model.play(.back) }
  }

  private func back() {
    switch model.screen {
    case .mainMenu: flow.question = .quit(model)
    case .skins, .solo, .credits: model.screen = .mainMenu
    case .lan:
      if case .joining = model.lanState { model.lanState = .searching; model.send(.leave) } else { model.screen = .mainMenu }
    case .lobby: flow.question = .leaveLobby(model)
    case .settings: model.screen = flow.settingsFrom
    case .paused: model.send(.resume)
    case .results: model.send(.leave)
    case .loading, .inGame: break
    }
  }

  /// The loading screen shows errors itself. During play they wait for the next menu.
  private func showError() {
    if model.graphicsFailed {
      flow.question = Question(title: "The graphics have stopped", text: "The graphics chip reported an error, so HuskyFight stopped drawing at once to protect your Mac. Quit and start it again to go on.", yes: "Quit") { model.send(.quit) }
      return
    }
    guard let text = model.errorMessage, model.screen != .loading, model.screen != .inGame, flow.question == nil else { return }
    model.play(.refuse)
    flow.question = Question(title: model.errorTitle, text: text, yes: "OK") { model.errorMessage = nil }
  }
}

extension Question {
  @MainActor static func quit(_ m: AppModel) -> Question {
    Question(title: "Quit HuskyFight?", text: "The campus will still be here tomorrow.", yes: "Quit", no: "Stay", yesFirst: false) { m.send(.quit) }
  }
  @MainActor static func leaveLobby(_ m: AppModel) -> Question {
    m.lobby?.isHost == true
      ? Question(title: "Close the lobby?", text: "You are the host. Everybody else goes back to the main menu.", yes: "Close it", no: "Stay", yesFirst: false) { m.send(.leave) }
      : Question(title: "Leave the lobby?", text: "You can join again until the match starts.", yes: "Leave", no: "Stay", yesFirst: false) { m.send(.leave) }
  }
  @MainActor static func leaveMatch(_ m: AppModel) -> Question {
    let shared = m.lobby != nil
    let text = !shared ? "This match ends here and will not be saved."
      : m.lobby?.isHost == true ? "You are the host, so the match ends for everybody." : "The others play on without you."
    return Question(title: "Leave the match?", text: text, yes: "Leave", no: "Stay", yesFirst: false) { m.send(.leave) }
  }
}

/// Darkens the scene where text stands and leaves the stage of the character free.
private struct Backdrop: View {
  @Environment(\.unit) private var u
  let screen: AppModel.Screen

  var body: some View {
    let n = Theme.night
    ZStack {
      switch screen {
      case .loading: n.color
      case .mainMenu, .paused:
        LinearGradient(stops: [.init(color: n.color(0.94), location: 0), .init(color: n.color(0.82), location: 0.26), .init(color: n.color(0.36), location: 0.46), .init(color: n.color(screen == .paused ? 0.34 : 0), location: 0.62)],
                       startPoint: .leading, endPoint: .trailing)
        LinearGradient(stops: [.init(color: n.color(0.5), location: 0), .init(color: n.color(0), location: 0.2), .init(color: n.color(0), location: 0.82), .init(color: n.color(0.7), location: 1)], startPoint: .top, endPoint: .bottom)
      case .skins:
        LinearGradient(stops: [.init(color: n.color(0.92), location: 0), .init(color: n.color(0.74), location: 0.24), .init(color: n.color(0), location: 0.42),
                               .init(color: n.color(0), location: 0.6), .init(color: n.color(0.7), location: 0.76), .init(color: n.color(0.9), location: 1)], startPoint: .leading, endPoint: .trailing)
        LinearGradient(stops: [.init(color: n.color(0.6), location: 0), .init(color: n.color(0), location: 0.2), .init(color: n.color(0), location: 0.8), .init(color: n.color(0.7), location: 1)], startPoint: .top, endPoint: .bottom)
      case .solo:
        LinearGradient(stops: [.init(color: n.color(0.94), location: 0), .init(color: n.color(0.88), location: 0.48), .init(color: n.color(0.2), location: 0.66), .init(color: n.color(0.05), location: 0.8)], startPoint: .leading, endPoint: .trailing)
        LinearGradient(stops: [.init(color: n.color(0.4), location: 0), .init(color: n.color(0), location: 0.2), .init(color: n.color(0), location: 0.82), .init(color: n.color(0.7), location: 1)], startPoint: .top, endPoint: .bottom)
      default: n.color(0.8)
      }
    }
    .contentShape(Rectangle())
  }
}

/// One line over everything, during play below the compass.
private struct NoticeLine: View {
  @Environment(\.unit) private var u
  let text: String
  let playing: Bool
  var body: some View {
    HStack(spacing: 12 * u) {
      SkateCut().fill(Theme.amber.color).frame(width: 14 * u, height: 18 * u)
      Words(text, .strong, size: 15.5).lineLimit(2).multilineTextAlignment(.center)
    }
    .padding(.horizontal, 20 * u).padding(.vertical, 11 * u)
    .glass(radius: 8, strength: 0.94)
    .frame(maxWidth: 760 * u)
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    .padding(.top, (playing ? 128 : 16) * u)
    .allowsHitTesting(false)
  }
}

/// The view that belongs into the window, above the game's own view and as large as that. During play it lets every
/// pointer event through. The keyboard is taken over in the menus and left alone during play, whoever is the first responder.
///
///     let menus = MenuHost(model: model)
///     menus.frame = root.bounds
///     menus.autoresizingMask = [.width, .height]
///     root.addSubview(menus)
public final class MenuHost: NSView {
  private let model: AppModel
  private let host: NSHostingView<MenuRoot>

  public init(model: AppModel) {
    self.model = model
    host = NSHostingView(rootView: MenuRoot(model: model))
    super.init(frame: .zero)
    // The menus fill the window whatever its size, also under a transparent title bar.
    host.sizingOptions = []
    host.safeAreaRegions = []
    host.autoresizingMask = [.width, .height]
    addSubview(host)
  }

  @available(*, unavailable) required init?(coder _: NSCoder) { fatalError("not used") }

  public override func acceptsFirstMouse(for _: NSEvent?) -> Bool { true }
  public override func hitTest(_ p: NSPoint) -> NSView? { model.screen == .inGame ? nil : super.hitTest(p) }
}
