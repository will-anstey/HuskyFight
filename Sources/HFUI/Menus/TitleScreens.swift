import HFCore
import SwiftUI

// MARK: Loading

struct LoadingScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @Environment(\.calm) private var calm
  @ViewState private var tip = Int.random(in: 0..<Tips.all.count)

  var body: some View {
    ZStack {
      Rink().opacity(0.5)
      VStack(alignment: .leading, spacing: 0) {
        Spacer()
        Wordmark(size: 132)
        Words("Forty students. One nor’easter.", .caps, size: 16, Theme.ice).padding(.top, 20 * u)
        Spacer()
        if let e = model.errorMessage {
          VStack(alignment: .leading, spacing: 18 * u) {
            Words("The campus is closed today", .heading)
            Words(e, .body, Theme.mist).lineSpacing(3 * u).fixedSize(horizontal: false, vertical: true)
            MenuButton("quit", "Quit", main: true) { model.send(.quit) }.padding(.top, 8 * u)
          }
          .padding(28 * u).frame(maxWidth: 720 * u, alignment: .leading).glass()
        } else {
          HStack(alignment: .firstTextBaseline) {
            Words(model.loadingMessage, .strong, size: 18).lineLimit(1)
            Spacer()
            Words("\(Int(model.loadingProgress * 100)) %", .number, size: 28).monospacedDigit()
          }
          IceBar(progress: CGFloat(model.loadingProgress)).frame(height: 40 * u).padding(.top, 6 * u)
          HStack(alignment: .firstTextBaseline, spacing: 14 * u) {
            Words("Campus tip", .caps, Theme.amber).fixedSize()
            Words(Tips.all[tip], .body, Theme.mist).lineLimit(2).id(tip).transition(.opacity)
          }
          .frame(height: 46 * u, alignment: .topLeading).padding(.top, 26 * u)
        }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.horizontal, max(72, stage.width * 0.09) * u).padding(.vertical, 56 * u)
    }
    .task {
      while !Task.isCancelled {
        try? await Task.sleep(for: .seconds(6))
        withAnimation(.easeInOut(duration: calm ? 0 : 0.4)) { tip = (tip + 1) % Tips.all.count }
      }
    }
  }
}

enum Tips {
  static let all = [
    "Everybody starts with empty hands. The first room decides the first fight.",
    "Class year is rarity: freshman gear is everywhere, legend gear is not.",
    "Huntington Avenue is wide and has little cover. Cross it fast or cross it somewhere else.",
    "Waiting for the Green Line in a nor’easter is a decision. So is walking.",
    "Iced coffee works in every season. It heals, and it makes you faster.",
    "Steam blocks sight in both directions. Throw it, then move.",
    "A squeaky toy draws a crowd. Be somewhere else when it arrives.",
    "Swap shoulders at a corner to see around it before anybody sees you.",
    "Doors make noise. So do you when you sprint.",
    "The storm does not care about your GPA. Watch the timer.",
    "Pucks bounce once. Hallways were made for that.",
    "Supply crates are worth it, and everybody else thinks so too.",
  ]
}

/// Progress as a freshly resurfaced sheet of ice.
private struct IceBar: View {
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  let progress: CGFloat

  var body: some View {
    GeometryReader { g in
      let h = 12 * u, w = g.size.width, x = min(max(progress, 0), 1) * (w - 46 * u)
      ZStack(alignment: .bottomLeading) {
        SkateCut().fill(Theme.raised.color(0.75)).frame(height: h)
        SkateCut().stroke(Theme.frost.color(0.2), lineWidth: max(1, u)).frame(height: h)
        SkateCut().fill(LinearGradient(colors: [Theme.iceDeep.color, Theme.ice.color, Theme.snow.color], startPoint: .leading, endPoint: .trailing))
          .frame(width: x + 14 * u, height: h)
        Resurfacer().frame(width: 46 * u, height: 27 * u).offset(x: x, y: -3 * u)
      }
      .frame(maxHeight: .infinity, alignment: .bottom)
      .animation(calm ? nil : .easeOut(duration: 0.35), value: progress)
    }
  }
}

/// The machine that makes the ice smooth, seen from the side.
private struct Resurfacer: View {
  var body: some View {
    Canvas { c, s in
      let k = s.width / 46
      func box(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ r: CGFloat) -> Path { Path(roundedRect: CGRect(x: x * k, y: y * k, width: w * k, height: h * k), cornerRadius: r * k) }
      var tank = Path()
      tank.addLines([CGPoint(x: 15 * k, y: 19 * k), CGPoint(x: 15 * k, y: 6 * k), CGPoint(x: 38 * k, y: 6 * k), CGPoint(x: 44 * k, y: 13 * k), CGPoint(x: 44 * k, y: 19 * k)])
      tank.closeSubpath()
      c.fill(tank, with: .color(Theme.red.color))
      c.fill(box(2, 12, 14, 7, 1), with: .color(Theme.redBright.color))
      c.fill(box(7, 3, 2, 10, 0.5), with: .color(Theme.mist.color))
      c.fill(box(5, 9, 6, 3, 1), with: .color(Theme.glassTop.color))
      c.fill(box(17, 9, 19, 2, 0.5), with: .color(Theme.snow.color))
      c.fill(box(0, 20, 7, 3, 0.5), with: .color(Theme.mist.color))
      for x in [12.0, 33.0] {
        c.fill(Path(ellipseIn: CGRect(x: x * k, y: 16 * k, width: 9 * k, height: 9 * k)), with: .color(Theme.night.color))
        c.fill(Path(ellipseIn: CGRect(x: (x + 2.5) * k, y: 18.5 * k, width: 4 * k, height: 4 * k)), with: .color(Theme.mist.color))
      }
    }
  }
}

/// Faint markings of an ice rink, the ground of the loading screen.
private struct Rink: View {
  var body: some View {
    Canvas { c, s in
      let g = Gradient(colors: [Theme.glassTop.color, Theme.night.color])
      c.fill(Path(CGRect(origin: .zero, size: s)), with: .radialGradient(g, center: CGPoint(x: s.width * 0.72, y: s.height * 0.36), startRadius: 0, endRadius: s.width * 0.7))
      let m = CGPoint(x: s.width * 0.78, y: s.height * 0.4), r = s.height * 0.3, w = s.height * 0.006
      func line(_ x: CGFloat, _ k: CGFloat, _ i: Ink, _ a: Double) { c.fill(Path(CGRect(x: x - w * k / 2, y: 0, width: w * k, height: s.height)), with: .color(i.color(a))) }
      line(m.x, 3, Theme.red, 0.3)
      line(m.x - s.height * 0.62, 3, Theme.iceDeep, 0.26)
      c.stroke(Path(ellipseIn: CGRect(x: m.x - r, y: m.y - r, width: 2 * r, height: 2 * r)), with: .color(Theme.iceDeep.color(0.34)), lineWidth: w)
      c.fill(Path(ellipseIn: CGRect(x: m.x - w * 3, y: m.y - w * 3, width: w * 6, height: w * 6)), with: .color(Theme.iceDeep.color(0.5)))
      // Marks that skates have left.
      var g2 = SeededRandom(seed: 11)
      for _ in 0..<70 {
        let x = CGFloat(g2.float(0, 1)) * s.width, y = CGFloat(g2.float(0, 1)) * s.height, l = CGFloat(g2.float(0.05, 0.28)) * s.height, a = CGFloat(g2.float(-0.5, 0.5)), b = CGFloat(g2.float(-0.3, 0.3))
        var p = Path()
        p.move(to: CGPoint(x: x, y: y))
        p.addQuadCurve(to: CGPoint(x: x + cos(a) * l, y: y + sin(a) * l), control: CGPoint(x: x + cos(a + b) * l * 0.5, y: y + sin(a + b) * l * 0.5))
        c.stroke(p, with: .color(Theme.frost.color(Double(g2.float(0.03, 0.1)))), lineWidth: max(0.7, s.height * 0.0011))
      }
    }
  }
}

// MARK: Main menu

/// A line of the large menus. A red slab slides to the one that has the focus.
struct SlabItem: View {
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  let id: String
  let title: String
  let slab: Namespace.ID
  var size: CGFloat = 38
  let action: () -> Void

  var body: some View {
    Press(id, action: action) { s in
      Words(title, .heading, size: size, Theme.snow, s.focused ? 1 : 0.8).lineLimit(1).fixedSize()
        .padding(.horizontal, 22 * u)
        .frame(height: size * 1.42 * u)
        .background { if s.focused { Slab().matchedGeometryEffect(id: "slab", in: slab) } }
        .offset(x: s.focused ? 0 : -22 * u)
        .brightness(s.pressed ? -0.1 : 0)
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(calm ? nil : .snappy(duration: 0.16), value: s.focused)
    }
    .accessibilityLabel(title)
  }
}

struct TitleScreen: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFocus.self) private var focus
  @Environment(MenuFlow.self) private var flow
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  @Namespace private var slab

  private var items: [(id: String, title: String, note: String, action: () -> Void)] {
    [("solo", "Play against bots", "One match on this Mac, up to 40 students. It waits for you when you pause.", { go(.solo) }),
     ("lan", "Play on the LAN", "Host a match for the people around you, or join theirs.", { go(.lan) }),
     ("skins", "Characters", "Hockey players, huskies and one student from every college.", { go(.skins) }),
     ("settings", "Settings", "Graphics, keys, sound and the display during play.", { go(.settings) }),
     ("credits", "Credits", "Who and what this game is made of.", { go(.credits) }),
     ("quit", "Quit", "Back to the desktop.", { model.play(.select); flow.question = .quit(model) })]
  }

  private func go(_ s: AppModel.Screen) { model.play(.select); model.screen = s }

  var body: some View {
    ZStack(alignment: .topTrailing) {
      VStack(alignment: .leading, spacing: 0) {
        Wordmark()
        Words("Forty students. One nor’easter.", .caps, size: 13.5, Theme.ice).padding(.top, 14 * u)
        Spacer(minLength: 16 * u)
        VStack(alignment: .leading, spacing: 4 * u) {
          ForEach(items, id: \.id) { i in SlabItem(id: i.id, title: i.title, slab: slab, action: i.action) }
        }
        .frame(width: 520 * u)
        Words(items.first { focus.has($0.id, in: "mainMenu") }?.note ?? "", .body, Theme.mist).lineSpacing(3 * u)
          .frame(width: 440 * u, height: 50 * u, alignment: .topLeading).padding(.top, 18 * u)
        Spacer(minLength: 10 * u)
        HintBar(hints: [Hint("↑", "↓", label: "Choose"), Hint("Return", label: "Select"), Hint("Esc", label: "Quit")])
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
      PlayerCard()
      Words("Unofficial and fan-made. Not affiliated with Northeastern University.", .note, size: 13, Theme.mist, 0.9)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
    }
    .padding(.horizontal, MenuMargin.side(stage) * u).padding(.top, 54 * u).padding(.bottom, 30 * u)
  }
}

/// Name and look of the player.
struct PlayerCard: View {
  @Environment(AppModel.self) private var model
  @Environment(MenuFocus.self) private var focus
  @Environment(\.unit) private var u
  @Environment(\.menuScope) private var scope
  @FocusState private var editing: Bool
  @ViewState private var name = ""

  var body: some View {
    let skin = model.roster.first { $0.id == model.settings.skin }, on = focus.has("name", in: scope)
    HStack(spacing: 14 * u) {
      Badge(skin: skin).frame(width: 60 * u, height: 52 * u)
      VStack(alignment: .leading, spacing: 3 * u) {
        Words("Playing as", .caps, size: 11, Theme.mist)
        HStack(spacing: 8 * u) {
          TextField("", text: $name, prompt: Text("Your name").foregroundStyle(Theme.haze.color))
            .textFieldStyle(.plain).font(Words.font(.strong, 20 * u)).foregroundStyle(Theme.snow.color).tint(Theme.redBright.color)
            .focused($editing)
            .onSubmit { editing = false }
          Image(systemName: "pencil").font(.system(size: 14 * u, weight: .bold)).foregroundStyle((on ? Theme.snow : Theme.haze).color)
        }
        Words(skin?.name ?? "No character", .note, Theme.mist).lineLimit(1)
      }
    }
    .padding(.horizontal, 16 * u).padding(.vertical, 12 * u)
    .frame(width: 330 * u)
    .glass()
    .overlay(RoundedRectangle(cornerRadius: 10 * u, style: .continuous).strokeBorder(editing ? Theme.redBright.color : Theme.frost.color(on ? 0.85 : 0), lineWidth: max(1.5, 2 * u)))
    .focusable("name", act: { editing = true })
    .onAppear { name = model.settings.playerName }
    .onChange(of: model.settings.playerName) { _, now in if !editing { name = now } }
    .onChange(of: name) { if name.count > Self.limit { name = String(name.prefix(Self.limit)) } }
    .onChange(of: editing) { _, now in if now { focus.focus("name") } else { commit() } }
    .onDisappear { commit() }
  }

  /// As long as the network allows, see PlayerName in HFNet.
  private static let limit = 20

  private func commit() {
    let t = name.trimmingCharacters(in: .whitespacesAndNewlines)
    if t.isEmpty { name = model.settings.playerName } else { name = t; if t != model.settings.playerName { model.settings.playerName = t } }
  }
}

/// A character's colour with its initials, for places without the 3D model.
struct Badge: View {
  @Environment(\.unit) private var u
  let skin: SkinDef?
  var body: some View {
    let ink = skin.map { Ink(linear: $0.accent) } ?? Theme.haze
    let light = ink.brightness > 0.45
    GeometryReader { g in
      SkateCut().fill(LinearGradient(colors: [ink.color, ink.mixed(Theme.night, 0.35).color], startPoint: .top, endPoint: .bottom))
        .overlay(SkateCut().stroke(Theme.frost.color(0.45), lineWidth: max(1, u)))
        .overlay(Words(initials, .heading, size: g.size.height * 0.5 / u, light ? Theme.night : Theme.snow).lineLimit(1).fixedSize())
    }
  }
  private var initials: String {
    guard let n = skin?.name else { return "?" }
    return String(n.split(separator: " ").prefix(2).compactMap(\.first))
  }
}
