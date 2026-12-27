import CoreText
import HFCore
import SwiftUI

// The shared look of the menus. Sizes are in units: the design is made for a window of 1512 x 945 points, and the
// environment's `unit` is the size of one unit in this window. Text is laid out at its final size, so it stays sharp.

private struct UnitKey: EnvironmentKey { static let defaultValue: CGFloat = 1 }
private struct StageKey: EnvironmentKey { static let defaultValue = CGSize(width: 1512, height: 945) }
private struct CalmKey: EnvironmentKey { static let defaultValue = false }

/// SwiftUI's `@State`. That name is a macro in the macOS 27 SDK, and its plug-in only comes with Xcode.
typealias ViewState = SwiftUI.State

extension EnvironmentValues {
  var unit: CGFloat { get { self[UnitKey.self] } set { self[UnitKey.self] = newValue } }
  /// Size of the window in units.
  var stage: CGSize { get { self[StageKey.self] } set { self[StageKey.self] = newValue } }
  /// Reduced motion, from the system or from the game's settings.
  var calm: Bool { get { self[CalmKey.self] } set { self[CalmKey.self] = newValue } }
}

enum MenuScale {
  /// The same rule as the HUD's canvas: small windows keep text readable, large ones get more room as well as larger text.
  static func unit(_ s: CGSize) -> CGFloat {
    let fit = min(s.width / 1512, s.height / 945)
    let wanted = fit < 1 ? max(0.74, fit) : pow(fit, 0.7)
    return max(0.4, min(wanted, s.width / 1180, s.height / 690))
  }
}

// MARK: Text

enum Lettering { case title, heading, strong, body, note, caps, number }

/// Text in one of the few styles of the menus. The fonts are those of the HUD.
struct Words: View {
  @Environment(\.unit) private var u
  private let string: String
  private let style: Lettering
  private let size: CGFloat
  private let ink: Ink
  private let alpha: Double
  private var leading: CGFloat?

  init(_ s: String, _ style: Lettering = .body, size: CGFloat? = nil, _ ink: Ink = Theme.snow, _ alpha: Double = 1) {
    self.string = style == .title || style == .heading || style == .caps ? s.uppercased() : s
    self.style = style
    self.ink = ink
    self.alpha = alpha
    self.size = size ?? { switch style { case .title: 58; case .heading: 30; case .strong: 16; case .body: 16; case .note: 14; case .caps: 12; case .number: 44 } }()
  }

  /// Distance between the lines of a heading, as a share of its size. Capitals need less than the font's own.
  func leading(_ k: CGFloat) -> Words { var w = self; w.leading = k; return w }

  var body: some View {
    let s = size * u
    Text(string).font(Self.font(style, s)).tracking(style == .caps ? s * 0.07 : style == .title || style == .heading || style == .number ? s * 0.012 : 0)
      .lineHeight(leading.map { .exact(points: s * $0) })
      .foregroundStyle(ink.color(alpha))
  }

  static func font(_ style: Lettering, _ size: CGFloat) -> Font {
    switch style {
    case .title, .heading, .number: return Font(HUDText.font(.heavy, size: Float(size)))
    case .strong: return Font(HUDText.make(CTFontCreateUIFontForLanguage(.system, size, nil)!, 0.4, 0, size))
    case .caps: return Font(HUDText.make(CTFontCreateUIFontForLanguage(.system, size, nil)!, 0.4, 0.2, size))
    case .body: return Font(HUDText.font(.medium, size: Float(size)))
    case .note: return Font(HUDText.font(.regular, size: Float(size)))
    }
  }
}

// MARK: Shapes

/// The slanted cut of a skate blade in ice. It marks what is chosen, as in the HUD.
struct SkateCut: Shape {
  /// Leave one side upright.
  var left = true, right = true
  func path(in r: CGRect) -> Path {
    let d = r.height * CGFloat(Theme.lean)
    var p = Path()
    p.move(to: CGPoint(x: r.minX + (left ? d : 0), y: r.minY))
    p.addLine(to: CGPoint(x: r.maxX, y: r.minY))
    p.addLine(to: CGPoint(x: r.maxX - (right ? d : 0), y: r.maxY))
    p.addLine(to: CGPoint(x: r.minX, y: r.maxY))
    p.closeSubpath()
    return p
  }
}

/// A red slab followed by two thinner cuts.
struct Slab: View {
  @Environment(\.unit) private var u
  var stripes = 2
  var ink = Theme.red
  var body: some View {
    GeometryReader { g in
      let h = g.size.height, w = max(2 * u, h * 0.1), step = w * 2
      SkateCut().fill(LinearGradient(colors: [ink.mixed(Theme.snow, 0.1).color, ink.mixed(Theme.night, 0.16).color], startPoint: .top, endPoint: .bottom))
      ForEach(0..<stripes, id: \.self) { i in
        SkateCut().fill(ink.color(i == 0 ? 0.8 : 0.4)).frame(width: h * CGFloat(Theme.lean) + w)
          .offset(x: g.size.width - h * CGFloat(Theme.lean) + step * CGFloat(i) + w)
      }
    }
  }
}

/// Six arms with short barbs.
struct Flake: Shape {
  func path(in r: CGRect) -> Path {
    var p = Path()
    let c = CGPoint(x: r.midX, y: r.midY), l = min(r.width, r.height) / 2
    for i in 0..<6 {
      let a = CGFloat(i) * .pi / 3 - .pi / 2
      func at(_ d: CGFloat, _ off: CGFloat = 0) -> CGPoint { CGPoint(x: c.x + cos(a) * d - sin(a) * off, y: c.y + sin(a) * d + cos(a) * off) }
      p.move(to: c); p.addLine(to: at(l))
      p.move(to: at(l * 0.86, l * 0.22)); p.addLine(to: at(l * 0.6)); p.addLine(to: at(l * 0.86, -l * 0.22))
    }
    return p
  }
}

/// Navy glass with a frosted upper edge.
struct Glass: ViewModifier {
  @Environment(\.unit) private var u
  var radius: CGFloat = 10
  var strength: Double = 0.88
  func body(content: Content) -> some View {
    let s = RoundedRectangle(cornerRadius: radius * u, style: .continuous)
    content
      .background(s.fill(LinearGradient(colors: [Theme.glassTop.color(strength), Theme.glass.color(min(1, strength + 0.04))], startPoint: .top, endPoint: .bottom)))
      .overlay(s.strokeBorder(LinearGradient(colors: [Theme.frost.color(0.34), Theme.frost.color(0.1)], startPoint: .top, endPoint: .bottom), lineWidth: max(1, u)))
  }
}

extension View {
  func glass(radius: CGFloat = 10, strength: Double = 0.88) -> some View { modifier(Glass(radius: radius, strength: strength)) }
}

/// A thin line that fades towards its end.
struct Hairline: View {
  @Environment(\.unit) private var u
  var alpha = 0.3
  var body: some View {
    LinearGradient(colors: [Theme.frost.color(alpha), Theme.frost.color(alpha * 0.15)], startPoint: .leading, endPoint: .trailing).frame(height: max(1, u))
  }
}

// MARK: Lettering of the game

struct Wordmark: View {
  @Environment(\.unit) private var u
  var size: CGFloat = 92
  var body: some View {
    HStack(spacing: size * 0.16 * u) {
      Words("Husky", .title, size: size).shadow(color: Theme.night.color(0.55), radius: 10 * u, y: 3 * u)
      Words("Fight", .title, size: size)
        .padding(.leading, size * 0.27 * u).padding(.trailing, size * 0.27 * u)
        .frame(height: size * 0.86 * u)
        .background(Slab(stripes: 3))
    }
    .fixedSize()
    .frame(height: size * 0.94 * u)
    .accessibilityElement().accessibilityLabel("HuskyFight")
  }
}

// MARK: Keys

struct KeyCap: View {
  @Environment(\.unit) private var u
  var label: String
  var size: CGFloat = 13
  var ink = Theme.snow
  init(_ l: String, size: CGFloat = 13, ink: Ink = Theme.snow) { label = l; self.size = size; self.ink = ink }
  var body: some View {
    let r = RoundedRectangle(cornerRadius: 5 * u, style: .continuous)
    Words(label, .strong, size: size, ink).lineLimit(1).fixedSize()
      .padding(.horizontal, size * 0.55 * u)
      .frame(minWidth: size * 1.9 * u, minHeight: size * 1.8 * u)
      .background(r.fill(Theme.raised.color(0.9)))
      .overlay(r.strokeBorder(ink.color(0.42), lineWidth: max(1, u)))
  }
}

extension Ink {
  /// Roughly how bright the eye finds it, 0 to 1.
  var brightness: Float { 0.21 * rgb.x * rgb.x + 0.72 * rgb.y * rgb.y + 0.07 * rgb.z * rgb.z }
}

// MARK: Words for settings

extension Season {
  var title: String { switch self { case .autumn: "Autumn"; case .winter: "Winter"; case .snowDay: "Snow day" } }
}

extension DayTime {
  var title: String { switch self { case .morning: "Morning"; case .afternoon: "Afternoon"; case .goldenHour: "Golden hour"; case .night: "Night" } }
}

extension CrosshairTint {
  var title: String { switch self { case .snow: "Snow"; case .ice: "Ice"; case .amber: "Amber"; case .mint: "Mint"; case .rose: "Rose" } }
}

/// The four steps that the menus offer between gentle (0) and ruthless (1).
enum BotSkill: Int, CaseIterable, Hashable {
  case gentle, fair, tough, ruthless
  var value: Float { [0.2, 0.5, 0.75, 1][rawValue] }
  var title: String { ["Gentle", "Fair", "Tough", "Ruthless"][rawValue] }
  var note: String {
    ["First day on campus. They look around a lot and miss a lot.",
     "They loot, take cover and shoot back.",
     "They flank, heal in time and lead their shots.",
     "Finals week, no sleep, nothing to lose."][rawValue]
  }
  static func nearest(_ v: Float) -> BotSkill { allCases.min { abs($0.value - v) < abs($1.value - v) }! }
}
