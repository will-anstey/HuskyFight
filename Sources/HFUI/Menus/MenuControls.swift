import HFCore
import SwiftUI

// MARK: Buttons

/// A framed button. The main one of a screen is red all the time, the others when they have the focus.
struct MenuButton: View {
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  let id: String
  let title: String
  var main = false
  var enabled = true
  var width: CGFloat?
  var adjust: ((Int) -> Void)?
  let action: () -> Void

  init(_ id: String, _ title: String, main: Bool = false, enabled: Bool = true, width: CGFloat? = nil, adjust: ((Int) -> Void)? = nil, action: @escaping () -> Void) {
    self.id = id; self.title = title; self.main = main; self.enabled = enabled; self.width = width; self.adjust = adjust; self.action = action
  }

  var body: some View {
    Press(id, enabled: enabled, adjust: adjust, action: action) { s in
      let hot = s.focused
      Words(title, .heading, size: main ? 28 : 22, Theme.snow, enabled ? 1 : 0.45).lineLimit(1).fixedSize()
        .padding(.horizontal, (main ? 40 : 28) * u)
        .frame(width: width.map { $0 * u }, height: (main ? 58 : 46) * u)
        .background {
          ZStack {
            if hot || main, enabled { Slab(stripes: main ? 2 : 0, ink: main && !hot ? Theme.red.mixed(Theme.night, 0.24) : Theme.red) }
            else { SkateCut().fill(Theme.raised.color(0.66)) }
            SkateCut().stroke(Theme.frost.color(hot ? 0.9 : enabled ? 0.3 : 0.12), lineWidth: hot ? max(1.5, 2 * u) : max(1, u))
          }
        }
        .scaleEffect(s.pressed && !calm ? 0.97 : 1)
        .brightness(s.pressed ? -0.06 : 0)
        .animation(.easeOut(duration: 0.1), value: s.pressed)
    }
    .accessibilityLabel(title)
  }
}

// MARK: Rows

/// A line of settings: words on the left, the control on the right.
struct RowFrame<Control: View>: View {
  @Environment(\.unit) private var u
  let title: String
  let note: String?
  let state: ControlState
  @ViewBuilder let control: Control

  var body: some View {
    HStack(spacing: 24 * u) {
      VStack(alignment: .leading, spacing: 3 * u) {
        Words(title, .strong, size: 17, Theme.snow, state.enabled ? 1 : 0.45)
        if let note { Words(note, .note, Theme.mist, state.enabled ? 1 : 0.5).fixedSize(horizontal: false, vertical: true) }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      control.opacity(state.enabled ? 1 : 0.4)
    }
    .padding(.leading, 22 * u).padding(.trailing, 20 * u).padding(.vertical, 11 * u)
    .frame(minHeight: 58 * u)
    .background { RowGlow(on: state.focused) }
    .contentShape(Rectangle())
  }
}

/// Marks the chosen row: a lighter band with a red cut at its start.
struct RowGlow: View {
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  let on: Bool
  var body: some View {
    ZStack(alignment: .leading) {
      LinearGradient(colors: [Theme.frost.color(0.17), Theme.frost.color(0.06)], startPoint: .leading, endPoint: .trailing)
      Theme.red.color.frame(width: 5 * u)
    }
    .clipShape(RoundedRectangle(cornerRadius: 5 * u, style: .continuous))
    .opacity(on ? 1 : 0)
    .animation(calm ? nil : .easeOut(duration: 0.12), value: on)
  }
}

/// Puts views next to each other so that each has the same space around what it shows.
private struct Shares: Layout {
  func sizeThatFits(proposal p: ProposedViewSize, subviews v: Subviews, cache _: inout ()) -> CGSize {
    let ideal = v.map { $0.sizeThatFits(.unspecified) }
    return CGSize(width: p.width ?? ideal.reduce(0) { $0 + $1.width }, height: p.height ?? ideal.map(\.height).max() ?? 0)
  }

  func placeSubviews(in r: CGRect, proposal _: ProposedViewSize, subviews v: Subviews, cache _: inout ()) {
    let ideal = v.map { $0.sizeThatFits(.unspecified).width }, spare = (r.width - ideal.reduce(0, +)) / CGFloat(max(1, v.count))
    var x = r.minX
    for (s, w) in zip(v, ideal) {
      s.place(at: CGPoint(x: x, y: r.minY), proposal: ProposedViewSize(width: w + spare, height: r.height))
      x += w + spare
    }
  }
}

/// One of a few values, all of them visible.
struct OptionRow<Value: Hashable>: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(AppModel.self) private var model
  @Environment(\.menuScope) private var scope
  @Environment(\.unit) private var u
  let id: String
  let title: String
  let note: String?
  let options: [(value: Value, label: String)]
  @Binding var value: Value
  let enabled: Bool
  let width: CGFloat

  init(_ id: String, _ title: String, _ note: String? = nil, _ options: [(Value, String)], _ value: Binding<Value>, enabled: Bool = true, width: CGFloat = 400) {
    self.id = id; self.title = title; self.note = note; self.options = options.map { (value: $0.0, label: $0.1) }; _value = value; self.enabled = enabled; self.width = width
  }

  private var index: Int { options.firstIndex { $0.value == value } ?? 0 }
  private func pick(_ i: Int) {
    let i = min(max(i, 0), options.count - 1)
    guard options[i].value != value else { return }
    value = options[i].value
    model.play(.change)
  }

  var body: some View {
    let on = focus.has(id, in: scope) && enabled
    RowFrame(title: title, note: note, state: ControlState(focused: on, enabled: enabled)) {
      Shares {
        ForEach(options.indices, id: \.self) { i in
          let chosen = i == index
          Button { focus.focus(id); pick(i) } label: {
            Words(options[i].label, .strong, size: 14.5, chosen ? Theme.snow : Theme.mist).lineLimit(1).minimumScaleFactor(0.7)
              .padding(.horizontal, 5 * u)
              .frame(maxWidth: .infinity, maxHeight: .infinity)
              .background { if chosen { SkateCut(left: i > 0, right: i < options.count - 1).fill(on ? Theme.red.color : Theme.frost.color(0.24)) } }
              .contentShape(Rectangle())
          }
          .buttonStyle(.plain).focusEffectDisabled()
        }
      }
      .frame(width: width * u, height: 36 * u)
      .background(Theme.night.color(0.6))
      .clipShape(RoundedRectangle(cornerRadius: 6 * u, style: .continuous))
      .overlay(RoundedRectangle(cornerRadius: 6 * u, style: .continuous).strokeBorder(Theme.frost.color(on ? 0.5 : 0.2), lineWidth: max(1, u)))
      .disabled(!enabled)
    }
    .focusable(id, enabled: enabled, adjust: { pick(index + $0) }, act: { pick((index + 1) % options.count) })
    .accessibilityElement(children: .combine)
  }
}

struct ToggleRow: View {
  @Environment(AppModel.self) private var model
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  let id: String
  let title: String
  let note: String?
  @Binding var on: Bool
  let enabled: Bool

  init(_ id: String, _ title: String, _ note: String? = nil, _ on: Binding<Bool>, enabled: Bool = true) {
    self.id = id; self.title = title; self.note = note; _on = on; self.enabled = enabled
  }

  var body: some View {
    Press(id, enabled: enabled, adjust: { set($0 > 0) }, action: { set(!on) }) { s in
      RowFrame(title: title, note: note, state: s) {
        HStack(spacing: 12 * u) {
          Words(on ? "On" : "Off", .strong, on ? Theme.snow : Theme.haze)
          ZStack(alignment: on ? .trailing : .leading) {
            SkateCut().fill(on ? (s.focused ? Theme.red.color : Theme.frost.color(0.3)) : Theme.night.color(0.7))
            SkateCut().stroke(Theme.frost.color(s.focused ? 0.6 : 0.28), lineWidth: max(1, u))
            SkateCut().fill(on ? Theme.snow.color : Theme.haze.color).frame(width: 28 * u).padding(3 * u)
          }
          .frame(width: 58 * u, height: 26 * u)
          .animation(calm ? nil : .snappy(duration: 0.16), value: on)
        }
      }
    }
    .accessibilityLabel(title).accessibilityValue(on ? "On" : "Off")
  }

  private func set(_ v: Bool) {
    guard v != on else { return }
    on = v
    model.play(.change)
  }
}

struct SliderRow: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(AppModel.self) private var model
  @Environment(\.menuScope) private var scope
  @Environment(\.unit) private var u
  let id: String
  let title: String
  let note: String?
  @Binding var value: Float
  let range: ClosedRange<Float>
  let step: Float
  let enabled: Bool
  let width: CGFloat
  let text: (Float) -> String

  init(_ id: String, _ title: String, _ note: String? = nil, _ value: Binding<Float>, _ range: ClosedRange<Float>, step: Float, enabled: Bool = true, width: CGFloat = 400, text: @escaping (Float) -> String) {
    self.id = id; self.title = title; self.note = note; _value = value; self.range = range; self.step = step; self.enabled = enabled; self.width = width; self.text = text
  }

  private func set(_ v: Float) {
    let n = ((v - range.lowerBound) / step).rounded()
    let r = min(max(range.lowerBound + n * step, range.lowerBound), range.upperBound)
    guard abs(r - value) > step * 0.01 else { return }
    value = r
    model.play(.change)
  }

  var body: some View {
    let on = focus.has(id, in: scope) && enabled
    RowFrame(title: title, note: note, state: ControlState(focused: on, enabled: enabled)) {
      HStack(spacing: 16 * u) {
        GeometryReader { g in
          let w = g.size.width, h = 8 * u, k = CGFloat((value - range.lowerBound) / (range.upperBound - range.lowerBound)), knob = 15 * u, x = k.clamped01 * (w - knob)
          ZStack(alignment: .leading) {
            SkateCut().fill(Theme.night.color(0.75)).frame(height: h)
            SkateCut().stroke(Theme.frost.color(0.26), lineWidth: max(1, u)).frame(height: h)
            SkateCut().fill(on ? Theme.red.color : Theme.frost.color(0.55)).frame(width: x + knob / 2, height: h)
            SkateCut().fill(Theme.snow.color).frame(width: knob, height: 24 * u).offset(x: x).shadow(color: Theme.night.color(0.6), radius: 3 * u, y: u)
          }
          .frame(maxHeight: .infinity)
          .contentShape(Rectangle())
          .gesture(DragGesture(minimumDistance: 0).onChanged { d in
            guard enabled else { return }
            focus.focus(id)
            set(range.lowerBound + Float(((d.location.x - knob / 2) / (w - knob)).clamped01) * (range.upperBound - range.lowerBound))
          })
        }
        .frame(width: (width - 84) * u, height: 36 * u)
        Words(text(value), .strong, size: 17).lineLimit(1).fixedSize().frame(width: 68 * u, alignment: .trailing)
      }
    }
    .focusable(id, enabled: enabled, adjust: { set(value + Float($0) * step) }, act: {})
    .accessibilityElement(children: .ignore).accessibilityLabel(title).accessibilityValue(text(value))
    .accessibilityAdjustableAction { set(value + ($0 == .increment ? step : -step)) }
  }
}

private extension CGFloat { var clamped01: CGFloat { Swift.min(Swift.max(self, 0), 1) } }

/// Small heading between groups of rows.
struct GroupTitle: View {
  @Environment(\.unit) private var u
  let title: String
  init(_ t: String) { title = t }
  var body: some View {
    HStack(spacing: 12 * u) {
      Words(title, .caps, Theme.ice).fixedSize()
      Hairline(alpha: 0.24)
    }
    .padding(.top, 20 * u).padding(.bottom, 6 * u).padding(.leading, 22 * u).padding(.trailing, 20 * u)
  }
}

// MARK: Lists

/// A scrolling list that follows the keyboard focus. Its scroll bar is only drawn, the wheel and the keys do the work.
struct MenuScroll<Content: View>: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(\.menuScope) private var scope
  @Environment(\.unit) private var u
  @Environment(\.calm) private var calm
  @ViewState private var position = ScrollPosition()
  @ViewState private var sight = Sight()
  @ViewState private var frame = CGRect.zero
  /// Only as tall as what it shows, if there is room for more.
  var hugs = false
  @ViewBuilder let content: Content

  private struct Sight: Equatable { var offset: CGFloat = 0, content: CGFloat = .infinity, height: CGFloat = .infinity }

  var body: some View {
    ScrollView(.vertical) { content.frame(maxWidth: .infinity, alignment: .leading) }
      .scrollIndicators(.never)
      .scrollPosition($position)
      .onScrollGeometryChange(for: Sight.self, of: { Sight(offset: $0.contentOffset.y, content: $0.contentSize.height, height: $0.containerSize.height) }, action: { sight = $1 })
      .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }, action: { frame = $0 })
      .mask {
        let hidden = sight.content.isFinite ? sight.content - sight.height : 0
        let top = min(1, sight.offset / (30 * u)), bottom = min(1, (hidden - sight.offset) / (30 * u))
        VStack(spacing: 0) {
          LinearGradient(colors: [.black.opacity(1 - max(0, top)), .black], startPoint: .top, endPoint: .bottom).frame(height: 26 * u)
          Color.black
          LinearGradient(colors: [.black, .black.opacity(1 - max(0, bottom))], startPoint: .top, endPoint: .bottom).frame(height: 26 * u)
        }
      }
      .overlay(alignment: .topTrailing) {
        if sight.content.isFinite, sight.content > sight.height + 2 {
          let h = max(30 * u, sight.height * sight.height / sight.content), way = sight.content - sight.height
          Capsule().fill(Theme.frost.color(0.36)).frame(width: 4 * u, height: h).offset(x: 10 * u, y: (sight.height - h) * min(max(sight.offset / way, 0), 1))
        }
      }
      .onChange(of: focus.current) { follow() }
      .frame(maxHeight: hugs ? sight.content : .infinity)
  }

  private func follow() {
    guard focus.byKeys, focus.scope == scope, let f = focus.currentFrame, f.minX < frame.maxX, f.maxX > frame.minX else { return }
    let margin = min(70 * u, frame.height * 0.2)
    var y = sight.offset
    if f.minY < frame.minY + margin { y += f.minY - frame.minY - margin } else if f.maxY > frame.maxY - margin { y += f.maxY - frame.maxY + margin }
    y = min(max(0, y), max(0, sight.content - sight.height))
    guard abs(y - sight.offset) > 0.5 else { return }
    withAnimation(calm ? nil : .snappy(duration: 0.18)) { position.scrollTo(y: y) }
  }
}

// MARK: Page

struct Hint: Hashable {
  var keys: [String], label: String
  init(_ k: String..., label: String) { keys = k; self.label = label }
}

/// Which keys do what on this screen.
struct HintBar: View {
  @Environment(\.unit) private var u
  let hints: [Hint]
  var body: some View {
    HStack(spacing: 26 * u) {
      ForEach(hints, id: \.self) { h in
        HStack(spacing: 6 * u) {
          ForEach(h.keys, id: \.self) { KeyCap($0, size: 12) }
          Words(h.label, .body, size: 14, Theme.mist).padding(.leading, 3 * u)
        }
        .fixedSize()
      }
    }
  }
}

/// Frame of every screen that is reached from the main menu: a way back, a title, the content and the key hints.
struct MenuPage<Content: View, Trailing: View>: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(\.unit) private var u
  @Environment(\.stage) private var stage
  let title: String
  let subtitle: String?
  let hints: [Hint]
  /// Of the whole page, which stands in the middle of a wider window.
  let maxWidth: CGFloat
  let content: Content
  let trailing: Trailing

  init(_ title: String, _ subtitle: String? = nil, hints: [Hint], maxWidth: CGFloat = .infinity, @ViewBuilder content: () -> Content, @ViewBuilder trailing: () -> Trailing = { EmptyView() }) {
    self.title = title; self.subtitle = subtitle; self.hints = hints; self.maxWidth = maxWidth; self.content = content(); self.trailing = trailing()
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack(alignment: .center, spacing: 22 * u) {
        Press("back", action: { focus.sound(.back); focus.back() }) { s in
          SkateCut().fill(s.focused ? Theme.red.color : Theme.raised.color(0.8))
            .overlay(SkateCut().stroke(Theme.frost.color(s.focused ? 0.9 : 0.3), lineWidth: max(1, u)))
            .overlay(Image(systemName: "chevron.left").font(.system(size: 19 * u, weight: .heavy)).foregroundStyle(Theme.snow.color))
            .frame(width: 58 * u, height: 44 * u)
        }
        .accessibilityLabel("Back")
        VStack(alignment: .leading, spacing: 0) {
          Words(title, .title, size: 50).lineLimit(1).fixedSize()
          if let subtitle { Words(subtitle, .body, Theme.mist).lineLimit(1) }
        }
        Spacer(minLength: 0)
        trailing
      }
      .frame(height: 84 * u, alignment: .center)
      .padding(.top, 34 * u)
      content.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading).padding(.top, 18 * u)
      HintBar(hints: hints).frame(height: 30 * u).padding(.top, 14 * u).padding(.bottom, 24 * u)
    }
    .frame(maxWidth: maxWidth * u)
    .padding(.horizontal, MenuMargin.side(stage) * u)
    .frame(maxWidth: .infinity)
  }
}

enum MenuMargin {
  /// Free space on the left and right, in units.
  static func side(_ s: CGSize) -> CGFloat { min(max(48, s.width * 0.055), 120) }
}

// MARK: Dialog

/// A question or a message in front of everything else.
struct Question: Identifiable {
  let id = UUID()
  var title: String
  var text: String
  var yes: String
  var no: String?
  /// Whether `yes` starts with the focus. Otherwise `no` does.
  var yesFirst = true
  var action: () -> Void = {}
  /// For MenuFocus. Every question has its own, because one can follow directly on another.
  var scope: String { "question-\(id)" }
}

struct DialogView: View {
  @Environment(\.unit) private var u
  let question: Question
  let close: (Bool) -> Void

  var body: some View {
    ZStack {
      Theme.night.color(0.66).contentShape(Rectangle()).onTapGesture {}
      VStack(alignment: .leading, spacing: 0) {
        Words(question.title, .heading, size: 36).leading(1).fixedSize(horizontal: false, vertical: true)
        Words(question.text, .body, Theme.mist).lineSpacing(4 * u).fixedSize(horizontal: false, vertical: true).padding(.top, 14 * u)
        HStack(spacing: 16 * u) {
          MenuButton("yes", question.yes, main: question.yesFirst || question.no == nil) { close(true) }
          if let no = question.no { MenuButton("no", no) { close(false) } }
        }
        .padding(.top, 28 * u)
      }
      .padding(34 * u)
      .frame(width: 580 * u, alignment: .leading)
      .glass(strength: 0.97)
      .shadow(color: .black.opacity(0.5), radius: 40 * u, y: 12 * u)
    }
    .environment(\.menuScope, question.scope)
  }
}
