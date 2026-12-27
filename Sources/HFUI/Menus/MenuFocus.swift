import AppKit
import HFCore
import SwiftUI

/// What the pointer and the keys act on. Every control registers itself with the frame it has on screen, and the arrow keys
/// go to the nearest one in their direction. That way each screen can be used without the mouse and nobody lists neighbours by hand.
@MainActor @Observable
final class MenuFocus {
  final class Entry {
    fileprivate(set) var id = ""
    fileprivate(set) var scope = ""
    var frame = CGRect.zero
    fileprivate var enabled = true
    fileprivate var act: () -> Void = {}
    fileprivate var adjust: ((Int) -> Void)?
  }

  /// The control that has the focus. One is always chosen as soon as a screen has any.
  private(set) var current = ""
  /// The screen or dialog whose controls take part. Those of a screen that is fading out do not.
  private(set) var scope = ""
  /// Lit for a moment when a control is used with the keyboard, like a button under the finger.
  private(set) var pressed = ""

  @ObservationIgnored private var entries: [ObjectIdentifier: Entry] = [:]
  @ObservationIgnored private var memory: [String: String] = [:]
  /// Set while the pointer moves, clicks or scrolls. A row that slides under a resting pointer does not take the focus.
  @ObservationIgnored private var pointing = false
  /// The keyboard moved the focus last, so a list should scroll to it.
  @ObservationIgnored private(set) var byKeys = false

  @ObservationIgnored var back: () -> Void = {}
  /// Keys that only one screen uses, by the screen's name.
  @ObservationIgnored var extraKeys: [String: (UInt16) -> Bool] = [:]
  /// Set while the controls screen waits for a key. nil means that the player pressed Escape.
  @ObservationIgnored var capture: ((UInt16?) -> Void)?
  @ObservationIgnored var sound: (InterfaceSound) -> Void = { _ in }

  // MARK: Screens

  /// Screens that are left and entered again remember where the focus was.
  func enter(_ s: String, first: String, remembers: Bool) {
    guard s != scope else { return }
    memory[scope] = current
    scope = s
    current = (remembers ? memory[s] : nil) ?? first
    capture = nil
    pressed = ""
  }

  func has(_ id: String, in s: String) -> Bool { current == id && scope == s }
  /// For clicks and drags on a control. The pointer may not have moved since the control appeared under it.
  func focus(_ id: String) {
    byKeys = false
    if current != id { current = id }
  }
  var currentFrame: CGRect? { live(current)?.frame }

  // MARK: Controls

  func add(_ e: Entry, id: String, scope: String) { e.id = id; e.scope = scope; entries[ObjectIdentifier(e)] = e }
  func remove(_ e: Entry) { entries[ObjectIdentifier(e)] = nil }

  func update(_ e: Entry, enabled: Bool, adjust: ((Int) -> Void)?, act: @escaping () -> Void) {
    e.enabled = enabled; e.adjust = adjust; e.act = act
  }

  func hover(_ e: Entry) {
    guard pointing, capture == nil, e.enabled, e.scope == scope, current != e.id else { return }
    byKeys = false
    current = e.id
    sound(.move)
  }

  private func live() -> [Entry] { entries.values.filter { $0.scope == scope && $0.enabled && $0.frame.width > 0 } }
  private func live(_ id: String) -> Entry? { entries.values.first { $0.id == id && $0.scope == scope && $0.enabled } }

  // MARK: Input

  func pointerMoved() { pointing = true }

  /// Returns whether the key was used.
  func key(_ code: UInt16, shift: Bool = false, repeated: Bool = false) -> Bool {
    pointing = false
    if let c = capture { if !repeated { c(code == 53 ? nil : code) }; return true }
    switch code {
    case 126, 13: move(0, -1)
    case 125, 1: move(0, 1)
    case 123, 0: turn(-1)
    case 124, 2: turn(1)
    case 36, 76, 49: if !repeated { activate() }
    case 53: if !repeated { sound(.back); back() }
    case 48: step(shift ? -1 : 1)
    default: return extraKeys[scope]?(code) ?? false
    }
    return true
  }

  private func activate() {
    guard let e = live(current) else { choose(first()); return }
    let id = e.id
    pressed = id
    Task { try? await Task.sleep(for: .milliseconds(110)); if pressed == id { pressed = "" } }
    e.act()
  }

  private func turn(_ d: Int) {
    if let e = live(current), let f = e.adjust { f(d) } else { move(d, 0) }
  }

  private func first() -> Entry? { live().min { ($0.frame.minY, $0.frame.minX) < ($1.frame.minY, $1.frame.minX) } }

  private func choose(_ e: Entry?) {
    guard let e else { return }
    byKeys = true
    guard e.id != current else { return }
    current = e.id
    sound(.move)
  }

  /// Tab: reading order.
  private func step(_ d: Int) {
    let l = live().sorted { ($0.frame.minY.rounded(), $0.frame.minX) < ($1.frame.minY.rounded(), $1.frame.minX) }
    guard !l.isEmpty else { return }
    let i = l.firstIndex { $0.id == current }.map { ($0 + d + l.count) % l.count } ?? 0
    choose(l[i])
  }

  private func move(_ dx: Int, _ dy: Int) {
    guard let c = live(current) else { choose(first()); return }
    /// Distance along the direction of travel, and how far the target lies to the side of it.
    func way(_ f: CGRect) -> (along: CGFloat, aside: CGFloat) {
      let a = c.frame
      return dy != 0
        ? ((f.midY - a.midY) * CGFloat(dy), max(0, f.minX - a.maxX, a.minX - f.maxX))
        : ((f.midX - a.midX) * CGFloat(dx), max(0, f.minY - a.maxY, a.minY - f.maxY))
    }
    let others = live().filter { $0 !== c }.map { ($0, way($0.frame)) }
    if let best = others.filter({ $0.1.along > 3 }).min(by: { $0.1.along + $0.1.aside * 3 < $1.1.along + $1.1.aside * 3 }), dy != 0 || best.1.aside < 60 {
      choose(best.0)
    } else if dy != 0, let far = others.filter({ $0.1.aside == 0 && $0.1.along < -3 }).min(by: { $0.1.along < $1.1.along }) {
      // Past the end of a column it goes on at the other end.
      choose(far.0)
    }
  }
}

private struct ScopeKey: EnvironmentKey { static let defaultValue = "" }
extension EnvironmentValues {
  /// Name of the screen or dialog around a control, see MenuFocus.scope.
  var menuScope: String { get { self[ScopeKey.self] } set { self[ScopeKey.self] = newValue } }
}

/// Makes a view take part in keyboard navigation and hovering.
private struct Focusable: ViewModifier {
  @Environment(MenuFocus.self) private var focus
  @Environment(\.menuScope) private var scope
  @ViewState private var entry = MenuFocus.Entry()
  let id: String
  let enabled: Bool
  let adjust: ((Int) -> Void)?
  let act: () -> Void

  func body(content: Content) -> some View {
    // Always the newest closures. The entry is not observed, so this does not cause another update.
    let _ = focus.update(entry, enabled: enabled, adjust: adjust, act: act)
    content
      .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }, action: { entry.frame = $0 })
      .onContinuousHover(coordinateSpace: .global) { if case .active = $0 { focus.hover(entry) } }
      .onAppear { focus.add(entry, id: id, scope: scope) }
      .onDisappear { focus.remove(entry) }
      .onChange(of: id) { focus.add(entry, id: id, scope: scope) }
  }
}

extension View {
  func focusable(_ id: String, enabled: Bool = true, adjust: ((Int) -> Void)? = nil, act: @escaping () -> Void) -> some View {
    modifier(Focusable(id: id, enabled: enabled, adjust: adjust, act: act))
  }
}

/// How a control should look right now.
struct ControlState {
  var focused = false
  var pressed = false
  var enabled = true
}

/// Anything that can be pressed, with the pointer or with Return.
struct Press<Content: View>: View {
  @Environment(MenuFocus.self) private var focus
  @Environment(\.menuScope) private var scope
  private let id: String
  private let enabled: Bool
  private let adjust: ((Int) -> Void)?
  private let action: () -> Void
  private let content: (ControlState) -> Content

  init(_ id: String, enabled: Bool = true, adjust: ((Int) -> Void)? = nil, action: @escaping () -> Void, @ViewBuilder content: @escaping (ControlState) -> Content) {
    self.id = id; self.enabled = enabled; self.adjust = adjust; self.action = action; self.content = content
  }

  private struct Style: ButtonStyle {
    let look: (Bool) -> Content
    func makeBody(configuration: Configuration) -> some View { look(configuration.isPressed).contentShape(Rectangle()) }
  }

  var body: some View {
    let on = focus.has(id, in: scope), lit = focus.pressed == id
    Button { focus.focus(id); action() } label: { EmptyView() }
      .buttonStyle(Style { down in content(ControlState(focused: on && enabled, pressed: down || (on && lit), enabled: enabled)) })
      .disabled(!enabled)
      .focusEffectDisabled()
      .focusable(id, enabled: enabled, adjust: adjust, act: action)
  }
}

// MARK: Keyboard

/// Hands the keys to the menus before any view sees them, so it does not matter which view is the first responder.
/// During play it lets everything through.
struct KeyCatcher: NSViewRepresentable {
  let model: AppModel
  let focus: MenuFocus

  func makeNSView(context _: Context) -> Catcher { Catcher(model: model, focus: focus) }
  func updateNSView(_: Catcher, context _: Context) {}
  static func dismantleNSView(_ v: Catcher, coordinator _: ()) { v.stop() }

  final class Catcher: NSView {
    private let model: AppModel
    private let focus: MenuFocus
    private var monitor: Any?

    init(model: AppModel, focus: MenuFocus) { self.model = model; self.focus = focus; super.init(frame: .zero) }
    @available(*, unavailable) required init?(coder _: NSCoder) { fatalError("not used") }
    override func hitTest(_: NSPoint) -> NSView? { nil }

    func stop() { if let m = monitor { NSEvent.removeMonitor(m) }; monitor = nil }

    override func viewDidMoveToWindow() {
      super.viewDidMoveToWindow()
      stop()
      guard window != nil else { return }
      monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged, .mouseMoved, .leftMouseDown, .leftMouseDragged, .scrollWheel]) { [weak self] e in
        // AppKit calls monitors on the main thread.
        nonisolated(unsafe) let event = e
        return MainActor.assumeIsolated { self?.take(event) ?? false } ? nil : e
      }
    }

    /// Returns whether the event ends here.
    private func take(_ e: NSEvent) -> Bool {
      guard model.screen != .inGame, let w = window, e.window === w || e.window == nil else { return false }
      switch e.type {
      case .keyDown:
        // Shortcuts belong to the menu bar.
        if e.modifierFlags.contains(.command) { return false }
        if w.firstResponder is NSText {
          guard [36, 76, 53, 48, 125, 126].contains(e.keyCode) else { return false }
          w.makeFirstResponder(nil)
          return true
        }
        return focus.key(e.keyCode, shift: e.modifierFlags.contains(.shift), repeated: e.isARepeat)
      case .flagsChanged:
        guard focus.capture != nil else { return false }
        // Modifiers can be bound too. Only the press counts.
        let masks: [UInt16: NSEvent.ModifierFlags] = [56: .shift, 60: .shift, 59: .control, 62: .control, 58: .option, 61: .option]
        guard let m = masks[e.keyCode], e.modifierFlags.contains(m) else { return true }
        return focus.key(e.keyCode)
      default:
        focus.pointerMoved()
        return false
      }
    }
  }
}
