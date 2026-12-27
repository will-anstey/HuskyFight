import AppKit
import QuartzCore
import simd
import Synchronization

/// Keyboard and mouse state, written on the main thread and read by the game thread.
final class InputState: Sendable {
  struct Snapshot: Sendable {
    var keys: Set<UInt16> = []
    var pressed: Set<UInt16> = []
    var mouseDelta = SIMD2<Float>(0, 0)
    /// In notches of a mouse wheel, positive away from the player.
    var scroll: Float = 0
    var left = false { didSet { if left { leftTapped = true } } }
    var right = false { didSet { if right { rightTapped = true } } }
    /// Whether a button went down since the last frame. A tap on a trackpad goes down and up at once and would be lost without this.
    fileprivate var leftTapped = false, rightTapped = false
  }

  private let state = Mutex(Snapshot())

  func update(_ body: (inout Snapshot) -> Void) { state.withLock { body(&$0) } }

  /// Returns the current state and clears everything that accumulates between frames.
  func take() -> Snapshot {
    state.withLock { s in
      var r = s
      if s.leftTapped { r.left = true }
      if s.rightTapped { r.right = true }
      (s.leftTapped, s.rightTapped) = (false, false)
      s.pressed = []
      s.mouseDelta = SIMD2(0, 0)
      s.scroll = 0
      return r
    }
  }

  func releaseAll() { state.withLock { $0 = Snapshot() } }
}

/// Hides and locks the pointer during play, and always gives it back.
@MainActor
final class PointerLock {
  private(set) var locked = false

  func set(_ on: Bool) {
    guard on != locked else { return }
    locked = on
    CGAssociateMouseAndMouseCursorPosition(on ? 0 : 1)
    if on { NSCursor.hide() } else { NSCursor.unhide() }
  }
}

final class GameView: NSView {
  let metalLayer = CAMetalLayer()
  let input = InputState()
  /// Escape belongs to the menus, so it never reaches the game's input state.
  var onEscape: (() -> Void)?

  override init(frame: NSRect) {
    super.init(frame: frame)
    wantsLayer = true
    layerContentsRedrawPolicy = .duringViewResize
    metalLayer.isOpaque = true
  }

  @available(*, unavailable) required init?(coder _: NSCoder) { fatalError("not used") }

  override func makeBackingLayer() -> CALayer { metalLayer }
  override var acceptsFirstResponder: Bool { true }
  override func acceptsFirstMouse(for _: NSEvent?) -> Bool { true }

  override func setFrameSize(_ s: NSSize) { super.setFrameSize(s); updateDrawableSize() }
  override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); updateDrawableSize() }

  private func updateDrawableSize() {
    let scale = window?.backingScaleFactor ?? 2
    metalLayer.contentsScale = scale
    metalLayer.drawableSize = CGSize(width: max(1, bounds.width * scale), height: max(1, bounds.height * scale))
  }

  override func keyDown(with e: NSEvent) {
    if e.isARepeat { return }
    if e.keyCode == 53 { onEscape?(); return }
    input.update { $0.keys.insert(e.keyCode); $0.pressed.insert(e.keyCode) }
  }
  override func keyUp(with e: NSEvent) { input.update { $0.keys.remove(e.keyCode) } }

  override func flagsChanged(with e: NSEvent) {
    // Left and right variants of shift, control, option.
    let masks: [UInt16: NSEvent.ModifierFlags] = [56: .shift, 60: .shift, 59: .control, 62: .control, 58: .option, 61: .option]
    guard let m = masks[e.keyCode] else { return }
    input.update { if e.modifierFlags.contains(m) { $0.keys.insert(e.keyCode); $0.pressed.insert(e.keyCode) } else { $0.keys.remove(e.keyCode) } }
  }

  private func moved(_ e: NSEvent) { input.update { $0.mouseDelta += SIMD2(Float(e.deltaX), Float(e.deltaY)) } }
  override func mouseMoved(with e: NSEvent) { moved(e) }
  override func mouseDragged(with e: NSEvent) { moved(e) }
  override func rightMouseDragged(with e: NSEvent) { moved(e) }
  override func mouseDown(with _: NSEvent) { input.update { $0.left = true } }
  override func mouseUp(with _: NSEvent) { input.update { $0.left = false } }
  override func rightMouseDown(with _: NSEvent) { input.update { $0.right = true } }
  override func rightMouseUp(with _: NSEvent) { input.update { $0.right = false } }
  override func scrollWheel(with e: NSEvent) {
    let y = Float(e.scrollingDeltaY)
    // Trackpads report points and go on by themselves after the fingers have left. Wheels report lines, and less than one when turned slowly.
    if e.hasPreciseScrollingDeltas { if e.momentumPhase.isEmpty { input.update { $0.scroll += y / 26 } } } else { input.update { $0.scroll += y > 0 ? y.rounded(.up) : y.rounded(.down) } }
  }
}
