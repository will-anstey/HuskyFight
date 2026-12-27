import AppKit
import HFCore
import HFRender
import QuartzCore
import simd

/// A plain window with a fly camera, paced by the display.
@MainActor
final class Window: NSObject, NSApplicationDelegate, NSWindowDelegate, CAMetalDisplayLinkDelegate {
  private let view: Surface
  private let window: NSWindow
  private var viewer: Viewer!
  private var link: CAMetalDisplayLink!
  private var last: CFTimeInterval = 0
  private var time = 100.0
  private var titleAge = 0
  private var home = CameraState()
  private var end: CFTimeInterval = 0, speed: [Float] = []
  private let times = Times()

  /// When pictures appeared on the display. Metal reports them on threads of its own.
  private final class Times: @unchecked Sendable {
    private let lock = NSLock()
    private var all: [CFTimeInterval] = []
    func add(_ t: CFTimeInterval) { lock.withLock { all.append(t) } }

    /// Leaves out the first second, in which everything warms up.
    var report: String {
      let t = lock.withLock { all.filter { $0 > 0 } }.sorted(), late = t.filter { $0 > (t.first ?? 0) + 1 }, gaps = zip(late.dropFirst(), late).map { ($0 - $1) * 1000 }.sorted()
      if gaps.count < 10 { return "only \(t.count) pictures were shown" }
      let middle = gaps[gaps.count / 2], long = gaps.filter { $0 > middle * 1.5 }.count
      return String(format: "%.1f pictures per second, %.2f ms apart as a rule, %.1f %% came late, longest gap %.1f ms", 1000 * Double(gaps.count) / gaps.reduce(0, +), middle, Double(long) * 100 / Double(gaps.count), gaps.last!)
    }
  }

  static func run(width: Int, height: Int, prepare: (CAMetalLayer) throws -> Viewer) throws {
    let app = NSApplication.shared
    let w = Window(width: width, height: height)
    w.viewer = try prepare(w.view.metal)
    w.home = w.viewer.frame.camera
    w.speed = try w.viewer.options.numbers("move", 1...4) ?? []
    let seconds = try w.viewer.options.number("seconds", 0)
    if seconds > 0 { w.end = CACurrentMediaTime() + Double(seconds) }
    w.start()
    app.delegate = w
    // A timed test runs beside other work and leaves the keyboard to whoever uses it.
    app.setActivationPolicy(seconds > 0 ? .accessory : .regular)
    if seconds > 0 { w.window.orderFrontRegardless() } else { w.window.makeKeyAndOrderFront(nil); app.activate() }
    withExtendedLifetime(w) { app.run() }
  }

  private init(width: Int, height: Int) {
    let scale = NSScreen.main?.backingScaleFactor ?? 2
    let r = NSRect(x: 0, y: 0, width: CGFloat(width) / scale, height: CGFloat(height) / scale)
    view = Surface(frame: r)
    window = NSWindow(contentRect: r, styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
    super.init()
    window.title = "hf-view"
    window.contentView = view
    window.isReleasedWhenClosed = false
    window.delegate = self
    window.center()
    window.makeFirstResponder(view)
  }

  private func start() {
    link = CAMetalDisplayLink(metalLayer: view.metal)
    link.preferredFrameLatency = 2
    link.delegate = self
    link.add(to: .main, forMode: .common)
  }

  func windowWillClose(_: Notification) { NSApplication.shared.terminate(nil) }

  nonisolated func metalDisplayLink(_: CAMetalDisplayLink, needsUpdate u: CAMetalDisplayLink.Update) {
    nonisolated(unsafe) let update = u
    MainActor.assumeIsolated { draw(update) }
  }

  private func draw(_ u: CAMetalDisplayLink.Update) {
    let times = times
    if end > 0 { u.drawable.addPresentedHandler { times.add($0.presentedTime) } }
    if !viewer.renderer.showNext(to: u.drawable) { return }
    if end > 0, CACurrentMediaTime() > end {
      let s = viewer.renderer.stats
      print(times.report + String(format: "; %.1f ms GPU, %.1f ms CPU, %dx%d internal, %d frames left out", s.gpuMilliseconds, s.cpuEncodeMilliseconds, s.internalWidth, s.internalHeight,
                                  viewer.renderer.leftOut))
      exit(0)
    }
    let dt = last == 0 ? 1.0 / 120 : min(max(u.targetPresentationTimestamp - last, 1.0 / 480), 0.1)
    last = u.targetPresentationTimestamp
    time += dt
    move(Float(dt))
    viewer.update(time: time, dt: Float(dt))
    viewer.renderer.render(viewer.frame, to: u.drawable)
    if let f = viewer.renderer.failure {
      FileHandle.standardError.write(Data("hf-view: \(f)\n".utf8))
      exit(1)
    }
    viewer.frame.camera.cut = false
    titleAge += 1
    if titleAge >= 30 {
      titleAge = 0
      let s = viewer.renderer.stats, c = viewer.frame.camera, p = c.position
      window.title = String(format: "%.1f ms GPU, %.1f ms CPU, %dx%d, %d k triangles   camera %.2f,%.2f,%.2f,%.1f,%.1f   %.1f h", s.gpuMilliseconds, s.cpuEncodeMilliseconds,
                            s.internalWidth, s.internalHeight, s.visibleTriangles / 1000, p.x, p.y, p.z, degrees(c.yaw), degrees(c.pitch), viewer.frame.environment.timeOfDay)
    }
  }

  private func move(_ dt: Float) {
    let k = view.keys, d = view.takeDrag()
    func axis(_ a: UInt16, _ b: UInt16) -> Float { (k.contains(a) ? 1 : 0) - (k.contains(b) ? 1 : 0) }
    var c = viewer.frame.camera
    if speed.count > 2 { c.position += SIMD3(speed[0], speed[1], speed[2]) * dt }
    if let turn = speed.count == 4 ? speed[3] : speed.count == 1 ? speed[0] : nil { c.yaw += radians(turn) * dt }
    c.yaw = wrapAngle(c.yaw + d.x * 0.004)
    c.pitch = min(max(c.pitch - d.y * 0.004, -1.5), 1.5)
    let pace: Float = NSEvent.modifierFlags.contains(.shift) ? 24 : 4
    c.position += (direction(yaw: c.yaw, pitch: c.pitch) * axis(13, 1) + right(yaw: c.yaw) * axis(2, 0) + worldUp * axis(14, 12)) * pace * dt
    if k.contains(15) { c = home; c.cut = true }
    viewer.frame.camera = c
    var e = viewer.frame.environment
    e.timeOfDay = (e.timeOfDay + axis(17, 5) * dt * 2 + 24).truncatingRemainder(dividingBy: 24)
    if view.takePress(45) { e.snowCover = e.snowCover > 0 ? 0 : 1 }
    viewer.frame.environment = e
    if k.contains(53) { NSApplication.shared.terminate(nil) }
  }
}

private final class Surface: NSView {
  let metal = CAMetalLayer()
  private(set) var keys: Set<UInt16> = []
  private var pressed: Set<UInt16> = []
  private var drag = SIMD2<Float>(0, 0)

  override init(frame: NSRect) { super.init(frame: frame); wantsLayer = true; metal.isOpaque = true; resize() }
  @available(*, unavailable) required init?(coder _: NSCoder) { fatalError("not used") }
  override func makeBackingLayer() -> CALayer { metal }
  override var acceptsFirstResponder: Bool { true }
  override func setFrameSize(_ s: NSSize) { super.setFrameSize(s); resize() }
  override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); resize() }

  private func resize() {
    let s = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
    metal.contentsScale = s
    metal.drawableSize = CGSize(width: max(64, bounds.width * s), height: max(64, bounds.height * s))
  }

  func takeDrag() -> SIMD2<Float> { defer { drag = SIMD2(0, 0) }; return drag }
  func takePress(_ k: UInt16) -> Bool { pressed.remove(k) != nil }
  override func keyDown(with e: NSEvent) { if !e.isARepeat { keys.insert(e.keyCode); pressed.insert(e.keyCode) } }
  override func keyUp(with e: NSEvent) { keys.remove(e.keyCode) }
  override func mouseDragged(with e: NSEvent) { drag += SIMD2(Float(e.deltaX), Float(e.deltaY)) }
  override func rightMouseDragged(with e: NSEvent) { mouseDragged(with: e) }
}
