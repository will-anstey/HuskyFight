import QuartzCore

/// Where the time of a frame goes on the game thread. Read through the automation command `costs`.
struct FrameCosts {
  /// rules: ticks of the simulation or the network. people: poses. things: loot, doors, trains, lifts. picture: handing the frame to the renderer.
  enum Part: Int, CaseIterable { case rules, people, things, sound, hud, picture, all }

  private static let kept = 600
  private var ring = [SIMD8<Float>](repeating: .zero, count: kept)
  private var next = 0, filled = 0
  private var now = SIMD8<Float>.zero, between = SIMD8<Float>.zero
  private var start: CFTimeInterval = 0, last: CFTimeInterval = 0

  mutating func begin() {
    (now, between) = (between, .zero)
    start = CACurrentMediaTime()
    last = start
  }

  /// Everything since the last mark counts for this part.
  mutating func mark(_ p: Part) {
    let t = CACurrentMediaTime()
    now[p.rawValue] += Float(t - last) * 1000
    last = t
  }

  /// Seconds that went into this part between two frames. They are not in `all`.
  mutating func add(_ p: Part, _ seconds: CFTimeInterval) { between[p.rawValue] += Float(seconds) * 1000 }

  /// Time since the last mark that belongs to nothing in particular.
  mutating func skip() { last = CACurrentMediaTime() }

  mutating func end() {
    now[Part.all.rawValue] = Float(CACurrentMediaTime() - start) * 1000
    ring[next] = now
    next = (next + 1) % Self.kept
    filled = min(filled + 1, Self.kept)
  }

  /// Median, 99th percentile and maximum in milliseconds, and the longest frame taken apart.
  var summary: String {
    guard filled > 0 else { return "no frames yet" }
    let r = ring.prefix(filled)
    let lines = Part.allCases.map { p in
      let v = r.map { $0[p.rawValue] }.sorted()
      return String(format: "%@ %.2f / %.2f / %.2f", "\(p)", v[v.count / 2], v[min(v.count - 1, v.count * 99 / 100)], v.last!)
    }
    let worst = r.max { $0[Part.all.rawValue] < $1[Part.all.rawValue] }!
    let parts = Part.allCases.map { String(format: "%@ %.1f", "\($0)", worst[$0.rawValue]) }.joined(separator: ", ")
    return "ms median / p99 / max over \(filled) frames: " + lines.joined(separator: " | ") + " | longest: " + parts
  }
}
