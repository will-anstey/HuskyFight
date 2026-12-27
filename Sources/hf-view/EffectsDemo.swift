import Foundation
import HFCore
import simd

/// Weather, storm, screen effects and one-shot effects for captures.
struct EffectsDemo {
  static let help = """
      --preset winter,goldenHour   environment of the game: autumn|winter|snowDay, morning|afternoon|goldenHour|night
      --wind x,z                   metres per second
      --storm radius,x,z           the closing storm around a point; how far inside the camera is follows from it
      --effect name                one or several with commas, or all: \(EffectKind.allCases.map { "\($0)" }.joined(separator: " "))
      --effect-at x,y,z            default is 4 m in front of the camera; several effects stand side by side
      --effect-vector x,y,z        normal, direction, or the end point of a tracer
      --effect-color r,g,b  --effect-scale 1  --effect-surface snow
      --effect-count 20            copies side by side and above each other, 2.5 m apart, to measure many at once
      --effect-age 0.2             seconds from the start of the effect to the picture
      --effect-every 2.5           seconds between repeats in the window
      --tread x,y,z                somebody invisible stands there, to see how grass makes way
      --frost 0  --damage 0  --blur 0  --fade 0   screen effects, 0 to 1
    """

  private var events: [EffectEvent] = []
  private var environment: ((inout EnvironmentState) -> Void)?
  private var storm: StormVisual?
  private let screen: (frost: Float, damage: Float, blur: Float, fade: Float)
  private let start: Double, every: Double
  private var next: Double
  private let tread: SIMD3<Float>?
  private let offscreen: Bool

  init(_ o: Options) throws {
    screen = (try o.number("frost", 0), try o.number("damage", 0), try o.number("blur", 0), try o.number("fade", 0))
    offscreen = o.text("out") != nil
    tread = try o.numbers("tread", 3...3).map { SIMD3($0[0], $0[1], $0[2]) }
    every = Double(try o.number("effect-every", 2.5))
    // Offscreen time starts at 100 and advances by 1/60 for each frame.
    let last = 100 + Double(max(1, try o.number("frames", 64)) - 1) / 60
    start = offscreen ? last - Double(try o.number("effect-age", 0.2)) : 100.5
    next = start

    if let p = o.text("preset") {
      let parts = p.split(separator: ",").map(String.init), season = parts[0], time = parts.count > 1 ? parts[1] : "afternoon"
      guard let s = Self.seasons[season], let t = Self.times[time] else { throw Failure("--preset needs a season and a time of day") }
      // Single values given on the command line win.
      let own = Set(["day", "foliage", "snow", "snowfall", "clouds", "time-of-day"].filter { o.has($0) })
      environment = { e in
        if !own.contains("day") { e.dayOfYear = s.0 }
        if !own.contains("foliage") { e.foliage = s.1 }
        if !own.contains("snow") { e.snowCover = s.2 }
        if !own.contains("snowfall") { e.snowfall = s.3 }
        if !own.contains("clouds") { e.cloudCover = s.4 }
        if !own.contains("time-of-day") { e.timeOfDay = season == "autumn" ? t.autumn : t.winter }
      }
    }
    if let w = try o.numbers("wind", 2...2) {
      let before = environment
      environment = { e in before?(&e); e.wind = SIMD2(w[0], w[1]) }
    }
    if let s = try o.numbers("storm", 1...3) {
      var v = StormVisual()
      v.active = true
      v.radius = s[0]
      v.center = SIMD2(s.count > 1 ? s[1] : 0, s.count > 2 ? s[2] : 0)
      storm = v
    }

    if let names = o.text("effect") {
      let kinds = try names == "all" ? EffectKind.allCases : names.split(separator: ",").map { n in
        guard let k = EffectKind.allCases.first(where: { "\($0)" == n }) else { throw Failure("unknown effect \(n)") }
        return k
      }
      let at = try o.numbers("effect-at", 3...3), vector = try o.numbers("effect-vector", 3...3), color = try o.numbers("effect-color", 3...3), scale = try o.number("effect-scale", 0)
      var surface = SurfaceTag.concrete
      if let t = o.text("effect-surface") { guard let s = SurfaceTag.allCases.first(where: { "\($0)" == t }) else { throw Failure("unknown surface \(t)") }; surface = s }
      for (i, k) in kinds.enumerated() {
        var e = EffectEvent(k, at: SIMD3(repeating: .nan), surface: surface)
        let d = Self.typical(k)
        (e.vector, e.color, e.scale) = (d.vector, d.color, d.scale)
        if let v = vector { e.vector = SIMD3(v[0], v[1], v[2]) }
        if let c = color { e.color = SIMD3(c[0], c[1], c[2]) }
        if scale > 0 { e.scale = scale }
        // A missing position is filled in from the camera. Its offset is kept until then.
        let offset = (Float(i) - Float(kinds.count - 1) / 2) * 3
        if let p = at { e.position = SIMD3(p[0], p[1], p[2]) + SIMD3(offset, 0, 0) } else { e.position = SIMD3(.nan, offset, d.height) }
        for n in 0..<max(1, Int(try o.number("effect-count", 1))) {
          var copy = e
          if at != nil { copy.position += SIMD3(Float(n % 5) * 2.5, Float(n / 5) * 2.5, 0) } else { copy.position += SIMD3(0, Float(n % 5) * 2.5, Float(n / 5) * 2.5) }
          events.append(copy)
        }
      }
    }
  }

  /// Call at the end of each update of the frame.
  mutating func update(_ f: inout RenderFrame, time: Double, dt: Float) {
    environment?(&f.environment)
    (f.frost, f.damageVignette, f.menuBlur, f.fade) = (screen.frost, screen.damage, screen.blur, screen.fade)
    let c = f.camera
    if var s = storm {
      // The same rule as in GameLoop.
      s.cameraInside = saturate((simd_distance(SIMD2(c.position.x, c.position.z), s.center) - s.radius) / 12)
      f.environment.storm = s
      f.frost = max(f.frost, s.cameraInside * 0.7)
    }
    if let p = tread, !f.characters.contains(where: { $0.id == 77 }) {
      f.characters.append(CharacterInstance(id: 77, skin: "nobody", paletteOffset: 0, jointCount: 0, bounds: AABB(min: p - SIMD3(0.35, 0, 0.35), max: p + SIMD3(0.35, 1.8, 0.35))))
    }
    f.effects.removeAll()
    if events.isEmpty || time + 1e-6 < next { return }
    next = offscreen ? .infinity : time + every
    for var e in events {
      if e.position.x.isNaN {
        let ahead = c.position + forward(yaw: c.yaw) * 4 + right(yaw: c.yaw) * e.position.y
        e.position = SIMD3(ahead.x, max(0, c.position.y - 1.7) + e.position.z, ahead.z)
      }
      f.effects.append(e)
    }
  }

  private static let seasons: [String: (Float, Float, Float, Float, Float)] = [
    "autumn": (292, 1, 0, 0, 0.3), "winter": (358, 0, 0.35, 0, 0.4), "snowDay": (20, 0, 1, 0.6, 0.85),
  ]
  private static let times: [String: (winter: Float, autumn: Float)] = [
    "morning": (8.6, 8.4), "afternoon": (12.4, 13.5), "goldenHour": (15.5, 16.9), "night": (21.5, 21.5),
  ]

  /// What the game passes for each kind.
  private static func typical(_ k: EffectKind) -> (vector: SIMD3<Float>, color: SIMD3<Float>, scale: Float, height: Float) {
    let ice = SIMD3<Float>(0.45, 0.8, 1), white = SIMD3<Float>(1, 1, 1), up = worldUp
    switch k {
    case .muzzleFlash: return (SIMD3(0, 0, -1), ice, 1, 1.4)
    case .impact: return (SIMD3(0, 0, 1), ice, 1, 1.2)
    case .snowBurst: return (up, white, 0.8, 1.2)
    case .explosion: return (up, SIMD3(0.85, 0.93, 1), 4.2, 0.1)
    case .smoke: return (up, white, 4, 0.1)
    case .tracer: return (SIMD3(30, 1.2, -60), ice, 1, 1.4)
    case .puckTrail: return (SIMD3(1, 0, 0), SIMD3(1, 0.25, 0.22), 1, 1.2)
    case .iceShards: return (SIMD3(0, 0.3, 1), ice, 1, 1.2)
    case .footstepPuff, .landingPuff: return (up, white, 1, 0)
    case .elimination: return (up, white, 1, 1.1)
    case .heal: return (up, SIMD3(0.4, 1, 0.55), 1, 1.1)
    case .armorBreak: return (up, SIMD3(0.4, 0.7, 1), 1, 1.1)
    case .pickup: return (up, SIMD3(1, 0.46, 0.06), 1, 0.7)
    case .containerOpen: return (up, SIMD3(1, 0.75, 0.35), 1, 0.8)
    case .glassBreak: return (SIMD3(0, 0, 1), white, 1, 1.6)
    case .gliderDeploy: return (up, white, 1, 3)
    case .airshipExhaust: return (SIMD3(1, 0, 0), white, 1, 3)
    case .supplyBeacon: return (up, SIMD3(1, 0.75, 0.35), 1, 0)
    case .confetti: return (up, white, 2, 3)
    case .skateSpray: return (SIMD3(0.8, 0, 0.6), white, 1, 0)
    }
  }
}
