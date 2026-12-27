import Foundation
import HFCore
import simd

/// One car of a train at some moment.
public struct TrainCar: Sendable, Equatable {
  /// Index into TrainSchedule.lines.
  public var line: Int
  /// Number of the train on its line. The same train keeps its number all the way.
  public var train: Int
  /// 0 is the first car.
  public var index: Int
  /// Below its middle, on top of the rails. Meshes have their front at local -Z.
  public var position: SIMD3<Float>
  public var yaw: Float
  /// Positive when it goes uphill.
  public var pitch: Float
  public var speed: Float
  /// Half width and half length of its body, and the heights of its lower edge and roof above the rails.
  public var halfWidth, halfLength, bottom, top: Float
  /// How far its doors are open, 0 to 1, and on which side the platform is: 1 for the right in the direction of travel, -1 for the left.
  public var doors: Float = 0
  public var doorSide = 1

  /// Stays the same for the same car, on every machine.
  public var id: UInt32 { UInt32(line & 0xFF) << 24 | UInt32(train & 0xFFFF) << 8 | UInt32(index & 0xFF) }
  /// For drawing: origin on the rails below its middle, -Z towards the front.
  public var transform: simd_float4x4 { simd_float4x4(translation: position, rotation: yawRotation(yaw) * simd_quatf(angle: pitch, axis: SIMD3(1, 0, 0))) }
  public var velocity: SIMD3<Float> { direction(yaw: yaw, pitch: pitch) * speed }
  /// A point in the car's own frame: x to its right, y up from the rails, z to its back.
  func local(_ p: SIMD3<Float>) -> SIMD3<Float> {
    let r = p - position, f = forward(yaw: yaw), along = simd_dot(SIMD2(r.x, r.z), SIMD2(f.x, f.z))
    return SIMD3(simd_dot(r, right(yaw: yaw)), r.y - along * tan(pitch), -along)
  }
  func world(_ l: SIMD3<Float>) -> SIMD3<Float> { position + right(yaw: yaw) * l.x + forward(yaw: yaw) * -l.z + SIMD3(0, l.y - l.z * tan(pitch), 0) }
}

/// Where all trains are. That follows from the clock of the match alone, so nothing about trains goes over the network:
/// host and clients ask for the same tick and get the same answer. A line runs all the time, also before the match begins.
/// Trains go their way whatever is in it; they never look at the world.
public final class TrainSchedule: Sendable {
  public let lines: [TrainLine]
  private let runs: [Run]
  private let grid: SpatialGrid
  private let firstPoint: [Int]

  /// Seconds on the clock of the match. `fraction` is the part of the next tick that has passed, for drawing.
  public static func time(tick: UInt32, fraction: Float = 0) -> Double { (Double(tick) + Double(fraction)) / ticksPerSecond }
  static let ticksPerSecond = 60.0

  /// The model of a car. Those with an open version show it while people get on and off.
  public func mesh(of c: TrainCar) -> String { c.doors > 0.5 ? openMesh(c.line) ?? lines[c.line].mesh : lines[c.line].mesh }
  func openMesh(_ line: Int) -> String? { lines[line].line == "orange" ? lines[line].mesh + "_open" : nil }

  /// Half width, lower edge and roof of a car, unless its mesh says otherwise.
  static func body(_ line: String) -> (halfWidth: Float, bottom: Float, top: Float) {
    switch line {
    case "green": (1.30, 0.3, 3.5)
    case "orange": (1.40, 0.35, 3.62)
    default: (1.50, 0.45, 4.5)
    }
  }

  init(_ lines: [TrainLine], body: (TrainLine) -> (halfWidth: Float, bottom: Float, top: Float) = { TrainSchedule.body($0.line) }) {
    var good: [TrainLine] = [], runs: [Run] = []
    for l in lines {
      guard let r = Run(l, body(l)) else { log.warning("world: train line \(l.name, privacy: .public) has no usable path"); continue }
      good.append(l)
      runs.append(r)
    }
    var places: [SIMD3<Float>] = [], first: [Int] = []
    for r in runs { first.append(places.count); places += r.points }
    var g = SpatialGrid()
    g.rebuild(places.count) { places[$0] }
    self.lines = good
    self.runs = runs
    grid = g
    firstPoint = first + [places.count]
  }

  /// The same schedule, with doors that open towards the platforms of a world.
  func facing(_ w: CollisionWorld) -> TrainSchedule {
    guard !runs.isEmpty else { return self }
    var facing = runs
    for (k, r) in runs.enumerated() {
      facing[k].sides = r.halts.map { t in
        var height = SIMD2<Float>.zero
        for i in 0..<lines[k].cars {
          let c = r.car(k, 0, i, r.moment(at: t))
          for s in 0...1 {
            let side: Float = s == 0 ? -1 : 1
            // Whatever is higher than the other side is the platform.
            if let h = w.raycast(from: c.world(SIMD3(side * (c.halfWidth + 0.7), 2.3, 0)), direction: SIMD3(0, -1, 0), maxDistance: 3.3, mask: .all.subtracting(.movers)) { height[s] += h.position.y - c.position.y + 1 }
          }
        }
        return height[0] > height[1] + 0.05 ? -1 : 1
      }
    }
    return TrainSchedule(self, facing)
  }

  /// What stands where cars go, and stops without a platform. For tools.
  func obstacles(_ w: CollisionWorld) -> [(position: SIMD3<Float>, detail: String)] {
    let bare = SurfaceMask.all.subtracting(.movers)
    var found: [(position: SIMD3<Float>, detail: String)] = []
    for (k, r) in runs.enumerated() {
      let name = lines[k].name, b = r.body
      var i = 0
      while i + 1 < r.points.count {
        let p = r.points[i], q = r.points[i + 1], d = q - p, side = right(yaw: yawPitch(of: d).yaw)
        var hit: RayHit?
        for y in [b.bottom + 0.35, (b.bottom + b.top) / 2, b.top - 0.15] {
          for x in [Float(0), 0.75, -0.75, b.halfWidth - 0.05, 0.05 - b.halfWidth] where hit == nil {
            hit = w.raycast(from: p + side * x + SIMD3(0, y, 0), direction: simd_normalize(d), maxDistance: simd_length(d), mask: bare)
          }
        }
        if let h = hit {
          found.append((h.position, String(format: "%@: %@ on the track %d m along it, %.1f m above the rails", name, "\(h.surface)", i, h.position.y - p.y)))
          // One report for everything within a few metres.
          i += 12
        } else { i += 1 }
      }
      for t in r.halts {
        let c = r.car(k, 0, lines[k].cars / 2, r.moment(at: t))
        let high = [Float(-1), 1].contains { s in
          w.raycast(from: c.world(SIMD3(s * (c.halfWidth + 0.5), 2.4, 0)), direction: SIMD3(0, -1, 0), maxDistance: 2.4, mask: bare).map { $0.position.y > c.position.y + 0.05 } ?? false
        }
        if !high { found.append((c.position, "\(name): no platform beside the stop")) }
      }
    }
    return found
  }

  private init(_ s: TrainSchedule, _ r: [Run]) { (lines, runs, grid, firstPoint) = (s.lines, r, s.grid, s.firstPoint) }

  // MARK: Where they are

  public func cars(at seconds: Double) -> [TrainCar] {
    var all: [TrainCar] = []
    cars(at: seconds, into: &all)
    return all
  }

  public func cars(at seconds: Double, into all: inout [TrainCar]) {
    all.removeAll(keepingCapacity: true)
    for (k, r) in runs.enumerated() {
      let l = lines[k], t = seconds - Double(l.offset), h = Double(l.headway)
      var n = Int(((t - r.duration) / h).rounded(.up))
      while Double(n) * h <= t {
        let m = r.moment(at: t - Double(n) * h)
        for i in 0..<l.cars { all.append(r.car(k, n, i, m)) }
        n += 1
      }
    }
  }

  /// One car that is already known, at another time. Nil when its train is not on the way then.
  func car(_ c: TrainCar, at seconds: Double) -> TrainCar? {
    let r = runs[c.line], t = since(c, seconds)
    guard t >= 0, t <= r.duration else { return nil }
    return r.car(c.line, c.train, c.index, r.moment(at: t))
  }

  /// Seconds since a train set off.
  private func since(_ c: TrainCar, _ seconds: Double) -> Double { seconds - Double(lines[c.line].offset) - Double(c.train) * Double(lines[c.line].headway) }

  /// Metres along the path of a train's front.
  func front(of c: TrainCar, at seconds: Double) -> Float { runs[c.line].moment(at: since(c, seconds)).front }

  // MARK: What is coming

  public struct Passage: Sendable, Equatable {
    public var line: Int
    public var train: Int
    /// Seconds until its front is here, 0 when some of it is here now, and until its end has gone by.
    public var arrives, leaves: Double
    /// How fast the front is when it gets here.
    public var speed: Float
  }

  /// Would a passing car touch somebody who stands here? margin is the space that has to stay free beside it.
  public func isOnTrack(_ p: SIMD3<Float>, margin: Float = 0.4) -> Bool { !tracks(at: p, margin: margin).isEmpty }

  /// The next train over a place beside or between the rails, or nil when no track is near.
  public func nextTrain(at p: SIMD3<Float>, time seconds: Double, margin: Float = 0.4) -> Passage? {
    tracks(at: p, margin: margin).map { k, s in
      let r = runs[k], l = lines[k], t = seconds - Double(l.offset), h = Double(l.headway)
      let come = r.time(front: s - 0.4), gone = r.time(front: s + r.length + 0.4)
      let n = Int(((t - gone) / h).rounded(.up)), start = Double(n) * h
      return Passage(line: k, train: n, arrives: max(0, start + come - t), leaves: start + gone - t, speed: r.moment(at: come).speed)
    }.min { $0.arrives < $1.arrives }
  }

  /// Lines whose cars reach a point, and how far along their path it is.
  private func tracks(at p: SIMD3<Float>, margin: Float) -> [(line: Int, along: Float)] {
    guard !runs.isEmpty, p.isFinite else { return [] }
    var best: [(line: Int, along: Float, off: Float)] = []
    grid.visit(near: p, radius: 3.5 + margin) { i in
      var k = 0
      while i >= firstPoint[k + 1] { k += 1 }
      let r = runs[k], n = i - firstPoint[k], from = max(n - 1, 0), to = min(n + 1, r.points.count - 1), a = r.points[from], b = r.points[to]
      let d = SIMD2(b.x - a.x, b.z - a.z), v = SIMD2(p.x - a.x, p.z - a.z), t = saturate(simd_dot(v, d) / max(simd_length_squared(d), 1e-6))
      let off = simd_length(v - d * t), y = p.y - lerp(a.y, b.y, t)
      guard off < r.body.halfWidth + margin, y > -1.8, y < r.body.top else { return }
      let along = (Float(from) + t * Float(to - from)) * Run.step
      if let j = best.firstIndex(where: { $0.line == k }) { if off < best[j].off { best[j] = (k, along, off) } } else { best.append((k, along, off)) }
    }
    return best.map { ($0.line, $0.along) }
  }

  // MARK: Space that they need

  static let stretch: Float = 16

  /// One box around every stretch of track, wide enough for whatever stands on it.
  func stretches() -> [AABB] {
    runs.flatMap { r in
      (0..<r.stretches).map { i in
        let b = min(r.points.count - 1, Int(Float(i + 1) * Self.stretch / Run.step) + 1), a = min(max(0, Int(Float(i) * Self.stretch / Run.step) - 1), b)
        var box = AABB.empty
        for k in a...b { box.grow(r.points[k]) }
        // In a curve the middle and the ends of a car stand out to the sides.
        box.min -= SIMD3(r.body.halfWidth + 1.5, 1, r.body.halfWidth + 1.5)
        box.max += SIMD3(r.body.halfWidth + 1.5, r.body.top + 1, r.body.halfWidth + 1.5)
        return box
      }
    }
  }

  /// Calls the closure for both halves of a car with every stretch that they stand on. Halves follow slopes and curves better.
  func occupy(_ c: TrainCar, front: Float, _ body: (_ stretch: Int, _ center: SIMD3<Float>, _ half: SIMD3<Float>) -> Void) {
    var first = 0
    for k in 0..<c.line { first += runs[k].stretches }
    let r = runs[c.line], h = c.halfLength / 2, middle = front - Float(c.index) * (lines[c.line].carLength + lines[c.line].gap) - c.halfLength
    for side in [Float(-1), 1] as InlineArray<2, Float> {
      let center = c.world(SIMD3(0, (c.bottom + c.top) / 2, side * h)), s = middle - side * h
      let a = max(0, Int((s - h - 1) / Self.stretch)), b = min(r.stretches - 1, Int((s + h + 1) / Self.stretch))
      if a <= b { for i in a...b { body(first + i, center, SIMD3(c.halfWidth, (c.top - c.bottom) / 2, h)) } }
    }
  }
}

/// The way of one train from the first point of its line to the last, worked out once.
private struct Run: Sendable {
  static let step: Float = 1
  static let acceleration: Float = 1.25, braking: Float = 1.15
  /// Sideways acceleration in curves that nobody minds.
  static let sideways: Float = 1.1

  /// The path with a point for every metre.
  let points: [SIMD3<Float>]
  let body: (halfWidth: Float, bottom: Float, top: Float)
  /// Of the whole train.
  let length: Float
  let duration: Double
  let stretches: Int
  private let carLength, gap: Float
  /// Where the front is at some moments, how fast, and when it arrives there and leaves again. The two differ at stops only.
  private let at, speed: [Float]
  private let arrive, leave: [Double]
  /// When it stands at its stops, and the side of the platform there.
  let halts: [Double]
  var sides: [Int]

  struct Moment { var front, speed: Float; var doors: Float = 0; var side = 1 }

  init?(_ l: TrainLine, _ body: (halfWidth: Float, bottom: Float, top: Float)) {
    guard l.cars > 0, l.carLength > 1, l.speed > 0.5, l.headway > 1, l.path.count > 1, l.path.allSatisfy(\.isFinite) else { return nil }
    var p: [SIMD3<Float>] = [l.path[0]], rest = Self.step
    for (a, b) in zip(l.path, l.path.dropFirst()) {
      let d = simd_distance(a, b)
      var t = rest
      while t <= d { p.append(a + (b - a) * (t / d)); t += Self.step }
      rest = t - d
    }
    let begin = Float(l.cars) * l.carLength + Float(l.cars - 1) * l.gap, end = Float(p.count - 1) * Self.step
    guard end > begin + 5 else { return nil }

    // Moments: every metre, and exactly at the stops.
    let stops = l.stops.filter { $0.at > begin + 1 && $0.at < end - 1 }.sorted { $0.at < $1.at }
    var s: [Float] = [], wait: [Double] = [], x = begin, k = 0
    while x < end - 0.05 {
      if k < stops.count, stops[k].at < x + 0.3 {
        s.append(stops[k].at)
        wait.append(Double(max(stops[k].dwell, 0.1)))
        while x - stops[k].at < 0.3 { x += Self.step }
        k += 1
        continue
      }
      s.append(x)
      wait.append(0)
      x += Self.step
    }
    s.append(end)
    wait.append(0)

    // As fast as the sharpest curve below the train allows.
    var v = [Float](repeating: l.speed, count: s.count)
    func heading(_ a: Float, _ b: Float) -> Float { yawPitch(of: Self.point(p, b) - Self.point(p, a)).yaw }
    for i in s.indices {
      var bend: Float = 0
      for back in stride(from: Float(0), through: begin, by: 8) {
        let c = s[i] - back
        bend = max(bend, abs(wrapAngle(heading(c, min(c + 7, end)) - heading(max(c - 7, 0), c))) / 7)
      }
      if bend > 1e-4 { v[i] = min(v[i], max(3, (Self.sideways / bend).squareRoot())) }
      if wait[i] > 0 { v[i] = 0 }
    }
    // Softly from a standstill, and softly into it.
    func gentle(_ v: Float) -> Float { min(1, 0.3 + v / 3) }
    for i in 1..<s.count { v[i] = min(v[i], (v[i - 1] * v[i - 1] + 2 * Self.acceleration * gentle(v[i - 1]) * (s[i] - s[i - 1])).squareRoot()) }
    for i in stride(from: s.count - 2, through: 0, by: -1) { v[i] = min(v[i], (v[i + 1] * v[i + 1] + 2 * Self.braking * gentle(v[i + 1]) * (s[i + 1] - s[i])).squareRoot()) }
    var t = 0.0, come: [Double] = [], go: [Double] = []
    for i in s.indices {
      if i > 0 { t += 2 * Double(s[i] - s[i - 1]) / Double(max(v[i] + v[i - 1], 0.05)) }
      come.append(t)
      t += wait[i]
      go.append(t)
    }
    points = p
    self.body = body
    length = begin
    duration = t
    stretches = Int(end / TrainSchedule.stretch) + 1
    (carLength, gap) = (l.carLength, l.gap)
    (at, speed, arrive, leave) = (s, v, come, go)
    halts = come.indices.filter { come[$0] < go[$0] }.map { (come[$0] + go[$0]) / 2 }
    sides = [Int](repeating: 1, count: halts.count)
  }

  private static func point(_ p: [SIMD3<Float>], _ s: Float) -> SIMD3<Float> {
    let x = min(max(s / step, 0), Float(p.count - 1)), i = min(Int(x), p.count - 2)
    return p[i] + (p[i + 1] - p[i]) * (x - Float(i))
  }

  /// Metres along the path and speed, so many seconds after the train set off.
  func moment(at t: Double) -> Moment {
    var lo = 0, hi = arrive.count - 1
    while lo < hi { let m = (lo + hi + 1) / 2; if arrive[m] <= t { lo = m } else { hi = m - 1 } }
    if arrive[lo] < leave[lo], t <= leave[lo] {
      // Doors open shortly after it has come to rest, and are closed a second before it leaves.
      let open = min(saturate(Float(t - arrive[lo] - 0.7) / 0.9), saturate(Float(leave[lo] - t - 1) / 0.9))
      return Moment(front: at[lo], speed: 0, doors: open, side: sides[halts.firstIndex { $0 >= arrive[lo] } ?? 0])
    }
    guard lo + 1 < at.count, t > leave[lo] else { return Moment(front: at[lo], speed: speed[lo]) }
    let d = at[lo + 1] - at[lo], a = (speed[lo + 1] * speed[lo + 1] - speed[lo] * speed[lo]) / (2 * d), x = Float(t - leave[lo])
    return Moment(front: at[lo] + min(d, speed[lo] * x + a * x * x / 2), speed: max(0, speed[lo] + a * x))
  }

  /// When the front gets to a place.
  func time(front s: Float) -> Double {
    if s <= at[0] { return 0 }
    if s >= at[at.count - 1] { return duration }
    var lo = 0, hi = at.count - 1
    while lo < hi { let m = (lo + hi + 1) / 2; if at[m] <= s { lo = m } else { hi = m - 1 } }
    let d = at[lo + 1] - at[lo], a = (speed[lo + 1] * speed[lo + 1] - speed[lo] * speed[lo]) / (2 * d), x = s - at[lo]
    let v = max(0, speed[lo] * speed[lo] + 2 * a * x).squareRoot()
    return leave[lo] + 2 * Double(x) / Double(max(v + speed[lo], 0.05))
  }

  /// A car stands on two bogies that follow the rails.
  func car(_ line: Int, _ train: Int, _ i: Int, _ m: Moment) -> TrainCar {
    let nose = m.front - Float(i) * (carLength + gap), a = Self.point(points, nose - carLength * 0.2), b = Self.point(points, nose - carLength * 0.8), w = yawPitch(of: a - b)
    return TrainCar(line: line, train: train, index: i, position: (a + b) / 2, yaw: w.yaw, pitch: w.pitch, speed: m.speed,
                    halfWidth: body.halfWidth, halfLength: carLength / 2, bottom: body.bottom, top: body.top, doors: m.doors, doorSide: m.side)
  }
}
