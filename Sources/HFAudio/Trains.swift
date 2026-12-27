import HFCore
import simd

/// Which kind of train runs on a line.
public enum AudioTrain: Int, Sendable, CaseIterable {
  case green = 0, orange, commuter
  /// From `TrainLine.line`, for example "green".
  public init(line: String) { self = line == "green" ? .green : line == "orange" ? .orange : .commuter }
}

/// Puts running trains together from what the game says about each of their cars: wheels, rail joints, motors, squealing curves, brakes, air,
/// doors, and the bell or horn that moves along with the first car. Belongs to the control thread.
final class Trains {
  struct Report {
    var id: UInt32, kind: AudioTrain, first: Bool
    var position: SIMD3<Float>, direction: SIMD3<Float>
    var speed: Float, halfLength: Float, doors: Float, occlusion: Float
  }

  private struct Car {
    var report: Report
    var seen: Int                              // when the last report came
    var place: SIMD3<Float>                    // follows the reports without their jitter
    var speed: Float, occlusion: Float
    var way: Float                             // metres travelled
    // Looked at several times a second.
    var looked: Int, was: (speed: Float, direction: SIMD3<Float>)
    var push: Float = 0, bend: Float = 0       // acceleration along the way, 1 / radius of the curve
    // How much of each part is heard, moving slowly towards what the train does.
    var pull: Float = -6, flange: Float = 0, block: Float = 0
    var doors: Float
    var moving: Bool, passed: Bool
    var doppler: Float = 1
  }

  /// Sounds of one kind of train. Its loops were made for `top` metres a second.
  private struct Make { var roll, hum, axle, chime, warning: Int?; var top: Float }

  private enum Part: UInt64 { case roll = 0, hum, diesel, squeal, brake }

  /// Marks owners that are cars, see `Director.Request.owner`.
  static let owner: UInt32 = 1 << 31
  /// Metres between two joints of the rails, and between the axles of a bogie.
  private static let joint: Float = 18, axles: Float = 2.1

  private var cars: [UInt32: Car] = [:]
  private let makes: [Make]
  private let diesel, squeal, brake, air, open, close, bell, gust: Int?
  private let second = Float(Bank.rate)

  init(_ b: Bank) {
    makes = [Make(roll: b.find("train.roll.light"), hum: b.find("train.hum.green"), axle: b.find("train.axle.light"), chime: b.find("train.chime.green"), warning: b.find("train.bell"), top: 11),
             Make(roll: b.find("train.roll.heavy"), hum: b.find("train.hum.orange"), axle: b.find("train.axle.heavy"), chime: b.find("train.chime.orange"), warning: b.find("train.horn.orange"), top: 15),
             Make(roll: b.find("train.roll.fast"), hum: nil, axle: b.find("train.axle.heavy"), chime: nil, warning: b.find("train.horn.commuter"), top: 30)]
    (diesel, squeal, brake, air) = (b.find("train.diesel"), b.find("train.squeal"), b.find("train.brake"), b.find("train.air"))
    (open, close, bell, gust) = (b.find("train.doors.open"), b.find("train.doors.close"), b.find("train.bell.soft"), b.find("train.gust"))
  }

  func report(_ r: Report, _ now: Int) {
    if var c = cars[r.id] {
      c.report = r
      c.seen = now
      cars[r.id] = c
    } else {
      // Cars of one train that are seen together click over the joints one after another.
      let id = Int(r.id & 0xFF)
      cars[r.id] = Car(report: r, seen: now, place: r.position, speed: r.speed, occlusion: r.occlusion, way: 1e4 - Float(id) * (2 * r.halfLength + 0.8), looked: now,
                       was: (r.speed, r.direction), doors: r.doors, moving: r.speed > 0.5, passed: true)
    }
  }

  func clear() { cars.removeAll() }

  /// Where a sound that belongs to a car is now, at its front, and how much the movement changes its pitch.
  func carrier(_ owner: UInt32) -> (position: SIMD3<Float>, doppler: Float)? {
    guard owner & Self.owner != 0, let c = cars[owner & ~Self.owner] else { return nil }
    return (c.place + c.report.direction * c.report.halfLength + SIMD3(0, 2, 0), c.doppler)
  }

  /// Bell or horn of the train whose front is nearest to a place. own means that it is meant for the listener, who must not miss it.
  func warn(_ kind: AudioTrain, at p: SIMD3<Float>, own: Bool, occlusion: Float, _ d: Director) {
    guard let s = makes[kind.rawValue].warning else { return }
    var best: UInt32 = 0, least: Float = 60
    for (id, c) in cars where c.report.first && c.report.kind == kind {
      let away = simd_distance(c.place + c.report.direction * c.report.halfLength, p)
      if away < least { (best, least) = (Self.owner | id, away) }
    }
    let e = d.bank.entries[s], n = simd_distance(p, d.ear.position)
    var q = Director.Request(sound: s, position: p, occlusion: own ? 0 : occlusion, owner: best, due: d.clock)
    if own { q.gain = max(0, -13 - e.level - (d.bank.kinds[e.kind].curve?.level(n) ?? 0)) }   // as loud as if it were near
    else { q.due += Int(n / 343 * second) }
    d.play(q)
    if own { d.alarm(seconds: 1.6) }
  }

  func step(_ dt: Float, _ d: Director) {
    guard !cars.isEmpty else { return }
    let ear = d.ear.position, tube = d.around.indoors > 0.5 && d.around.room == .tunnel
    for id in Array(cars.keys) {
      guard var c = cars[id] else { continue }
      let age = Float(d.clock - c.seen) / second
      if age > 0.5 { cars[id] = nil; continue }
      let r = c.report, m = makes[r.kind.rawValue], f = r.direction, h = r.halfLength
      let aim = r.position + f * (r.speed * age)
      c.place += f * (c.speed * dt)
      c.place = simd_distance_squared(c.place, aim) > 25 ? aim : simd_mix(c.place, aim, SIMD3(repeating: damp(10, dt)))
      c.speed += (r.speed - c.speed) * damp(25, dt)
      c.occlusion += (r.occlusion - c.occlusion) * damp(6, dt)
      let v = c.speed, x = v / m.top, before = c.way
      c.way += v * dt

      // What it is doing.
      let gap = Float(d.clock - c.looked) / second
      if gap > 0.12 {
        c.push = (r.speed - c.was.speed) / gap
        let turn = acos(min(max(simd_dot(f, c.was.direction), -1), 1))
        c.bend = v > 1 ? turn / (v * gap) : 0
        (c.looked, c.was) = (d.clock, (r.speed, f))
      }
      let strain: Float = c.push > 0.25 ? 2 : c.push < -0.3 ? -3 : -6
      c.pull += (strain - c.pull) * damp(2.5, dt)
      let curve = saturate((c.bend - 1 / 220) * 103) * saturate(v / 3)
      c.flange += (curve - c.flange) * damp(3, dt)
      let slow = c.push < -0.3 ? saturate((-c.push - 0.2) / 0.5) * saturate((9.5 - v) / 4) * saturate(v / 0.7) : 0
      c.block += (slow - c.block) * damp(slow > c.block ? 4 : 9, dt)

      // Along the whole car something makes a noise, so it sounds from where it is nearest.
      let along = simd_dot(ear - c.place, f), near = c.place + f * min(max(along, -0.8 * h), 0.8 * h) + SIMD3(0, 0.6, 0)
      let to = near - ear, n = simd_length(to)
      c.doppler = 343 / (343 + (n > 0.5 && abs(along) > 0.8 * h ? simd_dot(f, to) / n * v : 0))
      let far: Float = tube ? 5 * saturate((n - 20) / 60) : 0        // a tunnel carries it further
      func go(_ p: Part, _ s: Int?, _ db: Float, _ pitch: Float, at place: SIMD3<Float>? = nil) {
        guard let s, db > -36 else { return }
        d.startLoop(1 << 50 | p.rawValue << 32 | UInt64(id), Director.Request(sound: s, position: place ?? near, gain: db + far, pitch: max(0.2, pitch * c.doppler), occlusion: c.occlusion), kept: true, fade: 0.35)
      }
      if v > 0.2 { go(.roll, m.roll, 30 * log10(max(x, 0.05)), 0.55 + 0.45 * x) }
      go(.hum, m.hum, lerp(-14, c.pull, saturate(v / 3)), 0.25 + 0.75 * x)
      if r.kind == .commuter, r.first { go(.diesel, diesel, max(-3, c.pull + 3), 0.88 + 0.14 * x, at: c.place + SIMD3(0, 2.5, 0)) }
      if c.flange > 0.02 { go(.squeal, squeal, lerp(-22, 0, c.flange), 0.93 + 0.1 * x + Float(id % 7) * 0.012) }
      if c.block > 0.02 { go(.brake, brake, lerp(-22, 0, c.block), 0.72 + 0.36 * saturate(v / 9)) }

      func once(_ s: Int?, _ db: Float = 0, at place: SIMD3<Float>? = nil, pitch: Float = 1, in delay: Float = 0) {
        guard let s else { return }
        d.play(Director.Request(sound: s, position: place ?? near, gain: db, pitch: pitch, occlusion: c.occlusion, due: d.clock + Int(delay * second)))
      }
      if v > 1.2, n < 90 {
        for k in 0..<4 {
          let at = (k < 2 ? 0.7 * h : -0.7 * h) + (k & 1 == 0 ? 0.5 : -0.5) * Self.axles, a = (before + at) / Self.joint, b = (c.way + at) / Self.joint
          guard b.rounded(.down) > a.rounded(.down) else { continue }
          // The moment of the crossing lies within the last step; a fixed delay keeps the rhythm even.
          once(m.axle, 20 * log10(max(x, 0.2)), at: c.place + f * at, pitch: 0.9 + 0.12 * x, in: 0.03 - (c.way - b.rounded(.down) * Self.joint - at) / v)
        }
      }
      if r.first {
        // The wave of air in front of it.
        let ahead = simd_dot(ear - (c.place + f * h), f)
        if ahead > 1 { c.passed = false } else if !c.passed {
          c.passed = true
          if v > 7, n < 12 { once(gust, 20 * log10(v / 25)) }
        }
      }
      if v > 0.6 { c.moving = true } else if c.moving, v < 0.1 {
        c.moving = false
        if d.random.unit() < 0.7 { once(air, at: c.place, in: 0.15 + 0.5 * d.random.unit()) }
      }
      if r.doors > 0.02, c.doors <= 0.02 { once(open) }
      if r.doors < 0.98, c.doors >= 0.98 {
        once(close, in: 0.05)
        if id & 1 == 0 { once(m.chime) }
      }
      if r.doors <= 0.02, c.doors > 0.02, r.first, r.kind == .green { once(bell, at: c.place + f * h, in: 0.1) }
      c.doors = r.doors
      cars[id] = c
    }
  }
}
