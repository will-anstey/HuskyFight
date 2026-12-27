import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

@Suite struct TrainTests {
  /// Straight on, a bend of 60 m radius to the left, straight on uphill.
  static let bend: TrainLine = {
    var p: [SIMD3<Float>] = stride(from: Float(0), through: 200, by: 10).map { SIMD3($0, 0, 0) }
    for k in 1...18 { let a = Float(k) * .pi / 36; p.append(SIMD3(200 + sin(a) * 60, 0, -60 + cos(a) * 60)) }
    for k in 1...30 { p.append(SIMD3(260, Float(k) * 0.3, -60 - Float(k) * 10)) }
    return .make(line: "green", name: "Bend", path: p, cars: 3, mesh: "x", carLength: 20, speed: 14, headway: 50, offset: 7, stops: [(at: 120, dwell: 10), (at: 420, dwell: 6)])
  }()

  @Test func runsSmoothlyAndStopsWhereItShould() {
    let s = TrainSchedule([Self.bend]), dt = 1.0 / 60
    var last: TrainCar?, rest: [Float] = [], still = 0, slowInBend: Float = 99, top: Float = 0, open = 0
    for t in 0..<60 * 90 {
      guard let c = s.cars(at: 7 + Double(t) * dt).first(where: { $0.train == 0 && $0.index == 0 }) else { continue }
      if let l = last {
        let step = simd_distance(c.position, l.position)
        // Exactly as far as its speed says, no jumps in speed, height or direction.
        #expect(abs(step - (c.speed + l.speed) / 2 * Float(dt)) < 0.004, "\(t): \(step) at \(c.speed)")
        #expect(abs(c.speed - l.speed) <= 1.3 * Float(dt) + 1e-3 && abs(wrapAngle(c.yaw - l.yaw)) < 0.006 && abs(c.pitch - l.pitch) < 0.004)
      }
      if c.speed == 0 { still += 1; if rest.last != s.front(of: c, at: 7 + Double(t) * dt) { rest.append(s.front(of: c, at: 7 + Double(t) * dt)) } }
      if c.doors > 0 { open += 1; #expect(c.speed == 0) }
      if c.position.x > 235, c.position.z > -45 { slowInBend = min(slowInBend, c.speed) }
      top = max(top, c.speed)
      last = c
    }
    #expect(rest == [120, 420] && abs(still - 960) < 6 && open > 600, "\(rest) \(still) \(open)")
    #expect(top > 13.9 && slowInBend < 8.3 && slowInBend > 5, "\(top), \(slowInBend) in the bend")
  }

  @Test func repeatsWithItsHeadwayAndKeepsNumbers() {
    let s = TrainSchedule([Self.bend])
    for t in stride(from: 3.0, to: 160, by: 7.7) {
      let a = s.cars(at: t), b = s.cars(at: t + 50)
      #expect(a.count == b.count && a.count >= 3)
      for (x, y) in zip(a, b) { #expect(x.train + 1 == y.train && x.index == y.index && simd_distance(x.position, y.position) < 1e-3) }
      #expect(Set(a.map(\.id)).count == a.count)
      // Cars of one train keep their distance.
      for (x, y) in zip(a, a.dropFirst()) where x.train == y.train { #expect(abs(simd_distance(x.position, y.position) - 20.05) < 0.6) }
    }
    // The part of a tick between two ticks lies between them.
    let a = s.cars(at: TrainSchedule.time(tick: 1000))[0], m = s.cars(at: TrainSchedule.time(tick: 1000, fraction: 0.5))[0], b = s.cars(at: TrainSchedule.time(tick: 1001))[0]
    #expect(simd_distance((a.position + b.position) / 2, m.position) < 1e-3)
    #expect(simd_distance(m.transform.transformVector(SIMD3(0, 0, -1)), direction(yaw: m.yaw, pitch: m.pitch)) < 1e-4)
  }

  /// What nextTrain says is compared with watching the trains go by.
  @Test func nextTrainIsRight() {
    let w = CampusWorld.testWorld(trains: true), s = w.trains
    var g = SeededRandom(seed: 3), checked = 0
    for _ in 0..<120 {
      let p = SIMD3(g.float(-100, 100), 0.05, g.float(-7, 7)), from = Double(g.float(0, 100))
      let n = s.nextTrain(at: p, time: from, margin: 0)
      #expect((n != nil) == s.isOnTrack(p, margin: 0) && s.isOnTrack(p, margin: 0) == (abs(abs(p.z) - 3) < (p.z > 0 ? 1.3 : 1.4)), "\(p)")
      guard let n else { continue }
      checked += 1
      // Watch until something covers the place.
      var t = from, came: Double?, gone: Double?
      while t < from + 130, gone == nil {
        let here = s.cars(at: t).contains { let l = $0.local(p); return $0.line == n.line && $0.train == n.train && abs(l.x) < $0.halfWidth && abs(l.z) < $0.halfLength + 0.4 }
        if here, came == nil { came = t - from }
        if !here, came != nil { gone = t - from }
        t += 0.02
      }
      #expect(abs((came ?? -9) - n.arrives) < 0.05 && abs((gone ?? -9) - n.leaves) < 0.05, "\(p) from \(from): \(n), seen \(came ?? -1) to \(gone ?? -1)")
    }
    #expect(checked > 20)
    #expect(s.nextTrain(at: SIMD3(0, 0, 60), time: 5) == nil && s.nextTrain(at: SIMD3(0, 8, 3), time: 5) == nil)
  }

  @Test func carsAreSolidWhereTheyAre() {
    let w = CampusWorld.testWorld(trains: true), c = w.collision
    var hits = 0, wrong = 0
    for t in stride(from: UInt32(0), to: 60 * 90, by: 37) {
      c.movers.pose(tick: t)
      for x in stride(from: Float(-140), through: 140, by: 7) {
        for z in [Float(3), -3] {
          let o = SIMD3(x, 2, z > 0 ? 9.5 : -9.5), there = c.movers.cars.contains { abs($0.position.z - z) < 0.1 && abs($0.position.x - x) < $0.halfLength }
          let near = c.movers.cars.contains { abs(abs($0.position.x - x) - $0.halfLength) < 0.1 }
          let h = c.raycast(from: o, direction: SIMD3(0, 0, z > 0 ? -1 : 1), maxDistance: 6.4)
          if there { hits += 1 }
          if !near, (h != nil) != there { wrong += 1 }
          if let h { #expect(h.surface == .metal && h.door == -1 && h.chunk == -1) }
        }
      }
    }
    #expect(hits > 200 && wrong == 0, "\(wrong) wrong, \(hits) hits")
    // Out of the way again as soon as somebody asks for the world without them.
    let k = c.movers.cars[0].position
    #expect(c.overlapsCapsule(feet: k, height: 1.8, radius: 0.3) && !c.overlapsCapsule(feet: k, height: 1.8, radius: 0.3, ignoringBelow: 0.2, mask: .all.subtracting(.movers)))
    let clock = ContinuousClock(), n = 2000
    let took = clock.measure { for t in 0..<n { c.movers.pose(tick: UInt32(20_000 + t)) } }
    print("TRAINS \(c.movers.cars.count) cars posed in \(took / n)")
  }

  @Test func doorsOpenTowardsThePlatform() {
    let w = CampusWorld.testWorld(trains: true)
    // The platform of the test world lies to the right of the eastbound track.
    let c = stride(from: 0.0, to: 60, by: 0.5).flatMap { w.trains.cars(at: $0) }.filter { $0.doors == 1 }
    #expect(!c.isEmpty && c.allSatisfy { $0.line == 0 && $0.doorSide == 1 && w.trains.mesh(of: $0) == "train_green_car" })
    #expect(TrainSchedule([Self.bend, .make(line: "orange", name: "Too short", path: [.zero, SIMD3(30, 0, 0)], cars: 4, mesh: "x", carLength: 20, speed: 10, headway: 40)]).lines.count == 1)
  }
}
