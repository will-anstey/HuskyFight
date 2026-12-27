import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

@Suite struct ElevatorTests {
  static let tall = ElevatorDef.make(name: "Tall", position: SIMD3(3, 1, -4), yaw: 0.7, width: 2.4, depth: 1.9, height: 2.6, doorWidth: 1.2,
                                     stops: [("G", 1, false), ("M", 2.2, true), ("2", 5, false), ("22", 61, false)])

  @Test func tripsAreSmoothAndExact() {
    for d in [Float(0.6), 1.2, 3.4, 3.6, 4.6, 8, 60] {
      let whole = ElevatorDef.duration(d), dt: Float = 1.0 / 60
      var last = (Float(0), speed: Float(0)), lastRate: Float = 0, t: Float = 0
      while t < whole + 0.1 {
        t += dt
        let now = ElevatorDef.travelled(d, t), rate = (now.speed - last.speed) / dt
        #expect(now.0 >= last.0 && now.speed <= ElevatorDef.speed + 1e-4 && abs(rate) < 2.75 && abs(rate - lastRate) < 0.25, "\(d) m at \(t) s")
        #expect(abs(now.0 - last.0 - (now.speed + last.speed) / 2 * dt) < 3e-4 + d * 2e-6)
        (last, lastRate) = (now, rate)
      }
      #expect(last.0 == d && last.speed == 0)
    }
    #expect(abs(ElevatorDef.duration(4.6) - 3.24) < 0.01)
  }

  /// Runs the decisions like the host does, without any world.
  struct Lift {
    var s: ElevatorState, t: UInt32 = 0, log: [(UInt32, ElevatorEvent)] = [], stops: [Int] = []
    var e = ElevatorTests.tall
    var now: ElevatorPose { e.pose(s, tick: t) }
    mutating func run(_ n: Int, blocked: Bool = false) {
      for _ in 0..<n {
        let old = now
        t += 1
        if let x = s.advance(to: t, e, blocked: blocked) { log.append((t, x)); if x == .arrived { stops.append(Int(s.to)) } }
        // Nothing ever jumps, and nothing moves with open doors.
        let p = now
        #expect(abs(p.y - old.y) < 2.51 / 60 && abs(p.doors - old.doors) < 0.03 && (p.y == old.y || (p.doors == 0 && old.doors == 0)), "\(t): \(old) then \(p)")
      }
    }
    mutating func call(_ k: Int, inside: Bool = false) { s.calls |= 1 << UInt32(k) | (inside ? ElevatorState.hurry : 0) }
  }

  @Test func comesWhenCalledAndWaits() {
    var l = Lift(s: ElevatorState(at: 0))
    l.run(300)
    #expect(l.log.isEmpty && l.now == ElevatorPose(y: 1, stop: 0, floor: 0))
    l.call(2)
    l.run(1)
    #expect(l.log.last?.1 == .departed)
    let trip = l.e.tripTicks(0, 2)
    l.run(trip)
    #expect(l.log.last! == (301 + UInt32(trip), .arrived) && l.now.y == 5 && l.s.calls == 0)
    l.run(12 + 60)
    #expect(l.log.last?.1 == .opening && l.now.doors == 1)
    l.run(239)
    #expect(l.now.doors == 1)
    l.run(61)
    #expect(l.now.doors == 0 && l.log.map(\.1) == [.departed, .arrived, .opening, .closing])
    l.run(1000)
    #expect(l.log.count == 4 && l.now.stop == 2)
    // Called where it stands, it only opens.
    l.call(2)
    l.run(61)
    #expect(l.log.last?.1 == .opening && l.now.doors == 1 && l.stops == [2])
  }

  @Test func servesEverybodyOnItsWay() {
    var l = Lift(s: ElevatorState(at: 1))
    l.call(3)
    l.run(1)
    // Two more while it is under way: down is done after up, in order.
    l.call(0)
    l.call(2)
    l.run(60 * 80)
    #expect(l.stops == [3, 2, 0], "\(l.stops)")
    // On in the same direction first.
    var k = Lift(s: ElevatorState(at: 0))
    k.call(1)
    k.run(200)
    k.call(0)
    k.call(3)
    k.run(60 * 80)
    #expect(k.stops == [1, 3, 0], "\(k.stops)")
    // Numbers that do not exist change nothing.
    var x = Lift(s: ElevatorState(at: 0))
    x.s.calls = 1 << 9
    x.run(10)
    #expect(x.log.isEmpty && x.s.calls == 0)
  }

  @Test func whoPicksAFloorDoesNotWait() {
    var l = Lift(s: ElevatorState(at: 0))
    l.call(0)
    l.run(90)
    l.call(2, inside: true)
    let from = l.t
    while l.log.last?.1 != .departed { l.run(1) }
    #expect(l.t - from < 75, "\(l.t - from) ticks")
    // Somebody waits upstairs, nobody has pressed anything inside: time to step in, but not four seconds.
    var k = Lift(s: ElevatorState(at: 0))
    k.call(0)
    k.run(5)
    k.call(2)
    while k.log.last?.1 != .departed { k.run(1) }
    #expect(k.t > 180 && k.t < 260, "\(k.t)")
  }

  @Test func doorsOpenAgainForWhoIsInTheWay() {
    var l = Lift(s: ElevatorState(at: 0))
    l.call(0)
    while l.log.last?.1 != .closing { l.run(1) }
    l.run(35)
    let half = l.now.doors
    #expect(half > 0.2 && half < 0.6)
    l.run(1, blocked: true)
    #expect(l.log.last?.1 == .opening && l.now.doors > half - 0.03)
    l.run(40)
    #expect(l.now.doors == 1)
    // For as long as it takes.
    l.run(2000, blocked: true)
    #expect(l.now.doors > 0.9)
    l.run(200)
    #expect(l.now.doors == 0)
  }

  /// Every ray through the shaft agrees with a slow comparison: doors are where they are drawn, and only one landing is open.
  @Test func collisionIsWhereItIsDrawn() {
    let w = CampusWorld.testWorld(), c = w.collision, e = w.elevators[0], m = c.movers!
    // Closed before any time has passed.
    for s in e.stops { #expect(c.raycast(from: SIMD3(e.position.x + 0.2, s.y + 1, e.position.z + (s.rear == true ? 3 : -3)), direction: SIMD3(0, 0, s.rear == true ? -1 : 1), maxDistance: 5).map { abs($0.distance - 2.055) < 0.002 } == true) }
    var s = ElevatorState(at: 0)
    s.calls = 0b110
    var t: UInt32 = 0, open = [0, 0, 0], checked = 0
    while t < 60 * 30 {
      t += 1
      _ = s.advance(to: t, e, blocked: false)
      m.elevatorStates = [s]
      m.pose(tick: t)
      let now = m.elevator(0)
      #expect(now == e.pose(s, tick: t))
      guard t % 7 == 0 else { continue }
      for (k, q) in e.stops.enumerated() {
        // Across the doorway at every tenth of its width.
        for x in stride(from: Float(-0.5), through: 0.5, by: 0.1) {
          let side: Float = q.rear == true ? 1 : -1, h = c.raycast(from: SIMD3(e.position.x + x, q.y + 1, e.position.z + side * 2), direction: SIMD3(0, 0, -side), maxDistance: 1.095 + 0.03)
          let closed = k != now.stop || abs(x) > 0.55 * now.doors
          if abs(abs(x) - 0.55 * now.doors) > 0.02 { #expect((h != nil) == closed, "stop \(k) at \(x), \(now)"); checked += 1 }
          if !closed { open[k] += 1 }
        }
      }
      // The floor of the cab, its roof and its walls.
      let p = SIMD3(e.position.x + 0.3, now.y + 1, e.position.z - 0.2)
      #expect(abs((c.raycast(from: p, direction: SIMD3(0, -1, 0), maxDistance: 2)?.distance ?? 9) - 1) < 1e-3 && abs((c.raycast(from: p, direction: worldUp, maxDistance: 2)?.distance ?? 9) - 1.4) < 1e-3)
      #expect(abs((c.raycast(from: p, direction: SIMD3(1, 0, 0), maxDistance: 2)?.distance ?? 9) - 0.65) < 1e-3 && abs((c.raycast(from: p, direction: SIMD3(-1, 0, 0), maxDistance: 2)?.distance ?? 9) - 1.25) < 1e-3)
      // Models: the inner edges of the leaves are where the collision has them.
      let d = e.cabDoorTransforms(y: now.y, open: now.doors), inner = d.0.transformPoint(SIMD3(0.55, 1, 0)), outer = d.1.transformPoint(SIMD3(0.55, 1, 0))
      #expect(abs(inner.x - (e.position.x - 0.55 * now.doors)) < 1e-4 && abs(outer.x - (e.position.x + 0.55 * now.doors)) < 1e-4 && abs(inner.z - (e.position.z - 0.875)) < 1e-4)
    }
    #expect(open[0] == 0 && open[1] > 100 && open[2] > 100 && checked > 1000, "\(open)")
    #expect(e.landingDoorTransforms(stop: 2, open: 0).0.translation.z > e.position.z + 0.9 && e.landingDoorTransforms(stop: 1, open: 0).0.translation.z < e.position.z - 0.9)
  }

  @Test func partsOfATickLieBetweenTicks() {
    var s = ElevatorState(at: 0)
    (s.to, s.start, s.opens, s.shut) = (2, 100, 700, 1000)
    let e = Self.tall
    for t in UInt32(95)..<1010 {
      let a = e.pose(s, tick: t), m = e.pose(s, tick: t, fraction: 0.5), b = e.pose(s, tick: t + 1)
      #expect(abs((a.y + b.y) / 2 - m.y) < 2e-3 && abs((a.doors + b.doors) / 2 - m.doors) < 2e-3)
    }
  }
}
