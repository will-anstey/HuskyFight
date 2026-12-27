import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

/// Checks against the built campus. Loading it takes seconds and the data changes often, so they run only when asked:
/// HF_CAMPUS=1 Tests/run.sh --filter CampusDataTests
@Suite(.enabled(if: ProcessInfo.processInfo.environment["HF_CAMPUS"] != nil), .serialized) struct CampusDataTests {
  static let campus = Result { try CampusWorld(root: AssetLocator.root) }

  @Test func trainsStopBesidePlatforms() throws {
    let w = try Self.campus.get(), s = w.trains, c = w.collision
    #expect(s.lines.count == w.manifest.trains?.count)
    for (k, l) in s.lines.enumerated() {
      var t = Double(l.offset), seen = Set<Int>()
      // Every stop of one train, in the middle of its halt.
      while t < Double(l.offset) + 400 {
        if let car = s.cars(at: t).first(where: { $0.line == k && $0.doors == 1 && $0.index == 0 }), seen.insert(Int(s.front(of: car, at: t))).inserted {
          let cars = s.cars(at: t).filter { $0.line == k && $0.train == car.train }
          let all = cars.map { car in
            [-1, 1].map { side in
              c.raycast(from: car.world(SIMD3(Float(side) * (car.halfWidth + 0.7), 2.3, 0)), direction: SIMD3(0, -1, 0), maxDistance: 4, mask: .all.subtracting(.movers)).map { String(format: "%.2f", $0.position.y - car.position.y) } ?? "-"
            }.joined(separator: "/")
          }
          for car in cars where ProcessInfo.processInfo.environment["HF_PROFILE"] != nil {
            let row = stride(from: Float(-9), through: 9, by: 0.5).map { x in c.raycast(from: car.world(SIMD3(x, 3.4, 0)), direction: SIMD3(0, -1, 0), maxDistance: 5, mask: .all.subtracting(.movers)).map { String(format: "%.1f", $0.position.y - car.position.y) } ?? "-" }
            print("PROFILE \(l.name) car \(car.index) at \(car.position) yaw \(car.yaw): \(row.joined(separator: " "))")
          }
          print("TRAINS \(l.name): stop at \(Int(s.front(of: car, at: t))) m, doors \(car.doorSide > 0 ? "right" : "left"), \(s.mesh(of: car)), ground left/right of the cars above the rails: \(all.joined(separator: " "))")
        }
        t += 0.5
      }
      #expect(seen.count == l.stops.count, "\(l.name) stops at \(seen)")
    }
    var most = 0
    for t in stride(from: 0.0, to: 1000, by: 1) { most = max(most, s.cars(at: t).count) }
    let n = 3000, clock = ContinuousClock(), took = clock.measure { for t in 0..<n { c.movers.pose(tick: UInt32(20_000 + t)) } }
    print("TRAINS at most \(most) cars at a time, posed in \(took / n)")
  }
}

extension CampusDataTests {
  /// What stands in the way of cabs and their doors.
  @Test func shaftsAreClear() throws {
    let w = try Self.campus.get(), c = w.collision
    for k in w.chunks.indices {
      for e in w.chunks[k].meta.elevators ?? [] {
        let f = forward(yaw: e.yaw), r = right(yaw: e.yaw)
        func at(_ x: Float, _ y: Float, _ z: Float) -> SIMD3<Float> { e.position + r * x - f * z + SIMD3(0, y, 0) }
        print("LIFT \(w.chunks[k].meta.id) \(e.name) \(e.position) yaw \(e.yaw) \(e.width)x\(e.depth)x\(e.height) door \(e.doorWidth) stops \(e.stops.map { "\($0.name)@\($0.y)\($0.rear == true ? "r" : "")" })")
        for s in e.stops {
          let y = s.y - e.position.y
          func free(_ x: Float, _ h: Float, _ dx: Float, _ dz: Float) -> String {
            c.raycast(from: at(x, y + h, 0), direction: r * dx - f * dz, maxDistance: 6, mask: .all).map { String(format: "%.3f%@", $0.distance, $0.door >= 0 ? "d" : "") } ?? "-"
          }
          print("LIFT   \(s.name): left \(free(0, 1.2, -1, 0)) right \(free(0, 1.2, 1, 0)) back \(free(0, 1.2, 0, 1)) front \(free(0, 1.2, 0, -1)) front beside the door \(free(0.8, 1.2, 0, -1)) \(free(-0.8, 1.2, 0, -1)) above the door \(free(0, 2.35, 0, -1)) down \(c.raycast(from: at(0, y + 1, 0), direction: SIMD3(0, -1, 0), maxDistance: 60, mask: .all)?.distance ?? -1) up \(c.raycast(from: at(0, y + 1, 0), direction: worldUp, maxDistance: 60, mask: .all)?.distance ?? -1)")
          let sill = stride(from: Float(0.6), through: 1.6, by: 0.05).map { d in c.raycast(from: at(0, y + 1, -d), direction: SIMD3(0, -1, 0), maxDistance: 60, mask: .all).map { String(format: "%.2f", 1 - $0.distance) } ?? "-" }
          print("LIFT      floor from 0.6 to 1.6 m in front of the middle: \(sill.joined(separator: " "))")
        }
      }
    }
  }
}

extension CampusDataTests {
  /// What the movers cost per tick when every lift is on its way.
  @Test func liftsAreCheap() throws {
    let w = try Self.campus.get(), m = w.collision.movers!, n = w.elevators.count
    var states = w.elevators.map { _ in ElevatorState() }, busy = 0
    let clock = ContinuousClock()
    var decide = Duration.zero, pose = Duration.zero
    for t in UInt32(1)...3000 {
      for i in 0..<n where t % 600 == UInt32(i % 600) { states[i].calls |= 1 << UInt32(Int(t / 600 + 1) % w.elevators[i].stops.count) }
      decide += clock.measure { for i in 0..<n { _ = states[i].advance(to: t, w.elevators[i], blocked: false) } }
      pose += clock.measure { m.elevatorStates = states; m.pose(tick: t) }
      busy += (0..<n).reduce(0) { $0 + (m.elevator($1).speed != 0 ? 1 : 0) }
    }
    print("LIFTS \(n) lifts, \(busy / 3000) of them moving on average: decisions \(decide / 3000), pose with trains \(pose / 3000) per tick")
    m.elevatorStates = w.elevators.map { _ in ElevatorState() }
  }
}

extension CampusDataTests {
  /// Whether a lamp is indoors follows from its section, and lamps out of doors are off by day. A wrong section leaves whole buildings dark.
  @Test func lampsBelongToTheirSections() throws {
    let folder = AssetLocator.asset("world/chunks"), files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).filter { $0.pathExtension == "hfa" }
    var lamps = 0, indoors = 0, lost: [String] = []
    for file in files {
      let f = try HFAFile(url: file), sections = try f.meta(ChunkMeta.self).sections
      guard let lights = try? f.array("light", as: LightDef.self) else { continue }
      for l in lights {
        lamps += 1
        guard sections.indices.contains(l.section) else { lost.append("\(file.lastPathComponent): section \(l.section) of \(sections.count)"); continue }
        let s = sections[l.section], p = SIMD3(l.positionKind.x, l.positionKind.y, l.positionKind.z)
        if s.role == .interior { indoors += 1 }
        if any(p .< s.bounds.min - 4) || any(p .> s.bounds.max + 4) { lost.append("\(file.lastPathComponent): lamp at \(p) is not in section \(l.section), \(s.bounds.min) to \(s.bounds.max)") }
      }
    }
    print("LAMPS \(lamps), \(indoors) of them indoors, \(lost.count) outside of their section")
    #expect(lost.isEmpty, "\(lost.prefix(10).joined(separator: "\n"))")
    #expect(indoors * 10 > lamps * 8)
  }
}

extension CampusDataTests {
  /// Shoots at the glass of every car, mirror, screen and bottle on the campus, from wherever there is room.
  @Test func glassOnPropsCanBeShot() throws {
    let clock = ContinuousClock()
    var world: CampusWorld?
    let took = try clock.measure { world = try CampusWorld(root: AssetLocator.root) }
    let w = world!, c = w.collision
    struct Key: Hashable { var a, b, c: Float }
    var names: [Key: String] = [:]
    for p in Set(w.chunks.flatMap(\.meta.prefabs)) {
      for (i, g) in try GlassPane.list(HFAFile(url: AssetLocator.asset("props/\(p).hfa"))).enumerated() { names[Key(a: (g.halfWidth * 1000).rounded(), b: (g.halfHeight * 1000).rounded(), c: (g.cover * 100).rounded())] = "\(p) \(i + 1)" }
    }
    var shot: [String: (all: Int, tried: Int, hit: Int)] = [:], alone = 0, on = 0
    for (i, g) in c.panes.enumerated() {
      guard g.isOnSomething else { alone += 1; continue }
      on += 1
      let name = names[Key(a: (g.halfWidth * 1000).rounded(), b: (g.halfHeight * 1000).rounded(), c: (g.cover * 100).rounded())] ?? "?"
      var room = false, hit = false
      for side in g.cover < 0 ? [Float(1), -1] : [1] {
        for (x, y) in [(Float(0), Float(0)), (0.5, 0), (-0.5, 0), (0, 0.6), (0.35, 0.5), (-0.35, 0.5)] where !hit {
          let n = g.normal * side, d = simd_normalize(-n + g.u * x - worldUp * y), from = g.center - d * (abs(g.cover) + 0.8)
          // The shooter has to stand in the open, with nothing in between but the thing that carries the glass.
          guard !c.overlapsSphere(center: from, radius: 0.05), let h = c.raycast(from: from, direction: d, maxDistance: 3, mask: .rounds) else { continue }
          if h.pane != i, h.distance < 0.7 { continue }
          room = true
          hit = h.pane == i || c.fitting(under: h, along: d)?.pane == i
        }
      }
      shot[name, default: (0, 0, 0)].all += 1
      if room { shot[name]!.tried += 1 }
      if hit { shot[name]!.hit += 1 }
    }
    let tried = shot.values.reduce(0) { $0 + $1.tried }, hit = shot.values.reduce(0) { $0 + $1.hit }
    print("GLASS \(c.panes.count) panes, \(alone) by themselves and \(on) on something, campus loaded in \(took); \(tried) can be aimed at, \(hit) of them break")
    for (k, v) in shot.sorted(by: { $0.key < $1.key }) where v.hit < v.tried || v.tried < v.all { print("GLASS   \(k): \(v.all) in all, \(v.tried) with room in front, \(v.hit) hit") }
    #expect(on > 50_000 && Double(hit) > Double(tried) * 0.97)
  }

  /// Shoots at every window of the trains that are on their way at some moments, from beside the track, and at the mirrors in the lifts.
  @Test func glassOnTrainsAndInLiftsCanBeShot() throws {
    let w = try CampusWorld(root: AssetLocator.root), c = w.collision, m = c.movers!
    // The network sends 20 bits.
    #expect(c.paneCount < 1 << 20 && c.paneCount > c.panes.count + 100_000)
    var glass: [String: [GlassPane]] = [:], shot: [String: (cars: Int, all: Int, hit: Int)] = [:]
    for t in stride(from: UInt32(60 * 20), to: 60 * 260, by: 60 * 12) {
      m.pose(tick: t)
      for car in m.cars {
        let mesh = w.trains.mesh(of: car), first = Int(m.firstPane(of: car)), along = forward(yaw: car.yaw)
        if glass[mesh] == nil { glass[mesh] = try GlassPane.list(HFAFile(url: AssetLocator.asset("props/\(mesh).hfa"))) }
        shot[mesh, default: (0, 0, 0)].cars += 1
        for (k, own) in glass[mesh]!.enumerated() where own.halfWidth > 0 {
          let g = try #require(c.pane(first + k)), n = g.normal
          // Nobody gets between two cars, or inside.
          guard abs(simd_dot(n, along)) < 0.5, own.cover > 0 else { continue }
          let d = simd_normalize(-n + along * 0.3)
          guard let h = c.raycast(from: g.center - d * 1.5, direction: d, maxDistance: 3, mask: .rounds), h.chunk == -1, h.door == -1 else { continue }
          shot[mesh]!.all += 1
          if c.fitting(under: h, along: d)?.pane == first + k { shot[mesh]!.hit += 1 }
        }
      }
    }
    for (k, v) in shot.sorted(by: { $0.key < $1.key }) { print("GLASS \(k): \(v.cars) cars, \(v.all) panes shot at, \(v.hit) hit") }
    #expect(shot.count == 4 && shot.values.allSatisfy { $0.all > 100 && Double($0.hit) > Double($0.all) * 0.97 })
    var mirrors = 0
    for (i, e) in w.elevators.enumerated() {
      let eye = SIMD3(e.position.x, m.elevator(i).y + 1.5, e.position.z), d = -forward(yaw: e.yaw)
      if let h = c.raycast(from: eye, direction: d, maxDistance: 3, mask: .rounds), c.fitting(under: h, along: d)?.pane == Int(m.firstPane(ofLift: i)) { mirrors += 1 }
    }
    print("GLASS \(mirrors) mirrors in \(w.elevators.count) lifts, \(w.elevators.count { $0.hasRearDoors }) of them with doors at the back")
    #expect(mirrors == w.elevators.count)
  }
}
