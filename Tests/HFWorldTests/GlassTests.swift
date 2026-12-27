import Foundation
import HFCore
import Testing
import simd
@testable import HFWorld

@Suite struct GlassTests {
  typealias Places = CampusWorld.TestPlaces

  @Test func aBrokenPaneStopsNothing() throws {
    let w = CampusWorld.testWorld(), c = w.collision, k = Places.glassHouse
    let from = k + SIMD3(0.3, 1.2, 6), d = SIMD3<Float>(0, 0, -1)
    let h = try #require(c.raycast(from: from, direction: d, maxDistance: 9))
    #expect(h.surface == .glass && h.pane >= 0 && abs(h.distance - 4) < 0.01 && w.chunks[h.chunk].panes.contains(h.pane))
    #expect(c.lineOfSight(from: from, to: k + SIMD3(0.3, 1.2, 0)) && !c.lineOfSight(from: from, to: k + SIMD3(0.3, 1.2, 0), mask: .all))
    let step = SIMD3<Float>(0, 0, -5), feet = k + SIMD3(0.3, 0, 5)
    #expect(c.sweepCapsule(feet: feet + SIMD3(0, 0.05, 0), height: 1.7, radius: 0.3, by: step)?.pane == h.pane)
    #expect(c.sphereCast(from: from, direction: d, radius: 0.1, maxDistance: 9)?.pane == h.pane)

    #expect(c.breakPane(h.pane, towards: d) && !c.breakPane(h.pane) && c.isPaneBroken(h.pane) && c.brokenPanes == [UInt32(h.pane)])
    let g = try #require(c.takeShattered().first)
    #expect(g.pane == UInt32(h.pane) && simd_dot(g.normal, d) > 0.99 && abs(g.size - 2.59) < 0.02 && c.takeShattered().isEmpty)
    // The next thing on the way is the pane on the other side.
    let n = try #require(c.raycast(from: from, direction: d, maxDistance: 9))
    #expect(n.pane != h.pane && abs(n.distance - 8) < 0.01)
    #expect(c.lineOfSight(from: from, to: k + SIMD3(0.3, 1.2, 0), mask: .all) && c.sweepCapsule(feet: feet + SIMD3(0, 0.05, 0), height: 1.7, radius: 0.3, by: step) == nil)
    // Its neighbour is still there.
    #expect(c.raycast(from: from + SIMD3(2.2, 0, 0), direction: d, maxDistance: 5)?.surface == .glass)
    // As good as new.
    c.setBrokenPanes([])
    #expect(c.raycast(from: from, direction: d, maxDistance: 9)?.pane == h.pane && !c.isPaneBroken(h.pane) && c.brokenPanes.isEmpty)
    #expect(!c.breakPane(-1) && !c.breakPane(c.panes.count))
  }

  @Test func panesAreNumberedChunkByChunk() {
    let w = CampusWorld.testWorld(), c = w.collision
    #expect(w.chunks.map(\.panes.count).reduce(0, +) == c.panes.count && w.chunks[0].panes == 0..<9 && c.panes.count > 60)
    for (i, k) in w.chunks.enumerated() where i > 0 { #expect(k.panes.lowerBound == w.chunks[i - 1].panes.upperBound) }
    // Every pane is found by a ray at its own middle.
    for (i, g) in c.panes.enumerated() {
      let h = c.raycast(from: g.center + g.normal * 0.2 + g.u * 0.1, direction: -g.normal, maxDistance: 1, mask: .glass)
      #expect(h?.pane == i)
      #expect(c.panes(near: g.center + g.normal * 0.1, radius: 0.3).contains(i))
    }
  }

  /// Windows of a car, whose cabin is a plain box for everything but the eye. The windscreen leans back behind the front edge of that box.
  @Test func glassOnSomethingSolid() throws {
    var b = CollisionBuilder()
    b.addBox(center: SIMD3(0, 1.17, 0.45), half: SIMD3(0.64, 0.24, 0.95), surface: .metal)
    let lean = simd_normalize(SIMD3<Float>(0, 0.89, -0.46))
    b.addPane(GlassPane(center: SIMD3(0, 1.17, -0.46), u: SIMD3(-1, 0, 0), v: simd_cross(lean, SIMD3(-1, 0, 0)), halfWidth: 0.55, halfHeight: 0.42, cover: 0.24))
    b.addPane(GlassPane(center: SIMD3(0.72, 1.17, 0.5), u: SIMD3(0, 0, -1), v: worldUp, halfWidth: 0.6, halfHeight: 0.18, cover: 0.01))
    // The same car again, mirrored and half as large.
    let small = [0, 1].map { b.panes[$0].placed(SIMD3(-0.5, 0, 0), SIMD3(0, 0.5, 0), SIMD3(0, 0, 0.5), SIMD3(5, 0, 0)) }
    let c = b.build(), ahead = SIMD3<Float>(0, 0, 1), from = SIMD3<Float>(0.1, 1.35, -5)
    #expect(simd_dot(b.panes[0].normal, lean) > 0.999 && b.panes[1].normal.x > 0.999)
    #expect(simd_dot(small[0].normal, lean) > 0.999 && small[1].normal.x < -0.999 && abs(small[1].center.x - 4.64) < 1e-4 && abs(small[1].halfWidth - 0.3) < 1e-4 && abs(small[0].cover - 0.12) < 1e-4)

    // Nobody walks into it, looks at it or lands on it.
    #expect(c.raycast(from: from, direction: ahead)?.surface == .metal && c.raycast(from: SIMD3(0.7, 3, 0.5), direction: SIMD3(0, -1, 0)) == nil)
    #expect(c.sphereCast(from: SIMD3(3, 1.17, 0.5), direction: SIMD3(-1, 0, 0), radius: 0.1, maxDistance: 5)?.pane == -1)
    #expect(!c.overlapsSphere(center: SIMD3(0.75, 1.17, 0.5), radius: 0.05) && c.lineOfSight(from: SIMD3(0.7, 3, 0.5), to: SIMD3(0.7, 0, 0.5), mask: .all))
    // A round meets the side window first, and the front edge of the box before the windscreen.
    let side = try #require(c.raycast(from: SIMD3(3, 1.17, 0.5), direction: SIMD3(-1, 0, 0), mask: .rounds))
    #expect(side.pane == 1 && side.surface == .glass && abs(side.distance - 2.28) < 0.01)
    let edge = try #require(c.raycast(from: from, direction: ahead, mask: .rounds)), g = try #require(c.fitting(under: edge, along: ahead))
    #expect(edge.pane == -1 && g.pane == 0 && g.surface == .glass && g.distance > edge.distance + 0.1 && abs(simd_dot(g.position - c.panes[0].center, lean)) < 0.01)
    let ball = try #require(c.sphereCast(from: from, direction: ahead, radius: 0.13, maxDistance: 9, mask: .rounds))
    #expect(ball.pane == 0 || c.fitting(under: ball, along: ahead, radius: 0.13)?.pane == 0)
    // Not from behind, and not where something else is in front.
    let back = try #require(c.raycast(from: SIMD3(0, 1.2, 5), direction: -ahead, mask: .rounds))
    #expect(back.pane == -1 && c.fitting(under: back, along: -ahead) == nil)
    var wall = edge
    wall.position.z -= 0.35
    #expect(c.fitting(under: wall, along: ahead) == nil)
    #expect(c.isExposed(0, to: SIMD3(0, 1, -2)) && !c.isExposed(0, to: SIMD3(0, 1, 3)) && c.isExposed(1, to: SIMD3(2, 1, 0)) && !c.isExposed(1, to: SIMD3(-2, 1, 0)))
    #expect(c.panes(near: SIMD3(1, 1.2, 0.5), radius: 0.5) == [1])

    #expect(c.breakPane(1, towards: SIMD3(-1, 0, 0)) && c.takeShattered().first.map { $0.normal.x > 0.999 } == true)
    #expect(c.raycast(from: SIMD3(3, 1.17, 0.5), direction: SIMD3(-1, 0, 0), mask: .rounds)?.surface == .metal)
    c.setBrokenPanes([])
    #expect(c.raycast(from: SIMD3(3, 1.17, 0.5), direction: SIMD3(-1, 0, 0), mask: .rounds)?.pane == 1 && c.raycast(from: SIMD3(3, 1.17, 0.5), direction: SIMD3(-1, 0, 0))?.pane == -1)
  }

  /// As many panes as the campus has. Breaking all and putting them back must not be noticed.
  @Test func sixtyThousandPanes() {
    var b = CollisionBuilder()
    for i in 0..<60_000 { b.addPane(GlassPane(center: SIMD3(Float(i % 300) * 3, 1.5 + Float(i / 90_00) * 3, Float(i / 300 % 30) * 9), u: SIMD3(1, 0, 0), v: SIMD3(0, 1, 0), halfWidth: 1.2, halfHeight: 1.4)) }
    let c = b.build(), clock = ContinuousClock()
    let broke = clock.measure { for i in 0..<60_000 where i % 7 != 0 { c.breakPane(i) } }
    var wrong = 0
    for i in stride(from: 0, to: 60_000, by: 11) {
      let h = c.raycast(from: c.panes[i].center + SIMD3(0.1, 0, 1), direction: SIMD3(0, 0, -1), maxDistance: 2)
      if (h != nil) != (i % 7 == 0) || (h != nil && h!.pane != i) { wrong += 1 }
    }
    #expect(wrong == 0 && c.takeShattered().count == c.brokenPanes.count)
    let whole = clock.measure { c.setBrokenPanes([]) }
    #expect((0..<60_000).allSatisfy { !c.isPaneBroken($0) } && c.raycast(from: c.panes[8].center + SIMD3(0, 0, 1), direction: SIMD3(0, 0, -1), maxDistance: 2)?.pane == 8)
    print("GLASS broke 51,428 panes in \(broke), put them back in \(whole)")
    #expect(whole < .milliseconds(20))
  }

  @Test func doorsOfGlassAndDoorsWithGlass() throws {
    let w = CampusWorld.testWorld(), c = w.collision
    let glass = try #require(w.doors.first { $0.prefab == "door_glass_double" }), f = forward(yaw: glass.yaw)
    let feet = glass.position - f * 1.2 + SIMD3(0, 0.05, 0)
    #expect(c.sweepCapsule(feet: feet + right(yaw: glass.yaw) * 0.45, height: 1.7, radius: 0.3, by: f * 2)?.door == glass.id)
    #expect(c.breakDoor(glass.id, towards: f) && !c.breakDoor(glass.id) && c.brokenDoors == [glass.id])
    #expect(c.sweepCapsule(feet: feet, height: 1.7, radius: 0.3, by: f * 2) == nil && !c.doorTouches(index: glass.id, angle: 0, feet: glass.position, height: 1.8, radius: 0.3))
    #expect(c.takeShattered().first?.pane == CollisionWorld.noPane)
    c.setDoorBroken(glass.id, false)
    #expect(c.sweepCapsule(feet: feet, height: 1.7, radius: 0.3, by: f * 2) != nil && c.brokenDoors.isEmpty)

    // A narrow pane in a wooden door, on the side of the handle.
    for kind in [DoorDef.Kind.single, .double] {
      var b = CollisionBuilder()
      b.doors = [.make(id: 0, kind: kind, position: SIMD3(1, 0, 2), yaw: 0.6, width: kind == .single ? 0.95 : 1.9, height: 2.1, prefab: "door_wood_glass", exterior: false)]
      let c = b.build(), d = c.doors[0], f = forward(yaw: d.yaw), r = right(yaw: d.yaw)
      func ray(_ x: Float, _ y: Float) -> RayHit? { c.raycast(from: d.position + r * x + SIMD3(0, y, 0) - f, direction: f, maxDistance: 2) }
      for side in kind == .single ? [Float(1)] : [1, -1] {
        let hinge = kind == .single ? Float(-0.475) : -0.95 * side, pane = hinge + 0.65 * side, wood = hinge + 0.25 * side
        c.setDoorBroken(0, false)
        #expect(ray(pane, 1.4)?.surface == .glass && ray(wood, 1.4)?.surface == .wood && ray(pane, 0.4)?.surface == .wood)
        #expect(c.breakGlass(ray(pane, 1.4)!, towards: f) && !c.breakGlass(ray(wood, 1.4)!, towards: f))
        #expect(ray(pane, 1.4) == nil && ray(wood, 1.4)?.surface == .wood && c.sweepCapsule(feet: d.position - f, height: 1.8, radius: 0.3, by: f * 2)?.door == 0)
      }
    }
    #expect(!c.breakDoor(w.doors.first { $0.prefab == "door_wood" }!.id))
  }

  /// Cars and cabs are plain boxes for every query. Their glass is found all the same, it moves with them, and every train has its own.
  @Test func glassMovesWithTrains() throws {
    let w = CampusWorld.testWorld(trains: true, glass: CampusWorld.testGlass), c = w.collision, m = c.movers!
    #expect(c.paneCount == c.panes.count + 256 * (2 * 4 + 4 * 4) + w.elevators.count)
    var cars: Set<UInt32> = [], numbers: Set<UInt32> = [], checked = 0
    for t in stride(from: UInt32(0), to: 60 * 200, by: 97) {
      m.pose(tick: t)
      for car in m.cars {
        let first = Int(m.firstPane(of: car))
        cars.insert(car.id)
        numbers.insert(m.firstPane(of: car))
        #expect(first >= c.panes.count && first + 4 <= c.paneCount)
        for (k, x) in [Float(-1), 1].enumerated() {
          for (j, z) in [Float(-3), 3].enumerated() {
            let n = first + k * 2 + j, at = car.world(SIMD3(x * 1.42, 1.8, z)), from = car.world(SIMD3(x * 3.2, 2.1, z + 0.7)), d = simd_normalize(at - from)
            #expect(simd_distance(try #require(c.pane(n)).center, at) < 0.01)
            guard abs(from.x) < 150, let h = c.raycast(from: from, direction: d, maxDistance: 4, mask: .rounds) else { continue }
            #expect(h.surface == .metal && h.pane == -1)
            let g = try #require(c.fitting(under: h, along: d))
            #expect(g.surface == .glass && g.pane == n && simd_distance(g.position, at) < 0.01 && simd_dot(g.normal, d) < -0.7)
            // Not through the wall beside it, and not from inside.
            let beside = car.world(SIMD3(x * 3.2, 0.7, z)), across = simd_normalize(SIMD3(at.x - from.x, 0, at.z - from.z))
            if let b = c.raycast(from: beside, direction: across, maxDistance: 4, mask: .rounds) { #expect(c.fitting(under: b, along: across) == nil) }
            #expect(c.fitting(under: h, along: -d) == nil)
            checked += 1
          }
        }
      }
    }
    #expect(checked > 500 && numbers.count == cars.count, "\(checked) windows, \(cars.count) cars with \(numbers.count) numbers")

    // One of them breaks, and stays broken for as long as its train is there.
    var tick: UInt32 = 0, found: TrainCar?
    while found == nil { tick += 60; m.pose(tick: tick); found = m.cars.first { $0.line == 1 && $0.speed > 10 && $0.position.x > 20 && $0.position.x < 100 } }
    let car = found!, first = Int(m.firstPane(of: car)), old = try #require(c.pane(first)).center
    #expect(c.breakPane(first, towards: SIMD3(0, 0, 1)) && !c.breakPane(first) && c.isPaneBroken(first) && c.brokenPanes == [UInt32(first)])
    let report = c.takeShattered()
    #expect(report.count == 1 && report[0].pane == UInt32(first) && report[0].position == old && report[0].size > 1.4)
    let near = car.world(SIMD3(-2.4, 1.5, 0)), all = c.panes(near: near, radius: 3.5)
    #expect(all.contains(first + 1) && !all.contains(first) && c.isExposed(first + 1, to: near) && !c.isExposed(first + 3, to: near))
    m.pose(tick: tick + 30)
    #expect(abs(simd_distance(try #require(c.pane(first)).center, old) - car.speed / 2) < 0.2)
    m.pose(tick: tick + 60 * 45)
    #expect(c.pane(first) == nil && !c.breakPane(first + 1) && c.isPaneBroken(first) && !m.cars.isEmpty)
    for k in m.cars { for i in 0..<4 { #expect(!c.isPaneBroken(Int(m.firstPane(of: k)) + i)) } }
    c.setBrokenPanes([])
    #expect(!c.isPaneBroken(first))
    #expect(c.pane(c.paneCount) == nil && c.pane(-1) == nil && !c.breakPane(c.paneCount))
  }

  @Test func mirrorsOfLiftsBreak() throws {
    let w = CampusWorld.testWorld(glass: CampusWorld.testGlass), c = w.collision, m = c.movers!, e = w.elevators[0]
    let eye = SIMD3(e.position.x, m.elevator(0).y + 1.5, e.position.z), d = -forward(yaw: e.yaw)
    let h = try #require(c.raycast(from: eye, direction: d, maxDistance: 3, mask: .rounds)), g = try #require(c.fitting(under: h, along: d))
    #expect(g.pane == Int(m.firstPane(ofLift: 0)) && g.pane == c.panes.count && c.breakGlass(g, towards: d) && c.fitting(under: h, along: d) == nil)
    #expect(simd_dot(c.takeShattered()[0].normal, d) < -0.99)
    let side = try #require(c.raycast(from: eye, direction: right(yaw: e.yaw), maxDistance: 3, mask: .rounds))
    #expect(c.fitting(under: side, along: right(yaw: e.yaw)) == nil)
  }
}
