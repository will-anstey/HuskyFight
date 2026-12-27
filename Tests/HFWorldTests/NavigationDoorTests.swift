@testable import HFWorld
import Foundation
import HFCore
import Testing
import simd

/// Buildings are rebuilt all the time, and then doors get other numbers. The map has to find them again by their places.
struct NavigationDoorTests {
  @Test func doorsAreFoundAgainAfterRenumbering() throws {
    let world = CampusWorld.testWorld()
    var report = NavBaker.Report()
    let mesh = NavBaker.bake(world, report: &report)
    let right = mesh.polygons.map(\.door)
    #expect(right.contains { $0 >= 0 })
    for i in mesh.polygons.indices where mesh.polygons[i].door >= 0 { mesh.polygons[i].door = (mesh.polygons[i].door + 5) % Int32(world.doors.count) }
    mesh.matchDoors(world)
    #expect(mesh.polygons.map(\.door) == right)
  }

  @Test func routesThroughDoorsNameTheDoorThatIsThere() throws {
    let world = CampusWorld.testWorld()
    let nav = try NavWorld(world: world, file: URL(fileURLWithPath: "/nowhere"))
    var g = SeededRandom(seed: 3), doors = 0
    for _ in 0..<60 {
      guard let a = nav.randomPoint(near: .zero, radius: 60, using: &g), let b = nav.randomPoint(near: .zero, radius: 60, using: &g), let r = nav.route(from: a, to: b) else { continue }
      for s in r.steps where s.move == .door {
        doors += 1
        #expect(simd_distance(world.doors[Int(s.door)].position, s.position) < 1.2)
      }
    }
    #expect(doors > 10)
  }
}
