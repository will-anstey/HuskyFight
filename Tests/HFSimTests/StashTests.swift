import Foundation
import HFCore
import Testing
import simd
@testable import HFSim
@testable import HFWorld

/// One room of the built campus. HF_CAMPUS=1 Tests/run.sh --filter StashTests
@Suite(.enabled(if: ProcessInfo.processInfo.environment["HF_CAMPUS"] != nil)) struct StashTests {
  @Test func onlyTheRightBedOfOneRoom() throws {
    let w = try CampusWorld(root: AssetLocator.root), spots = w.lootSpots.filter { $0.kind == .bed }
    #expect(spots.count == 1)
    let spot = try #require(spots.first), chunk = w.chunks[spot.chunk].meta
    let room = try #require(chunk.rooms?.first { $0.contains(spot.position + SIMD3(0, 0.5, 0)) })
    #expect(chunk.id == "stetson_east" && room.name == "Room 249" && room.floor == 2)
    let middle = (room.bounds.min + room.bounds.max) / 2
    let door = try #require(w.chunks[spot.chunk].doors.map { w.doors[$0] }.filter { abs($0.position.y - spot.position.y) < 0.1 }
      .min { simd_distance($0.position, SIMD3(middle.x, $0.position.y, middle.z)) < simd_distance($1.position, SIMD3(middle.x, $1.position.y, middle.z)) })
    // The door is close to the wall on the right. The other bed is 2 m to the left of it.
    #expect(simd_dot(spot.position - door.position, right(yaw: door.yaw)) > 0.2 && simd_dot(spot.position - door.position, forward(yaw: door.yaw)) > 1)

    for seed in 1...6 {
      // Every match has it.
      var c = MatchConfig()
      c.seed = UInt64(seed)
      let s = Simulation(world: w, nav: nil, config: c)
      s.start()
      #expect(s.state.containers.filter { $0.kind == ContainerState.bed }.count == 1)

      let a = Arena([door.position + forward(yaw: door.yaw)], world: w, seed: UInt64(seed))
      let box = ContainerState(id: 500, kind: ContainerState.bed, position: spot.position, yaw: spot.yaw)
      a.sim.debugEdit { $0.containers = [box]; $0.nextID = 501 }
      // From the door it is too far away, and the other bed is only a bed.
      a.look(0, at: spot.position + SIMD3(0, 0.45, 0))
      a.step(1)
      #expect(a.sim.interaction(for: a.ids[0]) != .container(id: 500, kind: ContainerState.bed))
      let stand = spot.position + forward(yaw: spot.yaw) * 1.1
      a.edit(0) { $0.position = stand }
      a.look(0, at: stand + forward(yaw: spot.yaw) * 1.3 + SIMD3(0, 0.45, 0))
      a.step(1)
      #expect(a.sim.interaction(for: a.ids[0]) != .container(id: 500, kind: ContainerState.bed))
      a.look(0, at: spot.position + SIMD3(0, 0.45, 0))
      a.step(1)
      #expect(a.sim.interaction(for: a.ids[0]) == .container(id: 500, kind: ContainerState.bed))
      a.tap(0, .interact)
      a.step(150)
      let left = a.sim.state.items
      #expect(left.count >= 40, "\(left.count)")
      for i in left {
        #expect(i.velocity == .zero && room.contains(i.position + SIMD3(0, 0.3, 0)), "\(i.stack.kind) at \(i.position)")
      }
    }
  }
}
