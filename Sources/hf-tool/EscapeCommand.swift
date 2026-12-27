import Foundation
import HFCore
import HFSim
import HFWorld
import os
import simd

/// Tries to get away from places that the maps call traps, with the movement players have: from there it walks, runs, crouches and jumps
/// in all directions, goes on from wherever that leads, and stops as soon as it stands on ground that is connected with the campus.
extension NavCommands {
  private struct Flight {
    var free = false
    /// Different places it got to before it gave up or got away.
    var places = 0
    var highest: Float = 0
    /// What stands around the places it got to: doors to open, glass to break.
    var door = false
    var start = SIMD3<Float>()
  }

  static func escape(_ o: Options, _ name: String) throws {
    let (world, nav) = try load(name, o)
    var places = nav.traps.map { (at: $0.position, name: "open sky") }
    if o.has("places") {
      // Lines such as those of check-world: name (x, y, z) anything else
      places = try String(contentsOfFile: o.string("places", ""), encoding: .utf8).split(separator: "\n").compactMap { line in
        guard let a = line.firstIndex(of: "("), let b = line.firstIndex(of: ")") else { return nil }
        let v = line[line.index(after: a)..<b].split(separator: ",").compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
        return v.count == 3 ? (SIMD3(v[0], v[1], v[2]), line[..<a].trimmingCharacters(in: .whitespaces)) : nil
      }
    }
    let list = places, limit = o.int("limit", 2000), results = OSAllocatedUnfairLock(initialState: [Int: Flight]())
    DispatchQueue.concurrentPerform(iterations: list.count) { i in
      let f = flee(list[i].at, world, nav, limit: limit)
      results.withLock { $0[i] = f }
    }
    let r = results.withLock { $0 }
    print("\(r.values.count { $0.free }) of \(list.count) places can be left by walking and jumping, \(r.values.count { !$0.free && $0.door }) more through a door")
    for i in list.indices {
      guard let f = r[i], !f.free, !f.door || o.has("all") else { continue }
      print(String(format: "  %@ (%.1f, %.1f, %.1f): caught, got to %d places, at most %.1f m up%@", list[i].name, f.start.x, f.start.y, f.start.z, f.places, f.highest, f.door ? ", there is a door" : ""))
    }
  }

  private static func flee(_ from: SIMD3<Float>, _ world: CampusWorld, _ nav: NavWorld, limit: Int) -> Flight {
    var f = Flight(), seen = Set<SIMD3<Int32>>(), open: [SIMD3<Float>] = []
    func add(_ p: SIMD3<Float>) {
      let c = p / SIMD3(0.35, 0.3, 0.35), k = SIMD3<Int32>(Int32(c.x.rounded()), Int32(c.y.rounded()), Int32(c.z.rounded()))
      if seen.insert(k).inserted { open.append(p) }
    }
    var p = PlayerState(id: PlayerID(rawValue: 0), name: "", skin: "husky", isBot: false)
    p.mode = .airborne
    p.position = from + SIMD3(0, 0.05, 0)
    let first = run(p, yaw: 0, ticks: 40, world) { _, _ in [] }.last ?? from
    f.start = first
    add(first)
    var next = 0
    while next < open.count, next < limit {
      let q = open[next]
      next += 1
      f.places = next
      f.highest = max(f.highest, q.y - first.y)
      if nav.place(at: q, reach: 0.35)?.leads == true { f.free = true; return f }
      world.doorGrid.visit(near: q, radius: 1.6) { if abs(world.doors[$0].position.y - q.y) < 0.6 { f.door = true } }
      for a in 0..<16 {
        let yaw = Float(a) * .pi / 8
        for way in 0..<4 {
          p = PlayerState(id: PlayerID(rawValue: 0), name: "", skin: "husky", isBot: false)
          p.mode = .grounded
          p.position = q
          for s in run(p, yaw: yaw, ticks: 100, world, { t, _ in
            switch way {
            case 0: [.sprint]
            case 1: t % 24 < 3 ? [.sprint, .jump] : [.sprint]
            case 2: [.crouch]
            default: t % 40 == 12 ? [.jump] : []
            }
          }) { add(s) }
        }
      }
    }
    return f
  }

  /// The places where the player stands on the way.
  private static func run(_ from: PlayerState, yaw: Float, ticks: Int, _ world: CampusWorld, _ buttons: (Int, PlayerState) -> Buttons) -> [SIMD3<Float>] {
    var p = from, input = PlayerInput(), all: [SIMD3<Float>] = []
    input.yaw = yaw
    for t in 0..<ticks {
      input.tick = UInt32(t)
      input.move = ticks > 50 ? SIMD2(0, 1) : .zero
      input.buttons = buttons(t, p)
      PlayerMotor.step(&p, input: input, world: world.collision)
      if p.mode == .grounded, p.motor.mantle <= 0 { all.append(p.position) }
      if p.position.y < from.position.y - 60 { break }
    }
    return all
  }
}
