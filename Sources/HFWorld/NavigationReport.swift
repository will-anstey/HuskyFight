import Foundation
import HFCore
import simd

/// What cannot be reached on foot, building by building. For those who make buildings and interiors.
public struct NavReport: Codable, Sendable {
  public struct Place: Codable, Sendable {
    /// room, loot, door or floor.
    public var kind: String
    public var name: String
    public var level: Int?
    public var position: [Float]
    /// Why, as far as that can be told.
    public var reason: String
  }
  public struct Building: Codable, Sendable {
    public var id: String
    public var name: String
    public var rooms = 0, reachedRooms = 0, loot = 0, reachedLoot = 0, doors = 0, usableDoors = 0
    public var places: [Place] = []
  }
  public var fingerprint = ""
  public var buildings: [Building] = []
  /// Two doors in the same opening. Only one of them can be opened, so nobody gets through.
  public var doubled: [Place] = []

  public var text: String {
    var s = ""
    var rooms = 0, reached = 0, loot = 0, reachedLoot = 0
    for b in buildings {
      rooms += b.rooms; reached += b.reachedRooms; loot += b.loot; reachedLoot += b.reachedLoot
      s += "\(b.id): \(b.reachedRooms) of \(b.rooms) rooms, \(b.reachedLoot) of \(b.loot) loot spots, \(b.usableDoors) of \(b.doors) doors\n"
      for p in b.places {
        let at = p.position.map { String(format: "%.1f", $0) }.joined(separator: " ")
        s += "    \(p.kind) \(p.name)\(p.level.map { ", floor \($0)" } ?? ""), at \(at): \(p.reason)\n"
      }
    }
    for p in doubled { s += "twice in one opening: \(p.kind) \(p.name), at \(p.position.map { String(format: "%.1f", $0) }.joined(separator: " ")): \(p.reason)\n" }
    return s + "together: \(reached) of \(rooms) rooms, \(reachedLoot) of \(loot) loot spots can be reached on foot, \(doubled.count) doors stand in the opening of another\n"
  }
}

extension NavWorld {
  /// Somebody can walk there from most of the campus and back.
  private func isMain(_ q: NavPolygon) -> Bool { q.part == mesh.meta.main }

  /// All polygons that touch an upright box.
  func polygons(in b: AABB) -> [Int] {
    let g = mesh.meta.grid
    var found: Set<Int> = []
    for r in g.row(b.min.z)...g.row(b.max.z) {
      for c in g.column(b.min.x)...g.column(b.max.x) {
        let k = r * g.width + c
        for i in mesh.cellStart[k]..<mesh.cellStart[k + 1] {
          let index = Int(mesh.cellItems[Int(i)]), q = mesh.polygons[index]
          let p = mesh.closest(q, SIMD3(min(max(q.cx, b.min.x), b.max.x), q.cy, min(max(q.cz, b.min.z), b.max.z)))
          if p.x >= b.min.x - 0.01, p.x <= b.max.x + 0.01, p.z >= b.min.z - 0.01, p.z <= b.max.z + 0.01, p.y >= b.min.y, p.y <= b.max.y { found.insert(index) }
        }
      }
    }
    return found.sorted()
  }

  public func report(buildings only: Set<String>? = nil) -> NavReport {
    var r = NavReport()
    r.fingerprint = mesh.meta.fingerprint
    for c in world.chunks where only?.contains(c.meta.id) ?? true {
      let rooms = c.meta.rooms ?? []
      if rooms.isEmpty, c.lootSpots.isEmpty, c.doors.isEmpty { continue }
      var b = NavReport.Building(id: c.meta.id, name: c.meta.name)
      b.rooms = rooms.count
      b.loot = c.lootSpots.count
      b.doors = c.doors.count
      for m in rooms {
        let inner = AABB(min: m.bounds.min + SIMD3(0.35, -0.3, 0.35), max: m.bounds.max - SIMD3(0.35, 0.5, 0.35))
        let all = polygons(in: AABB(min: simd_min(inner.min, inner.max), max: simd_max(inner.min, inner.max)))
        if all.contains(where: { isMain(mesh.polygons[$0]) }) { b.reachedRooms += 1; continue }
        let center = (m.bounds.min + m.bounds.max) / 2, p = [center.x, m.bounds.min.y, center.z]
        let reason: String
        if all.isEmpty { reason = "no floor to stand on" } else {
          let area = all.reduce(Float(0)) { $0 + mesh.polygons[$1].area }
          let near = nearest(SIMD3(center.x, m.bounds.min.y, center.z), reach: 12)
          reason = String(format: "has %.0f m2 of floor, but no way in", area) + (near.map { String(format: "; the nearest place that can be reached is %.1f %.1f %.1f", $0.x, $0.y, $0.z) } ?? "")
        }
        b.places.append(.init(kind: "room", name: m.name.isEmpty ? m.type : m.name, level: m.floor, position: p, reason: reason))
      }
      for i in c.lootSpots {
        let s = world.lootSpots[i], main = mesh.meta.main
        if mesh.locate(s.position, reach: 1.4, above: 1.0, below: 1.4, where: { $0.part == main }) != nil { b.reachedLoot += 1; continue }
        let any = mesh.locate(s.position, reach: 1.4, above: 1.0, below: 1.4) != nil
        b.places.append(.init(kind: "loot", name: "\(s.kind)", level: nil, position: [s.position.x, s.position.y, s.position.z], reason: any ? "in a closed off place" : "no floor within reach"))
      }
      // Openings that somebody can walk through.
      for i in c.doors {
        let d = world.doors[i], f = forward(yaw: d.yaw)
        func side(_ s: Float) -> NavPolygon? { mesh.locate(d.position + f * s, reach: 0.5, above: 0.6, below: 0.8, where: { $0.door != Int32(i) }).map { mesh.polygons[$0.polygon] } }
        let inside = mesh.locate(d.position, reach: 0.3, above: 0.6, below: 0.8, where: { $0.door == Int32(i) })
        if let q = inside.map({ mesh.polygons[$0.polygon] }), isMain(q), let a = side(0.9), let c = side(-0.9), isMain(a), isMain(c) { b.usableDoors += 1; continue }
        let reason = inside == nil ? "nobody fits through the opening" : side(0.9) == nil ? "no floor behind it" : side(-0.9) == nil ? "no ground in front of it" : "leads to a closed off place"
        b.places.append(.init(kind: "door", name: "\(d.kind)", level: nil, position: [d.position.x, d.position.y, d.position.z], reason: reason))
      }
      r.buildings.append(b)
    }
    for (i, k) in world.doubledDoors {
      let d = world.doors[i], names = [i, k].map { n in world.chunks.first { $0.doors.contains(n) }?.meta.id ?? "?" }
      guard only == nil || names.contains(where: { only!.contains($0) }) else { continue }
      r.doubled.append(.init(kind: "door", name: "\(names[0]) \(i) \(d.kind)", level: nil, position: [d.position.x, d.position.y, d.position.z], reason: "the same as \(names[1]) \(k) \(world.doors[k].kind)"))
    }
    return r
  }
}

extension CampusWorld {
  /// Doors that stand in the opening of another one, parallel to it: the later one first, then the one that was there before.
  public var doubledDoors: [(Int, Int)] {
    var found: [(Int, Int)] = []
    for (i, d) in doors.enumerated() {
      let r = right(yaw: d.yaw), f = forward(yaw: d.yaw)
      var other = -1
      doorGrid.visit(near: d.position, radius: 1.2) { k in
        let e = doors[k], v = e.position - d.position
        if k < i, other < 0, abs(v.y) < 1, abs(simd_dot(v, f)) < 0.3, abs(simd_dot(v, r)) < (d.width + e.width) * 0.25, abs(simd_dot(f, forward(yaw: e.yaw))) > 0.9 { other = k }
      }
      if other >= 0 { found.append((i, other)) }
    }
    return found
  }
}

extension NavWorld {
  /// Places under the open sky that nobody gets away from, neither on foot nor over an edge. Whoever lands there with the glider is caught.
  public var traps: [(position: SIMD3<Float>, area: Float)] {
    var found: [UInt32: (sum: SIMD3<Float>, area: Float, open: Float)] = [:]
    for q in mesh.polygons where q.flags & NavPolygon.toMain == 0 {
      var t = found[q.walk] ?? (.zero, 0, 0)
      t.sum += q.center * q.area
      t.area += q.area
      if q.flags & NavPolygon.open != 0 { t.open += q.area }
      found[q.walk] = t
    }
    return found.values.filter { $0.open > 2 }.map { ($0.sum / $0.area, $0.area) }.sorted { ($0.area, $0.position.x) > ($1.area, $1.position.x) }
  }
}

extension NavWorld {
  /// Borders of the ground with neither a wall nor anything to land on behind them: whoever goes on there falls out of the world.
  /// Only where somebody can get to, on foot or with the glider.
  public var holes: [(position: SIMD3<Float>, length: Float)] {
    let collision = world.collision, up = SIMD3<Float>(0, 1, 0), lift = up * (mesh.meta.settings.step + 0.03)
    var found: [(position: SIMD3<Float>, length: Float)] = []
    for q in mesh.polygons where q.door < 0 && q.flags & (NavPolygon.fromMain | NavPolygon.open) != 0 {
      let first = Int(q.firstVertex), n = Int(q.vertexCount), links = mesh.links[Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount)]
      for i in 0..<n {
        let a = mesh.vertices[first + i].simd, d = mesh.vertices[first + (i + 1) % n].simd - a, l = simd_length(SIMD2(d.x, d.z))
        guard l > 0.3 else { continue }
        var out = SIMD3(d.z, 0, -d.x) / l
        if simd_dot(out, q.center - a) > 0 { out = -out }
        let pieces = max(1, Int((l / 0.8).rounded()))
        for s in 0..<pieces {
          let t = (Float(s) + 0.5) / Float(pieces)
          if links.contains(where: { !$0.isJump && $0.edge == i && $0.t0 <= t && $0.t1 >= t }) { continue }
          let p = a + d * t, feet = p - out * 0.1 + lift, beyond = feet + out * 0.8
          guard collision.sweepCapsule(feet: feet, height: 1.32, radius: 0.3, by: out * 0.8, mask: .withoutDoors) == nil,
                collision.sweepCapsule(feet: beyond, height: 1.32, radius: 0.3, by: up * -150, mask: .withoutDoors) == nil else { continue }
          let length = l / Float(pieces)
          if let k = found.firstIndex(where: { abs($0.position.y - p.y) < 1.5 && simd_distance($0.position, p) < 4 + $0.length / 2 }) {
            found[k].position = (found[k].position * found[k].length + p * length) / (found[k].length + length)
            found[k].length += length
          } else { found.append((p, length)) }
        }
      }
    }
    return found.sorted { $0.length > $1.length }
  }
}

// MARK: For drawings

extension NavWorld {
  public struct Piece: Sendable {
    public var corners: [SIMD3<Float>]
    public var center: SIMD3<Float>
    public var connected, indoor, open, crouch, water: Bool
    public var door: Int32
  }
  public var pieceCount: Int { mesh.polygons.count }
  public func piece(_ i: Int) -> Piece {
    let q = mesh.polygons[i], f = Int(q.firstVertex)
    return Piece(corners: (f..<f + Int(q.vertexCount)).map { mesh.vertices[$0].simd }, center: q.center, connected: isMain(q), indoor: q.flags & NavPolygon.indoor != 0,
                 open: q.flags & NavPolygon.open != 0, crouch: q.flags & NavPolygon.crouch != 0, water: q.flags & NavPolygon.water != 0, door: q.door)
  }
  public func pieces(in b: AABB) -> [Int] { polygons(in: b) }

  /// All ways that need more than walking.
  public var leaps: [(from: SIMD3<Float>, to: SIMD3<Float>, move: NavMove)] {
    mesh.links.filter(\.isJump).map { let j = mesh.jumps[$0.jump]; return (j.from.simd, j.to.simd, $0.move) }
  }
}

extension NavWorld {
  /// What the mesh consists of, for tuning the baker.
  public func breakdown() -> String {
    var groups: [String: (count: Int, links: Int, corners: Int, area: Float)] = [:]
    var size: [UInt32: Float] = [:]
    for q in mesh.polygons { size[q.walk, default: 0] += q.area }
    for q in mesh.polygons {
      let main = q.part == mesh.meta.main, both = q.flags & (NavPolygon.toMain | NavPolygon.fromMain), a = size[q.walk]!
      let name = (main ? "main" : both == 0 ? "cut off" : both == NavPolygon.toMain ? "only out" : "only in") + (q.flags & NavPolygon.indoor != 0 ? ", indoors" : ", outdoors")
        + (q.flags & NavPolygon.crouch != 0 ? ", crouch" : "") + (a < 1 ? ", island < 1 m2" : a < 3 ? ", island < 3 m2" : a < 10 ? ", island < 10 m2" : a < 100 ? ", island < 100 m2" : "")
      var g = groups[name] ?? (0, 0, 0, 0)
      g.count += 1; g.links += Int(q.linkCount); g.corners += Int(q.vertexCount); g.area += q.area
      groups[name] = g
    }
    return groups.sorted { $0.value.count > $1.value.count }.map { "\($0.key): \($0.value.count) polygons, \($0.value.links) links, \($0.value.corners) corners, \(Int($0.value.area)) m2" }.joined(separator: "\n")
  }
}
