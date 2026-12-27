import Foundation
import HFCore
import simd

/// Settings of a bake. `version` grows whenever the algorithm or the format changes, so that old files are noticed.
public struct NavSettings: Codable, Sendable, Equatable {
  public static let version = 5
  /// Grows when only the jumps are looked for in another way. The tiles of older bakes stay useful then.
  static let jumps: UInt64 = 1

  /// Side of a sample column in metres, and columns along one side of a tile.
  public var cell: Float = 0.16
  public var cellsPerTile = 200
  /// Slightly more than the body has, so that paths keep off the walls.
  public var radius: Float = 0.34
  public var height: Float = 1.8
  public var crouchHeight: Float = 1.25
  public var step: Float = 0.45
  /// How far a simplified outline may stray, in cells.
  public var tolerance: Float = 1.0
  public init() {}

  public var tileSize: Float { cell * Float(cellsPerTile) }
}

/// Things that the collision does not show: shafts in which a lift moves, and tracks on which trains run.
struct NavFeatures: Sendable {
  struct Shaft: Sendable {
    var center, across: SIMD2<Float>
    var half: SIMD2<Float>
    var y0, y1: Float
    @inline(__always) func contains(_ x: Float, _ z: Float) -> Bool {
      let v = SIMD2(x, z) - center
      return abs(simd_dot(v, across)) <= half.x && abs(simd_dot(v, SIMD2(-across.y, across.x))) <= half.y
    }
  }
  struct Track: Sendable {
    /// Nobody should stand this close to the middle of a track, sideways.
    static let reach: Float = 1.9
    var a, b: SIMD3<Float>
    @inline(__always) func contains(_ x: Float, _ y: Float, _ z: Float) -> Bool {
      let d = SIMD2(b.x - a.x, b.z - a.z), v = SIMD2(x - a.x, z - a.z), t = saturate(simd_dot(v, d) / max(simd_length_squared(d), 1e-6))
      return simd_length_squared(v - d * t) < Self.reach * Self.reach && abs(y - lerp(a.y, b.y, t)) < 1.6
    }
  }
  var shafts: [Shaft] = []
  var tracks: [Track] = []

  init() {}
  init(world: CampusWorld) {
    for c in world.chunks {
      for e in c.meta.elevators ?? [] {
        guard let low = e.stops.map(\.y).min(), let high = e.stops.map(\.y).max() else { continue }
        let r = right(yaw: e.yaw)
        shafts.append(Shaft(center: SIMD2(e.position.x, e.position.z), across: SIMD2(r.x, r.z), half: SIMD2(e.width / 2 + 0.12, e.depth / 2 + 0.2), y0: low - 3, y1: high + e.height))
      }
    }
    for t in world.manifest.trains ?? [] { for i in 1..<max(t.path.count, 1) { tracks.append(Track(a: t.path[i - 1], b: t.path[i])) } }
  }

  /// What lies in a rectangle on the plan.
  func near(_ x0: Float, _ z0: Float, _ x1: Float, _ z1: Float) -> NavFeatures {
    var n = NavFeatures()
    n.shafts = shafts.filter { let r = $0.half.x + $0.half.y; return $0.center.x > x0 - r && $0.center.x < x1 + r && $0.center.y > z0 - r && $0.center.y < z1 + r }
    let r = Track.reach
    n.tracks = tracks.filter { max($0.a.x, $0.b.x) > x0 - r && min($0.a.x, $0.b.x) < x1 + r && max($0.a.z, $0.b.z) > z0 - r && min($0.a.z, $0.b.z) < z1 + r }
    return n
  }
}

/// One solid thing on a vertical line. Boxes reach from `bottom` to `top`, triangles have no thickness.
struct NavSurface {
  var top: Float
  var bottom: Float
  /// Height of the unit normal, so 1 is level ground.
  var up: Float
  var tag: UInt8
}

extension CollisionWorld {
  /// Everything solid on the vertical line through x and z, in no particular order. Doors are left out.
  func navSurfaces(x: Float, z: Float, into out: UnsafeMutablePointer<NavSurface>, capacity: Int, stack: UnsafeMutablePointer<UInt32>) -> Int {
    let px = SIMD4<Float>(repeating: x), pz = SIMD4<Float>(repeating: z)
    let nodes = nodes, triangles = triangles, boxes = boxes
    var sp = 1, count = 0
    stack[0] = 0
    while sp > 0 {
      sp &-= 1
      let ref = stack[sp], index = Int(ref & ChildKind.indexMask)
      switch ref >> 30 {
      case ChildKind.inner:
        let n = nodes + index
        var hits = laneBits((n.pointee.minX .<= px) .& (n.pointee.maxX .>= px) .& (n.pointee.minZ .<= pz) .& (n.pointee.maxZ .>= pz))
        while hits != 0 {
          let i = hits.trailingZeroBitCount
          hits &= hits &- 1
          stack[sp] = n.pointee.child[i]
          sp &+= 1
        }
      case ChildKind.triangles:
        let p = triangles + index
        let ux = p.pointee.ux, uy = p.pointee.uy, uz = p.pointee.uz, vx = p.pointee.vx, vy = p.pointee.vy, vz = p.pointee.vz
        let wx = px - p.pointee.ax, wz = pz - p.pointee.az
        let det = ux * vz - uz * vx
        let safe = det.replacing(with: SIMD4(repeating: 1), where: simd_abs(det) .< SIMD4(repeating: 1e-9))
        let a = (wx * vz - wz * vx) / safe, b = (ux * wz - uz * wx) / safe
        let e = SIMD4<Float>(repeating: -1e-4)
        let inside = (a .>= e) .& (b .>= e) .& (a + b .<= SIMD4(repeating: 1.0001)) .& (simd_abs(det) .>= SIMD4(repeating: 1e-9))
          .& ((p.pointee.bits & SIMD4(repeating: SurfaceMask.all.rawValue)) .!= SIMD4<UInt32>(repeating: 0))
        var hits = laneBits(inside)
        guard hits != 0 else { continue }
        let y = p.pointee.ay + a * uy + b * vy
        let nx = uy * vz - uz * vy, nz = ux * vy - uy * vx
        let up = simd_abs(det) / (nx * nx + det * det + nz * nz).squareRoot()
        while hits != 0 {
          let i = hits.trailingZeroBitCount
          hits &= hits &- 1
          guard count < capacity else { return count }
          out[count] = NavSurface(top: y[i], bottom: y[i], up: up[i], tag: UInt8(p.pointee.bits[i].trailingZeroBitCount))
          count &+= 1
        }
      case ChildKind.boxes:
        let p = boxes + index
        let c = p.pointee.cs, s = p.pointee.sn, rx = px - p.pointee.cx, rz = pz - p.pointee.cz
        let inside = (simd_abs(rx * c + rz * s) .<= p.pointee.hx) .& (simd_abs(rz * c - rx * s) .<= p.pointee.hz) .& (p.pointee.bits .!= SIMD4<UInt32>(repeating: 0))
        var hits = laneBits(inside)
        while hits != 0 {
          let i = hits.trailingZeroBitCount
          hits &= hits &- 1
          guard count < capacity else { return count }
          let y = p.pointee.cy[i], h = p.pointee.hy[i]
          out[count] = NavSurface(top: y + h, bottom: y - h, up: 1, tag: UInt8(p.pointee.bits[i].trailingZeroBitCount))
          count &+= 1
        }
      default: break
      }
    }
    return count
  }
}

/// The places in one tile where somebody can stand, as a layered grid of columns with a rim of one column around it.
///
/// A place counts when the body fits there without touching anything above step height. That test uses the same shapes as
/// movement, and because its radius is larger than a column, nothing thin can hide between two neighbouring places.
struct NavSamples {
  static let crouchFlag: UInt8 = 1, waterFlag: UInt8 = 2, trackFlag: UInt8 = 4

  /// Columns along one side, including the rim.
  let side: Int
  /// Places of column c are first[c]..<first[c + 1], from low to high.
  var first: [Int32] = []
  var y: [Float] = []
  var flags: [UInt8] = []
  /// Index of the door whose opening this is, or -1.
  var door: [Int32] = []
  /// Neighbours below, right, above and left on the plan (z - 1, x + 1, z + 1, x - 1), or -1.
  var links: [SIMD4<Int32>] = []

  static let steps: [(dx: Int, dz: Int)] = [(0, -1), (1, 0), (0, 1), (-1, 0)]

  init(world: CollisionWorld, settings s: NavSettings, tile: SIMD2<Int32>, doors: [Int], features all: NavFeatures, bounds: AABB) {
    side = s.cellsPerTile + 2
    let mask = SurfaceMask.withoutDoors, limit = 64
    let surfaces = UnsafeMutablePointer<NavSurface>.allocate(capacity: limit), stack = UnsafeMutablePointer<UInt32>.allocate(capacity: 256)
    defer { surfaces.deallocate(); stack.deallocate() }
    first.reserveCapacity(side * side + 1)
    let expected = side * side * 3 / 2
    y.reserveCapacity(expected)
    flags.reserveCapacity(expected)
    door.reserveCapacity(expected)
    var column = [(Float, UInt8)]()
    column.reserveCapacity(limit)

    let baseX = Int(tile.x) * s.cellsPerTile - 1, baseZ = Int(tile.y) * s.cellsPerTile - 1
    let near = all.near(Float(baseX) * s.cell, Float(baseZ) * s.cell, Float(baseX + side) * s.cell, Float(baseZ + side) * s.cell)
    for j in 0..<side {
      let z = Float((Double(baseZ + j) + 0.5) * Double(s.cell))
      for i in 0..<side {
        first.append(Int32(y.count))
        let x = Float((Double(baseX + i) + 0.5) * Double(s.cell))
        guard x > bounds.min.x, x < bounds.max.x, z > bounds.min.z, z < bounds.max.z else { continue }
        let n = world.navSurfaces(x: x, z: z, into: surfaces, capacity: limit, stack: stack)
        guard n > 0 else { continue }
        // From high to low.
        for a in 1..<max(n, 1) {
          let v = surfaces[a]
          var b = a
          while b > 0, surfaces[b - 1].top < v.top { surfaces[b] = surfaces[b - 1]; b -= 1 }
          surfaces[b] = v
        }
        column.removeAll(keepingCapacity: true)
        let shaft = near.shafts.first { $0.contains(x, z) }
        var last = Float.infinity
        for k in 0..<n where surfaces[k].up >= Self.walkable {
          let h = surfaces[k].top
          if last - h < 0.02 { continue }
          if let shaft, h > shaft.y0, h < shaft.y1 { continue }
          var ceiling = Float.infinity, covered = false
          for m in 0..<n where surfaces[m].top > h + 0.02 {
            // Something within reach of a step is where the feet would really be.
            if surfaces[m].bottom <= h + s.step + 0.002 { covered = true; break }
            ceiling = min(ceiling, surfaces[m].bottom)
          }
          if covered { continue }
          last = h
          let room = ceiling - h
          if room < s.crouchHeight { continue }
          var flag: UInt8 = 0
          let feet = SIMD3(x, h, z)
          if room < s.height || world.overlapsCapsule(feet: feet, height: s.height, radius: s.radius, ignoringBelow: s.step, mask: mask) {
            if world.overlapsCapsule(feet: feet, height: s.crouchHeight, radius: s.radius, ignoringBelow: s.step, mask: mask) { continue }
            flag = Self.crouchFlag
          }
          if surfaces[k].tag == SurfaceTag.water.rawValue { flag |= Self.waterFlag }
          if near.tracks.contains(where: { $0.contains(x, h, z) }) { flag |= Self.trackFlag }
          column.append((h, flag))
        }
        for c in column.reversed() { y.append(c.0); flags.append(c.1); door.append(-1) }
      }
    }
    first.append(Int32(y.count))
    connect(reach: s.step + 0.05)
    for d in doors { mark(world.doors[d], index: d, settings: s, baseX: baseX, baseZ: baseZ) }
  }

  private static let walkable = CollisionWorld.walkableCosine

  private mutating func connect(reach: Float) {
    links = [SIMD4<Int32>](repeating: SIMD4(repeating: -1), count: y.count)
    for j in 0..<side {
      for i in 0..<side {
        let c = j * side + i
        for a in Int(first[c])..<Int(first[c + 1]) {
          // Right and above; the other two follow by symmetry.
          for (s, next) in [(1, i + 1 < side ? c + 1 : -1), (2, j + 1 < side ? c + side : -1)] where next >= 0 {
            for b in Int(first[next])..<Int(first[next + 1]) where abs(y[a] - y[b]) <= reach {
              links[a][s] = Int32(b)
              links[b][(s + 2) & 3] = Int32(a)
            }
          }
        }
      }
    }
  }

  /// Marks the places inside a door's opening.
  private mutating func mark(_ d: DoorDef, index: Int, settings s: NavSettings, baseX: Int, baseZ: Int) {
    let r = right(yaw: d.yaw), f = forward(yaw: d.yaw), half = d.width / 2, deep: Float = 0.3
    let reach = half + deep
    let i0 = max(0, Int(((d.position.x - reach) / s.cell).rounded(.down)) - baseX), i1 = min(side - 1, Int(((d.position.x + reach) / s.cell).rounded(.up)) - baseX)
    let j0 = max(0, Int(((d.position.z - reach) / s.cell).rounded(.down)) - baseZ), j1 = min(side - 1, Int(((d.position.z + reach) / s.cell).rounded(.up)) - baseZ)
    guard i0 <= i1, j0 <= j1 else { return }
    for j in j0...j1 {
      for i in i0...i1 {
        let v = SIMD2((Float(baseX + i) + 0.5) * s.cell - d.position.x, (Float(baseZ + j) + 0.5) * s.cell - d.position.z)
        guard abs(v.x * r.x + v.y * r.z) <= half, abs(v.x * f.x + v.y * f.z) <= deep else { continue }
        let c = j * side + i
        for a in Int(first[c])..<Int(first[c + 1]) where abs(y[a] - d.position.y) < 0.6 { door[a] = Int32(index) }
      }
    }
  }
}
