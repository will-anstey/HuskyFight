import Foundation
import HFCore
import simd

/// Which surfaces a query can hit.
public struct SurfaceMask: OptionSet, Sendable, Hashable {
  public let rawValue: UInt32
  public init(rawValue: UInt32) { self.rawValue = rawValue }
  public init(_ t: SurfaceTag) { rawValue = 1 << UInt32(t.rawValue) }

  /// Everything solid, doors included.
  public static let all = SurfaceMask(rawValue: ~(1 << 29))
  /// Door leaves are only tested when this is set, and then by their surface like everything else.
  public static let doors = SurfaceMask(rawValue: 1 << 31)
  public static let withoutDoors = all.subtracting(.doors)
  /// Lifts, their landing doors, and trains, with the same rule.
  public static let movers = SurfaceMask(rawValue: 1 << 30)
  public static let glass = SurfaceMask(.glass)
  /// What blocks a look: everything but glass.
  public static let sight = all.subtracting(.glass)
  /// Glass on something solid: the windows of a car, mirrors, screens. It is in nobody's way, so only what breaks glass asks for it.
  public static let fittings = SurfaceMask(rawValue: 1 << 29)
  /// What a round or a fist meets.
  public static let rounds = all.union(.fittings)

  /// The surface that a single bit stands for.
  static func surface(_ bit: UInt32) -> SurfaceTag { bit == fittings.rawValue ? .glass : SurfaceTag(rawValue: UInt8(bit.trailingZeroBitCount)) ?? .concrete }
}

/// Four upright boxes. Local x is (cs, 0, sn) and local z is (-sn, 0, cs) in the world.
struct BoxPacket {
  var cx, cy, cz, hx, hy, hz, cs, sn: SIMD4<Float>
  /// 1 << surface, or 0 in an unused lane.
  var bits: SIMD4<UInt32>
  var owner: SIMD4<UInt32>

  static let empty = BoxPacket(
    cx: SIMD4(repeating: 1e30), cy: SIMD4(repeating: 1e30), cz: SIMD4(repeating: 1e30), hx: .zero, hy: .zero, hz: .zero,
    cs: .one, sn: .zero, bits: .zero, owner: .zero)

  mutating func set(_ i: Int, _ b: CollisionBuilder.Box) {
    (cx[i], cy[i], cz[i]) = (b.center.x, b.center.y, b.center.z)
    (hx[i], hy[i], hz[i]) = (b.half.x, b.half.y, b.half.z)
    (cs[i], sn[i]) = (b.cs, b.sn)
    bits[i] = 1 << UInt32(b.tag)
    owner[i] = b.owner
  }
}

/// Four triangles as a corner and two edges.
struct TrianglePacket {
  var ax, ay, az, ux, uy, uz, vx, vy, vz: SIMD4<Float>
  var bits: SIMD4<UInt32>
  var owner: SIMD4<UInt32>

  static let empty = TrianglePacket(
    ax: SIMD4(repeating: 1e30), ay: SIMD4(repeating: 1e30), az: SIMD4(repeating: 1e30), ux: .zero, uy: .zero, uz: .zero,
    vx: .zero, vy: .zero, vz: .zero, bits: .zero, owner: .zero)

  mutating func set(_ i: Int, _ t: CollisionBuilder.Triangle) {
    let u = t.b - t.a, v = t.c - t.a
    (ax[i], ay[i], az[i]) = (t.a.x, t.a.y, t.a.z)
    (ux[i], uy[i], uz[i]) = (u.x, u.y, u.z)
    (vx[i], vy[i], vz[i]) = (v.x, v.y, v.z)
    bits[i] = 1 << UInt32(t.tag)
    owner[i] = t.owner
  }

  @inline(__always) func corner(_ i: Int) -> SIMD3<Float> { SIMD3(ax[i], ay[i], az[i]) }
  @inline(__always) func edgeU(_ i: Int) -> SIMD3<Float> { SIMD3(ux[i], uy[i], uz[i]) }
  @inline(__always) func edgeV(_ i: Int) -> SIMD3<Float> { SIMD3(vx[i], vy[i], vz[i]) }
}

/// A child reference has its kind in the top two bits and an index below them.
enum ChildKind {
  static let inner: UInt32 = 0, triangles: UInt32 = 1, boxes: UInt32 = 2, door: UInt32 = 3
  static let indexMask: UInt32 = 0x3FFF_FFFF
}

/// Four-wide node, 128 bytes. Unused lanes sit at 1e30, which no query reaches.
struct BVHNode {
  var minX, minY, minZ, maxX, maxY, maxZ: SIMD4<Float>
  var child: SIMD4<UInt32>
  var unused: SIMD4<UInt32>

  static let empty = BVHNode(
    minX: SIMD4(repeating: 1e30), minY: SIMD4(repeating: 1e30), minZ: SIMD4(repeating: 1e30), maxX: SIMD4(repeating: 1e30),
    maxY: SIMD4(repeating: 1e30), maxZ: SIMD4(repeating: 1e30), child: .zero, unused: .zero)

  mutating func set(_ i: Int, lo: SIMD3<Float>, hi: SIMD3<Float>, child c: UInt32) {
    (minX[i], minY[i], minZ[i]) = (lo.x, lo.y, lo.z)
    (maxX[i], maxY[i], maxZ[i]) = (hi.x, hi.y, hi.z)
    child[i] = c
  }
}

/// Collects static geometry and doors, then builds a CollisionWorld from them.
public struct CollisionBuilder: Sendable {
  struct Box: Sendable { var center, half: SIMD3<Float>; var cs, sn: Float; var tag: UInt8; var owner: UInt32 }
  /// pane is the number of a GlassPane plus 1, or 0.
  struct Triangle: Sendable { var a, b, c: SIMD3<Float>; var tag: UInt8; var owner: UInt32; var pane: UInt32 = 0 }

  var boxes: [Box] = []
  var triangles: [Triangle] = []
  public var doors: [DoorDef] = []
  public internal(set) var panes: [GlassPane] = []
  /// Space that each packet of moving boxes can reach.
  var movers: [AABB] = []
  /// Stored with everything added from now on, so that tools can name the chunk of a hit.
  public var owner: UInt32 = 0
  public init() {}

  public var boxCount: Int { boxes.count }
  public var triangleCount: Int { triangles.count }

  public mutating func addBox(center: SIMD3<Float>, half: SIMD3<Float>, yaw: Float = 0, surface: SurfaceTag) {
    guard center.isFinite, half.isFinite, yaw.isFinite else { return }
    boxes.append(Box(center: center, half: simd_max(half, SIMD3(repeating: 0.001)), cs: cos(yaw), sn: sin(yaw), tag: surface.rawValue, owner: owner))
  }

  /// A box that is not upright (a ramp, a pitched roof) is stored as triangles.
  public mutating func addBox(center: SIMD3<Float>, half: SIMD3<Float>, rotation q: simd_quatf, surface: SurfaceTag) {
    let m = simd_float3x3(q)
    addBox(center: center, x: m.columns.0 * half.x, y: m.columns.1 * half.y, z: m.columns.2 * half.z, surface: surface)
  }

  /// A box given by the vectors from its centre to three of its faces.
  public mutating func addBox(center: SIMD3<Float>, x: SIMD3<Float>, y: SIMD3<Float>, z: SIMD3<Float>, surface: SurfaceTag) {
    let sides = [x, y, z], half = sides.map { max(simd_length($0), 1e-4) }
    guard center.isFinite, sides.allSatisfy(\.isFinite) else { return }
    // One of the sides points straight up: an upright box, whichever side that is.
    if let up = [1, 0, 2].first(where: { abs(sides[$0].y) > 0.99995 * half[$0] }) {
      let (a, b) = up == 0 ? (1, 2) : up == 1 ? (0, 2) : (0, 1)
      let along = half[a] >= half[b] ? sides[a] : SIMD3(sides[b].z, 0, -sides[b].x)
      addBox(center: center, half: SIMD3(half[a], half[up], half[b]), yaw: atan2(along.z, along.x), surface: surface)
      return
    }
    func corner(_ i: Int) -> SIMD3<Float> { center + (i & 1 == 0 ? -x : x) + (i & 2 == 0 ? -y : y) + (i & 4 == 0 ? -z : z) }
    for f in [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)] {
      addQuad(corner(f.0), corner(f.1), corner(f.2), corner(f.3), surface: surface)
    }
  }

  public mutating func addTriangle(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, surface: SurfaceTag, pane: Int? = nil) {
    guard a.isFinite, b.isFinite, c.isFinite, simd_length_squared(simd_cross(b - a, c - a)) > 1e-12 else { return }
    let bit = pane.map { panes[$0].mask.rawValue }
    triangles.append(Triangle(a: a, b: b, c: c, tag: bit.map { UInt8($0.trailingZeroBitCount) } ?? surface.rawValue, owner: owner, pane: pane.map { UInt32($0 + 1) } ?? 0))
  }

  /// Glass that can break, as two triangles.
  public mutating func addPane(_ g: GlassPane) {
    let x = g.u * g.halfWidth, y = g.v * g.halfHeight, n = panes.count
    panes.append(g)
    addTriangle(g.center - x - y, g.center + x - y, g.center + x + y, surface: .glass, pane: n)
    addTriangle(g.center - x - y, g.center + x + y, g.center - x + y, surface: .glass, pane: n)
  }

  /// Corners in order around the quad.
  public mutating func addQuad(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>, surface: SurfaceTag) {
    addTriangle(a, b, c, surface: surface)
    addTriangle(a, c, d, surface: surface)
  }

  public mutating func append(_ other: CollisionBuilder) {
    let first = UInt32(panes.count)
    boxes += other.boxes
    if other.panes.isEmpty || first == 0 { triangles += other.triangles } else {
      for var t in other.triangles { if t.pane != 0 { t.pane += first }; triangles.append(t) }
    }
    panes += other.panes
    doors += other.doors
    movers += other.movers
  }

  public func build() -> CollisionWorld { CollisionWorld(self) }
}

extension SIMD3<Float> {
  var isFinite: Bool { x.isFinite && y.isFinite && z.isFinite }
}
