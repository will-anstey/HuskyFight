import Foundation
import HFCore
import simd

public struct RayHit: Sendable, Equatable {
  public var distance: Float
  public var position: SIMD3<Float>
  /// Unit length, facing the side the ray came from.
  public var normal: SIMD3<Float>
  public var surface: SurfaceTag
  /// Index into CampusWorld.doors, or -1.
  public var door: Int
  /// Chunk that the surface belongs to, -1 for doors and everything else that moves.
  public var chunk: Int
  /// Number of a pane, see CollisionWorld.pane, or -1.
  public var pane = -1
}

/// Static boxes and triangles in a four-wide tree, plus things that move within fixed bounds: doors, lifts and trains.
/// Their boxes are replaced in place, the tree stays as it is.
///
/// Queries only read, so any thread may run them, but not while another one moves something or breaks glass.
public final class CollisionWorld: @unchecked Sendable {
  let nodes: UnsafeMutablePointer<BVHNode>
  let triangles: UnsafeMutablePointer<TrianglePacket>
  let boxes: UnsafeMutablePointer<BoxPacket>
  /// One packet per door leaf, in the order of the doors, and after them those of the movers.
  let doorPackets: UnsafeMutablePointer<BoxPacket>
  private let doorLeaf: [Int32]
  let doorLeafCount: Int
  public let nodeCount, trianglePacketCount, boxPacketCount: Int

  public let doors: [DoorDef]
  public private(set) var doorAngles: [Float]
  public private(set) var doorBroken: [Bool]
  /// The doors whose glass is gone.
  public private(set) var brokenDoors: [Int] = []

  /// Glass of the campus that can break, see Glass.swift. Trains and lifts have more, see `pane`.
  public let panes: [GlassPane]
  /// In the order in which they broke.
  public internal(set) var brokenPanes: [UInt32] = []
  var paneBits: [UInt64]
  var shattered: [BrokenGlass] = []
  /// The triangles of pane i are paneTriangles[paneStart[i]..<paneStart[i + 1]], each as packet * 4 + lane.
  let paneStart, paneTriangles: [UInt32]
  private let trianglePanes: UnsafeMutablePointer<UInt32>
  /// Everything solid.
  public let bounds: AABB
  /// Nobody walks or flies out of this. Set by CampusWorld.
  public internal(set) var playBounds: AABB
  var indoor = IndoorIndex(volumes: [])
  /// Treads of all flights of steps. Set by CampusWorld.
  public internal(set) var steps = Steps()
  /// Trains and lifts. Call `movers.pose` once per tick.
  public private(set) var movers: Movers!

  /// glass: that of trains and lifts by the name of its mesh.
  init(_ b: CollisionBuilder, trains: TrainSchedule = TrainSchedule([]), elevators: [ElevatorDef] = [], glass: (String) -> [GlassPane] = { _ in [] }) {
    doors = b.doors
    doorAngles = [Float](repeating: 0, count: b.doors.count)
    doorBroken = [Bool](repeating: false, count: b.doors.count)
    var leaf: [Int32] = [], space: [AABB] = []
    for d in b.doors {
      leaf.append(Int32(space.count))
      for k in 0..<(d.kind == .double ? 2 : 1) { space.append(d.swingBounds(leaf: k)) }
    }
    doorLeaf = leaf
    doorLeafCount = space.count
    space += b.movers
    let out = BVHBuilder(b, moving: space).build()
    func store<T>(_ a: [T]) -> UnsafeMutablePointer<T> {
      let p = UnsafeMutableRawPointer.allocate(byteCount: max(a.count, 1) * MemoryLayout<T>.stride, alignment: 128).bindMemory(to: T.self, capacity: max(a.count, 1))
      a.withUnsafeBufferPointer { if let s = $0.baseAddress { p.initialize(from: s, count: a.count) } }
      return p
    }
    nodes = store(out.nodes)
    triangles = store(out.triangles)
    boxes = store(out.boxes)
    doorPackets = store([BoxPacket](repeating: .empty, count: space.count))
    trianglePanes = store(out.panes)
    panes = b.panes
    paneBits = []
    var start = [UInt32](repeating: 0, count: b.panes.count + 2)
    for n in out.panes where n != 0 { start[Int(n) + 1] += 1 }
    for i in 1..<start.count { start[i] += start[i - 1] }
    var list = [UInt32](repeating: 0, count: Int(start.last!))
    for (i, n) in out.panes.enumerated() where n != 0 { list[Int(start[Int(n)])] = UInt32(i); start[Int(n)] += 1 }
    paneStart = start
    paneTriangles = list
    (nodeCount, trianglePacketCount, boxPacketCount) = (out.nodes.count, out.triangles.count, out.boxes.count)
    // Tracks may lead far away and deep down, so they do not count.
    var box = AABB.empty
    for x in b.boxes { let e = SIMD3(abs(x.cs) * x.half.x + abs(x.sn) * x.half.z, x.half.y, abs(x.sn) * x.half.x + abs(x.cs) * x.half.z); box.grow(x.center - e); box.grow(x.center + e) }
    for t in b.triangles { box.grow(t.a); box.grow(t.b); box.grow(t.c) }
    for s in space.prefix(doorLeafCount) { box.grow(s.min); box.grow(s.max) }
    bounds = box.isEmpty ? AABB(min: .zero, max: .zero) : box
    playBounds = bounds.expanded(1000)
    for i in doors.indices { setDoor(index: i, angle: 0) }
    movers = Movers(self, trains: trains.facing(self), elevators: elevators, glass: glass)
    paneBits = [UInt64](repeating: 0, count: paneCount / 64 + 1)
  }

  deinit {
    nodes.deallocate()
    triangles.deallocate()
    boxes.deallocate()
    doorPackets.deallocate()
    trianglePanes.deallocate()
  }

  // MARK: Doors

  /// -1 fully open outwards, 0 closed, 1 fully open inwards. The index is DoorState.id.
  public func setDoor(index: Int, angle: Float) {
    let a = min(max(angle, -1), 1), d = doors[index]
    doorAngles[index] = a
    for (k, l) in d.leaves(angle: a).enumerated() {
      var p = BoxPacket.empty
      if !d.hasGlass {
        p.set(0, .init(center: l.center, half: l.half, cs: cos(l.yaw), sn: sin(l.yaw), tag: d.surface.rawValue, owner: UInt32(index)))
      } else if d.isGlass {
        if !doorBroken[index] { p.set(0, .init(center: l.center, half: l.half, cs: cos(l.yaw), sn: sin(l.yaw), tag: SurfaceTag.glass.rawValue, owner: UInt32(index))) }
      } else {
        // Wood around a narrow pane. The second leaf of a double door is mirrored.
        let r = right(yaw: l.yaw) * (k == 0 ? 1 : -1), w = l.half.x * 2, h = l.half.y * 2, g = DoorDef.light
        func part(_ lane: Int, _ x0: Float, _ x1: Float, _ y0: Float, _ y1: Float, _ tag: SurfaceTag) {
          p.set(lane, .init(center: l.center + r * (((x0 + x1) / 2 - 0.5) * w) + SIMD3(0, ((y0 + y1) / 2 - 0.5) * h, 0),
                            half: SIMD3((x1 - x0) / 2 * w, (y1 - y0) / 2 * h, l.half.z), cs: cos(l.yaw), sn: sin(l.yaw), tag: tag.rawValue, owner: UInt32(index)))
        }
        part(0, 0, g.x0, 0, 1, d.surface)
        part(1, g.x1, 1, 0, 1, d.surface)
        part(2, g.x0, g.x1, 0, g.y0, d.surface)
        if !doorBroken[index] { part(3, g.x0, g.x1, g.y0, 1, .glass) }
      }
      doorPackets[Int(doorLeaf[index]) + k] = p
    }
  }

  public func setDoorBroken(_ index: Int, _ broken: Bool) {
    guard doorBroken[index] != broken else { return }
    doorBroken[index] = broken
    if broken { brokenDoors.append(index) } else { brokenDoors.removeAll { $0 == index } }
    setDoor(index: index, angle: doorAngles[index])
  }

  func isDoorPacket(_ p: UnsafeMutablePointer<BoxPacket>) -> Bool { p >= doorPackets && p < doorPackets + doorLeafCount }

  /// Replaces the boxes of one packet of movers.
  func setMover(_ i: Int, _ p: BoxPacket) { doorPackets[doorLeafCount + i] = p }
  func mover(_ i: Int) -> BoxPacket { doorPackets[doorLeafCount + i] }

  /// Number of the pane that a triangle belongs to, or -1.
  func pane(of p: UnsafeMutablePointer<TrianglePacket>, _ lane: Int) -> Int { Int(trianglePanes[(p - triangles) * 4 + lane]) - 1 }

  /// How far the axis of an upright capsule would be from the leaves at this angle.
  public func doorGap(index: Int, angle: Float, feet: SIMD3<Float>, height: Float) -> Float {
    if doorBroken[index], doors[index].isGlass { return .infinity }
    var gap = Float.infinity
    for l in doors[index].leaves(angle: angle) {
      if feet.y >= l.center.y + l.half.y || feet.y + height <= l.center.y - l.half.y { continue }
      let r = feet - l.center, c = cos(l.yaw), s = sin(l.yaw)
      gap = min(gap, simd_length(simd_max(simd_abs(SIMD2(r.x * c + r.z * s, r.z * c - r.x * s)) - SIMD2(l.half.x, l.half.z), .zero)))
    }
    return gap
  }

  /// Would the leaves touch an upright capsule at this angle?
  public func doorTouches(index: Int, angle: Float, feet: SIMD3<Float>, height: Float, radius: Float) -> Bool {
    if doorBroken[index], doors[index].isGlass { return false }
    for l in doors[index].leaves(angle: angle) {
      if feet.y >= l.center.y + l.half.y || feet.y + height <= l.center.y - l.half.y { continue }
      let r = feet - l.center, c = cos(l.yaw), s = sin(l.yaw)
      let q = simd_max(simd_abs(SIMD2(r.x * c + r.z * s, r.z * c - r.x * s)) - SIMD2(l.half.x, l.half.z), .zero)
      if simd_length_squared(q) < radius * radius { return true }
    }
    return false
  }

  // MARK: Rays

  /// The nearest surface along a ray. Boxes that contain the start are ignored.
  public func raycast(from origin: SIMD3<Float>, direction: SIMD3<Float>, maxDistance: Float = 2000, mask: SurfaceMask = .all) -> RayHit? {
    let l2 = simd_length_squared(direction)
    guard l2 > 1e-12, origin.isFinite else { return nil }
    let d = abs(l2 - 1) < 1e-5 ? direction : direction / l2.squareRoot()
    var limit = maxDistance
    let hit = nearest(origin, d, &limit, mask.rawValue)
    guard hit.lane >= 0 else { return nil }
    return describe(hit, origin: origin, direction: d, distance: limit)
  }

  /// True when nothing solid lies between two points. Glass lets a look through but stops a shot, so pick the mask.
  public func lineOfSight(from a: SIMD3<Float>, to b: SIMD3<Float>, mask: SurfaceMask = .sight) -> Bool {
    let v = b - a, l = simd_length(v)
    guard l > 1e-4, l.isFinite else { return true }
    return !blocked(a, v / l, l - 0.005, mask.rawValue)
  }

  /// Height of the first surface below a point (from half a metre above it), or nil over a hole.
  public func groundHeight(at p: SIMD3<Float>) -> Float? { ground(below: p)?.position.y }

  public func ground(below p: SIMD3<Float>, lift: Float = 0.5, mask: SurfaceMask = .all) -> RayHit? {
    raycast(from: p + SIMD3(0, lift, 0), direction: SIMD3(0, -1, 0), maxDistance: max(p.y + lift - bounds.min.y + 1, 1), mask: mask)
  }

  /// The topmost surface at x and z, seen from the sky.
  public func skyGround(x: Float, z: Float) -> RayHit? {
    raycast(from: SIMD3(x, bounds.max.y + 5, z), direction: SIMD3(0, -1, 0), maxDistance: bounds.max.y - bounds.min.y + 10)
  }

  /// Under a roof with walls around, going by the room list, or by looking around where there is none.
  public func isIndoors(_ p: SIMD3<Float>) -> Bool {
    let q = p + SIMD3(0, 0.1, 0)
    let cover = SurfaceMask.all.subtracting(SurfaceMask(.foliage)).rawValue
    guard blocked(q, worldUp, 60, cover) else { return false }
    if indoor.contains(q) { return true }
    // Covered but in no room: an arcade, a bridge, or a building without room data.
    var walls = 0
    for i in 0..<8 {
      let a = Float(i) * .pi / 4 + 0.2
      if blocked(q + SIMD3(0, 0.6, 0), SIMD3(sin(a), 0, cos(a)), 30, cover) { walls += 1 }
    }
    return walls >= 7
  }

  // MARK: Spheres

  /// The first contact of a moving sphere. position is the centre of the sphere at that moment.
  /// Surfaces it already overlaps only count when it moves into them.
  public func sphereCast(from origin: SIMD3<Float>, direction: SIMD3<Float>, radius: Float, maxDistance: Float, mask: SurfaceMask = .all) -> RayHit? {
    let l2 = simd_length_squared(direction)
    guard l2 > 1e-12, origin.isFinite, maxDistance > 0 else { return nil }
    let d = abs(l2 - 1) < 1e-5 ? direction : direction / l2.squareRoot()
    var limit = maxDistance, normal = SIMD3<Float>.zero, found = RawHit(ref: 0, lane: -1)
    let bits = mask.rawValue
    walk(origin, d, limit: &limit, inflate: radius, mask: bits) { ref, limit in
      let index = Int(ref & ChildKind.indexMask)
      if ref >> 30 == ChildKind.triangles {
        let p = triangles + index
        for i in 0..<4 where p.pointee.bits[i] & bits != 0 {
          let a = p.pointee.corner(i)
          if let h = Sweep.sphereTriangle(origin, d, radius, a, a + p.pointee.edgeU(i), a + p.pointee.edgeV(i), limit) {
            limit = h.t; normal = h.n; found = RawHit(ref: ref, lane: i)
          }
        }
      } else {
        let p = ref >> 30 == ChildKind.boxes ? boxes + index : doorPackets + index
        for i in 0..<4 where p.pointee.bits[i] & bits != 0 {
          let c = p.pointee.cs[i], s = p.pointee.sn[i], r = origin - SIMD3(p.pointee.cx[i], p.pointee.cy[i], p.pointee.cz[i])
          let lo = SIMD3(r.x * c + r.z * s, r.y, r.z * c - r.x * s), ld = SIMD3(d.x * c + d.z * s, d.y, d.z * c - d.x * s)
          if let h = Sweep.sphereBox(lo, ld, radius, SIMD3(p.pointee.hx[i], p.pointee.hy[i], p.pointee.hz[i]), limit) {
            limit = h.t; found = RawHit(ref: ref, lane: i)
            normal = SIMD3(h.n.x * c - h.n.z * s, h.n.y, h.n.x * s + h.n.z * c)
          }
        }
      }
      return false
    }
    guard found.lane >= 0 else { return nil }
    let (tag, door, chunk, pane) = identify(found)
    return RayHit(distance: limit, position: origin + d * limit, normal: normal, surface: tag, door: door, chunk: chunk, pane: pane)
  }

  public func overlapsSphere(center c: SIMD3<Float>, radius: Float, mask: SurfaceMask = .all) -> Bool {
    var hit = false
    visit(AABB(min: c - radius, max: c + radius), mask: mask.rawValue) { shape in
      let d = switch shape {
      case .box(let p, let i): Closest.boxDistance(p, i, c)
      case .triangle(let p, let i):
        simd_distance(c, Closest.pointOnTriangle(c, p.pointee.corner(i), p.pointee.corner(i) + p.pointee.edgeU(i), p.pointee.corner(i) + p.pointee.edgeV(i)))
      }
      hit = d < radius
      return hit
    }
    return hit
  }

  /// Does an upright capsule touch anything? The part of it below `ignoringBelow` metres above the feet does not count,
  /// so that the ground somebody stands on, and what they could step onto, is left out.
  public func overlapsCapsule(feet: SIMD3<Float>, height: Float, radius: Float, ignoringBelow: Float = 0.05, mask: SurfaceMask = .all) -> Bool {
    let lo = SIMD3(feet.x, feet.y + ignoringBelow + radius, feet.z)
    let hi = SIMD3(feet.x, max(lo.y, feet.y + height - radius), feet.z)
    var hit = false
    visit(AABB(min: lo - radius, max: hi + radius), mask: mask.rawValue) { shape in
      let d = switch shape {
      case .box(let p, let i): Closest.boxDistance(p, i, SIMD3(feet.x, min(max(p.pointee.cy[i], lo.y), hi.y), feet.z))
      case .triangle(let p, let i):
        Closest.segmentTriangle(lo, hi, p.pointee.corner(i), p.pointee.corner(i) + p.pointee.edgeU(i), p.pointee.corner(i) + p.pointee.edgeV(i)).distance
      }
      hit = d < radius
      return hit
    }
    return hit
  }

  /// Sweeps an upright capsule in any direction and returns the first contact. Used for clearances, not for walking.
  public func sweepCapsule(feet: SIMD3<Float>, height: Float, radius: Float, by move: SIMD3<Float>, mask: SurfaceMask = .all) -> RayHit? {
    let length = simd_length(move)
    guard length > 1e-6 else { return nil }
    let d = move / length
    let lo = feet + SIMD3(0, radius, 0), hi = SIMD3(feet.x, max(lo.y, feet.y + height - radius), feet.z)
    var limit = length, normal = SIMD3<Float>.zero, tag = SurfaceTag.concrete, door = -1, number = -1, found = false
    visit(AABB(min: simd_min(lo, lo + move) - radius, max: simd_max(hi, hi + move) + radius), mask: mask.rawValue) { shape in
      let h: Sweep.Hit?
      let bits: UInt32
      switch shape {
      case .box(let p, let i):
        // The box stretched by the capsule's core is again a box, met by a sphere.
        let core = (hi.y - lo.y) * 0.5, c = p.pointee.cs[i], s = p.pointee.sn[i]
        let r = SIMD3(feet.x, lo.y + core, feet.z) - SIMD3(p.pointee.cx[i], p.pointee.cy[i], p.pointee.cz[i])
        let b = Sweep.sphereBox(SIMD3(r.x * c + r.z * s, r.y, r.z * c - r.x * s), SIMD3(d.x * c + d.z * s, d.y, d.z * c - d.x * s), radius,
                                SIMD3(p.pointee.hx[i], p.pointee.hy[i] + core, p.pointee.hz[i]), limit)
        h = b.map { Sweep.Hit(t: $0.t, n: SIMD3($0.n.x * c - $0.n.z * s, $0.n.y, $0.n.x * s + $0.n.z * c)) }
        bits = p.pointee.bits[i]
        if h != nil { door = isDoorPacket(p) ? Int(p.pointee.owner[i]) : -1; number = -1 }
      case .triangle(let p, let i):
        let a = p.pointee.corner(i)
        h = Sweep.capsuleTriangle(lo, hi, d, radius, a, a + p.pointee.edgeU(i), a + p.pointee.edgeV(i), limit)
        bits = p.pointee.bits[i]
        if h != nil { door = -1; number = pane(of: p, i) }
      }
      if let h { limit = h.t; normal = h.n; tag = SurfaceMask.surface(bits); found = true }
      return false
    }
    return found ? RayHit(distance: limit, position: feet + d * limit, normal: normal, surface: tag, door: door, chunk: -1, pane: number) : nil
  }

  // MARK: Traversal

  struct RawHit { var ref: UInt32; var lane: Int }
  enum Shape { case box(UnsafeMutablePointer<BoxPacket>, Int), triangle(UnsafeMutablePointer<TrianglePacket>, Int) }

  /// Visits leaves from near to far. The closure may shorten the ray; it returns true to stop.
  @inline(__always)
  func walk(_ o: SIMD3<Float>, _ d: SIMD3<Float>, limit: inout Float, inflate r: Float, mask: UInt32, leaf: (UInt32, inout Float) -> Bool) {
    func inverse(_ x: Float) -> SIMD4<Float> { SIMD4(repeating: 1 / (abs(x) < 1e-12 ? (x < 0 ? -1e-12 : 1e-12) : x)) }
    let ix = inverse(d.x), iy = inverse(d.y), iz = inverse(d.z)
    let lx = SIMD4(repeating: o.x + r), ly = SIMD4(repeating: o.y + r), lz = SIMD4(repeating: o.z + r)
    let hx = SIMD4(repeating: o.x - r), hy = SIMD4(repeating: o.y - r), hz = SIMD4(repeating: o.z - r)
    let nodes = nodes, doorsWanted = mask >> 31 != 0, moversWanted = mask >> 30 & 1 != 0, leaves = UInt32(doorLeafCount)
    withUnsafeTemporaryAllocation(of: UInt64.self, capacity: 128) { stack in
      let stack = stack.baseAddress!
      var sp = 0
      var ref: UInt32 = 0
      while true {
        if ref >> 30 == ChildKind.inner {
          let n = nodes + Int(ref)
          let x0 = (n.pointee.minX - lx) * ix, x1 = (n.pointee.maxX - hx) * ix
          let y0 = (n.pointee.minY - ly) * iy, y1 = (n.pointee.maxY - hy) * iy
          let z0 = (n.pointee.minZ - lz) * iz, z1 = (n.pointee.maxZ - hz) * iz
          let near = simd_max(simd_max(simd_min(x0, x1), simd_min(y0, y1)), simd_max(simd_min(z0, z1), .zero))
          let far = simd_min(simd_min(simd_max(x0, x1), simd_max(y0, y1)), simd_min(simd_max(z0, z1), SIMD4(repeating: limit)))
          var hits = laneBits(near .<= far)
          let base = sp
          while hits != 0 {
            let i = hits.trailingZeroBitCount
            hits &= hits &- 1
            // Distances are never negative, so their bit patterns sort like integers. The nearest ends up on top.
            let key = UInt64(near[i].bitPattern) << 32 | UInt64(n.pointee.child[i])
            var j = sp
            while j > base, stack[j &- 1] < key { stack[j] = stack[j &- 1]; j &-= 1 }
            stack[j] = key
            sp &+= 1
          }
        } else if ref >> 30 != ChildKind.door || (ref & ChildKind.indexMask < leaves ? doorsWanted : moversWanted) {
          if leaf(ref, &limit) { return }
        }
        repeat {
          if sp == 0 { return }
          sp &-= 1
          ref = UInt32(truncatingIfNeeded: stack[sp])
        } while Float(bitPattern: UInt32(truncatingIfNeeded: stack[sp] >> 32)) > limit
      }
    }
  }

  /// Visits every shape whose own bounds touch a box. The closure returns true to stop.
  @inline(__always)
  func visit(_ box: AABB, mask: UInt32, _ body: (Shape) -> Bool) {
    let lx = SIMD4(repeating: box.min.x), ly = SIMD4(repeating: box.min.y), lz = SIMD4(repeating: box.min.z)
    let hx = SIMD4(repeating: box.max.x), hy = SIMD4(repeating: box.max.y), hz = SIMD4(repeating: box.max.z)
    let nodes = nodes, doorsWanted = mask >> 31 != 0, moversWanted = mask >> 30 & 1 != 0, wanted = SIMD4(repeating: mask)
    withUnsafeTemporaryAllocation(of: UInt32.self, capacity: 256) { stack in
      let stack = stack.baseAddress!
      var sp = 1
      stack[0] = 0
      while sp > 0 {
        sp &-= 1
        let ref = stack[sp], index = Int(ref & ChildKind.indexMask)
        switch ref >> 30 {
        case ChildKind.inner:
          let n = nodes + index
          let a = simd_max(simd_max(n.pointee.minX - hx, lx - n.pointee.maxX), simd_max(n.pointee.minY - hy, ly - n.pointee.maxY))
          var hits = laneBits(simd_max(a, simd_max(n.pointee.minZ - hz, lz - n.pointee.maxZ)) .<= .zero)
          while hits != 0 {
            let i = hits.trailingZeroBitCount
            hits &= hits &- 1
            stack[sp] = n.pointee.child[i]
            sp &+= 1
          }
        case ChildKind.triangles:
          let p = triangles + index
          let ax = p.pointee.ax, ay = p.pointee.ay, az = p.pointee.az
          let bx = ax + p.pointee.ux, by = ay + p.pointee.uy, bz = az + p.pointee.uz
          let cx = ax + p.pointee.vx, cy = ay + p.pointee.vy, cz = az + p.pointee.vz
          let x = simd_max(simd_min(ax, simd_min(bx, cx)) - hx, lx - simd_max(ax, simd_max(bx, cx)))
          let y = simd_max(simd_min(ay, simd_min(by, cy)) - hy, ly - simd_max(ay, simd_max(by, cy)))
          let z = simd_max(simd_min(az, simd_min(bz, cz)) - hz, lz - simd_max(az, simd_max(bz, cz)))
          var hits = laneBits(simd_max(x, simd_max(y, z)) .<= .zero) & laneBits((p.pointee.bits & wanted) .!= .zero)
          while hits != 0 {
            let i = hits.trailingZeroBitCount
            hits &= hits &- 1
            if body(.triangle(p, i)) { return }
          }
        default:
          if ref >> 30 == ChildKind.door, !(index < doorLeafCount ? doorsWanted : moversWanted) { continue }
          let p = ref >> 30 == ChildKind.boxes ? boxes + index : doorPackets + index
          let c = simd_abs(p.pointee.cs), s = simd_abs(p.pointee.sn)
          let ex = c * p.pointee.hx + s * p.pointee.hz, ez = s * p.pointee.hx + c * p.pointee.hz
          let x = simd_max(p.pointee.cx - ex - hx, lx - p.pointee.cx - ex)
          let y = simd_max(p.pointee.cy - p.pointee.hy - hy, ly - p.pointee.cy - p.pointee.hy)
          let z = simd_max(p.pointee.cz - ez - hz, lz - p.pointee.cz - ez)
          var hits = laneBits(simd_max(x, simd_max(y, z)) .<= .zero) & laneBits((p.pointee.bits & wanted) .!= .zero)
          while hits != 0 {
            let i = hits.trailingZeroBitCount
            hits &= hits &- 1
            if body(.box(p, i)) { return }
          }
        }
      }
    }
  }

  private func nearest(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ limit: inout Float, _ mask: UInt32) -> RawHit {
    var best = RawHit(ref: 0, lane: -1)
    let ray = PacketRay(o, d, mask)
    walk(o, d, limit: &limit, inflate: 0, mask: mask) { ref, limit in
      let index = Int(ref & ChildKind.indexMask)
      let (t, valid) = switch ref >> 30 {
      case ChildKind.triangles: ray.hit(triangles + index, limit)
      case ChildKind.boxes: ray.hit(boxes + index, limit)
      default: ray.hit(doorPackets + index, limit)
      }
      var hits = valid
      while hits != 0 {
        let i = hits.trailingZeroBitCount
        hits &= hits &- 1
        if t[i] < limit { limit = t[i]; best = RawHit(ref: ref, lane: i) }
      }
      return false
    }
    return best
  }

  func blocked(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ distance: Float, _ mask: UInt32) -> Bool {
    var limit = distance, hit = false
    let ray = PacketRay(o, d, mask)
    walk(o, d, limit: &limit, inflate: 0, mask: mask) { ref, limit in
      let index = Int(ref & ChildKind.indexMask)
      hit = switch ref >> 30 {
      case ChildKind.triangles: ray.hit(triangles + index, limit).1 != 0
      case ChildKind.boxes: ray.hit(boxes + index, limit).1 != 0
      default: ray.hit(doorPackets + index, limit).1 != 0
      }
      return hit
    }
    return hit
  }

  private func identify(_ h: RawHit) -> (SurfaceTag, door: Int, chunk: Int, pane: Int) {
    let index = Int(h.ref & ChildKind.indexMask)
    let (bits, owner) = switch h.ref >> 30 {
    case ChildKind.triangles: (triangles[index].bits[h.lane], triangles[index].owner[h.lane])
    case ChildKind.boxes: (boxes[index].bits[h.lane], boxes[index].owner[h.lane])
    default: (doorPackets[index].bits[h.lane], doorPackets[index].owner[h.lane])
    }
    let moves = h.ref >> 30 == ChildKind.door
    return (SurfaceMask.surface(bits), moves && index < doorLeafCount ? Int(owner) : -1, moves ? -1 : Int(owner),
            h.ref >> 30 == ChildKind.triangles ? Int(trianglePanes[index * 4 + h.lane]) - 1 : -1)
  }

  private func describe(_ h: RawHit, origin: SIMD3<Float>, direction d: SIMD3<Float>, distance: Float) -> RayHit {
    let p = origin + d * distance, index = Int(h.ref & ChildKind.indexMask), i = h.lane
    var n: SIMD3<Float>
    if h.ref >> 30 == ChildKind.triangles {
      n = simd_normalize(simd_cross(triangles[index].edgeU(i), triangles[index].edgeV(i)))
      if simd_dot(n, d) > 0 { n = -n }
    } else {
      let b = h.ref >> 30 == ChildKind.boxes ? boxes[index] : doorPackets[index]
      let c = b.cs[i], s = b.sn[i], r = p - SIMD3(b.cx[i], b.cy[i], b.cz[i])
      let l = SIMD3(r.x * c + r.z * s, r.y, r.z * c - r.x * s), ld = SIMD3(d.x * c + d.z * s, d.y, d.z * c - d.x * s)
      // The face that was entered: the one the point lies on, among those that look towards the start.
      var e = simd_abs(simd_abs(l) - SIMD3(b.hx[i], b.hy[i], b.hz[i]))
      for a in 0..<3 where l[a] * ld[a] >= 0 { e[a] = .infinity }
      let a = e.x <= e.y && e.x <= e.z ? 0 : e.y <= e.z ? 1 : 2
      var ln = SIMD3<Float>.zero
      ln[a] = ld[a] > 0 ? -1 : 1
      n = SIMD3(ln.x * c - ln.z * s, ln.y, ln.x * s + ln.z * c)
    }
    let (tag, door, chunk, pane) = identify(h)
    return RayHit(distance: distance, position: p, normal: n, surface: tag, door: door, chunk: chunk, pane: pane)
  }
}

@inline(__always) func laneBits(_ m: SIMDMask<SIMD4<Int32>>) -> UInt32 {
  let v = unsafeBitCast(m, to: SIMD4<UInt32>.self) & SIMD4<UInt32>(1, 2, 4, 8)
  return v[0] | v[1] | v[2] | v[3]
}

/// One ray against four shapes at a time.
private struct PacketRay {
  let ox, oy, oz, dx, dy, dz: SIMD4<Float>
  let wanted: SIMD4<UInt32>

  @inline(__always) init(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ mask: UInt32) {
    (ox, oy, oz) = (SIMD4(repeating: o.x), SIMD4(repeating: o.y), SIMD4(repeating: o.z))
    (dx, dy, dz) = (SIMD4(repeating: d.x), SIMD4(repeating: d.y), SIMD4(repeating: d.z))
    wanted = SIMD4(repeating: mask)
  }

  @inline(__always) func hit(_ p: UnsafeMutablePointer<TrianglePacket>, _ limit: Float) -> (SIMD4<Float>, UInt32) {
    let ux = p.pointee.ux, uy = p.pointee.uy, uz = p.pointee.uz, vx = p.pointee.vx, vy = p.pointee.vy, vz = p.pointee.vz
    let px = dy * vz - dz * vy, py = dz * vx - dx * vz, pz = dx * vy - dy * vx
    let inv = SIMD4<Float>(repeating: 1) / (ux * px + uy * py + uz * pz)
    let sx = ox - p.pointee.ax, sy = oy - p.pointee.ay, sz = oz - p.pointee.az
    let u = (sx * px + sy * py + sz * pz) * inv
    let qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux
    let v = (dx * qx + dy * qy + dz * qz) * inv
    let t = (vx * qx + vy * qy + vz * qz) * inv
    // A little slack at the edges, so that no ray slips between two triangles.
    let e = SIMD4<Float>(repeating: -2e-5)
    let inside = (u .>= e) .& (v .>= e) .& (u + v .<= SIMD4(repeating: 1.00002))
    let valid = inside .& (t .>= .zero) .& (t .< SIMD4(repeating: limit)) .& ((p.pointee.bits & wanted) .!= .zero)
    return (t, laneBits(valid))
  }

  @inline(__always) func hit(_ p: UnsafeMutablePointer<BoxPacket>, _ limit: Float) -> (SIMD4<Float>, UInt32) {
    let c = p.pointee.cs, s = p.pointee.sn
    let rx = ox - p.pointee.cx, ry = oy - p.pointee.cy, rz = oz - p.pointee.cz
    let lx = rx * c + rz * s, lz = rz * c - rx * s
    let tiny = SIMD4<Float>(repeating: 1e-12)
    func inverse(_ x: SIMD4<Float>) -> SIMD4<Float> { SIMD4(repeating: 1) / x.replacing(with: tiny, where: simd_abs(x) .< tiny) }
    let ix = inverse(dx * c + dz * s), iy = inverse(dy), iz = inverse(dz * c - dx * s)
    // Slab centre and half width in ray time.
    let mx = -lx * ix, my = -ry * iy, mz = -lz * iz
    let wx = simd_abs(p.pointee.hx * ix), wy = simd_abs(p.pointee.hy * iy), wz = simd_abs(p.pointee.hz * iz)
    let near = simd_max(mx - wx, simd_max(my - wy, mz - wz)), far = simd_min(mx + wx, simd_min(my + wy, mz + wz))
    // Two millimetres of slack for rays that start on the surface and go in.
    let valid = (near .<= far) .& (near .>= SIMD4(repeating: -0.002)) .& (near .< SIMD4(repeating: limit)) .& ((p.pointee.bits & wanted) .!= .zero)
    return (simd_max(near, .zero), laneBits(valid))
  }
}

/// Room volumes in a coarse grid, for isIndoors.
struct IndoorIndex: Sendable {
  private var cells: [SIMD2<Int32>: [Int32]] = [:]
  private var volumes: [AABB] = []
  private static let size: Float = 12

  init(volumes v: [AABB]) {
    volumes = v
    for (i, b) in v.enumerated() where !b.isEmpty {
      let lo = Self.key(b.min), hi = Self.key(b.max)
      for x in lo.x...hi.x { for z in lo.y...hi.y { cells[SIMD2(x, z), default: []].append(Int32(i)) } }
    }
  }

  private static func key(_ p: SIMD3<Float>) -> SIMD2<Int32> { SIMD2(Int32((p.x / size).rounded(.down)), Int32((p.z / size).rounded(.down))) }

  func contains(_ p: SIMD3<Float>) -> Bool {
    guard p.isFinite, abs(p.x) < 1e6, abs(p.z) < 1e6, let c = cells[Self.key(p)] else { return false }
    return c.contains { volumes[Int($0)].expanded(0.15).contains(p) }
  }
}
