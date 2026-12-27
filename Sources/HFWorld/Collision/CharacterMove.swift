import HFCore
import simd

/// One tick of movement for an upright character.
public struct CapsuleMove: Sendable {
  /// Feet.
  public var position: SIMD3<Float>
  public var velocity: SIMD3<Float>
  public var displacement: SIMD3<Float>
  public var radius: Float = 0.32
  public var height: Float = 1.8
  /// Walking follows the ground up and down by `step`. In the air displacement.y counts, and `step` is how far above
  /// the feet a ledge may be to still land on it.
  public var grounded: Bool
  public var step: Float = CollisionWorld.stepHeight
  /// Of the ground stood on before the move, to tell slopes from steps.
  public var groundNormal = SIMD3<Float>(0, 1, 0)

  public init(position: SIMD3<Float>, velocity: SIMD3<Float>, displacement: SIMD3<Float>, grounded: Bool) {
    self.position = position; self.velocity = velocity; self.displacement = displacement; self.grounded = grounded
    if !grounded { step = 0.25 }
  }
}

public struct MoveResult: Sendable {
  public var position: SIMD3<Float>
  /// What is left of the velocity after sliding along walls, landing and hitting the ceiling.
  public var velocity: SIMD3<Float>
  public var grounded = false
  public var groundNormal = SIMD3<Float>(0, 1, 0)
  public var ground = SurfaceTag.concrete
  /// A sudden change of height, up or down, that a view should smooth. Ramps and slopes give 0.
  public var stepped: Float = 0
  /// Horizontal normal of the last wall that was touched, zero if none.
  public var wall = SIMD3<Float>.zero
  public var hitCeiling = false
  /// Overlaps something that it could not be pushed out of.
  public var stuck = false
}

extension CollisionWorld {
  public static let stepHeight: Float = 0.45
  /// Slopes up to 48 degrees can be walked on.
  public static let walkableCosine: Float = 0.6691
  /// Gap that is kept to walls.
  static let skin: Float = 0.01

  public func moveCapsule(_ m: CapsuleMove, mask: SurfaceMask = .all) -> MoveResult {
    let d = m.displacement, reach = m.radius + 0.12
    let lo = SIMD3(min(0, d.x) - reach, min(0, d.y) - (m.grounded ? m.step : 0) - 0.06, min(0, d.z) - reach)
    let hi = SIMD3(max(0, d.x) + reach, max(0, d.y) + m.height + m.step + 0.06, max(0, d.z) + reach)
    return withUnsafeTemporaryAllocation(of: LocalScene.Box.self, capacity: LocalScene.capacity) { boxes in
      withUnsafeTemporaryAllocation(of: LocalScene.Triangle.self, capacity: LocalScene.capacity) { triangles in
        var s = LocalScene(boxes: boxes.baseAddress!, triangles: triangles.baseAddress!, move: m)
        visit(AABB(min: m.position + lo, max: m.position + hi), mask: mask.rawValue) { s.add($0); return false }
        return s.solve()
      }
    }
  }
}

/// The few shapes around a moving character, copied out of the tree once per move and shifted so that the feet start at 0.
///
/// Legs and body are treated differently. Whatever is low enough to step on is left to `support`, which decides how high
/// the feet stand; only things that stick out above that height, and slopes that are too steep, stop the full capsule.
struct LocalScene {
  static let capacity = 160
  struct Box { var cx, cz, bottom, top, hx, hz, cs, sn, legs: Float; var tag: UInt8 }
  struct Triangle { var a, b, c, n: SIMD3<Float>; var minY, maxY, legs: Float; var walkable: Bool; var tag: UInt8 }
  struct Contact { var distance: Float; var normal: SIMD3<Float> }
  struct FlatHit { var t: Float; var n: SIMD2<Float>; var corner: Bool }
  struct Support { var height: Float; var normal: SIMD3<Float>; var tag: UInt8; var offset: Float; var away: SIMD2<Float> }

  let boxes: UnsafeMutablePointer<Box>
  let triangles: UnsafeMutablePointer<Triangle>
  var boxCount = 0, triangleCount = 0
  let move: CapsuleMove
  let r, h: Float
  /// Way off a ledge that only holds the rim of the capsule, set by `footing`.
  var slip = SIMD2<Float>.zero

  init(boxes: UnsafeMutablePointer<Box>, triangles: UnsafeMutablePointer<Triangle>, move: CapsuleMove) {
    self.boxes = boxes; self.triangles = triangles; self.move = move
    r = move.radius
    h = move.height
  }

  @inline(__always)
  mutating func add(_ s: CollisionWorld.Shape) {
    let o = move.position
    switch s {
    case .box(let p, let i):
      guard boxCount < Self.capacity else { return }
      let y = p.pointee.cy[i] - o.y, hy = p.pointee.hy[i]
      boxes[boxCount] = Box(cx: p.pointee.cx[i] - o.x, cz: p.pointee.cz[i] - o.z, bottom: y - hy, top: y + hy, hx: p.pointee.hx[i], hz: p.pointee.hz[i],
                            cs: p.pointee.cs[i], sn: p.pointee.sn[i], legs: 0, tag: UInt8(p.pointee.bits[i].trailingZeroBitCount))
      boxCount &+= 1
    case .triangle(let p, let i):
      guard triangleCount < Self.capacity else { return }
      let a = p.pointee.corner(i) - o, b = a + p.pointee.edgeU(i), c = a + p.pointee.edgeV(i)
      var n = simd_normalize(simd_cross(b - a, c - a))
      if n.y < 0 { n = -n }
      triangles[triangleCount] = Triangle(a: a, b: b, c: c, n: n, minY: min(a.y, min(b.y, c.y)), maxY: max(a.y, max(b.y, c.y)), legs: 0,
                                          walkable: n.y >= CollisionWorld.walkableCosine, tag: UInt8(p.pointee.bits[i].trailingZeroBitCount))
      triangleCount &+= 1
    }
  }

  // MARK: The move

  mutating func solve() -> MoveResult {
    var p = SIMD3<Float>.zero
    var v = move.velocity
    var out = MoveResult(position: move.position, velocity: v)
    var rest = SIMD2(move.displacement.x, move.displacement.z)
    let length = simd_length(rest)
    classify(heading: length > 1e-5 ? rest / length : .zero)

    // 1. Out of whatever overlaps: a door that swung into us, a correction from the host.
    for round in 0..<8 {
      guard let c = deepest(p) else { break }
      if round == 7 { out.stuck = r - c.distance > 0.04; break }
      let flat = SIMD2(c.normal.x, c.normal.z), l = simd_length(flat)
      if move.grounded || abs(c.normal.y) < 0.7 {
        // Pushing a walker up or down would fight with the ground, so squeeze out sideways.
        if l < 0.08 { out.stuck = r - c.distance > 0.04; break }
        let push = flat / l * (min((r - c.distance) / l, 0.3) + 0.003)
        p.x += push.x
        p.z += push.y
      } else {
        p += c.normal * (min(r - c.distance, 0.3) + 0.003)
      }
    }
    let start = p

    // 2. Sideways, sliding along whatever is in the way.
    var flatVelocity = SIMD2(v.x, v.z), previous = SIMD2<Float>.zero
    for _ in 0..<5 {
      let l = simd_length(rest)
      if l < 1e-5 { break }
      let d = rest / l
      guard let hit = sweepFlat(p, d, l) else { p.x += rest.x; p.z += rest.y; break }
      p.x += d.x * hit.t
      p.z += d.y * hit.t
      out.wall = SIMD3(hit.n.x, 0, hit.n.y)
      let left = d * (l - hit.t)
      var slide = left - hit.n * simd_dot(left, hit.n)
      let speed = simd_length(flatVelocity)
      flatVelocity -= hit.n * min(simd_dot(flatVelocity, hit.n), 0)
      if hit.corner {
        // Rounding the edge of a door frame should not cost much speed.
        let share = simd_length(slide) / max(simd_length(left), 1e-6)
        if share > 0.3, share < 0.88 {
          let k = 0.88 / share
          slide *= k
          let s = simd_length(flatVelocity)
          if s > 1e-4 { flatVelocity *= min(k, 0.88 * speed / s) }
        }
      }
      if simd_dot(slide, previous) < -1e-5 {
        // Wedged between two walls.
        slide = .zero
        flatVelocity = .zero
      }
      previous = hit.n
      rest = slide
    }
    v.x = flatVelocity.x
    v.z = flatVelocity.y

    // 3. Up, down, or along the ground.
    if move.grounded { walk(&p, start: start, &v, &out) } else if move.displacement.y > 0 { rise(&p, &v, &out) } else { fall(&p, start: start, &v, &out) }
    out.position = move.position + p
    out.velocity = v
    return out
  }

  private mutating func walk(_ p: inout SIMD3<Float>, start: SIMD3<Float>, _ v: inout SIMD3<Float>, _ out: inout MoveResult) {
    v.y = 0
    var ground = footing(p, from: p.y - move.step, to: p.y + move.step)
    if let g = ground, g.height > p.y + 0.002, headroom(p, g.height - p.y) < g.height - p.y - 0.005 {
      // No room to stand up there, so it is an obstacle after all.
      p.x = start.x
      p.z = start.z
      v = .zero
      ground = footing(p, from: p.y - move.step, to: p.y + 0.02)
    }
    guard let g = ground else { slipOff(&p); return }
    let rise = g.height - p.y, along = SIMD2(p.x - start.x, p.z - start.z)
    // On a slope the height changes by itself, and where two slopes meet by something in between. Anything else is a step.
    let a = -(g.normal.x * along.x + g.normal.z * along.y) / g.normal.y
    let b = -(move.groundNormal.x * along.x + move.groundNormal.z * along.y) / max(move.groundNormal.y, 0.1)
    if rise > max(a, b) + 0.025 || rise < min(a, b) - 0.025 { out.stepped = rise }
    p.y = g.height
    land(g, &out)
  }

  private func rise(_ p: inout SIMD3<Float>, _ v: inout SIMD3<Float>, _ out: inout MoveResult) {
    let want = move.displacement.y, room = headroom(p, want)
    p.y += min(room, want)
    if room < want - 1e-4 { v.y = 0; out.hitCeiling = true }
  }

  private mutating func fall(_ p: inout SIMD3<Float>, start: SIMD3<Float>, _ v: inout SIMD3<Float>, _ out: inout MoveResult) {
    var drop = -move.displacement.y
    for _ in 0..<3 {
      let steep = sweepDown(p, drop)
      let reach = steep?.t ?? drop
      if let g = footing(p, from: p.y - reach - 0.002, to: p.y + move.step) {
        if g.height > p.y + 0.002, headroom(p, g.height - p.y) < g.height - p.y - 0.005 {
          p.x = start.x
          p.z = start.z
          v.x = 0
          v.z = 0
          // What is right below it carries it. Without that somebody could hang on a railing under a flight of stairs forever.
          if let g = footing(p, from: p.y - reach, to: p.y + 0.02) {
            p.y = g.height
            v.y = 0
            land(g, &out)
          } else { p.y -= reach }
          return
        }
        if g.height > p.y + 0.03 { out.stepped = g.height - p.y }
        p.y = g.height
        v.y = 0
        land(g, &out)
        return
      }
      p.y -= reach
      guard let hit = steep else { slipOff(&p); return }
      // Too steep to stand on: slide down along it.
      v -= hit.n * min(simd_dot(v, hit.n), 0)
      drop -= hit.t
      let flat = SIMD2(hit.n.x, hit.n.z) * (drop * hit.n.y), l = simd_length(flat)
      drop *= 1 - hit.n.y * hit.n.y
      if l > 1e-5 {
        let t = sweepFlat(p, flat / l, l)?.t ?? l
        p.x += flat.x / l * t
        p.z += flat.y / l * t
        if t < l {
          v = .zero
          // Held between two things in the air. That is as good as ground, because one has to be able to jump away from there.
          if t < 1e-3 { out.grounded = true; out.groundNormal = SIMD3(0, 1, 0) }
          return
        }
      }
      if drop < 1e-4 { return }
    }
  }

  /// Moves the body clear of a ledge over a few ticks, so that it does not scrape down its side.
  private func slipOff(_ p: inout SIMD3<Float>) {
    let l = simd_length(slip)
    if l > 1e-5 { p.x += slip.x / l * min(l, 0.05); p.z += slip.y / l * min(l, 0.05) }
  }

  private func land(_ g: Support, _ out: inout MoveResult) {
    out.grounded = true
    out.groundNormal = g.normal
    out.ground = SurfaceTag(rawValue: g.tag) ?? .concrete
  }

  // MARK: Queries

  /// Decides which shapes the legs may ignore because they can be stepped on.
  private func classify(heading: SIMD2<Float>) {
    let s = move.step
    for i in 0..<boxCount {
      let b = boxes[i]
      guard b.top <= s + 0.002 else { boxes[i].legs = 0; continue }
      boxes[i].legs = s
      if b.top > 0.2 {
        // Walking past a bench or a low wall should not clip through it or climb it. Walking into it does.
        let (d, n, _) = rectangle(b, .zero)
        if d >= r - 0.02, simd_dot(heading, n) > -0.35 { boxes[i].legs = 0 }
      }
    }
    for i in 0..<triangleCount {
      let t = triangles[i]
      triangles[i].legs = (t.walkable && t.minY <= s + 0.002) || t.maxY <= s + 0.002 ? s : 0
    }
  }

  /// Signed distance from a point to the outline of a box seen from above, the direction away from it, and whether a corner is nearest.
  @inline(__always)
  private func rectangle(_ b: Box, _ p: SIMD2<Float>) -> (Float, SIMD2<Float>, Bool) {
    let x = p.x - b.cx, z = p.y - b.cz
    let lx = x * b.cs + z * b.sn, lz = z * b.cs - x * b.sn
    let ex = abs(lx) - b.hx, ez = abs(lz) - b.hz
    let ox = max(ex, 0), oz = max(ez, 0), l = (ox * ox + oz * oz).squareRoot()
    var nx: Float = 0, nz: Float = 0, d = l
    if l > 1e-6 { nx = ox / l; nz = oz / l } else if ex > ez { nx = 1; d = ex } else { nz = 1; d = ez }
    if lx < 0 { nx = -nx }
    if lz < 0 { nz = -nz }
    return (d, SIMD2(nx * b.cs - nz * b.sn, nx * b.sn + nz * b.cs), ox > 0 && oz > 0)
  }

  /// The worst overlap of the capsule at p, or nil when it is free.
  private func deepest(_ p: SIMD3<Float>) -> Contact? {
    var best = Contact(distance: r - 0.003, normal: .zero), found = false
    let top = p.y + h - r
    for i in 0..<boxCount {
      let b = boxes[i], bottom = min(p.y + b.legs + r, top)
      let up = max(bottom - b.top, b.bottom - top)
      if up >= r { continue }
      let (d, n, _) = rectangle(b, SIMD2(p.x, p.z))
      if d >= best.distance { continue }
      var c = Contact(distance: d, normal: SIMD3(n.x, 0, n.y))
      if up > 0 {
        let flat = max(d, 0), l = (flat * flat + up * up).squareRoot()
        c = Contact(distance: l, normal: SIMD3(n.x * flat, bottom - b.top > b.bottom - top ? up : -up, n.y * flat) / l)
      }
      if c.distance < best.distance { best = c; found = true }
    }
    for i in 0..<triangleCount {
      let t = triangles[i], bottom = min(p.y + t.legs + r, top)
      if t.maxY <= bottom - r || t.minY >= top + r { continue }
      let x = Closest.segmentTriangle(SIMD3(p.x, bottom, p.z), SIMD3(p.x, top, p.z), t.a, t.b, t.c)
      if x.distance >= best.distance { continue }
      let middle = SIMD3(p.x, (bottom + top) * 0.5, p.z)
      let n = x.distance > 1e-5 ? (x.onSegment - x.onTriangle) / x.distance : (simd_dot(t.n, middle - t.a) < 0 ? -t.n : t.n)
      best = Contact(distance: x.distance, normal: n)
      found = true
    }
    return found ? best : nil
  }

  /// First wall in a horizontal direction. The capsule stops one skin before it.
  private func sweepFlat(_ p: SIMD3<Float>, _ d: SIMD2<Float>, _ length: Float) -> FlatHit? {
    var best = FlatHit(t: length, n: .zero, corner: false), found = false
    let top = p.y + h - r, reach = r + CollisionWorld.skin
    for i in 0..<boxCount {
      let b = boxes[i], bottom = min(p.y + b.legs + r, top)
      let gap = max(0, max(bottom - b.top, b.bottom - top))
      if gap >= r { continue }
      let wide = gap == 0 ? reach : (reach * reach - gap * gap).squareRoot()
      var t: Float = 0
      for _ in 0..<12 {
        let (distance, n, corner) = rectangle(b, SIMD2(p.x + d.x * t, p.z + d.y * t))
        let rate = simd_dot(n, d), free = distance - wide
        if free <= 1e-4 {
          if rate < -5e-4 { best = FlatHit(t: t, n: n, corner: corner); found = true }
          break
        }
        if rate >= -1e-6 { break }
        t -= free / rate
        if t >= best.t { break }
      }
    }
    for i in 0..<triangleCount {
      let t = triangles[i], bottom = min(p.y + t.legs + r, top)
      if t.maxY <= bottom - r || t.minY >= top + r { continue }
      if let hit = Sweep.capsuleTriangle(SIMD3(p.x, bottom, p.z), SIMD3(p.x, top, p.z), SIMD3(d.x, 0, d.y), reach, t.a, t.b, t.c, best.t) {
        let flat = SIMD2(hit.n.x, hit.n.z), l = simd_length(flat)
        if l < 0.02 { continue }
        best = FlatHit(t: hit.t, n: flat / l, corner: false)
        found = true
      }
    }
    return found ? best : nil
  }

  /// How far the head can go up, at most `limit`.
  private func headroom(_ p: SIMD3<Float>, _ limit: Float) -> Float {
    var room = limit
    let top = p.y + h - r
    for i in 0..<boxCount where boxes[i].bottom >= top && boxes[i].bottom < top + r + room {
      let d = max(rectangle(boxes[i], SIMD2(p.x, p.z)).0, 0)
      if d < r { room = min(room, boxes[i].bottom - top - (r * r - d * d).squareRoot()) }
    }
    for i in 0..<triangleCount where triangles[i].maxY > top && triangles[i].minY < top + r + room {
      let t = triangles[i]
      if let hit = Sweep.sphereTriangle(SIMD3(p.x, top, p.z), worldUp, r, t.a, t.b, t.c, room) { room = hit.t }
    }
    return max(room, 0)
  }

  /// First slope too steep to stand on below the capsule.
  private func sweepDown(_ p: SIMD3<Float>, _ drop: Float) -> Sweep.Hit? {
    var best = Sweep.Hit(t: drop, n: .zero), found = false
    for i in 0..<triangleCount where !triangles[i].walkable && triangles[i].legs == 0 && triangles[i].minY < p.y + r {
      let t = triangles[i]
      if let hit = Sweep.sphereTriangle(SIMD3(p.x, p.y + r, p.z), SIMD3(0, -1, 0), r, t.a, t.b, t.c, best.t), hit.n.y > 0.01 { best = hit; found = true }
    }
    return found ? best : nil
  }

  /// What the feet stand on between two heights.
  ///
  /// Straight below the middle of the body counts first, and gives smooth heights on ramps. An edge that is only under
  /// the rim of the capsule holds while the middle is close to it, or when there is no room to slip off.
  private mutating func footing(_ p: SIMD3<Float>, from low: Float, to high: Float) -> Support? {
    var center: Support?, edge: Support?
    slip = .zero
    func offer(_ s: Support) {
      if s.offset <= 1e-3 {
        if s.height > center?.height ?? -.infinity { center = s }
      } else if s.height <= p.y + 0.04, s.height > (edge?.height ?? -.infinity) + 0.001 || (s.height > (edge?.height ?? 0) - 0.001 && s.offset < edge?.offset ?? 0) {
        edge = s
      }
    }
    for i in 0..<boxCount where boxes[i].top >= low && boxes[i].top <= high {
      let b = boxes[i], (d, n, _) = rectangle(b, SIMD2(p.x, p.z))
      if d < r - 0.01 { offer(Support(height: b.top, normal: worldUp, tag: b.tag, offset: max(d, 0), away: n)) }
    }
    let q = SIMD2(p.x, p.z)
    for i in 0..<triangleCount where triangles[i].walkable && triangles[i].maxY >= low && triangles[i].minY <= high {
      let t = triangles[i], a = SIMD2(t.a.x, t.a.z), b = SIMD2(t.b.x, t.b.z), c = SIMD2(t.c.x, t.c.z)
      let e0 = cross(b - a, q - a), e1 = cross(c - b, q - b), e2 = cross(a - c, q - c)
      if (e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0) {
        let y = t.a.y - (t.n.x * (q.x - a.x) + t.n.z * (q.y - a.y)) / t.n.y
        if y >= low, y <= high { offer(Support(height: y, normal: t.n, tag: t.tag, offset: 0, away: .zero)) }
        continue
      }
      var near = Float.infinity, at = SIMD3<Float>.zero
      for (s, e) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] as InlineArray<3, (SIMD3<Float>, SIMD3<Float>)> {
        let u = SIMD2(e.x - s.x, e.z - s.z), k = saturate(simd_dot(q - SIMD2(s.x, s.z), u) / max(simd_length_squared(u), 1e-9))
        let x = s + (e - s) * k, d = simd_distance_squared(SIMD2(x.x, x.z), q)
        if d < near { near = d; at = x }
      }
      near = near.squareRoot()
      if near < r - 0.01, at.y >= low, at.y <= high {
        offer(Support(height: at.y, normal: t.n, tag: t.tag, offset: near, away: near > 1e-5 ? (q - SIMD2(at.x, at.z)) / near : .zero))
      }
    }
    guard let e = edge else { return center }
    // The next piece of the same slope is no ledge.
    if let c = center, e.height <= c.height + e.offset * 1.11 + 0.02 { return c }
    if e.offset <= 0.16 { return e }
    if center != nil { return center }
    // Only the rim is supported. Slip off, unless something on the other side holds the body in place.
    let need = r - e.offset + 0.01
    if let hit = sweepFlat(p, e.away, need), hit.t < need - 0.02 { return e }
    slip = e.away * need
    return nil
  }

  @inline(__always) private func cross(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float { a.x * b.y - a.y * b.x }
}
