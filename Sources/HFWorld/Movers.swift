import HFCore
import simd

/// Everything solid that moves by itself: trains and lifts, and what they do to people.
///
/// `pose` has to be called once per tick before anybody moves: by the host, and by a client before every tick that it predicts
/// or replays. Queries see things where they are on that tick. Trains need nothing but the tick, lifts also `elevatorStates`.
public final class Movers: @unchecked Sendable {
  public let trains: TrainSchedule
  /// The cars on the posed tick.
  public private(set) var cars: [TrainCar] = []
  public private(set) var tick: UInt32?
  /// All lifts of the campus, in the order of CampusWorld.elevators and MatchState.elevators.
  public let elevators: [ElevatorDef]
  /// What they are doing. The simulation sets it on the host, and the network code on a client.
  public var elevatorStates: [ElevatorState] { didSet { if elevatorStates != oldValue { tick = nil } } }
  private unowned let world: CollisionWorld
  private var used: [Int] = []
  private var shafts: [Shaft] = []
  private var shaftGrid = SpatialGrid()

  /// How many panes of glass all trains of a match and all lifts can have, see `firstPane`.
  let paneCount: Int
  /// By the name of a mesh, each pane in the frame of the mesh. The open version of a car has the panes of the closed one in the same order.
  private let glass: [String: [GlassPane]]
  /// Where the numbers of each line begin, and at the end those of the lifts, counted from the end of the campus.
  private let paneStart: [Int]
  private static let rounds = 256, cab = "elevator_cab"

  private struct Shaft {
    var right, forward: SIMD3<Float>
    var cs, sn: Float
    /// The first of its packets: those of the cab, and one for every landing.
    var first, cab: Int
    var rear: Bool
    var posed: ElevatorPose
  }

  /// Faster cars run people over, slower ones push them aside.
  public static let deadlySpeed: Float = 1.5

  init(_ w: CollisionWorld, trains t: TrainSchedule, elevators e: [ElevatorDef] = [], glass shape: (String) -> [GlassPane] = { _ in [] }) {
    var glass = [Self.cab: shape(Self.cab)], start = [0]
    for (k, l) in t.lines.enumerated() {
      for m in [l.mesh, t.openMesh(k)].compactMap({ $0 }) where glass[m] == nil { glass[m] = shape(m) }
      start.append(start[k] + Self.rounds * l.cars * glass[l.mesh]!.count)
    }
    (self.glass, paneStart, paneCount) = (glass, start, start[t.lines.count] + e.count * glass[Self.cab]!.count)
    world = w
    trains = t
    elevators = e
    elevatorStates = e.map { _ in ElevatorState() }
    var next = t.stretches().count
    for (i, e) in e.enumerated() {
      let rear = e.hasRearDoors, cab = rear ? 4 : 3
      shafts.append(Shaft(right: right(yaw: e.yaw), forward: forward(yaw: e.yaw), cs: cos(e.yaw), sn: sin(e.yaw), first: next, cab: cab, rear: rear, posed: e.pose(elevatorStates[i], tick: 0)))
      next += cab + e.stops.count
    }
    shaftGrid.rebuild(e.count) { e[$0].position }
    // Closed from the start, also for tools that never let time pass.
    for i in e.indices { place(i, shafts[i].posed, landings: Array(e[i].stops.indices)) }
  }

  /// Space for the packets of lifts, in the order of their numbers.
  static func space(_ all: [ElevatorDef]) -> [AABB] {
    all.flatMap { e -> [AABB] in
      func box(_ x: Float, _ z: ClosedRange<Float>, _ y: ClosedRange<Float>) -> AABB {
        var b = AABB.empty
        for (u, v) in [(-x, z.lowerBound), (x, z.lowerBound), (x, z.upperBound), (-x, z.upperBound)] {
          let p = e.position + right(yaw: e.yaw) * u - forward(yaw: e.yaw) * v
          b.grow(SIMD3(p.x, y.lowerBound, p.z))
          b.grow(SIMD3(p.x, y.upperBound, p.z))
        }
        return b
      }
      let x = max(e.width / 2 + 0.06, e.doorWidth + 0.02), z = e.depth / 2 + 0.1, l = e.landingDoorPlane
      let cab = box(x, -z...z, e.stops[0].y - 0.1...e.stops[e.stops.count - 1].y + e.height + 0.12)
      return [AABB](repeating: cab, count: e.hasRearDoors ? 4 : 3) + e.stops.map { s in
        s.rear == true ? box(e.doorWidth + 0.02, l - 0.02...l + 0.02, s.y - 0.01...s.y + e.doorHeight + 0.01) : box(e.doorWidth + 0.02, -l - 0.02 ... -l + 0.02, s.y - 0.01...s.y + e.doorHeight + 0.01)
      }
    }
  }

  public func pose(tick t: UInt32) {
    guard tick != t else { return }
    tick = t
    for i in elevators.indices {
      let now = elevators[i].pose(elevatorStates[i], tick: t), old = shafts[i].posed
      guard now != old else { continue }
      shafts[i].posed = now
      place(i, now, landings: old.doors != now.doors || old.stop != now.stop ? [old.stop, now.stop].compactMap { $0 } : [])
    }
    for i in used { world.setMover(i, .empty) }
    used.removeAll(keepingCapacity: true)
    guard !trains.lines.isEmpty else { return }
    let now = TrainSchedule.time(tick: t)
    trains.cars(at: now, into: &cars)
    var line = -1, train = 0, front: Float = 0
    for c in cars {
      if c.line != line || c.train != train { (line, train) = (c.line, c.train); front = trains.front(of: c, at: now) }
      let cs = cos(c.yaw), sn = sin(c.yaw)
      trains.occupy(c, front: front) { i, center, half in
        var p = world.mover(i)
        guard let lane = (0..<4).first(where: { p.bits[$0] == 0 }) else { return }
        if lane == 0 { used.append(i) }
        p.set(lane, .init(center: center, half: half, cs: cs, sn: sn, tag: SurfaceTag.metal.rawValue, owner: .max))
        world.setMover(i, p)
      }
    }
  }

  private func isNear(_ c: TrainCar, _ p: SIMD3<Float>) -> Bool { simd_distance_squared(SIMD2(c.position.x, c.position.z), SIMD2(p.x, p.z)) < (c.halfLength + 2) * (c.halfLength + 2) }

  /// The car that touches somebody. Standing on its roof is not being touched, and it spares who stands a little too near to its side.
  public func touching(_ p: SIMD3<Float>, height: Float) -> TrainCar? {
    for c in cars where isNear(c, p) {
      let l = c.local(p)
      if abs(l.x) < c.halfWidth + 0.2, abs(l.z) < c.halfLength + 0.32, l.y < c.top - 0.15, l.y + height > c.bottom { return c }
    }
    return nil
  }

  private func isOnRoof(_ l: SIMD3<Float>, _ c: TrainCar) -> Bool { abs(l.x) < c.halfWidth + 0.2 && abs(l.z) < c.halfLength + 0.2 && abs(l.y - c.top) < 0.25 }

  /// Takes somebody along who stands on something, before they move themselves on this tick. Returns its velocity, nil on firm ground.
  public func carry(_ p: inout SIMD3<Float>) -> SIMD3<Float>? {
    guard let t = tick, t > 0 else { return nil }
    for c in cars where isNear(c, p) {
      guard let old = trains.car(c, at: TrainSchedule.time(tick: t - 1)) else { continue }
      let l = old.local(p)
      if isOnRoof(l, c) { p = c.world(l); return c.velocity }
    }
    return nil
  }

  /// The velocity of whatever is below somebody's feet right now, nil on firm ground.
  public func below(_ p: SIMD3<Float>) -> SIMD3<Float>? { cars.first { isNear($0, p) && isOnRoof($0.local(p), $0) }?.velocity }

  // MARK: Lifts

  private func place(_ i: Int, _ now: ElevatorPose, landings: [Int]) {
    let e = elevators[i], s = shafts[i], base = SIMD3(e.position.x, now.y, e.position.z)
    var p = BoxPacket.empty, lane = 0, k = s.first
    func add(_ y: Float, _ c: SIMD3<Float>, _ h: SIMD3<Float>, _ tag: SurfaceTag) {
      p.set(lane, .init(center: SIMD3(base.x, y + c.y, base.z) + s.right * c.x - s.forward * c.z, half: h, cs: s.cs, sn: s.sn, tag: tag.rawValue, owner: .max))
      lane += 1
      if lane == 4 { world.setMover(k, p); (p, lane, k) = (.empty, 0, k + 1) }
    }
    let rear = now.stop.map { e.stops[$0].rear == true } ?? false
    e.cabBoxes(front: rear ? 0 : now.doors, rear: s.rear ? (rear ? now.doors : 0) : nil) { add(now.y, $0, $1, $2) }
    if lane > 0 { world.setMover(k, p) }
    for n in landings {
      (p, lane, k) = (.empty, 0, s.first + s.cab + n)
      e.landingBoxes(rear: e.stops[n].rear == true, open: n == now.stop ? now.doors : 0) { add(e.stops[n].y, $0, $1, $2) }
      world.setMover(k, p)
    }
  }

  /// A lift on the posed tick.
  public func elevator(_ i: Int) -> ElevatorPose { shafts[i].posed }

  /// Calls the closure with every lift near a point.
  public func visitElevators(near p: SIMD3<Float>, _ body: (Int) -> Void) { if !elevators.isEmpty { shaftGrid.visit(near: p, radius: 2.5, body) } }

  /// A point in the frame of a lift: x to its right, z to its back, y up from the cab's floor.
  public func inElevator(_ i: Int, _ p: SIMD3<Float>) -> SIMD3<Float> {
    let r = p - elevators[i].position
    return SIMD3(simd_dot(r, shafts[i].right), p.y - shafts[i].posed.y, -simd_dot(r, shafts[i].forward))
  }

  private func isInColumn(_ l: SIMD3<Float>, _ e: ElevatorDef) -> Bool { abs(l.x) < e.width / 2 + 0.05 && abs(l.z) < e.depth / 2 + 0.05 }
  private func isInside(_ l: SIMD3<Float>, _ e: ElevatorDef) -> Bool { isInColumn(l, e) && l.y > -0.3 && l.y < e.height }

  /// The lift in whose cab a point is.
  public func cab(at p: SIMD3<Float>) -> Int? {
    var found: Int?
    visitElevators(near: p) { if isInside(inElevator($0, p), elevators[$0]) { found = $0 } }
    return found
  }

  /// The lift in whose shaft a point is, above or below its cab, where nobody should be.
  public func shaft(at p: SIMD3<Float>) -> Int? {
    var found: Int?
    visitElevators(near: p) { i in
      let e = elevators[i], l = inElevator(i, p)
      if isInColumn(l, e), l.y <= -0.3 || l.y >= e.height, p.y > e.stops[0].y - 3, p.y < e.stops[e.stops.count - 1].y + e.height + 1 { found = i }
    }
    return found
  }

  /// Would the doors of a lift, as far open as they are on a tick, touch somebody?
  public func elevatorDoorsTouch(_ i: Int, tick: UInt32, feet p: SIMD3<Float>, height: Float, radius: Float) -> Bool {
    let e = elevators[i], now = e.pose(elevatorStates[i], tick: tick)
    guard let k = now.stop, now.doors < 1 else { return false }
    let l = inElevator(i, p), y = p.y - e.stops[k].y, s: Float = e.stops[k].rear == true ? 1 : -1, w = e.doorWidth / 2
    guard y < e.doorHeight, y + height > 0 else { return false }
    // Both pairs together, each leaf from its inner edge outwards.
    let x = max(0, w * now.doors - abs(l.x)), z = max(0, max(e.cabDoorPlane - 0.015 - s * l.z, s * l.z - e.landingDoorPlane - 0.015))
    return abs(l.x) < 2 * w + radius && x * x + z * z < radius * radius
  }

  /// Takes somebody along who is in a cab, standing or in mid-jump, before they move themselves on this tick, and returns by how much.
  /// Doors that close push people gently out of their way.
  public func hoist(_ p: inout SIMD3<Float>, radius: Float) -> Float {
    guard !elevators.isEmpty, let t = tick, t > 0 else { return 0 }
    var rise: Float = 0
    var at = p
    visitElevators(near: p) { i in
      let e = elevators[i], now = shafts[i].posed, old = e.pose(elevatorStates[i], tick: t - 1)
      var l = inElevator(i, at)
      l.y = at.y - old.y
      if now.y != old.y {
        if isInside(l, e) { rise = now.y - old.y }
      } else if let k = now.stop, now.doors < old.doors, abs(l.x) < e.doorWidth / 2 + radius, l.y > -0.5, l.y < e.doorHeight {
        let s: Float = e.stops[k].rear == true ? 1 : -1, middle = (e.cabDoorPlane + e.landingDoorPlane) / 2, off = s * l.z - middle, need = (e.landingDoorPlane - e.cabDoorPlane) / 2 + 0.03 + radius
        if abs(off) < need { at -= shafts[i].forward * (s * (off < 0 ? -1 : 1) * min(0.025, need - abs(off))) }
      }
    }
    p = at + SIMD3(0, rise, 0)
    return rise
  }

  // MARK: Glass

  /// The number of a car's first pane. Every train of a match has its own numbers, so what broke never has to become whole again: it just
  /// drives away. After `rounds` trains of a line, which takes more than three hours, they begin anew.
  public func firstPane(of c: TrainCar) -> UInt32 {
    let l = trains.lines[c.line]
    return UInt32(world.panes.count + paneStart[c.line] + ((c.train & (Self.rounds - 1)) * l.cars + c.index) * glass[l.mesh]!.count)
  }

  /// The number of the first pane in a lift's cab.
  public func firstPane(ofLift i: Int) -> UInt32 { UInt32(world.panes.count + paneStart[trains.lines.count] + i * glass[Self.cab]!.count) }

  /// Calls the closure with the glass of everything near a place: the first number, the panes and where they stand.
  private func visitGlass(near p: SIMD3<Float>, _ body: (Int, [GlassPane], simd_float4x4) -> Void) {
    for c in cars where isNear(c, p) { if let g = glass[trains.mesh(of: c)], !g.isEmpty { body(Int(firstPane(of: c)), g, c.transform) } }
    guard let g = glass[Self.cab], !g.isEmpty else { return }
    visitElevators(near: p) { body(Int(firstPane(ofLift: $0)), g, elevators[$0].cabTransform(y: shafts[$0].posed.y)) }
  }

  /// A pane where it is on the posed tick. Nil when its train is not on the way.
  func pane(_ i: Int) -> GlassPane? {
    let n = i - world.panes.count, lifts = paneStart[trains.lines.count]
    guard n >= 0, n < paneCount else { return nil }
    if n >= lifts {
      let g = glass[Self.cab]!, k = (n - lifts) / g.count
      return g[(n - lifts) % g.count].placed(elevators[k].cabTransform(y: shafts[k].posed.y))
    }
    for c in cars {
      let k = i - Int(firstPane(of: c)), g = glass[trains.lines[c.line].mesh]!
      if g.indices.contains(k) { return g[k].placed(c.transform) }
    }
    return nil
  }

  /// Whole panes within a distance, by their number.
  func panes(near p: SIMD3<Float>, radius: Float) -> [Int] {
    var found: [Int] = []
    visitGlass(near: p) { first, glass, place in
      for (k, g) in glass.enumerated() where g.halfWidth > 0 && !world.isPaneBroken(first + k) && simd_distance(g.placed(place).closest(to: p), p) < radius { found.append(first + k) }
    }
    return found.sorted()
  }

  /// Trains and lifts are plain boxes for every query. The glass that is drawn on one may lie a little in front of its box or well behind it.
  func fitting(under h: RayHit, along d: SIMD3<Float>, radius: Float) -> RayHit? {
    var found: RayHit?, nearest: Float = 0.7
    visitGlass(near: h.position) { first, glass, place in
      let back = place.inverse, p = back * SIMD4(h.position, 1), q = back * SIMD4(d, 0), o = SIMD3(p.x, p.y, p.z), v = SIMD3(q.x, q.y, q.z)
      for (k, g) in glass.enumerated() where g.halfWidth > 0 && !world.isPaneBroken(first + k) {
        let n = g.normal, toward = simd_dot(v, n)
        // Most of it can be seen from one side only.
        guard g.cover < 0 ? abs(toward) > 0.02 : toward < -0.02 else { continue }
        let s = simd_dot(g.center - o, n) / toward, r = o + v * s - g.center
        // A shot along a car crosses the glass long before it meets the box.
        guard s > -min(2.5, h.distance), s < nearest, abs(simd_dot(r, g.u)) < g.halfWidth + radius, abs(simd_dot(r, g.v)) < g.halfHeight + radius else { continue }
        let out = g.placed(place).normal * (toward < 0 ? 1 : -1)
        nearest = s
        found = RayHit(distance: h.distance + s, position: h.position + d * s + out * radius, normal: out, surface: .glass, door: -1, chunk: -1, pane: first + k)
      }
    }
    return found
  }

  // MARK: Other moments

  /// Where somebody who stands on a train or in a lift at one moment is at another, both in ticks. Elsewhere nothing changes.
  ///
  /// Other players are drawn a little in the past, but trains and lifts in the present of one's own player. Whoever rides along
  /// has to be drawn at `carried(position, from: time of the position, to: time of the picture)`, or they sink into the floor.
  /// The host does the same with the poses that shots are tested against.
  public func carried(_ p: SIMD3<Float>, from a: Double, to b: Double) -> SIMD3<Float> {
    guard a != b, a >= 0 else { return p }
    var q = p
    visitElevators(near: p) { i in
      let e = elevators[i], old = e.pose(elevatorStates[i], at: a)
      var l = inElevator(i, p)
      l.y = p.y - old.y
      if isInside(l, e) { q.y += e.pose(elevatorStates[i], at: b).y - old.y }
    }
    let s = TrainSchedule.ticksPerSecond
    for c in cars where simd_distance_squared(SIMD2(c.position.x, c.position.z), SIMD2(p.x, p.z)) < 40 * 40 {
      if let old = trains.car(c, at: a / s), isOnRoof(old.local(p), old), let new = trains.car(c, at: b / s) { return new.world(old.local(p)) }
    }
    return q
  }
}
