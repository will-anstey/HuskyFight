import Foundation
import HFCore
import simd

// A small campus made of code, for tests, headless matches and network work without any files in Assets.
//
// Flat ground of 320 m, five buildings (two or three storeys, some of them turned) with corridors, rooms, doors, windows, stairs
// and flat roofs, a tower with a lift, a rink, a hill with slopes of 25, 40 and 60 degrees, a road with kerbs, crates, benches and a crawl space.

extension CampusWorld {
  /// Places in the test world that tests refer to.
  public enum TestPlaces {
    /// Open, flat ground with nothing within 12 m.
    public static let open = SIMD3<Float>(0, 0, 60)
    /// Tops of crates with heights 0.4, 0.6, 1.0, 1.25 and 1.6 m, 4 m apart along x, 1.6 m wide.
    public static let crates: [(center: SIMD3<Float>, height: Float)] = [0.4, 0.6, 1.0, 1.25, 1.6].enumerated().map { (SIMD3(-10 + Float($0) * 4, 0, 90), $1) }
    /// Middle of a tunnel along x, 6 m long, 1.4 m high and 1.2 m wide.
    public static let crawl = SIMD3<Float>(30, 0, 90)
    public static let hill = SIMD3<Float>(105, 0, 105)
    /// Middle of a pavilion 7.2 m long (x) and 4 m deep. Panes from floor to roof on its long sides, a glass roof 2.8 m up, open ends.
    public static let glassHouse = SIMD3<Float>(16, 0, 86)
    /// The lift tower: middle of the cab's floor at the lowest stop. Doors face north on the ground and 4 m up, and south 8 m up.
    public static let tower = SIMD3<Float>(-40, 0.15, 62)
    /// Middle of a sheet of ice, 36 m along x and 12 m wide.
    public static let rink = SIMD3<Float>(-130, 0.02, -80)
    /// Centre, yaw and storeys of every building.
    public static let buildings: [(name: String, center: SIMD3<Float>, yaw: Float, floors: Int, tier: Float)] = [
      ("Snell Test Library", SIMD3(0, 0, -45), 0, 2, 1.5), ("Curry Test Center", SIMD3(55, 0, 25), radians(20), 2, 1.2),
      ("Ell Test Hall", SIMD3(-58, 0, 22), radians(-35), 2, 1.0), ("Marino Test Gym", SIMD3(-52, 0, -62), radians(90), 2, 1.3),
      ("East Test Village", SIMD3(66, 0, -58), 0, 3, 1.6),
    ]
    public static let storey: Float = 3.6
    /// Floor of the ground storey above the ground.
    public static let sill: Float = 0.12

    /// A point given in a building's own frame: x along the corridor, z to its right.
    public static func inside(_ building: Int, _ x: Float, _ floor: Int, _ z: Float) -> SIMD3<Float> {
      let b = buildings[building]
      return b.center + right(yaw: b.yaw) * x - forward(yaw: b.yaw) * z + SIMD3(0, sill + Float(floor) * storey, 0)
    }
  }

  /// Two lines run along the road: eastwards with a stop in the middle, and westwards without.
  static var testTrains: [TrainLine] {
    [.make(line: "green", name: "Green Line to Test Street", path: stride(from: Float(-155), through: 155, by: 10).map { SIMD3($0, 0.05, 3) }, cars: 2, mesh: "train_green_car", carLength: 22.2, speed: 12,
           headway: 45, offset: 8, stops: [(at: 165, dwell: 9)]),
     .make(line: "orange", name: "Orange Line to Crate Yard", path: stride(from: Float(155), through: -155, by: -10).map { SIMD3($0, 0.05, -3) }, cars: 4, mesh: "train_orange_car", carLength: 19.8, speed: 17, headway: 45, offset: 30)]
  }

  /// For `testWorld`: two windows on each side of a car, of which the one at the back is hidden while its doors are open, and a mirror at the back of a cab.
  public static func testGlass(_ mesh: String) -> [GlassPane] {
    if mesh == "elevator_cab" { return [GlassPane(center: SIMD3(0, 1.6, 0.8), u: SIMD3(-1, 0, 0), v: SIMD3(0, 1, 0), halfWidth: 0.4, halfHeight: 0.6, cover: 0.02)] }
    return [Float(-1), 1].flatMap { side in
      [Float(-3), 3].map { z in
        let hidden = z > 0 && mesh.hasSuffix("_open")
        return GlassPane(center: SIMD3(side * 1.42, 1.8, z), u: SIMD3(0, 0, -side), v: SIMD3(0, 1, 0), halfWidth: hidden ? 0 : 0.9, halfHeight: hidden ? 0 : 0.6, cover: 0.02)
      }
    }
  }

  /// glass: that of trains and lifts by the name of its mesh.
  public static func testWorld(trains: Bool = false, glass: (String) -> [GlassPane] = { _ in [] }) -> CampusWorld {
    let pois = TestPlaces.buildings.map { PointOfInterest.make(name: $0.name, center: $0.center, radius: 18, lootTier: $0.tier) }
      + [PointOfInterest.make(name: "Crate Yard", center: SIMD3(0, 0, 90), radius: 25, lootTier: 1.1), PointOfInterest.make(name: "Test Hill", center: TestPlaces.hill, radius: 30, lootTier: 0.9)]
    let manifest = CampusManifest.make(
      name: "Test yard", playBounds: AABB(min: SIMD3(-155, -20, -155), max: SIMD3(155, 400, 155)), stormStartRadius: 210,
      chunks: ["yard"] + TestPlaces.buildings.map(\.name) + ["Test Tower"], pois: pois, minimapRect: SIMD4(-160, -160, 160, 160), trains: trains ? testTrains : [])
    return CampusWorld(manifest: manifest, parts: testParts(trains: trains), glass: glass)
  }

  static func testParts(trains: Bool = false) -> [Parts] {
    [yard(platform: trains)] + TestPlaces.buildings.map { b in
      var d = Draft(name: b.name, origin: b.center, yaw: b.yaw)
      d.building(floors: b.floors)
      return d.finish()
    } + [tower()]
  }

  private static func tower() -> Parts {
    var d = Draft(name: "Test Tower", origin: SIMD3(TestPlaces.tower.x, 0, TestPlaces.tower.z), yaw: 0)
    let stops: [Float] = [0, 4, 8].map { TestPlaces.tower.y + $0 }, top = stops[2] + 4.2
    for s in [Float(-1), 1] { d.box(s * 1.15 - 0.1, s * 1.15 + 0.1, 0, top, -1.15, 1.15, .concrete) }
    d.box(-1.25, 1.25, top, top + 0.2, -1.15, 1.15, .concrete)
    for (z, doors) in [(Float(-1.05), [stops[0], stops[1]]), (1.05, [stops[2]])] {
      for s in [Float(-1), 1] { d.box(s * 0.8 - 0.25, s * 0.8 + 0.25, 0, top, z - 0.1, z + 0.1, .concrete) }
      var y: Float = 0
      for f in doors {
        d.box(-0.55, 0.55, y, f, z - 0.1, z + 0.1, .concrete)
        y = f + 2.1
      }
      d.box(-0.55, 0.55, y, top, z - 0.1, z + 0.1, .concrete)
      // Landings reach up to the landing doors.
      for f in doors {
        let low = f == stops[0] ? 0 : f - 0.25, wide: Float = f == stops[0] ? 2 : 4, far: Float = f == stops[0] ? 3.5 : 6
        if z < 0 { d.box(-wide, wide, low, f, -far, -1.15, .tile); d.box(-0.55, 0.55, low, f, -1.15, -0.9, .tile) } else { d.box(-wide, wide, low, f, 1.15, far, .tile); d.box(-0.55, 0.55, low, f, 0.9, 1.15, .tile) }
      }
    }
    d.lifts = [.make(name: "Tower lift", position: TestPlaces.tower, yaw: 0, stops: [("G", stops[0], false), ("2", stops[1], false), ("3", stops[2], true)])]
    return d.finish()
  }

  private static func yard(platform: Bool) -> Parts {
    var d = Draft(name: "yard", origin: .zero, yaw: 0)
    // Ground, with a road along z = 0.
    for i in -10..<10 {
      for j in -10..<10 {
        let x = Float(i) * 16, z = Float(j) * 16
        d.g.addQuad(SIMD3(x, 0, z), SIMD3(x + 16, 0, z), SIMD3(x + 16, 0, z + 16), SIMD3(x, 0, z + 16), surface: j == 0 || j == -1 ? .asphalt : .grass)
      }
    }
    // South of the eastbound track, where its trains stop.
    if platform { d.box(-36, 12, 0, 0.35, 4.6, 6.4, .concrete) }
    // Kerbs of 15 cm beside the road.
    for z in [Float(-9), 9] { d.box(-150, 150, 0, 0.15, z - 1.2, z + 1.2, .concrete) }
    for c in TestPlaces.crates { d.box(c.center.x - 0.8, c.center.x + 0.8, 0, c.height, c.center.z - 0.8, c.center.z + 0.8, .wood) }
    // Crawl space.
    let c = TestPlaces.crawl
    d.box(c.x - 3, c.x + 3, 1.4, 2.6, c.z - 1, c.z + 1, .concrete)
    for s in [Float(-1), 1] { d.box(c.x - 3, c.x + 3, 0, 1.4, c.z + s * 0.8 - 0.2, c.z + s * 0.8 + 0.2, .concrete) }
    let k = TestPlaces.glassHouse
    for i in -1...1 {
      let x = k.x + Float(i) * 2.4
      for z in [Float(-2), 2] { d.g.addPane(GlassPane(center: SIMD3(x, 1.4, k.z + z), u: SIMD3(1, 0, 0), v: worldUp, halfWidth: 1.2, halfHeight: 1.4)) }
      d.g.addPane(GlassPane(center: SIMD3(x, 2.8, k.z), u: SIMD3(1, 0, 0), v: SIMD3(0, 0, 1), halfWidth: 1.2, halfHeight: 2))
    }
    // A yard of loose crates for cover.
    var g = SeededRandom(seed: 7)
    for _ in 0..<70 {
      let p = SIMD3(g.float(-140, 140), 0, g.float(-140, 140))
      let clear = TestPlaces.buildings.allSatisfy { simd_distance($0.center, p) > 20 } && abs(p.z) > 14 && simd_distance(p, TestPlaces.open) > 14
        && simd_distance(p, TestPlaces.hill) > 34 && !(p.z > 82 && p.z < 98 && p.x > -20 && p.x < 40)
      if !clear { continue }
      let h = [Float(0.5), 0.9, 1.2, 1.8][g.int(4)], w = g.float(0.5, 1.1)
      d.g.addBox(center: p + SIMD3(0, h / 2, 0), half: SIMD3(w, h / 2, w), yaw: g.float(0, 3), surface: .wood)
      if g.chance(0.5) { d.loot(p + SIMD3(0, h, 0), yaw: 0, .floor) }
    }
    // Trees and benches along the road.
    for i in -8...8 where i % 4 != 0 {
      d.g.addBox(center: SIMD3(Float(i) * 16, 3, 13), half: SIMD3(0.18, 3, 0.18), surface: .wood)
      d.box(Float(i) * 16 - 1, Float(i) * 16 + 1, 0, 0.42, -13.3, -12.8, .wood)
      d.loot(SIMD3(Float(i) * 16 + 2, 0, -13), yaw: 0, i % 2 == 0 ? .bin : .floor)
    }
    for c in TestPlaces.crates { d.loot(SIMD3(c.center.x, c.height, c.center.z), yaw: 0, .floor) }
    d.hill(TestPlaces.hill)
    d.loot(TestPlaces.hill + SIMD3(0, 6, 0), yaw: 0, .floor)
    let r = TestPlaces.rink
    d.box(r.x - 18, r.x + 18, 0, r.y, r.z - 6, r.z + 6, .ice)
    return d.finish()
  }
}

/// Builds one chunk in its own frame.
private struct Draft {
  enum Fill { case open, glass, door(DoorDef.Kind, String, exterior: Bool) }
  struct Opening { var from, to, sill, head: Float; var fill: Fill }

  var g = CollisionBuilder()
  private var spots: [(SIMD4<Float>, UInt8)] = []
  private var doors: [DoorDef] = []
  private var rooms: [RoomDef] = []
  private var floors: [FloorDef] = []
  var lifts: [ElevatorDef] = []
  private let name: String
  private let origin: SIMD3<Float>
  private let yaw: Float

  init(name: String, origin: SIMD3<Float>, yaw: Float) { self.name = name; self.origin = origin; self.yaw = yaw }

  func world(_ x: Float, _ y: Float, _ z: Float) -> SIMD3<Float> { origin + right(yaw: yaw) * x - forward(yaw: yaw) * z + SIMD3(0, y, 0) }

  mutating func box(_ x0: Float, _ x1: Float, _ y0: Float, _ y1: Float, _ z0: Float, _ z1: Float, _ s: SurfaceTag) {
    g.addBox(center: world((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), half: SIMD3(x1 - x0, y1 - y0, z1 - z0) / 2, yaw: yaw, surface: s)
  }

  mutating func loot(_ p: SIMD3<Float>, yaw y: Float, _ k: LootSpotKind) { spots.append((SIMD4(world(p.x, p.y, p.z), wrapAngle(yaw + y)), k.rawValue)) }

  /// A slab with a rectangular hole.
  mutating func slab(_ x0: Float, _ x1: Float, _ z0: Float, _ z1: Float, top: Float, hole: (Float, Float, Float, Float)?, _ s: SurfaceTag) {
    let y = top - 0.25
    guard let h = hole else { box(x0, x1, y, top, z0, z1, s); return }
    box(x0, h.0, y, top, z0, z1, s)
    box(h.1, x1, y, top, z0, z1, s)
    box(h.0, h.1, y, top, z0, h.2, s)
    if z1 - h.3 > 0.01 { box(h.0, h.1, y, top, h.3, z1, s) }
  }

  /// A straight wall between two points on the plan. `inside` is the side that its doors lead to.
  mutating func wall(_ a: SIMD2<Float>, _ b: SIMD2<Float>, _ y0: Float, _ y1: Float, thick: Float, inside: SIMD2<Float>, _ s: SurfaceTag, _ openings: [Opening] = []) {
    let length = simd_distance(a, b), d = (b - a) / length, turn = yaw + atan2(d.y, d.x)
    func piece(_ t0: Float, _ t1: Float, _ lo: Float, _ hi: Float, _ thick: Float, _ s: SurfaceTag) {
      guard t1 - t0 > 0.001, hi - lo > 0.001 else { return }
      let m = a + d * ((t0 + t1) / 2)
      g.addBox(center: world(m.x, (lo + hi) / 2, m.y), half: SIMD3(t1 - t0, hi - lo, thick) / 2, yaw: turn, surface: s)
    }
    var t: Float = 0
    for o in openings.sorted(by: { $0.from < $1.from }) {
      piece(t, o.from, y0, y1, thick, s)
      piece(o.from, o.to, y0, y0 + o.sill, thick, s)
      piece(o.from, o.to, y0 + o.head, y1, thick, s)
      t = o.to
      switch o.fill {
      case .open: break
      case .glass:
        let m = a + d * ((o.from + o.to) / 2)
        g.addPane(GlassPane(center: world(m.x, y0 + (o.sill + o.head) / 2, m.y), u: right(yaw: yaw) * d.x - forward(yaw: yaw) * d.y, v: worldUp, halfWidth: (o.to - o.from) / 2, halfHeight: (o.head - o.sill) / 2))
      case .door(let kind, let prefab, let exterior):
        let m = a + d * ((o.from + o.to) / 2), v = right(yaw: yaw) * inside.x - forward(yaw: yaw) * inside.y
        doors.append(.make(id: doors.count, kind: kind, position: world(m.x, y0, m.y), yaw: yawPitch(of: v).yaw, width: o.to - o.from, height: o.head,
                             prefab: prefab, exterior: exterior))
      }
    }
    piece(t, length, y0, y1, thick, s)
  }

  /// 24 x 16 m: a corridor along x with three rooms on either side, one of which holds the stairs.
  mutating func building(floors n: Int) {
    let storey = CampusWorld.TestPlaces.storey, base = CampusWorld.TestPlaces.sill
    let hole: (Float, Float, Float, Float) = (5.2, 10.8, 6.0, 7.875)
    for f in 0...n {
      let y = base + Float(f) * storey
      slab(-12, 12, -8, 8, top: y, hole: f == 0 ? nil : hole, f == n ? .concrete : .tile)
      if f > 0 {
        // Rail around the stairs' opening. The top end stays free.
        box(5.2, 10.8, y, y + 0.95, 5.92, 5.97, .metal)
      }
      guard f < n else {
        // Parapet.
        for z in [Float(-7.9), 7.9] { box(-12, 12, y, y + 0.9, z - 0.1, z + 0.1, .brick) }
        for x in [Float(-11.9), 11.9] { box(x - 0.1, x + 0.1, y, y + 0.9, -7.8, 7.8, .brick) }
        loot(SIMD3(-8, y, 0), yaw: 0, .floor)
        break
      }
      let top = y + storey - 0.25
      floors.append(.make(level: f, y: y, ceiling: top))
      func windows(_ list: [Float]) -> [Opening] { list.map { Opening(from: $0 - 0.8, to: $0 + 0.8, sill: 0.9, head: 2.4, fill: .glass) } }
      // Outer walls.
      wall(SIMD2(-12, -7.875), SIMD2(12, -7.875), y, top, thick: 0.25, inside: SIMD2(0, 1), .brick, windows([4, 12, 20]))
      var south = windows([4, 12])
      if f == 0 { south.append(Opening(from: 16.4, to: 17.4, sill: 0, head: 2.1, fill: .door(.single, "door_metal", exterior: true))) }
      wall(SIMD2(-12, 7.875), SIMD2(12, 7.875), y, top, thick: 0.25, inside: SIMD2(0, -1), .brick, south)
      let west: Fill = .door(.double, "door_glass_double", exterior: true), east: Fill = .door(.sliding, "door_glass", exterior: true)
      let entry = { (fill: Fill) in [Opening(from: 6.7, to: 8.5, sill: 0, head: 2.3, fill: fill)] }
      wall(SIMD2(-11.875, -7.6), SIMD2(-11.875, 7.6), y, top, thick: 0.25, inside: SIMD2(1, 0), .brick, f == 0 ? entry(west) : windows([7.6]))
      wall(SIMD2(11.875, -7.6), SIMD2(11.875, 7.6), y, top, thick: 0.25, inside: SIMD2(-1, 0), .brick, f == 0 ? entry(east) : windows([7.6]))
      // Corridor and partitions.
      let room: (Float) -> Opening = { Opening(from: $0, to: $0 + 1, sill: 0, head: 2.1, fill: .door(.single, "door_wood", exterior: false)) }
      wall(SIMD2(-11.75, -1.2), SIMD2(11.75, -1.2), y, top, thick: 0.15, inside: SIMD2(0, -1), .concrete, [room(3.5), room(11.2), room(19)])
      wall(SIMD2(-11.75, 1.2), SIMD2(11.75, 1.2), y, top, thick: 0.15, inside: SIMD2(0, 1), .concrete, [room(3.5), room(11.2), room(17)])
      for x in [Float(-4), 4] {
        for s in [Float(-1), 1] { wall(SIMD2(x, s * 1.275), SIMD2(x, s * 7.75), y, top, thick: 0.15, inside: SIMD2(1, 0), .concrete) }
      }
      // Stairs: a sloping slab whose top runs from this floor to the next one.
      let a = world(5.2, y, 6.94), b = world(10.8, y + storey, 6.94), run = b - a, l = simd_length(run)
      let along = run / l, across = -forward(yaw: yaw), up = simd_normalize(simd_cross(across, along))
      g.addBox(center: (a + b) / 2 - up * 0.1, x: along * (l / 2), y: up * 0.1, z: across * 0.935, surface: .tile)

      rooms.append(.make(name: "Corridor \(f + 1)", type: "corridor", floor: f, bounds: bounds(-11.75, 11.75, y, top, -1.12, 1.12)))
      for (i, x) in [Float(-8), 0, 8].enumerated() {
        for s in [Float(-1), 1] {
          let stairs = i == 2 && s > 0, z = s * 4.5
          rooms.append(.make(name: stairs ? "Stairs" : "Room \(f + 1)\(s < 0 ? "0" : "1")\(i + 1)", type: stairs ? "stairs" : "classroom", floor: f,
                               bounds: bounds(x - 3.9, x + 3.9, y, top, s < 0 ? -7.75 : 1.28, s < 0 ? -1.28 : 7.75)))
          if stairs { loot(SIMD3(4.8, y, 3), yaw: 0, .floor); continue }
          // A table with four legs, two chairs, and something worth looking for.
          box(x - 0.9, x + 0.9, y + 0.7, y + 0.75, z - 0.4, z + 0.4, .wood)
          for lx in [Float(-0.85), 0.85] { for lz in [Float(-0.35), 0.35] { box(x + lx - 0.03, x + lx + 0.03, y, y + 0.7, z + lz - 0.03, z + lz + 0.03, .metal) } }
          for lx in [Float(-0.5), 0.5] {
            box(x + lx - 0.22, x + lx + 0.22, y, y + 0.45, z + 0.65, z + 1.05, .plastic)
            box(x + lx - 0.22, x + lx + 0.22, y + 0.45, y + 0.9, z + 1.0, z + 1.05, .plastic)
          }
          loot(SIMD3(x - 2, y, z - s * 1.5), yaw: 0, .floor)
          loot(SIMD3(x + 2.4, y, z + s * 1.5), yaw: 0, .floor)
          if i == 0 { box(x - 3.8, x - 3.3, y, y + 1.9, z - 0.3, z + 0.3, .metal); loot(SIMD3(x - 3.0, y, z), yaw: .pi / 2, .locker) }
        }
      }
      loot(SIMD3(-9.5, y, f == 0 ? -0.8 : 0.8), yaw: .pi, .vending)
    }
    loot(SIMD3(-13.5, -0, 3), yaw: -.pi / 2, .bin)
    loot(SIMD3(13.5, 0, -3), yaw: .pi / 2, .bin)
  }

  private func bounds(_ x0: Float, _ x1: Float, _ y0: Float, _ y1: Float, _ z0: Float, _ z1: Float) -> AABB {
    var b = AABB.empty
    for x in [x0, x1] { for z in [z0, z1] { b.grow(world(x, y0, z)); b.grow(world(x, y1, z)) } }
    return b
  }

  /// A plateau 6 m high. South side 25 degrees, west 40, north and east 60.
  mutating func hill(_ c: SIMD3<Float>) {
    let h: Float = 6, t: Float = 7
    let s = h / tan(radians(25)), w = h / tan(radians(40)), n = h / tan(radians(60))
    let p = [SIMD3(-t, h, -t), SIMD3(t, h, -t), SIMD3(t, h, t), SIMD3(-t, h, t)].map { c + $0 }
    let q = [SIMD3(-t - w, 0, -t - n), SIMD3(t + n, 0, -t - n), SIMD3(t + n, 0, t + s), SIMD3(-t - w, 0, t + s)].map { c + $0 }
    g.addQuad(p[0], p[1], p[2], p[3], surface: .grass)
    for i in 0..<4 { let j = (i + 1) % 4; g.addQuad(q[i], q[j], p[j], p[i], surface: i == 1 || i == 0 ? .dirt : .grass) }
  }

  func finish() -> CampusWorld.Parts {
    var box = AABB.empty
    for b in g.boxes { box.grow(b.center - b.half); box.grow(b.center + b.half) }
    for t in g.triangles { box.grow(t.a); box.grow(t.b); box.grow(t.c) }
    let meta = ChunkMeta.make(id: name.lowercased().replacingOccurrences(of: " ", with: "_"), name: name, bounds: box, doors: doors, rooms: rooms,
                              floors: floors, elevators: lifts, enterable: !rooms.isEmpty)
    return CampusWorld.Parts(meta: meta, geometry: g, loot: spots)
  }
}
