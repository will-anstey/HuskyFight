import Foundation
import HFCore
import HFSim
import HFWorld
import simd

/// Smooths 60 Hz simulation states to the display rate.
struct TickInterpolator {
  private struct Sample { var from: SIMD3<Float>; var to: SIMD3<Float>; var tick: UInt32 }
  private var players: [PlayerID: Sample] = [:]
  private var airship = (from: Float(0), to: Float(0))

  mutating func push(_ s: MatchState) {
    for p in s.players {
      // visualPosition eases over kerbs and steps, where position jumps.
      let now = p.visualPosition, last = players[p.id]?.to ?? now
      // Do not smear a teleport across the map.
      players[p.id] = Sample(from: simd_distance(last, now) > 6 ? now : last, to: now, tick: s.tick)
    }
    if players.count > s.players.count { players = players.filter { $0.value.tick == s.tick } }
    airship = (s.airship.progress < airship.to ? s.airship.progress : airship.to, s.airship.progress)
  }

  /// alpha runs from 0 at the last tick to 1 at the next one.
  func position(_ p: PlayerState, alpha: Float) -> SIMD3<Float> {
    guard let s = players[p.id] else { return p.visualPosition }
    return lerp(s.from, s.to, alpha)
  }

  func airshipProgress(alpha: Float) -> Float { lerp(airship.from, airship.to, alpha) }
}

/// Builds the rigid objects of a frame from the match state: doors, loot, containers, projectiles, trains, elevators and the airship.
struct SceneBuilder {
  /// Doors that are drawn together: those of one storey, which come and go with its rooms, or all that lead outside.
  private struct DoorGroup {
    var bounds: AABB
    /// Of the storey, see ChunkSection.drawDistance.
    var drawDistance: Float
    /// How far away one door is still drawn, for the same view as drawDistance, and whatever the view is.
    var reach: Float, most: Float
    var doors: [Int] = []
  }
  private let doors: [DoorDef]
  private var groups: [DoorGroup] = []
  /// Every leaf as it looks when the door is closed, which nearly all of them are at any time. Those of door i start at firstLeaf[i].
  private var leaves: [PropInstance] = [], firstLeaf = [0]
  private let lifts: [ElevatorDef]
  private let trains: TrainSchedule
  private let movers: Movers
  /// All cars where the last frame shows them.
  private(set) var cars: [TrainCar] = []
  /// Trails are made of short puffs. This counts the moments at which the next ones are due.
  private var trail = 0
  /// When the light over each supply crate has to be lit again.
  private var beacons: [UInt32: Float] = [:]
  private let itemRange: Float = 70
  private let containerRange: Float = 140

  // Identifiers have to stay stable from frame to frame, so each category gets its own range.
  enum Tag: UInt64 { case item = 1, container, projectile, door, airship, glider, held, train, lift }
  static func id(_ t: Tag, _ n: UInt64) -> UInt64 { t.rawValue << 48 | n }

  init(world: CampusWorld) {
    doors = world.doors
    lifts = world.elevators
    trains = world.trains
    movers = world.collision.movers
    var outside = DoorGroup(bounds: AABB(min: SIMD3(repeating: 0), max: SIMD3(repeating: 0)), drawDistance: .infinity, reach: 150, most: 300)
    for c in world.chunks {
      var storeys: [Int: DoorGroup] = [:]
      for i in c.doors {
        guard !doors[i].exterior, let k = doors[i].section, c.meta.sections.indices.contains(k), let far = c.meta.sections[k].drawDistance else { outside.doors.append(i); continue }
        storeys[k, default: DoorGroup(bounds: c.meta.sections[k].bounds, drawDistance: far, reach: max(far, 70), most: 140)].doors.append(i)
      }
      groups += storeys.sorted { $0.key < $1.key }.map(\.value)
    }
    groups.append(outside)
    for d in doors {
      Self.addDoor(d, angle: 0, broken: false, to: &leaves)
      firstLeaf.append(leaves.count)
    }
  }

  static func mesh(for k: ItemKind) -> String { String(describing: k) }

  /// scale is Renderer.lodScale of the camera: distances count for less when the view is zoomed in.
  mutating func add(_ s: MatchState, camera: SIMD3<Float>, scale: Float, time: Float, alpha: Float, airshipProgress: Float, to f: inout RenderFrame) {
    // People are drawn between the last tick and this one, so whatever they stand on has to be drawn at the same moment.
    let before = s.tick == 0 ? 0 : s.tick - 1
    addTrains(at: TrainSchedule.time(tick: before, fraction: alpha), camera: camera, to: &f)
    addLifts(s.elevators, tick: before, fraction: alpha, camera: camera, to: &f)
    for i in s.items where simd_distance_squared(i.position, camera) < itemRange * itemRange {
      let still = simd_length_squared(i.velocity) < 0.01
      let phase = Float(i.id % 97)
      var p = i.position
      if still { p.y += 0.22 + 0.04 * sin(time * 2 + phase) }
      var prop = PropInstance(id: Self.id(.item, UInt64(i.id)), mesh: Self.mesh(for: i.stack.kind),
                              transform: simd_float4x4(translation: p, rotation: yawRotation(i.yaw + (still ? time * 0.8 + phase : 0))))
      if !i.stack.kind.isAmmo { prop.glow = i.stack.rarity.glow * (0.35 + 0.1 * sin(time * 3 + phase)) }
      f.props.append(prop)
    }

    for c in s.containers where simd_distance_squared(c.position, camera) < (c.kind == ContainerState.supplyCrate ? 700 * 700 : containerRange * containerRange) {
      // The light over a supply crate stays until somebody opens it. The first one comes from the event and lasts until the crate is down.
      if c.kind == ContainerState.supplyCrate, !c.opened, c.fallSpeed == 0, time >= beacons[c.id, default: 0] {
        beacons[c.id] = time + 12.4
        f.effects.append(EffectEvent(.supplyBeacon, at: c.position, color: EffectMapper.supplies, scale: 0.7))
      }
      if c.kind == ContainerState.bed { continue }
      let mesh = switch c.kind {
      case 1: c.opened ? "bin_open" : "bin_closed"
      case 2: c.opened ? "locker_open" : "locker_closed"
      case 3: "vending"
      default: c.fallSpeed > 0 ? "supply_crate" : "supply_crate_landed"
      }
      let p = c.position - SIMD3(0, c.fallSpeed * tickDuration * alpha, 0)
      var prop = PropInstance(id: Self.id(.container, UInt64(c.id)), mesh: mesh, transform: simd_float4x4(translation: p, rotation: yawRotation(c.yaw)))
      if !c.opened { prop.glow = SIMD3(0.5, 0.34, 0.1) * (0.12 + 0.05 * sin(time * 2.2 + Float(c.id % 31))) }
      f.props.append(prop)
    }

    let puffs = Int(time * 30) != trail
    trail = Int(time * 30)
    for q in s.projectiles {
      let (mesh, light) = Self.projectile(q.kind)
      let v = simd_length(q.velocity) > 0.1 ? simd_normalize(q.velocity) : forward(yaw: 0)
      let a = yawPitch(of: v)
      let spin: simd_quatf = switch q.kind {
      case .slapshot: simd_quatf(angle: q.age * 40, axis: worldUp)
      case .icicle: simd_quatf(angle: 0, axis: worldUp)
      default: simd_quatf(angle: q.age * 9, axis: SIMD3(1, 0, 0))
      }
      let r = yawRotation(a.yaw) * simd_quatf(angle: a.pitch, axis: SIMD3(1, 0, 0)) * spin
      let p = q.position + q.velocity * tickDuration * alpha
      f.props.append(PropInstance(id: Self.id(.projectile, UInt64(q.id)), mesh: mesh, transform: simd_float4x4(translation: p, rotation: r)))
      if light > 0 { f.lights.append(DynamicLight(position: p, range: 5, color: EffectMapper.color(q.kind), intensity: light)) }
      if puffs, simd_length_squared(q.velocity) > 36, simd_distance_squared(p, camera) < 90 * 90 { f.effects.append(EffectEvent(.puckTrail, at: p, vector: v, color: EffectMapper.color(q.kind), scale: simd_length(q.velocity) / 30)) }
    }

    if let t = Self.airship(s, progress: airshipProgress, time: time) { addShip(t, time: time, to: &f) }
    addDoors(s.doors, camera: camera, scale: scale, to: &f)
  }

  /// There are more than ten thousand doors, so only those are handed over that can be seen: a door inside a building only while its storey is drawn.
  private func addDoors(_ states: [DoorState], camera: SIMD3<Float>, scale: Float, to f: inout RenderFrame) {
    for g in groups where g.drawDistance == .infinity || g.bounds.distance(to: camera) * scale < g.drawDistance {
      let reach = min(g.reach / scale, g.most)
      for i in g.doors where i < states.count && simd_distance_squared(doors[i].position, camera) < reach * reach {
        if states[i].angle == 0, !states[i].broken { f.props += leaves[firstLeaf[i]..<firstLeaf[i + 1]] }
        else { Self.addDoor(doors[i], angle: states[i].angle, broken: states[i].broken, to: &f.props) }
      }
    }
  }

  /// The airship with what turns and shines on it. The places are sockets of its mesh.
  private func addShip(_ ship: simd_float4x4, time: Float, to f: inout RenderFrame) {
    f.props.append(PropInstance(id: Self.id(.airship, 0), mesh: "airship", transform: ship))
    // Turns per second. A blade moves by an eighth of the way to the next one in a sixtieth of a second, so nothing seems to stand or to run backwards.
    let propellers: [(mesh: String, hub: SIMD3<Float>, rate: Float)] = [
      ("airship_propeller", SIMD3(-4.05, 1.7, 3.02), 2.5), ("airship_propeller", SIMD3(4.05, 1.7, 3.02), 2.4), ("airship_propeller_tail", SIMD3(0, 10.9, 34.15), 1.8),
    ]
    for (i, p) in propellers.enumerated() {
      let turn = (time * p.rate).truncatingRemainder(dividingBy: 1) * 2 * .pi
      f.props.append(PropInstance(id: Self.id(.airship, UInt64(1 + i)), mesh: p.mesh, transform: ship * simd_float4x4(translation: p.hub, rotation: simd_quatf(angle: turn, axis: SIMD3(0, 0, 1)))))
    }
    // Lamps under the roof of the cabin, and floodlights on the outriggers that make the name readable at night.
    for z: Float in [-3, 3] { f.lights.append(DynamicLight(position: (ship * SIMD4(0, 2.1, z, 1)).xyz, range: 6, color: SIMD3(1, 0.72, 0.42), intensity: 9)) }
    for (x, z): (Float, Float) in [(-15, -6), (15, -6), (-15, 11), (15, 11)] { f.lights.append(DynamicLight(position: (ship * SIMD4(x, 5.5, z, 1)).xyz, range: 24, color: SIMD3(1, 0.9, 0.76), intensity: 12)) }
    // Beacons on the back and under the belly flash in turn.
    let beat = time.truncatingRemainder(dividingBy: 1.4)
    let beacons: [(place: SIMD3<Float>, start: Float)] = [(SIMD3(0, 18.35, 12), 0), (SIMD3(0, 2.645, -8.4), 0.7)]
    for (i, b) in beacons.enumerated() where beat >= b.start && beat < b.start + 0.13 {
      let t = ship * simd_float4x4(translation: b.place, rotation: simd_quatf(angle: 0, axis: worldUp))
      f.props.append(PropInstance(id: Self.id(.airship, UInt64(8 + i)), mesh: "airship_flash", transform: t))
      f.lights.append(DynamicLight(position: (t * SIMD4(0, i == 0 ? 0.5 : -0.5, 0, 1)).xyz, range: 15, color: SIMD3(1, 0.08, 0.05), intensity: 45))
    }
  }

  /// Trains follow the clock alone. Their headlights shine on the track ahead.
  mutating func addTrains(at seconds: Double, camera: SIMD3<Float>, to f: inout RenderFrame) {
    trains.cars(at: seconds, into: &cars)
    for c in cars {
      var car = PropInstance(id: Self.id(.train, UInt64(c.id)), mesh: trains.mesh(of: c), transform: c.transform)
      car.firstPane = movers.firstPane(of: c)
      f.props.append(car)
      if c.index == 0, simd_distance_squared(c.position, camera) < 90 * 90 {
        // Well ahead and low, so that it falls on the track and not on the train's own windscreen.
        let spot = c.position + forward(yaw: c.yaw) * (c.halfLength + 6) + SIMD3(0, 0.9, 0)
        f.lights.append(DynamicLight(position: spot, range: 13, color: SIMD3(1, 0.93, 0.8), intensity: 60))
      }
    }
  }

  /// Cabs with their doors, the doors of the landings nearby, and the displays. The frames of the landings belong to the building.
  private func addLifts(_ states: [ElevatorState], tick: UInt32, fraction: Float, camera: SIMD3<Float>, to f: inout RenderFrame) {
    for (i, e) in lifts.enumerated() where i < states.count {
      let away = SIMD2(e.position.x - camera.x, e.position.z - camera.z)
      guard simd_length_squared(away) < 70 * 70 else { continue }
      let now = e.pose(states[i], tick: tick, fraction: fraction), rear = now.stop.map { e.stops[$0].rear == true } ?? false
      var n: UInt64 = UInt64(i) << 8
      func put(_ mesh: String, _ t: simd_float4x4) { f.props.append(PropInstance(id: Self.id(.lift, n), mesh: mesh, transform: t)); n += 1 }
      func pair(_ mesh: String, _ t: (simd_float4x4, simd_float4x4)) { put(mesh, t.0); put(mesh, t.1) }
      put("elevator_cab", e.cabTransform(y: now.y))
      f.props[f.props.count - 1].firstPane = movers.firstPane(ofLift: i)
      pair("elevator_door_cab", e.cabDoorTransforms(y: now.y, open: rear ? 0 : now.doors))
      if e.hasRearDoors { pair("elevator_door_cab", e.cabDoorTransforms(y: now.y, open: rear ? now.doors : 0, rear: true)) }
      let close = simd_length_squared(away) < 22 * 22
      for (k, stop) in e.stops.enumerated() where abs(stop.y - camera.y) < 14 {
        n = UInt64(i) << 8 | UInt64(8 + k * 4)
        pair("elevator_door_landing", e.landingDoorTransforms(stop: k, open: now.stop == k ? now.doors : 0))
        // Over the opening of the frame, which stands 1.15 m in front of the cab's middle.
        if close, stop.rear != true, let c = e.stops[now.floor].name.first, e.stops[now.floor].name.count == 1, Self.digits.contains(c) { put("elevator_digit_\(c)", Self.sign(e, y: stop.y + 2.174, z: -1.2366, turned: false)) }
      }
      guard close, abs(now.y - camera.y) < 14 else { continue }
      n = UInt64(i) << 8 | 4
      let name = Array(e.stops[now.floor].name)
      for (k, c) in name.enumerated() where k < 3 && Self.digits.contains(c) { put("elevator_digit_\(c)", Self.sign(e, y: now.y + 2.2475, z: -0.7873, turned: true, x: (Float(name.count - 1) / 2 - Float(k)) * 0.05)) }
      f.lights.append(DynamicLight(position: SIMD3(e.position.x, now.y + e.height - 0.35, e.position.z), range: 3.4, color: SIMD3(1, 0.94, 0.85), intensity: 4))
    }
  }

  /// What the displays can show.
  private static let digits: Set<Character> = Set("0123456789BGLMR").filter { AssetLocator.exists("props/elevator_digit_\($0).hfa") }

  /// A digit in the frame of a lift. Digits are made to be read from the front, those in the cab face its back.
  private static func sign(_ e: ElevatorDef, y: Float, z: Float, turned: Bool, x: Float = 0) -> simd_float4x4 {
    let across = turned ? -x : x
    let p = SIMD3(e.position.x, y, e.position.z) + right(yaw: e.yaw) * across - forward(yaw: e.yaw) * z
    return simd_float4x4(translation: p, rotation: yawRotation(turned ? e.yaw + .pi : e.yaw))
  }

  /// Where the airship is drawn, if there is one. It bobs a little.
  static func airship(_ s: MatchState, progress: Float, time: Float) -> simd_float4x4? {
    guard s.airship.active else { return nil }
    let path = s.airship.end - s.airship.start
    return simd_float4x4(translation: s.airship.start + path * progress + SIMD3(0, 0.6 * sin(time * 0.5), 0), rotation: yawRotation(yawPitch(of: path).yaw))
  }

  private static func projectile(_ k: ItemKind) -> (String, Float) {
    switch k {
    case .slapshot: ("puck", 0)
    case .icicle: ("icicle_shard", 60)
    case .teeCannon: ("shirt_ball", 0)
    case .slushBomb: ("slushBomb", 20)
    case .steamCan: ("steamCan", 0)
    case .squeakyToy: ("squeakyToy", 0)
    case .snowblower: ("slush_ball", 0)
    default: ("pellet", 12)
    }
  }

  /// The leaf model has its hinge at the origin and extends to +X. A positive angle swings it inwards, which is local -Z.
  private static func addDoor(_ d: DoorDef, angle: Float, broken: Bool, to props: inout [PropInstance]) {
    let base = simd_float4x4(translation: d.position, rotation: yawRotation(d.yaw))
    let leaves = d.kind == .double ? 2 : 1
    let leafWidth = d.width / Float(leaves)
    let model = SIMD2<Float>(0.95, d.prefab == "door_glass_double" ? 2.3 : 2.1)
    let scale = SIMD3(leafWidth / model.x, d.height / model.y, 1)
    for i in 0..<leaves {
      let mirrored = i == 1
      var local: simd_float4x4
      if d.kind == .sliding {
        local = simd_float4x4(translation: SIMD3(-d.width / 2 + abs(angle) * d.width * 0.94, 0, 0.06), rotation: simd_quatf(angle: 0, axis: worldUp), scale: scale)
      } else {
        let swing = angle * radians(98)
        local = simd_float4x4(translation: SIMD3(mirrored ? d.width / 2 : -d.width / 2, 0, 0),
                              rotation: simd_quatf(angle: mirrored ? .pi - swing : swing, axis: worldUp), scale: scale)
      }
      props.append(PropInstance(id: id(.door, UInt64(d.id) * 2 + UInt64(i)), mesh: broken ? d.prefab + "_broken" : d.prefab, transform: base * local))
    }
  }
}
