import Foundation
import HFCore
import HFSim
import HFWorld
import HFUI
import simd

extension EnvironmentState {
  init(season: Season, dayTime: DayTime) {
    self.init()
    switch season {
    case .autumn: (dayOfYear, foliage, snowCover, snowfall, cloudCover) = (292, 1, 0, 0, 0.3)
    case .winter: (dayOfYear, foliage, snowCover, snowfall, cloudCover) = (358, 0, 0.35, 0, 0.4)
    case .snowDay: (dayOfYear, foliage, snowCover, snowfall, cloudCover) = (20, 0, 1, 0.6, 0.85)
    }
    // Hours are local time; the sun sets much earlier in the winter presets.
    let winter = season != .autumn
    switch dayTime {
    case .morning: timeOfDay = winter ? 8.6 : 8.4
    case .afternoon: timeOfDay = winter ? 12.4 : 13.5
    case .goldenHour: timeOfDay = winter ? 15.5 : 16.9
    case .night: timeOfDay = 21.5
    }
  }
}

extension Rarity {
  /// Linear RGB glow for items in the world.
  var glow: SIMD3<Float> {
    switch self {
    case .freshman: SIMD3(0.35, 0.38, 0.42)
    case .sophomore: SIMD3(0.10, 0.55, 0.22)
    case .junior: SIMD3(0.07, 0.30, 0.95)
    case .senior: SIMD3(0.48, 0.12, 0.90)
    case .legend: SIMD3(1.00, 0.46, 0.06)
    }
  }
}

/// Finds the room or outdoor place that contains a point.
struct PlaceFinder {
  private struct Entry { var room: RoomDef; var name: String; var volume: Float }
  private var cells: [SIMD2<Int32>: [Entry]] = [:]
  private let pois: [PointOfInterest]
  /// Buildings that can be entered, for stairs and corners that belong to no room.
  private let buildings: [(name: String, bounds: AABB)]
  private static let cell: Float = 16
  private var shown: String?
  private var other: (name: String?, seconds: Float) = (nil, 0)

  init(manifest: CampusManifest, chunks: [ChunkMeta]) {
    pois = manifest.pois
    buildings = chunks.filter { $0.enterable == true && !$0.name.isEmpty }.map { ($0.name, $0.bounds) }
    for c in chunks {
      for r in c.rooms ?? [] {
        let e = r.bounds.max - r.bounds.min
        let entry = Entry(room: r, name: r.name.isEmpty ? c.name : "\(c.name) · \(r.name)", volume: e.x * e.y * e.z)
        let lo = SIMD2<Int32>(Int32((r.bounds.min.x / Self.cell).rounded(.down)), Int32((r.bounds.min.z / Self.cell).rounded(.down)))
        let hi = SIMD2<Int32>(Int32((r.bounds.max.x / Self.cell).rounded(.down)), Int32((r.bounds.max.z / Self.cell).rounded(.down)))
        guard lo.x <= hi.x, lo.y <= hi.y else { continue }
        for x in lo.x...hi.x { for z in lo.y...hi.y { cells[SIMD2(x, z), default: []].append(entry) } }
      }
    }
  }

  /// Where somebody is who moves. Changes only when they have been in the new place for a moment, so that names do not flicker in passing.
  mutating func name(at p: SIMD3<Float>, indoors: @autoclosure () -> Bool, dt: Float) -> String? {
    let n = name(at: p, indoors: indoors())
    if n == shown { other = (nil, 0); return shown }
    other = n == other.name ? (n, other.seconds + dt) : (n, 0)
    if other.seconds > 0.6 || shown == nil { shown = n; other = (nil, 0) }
    return shown
  }

  func name(at p: SIMD3<Float>, indoors: @autoclosure () -> Bool = false) -> String? {
    let key = SIMD2<Int32>(Int32((p.x / Self.cell).rounded(.down)), Int32((p.z / Self.cell).rounded(.down)))
    let q = p + SIMD3(0, 0.5, 0)
    if let room = cells[key]?.filter({ $0.room.contains(q) }).min(by: { $0.volume < $1.volume }) { return room.name }
    let around = buildings.filter { b in let lo = b.bounds.min, hi = b.bounds.max; return q.x > lo.x && q.y > lo.y && q.z > lo.z && q.x < hi.x && q.y < hi.y && q.z < hi.z }
    if !around.isEmpty, indoors() {
      func size(_ b: AABB) -> Float { let e = b.max - b.min; return e.x * e.y * e.z }
      return around.min { size($0.bounds) < size($1.bounds) }?.name
    }
    return pois.filter { simd_distance(SIMD2($0.center.x, $0.center.z), SIMD2(p.x, p.z)) < $0.radius }.min { $0.radius < $1.radius }?.name
  }
}

enum EffectMapper {
  /// Light over a supply crate.
  static let supplies = SIMD3<Float>(1, 0.62, 0.18)

  /// Tint of an item's frost and trails.
  static func color(_ k: ItemKind) -> SIMD3<Float> {
    switch k {
    case .slapshot, .hockeyStick: SIMD3(1.0, 0.25, 0.22)
    case .teeCannon: SIMD3(1.0, 0.72, 0.30)
    case .snowblower, .slushBomb: SIMD3(0.85, 0.93, 1.0)
    default: SIMD3(0.45, 0.80, 1.0)
    }
  }

  /// position returns where a player is, for effects that are attached to somebody, and muzzle where their weapon ends in this frame.
  static func effects(for e: GameEvent, position: (PlayerID) -> SIMD3<Float>?, muzzle: (PlayerID) -> SIMD3<Float>?) -> [EffectEvent] {
    let chest = SIMD3<Float>(0, 1.1, 0)
    /// The simulation only knows roughly where the weapon is.
    func start(_ id: PlayerID, _ p: SIMD3<Float>) -> SIMD3<Float> { muzzle(id).flatMap { simd_distance($0, p) < 1.5 ? $0 : nil } ?? p }
    switch e {
    case .shot(let id, let kind, let origin, let direction):
      return [EffectEvent(.muzzleFlash, at: start(id, origin), vector: direction, color: color(kind), scale: kind == .icicle || kind == .teeCannon ? 1.6 : 1)]
    case .tracer(let id, let kind, let from, let end): return [EffectEvent(.tracer, at: start(id, from), vector: end, color: color(kind))]
    case .impact(let p, let n, let surface, let kind):
      return [EffectEvent(kind == .icicle ? .iceShards : .impact, at: p, vector: n, color: color(kind), scale: kind == .snowblower ? 0.7 : 1, surface: surface)]
    // Of glass with a number the renderer knows whether it stood in a frame, unless it was that of a train or a lift.
    case .glassBroken(let pane, let p, let n, let size): return [EffectEvent(.glassBreak, at: p, vector: n, scale: size, surface: pane == CollisionWorld.noPane ? .glass : .metal)]
    case .damage(_, _, let amount, let armorHit, _, let p):
      return [EffectEvent(.snowBurst, at: p, color: armorHit ? SIMD3(0.4, 0.7, 1) : SIMD3(1, 1, 1), scale: 0.4 + min(amount, 80) / 80)]
    case .eliminated(let id, _, _, _): return position(id).map { [EffectEvent(.elimination, at: $0 + chest)] } ?? []
    case .explosion(let p, let kind, let r): return [EffectEvent(kind == .steamCan ? .smoke : .explosion, at: p, color: color(kind), scale: r)]
    case .pickup(let id, let stack): return position(id).map { [EffectEvent(.pickup, at: $0 + chest * 0.6, color: stack.rarity.glow)] } ?? []
    case .containerOpened(_, let p): return [EffectEvent(.containerOpen, at: p + SIMD3(0, 0.8, 0), color: SIMD3(1, 0.75, 0.35))]
    case .landed(let id, let speed, let surface):
      return speed < 3 ? [] : position(id).map { [EffectEvent(.landingPuff, at: $0, scale: min(speed / 8, 2), surface: surface)] } ?? []
    case .footstep(_, let p, let surface, let loud):
      return loud && [.snow, .dirt, .grass].contains(surface) ? [EffectEvent(.footstepPuff, at: p, surface: surface)] : []
    case .used(let id, _): return position(id).map { [EffectEvent(.heal, at: $0 + chest, color: SIMD3(0.4, 1, 0.55))] } ?? []
    case .armorBroken(let id): return position(id).map { [EffectEvent(.armorBreak, at: $0 + chest, color: SIMD3(0.4, 0.7, 1))] } ?? []
    case .gliderOpened(let id): return position(id).map { [EffectEvent(.gliderDeploy, at: $0 + SIMD3(0, 2.5, 0))] } ?? []
    case .supplyIncoming(_, let p): return [EffectEvent(.supplyBeacon, at: p, color: supplies)]
    case .supplyLanded(_, let p): return [EffectEvent(.landingPuff, at: p, scale: 2)]
    case .victory(let id): return position(id).map { [EffectEvent(.confetti, at: $0 + SIMD3(0, 3, 0), scale: 2)] } ?? []
    default: return []
    }
  }
}
