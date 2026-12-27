import Foundation
import HFCore
import simd

/// Where loot can appear.
public struct LootSpot: Sendable {
  /// On the floor.
  public var position: SIMD3<Float>
  public var yaw: Float
  public var kind: LootSpotKind
  /// Share of good loot, from the point of interest around it. 1 is average.
  public var tier: Float
  public var chunk: Int
}

/// The gameplay side of one building or terrain tile. The renderer loads the meshes itself.
public struct LoadedChunk: Sendable {
  public let meta: ChunkMeta
  /// Its doors in CampusWorld.doors, its spots in CampusWorld.lootSpots, its glass in CollisionWorld.panes.
  public let doors: Range<Int>
  public let lootSpots: Range<Int>
  public let panes: Range<Int>
  /// Its lifts in CampusWorld.elevators.
  public let elevators: Range<Int>
}

/// Everything about the campus that the rules need: collision, doors, rooms, loot spots and points of interest.
public final class CampusWorld: @unchecked Sendable {
  public let manifest: CampusManifest
  public let chunks: [LoadedChunk]
  public let collision: CollisionWorld
  /// Numbered from 0 in this order: `doors[i].id == i`, and DoorState.id is the same number.
  public let doors: [DoorDef]
  public let lootSpots: [LootSpot]
  /// Finds doors by place: `doorGrid.visit(near:radius:) { index in }`.
  public let doorGrid: SpatialGrid
  /// Numbered from 0 like the doors. MatchState.elevators has the same order.
  public let elevators: [ElevatorDef]
  public var pois: [PointOfInterest] { manifest.pois }
  /// Where the trains are, now and at any other time.
  public var trains: TrainSchedule { collision.movers.trains }
  /// Files that were missing or broken, for tools.
  public let problems: [String]

  public enum Failure: Error, CustomStringConvertible {
    case noManifest(String), noChunks
    public var description: String {
      switch self {
      case .noManifest(let s): "Assets/world/campus.json could not be read: \(s)"
      case .noChunks: "none of the world's chunks could be read"
      }
    }
  }

  /// What one chunk contributes before everything is numbered and merged.
  struct Parts: Sendable {
    var meta: ChunkMeta
    var geometry = CollisionBuilder()
    /// position and yaw, kind
    var loot: [(SIMD4<Float>, UInt8)] = []
    /// Nine numbers for every flight of steps, see Steps.swift.
    var flights: [Float] = []
    var problems: [String] = []
  }

  /// root is the folder that contains Assets.
  public convenience init(root: URL) throws {
    let assets = root.appending(path: "Assets")
    let manifest: CampusManifest
    do {
      manifest = try JSONDecoder().decode(CampusManifest.self, from: Data(contentsOf: assets.appending(path: "world/campus.json")))
    } catch { throw Failure.noManifest("\(error)") }

    let props = PropShapes(folder: assets.appending(path: "props"))
    let slots = UnsafeMutableBufferPointer<Parts?>.allocate(capacity: manifest.chunks.count)
    slots.initialize(repeating: nil)
    defer { slots.deinitialize(); slots.deallocate() }
    nonisolated(unsafe) let out = slots
    let failures = Problems()
    DispatchQueue.concurrentPerform(iterations: manifest.chunks.count) { i in
      let id = manifest.chunks[i]
      do {
        out[i] = try Self.load(assets.appending(path: "world/chunks/\(id).hfa"), props: props)
      } catch { failures.add("chunk \(id): \(error)") }
    }
    let parts = slots.compactMap { $0 }
    let problems = failures.all + parts.flatMap(\.problems) + props.problems
    for p in problems { log.warning("world: \(p, privacy: .public)") }
    guard !parts.isEmpty else { throw Failure.noChunks }
    self.init(manifest: manifest, parts: parts, problems: problems, bodies: { l in
      // The collision box of its mesh.
      guard let b = props.shape(l.mesh).boxes.max(by: { $0.half.z < $1.half.z }) else { return TrainSchedule.body(l.line) }
      return (b.half.x, b.center.y - b.half.y, b.center.y + b.half.y)
    }, glass: { props.shape($0).panes })
  }

  init(manifest: CampusManifest, parts: [Parts], problems: [String] = [], bodies: (TrainLine) -> (halfWidth: Float, bottom: Float, top: Float) = { TrainSchedule.body($0.line) },
       glass: (String) -> [GlassPane] = { _ in [] }) {
    var all = CollisionBuilder(), chunks: [LoadedChunk] = [], spots: [LootSpot] = [], rooms: [AABB] = [], lifts: [ElevatorDef] = [], steps = Steps()
    all.boxes.reserveCapacity(parts.reduce(0) { $0 + $1.geometry.boxes.count })
    all.triangles.reserveCapacity(parts.reduce(0) { $0 + $1.geometry.triangles.count })
    for (index, p) in parts.enumerated() {
      var g = p.geometry
      for i in g.boxes.indices { g.boxes[i].owner = UInt32(index) }
      for i in g.triangles.indices { g.triangles[i].owner = UInt32(index) }
      let firstDoor = all.doors.count, firstSpot = spots.count, firstPane = all.panes.count, firstLift = lifts.count
      g.doors = p.meta.doors ?? []
      all.append(g)
      for (v, k) in p.loot {
        let at = SIMD3(v.x, v.y, v.z)
        spots.append(LootSpot(position: at, yaw: v.w, kind: LootSpotKind(rawValue: k) ?? .floor, tier: manifest.lootTier(at: at), chunk: index))
      }
      rooms += (p.meta.rooms ?? []).map(\.bounds)
      let bad = steps.add(p.flights)
      if bad > 0 { log.warning("world: \(p.meta.id, privacy: .public): \(bad) flights of steps make no sense") }
      for var e in p.meta.elevators ?? [] {
        guard e.isUsable else { log.warning("world: \(p.meta.id, privacy: .public): lift \(e.name, privacy: .public) makes no sense"); continue }
        e.id = lifts.count
        lifts.append(e)
      }
      chunks.append(LoadedChunk(meta: p.meta, doors: firstDoor..<all.doors.count, lootSpots: firstSpot..<spots.count, panes: firstPane..<all.panes.count, elevators: firstLift..<lifts.count))
    }
    for i in all.doors.indices { all.doors[i].id = i }
    self.manifest = manifest
    self.chunks = chunks
    self.problems = problems
    doors = all.doors
    lootSpots = spots
    var grid = SpatialGrid()
    grid.rebuild(all.doors.count) { all.doors[$0].position }
    doorGrid = grid
    let schedule = TrainSchedule(manifest.trains ?? [], body: bodies)
    all.movers = schedule.stretches() + Movers.space(lifts)
    elevators = lifts
    collision = CollisionWorld(all, trains: schedule, elevators: lifts, glass: glass)
    collision.playBounds = manifest.playBounds
    collision.indoor = IndoorIndex(volumes: rooms)
    collision.steps = steps
  }

  private static func load(_ url: URL, props: PropShapes) throws -> Parts {
    let f = try HFAFile(url: url)
    var p = Parts(meta: try f.meta(ChunkMeta.self))
    func tag(_ t: UInt8) -> SurfaceTag { SurfaceTag(rawValue: t) ?? .concrete }

    if f.has("col_box") {
      let v = try f.array("col_box", as: Float.self), t = f.has("col_box_tag") ? try f.array("col_box_tag", as: UInt8.self) : nil
      p.geometry.boxes.reserveCapacity(v.count / 10)
      for i in 0..<v.count / 10 {
        let b = v[i * 10..<i * 10 + 10], o = b.startIndex
        let q = simd_quatf(ix: b[o + 6], iy: b[o + 7], iz: b[o + 8], r: b[o + 9])
        guard q.length > 0.5 else { p.problems.append("\(p.meta.id): box \(i) has no rotation"); continue }
        p.geometry.addBox(center: SIMD3(b[o], b[o + 1], b[o + 2]), half: SIMD3(b[o + 3], b[o + 4], b[o + 5]), rotation: q.normalized,
                          surface: tag(t.flatMap { i < $0.count ? $0[i] : nil } ?? 0))
      }
    }
    if f.has("col_tri") {
      let v = try f.array("col_tri", as: Float.self), t = f.has("col_tri_tag") ? try f.array("col_tri_tag", as: UInt8.self) : nil
      p.geometry.panes = try GlassPane.list(f)
      let pane = f.has("col_pane") ? try f.array("col_pane", as: UInt32.self) : nil, last = p.geometry.panes.count
      p.geometry.triangles.reserveCapacity(v.count / 9)
      for i in 0..<v.count / 9 {
        let o = i * 9
        p.geometry.addTriangle(SIMD3(v[o], v[o + 1], v[o + 2]), SIMD3(v[o + 3], v[o + 4], v[o + 5]), SIMD3(v[o + 6], v[o + 7], v[o + 8]),
                               surface: tag(t.flatMap { i < $0.count ? $0[i] : nil } ?? 0), pane: pane.flatMap { i < $0.count && $0[i] > 0 && $0[i] <= last ? Int($0[i]) - 1 : nil })
      }
    }
    if f.has("flight") { p.flights = Array(try f.array("flight", as: Float.self)) }
    if f.has("inst_transform"), f.has("inst_prefab") {
      let m = try f.array("inst_transform", as: Float.self), k = try f.array("inst_prefab", as: UInt16.self)
      let shapes = p.meta.prefabs.map(props.shape)
      for i in 0..<min(m.count / 12, k.count) where Int(k[i]) < shapes.count {
        let o = i * 12
        let x = SIMD3(m[o], m[o + 4], m[o + 8]), y = SIMD3(m[o + 1], m[o + 5], m[o + 9]), z = SIMD3(m[o + 2], m[o + 6], m[o + 10])
        let t = SIMD3(m[o + 3], m[o + 7], m[o + 11])
        // The glass of the props is numbered after the chunk's own, in the order of the instances. WorldLoader does the same for the picture.
        for g in shapes[Int(k[i])].panes { p.geometry.addPane(g.placed(x, y, z, t)) }
        for b in shapes[Int(k[i])].boxes {
          let a = right(yaw: b.yaw), c = -forward(yaw: b.yaw)
          func world(_ v: SIMD3<Float>) -> SIMD3<Float> { x * v.x + y * v.y + z * v.z }
          p.geometry.addBox(center: t + world(b.center), x: world(a * b.half.x), y: world(SIMD3(0, b.half.y, 0)), z: world(c * b.half.z),
                            surface: b.surface ?? .plastic)
        }
      }
    }
    if f.has("loot") {
      let v = try f.array("loot", as: Float.self), k = f.has("loot_kind") ? try f.array("loot_kind", as: UInt8.self) : nil
      for i in 0..<v.count / 4 {
        p.loot.append((SIMD4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]), k.flatMap { i < $0.count ? $0[i] : nil } ?? 0))
      }
    }
    return p
  }
}

extension CampusManifest {
  /// Share of good loot at a place: that of the smallest point of interest around it.
  public func lootTier(at p: SIMD3<Float>) -> Float {
    pois.filter { simd_distance(SIMD2($0.center.x, $0.center.z), SIMD2(p.x, p.z)) <= $0.radius }.min { $0.radius < $1.radius }?.lootTier ?? 0.8
  }
}

/// Collision boxes and glass of the prefabs, read once each from Assets/props.
private final class PropShapes: @unchecked Sendable {
  struct Shape { var boxes: [CollisionBox] = []; var panes: [GlassPane] = [] }
  private let folder: URL
  private let lock = NSLock()
  private var known: [String: Shape] = [:]
  private(set) var problems: [String] = []
  init(folder: URL) { self.folder = folder }

  func shape(_ name: String) -> Shape {
    lock.withLock {
      if let s = known[name] { return s }
      var s = Shape()
      do {
        let f = try HFAFile(url: folder.appending(path: "\(name).hfa"))
        s = Shape(boxes: try f.meta(MeshMeta.self).collision ?? [], panes: try GlassPane.list(f))
      } catch { problems.append("prop \(name): \(error)") }
      known[name] = s
      return s
    }
  }
}

private final class Problems: @unchecked Sendable {
  private let lock = NSLock()
  private(set) var all: [String] = []
  func add(_ s: String) { lock.withLock { all.append(s) } }
}
