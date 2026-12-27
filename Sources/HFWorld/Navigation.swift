import Foundation
import HFCore
import os
import simd

/// What is known about a place somebody stands on.
public struct NavPlace: Sendable {
  public var position: SIMD3<Float>
  /// Under a roof with walls around.
  public var indoor: Bool
  /// Nothing above it.
  public var open: Bool
  /// There is only room to crouch.
  public var crouch: Bool
  public var water: Bool
  public var ice: Bool
  /// A train may come.
  public var track: Bool
  /// It can be reached on foot from most of the campus, and one can get away from it again.
  public var connected: Bool
  /// One gets from here to the rest of the campus, be it over the edge of a roof.
  public var leads: Bool
  /// Index of the door whose opening this is, or -1.
  public var door: Int32
}

/// Ways on foot through the campus, from Assets/world/nav.hfa.
///
/// Safe to use from any thread. When the file is missing or was made for another version of the world, small worlds are baked
/// at once, and the campus uses the old file with a warning or bakes one that is kept in the user's cache.
public final class NavWorld: @unchecked Sendable {
  public enum Source: Sendable, Equatable { case file, cached, baked, stale, none }

  public let source: Source
  let world: CampusWorld
  let mesh: NavMesh
  private let lock = OSAllocatedUnfairLock()
  private var spare: [NavScratch] = []
  /// How much room open doors leave, two entries for each, -1 for what nobody asked about yet.
  let rooms = OSAllocatedUnfairLock(initialState: [Float]())

  /// Worlds of up to this many tiles are baked when there is no file for them.
  static let smallWorld = 200

  public convenience init(world: CampusWorld) throws { try self.init(world: world, file: AssetLocator.asset("world/nav.hfa")) }

  public init(world: CampusWorld, file: URL) throws {
    self.world = world
    let prints = NavBaker.fingerprints(world.collision, features: NavFeatures(world: world), settings: NavSettings()), mark = String(prints.world, radix: 16)
    if NavMesh.readMeta(file)?.fingerprint == mark, let m = try? NavMesh(url: file) { m.matchDoors(world); mesh = m; source = .file; return }
    let kept = AssetLocator.support.appending(path: "nav/\(mark).hfa")
    if let m = try? NavMesh(url: kept), m.meta.fingerprint == mark { m.matchDoors(world); mesh = m; source = .cached; return }
    if prints.tiles.count > Self.smallWorld, let m = try? NavMesh(url: file) {
      log.warning("navigation: Assets/world/nav.hfa was made for another version of the world. Run hf-tool nav bake.")
      m.matchDoors(world)
      mesh = m
      source = .stale
      return
    }
    log.warning("navigation: no file for this world, baking one now. Run hf-tool nav bake for the campus.")
    var r = NavBaker.Report()
    let m = NavBaker.bake(world, report: &r)
    mesh = m
    source = .baked
    Self.keep(m, at: kept)
  }

  init(world: CampusWorld, mesh: NavMesh, source: Source) { self.world = world; self.mesh = mesh; self.source = source }

  /// Keeps the few newest meshes that were made at load.
  private static func keep(_ m: NavMesh, at url: URL) {
    let fm = FileManager.default, folder = url.deletingLastPathComponent()
    try? m.write(to: url)
    let files = (try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    func date(_ u: URL) -> Date { (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast }
    for old in files.sorted(by: { date($0) > date($1) }).dropFirst(6) { try? fm.removeItem(at: old) }
  }

  private func withScratch<T>(_ body: (NavScratch) -> T) -> T {
    let s = lock.withLock { spare.popLast() } ?? NavScratch(links: mesh.links.count)
    defer { lock.withLock { spare.append(s) } }
    return body(s)
  }

  // MARK: Places

  func standing(_ p: SIMD3<Float>, reach: Float = 2, connected: Bool = false) -> (polygon: Int, point: SIMD3<Float>)? {
    let main = mesh.meta.main
    return mesh.locate(p, reach: reach, above: 1.0, below: 2.5) { !connected || $0.part == main }
  }

  /// The nearest place to stand, within `reach` metres. With `connected`, only places that belong to the campus.
  public func nearest(_ p: SIMD3<Float>, reach: Float = 3, connected: Bool = true) -> SIMD3<Float>? { standing(p, reach: reach, connected: connected)?.point }

  public func place(at p: SIMD3<Float>, reach: Float = 1) -> NavPlace? {
    guard let l = standing(p, reach: reach) else { return nil }
    let q = mesh.polygons[l.polygon], f = q.flags
    return NavPlace(position: l.point, indoor: f & NavPolygon.indoor != 0, open: f & NavPolygon.open != 0, crouch: f & NavPolygon.crouch != 0, water: f & NavPolygon.water != 0, ice: f & NavPolygon.ice != 0, track: f & NavPolygon.track != 0,
                    connected: q.part == mesh.meta.main, leads: f & NavPolygon.toMain != 0, door: q.door)
  }

  /// Can somebody at `from` get to `to`?
  public func canReach(from: SIMD3<Float>, to: SIMD3<Float>) -> Bool {
    guard let a = standing(from), let b = standing(to, reach: 1) else { return false }
    return canReach(a.polygon, b.polygon)
  }

  func canReach(_ a: Int, _ b: Int) -> Bool {
    let p = mesh.polygons[a], q = mesh.polygons[b]
    if p.part == q.part { return true }
    if p.flags & NavPolygon.toMain != 0, q.flags & NavPolygon.fromMain != 0 { return true }
    guard p.flags & NavPolygon.fromMain != 0 || q.flags & NavPolygon.toMain != 0 else { return false }
    var o = NavOptions()
    o.effort = 2000
    return withScratch { mesh.search(from: mesh.polygons[a].center, a, to: mesh.polygons[b].center, b, o, $0) }
  }

  /// A place to stand within a radius that belongs to the campus, or nil when there is none.
  public func randomPoint(near: SIMD3<Float>, radius: Float, using g: inout SeededRandom) -> SIMD3<Float>? {
    let main = mesh.meta.main
    for k in 0..<16 {
      let a = g.float(0, 2 * .pi), r = radius * g.float().squareRoot()
      let p = SIMD3(near.x + sin(a) * r, near.y, near.z + cos(a) * r)
      // Exactly there at first, and later the nearest place to it.
      guard let l = mesh.locate(p, reach: k < 8 ? 0.05 : max(1, radius * 0.25), above: 2, below: 3, where: { $0.part == main && $0.flags & NavPolygon.crouch == 0 }) else { continue }
      if simd_distance(SIMD2(l.point.x, l.point.z), SIMD2(near.x, near.z)) <= radius + 0.5 { return l.point }
    }
    return nil
  }

  // MARK: Ways

  /// Corners to walk to, ending at `to`. nil when there is no way.
  public func path(from: SIMD3<Float>, to: SIMD3<Float>) -> [SIMD3<Float>]? {
    guard let r = route(from: from, to: to), r.complete else { return nil }
    return r.steps.map(\.position)
  }

  /// The whole way with its doors and jumps. nil when somebody at `from` does not stand anywhere, or there is no ground at `to`.
  /// When it cannot be found, `complete` is false and the way leads to the place nearest to it that could be reached.
  public func route(from: SIMD3<Float>, to: SIMD3<Float>, options: NavOptions = NavOptions()) -> NavPath? {
    guard let a = standing(from) ?? standing(from, reach: 6), let b = standing(to, reach: 1.5) else { return nil }
    return withScratch { s in
      let found = mesh.search(from: a.point, a.polygon, to: b.point, b.polygon, options, s)
      var p = NavPath()
      p.complete = found
      let end = found ? b.point : s.chain.last.map { mesh.landing(Int($0)) } ?? a.point
      mesh.corners(from: a.point, a.polygon, to: end, chain: s.chain, into: &p)
      return p
    }
  }

  /// Metres on foot at least, from precomputed distances to a few places. Cheap, and usually close to the truth.
  public func distance(from: SIMD3<Float>, to: SIMD3<Float>) -> Float? {
    guard let a = standing(from), let b = standing(to, reach: 1.5) else { return nil }
    guard canReach(a.polygon, b.polygon) else { return nil }
    return distance(a, b)
  }

  func distance(_ a: (polygon: Int, point: SIMD3<Float>), _ b: (polygon: Int, point: SIMD3<Float>)) -> Float {
    let p = mesh.polygons[a.polygon], q = mesh.polygons[b.polygon]
    var best = simd_distance(a.point, b.point)
    if a.polygon == b.polygon || p.linkCount == 0 || q.linkCount == 0 { return best }
    // From the first passage out of a to the first one out of b, both ways of using the landmarks.
    var af = SIMD8<Float>(repeating: 0), at = SIMD8<Float>(repeating: .infinity), bf = SIMD8<Float>(repeating: .infinity), bt = SIMD8<Float>(repeating: 0)
    for i in Int(p.firstLink)..<Int(p.firstLink) + Int(p.linkCount) {
      let d = simd_distance(a.point, mesh.middle[i].simd)
      at = simd_min(at, SIMD8<Float>(mesh.to(i)) * NavMesh.unit + d)
      af = simd_max(af, SIMD8<Float>(mesh.from(i)) * NavMesh.unit - d)
    }
    for i in Int(q.firstLink)..<Int(q.firstLink) + Int(q.linkCount) {
      let d = simd_distance(b.point, mesh.middle[i].simd)
      bf = simd_min(bf, SIMD8<Float>(mesh.from(i)) * NavMesh.unit + d)
      bt = simd_max(bt, SIMD8<Float>(mesh.to(i)) * NavMesh.unit - d)
    }
    let x = simd_max(bf - af, at - bt)
    for k in 0..<8 where x[k].isFinite && x[k] < 5000 { best = max(best, x[k]) }
    return best
  }

  /// Straight over the ground from a to b, without leaving it, passing a door or jumping. a may be `slack` metres next to it, as somebody who leans against a wall is.
  public func isStraight(from: SIMD3<Float>, to: SIMD3<Float>, slack: Float = 0.6) -> Bool {
    guard let a = standing(from, reach: 0.6), simd_distance_squared(SIMD2(a.point.x, a.point.z), SIMD2(from.x, from.z)) <= slack * slack else { return false }
    return mesh.walk(a.point, a.polygon, to).t >= 1
  }

  /// How far one can walk straight towards b before something is in the way, as a point on the ground.
  public func walkTowards(_ b: SIMD3<Float>, from: SIMD3<Float>) -> SIMD3<Float>? {
    guard let a = standing(from, reach: 0.8) else { return nil }
    let w = mesh.walk(a.point, a.polygon, b), p = a.point + (b - a.point) * max(0, w.t - 0.02)
    let q = mesh.polygons[w.polygon]
    return SIMD3(p.x, q.height(p.x, p.z), p.z)
  }
}

extension NavWorld {
  public struct Stats: Sendable {
    public var source: Source
    public var polygons, links, jumps, parts: Int
    public var mainArea: Float
    public var fingerprint: String
  }
  public var stats: Stats {
    var a: Float = 0
    for q in mesh.polygons where q.part == mesh.meta.main { a += q.area }
    return Stats(source: source, polygons: mesh.polygons.count, links: mesh.links.count, jumps: mesh.jumps.count, parts: mesh.meta.parts, mainArea: a, fingerprint: mesh.meta.fingerprint)
  }
}
