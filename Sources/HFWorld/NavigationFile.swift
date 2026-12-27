import Foundation
import HFCore
import simd

/// Assets/world/nav.hfa, kind `nav`. Arrays hold the structs of NavMesh as rows of 32-bit words, see `write`.
extension NavMesh {
  static let kind = "nav"

  private static func words<T: BitwiseCopyable>(_ b: UnsafeMutableBufferPointer<T>) -> [UInt32] {
    precondition(MemoryLayout<T>.stride % 4 == 0 && MemoryLayout<T>.stride == MemoryLayout<T>.size)
    return Array(UnsafeRawBufferPointer(b).bindMemory(to: UInt32.self))
  }

  func write(to url: URL) throws {
    var w = HFAWriter()
    w.add("polygon", Self.words(polygons), type: "u32", columns: MemoryLayout<NavPolygon>.stride / 4)
    w.add("vertex", Self.words(vertices), type: "f32", columns: 3)
    w.add("link", Self.words(links), type: "u32", columns: 2)
    w.add("jump", Self.words(jumps), type: "f32", columns: 6)
    w.add("cell", Array(cellStart), type: "u32")
    w.add("cell_polygon", Array(cellItems), type: "u32")
    w.add("landmark", Array(bounds), type: "u16", columns: Self.landmarks * 2)
    try w.write(kind: Self.kind, meta: meta, to: url)
  }

  /// Only reads the header, to see what a file was made for.
  static func readMeta(_ url: URL) -> NavMeta? {
    guard let f = try? HFAFile(url: url), f.kind == kind else { return nil }
    return try? f.meta(NavMeta.self)
  }

  convenience init(url: URL) throws {
    let f = try HFAFile(url: url)
    guard f.kind == Self.kind else { throw HFAFile.Failure.badFile("\(url.lastPathComponent) is no navigation file") }
    let m = try f.meta(NavMeta.self)
    func rows<T: BitwiseCopyable>(_ name: String, _: T.Type) throws -> UnsafeBufferPointer<T> {
      let b = try f.bytes(name)
      guard b.count % MemoryLayout<T>.stride == 0 else { throw HFAFile.Failure.badType("\(url.lastPathComponent):\(name)") }
      return b.bindMemory(to: T.self)
    }
    let polygons = try rows("polygon", NavPolygon.self), links = try rows("link", NavLink.self), cells = try rows("cell", UInt32.self), items = try rows("cell_polygon", UInt32.self)
    let vertices = try rows("vertex", NavPoint.self), bounds = try rows("landmark", UInt16.self), jumps = try rows("jump", NavJump.self)
    guard m.version == NavSettings.version, bounds.count == links.count * Self.landmarks * 2, cells.count == m.grid.width * m.grid.height + 1, Int(cells.last ?? 0) == items.count,
          polygons.allSatisfy({ Int($0.firstVertex) + Int($0.vertexCount) <= vertices.count && Int($0.firstLink) + Int($0.linkCount) <= links.count }),
          links.allSatisfy({ Int($0.to) < polygons.count && (!$0.isJump || $0.jump < jumps.count) }), items.allSatisfy({ Int($0) < polygons.count }) else {
      throw HFAFile.Failure.badFile("\(url.lastPathComponent) does not fit together")
    }
    self.init(meta: m, polygons: polygons, vertices: vertices, links: links, jumps: jumps, cellStart: cells, cellItems: items, bounds: bounds)
  }
}

/// Finished tiles from earlier bakes by fingerprint, so that only what changed has to be done again.
struct NavTileCache {
  private static let magic: UInt32 = 0x4E54_4331 &+ UInt32(NavSettings.version)
  var tiles: [UInt64: NavTileMesh] = [:]

  init?(url: URL) {
    guard let d = try? Data(contentsOf: url, options: .alwaysMapped), d.count >= 8 else { return nil }
    var at = 0
    func read<T: BitwiseCopyable>(_: T.Type) -> T? {
      guard at + MemoryLayout<T>.size <= d.count else { return nil }
      defer { at += MemoryLayout<T>.size }
      return d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: T.self) }
    }
    guard read(UInt32.self) == Self.magic, let n = read(UInt32.self) else { return nil }
    for _ in 0..<n {
      guard let key = read(UInt64.self), let polygons = read(UInt32.self), let links = read(UInt32.self), let failures = read(UInt32.self) else { return nil }
      var m = NavTileMesh()
      m.failures = Int(failures)
      m.polygons.reserveCapacity(Int(polygons))
      for _ in 0..<polygons {
        guard let count = read(UInt8.self), let flags = read(UInt8.self), let door = read(Int32.self) else { return nil }
        var p = NavTileMesh.Polygon(vertices: [], edges: [], flags: flags, door: door)
        for _ in 0..<count {
          guard let x = read(Int16.self), let z = read(Int16.self), let y = read(Float.self), let e = read(Int8.self) else { return nil }
          p.vertices.append(.init(x: Int32(x), z: Int32(z), y: y))
          p.edges.append(Int32(e))
        }
        m.polygons.append(p)
      }
      for _ in 0..<links {
        guard let from = read(UInt16.self), let to = read(UInt16.self), let edge = read(UInt8.self), let t0 = read(Float.self), let t1 = read(Float.self) else { return nil }
        m.links.append(.init(from: Int32(from), edge: Int32(edge), to: Int32(to), t0: t0, t1: t1))
      }
      tiles[key] = m
    }
  }

  static func write(_ all: [(UInt64, NavTileMesh)], to url: URL) {
    // Tiles with more polygons than fit in 16 bits do not happen, but if one did, it would simply be made again.
    let all = all.filter { $0.1.polygons.count < 65_536 }
    var d = Data()
    func put<T: BitwiseCopyable>(_ v: T) { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
    put(magic)
    put(UInt32(all.count))
    for (key, m) in all {
      put(key)
      put(UInt32(m.polygons.count))
      put(UInt32(m.links.count))
      put(UInt32(m.failures))
      for p in m.polygons {
        put(UInt8(p.vertices.count))
        put(p.flags)
        put(p.door)
        for i in p.vertices.indices {
          put(Int16(p.vertices[i].x))
          put(Int16(p.vertices[i].z))
          put(p.vertices[i].y)
          put(Int8(p.edges[i]))
        }
      }
      for l in m.links { put(UInt16(l.from)); put(UInt16(l.to)); put(UInt8(l.edge)); put(l.t0); put(l.t1) }
    }
    try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try? d.write(to: url, options: .atomic)
  }
}
