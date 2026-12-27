import CoreGraphics
import CoreText
import Foundation
import HFCore
import HFSim
import HFWorld
import ImageIO
import UniformTypeIdentifiers
import os
import simd

/// Makes and checks the navigation mesh.
enum NavCommands {
  static let help = """
    nav bake [--world campus|test] [--out file] [--fresh]          make Assets/world/nav.hfa; only what changed is done again
        nav report [--world ...] [--building id,id] [--json file]      rooms, loot spots and doors that cannot be reached on foot
        nav traps [--list 60]                                          places under the open sky from where nobody gets away
        nav escape [--places file] [--all]                             tries to get away from the traps with the real movement; the file has lines like those of check-world
        nav holes [--list 60]                                          places without a floor, where somebody can walk out of the world
        nav doors [--list] [--below 0.5]                               doors whose open leaf leaves little room to pass on one side or on both
        nav plot out.png [--world ...] [--building id [--floor n]] [--box x0,z0,x1,z1[,y0,y1]] [--path "x y z / x y z"] [--scale 8]
        nav walk [--world ...] [--seeds 2] [--minutes 10] [--list 40]  forty bots run errands with the real movement; lists where they get caught
    nav path "x y z / x y z" [--world ...]                         one route, step by step
        nav bench [--world ...] [--count 300]                          times and quality of random routes
    """

  static var asset: URL { projectRoot.appending(path: "Assets/world/nav.hfa") }
  static var cache: URL { projectRoot.appending(path: "build/nav-tiles.cache") }

  static func run(_ args: [String]) throws {
    let o = Options(args.dropFirst(2)), name = o.string("world", "campus")
    switch args.dropFirst().first {
    case "bake":
      let world = try loadWorld(name), out = o.has("out") ? URL(fileURLWithPath: o.string("out", "")) : asset
      guard name == "campus" || o.has("out") else { throw Complaint("give --out for a world other than the campus") }
      let r = try NavBaker.bake(world, to: out, cache: o.has("fresh") ? nil : name == "campus" ? cache : nil) { print("  \($0)") }
      let size = (try? FileManager.default.attributesOfItem(atPath: out.path)[.size] as? Int) ?? 0
      print("\(out.path): \(size / 1_000_000) MB, \(r.polygons) polygons, \(r.links) passages, \(r.jumps) jumps, \(r.parts) separate parts")
      print(String(format: "%.0f m2 connected of %.0f m2 (%.1f%%); %d tiles, %d of them from the cache; %d regions failed", r.mainArea, r.area, 100 * r.mainArea / max(r.area, 1), r.tiles, r.reused, r.failures))
    case "report":
      let nav = try load(name, o), only = o.has("building") ? Set(o.string("building", "").split(separator: ",").map(String.init)) : nil
      let r = nav.nav.report(buildings: only)
      if o.has("json") {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        try e.encode(r).write(to: URL(fileURLWithPath: o.string("json", "nav-report.json")), options: .atomic)
      }
      print(r.text)
    case "doors":
      let w = try loadWorld(name), t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
      var one = 0, both: [Int] = [], longest: UInt64 = 0
      for i in w.doors.indices {
        let t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let a = w.roomPastLeaf(door: i, side: 1), b = w.roomPastLeaf(door: i, side: -1)
        longest = max(longest, clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t)
        guard min(a, b) < o.float("below", 0.5) else { continue }
        let d = w.doors[i], id = w.chunks.first { $0.doors.contains(i) }?.meta.id ?? "?", swing = w.onlySwing(door: i)
        if swing != 0 { one += 1 } else { both.append(i) }
        if o.has("list") || swing == 0 { print(String(format: "%@ door %d %@ at %.1f %.1f %.1f: room past the leaf inwards %.0f%%, outwards %.0f%%", id, i, "\(d.kind)", d.position.x, d.position.y, d.position.z, 100 * a, 100 * b)) }
      }
      print(String(format: "%d doors, %d of them open to one side only, %d leave no room on either side; %.2f s, longest %.2f ms", w.doors.count, one, both.count, Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t) * 1e-9, Double(longest) * 1e-6))
    case "traps":
      let n = try load(name, o), t = n.nav.traps
      print("\(t.count) places under the open sky from where nobody gets away, \(Int(t.reduce(0) { $0 + $1.area })) m2")
      for p in t.prefix(o.int("list", 60)) {
        let near = n.world.chunks.min { simd_distance(SIMD2($0.meta.bounds.center.x, $0.meta.bounds.center.z), SIMD2(p.position.x, p.position.z)) < simd_distance(SIMD2($1.meta.bounds.center.x, $1.meta.bounds.center.z), SIMD2(p.position.x, p.position.z)) }
        print(String(format: "  %6.0f m2 at %7.1f %5.1f %7.1f  %@", p.area, p.position.x, p.position.y, p.position.z, near?.meta.id ?? ""))
      }
    case "escape": try escape(o, name)
    case "holes":
      let n = try load(name, o), t = ContinuousClock.now, holes = n.nav.holes
      print("\(holes.count) places where somebody can walk out of the world, found in \(ContinuousClock.now - t)")
      for p in holes.prefix(o.int("list", 60)) {
        let inside = n.world.chunks.filter { $0.meta.bounds.min.x < p.position.x && $0.meta.bounds.max.x > p.position.x && $0.meta.bounds.min.z < p.position.z && $0.meta.bounds.max.z > p.position.z }
        print(String(format: "  %5.1f m wide at %7.1f %5.1f %7.1f  ", p.length, p.position.x, p.position.y, p.position.z) + inside.map(\.meta.id).joined(separator: ", "))
      }
    case "plot": try plot(args.dropFirst(2).first ?? "nav.png", o, name)
    case "path":
      let n = try load(name, o), (a, b) = try points(args.dropFirst(2).first ?? "")
      let t = ContinuousClock.now
      guard let r = n.nav.route(from: a, to: b) else { print("there is no ground at one of the ends"); return }
      print("\(r.complete ? "found" : "NOT found"), \(String(format: "%.1f", r.length)) m, \(r.steps.count) steps, \(ContinuousClock.now - t), at least \(n.nav.distance(from: a, to: b).map { "\($0)" } ?? "?") m")
      for s in r.steps { print(String(format: "  %8.2f %7.2f %8.2f  ", s.position.x, s.position.y, s.position.z), s.move, s.door >= 0 ? "door \(s.door)" : "", s.crouch ? "crouch" : "") }
    case "bench": try bench(o, name)
    case "walk": try walk(o, name)
    case "stats": print(try load(name, o).nav.breakdown())
    default: print("usage: hf-tool \(help)")
    }
  }

  static func load(_ name: String, _ o: Options? = nil) throws -> (world: CampusWorld, nav: NavWorld) {
    var t = ContinuousClock.now
    let world = try loadWorld(name)
    FileHandle.standardError.write(Data("world in \(ContinuousClock.now - t)\n".utf8))
    t = .now
    let file = o.map { $0.string("file", "") } ?? ""
    let nav = try NavWorld(world: world, file: !file.isEmpty ? URL(fileURLWithPath: file) : name == "campus" ? asset : URL(fileURLWithPath: "/nowhere")), s = nav.stats
    FileHandle.standardError.write(Data("navigation in \(ContinuousClock.now - t) (\(s.source)): \(s.polygons) polygons, \(s.links) passages, \(s.jumps) jumps\n".utf8))
    return (world, nav)
  }

  private static func points(_ s: String) throws -> (SIMD3<Float>, SIMD3<Float>) {
    let p = s.split(separator: "/").map { $0.split(whereSeparator: { $0 == " " || $0 == "," }).compactMap { Float($0) } }
    guard p.count == 2, p.allSatisfy({ $0.count == 3 }) else { throw Complaint("give two places as \"x y z / x y z\"") }
    return (SIMD3(p[0][0], p[0][1], p[0][2]), SIMD3(p[1][0], p[1][1], p[1][2]))
  }

  // MARK: Bench

  /// Random routes between places all over the world: how long they take to find, and whether they are any good.
  private static func bench(_ o: Options, _ name: String) throws {
    let n = try load(name, o), nav = n.nav
    var g = SeededRandom(seed: UInt64(o.int("seed", 7))), places: [SIMD3<Float>] = []
    let count = nav.pieceCount
    while places.count < o.int("count", 300) * 2 {
      let p = nav.piece(g.int(count))
      if p.connected, !p.crouch { places.append(p.center) }
    }
    var times: [Double] = [], found = 0, ratio: [Double] = [], steps = 0, length: Float = 0, doors = 0, leaps = 0
    for i in stride(from: 0, to: places.count, by: 2) {
      let t = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
      var options = NavOptions()
      options.haste = o.float("haste", options.haste)
      options.effort = o.int("effort", options.effort)
      let r = nav.route(from: places[i], to: places[i + 1], options: options)
      times.append(Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - t) * 1e-6)
      guard let r, r.complete else { continue }
      found += 1
      steps += r.steps.count
      length += r.length
      doors += r.steps.count { $0.move == .door }
      leaps += r.steps.count { $0.move != .door && $0.move != .walk }
      if let d = nav.distance(from: places[i], to: places[i + 1]), d > 5 { ratio.append(Double(r.length / d)) }
    }
    times.sort(); ratio.sort()
    print("\(found) of \(times.count) routes found, \(String(format: "%.0f", length / Float(max(found, 1)))) m and \(steps / max(found, 1)) steps on average, \(doors) doors, \(leaps) jumps")
    print(String(format: "time: average %.3f ms, median %.3f, 95%% %.3f, longest %.3f", times.reduce(0, +) / Double(times.count), times[times.count / 2], times[times.count * 95 / 100], times.last!))
    if !ratio.isEmpty { print(String(format: "length over lower bound: median %.2f, 95%% %.2f, most %.2f", ratio[ratio.count / 2], ratio[ratio.count * 95 / 100], ratio.last!)) }
  }

  // MARK: Plots

  /// Forty bots run errands with the real movement for some minutes. Lists where they got caught.
  private static func walk(_ o: Options, _ name: String) throws {
    let n = try load(name, o)
    var places: [(at: SIMD3<Float>, to: NavStep, count: Int)] = [], way: Float = 0, lost = 0, longest: Float = 0, time: Float = 0
    for seed in 1...max(1, o.int("seeds", 2)) {
      var c = MatchConfig()
      c.seed = UInt64(seed)
      c.stormPace = 0.001
      let bots = Bots(world: n.world, nav: n.nav, config: c), sim = Simulation(world: n.world, nav: n.nav, config: c, bots: bots)
      bots.walkOnly = true
      sim.start()
      var last: [SIMD3<Float>] = [], shown = 0, lines: [Int: [String]] = [:], until: [Int: UInt32] = [:], counts: [Int: Int] = [:]
      let at = o.string("at", "").split(separator: ",").compactMap { Float($0) }
      var still: [Int: (SIMD3<Float>, Int)] = [:]
      for _ in 0..<Int(o.float("minutes", 10) * 3600) {
        _ = sim.step(inputs: [:])
        // What happened just before somebody got caught at one place, and right after.
        if at.count == 3, o.has("from") {
          // Everything that happens there from some moment on.
          let now = Float(sim.state.tick) / 60
          if now >= o.float("from", 0), now < o.float("from", 0) + 5, sim.state.tick % 6 == 0 {
            for (i, p) in sim.state.players.enumerated() where simd_distance(p.position, SIMD3(at[0], at[1], at[2])) < 2.5 {
              let a = sim.inputs[i]
              print(String(format: "%7.2f %@ %.2f %.2f %.2f v %.1f %.1f %.1f yaw %.2f move %.1f %.1f %@ | %@", now, p.name, p.position.x, p.position.y, p.position.z, p.velocity.x, p.velocity.y, p.velocity.z, p.yaw, a.move.x, a.move.y, BotMatchCommand.words(a.buttons), bots.brains[i]?.thought ?? "") + doors(near: p.position, sim))
            }
          }
        } else if at.count == 3, shown < o.int("show", 3), sim.state.tick % 6 == 0 {
          for (i, p) in sim.state.players.enumerated() where p.mode == .grounded || p.mode == .airborne {
            guard simd_distance(p.position, SIMD3(at[0], at[1], at[2])) < 6, let b = bots.brains[i] else { lines[i] = nil; continue }
            let a = sim.inputs[i], text = String(format: "%7.2f %@ %.2f %.2f %.2f v %.1f %.1f %.1f move %.1f %.1f %@ | %@", Double(sim.state.tick) / 60, p.name, p.position.x, p.position.y, p.position.z, p.velocity.x, p.velocity.y, p.velocity.z, a.move.x, a.move.y, BotMatchCommand.words(a.buttons), b.thought) + doors(near: p.position, sim)
            lines[i, default: []].append(text)
            if lines[i]!.count > 14 { lines[i]!.removeFirst() }
            let n = b.troubles.count
            if n > counts[i] ?? 0, simd_distance(b.troubles[n - 1].at, SIMD3(at[0], at[1], at[2])) < 1.2, until[i] == nil { until[i] = sim.state.tick + 90; print(lines[i]!.joined(separator: "\n")) } else if let u = until[i] { print(text); if sim.state.tick >= u { until[i] = nil; shown += 1; print("") } }
            counts[i] = n
          }
        }
        if sim.state.phase == .finished { break }
        let now = sim.state.players.map(\.position)
        // Whoever stays within a metre for ten seconds.
        if sim.state.tick % 60 == 0 {
          for (i, p) in sim.state.players.enumerated() where p.isAlive && p.mode == .grounded {
            let old = still[i] ?? (p.position, 0)
            still[i] = simd_distance(old.0, p.position) < 1 ? (old.0, old.1 + 1) : (p.position, 0)
            if still[i]!.1 == 10 { print(String(format: "%.0f s: %@ has been at %.1f %.1f %.1f for ten seconds, %@", Double(sim.state.tick) / 60, p.name, p.position.x, p.position.y, p.position.z, bots.brains[i]?.thought ?? "") + doors(near: p.position, sim)) }
          }
        }
        if last.count == now.count { for i in now.indices where sim.state.players[i].mode == .grounded && sim.state.players[i].isAlive { way += simd_distance(last[i], now[i]) } }
        last = now
      }
      for case let b? in bots.brains {
        lost += b.stats.lostRoutes
        longest = max(longest, b.stats.longestStuck)
        time += b.stats.stuckTime
        for t in b.troubles {
          if let k = places.firstIndex(where: { simd_distance($0.at, t.at) < 1.2 }) { places[k].count += 1 } else { places.append((t.at, t.to, 1)) }
        }
      }
      print("seed \(seed), lost on the way: \(sim.state.players.filter { !$0.isAlive }.map { "\($0.cause)" })")
    }
    let all = places.reduce(0) { $0 + $1.count }
    print(String(format: "%.0f km, caught %d times (%.1f per km) at %d places, %.0f s, longest %.1f s, %d routes given up", way / 1000, all, Float(all) / max(way / 1000, 0.1), places.count, time, longest, lost))
    for p in places.sorted(by: { $0.count > $1.count }).prefix(o.int("list", 40)) {
      let chunk = n.world.chunks.filter { $0.meta.bounds.contains(p.at + SIMD3(0, 0.5, 0)) && !$0.doors.isEmpty }.min { $0.meta.bounds.max.x - $0.meta.bounds.min.x < $1.meta.bounds.max.x - $1.meta.bounds.min.x }
      var door = -1, best: Float = 2.2
      n.world.doorGrid.visit(near: p.at, radius: 2.2) { k in let d = simd_distance(n.world.doors[k].position, p.at); if d < best { best = d; door = k } }
      // What stands around, seen from the knee and from the chest.
      var around = ""
      for h in [Float(0.5), 1.4] {
        var near: (Float, SurfaceTag, Int)?
        for a in 0..<24 {
          if let q = n.world.collision.raycast(from: p.at + SIMD3(0, h, 0), direction: forward(yaw: Float(a) * .pi / 12), maxDistance: 0.6, mask: .all), q.distance < near?.0 ?? 9 { near = (q.distance, q.surface, a * 15) }
        }
        around += near.map { String(format: " %.2f m %@ at %d", $0.0, "\($0.1)", $0.2) } ?? " free"
      }
      print(String(format: "%4d  %8.2f %6.2f %8.2f  next %@ %.1f m away at %.1f %.1f %.1f%@ |%@ | %@", p.count, p.at.x, p.at.y, p.at.z, "\(p.to.move)", simd_distance(p.to.position, p.at), p.to.position.x, p.to.position.y, p.to.position.z, door >= 0 ? ", door \(door) \(n.world.doors[door].kind) at \(String(format: "%.1f", best)) m" : "", around, chunk?.meta.id ?? "outside"))
    }
  }

  /// How the doors around stand: number, angle and where they are going.
  private static func doors(near p: SIMD3<Float>, _ sim: Simulation) -> String {
    var s = ""
    sim.world.doorGrid.visit(near: p, radius: 1.6) { k in
      let d = sim.world.doors[k].position, q = sim.state.doors[k]
      if abs(d.y - p.y) < 1, simd_distance(d, p) < 1.6 { s += String(format: " | door %d %.2f to %.0f, closes in %.1f", k, q.angle, Double(q.target), q.closeIn) }
    }
    return s
  }

  private static func plot(_ out: String, _ o: Options, _ name: String) throws {
    let n = try load(name, o), nav = n.nav
    var box = n.world.collision.playBounds, title = "Walkable ground"
    if o.has("building") {
      guard let c = n.world.chunks.first(where: { $0.meta.id == o.string("building", "") }) else { throw Complaint("no such building") }
      box = c.meta.bounds.expanded(3)
      title = c.meta.name
      if o.has("floor") {
        guard let f = c.meta.floors?.first(where: { $0.level == o.int("floor", 1) }) else { throw Complaint("no such floor; there are \((c.meta.floors ?? []).map(\.level))") }
        box.min.y = f.y - 0.5
        box.max.y = f.y + 1.9
        title += ", floor \(f.level)"
      }
    }
    if o.has("box") {
      let v = o.string("box", "").split(separator: ",").compactMap { Float($0) }
      guard v.count >= 4 else { throw Complaint("--box needs x0,z0,x1,z1") }
      box = AABB(min: SIMD3(v[0], v.count > 5 ? v[4] : box.min.y, v[1]), max: SIMD3(v[2], v.count > 5 ? v[5] : box.max.y, v[3]))
    }
    let size = max(box.max.x - box.min.x, box.max.z - box.min.z)
    // A picture of more than 4,000 pixels is of no use to anybody.
    let m = MapPlot(box, scale: CGFloat(min(o.float("scale", min(40, max(1.5, 1600 / size))), 4000 / size)))
    m.ground(nav, box)
    if let c = Optional(n.world.collision), size < 200 { m.walls(c, box) }
    for l in nav.leaps where box.contains(l.from) { m.line([l.from, l.to], MapPlot.ink2, 1, arrow: true) }
    var legend = MapPlot.groundLegend
    if o.has("path") {
      let (a, b) = try points(o.string("path", ""))
      if let r = nav.route(from: a, to: b) { m.line([a] + r.steps.map(\.position), MapPlot.blue, 2.5); for s in r.steps { m.dot(s.position, MapPlot.blue, 3) } }
      legend.append(("route", MapPlot.blue))
    }
    m.caption(title, legend)
    try m.write(out)
    print(out)
  }
}

/// A map seen from above, north up.
final class MapPlot {
  static let surface = color(0xFFFFFF), ink = color(0x191919), ink2 = color(0x666666)
  static let blue = color(0x257DE0), orange = color(0xF47230), aqua = color(0x00B894)
  static let outdoor = color(0xEFEFEF), barred = color(0xCFCFCF), indoor = color(0xCCE3FD), crouch = color(0x9DC8F7)
  static let groundLegend: [(String, CGColor)] = [("outdoors", color(0xD8D8D8)), ("indoors", indoor), ("crouching only", crouch), ("cut off", orange), ("doors", aqua)]

  static func color(_ hex: Int, _ a: CGFloat = 1) -> CGColor {
    CGColor(srgbRed: CGFloat(hex >> 16 & 255) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: a)
  }

  let box: AABB, scale: CGFloat, ctx: CGContext, width: Int, height: Int
  private let top: CGFloat = 64, pad: CGFloat = 16

  init(_ box: AABB, scale: CGFloat) {
    self.box = box; self.scale = scale
    width = Int(CGFloat(box.max.x - box.min.x) * scale + pad * 2)
    height = Int(CGFloat(box.max.z - box.min.z) * scale + pad + top)
    ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.setFillColor(Self.surface)
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
    ctx.setLineJoin(.round)
    ctx.setLineCap(.round)
  }

  func at(_ p: SIMD3<Float>) -> CGPoint { CGPoint(x: pad + CGFloat(p.x - box.min.x) * scale, y: pad + CGFloat(box.max.z - p.z) * scale) }

  func ground(_ nav: NavWorld, _ b: AABB, outlines: Bool = true, cutOff: CGColor = orange) {
    for i in nav.pieces(in: b).map({ ($0, nav.piece($0)) }).sorted(by: { $0.1.center.y < $1.1.center.y }) {
      let q = i.1
      ctx.beginPath()
      ctx.addLines(between: q.corners.map(at))
      ctx.closePath()
      ctx.setFillColor(!q.connected ? cutOff : q.door >= 0 ? Self.aqua : q.crouch ? Self.crouch : q.indoor ? Self.indoor : Self.outdoor)
      ctx.setStrokeColor(Self.color(0x000000, outlines ? 0.14 : 0))
      ctx.setLineWidth(0.5)
      ctx.drawPath(using: outlines ? .fillStroke : .fill)
    }
  }

  /// Where a ray across the map at chest height meets something.
  func walls(_ c: CollisionWorld, _ b: AABB) {
    let y = b.min.y + 1.6, step = Float(1.5 / scale)
    guard b.max.y - b.min.y < 4 else { return }
    ctx.setFillColor(Self.ink)
    var z = b.min.z
    while z < b.max.z {
      var x = b.min.x
      while x < b.max.x {
        if c.overlapsSphere(center: SIMD3(x, y, z), radius: 0.02) { let p = at(SIMD3(x, y, z)); ctx.fill(CGRect(x: p.x - 0.75, y: p.y - 0.75, width: 1.5, height: 1.5)) }
        x += step
      }
      z += step
    }
  }

  func line(_ p: [SIMD3<Float>], _ c: CGColor, _ w: CGFloat, arrow: Bool = false) {
    guard p.count > 1 else { return }
    ctx.setStrokeColor(c)
    ctx.setLineWidth(w)
    ctx.beginPath()
    ctx.addLines(between: p.map(at))
    ctx.strokePath()
    if arrow, let e = p.last { dot(e, c, w * 1.5) }
  }

  func dot(_ p: SIMD3<Float>, _ c: CGColor, _ r: CGFloat, ring: Bool = false) {
    let q = at(p)
    if ring { ctx.setFillColor(Self.surface); ctx.fillEllipse(in: CGRect(x: q.x - r - 2, y: q.y - r - 2, width: 2 * r + 4, height: 2 * r + 4)) }
    ctx.setFillColor(c)
    ctx.fillEllipse(in: CGRect(x: q.x - r, y: q.y - r, width: 2 * r, height: 2 * r))
  }

  func circle(_ c: SIMD2<Float>, _ r: Float, _ color: CGColor, _ w: CGFloat) {
    let q = at(SIMD3(c.x, 0, c.y)), s = CGFloat(r) * scale
    ctx.setStrokeColor(color)
    ctx.setLineWidth(w)
    ctx.strokeEllipse(in: CGRect(x: q.x - s, y: q.y - s, width: 2 * s, height: 2 * s))
  }

  func text(_ s: String, _ x: CGFloat, _ y: CGFloat, size: CGFloat, _ c: CGColor = MapPlot.ink, bold: Bool = false) -> CGFloat {
    let f = CTFontCreateUIFontForLanguage(bold ? .emphasizedSystem : .system, size, nil)!
    let l = CTLineCreateWithAttributedString(NSAttributedString(string: s, attributes: [.init(kCTFontAttributeName as String): f, .init(kCTForegroundColorAttributeName as String): c]))
    ctx.textPosition = CGPoint(x: x, y: y)
    CTLineDraw(l, ctx)
    return CTLineGetBoundsWithOptions(l, []).width
  }

  func label(_ s: String, _ p: SIMD3<Float>, size: CGFloat = 11) { let q = at(p); _ = text(s, q.x + 6, q.y - 4, size: size) }

  /// Title, what the colours mean, and a scale.
  func caption(_ title: String, _ legend: [(String, CGColor)]) {
    let h = CGFloat(height)
    _ = text(title, pad, h - 24, size: 16, bold: true)
    var x = pad
    for (s, c) in legend {
      ctx.setFillColor(c)
      ctx.fillEllipse(in: CGRect(x: x, y: h - 49, width: 10, height: 10))
      x += 15 + text(s, x + 15, h - 48, size: 12, Self.ink2) + 16
    }
    let metres = [1, 2, 5, 10, 20, 50, 100, 200].last { CGFloat($0) * scale < CGFloat(width) * 0.2 } ?? 1, w = CGFloat(metres) * scale
    ctx.setFillColor(Self.ink2)
    ctx.fill(CGRect(x: CGFloat(width) - pad - w, y: h - 26, width: w, height: 1.5))
    _ = text("\(metres) m", CGFloat(width) - pad - w, h - 42, size: 12, Self.ink2)
  }

  func write(_ path: String) throws {
    guard let i = ctx.makeImage(), let d = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil) else { throw Complaint("cannot write \(path)") }
    CGImageDestinationAddImage(d, i, nil)
    guard CGImageDestinationFinalize(d) else { throw Complaint("cannot write \(path)") }
  }
}

/// The ways of everybody in one match.
final class Tracks {
  private var ways: [[SIMD3<Float>]] = [], landed: [SIMD3<Float>] = [], out: [SIMD3<Float>] = [], alive: [Bool] = [], circles: [(SIMD2<Float>, Float)] = [], stage = -1

  func add(_ sim: Simulation) {
    let s = sim.state
    guard s.phase == .airship || s.phase == .playing else { return }
    if ways.count != s.players.count { ways = Array(repeating: [], count: s.players.count); alive = Array(repeating: true, count: s.players.count) }
    if s.storm.stage != stage { stage = s.storm.stage; circles.append((s.storm.nextCenter, s.storm.nextRadius)) }
    for (i, p) in s.players.enumerated() {
      if alive[i], !p.isAlive { alive[i] = false; out.append(p.position) }
      guard p.isAlive, p.mode == .grounded || p.mode == .airborne, s.tick % 20 == 0 else { continue }
      if ways[i].isEmpty { landed.append(p.position) }
      ways[i].append(p.position)
    }
  }

  func draw(_ nav: NavWorld, _ box: AABB, to path: String, title: String) throws {
    let size = max(box.max.x - box.min.x, box.max.z - box.min.z), m = MapPlot(box, scale: CGFloat(1600 / size))
    m.ground(nav, box, outlines: false, cutOff: MapPlot.barred)
    for (c, r) in circles where r > 1 { m.circle(c, r, MapPlot.ink2, 1) }
    for w in ways { m.line(w, MapPlot.color(0x257DE0, 0.45), 1.2) }
    for p in landed { m.dot(p, MapPlot.aqua, 3.5, ring: true) }
    for p in out { m.dot(p, MapPlot.orange, 3.5, ring: true) }
    m.caption(title, [("ways", MapPlot.blue), ("landed", MapPlot.aqua), ("out", MapPlot.orange), ("next circles", MapPlot.ink2), ("indoors", MapPlot.indoor), ("out of reach on foot", MapPlot.barred)])
    try m.write(path)
    print(path)
  }
}

/// Whole matches of bots, and what came of them in numbers.
enum BotMatchCommand {
  static let help = """
    botmatch [--seeds 10] [--seed 1] [--skill 0.3,0.5,0.8] [--world campus|test] [--jobs 3] [--players 40] [--pilot 0.5 [--persons 1] [--plain]] [--log] [--json file] [--plot file.png]
        --pilot adds persons who are steered by BotBrain from outside, like the autopilot of the app, with hands like somebody new (0.3) to very good (0.85), or with --plain like a bot
        plays matches without a window: length, causes, loot, time stuck, time outside the circle, hits by distance, time per tick
    """

  struct Result: Codable {
    var seed: UInt64 = 0, skill: Float = 0
    var seconds = 0.0, airship = 0.0
    var winner = ""
    /// Seconds after take-off of every elimination.
    var times: [Double] = []
    var causes: [String: Int] = [:], weapons: [String: Int] = [:]
    var pickups = 0, containers = 0, doors = 0, heals = 0, thrown = 0, panes = 0, crates = 0
    var never = 0
    var stuckTime = 0.0, longestStuck = 0.0, stuckCount = 0, lostRoutes = 0, frozen = 0.0
    /// Seconds spent outside the circle by everybody together, and altogether.
    var outside = 0.0, alive = 0.0
    /// Seconds in which somebody stood about because no route was found yet.
    var idle: Double? = 0
    var ticks: [Double] = []
    var average = 0.0, p99 = 0.0, worst = 0.0
    /// Rounds and hits by distance: below 10, 20, 40, 80 m and beyond.
    var shots = [Int](repeating: 0, count: 5), hits = [Int](repeating: 0, count: 5)
    var landings: [String: Int] = [:]
    var rescues = 0
    var firstWeapon: [Double] = []
    /// Seconds from the first hit of the last fight to the end, for everybody whom another player got, and whether they shot back in that time.
    var lastFights: [Double]? = [], answered: Int? = 0
    /// The same for the person on autopilot, with the distance.
    var pilotEnd: [Double]?
    /// Place and knock-outs of everybody on autopilot.
    var pilots: [[Int]]? = []
    var log: [String] = []
  }
  static let bounds: [Float] = [10, 20, 40, 80, .infinity]

  static func run(_ o: Options) throws {
    let skills = o.string("skill", "0.5").split(separator: ",").compactMap { Float($0) }
    let name = o.string("world", "campus"), first = o.int("seed", 1)
    var jobs: [(UInt64, Float)] = []
    for k in skills { for n in 0..<o.int("seeds", 10) { jobs.append((UInt64(first + n), k)) } }
    // Doors move in the collision of a world, so every match at the same time needs its own.
    let workers = min(max(o.int("jobs", 3), 1), jobs.count), queue = OSAllocatedUnfairLock(initialState: 0), done = OSAllocatedUnfairLock(initialState: [Result?](repeating: nil, count: jobs.count))
    let list = jobs, players = o.int("players", 40), log = o.has("log"), pilot = o.has("pilot") ? o.float("pilot", 0.5) : nil, persons = o.int("persons", 1), plain = o.has("plain"), pace = max(0.01, o.float("pace", 1))
    // What one of them does, a few times per second.
    var trace: ((Simulation, Bots) -> Void)?
    if o.has("trace") {
      let who = o.string("trace", ""), from = Double(o.float("from", 0)), to = Double(o.float("to", 3000)), every = UInt32(o.int("every", 15))
      var start: UInt32?
      trace = { sim, bots in
        if start == nil, sim.state.phase == .airship { start = sim.state.tick }
        guard let start, sim.state.tick % every == 0, let i = sim.state.players.firstIndex(where: { $0.name == who }), sim.state.players[i].isAlive else { return }
        let t = Double(sim.state.tick - start) / 60, p = sim.state.players[i], a = sim.inputs[i]
        guard t >= from, t <= to else { return }
        print(String(format: "%.2f %@ at %.2f %.2f %.2f v %.1f %.1f %.1f yaw %.2f move %.1f %.1f %@ | %@", t, "\(p.mode)", p.position.x, p.position.y, p.position.z, p.velocity.x, p.velocity.y, p.velocity.z, p.yaw, a.move.x, a.move.y, words(a.buttons), bots.brains[i]?.thought ?? ""))
        if o.has("doors") {
          print("      interact would use \(sim.interaction(for: p.id).map { "\($0)" } ?? "nothing")")
          sim.world.doorGrid.visit(near: p.position, radius: 2.5) { k in
            let d = sim.world.doors[k], q = sim.state.doors[k]
            print(String(format: "      door %d %@ at %.2f %.2f %.2f yaw %.2f width %.2f, angle %.2f target %.0f closes in %.1f%@, %.2f m away", k, "\(d.kind)", d.position.x, d.position.y, d.position.z, d.yaw, d.width, q.angle, Double(q.target), q.closeIn, q.broken ? " BROKEN" : "", simd_distance(d.position, p.position)))
          }
        }
      }
    }
    // The first match as a map: where they landed, went and fell.
    let tracks = o.has("plot") ? Tracks() : nil
    if let tracks {
      let other = trace, seed = jobs[0].0, skill = jobs[0].1
      trace = { sim, bots in
        other?(sim, bots)
        if sim.config.seed == seed, sim.config.botSkill == skill { tracks.add(sim) }
      }
    }
    let worlds = try (0..<workers).map { _ in try loadWorld(name) }
    let navs = try worlds.map { try NavWorld(world: $0) }
    nonisolated(unsafe) let watch = trace
    DispatchQueue.concurrentPerform(iterations: workers) { w in
      while true {
        let k = queue.withLock { n in defer { n += 1 }; return n }
        guard k < list.count else { return }
        var c = MatchConfig()
        c.seed = list[k].0
        c.totalPlayers = players
        c.botSkill = list[k].1
        c.stormPace = pace
        let r = play(worlds[w], navs[w], c, log: log, pilot: pilot, persons: persons, plain: plain, every: watch)
        done.withLock { $0[k] = r }
        if list.count > 1 { print(line(r)) }
      }
    }
    let all = done.withLock { $0.compactMap { $0 } }
    if log { for r in all { print(r.log.joined(separator: "\n")) } }
    for k in skills { print("\n" + summary(all.filter { $0.skill == k }, "skill \(k)")) }
    if skills.count > 1 { print("\n" + summary(all, "all")) }
    if let tracks { try tracks.draw(navs[0], worlds[0].collision.playBounds, to: o.string("plot", "botmatch.png"), title: "Seed \(jobs[0].0), skill \(jobs[0].1)") }
    if o.has("json") {
      let e = JSONEncoder()
      e.outputFormatting = [.prettyPrinted, .sortedKeys]
      try e.encode(all).write(to: URL(fileURLWithPath: o.string("json", "botmatch.json")), options: .atomic)
    }
  }

  static func words(_ b: Buttons) -> String {
    [(Buttons.fire, "fire"), (.aim, "aim"), (.jump, "jump"), (.crouch, "crouch"), (.sprint, "sprint"), (.interact, "use"), (.reload, "reload")].filter { b.contains($0.0) }.map(\.1).joined(separator: "+")
  }

  static func clock(_ s: Double) -> String { String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) }

  static func play(_ world: CampusWorld, _ nav: NavWorld, _ config: MatchConfig, log: Bool, pilot: Float? = nil, persons count: Int = 1, plain: Bool = false, every: ((Simulation, Bots) -> Void)? = nil) -> Result {
    let bots = Bots(world: world, nav: nav, config: config), sim = Simulation(world: world, nav: nav, config: config, bots: bots)
    // Not bots for the simulation: their input comes from here.
    let persons: [(id: PlayerID, brain: BotBrain)] = pilot.map { grade in
      (0..<count).map { k in (sim.addPlayer(name: "Autopilot \(k + 1)", skin: "husky", isBot: false), BotBrain(seed: config.seed &* 77 &+ UInt64(k), skill: grade, hands: plain ? nil : .person(grade))) }
    } ?? []
    sim.start()
    var r = Result()
    r.seed = config.seed; r.skill = config.botSkill
    var hurt: [PlayerID: (first: Double, last: Double, shots: Int)] = [:]
    var armed = Set<PlayerID>(), looted = [PlayerID: Int](), start: UInt32 = 0, still: [PlayerID: (SIMD3<Float>, Int)] = [:]
    let limit = 60 * 60 * 25
    func now() -> Double { Double(sim.state.tick - start) / 60 }
    while sim.state.phase != .finished, sim.state.tick < limit {
      let before = log ? sim.state.players.map(\.position) : [], rescued = sim.rescues
      let t = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
      var inputs: [PlayerID: PlayerInput] = [:]
      for (id, brain) in persons { inputs[id] = brain.input(for: id, state: sim.state, events: sim.recentEvents, world: world, nav: nav) }
      let events = sim.step(inputs: inputs)
      r.ticks.append(Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - t) * 1e-6)
      every?(sim, bots)
      let tick = sim.state.tick
      if log, sim.rescues > rescued, let i = before.indices.first(where: { simd_distance(before[$0], sim.state.players[$0].position) > 5 }) {
        r.log.append(String(format: "%@ seed %d %@ fell out of the world at %.1f %.1f %.1f, %@", clock(now()), Int(config.seed), sim.state.players[i].name, before[i].x, before[i].y, before[i].z, bots.brains[i]?.thought ?? ""))
      }
      var hit = Set<PlayerID>()
      for e in events {
        switch e {
        case .phaseChanged(.airship): start = tick
        case .phaseChanged(.playing): r.airship = now()
        case .eliminated(let p, let by, let kind, _):
          guard let v = sim.state.player(p) else { break }
          let cause = v.cause == .player ? "player" : "\(v.cause)"
          if v.cause == .player, let h = hurt[p] {
            r.lastFights!.append(now() - h.first)
            if h.shots > 0 { r.answered! += 1 }
            if p == persons.first?.id { r.pilotEnd = [now() - h.first, Double(sim.state.player(by).map { simd_distance($0.position, v.position) } ?? 0), Double(h.shots)] }
          }
          r.causes[cause, default: 0] += 1
          if v.cause == .player { r.weapons[kind == .none ? "fists" : "\(kind)", default: 0] += 1 }
          r.times.append(now())
          if log, let i = sim.index(of: p) {
            let d = sim.state.player(by).map { simd_distance($0.position, v.position) }, s = bots.reports[i], k = sim.state.storm
            r.log.append(String(format: "%@ seed %d %@ (%@ %.2f) by %@ %@%@ at %.0f %.0f %.0f, storm %d %@ edge %.0f next %.0f, goal %@, stuck %d", clock(now()), Int(config.seed), v.name, bots.tempers[i].map { "\($0)" } ?? "", bots.skills[i] ?? 0,
              cause, v.cause == .player ? "\(kind)" : "", d.map { String(format: " from %.0f m", $0) } ?? "", v.position.x, v.position.y, v.position.z, k.stage, k.closing ? "closing" : "waiting",
              k.radius - simd_distance(SIMD2(v.position.x, v.position.z), k.center), k.nextRadius - simd_distance(SIMD2(v.position.x, v.position.z), k.nextCenter), s?.goal ?? "", s?.stuckCount ?? 0))
          }
        case .pickup(let p, let w):
          r.pickups += 1
          looted[p, default: 0] += 1
          if w.kind.isWeapon, armed.insert(p).inserted { r.firstWeapon.append(now()) }
        case .containerOpened: r.containers += 1
        case .door(_, _, true): r.doors += 1
        case .used: r.heals += 1
        case .thrown: r.thrown += 1
        case .glassBroken: r.panes += 1
        case .supplyLanded: r.crates += 1
        case .damage(let v, let by, _, _, _, _):
          if by != .none, by != v {
            if let h = hurt[v], now() - h.last < 6 { hurt[v]!.last = now() } else { hurt[v] = (now(), now(), 0) }
          }
          if by != .none, by != v, let q = sim.state.player(by), q.activeItem.kind.isWeapon, q.activeItem.kind != .hockeyStick, hit.insert(by).inserted, let a = sim.state.player(by), let b = sim.state.player(v) { r.hits[bucket(simd_distance(a.position, b.position))] += 1 }
        case .shot(let p, _, let from, let dir):
          if let h = hurt[p], now() - h.last < 6 { hurt[p]!.shots += 1 }
          // At whoever is nearest to the line of fire.
          var best: Float = 0.12, d: Float = -1
          for q in sim.state.players where q.id != p && q.isAlive && q.mode != .aboard {
            let v = q.position + SIMD3(0, 1, 0) - from, l = simd_length(v), a = acos(min(max(simd_dot(v / max(l, 0.01), dir), -1), 1))
            if a < best { best = a; d = l }
          }
          if d >= 0 { r.shots[bucket(d)] += 1 }
        case .victory(let p): r.winner = sim.state.player(p)?.name ?? "?"
        default: break
        }
      }
      if tick % 60 == 0, sim.state.phase == .playing || sim.state.phase == .airship {
        for (i, p) in sim.state.players.enumerated() where p.isAlive && p.mode == .grounded {
          r.alive += 1
          if p.inStorm { r.outside += 1 }
          if bots.brains[i]?.waitsForRoute == true { r.idle! += 1 }
          let old = still[p.id] ?? (p.position, 0), tries = simd_length(sim.inputs[i].move) > 0.5
          if tries, simd_distance(old.0, p.position) < 0.7 {
            still[p.id] = (old.0, old.1 + 1)
            if old.1 + 1 >= 5 { r.frozen = max(r.frozen, Double(old.1 + 1)) }
            if log, old.1 + 1 == 15 { r.log.append(String(format: "%@ seed %d %@ is still there after 15 s, at %.1f %.1f %.1f, %@", clock(now()), Int(config.seed), p.name, p.position.x, p.position.y, p.position.z, bots.brains[i]?.thought ?? "")) }
            if log, old.1 + 1 == 5 { r.log.append(String(format: "%@ seed %d %@ does not get on at %.1f %.1f %.1f, goal %@", clock(now()), Int(config.seed), p.name, p.position.x, p.position.y, p.position.z, bots.reports[i]?.goal ?? "")) }
          } else { still[p.id] = (p.position, 0) }
        }
      }
    }
    r.seconds = now()
    r.pilots = persons.compactMap { sim.state.player($0.id) }.map { [$0.placement == 0 ? 1 : $0.placement, $0.eliminations] }
    for s in bots.reports { if let s { r.stuckTime += Double(s.stuckTime); r.longestStuck = max(r.longestStuck, Double(s.longestStuck)); r.stuckCount += s.stuckCount; r.lostRoutes += s.lostRoutes; r.landings[s.site, default: 0] += 1 } }
    r.never = sim.state.players.count - armed.count
    if log, let q = bots.planner {
      r.log.append("seed \(config.seed) routes: \(q.found) found with \((q.steps - q.wasted) / max(q.found, 1)) steps each, \(q.failed) not found with \(q.wasted / max(q.failed, 1)) steps each")
      for v in q.vain.shuffled().prefix(12) { r.log.append(String(format: "seed %d no route from %.1f %.1f %.1f to %.1f %.1f %.1f after %d steps", Int(config.seed), v.from.x, v.from.y, v.from.z, v.to.x, v.to.y, v.to.z, v.steps)) }
    }
    if log {
      for (i, p) in sim.state.players.enumerated() {
        let s = bots.reports[i], b = bots.brains[i]
        r.log.append(String(format: "seed %d %@ landed at %@ (%.0f %.0f %.0f, aimed at %.0f %.0f %.0f), %@, %d things, stuck %d times for %.0f s, %d routes lost", Int(config.seed), p.name, s?.site ?? "", b?.touchdown.x ?? 0, b?.touchdown.y ?? 0, b?.touchdown.z ?? 0,
          b?.aimedAt.x ?? 0, b?.aimedAt.y ?? 0, b?.aimedAt.z ?? 0, armed.contains(p.id) ? "armed" : "NEVER armed", looted[p.id] ?? 0, s?.stuckCount ?? 0, s?.stuckTime ?? 0, s?.lostRoutes ?? 0))
      }
    }
    r.rescues = sim.rescues
    let sorted = r.ticks.sorted()
    r.average = sorted.reduce(0, +) / Double(max(sorted.count, 1))
    r.p99 = sorted[sorted.count * 99 / 100]
    r.worst = sorted.last ?? 0
    r.ticks = []
    return r
  }

  private static func bucket(_ d: Float) -> Int { bounds.firstIndex { d < $0 } ?? 4 }
  private static func line(_ r: Result) -> String {
    "seed \(r.seed) skill \(r.skill): \(clock(r.seconds)), \(r.causes.sorted { $0.value > $1.value }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")); \(r.pickups) pickups, \(r.never) never armed, stuck \(r.stuckCount)x at most \(String(format: "%.1f", r.longestStuck)) s; \(String(format: "%.2f ms, 99%% %.2f, worst %.2f", r.average, r.p99, r.worst))\((r.pilots ?? []).map { "; autopilot came in \($0[0])., \($0[1]) knocked out" }.joined())"
  }

  static func summary(_ all: [Result], _ title: String) -> String {
    guard !all.isEmpty else { return "" }
    let n = Double(all.count)
    func add(_ k: KeyPath<Result, [String: Int]>) -> [(String, Int)] { all.reduce(into: [String: Int]()) { d, r in for (a, b) in r[keyPath: k] { d[a, default: 0] += b } }.sorted { ($1.value, $0.key) < ($0.value, $1.key) } }
    func per(_ k: KeyPath<Result, Int>) -> String { String(format: "%.1f", Double(all.reduce(0) { $0 + $1[keyPath: k] }) / n) }
    let causes = add(\.causes), dead = max(causes.reduce(0) { $0 + $1.1 }, 1), weapons = add(\.weapons), kills = max(weapons.reduce(0) { $0 + $1.1 }, 1)
    let length = all.map(\.seconds).sorted(), left = [30, 20, 10, 5, 2].map { k in
      let t = all.compactMap { r in r.times.count >= 40 - k ? r.times[40 - k - 1] : nil }
      return "\(k) at \(t.isEmpty ? "-" : clock(t.reduce(0, +) / Double(t.count)))"
    }
    let ends = all.flatMap { $0.lastFights ?? [] }.sorted(), answered = all.reduce(0) { $0 + ($1.answered ?? 0) }
    let fights = ends.isEmpty ? "" : String(format: "\n      from the first hit to the end: %.1f s (median), a tenth below %.1f s, a tenth above %.1f s; %d%% shot back", ends[ends.count / 2], ends[ends.count / 10], ends[ends.count * 9 / 10], answered * 100 / ends.count)
    let pilots = all.flatMap { $0.pilots ?? [] }, places = pilots.map { $0[0] }.sorted()
    let pilot = pilots.isEmpty ? "" : String(format: "\n      autopilot: won %d of %d, among the last five %d times, median place %d, %.2f knocked out per match", places.count { $0 == 1 }, places.count, places.count { $0 <= 5 }, places[places.count / 2], Double(pilots.reduce(0) { $0 + $1[1] }) / Double(pilots.count))
    let shots = (0..<5).map { k in all.reduce(0) { $0 + $1.shots[k] } }, hits = (0..<5).map { k in all.reduce(0) { $0 + $1.hits[k] } }
    let first = all.flatMap(\.firstWeapon).sorted(), sites = all.map { r in r.landings.values.max() ?? 0 }, spread = all.map { $0.landings.count }
    return """
      \(title), \(all.count) matches
        length \(clock(length[0])) to \(clock(length.last!)), average \(clock(length.reduce(0, +) / n)); left: \(left.joined(separator: ", "))
        out by: \(causes.map { "\($0.0) \($0.1 * 100 / dead)%" }.joined(separator: ", "))
        with: \(weapons.map { "\($0.0) \($0.1 * 100 / kills)%" }.joined(separator: ", "))
        per match: \(per(\.pickups)) pickups, \(per(\.containers)) boxes, \(per(\.doors)) doors, \(per(\.heals)) heals, \(per(\.thrown)) throws, \(per(\.panes)) panes; \(per(\.never)) never had a weapon; first weapon after \(first.isEmpty ? "-" : clock(first[first.count / 2])) (median)
        landing: \(String(format: "%.1f", Double(spread.reduce(0, +)) / n)) places, at most \(sites.max()!) at one
        stuck: \(per(\.stuckCount)) times per match, \(String(format: "%.1f s per bot, longest %.1f s; does not get on for at most %.0f s", all.reduce(0) { $0 + $1.stuckTime } / n / 40, all.map(\.longestStuck).max()!, all.map(\.frozen).max()!)); \(per(\.lostRoutes)) routes given up; fell out of the world \(all.reduce(0) { $0 + $1.rescues })
        waiting for a route \(String(format: "%.1f%%", 100 * all.reduce(0) { $0 + ($1.idle ?? 0) } / max(all.reduce(0) { $0 + $1.alive }, 1))), outside the circle \(String(format: "%.1f%%", 100 * all.reduce(0) { $0 + $1.outside } / max(all.reduce(0) { $0 + $1.alive }, 1))) of the time
        rounds that hit: \((0..<5).map { k in "\(k == 4 ? "farther" : "to \(Int(bounds[k])) m") \(shots[k] == 0 ? "-" : "\(hits[k] * 100 / shots[k])% of \(shots[k])")" }.joined(separator: ", "))
        tick: \(String(format: "%.2f ms on average, 99%% below %.2f, worst %.2f", all.reduce(0) { $0 + $1.average } / n, all.map(\.p99).max()!, all.map(\.worst).max()!))\(fights)\(pilot)
      """
  }
}
