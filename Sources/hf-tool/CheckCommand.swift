import Foundation
import HFCore
import HFWorld
import simd

/// Reports what is wrong with the world from a player's point of view. Ends with status 1 when it finds anything.
enum CheckCommand {
  static let help = "check-world [--world campus|test] [--chunk snell_library] [--kind hole|trap|doorway|stairs|room|loot|lift|train] [--limit 8] [--all] [--json]"

  static func run(_ o: Options) throws {
    let clock = ContinuousClock(), begin = clock.now
    let world = try loadWorld(o.string("world", "campus")), loaded = clock.now
    let check = WorldCheck(world), done = clock.now
    let only = o.string("chunk", ""), kind = o.string("kind", "")
    let found = check.problems.filter { (only.isEmpty || $0.chunk == only) && (kind.isEmpty || $0.kind.rawValue == kind) }

    if o.has("json") {
      struct Report: Encodable { var world: String; var files: [String]; var problems: [WorldCheck.Problem] }
      let e = JSONEncoder()
      e.outputFormatting = [.prettyPrinted, .sortedKeys]
      print(String(decoding: try e.encode(Report(world: world.manifest.name, files: world.problems, problems: found)), as: UTF8.self))
    } else {
      func s(_ a: ContinuousClock.Instant, _ b: ContinuousClock.Instant) -> String { String(format: "%.1f s", Double((b - a).components.seconds) + Double((b - a).components.attoseconds) * 1e-18) }
      print("\(world.manifest.name): \(world.chunks.count) chunks, loaded in \(s(begin, loaded)), checked in \(s(loaded, done))")
      print("\(Int(check.area)) square metres to stand on, \(Int(check.mainArea)) of them connected on foot, \(Int(check.covered * 100))% of the open ground reached; \(check.doors) doors, \(check.stairs) flights of stairs, \(check.rooms) rooms, \(check.loot) loot spots, \(check.lifts) lifts, \(world.trains.lines.count) train lines")
      for p in world.problems.prefix(o.has("all") ? .max : o.int("limit", 8)) { print("  file: \(p)") }
      for k in WorldCheck.Kind.allCases {
        let list = found.filter { $0.kind == k }
        print("\(k.rawValue): \(list.count)")
        guard !list.isEmpty else { continue }
        let chunks = Dictionary(grouping: list, by: \.chunk).mapValues(\.count).sorted { ($1.value, $0.key) < ($0.value, $1.key) }
        if chunks.count > 1 { print("  by chunk: " + chunks.prefix(12).map { "\($0.key) \($0.value)" }.joined(separator: ", ") + (chunks.count > 12 ? ", and \(chunks.count - 12) more" : "")) }
        for p in list.prefix(o.has("all") ? .max : o.int("limit", 8)) { print(String(format: "  %@ (%.1f, %.1f, %.1f) %@", p.chunk, p.position.x, p.position.y, p.position.z, p.detail)) }
      }
    }
    if !found.isEmpty || !world.problems.isEmpty { exit(1) }
  }
}
