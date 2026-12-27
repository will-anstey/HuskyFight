import Foundation
import HFCore
import HFSim
import HFWorld
import simd

/// Values after `--name`, for the commands in this tool.
struct Options {
  private var values: [String: String] = [:]
  init(_ args: some Sequence<String>) {
    var name: String?
    for a in args {
      if a.hasPrefix("--") { name = String(a.dropFirst(2)); values[name!] = "" } else if let n = name { values[n] = a; name = nil }
    }
  }
  func has(_ n: String) -> Bool { values[n] != nil }
  func string(_ n: String, _ d: String) -> String { values[n].flatMap { $0.isEmpty ? nil : $0 } ?? d }
  func int(_ n: String, _ d: Int) -> Int { values[n].flatMap(Int.init) ?? d }
  func float(_ n: String, _ d: Float) -> Float { values[n].flatMap(Float.init) ?? d }
}

/// The folder that contains Assets: HF_ROOT, or the working directory.
let projectRoot = URL(fileURLWithPath: ProcessInfo.processInfo.environment["HF_ROOT"] ?? FileManager.default.currentDirectoryPath)

func loadWorld(_ name: String) throws -> CampusWorld {
  switch name {
  case "test": return .testWorld()
  case "campus": return try CampusWorld(root: projectRoot)
  default: throw Complaint("unknown world \(name), use test or campus")
  }
}

struct Complaint: Error, CustomStringConvertible {
  var description: String
  init(_ s: String) { description = s }
}

/// Plays whole matches without a window and sums them up.
enum MatchCommand {
  static let help = "match [--players 40] [--seed 1] [--matches 1] [--world test|campus] [--speed max|real] [--pace 1] [--skill 0.5] [--json]"

  struct Summary: Codable {
    var seed: UInt64
    var winner: String
    var seconds: Double
    /// Seconds from the jump at which so many players were left.
    var left: [String: Double] = [:]
    var eliminations: [String: Int] = [:]
    var shots: [String: Int] = [:]
    var damage: [String: Double] = [:]
    var pickups = 0, containers = 0, doors = 0, supplies = 0, heals = 0, landings = 0, glass = 0
    var stuck = 0
    var rescues = 0
    var ticks = 0
    var ticksPerSecond = 0.0
    var averageMs = 0.0, p99Ms = 0.0, slowestMs = 0.0
    var slowestTick: UInt32 = 0
  }

  static func run(_ o: Options) throws {
    let world = try loadWorld(o.string("world", "test"))
    let nav = try? NavWorld(world: world)
    var all: [Summary] = []
    for k in 0..<o.int("matches", 1) {
      var c = MatchConfig()
      c.seed = UInt64(o.int("seed", 1) + k)
      c.totalPlayers = o.int("players", 40)
      c.stormPace = max(0.01, o.float("pace", 1))
      c.botSkill = o.float("skill", 0.5)
      let s = play(world, nav, c, realTime: o.string("speed", "max") == "real")
      all.append(s)
      if !o.has("json") { print(s) }
    }
    if o.has("json") {
      let e = JSONEncoder()
      e.outputFormatting = [.prettyPrinted, .sortedKeys]
      print(String(decoding: try e.encode(all), as: UTF8.self))
    } else if all.count > 1 {
      let t = all.map(\.seconds)
      print("\n\(all.count) matches: \(clock(t.min()!)) to \(clock(t.max()!)), average \(clock(t.reduce(0, +) / Double(t.count))), slowest tick \(ms(all.map(\.slowestMs).max()!)), rescues \(all.reduce(0) { $0 + $1.rescues })")
    }
  }

  static func play(_ world: CampusWorld, _ nav: NavWorld?, _ config: MatchConfig, realTime: Bool) -> Summary {
    let sim = Simulation(world: world, nav: nav, config: config)
    sim.start()
    var s = Summary(seed: config.seed, winner: "nobody", seconds: 0)
    var jumped: UInt32 = 0, times: [Double] = [], watch: [PlayerID: (SIMD3<Float>, Int)] = [:]
    let clock = ContinuousClock(), begin = clock.now
    // Longer than any match can last.
    let limit = Int(1500 / config.stormPace) * tickRate
    while sim.state.phase != .finished, times.count < limit {
      // Time of this thread alone, so that other programs on the machine do not count.
      let t = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
      let events = sim.step(inputs: [:])
      let took = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - t) * 1e-6
      times.append(took)
      if took > s.slowestMs { s.slowestMs = took; s.slowestTick = sim.state.tick }
      if realTime { Thread.sleep(until: Date(timeIntervalSinceNow: max(0, 1.0 / Double(tickRate) - took / 1000))) }
      for e in events {
        switch e {
        case .phaseChanged(.airship): jumped = sim.state.tick
        case .eliminated(let p, _, let kind, _):
          let cause = sim.state.player(p)?.cause ?? .none
          s.eliminations[cause == .player ? kind == .none ? "fists" : "\(kind)" : "\(cause)", default: 0] += 1
          let n = sim.state.aliveCount
          if [30, 20, 10, 5, 3, 2, 1].contains(n), s.left["\(n)"] == nil { s.left["\(n)"] = seconds(sim.state.tick - jumped) }
        case .shot(_, let k, _, _): s.shots["\(k)", default: 0] += 1
        case .melee(let p, _): s.shots[sim.state.player(p)?.weapon.strikeKind == .hockeyStick ? "hockeyStick" : "fists", default: 0] += 1
        case .thrown(_, let k, _): s.shots["\(k)", default: 0] += 1
        case .damage(_, let by, let n, _, _, _): s.damage[by == .none ? "storm and falls" : "players", default: 0] += Double(n)
        case .pickup: s.pickups += 1
        case .containerOpened: s.containers += 1
        case .door(_, _, true): s.doors += 1
        case .supplyLanded: s.supplies += 1
        case .glassBroken: s.glass += 1
        case .used: s.heals += 1
        case .landed(_, let v, _) where v > 0: s.landings += 1
        case .victory(let p): s.winner = sim.state.player(p)?.name ?? "?"
        default: break
        }
      }
      // Somebody who tries to walk but has not moved for ten seconds.
      if sim.state.tick % 60 == 0 {
        for (i, p) in sim.state.players.enumerated() where p.isAlive && p.mode == .grounded {
          let tries = simd_length(sim.inputs[i].move) > 0.5, old = watch[p.id] ?? (p.position, 0)
          if tries, simd_distance(old.0, p.position) < 0.8 {
            watch[p.id] = (old.0, old.1 + 1)
            if old.1 + 1 == 10 { s.stuck += 1 }
          } else { watch[p.id] = (p.position, 0) }
        }
      }
    }
    let wall = Double((clock.now - begin).components.seconds) + Double((clock.now - begin).components.attoseconds) * 1e-18
    s.ticks = times.count
    s.seconds = seconds(sim.state.tick - jumped)
    s.ticksPerSecond = Double(times.count) / max(wall, 1e-9)
    s.averageMs = times.reduce(0, +) / Double(max(times.count, 1))
    s.p99Ms = times.sorted()[max(0, times.count * 99 / 100 - 1)]
    s.rescues = sim.rescues
    return s
  }

  private static func seconds(_ t: UInt32) -> Double { Double(t) / Double(tickRate) }
  static func clock(_ s: Double) -> String { String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) }
  static func ms(_ x: Double) -> String { String(format: "%.2f ms", x) }

  private static func print(_ s: Summary) {
    func list(_ d: [String: Int]) -> String { d.sorted { ($1.value, $0.key) < ($0.value, $1.key) }.map { "\($0.key) \($0.value)" }.joined(separator: ", ") }
    let left = s.left.sorted { Int($0.key)! > Int($1.key)! }.map { "\($0.key) left at \(clock($0.value))" }.joined(separator: ", ")
    Swift.print("""
      seed \(s.seed): \(s.winner) wins after \(clock(s.seconds))
        \(left)
        knocked out by: \(list(s.eliminations))
        used: \(list(s.shots))
        damage: \(s.damage.sorted { $0.key < $1.key }.map { "\($0.key) \(Int($0.value))" }.joined(separator: ", "))
        \(s.pickups) pickups, \(s.containers) containers, \(s.doors) doors opened, \(s.supplies) supply crates, \(s.glass) panes broken, \(s.heals) heals, \(s.stuck) times stuck, \(s.rescues) fell out of the world
        \(s.ticks) ticks at \(Int(s.ticksPerSecond)) per second; average \(ms(s.averageMs)), 99th percentile \(ms(s.p99Ms)), slowest \(ms(s.slowestMs)) (tick \(s.slowestTick))
      """)
  }
  private static func print(_ s: String) { Swift.print(s) }
}
