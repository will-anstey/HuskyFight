import HFCore
import simd

/// Finds routes for many bots, a few steps per tick, so that no single tick takes long. Results depend only on the order of requests.
public final class NavPlanner {
  private struct Job { var from, to: SIMD3<Float>; var options: NavOptions }

  private let nav: NavWorld
  private let scratch: NavScratch
  private var jobs: [Job?]
  private var results: [NavPath?]
  private var answered: [Bool]
  private var queue: [Int] = []
  private var active = -1
  private var ends: (a: (polygon: Int, point: SIMD3<Float>), b: (polygon: Int, point: SIMD3<Float>))?
  /// How many routes were found or not, and how many steps that took, for tuning.
  public private(set) var found = 0, failed = 0, steps = 0
  /// Of those that were not found, the steps, and what was asked for.
  public private(set) var wasted = 0
  public private(set) var vain: [(from: SIMD3<Float>, to: SIMD3<Float>, steps: Int)] = []

  /// `slots` is how many requests can wait at the same time; each asker uses one number below it.
  public init(_ nav: NavWorld, slots: Int) {
    self.nav = nav
    scratch = NavScratch(links: nav.mesh.links.count)
    jobs = Array(repeating: nil, count: slots)
    results = Array(repeating: nil, count: slots)
    answered = Array(repeating: false, count: slots)
  }

  /// How many routes are still to be found.
  public var waiting: Int { queue.count + (active < 0 ? 0 : 1) }

  /// Asks for a route. An earlier request of the same asker is forgotten. Urgent ones are answered before all others.
  public func request(_ slot: Int, from: SIMD3<Float>, to: SIMD3<Float>, options: NavOptions = NavOptions(), urgent: Bool = false) {
    jobs[slot] = Job(from: from, to: to, options: options)
    answered[slot] = false
    results[slot] = nil
    if slot == active { active = -1 }
    if urgent {
      queue.removeAll { $0 == slot }
      queue.insert(slot, at: 0)
    } else if !queue.contains(slot) { queue.append(slot) }
  }

  public func isWaiting(_ slot: Int) -> Bool { jobs[slot] != nil }

  /// The answer, once. `.some(nil)` means that there is no ground at one of the ends.
  public func take(_ slot: Int) -> NavPath?? {
    guard answered[slot] else { return nil }
    answered[slot] = false
    defer { results[slot] = nil }
    return .some(results[slot])
  }

  /// Works on the requests in the order in which they came in.
  public func advance(steps budget: Int) {
    var left = budget
    while left > 0 {
      if active < 0 {
        guard !queue.isEmpty else { return }
        active = queue.removeFirst()
        guard let j = jobs[active] else { active = -1; continue }
        left -= 60
        guard let a = nav.standing(j.from) ?? nav.standing(j.from, reach: 6), let b = nav.standing(j.to, reach: 1.5) else { answer(nil); continue }
        ends = (a, b)
        nav.mesh.begin(from: a.point, a.polygon, to: b.point, b.polygon, j.options, scratch)
      }
      let before = scratch.steps, p = nav.mesh.advance(scratch, steps: max(left, 1))
      left -= scratch.steps - before
      steps += scratch.steps - before
      if p == .running { continue }
      var path = NavPath()
      let (a, b) = ends!
      path.complete = p == .found
      let end = path.complete ? b.point : scratch.chain.last.map { nav.mesh.landing(Int($0)) } ?? a.point
      nav.mesh.corners(from: a.point, a.polygon, to: end, chain: scratch.chain, into: &path)
      left -= 40 + scratch.chain.count
      if path.complete { found += 1 } else {
        failed += 1
        wasted += scratch.steps
        if vain.count < 400 { vain.append((a.point, b.point, scratch.steps)) }
      }
      answer(path)
    }
  }

  private func answer(_ p: NavPath?) {
    results[active] = p
    answered[active] = true
    jobs[active] = nil
    active = -1
  }
}
