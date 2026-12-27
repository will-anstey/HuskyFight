import Foundation

/// How far the host's tick counter is, judged by when its snapshots arrive.
/// The quickest ones tell the most, because the others were held up on the way.
struct HostClock {
  private var samples: [(arrival: Double, offset: Double)] = []
  /// Ticks by which the slow snapshots of the last seconds came later than the quick ones.
  private(set) var jitter = 0.0

  var lastArrival: Double { samples.last?.arrival ?? 0 }

  mutating func add(tick: UInt32, arrival: Double) {
    samples.append((arrival, Double(tick) - arrival * 60))
    if let first = samples.first, first.arrival < arrival - 4 { samples.removeAll { $0.arrival < arrival - 3 } }
    let sorted = samples.map(\.offset).sorted()
    jitter = sorted[sorted.count - 1] - sorted[sorted.count / 20]
  }

  /// The tick whose snapshot would arrive at this moment if nothing held it up.
  func tick(at now: Double) -> Double {
    guard let last = samples.last else { return 0 }
    // A host that stutters falls behind for good, so what was true a second ago does not count.
    var best = last.offset
    for s in samples.reversed() { if s.arrival < last.arrival - 0.7 { break }; best = max(best, s.offset) }
    return now * 60 + best
  }
}

/// The moment at which the others are shown: about 100 ms in the past, so that there is nearly always a later sample to move towards.
struct RenderClock {
  static let shortest = 6.0, longest = 15.0
  /// In ticks of the host.
  private(set) var time = 0.0
  private(set) var delay = shortest

  mutating func advance(_ clock: HostClock, now: Double) {
    // Two snapshots may get lost in a row. On a network that delivers irregularly there is some more in reserve.
    let wanted = min(max(RenderClock.shortest, 4 + clock.jitter), RenderClock.longest)
    delay += (wanted - delay) * (wanted > delay ? 0.1 : 0.004)
    let target = clock.tick(at: now) - delay, error = target - (time + 1)
    // A little faster or slower goes unnoticed, a jump does not.
    if abs(error) > 15 { time = target } else { time += 1 + min(max(error * 0.05, -0.1), 0.1) }
  }
}

/// Keeps the local player just far enough ahead of the host for every input to arrive before its tick.
struct InputLead {
  /// Inputs that the host should have in store at the worst moment.
  private static let wanted = 1...2
  private var lowest = Int.max
  private var since = -Double.infinity
  /// What the host reports before this moment was not yet affected by the last correction.
  private var blindUntil = -Double.infinity
  private var extra = 0
  private var surplus = 0
  private var sinceSkip = 0

  /// `margin` is how many ticks of input the host had in store when it made a snapshot.
  mutating func observe(_ margin: Int, now: Double, roundTrip: Double) {
    guard now >= blindUntil else { return }
    if lowest == .max { since = now }
    lowest = min(lowest, margin)
    if lowest < InputLead.wanted.lowerBound {
      // Every late input is a moment in which the host has to guess.
      extra = min(InputLead.wanted.lowerBound - lowest, 12)
      surplus = 0
    } else if now - since > 2 {
      surplus = max(0, lowest - InputLead.wanted.upperBound + 1) / 2
    } else { return }
    lowest = .max
    blindUntil = now + (extra > 0 ? roundTrip + 0.05 : 0)
  }

  /// How many ticks to run now: nearly always 1.
  mutating func steps() -> Int {
    if extra > 0 { defer { extra = 0 }; return 1 + extra }
    sinceSkip += 1
    if surplus > 0, sinceSkip > 8 { surplus -= 1; sinceSkip = 0; return 0 }
    return 1
  }

  mutating func restart() { self = InputLead() }
}
