import Foundation
import HFCore
import simd

/// Where somebody was at one moment.
struct Placement {
  /// Relative to the airship while aboard.
  var position = SIMD3<Float>(0, 0, 0)
  var velocity = SIMD3<Float>(0, 0, 0)
  var yaw: Float = 0
  var pitch: Float = 0
  var crouch: Float = 0
  var step: Float = 0
  var aboard = false
}

/// The last moments of another player, for showing it in smooth motion a little later.
struct PlayerTrack {
  /// Where a place on a train or in a lift at some tick has moved to by the tick of the picture. Between two samples of somebody
  /// who rides along, only the steps relative to the ride are left to smooth.
  typealias Ride = (_ position: SIMD3<Float>, _ tick: Double) -> SIMD3<Float>

  /// Ticks for which somebody goes on at the last known speed when no news arrives.
  static let maxExtrapolation = 9.0
  /// A larger mistake than this many metres is corrected at once, a smaller one gradually.
  private static let maxOffset: Float = 5

  private var samples: [(tick: UInt32, at: Placement)] = []
  private var offset = SIMD3<Float>(0, 0, 0)

    /// `time` is the moment that is being shown.
  mutating func add(_ p: Placement, tick: UInt32, shownAt time: Double, ride: Ride) {
    guard samples.last.map({ tick > $0.tick }) ?? true else { return }
    let before = samples.isEmpty ? nil : place(at: time, ride)
    samples.append((tick, p))
    while samples.count > 2, Double(samples[1].tick) <= time || samples.count > 24 { samples.removeFirst() }
    guard let before else { return }
    // If the new sample shows that the guess of the last frames was wrong, the difference fades out.
    let after = place(at: time, ride)
    offset += before.position - after.position
    if before.aboard != after.aboard || simd_length(offset) > PlayerTrack.maxOffset { offset = .zero }
  }

  mutating func fade() { offset = simd_length_squared(offset) < 1e-6 ? .zero : offset * 0.85 }

  func placement(at time: Double, ride: Ride) -> Placement {
    var p = place(at: time, ride)
    p.position += offset
    return p
  }

  private func place(at time: Double, _ ride: Ride) -> Placement {
    func sample(_ i: Int) -> Placement {
      var p = samples[i].at
      if !p.aboard { p.position = ride(p.position, Double(samples[i].tick)) }
      return p
    }
    guard let last = samples.last else { return Placement() }
    if time >= Double(last.tick) {
      var p = sample(samples.count - 1)
      if !p.aboard { p.position += p.velocity * Float(min(time - Double(last.tick), PlayerTrack.maxExtrapolation) / 60) }
      return p
    }
    guard let i = samples.lastIndex(where: { Double($0.tick) <= time }) else { return sample(0) }
    let a = sample(i), b = sample(i + 1)
    let ticks = Float(samples[i + 1].tick - samples[i].tick), seconds = ticks / 60, t = Float(time - Double(samples[i].tick)) / ticks
    // Nobody can have run this far, so it was a jump: stay until it happens.
    if a.aboard != b.aboard || simd_distance(a.position, b.position) > (simd_length(a.velocity) + simd_length(b.velocity)) * seconds + 2 { return a }
    var p = Placement()
    if ticks <= 3 { p.position = lerp(a.position, b.position, t) } else {
      // Through both points at the right speeds.
      let t2 = t * t, t3 = t2 * t
      let position = a.position * (2 * t3 - 3 * t2 + 1) + b.position * (3 * t2 - 2 * t3)
      p.position = position + (a.velocity * (t3 - 2 * t2 + t) + b.velocity * (t3 - t2)) * seconds
    }
    p.velocity = lerp(a.velocity, b.velocity, t)
    p.yaw = lerpAngle(a.yaw, b.yaw, t)
    p.pitch = lerp(a.pitch, b.pitch, t)
    p.crouch = lerp(a.crouch, b.crouch, t)
    p.step = lerp(a.step, b.step, t)
    p.aboard = a.aboard
    return p
  }
}
