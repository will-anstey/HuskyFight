import Accelerate
import Foundation
import Synchronization

/// A number that the control thread writes and the audio thread reads, without a lock.
struct Shared: ~Copyable, Sendable {
  private let bits: Atomic<UInt32>
  init(_ v: Float) { bits = Atomic(v.bitPattern) }
  var value: Float {
    get { Float(bitPattern: bits.load(ordering: .relaxed)) }
    nonmutating set { bits.store(newValue.bitPattern, ordering: .relaxed) }
  }
}

/// Plays one sound from memory: pitch, level, low-pass, reverb send and an exact start. The control thread fills in `sound` while the voice
/// is idle and then arms it; after that it only touches the shared values until the audio thread reports `done`.
final class Voice: @unchecked Sendable {
  enum Phase { static let idle = 0, armed = 1, playing = 2, done = 3 }
  struct Source {
    var samples: UnsafePointer<Int16>
    var frames: Int, channels: Int
    var loops: Bool
    /// Samples to wait before the start.
    var delay = 0
    /// Where in the sound to begin.
    var start = 0
  }

  let phase = Atomic<Int>(Phase.idle)
  var sound = Source(samples: UnsafePointer(bitPattern: 8)!, frames: 0, channels: 1, loops: false)
  let gain = Shared(0), send = Shared(0), cutoff = Shared(20000), rate = Shared(1)
  /// Share of each loudspeaker, when the mixer does the panning.
  let left = Shared(0.7071), right = Shared(0.7071)
  /// Asks for a short fade and then silence.
  let release = Atomic<Bool>(false)

  // Audio thread.
  private var position = 0.0, wait = 0
  private var g: Float = 0, w: Float = 0, a: Float = 1, step = 1.0
  private var l1: Float = 0, l2: Float = 0, r1: Float = 0, r2: Float = 0
  private var pl: Float = 0, pr: Float = 0

  private static func coefficient(_ hz: Float) -> Float { hz >= 16000 ? 1 : 1 - exp(-2 * .pi * hz * 1.55 / 48000) }

  /// Overwrites l (and r for a stereo sound) with n samples and adds to the reverb input. False if there was nothing to play.
  func render(_ n: Int, _ l: UnsafeMutablePointer<Float>, _ r: UnsafeMutablePointer<Float>, _ wet: UnsafeMutablePointer<Float>) -> Bool {
    var p = phase.load(ordering: .acquiring)
    if p == Phase.armed {
      (position, wait) = (Double(sound.start), sound.delay)
      (g, w, a, step) = (gain.value, send.value, Self.coefficient(cutoff.value), Double(rate.value))
      (l1, l2, r1, r2) = (0, 0, 0, 0)
      (pl, pr) = (left.value, right.value)
      p = Phase.playing
      phase.store(p, ordering: .releasing)
    }
    guard p == Phase.playing else { return false }
    let stop = release.load(ordering: .relaxed)
    if wait >= n {
      wait -= n
      if stop { phase.store(Phase.done, ordering: .releasing) }
      return false
    }
    let first = wait
    wait = 0
    let stereo = sound.channels == 2
    vDSP_vclr(l, 1, vDSP_Length(n))
    if stereo { vDSP_vclr(r, 1, vDSP_Length(n)) }

    // Read the samples at the wanted speed.
    var i = first, ended = false
    let end = Double(sound.frames), target = Double(rate.value), slope = (target - step) / Double(n)
    while i < n {
      if position >= end {
        if sound.loops { position -= end } else { ended = true; break }
      }
      let whole = position.rounded(.down) == position
      if step == 1, target == 1, whole {
        let k = min(n - i, sound.frames - Int(position)), s = sound.samples + Int(position) * sound.channels
        vDSP_vflt16(s, sound.channels, l + i, 1, vDSP_Length(k))
        if stereo { vDSP_vflt16(s + 1, 2, r + i, 1, vDSP_Length(k)) }
        position += Double(k)
        i += k
        continue
      }
      while i < n, position < end {
        let ip = Int(position), t = Float(position - Double(ip))
        l[i] = interpolate(ip, t, 0)
        if stereo { r[i] = interpolate(ip, t, 1) }
        step += slope
        position += step
        i += 1
      }
    }
    step = target

    // Filter, level and send.
    let goal = stop ? 0 : gain.value, goalW = send.value, goalA = Self.coefficient(cutoff.value)
    let count = Float(n - first), dg = (goal - g) / count, dw = (goalW - w) / count, da = (goalA - a) / count
    let scale: Float = 1 / 32768
    if a == 1, goalA == 1 {
      for j in first..<n {
        g += dg; w += dw
        let x = l[j] * scale * g
        l[j] = x
        if stereo { let y = r[j] * scale * g; r[j] = y; wet[j] += (x + y) * 0.5 * w } else { wet[j] += x * w }
      }
    } else {
      for j in first..<n {
        g += dg; w += dw; a += da
        l1 += a * (l[j] * scale - l1); l2 += a * (l1 - l2)
        let x = l2 * g
        l[j] = x
        if stereo {
          r1 += a * (r[j] * scale - r1); r2 += a * (r1 - r2)
          let y = r2 * g
          r[j] = y
          wet[j] += (x + y) * 0.5 * w
        } else { wet[j] += x * w }
      }
    }
    (g, w, a) = (goal, goalW, goalA)
    if ended || stop { phase.store(Phase.done, ordering: .releasing) }
    return true
  }

  /// Adds the mono samples that render just made to a stereo pair. The direction is right from the first sample on and glides afterwards.
  func pan(_ n: Int, _ s: UnsafePointer<Float>, _ l: UnsafeMutablePointer<Float>, _ r: UnsafeMutablePointer<Float>) {
    let a = left.value, b = right.value
    var dl = (a - pl) / Float(n), dr = (b - pr) / Float(n)
    vDSP_vrampmuladd(s, 1, &pl, &dl, l, 1, vDSP_Length(n))
    vDSP_vrampmuladd(s, 1, &pr, &dr, r, 1, vDSP_Length(n))
    (pl, pr) = (a, b)
  }

  /// Four-point Hermite. Packs have silence around each sound; loops wrap.
  @inline(__always) private func interpolate(_ ip: Int, _ t: Float, _ c: Int) -> Float {
    let ch = sound.channels
    @inline(__always) func at(_ k: Int) -> Float {
      var q = ip + k
      if sound.loops { if q < 0 { q += sound.frames } else if q >= sound.frames { q -= sound.frames } }
      return Float(sound.samples[q * ch + c])
    }
    let y0 = at(-1), y1 = at(0), y2 = at(1), y3 = at(2)
    let c1 = 0.5 * (y2 - y0), c2 = y0 - 2.5 * y1 + 2 * y2 - 0.5 * y3, c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
    return ((c3 * t + c2) * t + c1) * t + y1
  }
}
