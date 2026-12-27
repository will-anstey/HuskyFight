import Accelerate
import Foundation
import Synchronization

/// Everything that happens on the audio thread. For loudspeakers there is one node, and the mixer pans. For headphones each spatial voice has a
/// node of its own next to the stereo bed; whoever asks first in a cycle makes the mixer render all of them, so the reverb hears every voice
/// without delay and nothing depends on the order.
final class Mixer: @unchecked Sendable {
  static let spatial = 48, flat = 16, streaming = 16, most = 8192

  /// First the ones with a place in the world, then the stereo ones.
  let voices = (0..<(Mixer.spatial + Mixer.flat)).map { _ in Voice() }
  let streams = (0..<Mixer.streaming).map { _ in Stream() }
  let reverb: Reverb
  /// Samples rendered since the start, which is the engine's clock.
  let clock = Atomic<Int>(0)
  /// Nanoseconds spent in render.
  let busy = Atomic<Int>(0)
  /// Whether spatial voices go to nodes of their own. Changes only while the engine stands still.
  var binaural = false
  /// Voices heard in the last cycle.
  let sounding = Atomic<Int>(0)

  private let samples: UnsafeMutablePointer<Float>           // spatial voices, one after another
  private let audible: UnsafeMutablePointer<Bool>
  private let bed: UnsafeMutablePointer<Float>, wet: UnsafeMutablePointer<Float>, spare: UnsafeMutablePointer<Float>
  private let served: UnsafeMutablePointer<Bool>
  private var frames = 0

  init(reverb: Reverb) {
    self.reverb = reverb
    samples = .allocate(capacity: Self.spatial * Self.most)
    samples.initialize(repeating: 0, count: Self.spatial * Self.most)
    audible = .allocate(capacity: Self.spatial)
    audible.initialize(repeating: false, count: Self.spatial)
    bed = .allocate(capacity: 2 * Self.most); bed.initialize(repeating: 0, count: 2 * Self.most)
    wet = .allocate(capacity: Self.most); wet.initialize(repeating: 0, count: Self.most)
    spare = .allocate(capacity: 2 * Self.most); spare.initialize(repeating: 0, count: 2 * Self.most)
    served = .allocate(capacity: Self.spatial + 1)
    served.initialize(repeating: true, count: Self.spatial + 1)
  }
  deinit { [samples, bed, wet, spare].forEach { $0.deallocate() }; audible.deallocate(); served.deallocate() }

  /// Samples of spatial voice i, or nil if it is silent.
  func pull(_ i: Int, _ n: Int) -> UnsafePointer<Float>? {
    begin(i, n)
    return audible[i] ? UnsafePointer(samples + i * Self.most) : nil
  }

  /// Everything that is not spatial, left and right.
  func pullBed(_ n: Int) -> (UnsafePointer<Float>, UnsafePointer<Float>) {
    begin(Self.spatial, n)
    return (UnsafePointer(bed), UnsafePointer(bed + Self.most))
  }

  private func begin(_ who: Int, _ n: Int) {
    if served[who] || n != frames { render(n) }
    served[who] = true
  }

  private func render(_ n: Int) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    frames = n
    for i in 0...Self.spatial { served[i] = false }
    let k = vDSP_Length(n), l = bed, r = bed + Self.most
    vDSP_vclr(wet, 1, k); vDSP_vclr(l, 1, k); vDSP_vclr(r, 1, k)
    var count = 0
    for i in 0..<Self.spatial {
      audible[i] = voices[i].render(n, samples + i * Self.most, spare, wet)
      if audible[i] {
        count += 1
        if !binaural { voices[i].pan(n, samples + i * Self.most, l, r) }
      }
    }
    for v in voices[Self.spatial...] where v.render(n, spare, spare + Self.most, wet) {
      count += 1
      if v.sound.channels == 2 {
        vDSP_vadd(spare, 1, l, 1, l, 1, k)
        vDSP_vadd(spare + Self.most, 1, r, 1, r, 1, k)
      } else {
        var c: Float = 0.7071
        vDSP_vsma(spare, 1, &c, l, 1, l, 1, k)
        vDSP_vsma(spare, 1, &c, r, 1, r, 1, k)
      }
    }
    let now = clock.load(ordering: .relaxed)
    for s in streams { s.render(n, l, r, now: now) }
    reverb.render(n, wet, l, r)
    sounding.store(count, ordering: .relaxed)
    clock.wrappingAdd(n, ordering: .releasing)
    busy.wrappingAdd(Int(DispatchTime.now().uptimeNanoseconds - t0), ordering: .relaxed)
  }
}
