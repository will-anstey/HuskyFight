import Accelerate
import Foundation
import Synchronization

/// Convolution reverb with one impulse response for each kind of space. When the listener walks into another space, new sound feeds the new
/// one while the old one rings out. Uniformly partitioned: 512 new samples cost one FFT and a few hundred multiplications for each partition.
final class Reverb: @unchecked Sendable {
  static let block = 512
  private static let half = vDSP_Length(9), n = 1024

  /// The spectrum of a stereo impulse response, cut into pieces of 512 samples.
  private struct Space {
    var parts: Int
    var re: [UnsafeMutablePointer<Float>], im: [UnsafeMutablePointer<Float>]      // left, right
    var ends: [UnsafeMutablePointer<Float>]                                      // DC and Nyquist, which the packed format stores together
  }

  private final class Slot {
    var space = -1
    var gain: Float = 0
    let re: UnsafeMutablePointer<Float>, im: UnsafeMutablePointer<Float>, ends: UnsafeMutablePointer<Float>
    let last = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.block)
    var head = 0
    /// Blocks since anything went in.
    var quiet = 1 << 20
    init(parts: Int) {
      re = .allocate(capacity: parts * Reverb.block); im = .allocate(capacity: parts * Reverb.block); ends = .allocate(capacity: parts * 2)
      clear(parts)
    }
    func clear(_ parts: Int) {
      vDSP_vclr(re, 1, vDSP_Length(parts * Reverb.block)); vDSP_vclr(im, 1, vDSP_Length(parts * Reverb.block)); vDSP_vclr(ends, 1, vDSP_Length(parts * 2))
      vDSP_vclr(last, 1, vDSP_Length(Reverb.block))
      head = 0
    }
    deinit { re.deallocate(); im.deallocate(); ends.deallocate(); last.deallocate() }
  }

  /// Which space to use; the control thread sets it.
  let wanted = Atomic<Int>(-1)

  private let fft = vDSP_create_fftsetup(10, FFTRadix(kFFTRadix2))!
  private var spaces: [Space] = []
  private var slots: [Slot] = []
  private var longest = 1
  // Input and output wait here so that any block size works.
  private let input = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.block)
  private var filled = 0
  private let ring: [UnsafeMutablePointer<Float>]
  private static let ringSize = 16384
  private var wrote = 0, read = 0, padded = false
  private let time = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.n)
  private let tr = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.block), ti = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.block)
  private let ar = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.block), ai = UnsafeMutablePointer<Float>.allocate(capacity: Reverb.block)

  /// responses are interleaved stereo with a level in decibels.
  init(_ responses: [Bank.Take?]) {
    let b = Self.block, n = Self.n
    ring = (0..<2).map { _ in let p = UnsafeMutablePointer<Float>.allocate(capacity: Self.ringSize); p.initialize(repeating: 0, count: Self.ringSize); return p }
    for t in responses {
      guard let t, let s = t.samples, t.channels == 2 else { spaces.append(Space(parts: 0, re: [], im: [], ends: [])); continue }
      let parts = (t.frames + b - 1) / b
      longest = max(longest, parts)
      var sp = Space(parts: parts, re: [], im: [], ends: [])
      let scale = HFAudio.gain(t.gain) / 32768 / Float(4 * n)
      for c in 0..<2 {
        let re = UnsafeMutablePointer<Float>.allocate(capacity: parts * b), im = UnsafeMutablePointer<Float>.allocate(capacity: parts * b)
        let ends = UnsafeMutablePointer<Float>.allocate(capacity: parts * 2)
        for p in 0..<parts {
          vDSP_vclr(time, 1, vDSP_Length(n))
          for i in 0..<min(b, t.frames - p * b) { time[i] = Float(s[(p * b + i) * 2 + c]) * scale }
          forward(re + p * b, im + p * b, ends + p * 2)
        }
        sp.re.append(re); sp.im.append(im); sp.ends.append(ends)
      }
      spaces.append(sp)
    }
    slots = (0..<3).map { _ in Slot(parts: longest) }
  }

  deinit {
    for s in spaces { (s.re + s.im + s.ends).forEach { $0.deallocate() } }
    ring.forEach { $0.deallocate() }
    [input, time, tr, ti, ar, ai].forEach { $0.deallocate() }
    vDSP_destroy_fftsetup(fft)
  }

  /// FFT of `time`. Bin 0 of the packed result holds DC and Nyquist; they move to `ends` so that plain complex products work.
  private func forward(_ re: UnsafeMutablePointer<Float>, _ im: UnsafeMutablePointer<Float>, _ ends: UnsafeMutablePointer<Float>) {
    var z = DSPSplitComplex(realp: re, imagp: im)
    time.withMemoryRebound(to: DSPComplex.self, capacity: Self.block) { vDSP_ctoz($0, 2, &z, 1, vDSP_Length(Self.block)) }
    vDSP_fft_zrip(fft, &z, 1, 10, FFTDirection(kFFTDirection_Forward))
    (ends[0], ends[1]) = (re[0], im[0])
    (re[0], im[0]) = (0, 0)
  }

  /// Adds the reverb of n samples of wet to l and r.
  func render(_ n: Int, _ wet: UnsafePointer<Float>, _ l: UnsafeMutablePointer<Float>, _ r: UnsafeMutablePointer<Float>) {
    // Blocks of another size than ours need one block in reserve, which makes the reverb about 10 ms late.
    if !padded, n % Self.block != 0 {
      padded = true
      for c in 0..<2 { for i in 0..<Self.block { ring[c][(wrote + i) & (Self.ringSize - 1)] = 0 } }
      wrote += Self.block
    }
    var i = 0
    while i < n {
      let k = min(n - i, Self.block - filled)
      memcpy(input + filled, wet + i, k * 4)
      filled += k
      i += k
      if filled == Self.block { process(); filled = 0 }
    }
    for i in 0..<n {
      let q = (read + i) & (Self.ringSize - 1)
      l[i] += ring[0][q]
      r[i] += ring[1][q]
    }
    read += n
  }

  private func process() {
    let b = Self.block, want = wanted.load(ordering: .relaxed)
    if want >= 0, want < spaces.count, spaces[want].parts > 0, !slots.contains(where: { $0.space == want }) {
      // The slot that has been silent for longest takes the new space.
      let s = slots.max { $0.quiet < $1.quiet }!
      s.space = want
      s.gain = 0
      s.clear(longest)
      s.quiet = 0
    }
    for c in 0..<2 { for i in 0..<b { ring[c][(wrote + i) & (Self.ringSize - 1)] = 0 } }
    for s in slots where s.space >= 0 {
      let sp = spaces[s.space], goal: Float = s.space == want ? 1 : 0
      let from = s.gain, to = goal > from ? min(goal, from + 0.06) : max(goal, from - 0.06)       // about 0.2 s
      s.quiet = from == 0 && to == 0 ? s.quiet + 1 : 0
      if s.quiet > sp.parts + 1 { continue }
      s.gain = to
      // The new half goes behind the last one, faded in or out.
      memcpy(time, s.last, b * 4)
      let d = (to - from) / Float(b)
      for i in 0..<b { s.last[i] = input[i] * (from + d * Float(i)) }
      memcpy(time + b, s.last, b * 4)
      forward(s.re + s.head * b, s.im + s.head * b, s.ends + s.head * 2)
      for c in 0..<2 {
        vDSP_vclr(ar, 1, vDSP_Length(b)); vDSP_vclr(ai, 1, vDSP_Length(b))
        var acc = DSPSplitComplex(realp: ar, imagp: ai), sum = acc, dc: Float = 0, ny: Float = 0
        for p in 0..<sp.parts {
          let h = s.head - p < 0 ? s.head - p + longest : s.head - p
          var x = DSPSplitComplex(realp: s.re + h * b, imagp: s.im + h * b), y = DSPSplitComplex(realp: sp.re[c] + p * b, imagp: sp.im[c] + p * b)
          vDSP_zvma(&x, 1, &y, 1, &acc, 1, &sum, 1, vDSP_Length(b))
          dc += s.ends[h * 2] * sp.ends[c][p * 2]
          ny += s.ends[h * 2 + 1] * sp.ends[c][p * 2 + 1]
        }
        (ar[0], ai[0]) = (dc, ny)
        vDSP_fft_zrip(fft, &acc, 1, 10, FFTDirection(kFFTDirection_Inverse))
        time.withMemoryRebound(to: DSPComplex.self, capacity: b) { vDSP_ztoc(&acc, 1, $0, 2, vDSP_Length(b)) }
        for i in 0..<b { ring[c][(wrote + i) & (Self.ringSize - 1)] += time[b + i] }
      }
      s.head = s.head + 1 == longest ? 0 : s.head + 1
    }
    wrote += b
  }
}
