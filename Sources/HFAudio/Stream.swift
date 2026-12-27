import Accelerate
import AVFoundation
import Foundation
import Synchronization

/// A long sound played from disk. The loader thread keeps the next second of it in a ring buffer. Positions count samples since the start and
/// never wrap, so streams that were started together stay together even if one of them runs dry for a moment.
final class Stream: @unchecked Sendable {
  enum Phase { static let free = 0, opening = 1, ready = 2, playing = 3, done = 4, closing = 5 }
  static let size = 1 << 16, chunk = 4096
  /// Context decoded and thrown away before a jump, so that the codec has settled.
  private static let settle = 4096
  /// Length of the blend from the end of a loop into its start. Both are the same sound, but the codec leaves them a little different.
  private static let blend = 1024

  let phase = Atomic<Int>(Phase.free)
  /// Set by the control thread while the stream is free.
  var take: Bank.Take?
  var loops = false
  var from = 0
  /// Where the fade is heading, 0 or 1, and how fast in 1/s.
  let goal = Shared(0), speed = Shared(1)
  /// Level at full fade.
  let gain = Shared(0)
  /// Where the fade is now. Written by the audio thread.
  let fade = Shared(0)
  /// Time on the mixer's clock at which it starts. Streams with the same time run in step from the first sample on.
  let begin = Atomic<Int>(0)

  private let written = Atomic<Int>(0), read = Atomic<Int>(0), total = Atomic<Int>(.max)
  private let ring: UnsafeMutablePointer<Float>          // left, then right
  // Loader thread.
  private var file: AVAudioFile?
  private var next = 0
  private var closed: UInt64 = 0
  private var after = [Float](repeating: 0, count: 2 * Stream.blend)     // what the file goes on with behind the end of the loop, left and right
  private let buffer = AVAudioPCMBuffer(pcmFormat: AVAudioFormat(standardFormatWithSampleRate: Bank.rate, channels: 2)!, frameCapacity: AVAudioFrameCount(Stream.chunk))!
  // Audio thread.
  private var g: Float = 0

  init() {
    ring = .allocate(capacity: Self.size * 2)
    ring.initialize(repeating: 0, count: Self.size * 2)
  }
  deinit { ring.deallocate() }

  /// Samples played since the start.
  var position: Int { read.load(ordering: .relaxed) }

  /// Loader thread: opens, refills or closes. True if there is more to do right away.
  func service(patient: Bool) -> Bool {
    switch phase.load(ordering: .acquiring) {
    case Phase.opening:
      if file == nil {
        guard let t = take, let f = try? AVAudioFile(forReading: t.file, commonFormat: .pcmFormatFloat32, interleaved: false) else {
          audioLog.error("cannot stream \(self.take?.file.lastPathComponent ?? "nothing", privacy: .public)")
          take = nil
          phase.store(Phase.free, ordering: .releasing)
          return false
        }
        file = f
        next = from
        written.store(0, ordering: .relaxed); read.store(0, ordering: .relaxed); fade.value = 0
        total.store(loops ? .max : t.frames - from, ordering: .relaxed)
        g = 0
        seek(from)
      }
      fill(3)
      if written.load(ordering: .relaxed) >= 3 * Self.chunk || next >= take!.frames { phase.store(Phase.ready, ordering: .releasing) }
      return true
    case Phase.ready, Phase.playing: return fill(2)
    case Phase.closing:
      let now = DispatchTime.now().uptimeNanoseconds
      if closed == 0 { closed = now }
      guard !patient || now - closed > 100_000_000 else { return false }            // the audio thread may still be inside
      (file, take, closed) = (nil, nil, 0)
      phase.store(Phase.free, ordering: .releasing)
      return false
    default: return false
    }
  }

  private func seek(_ frame: Int) {
    guard let f = file, let t = take else { return }
    let back = min(Self.settle, t.start + frame)
    f.framePosition = AVAudioFramePosition(t.start + frame - back)
    var left = back
    while left > 0 { guard (try? f.read(into: buffer, frameCount: AVAudioFrameCount(min(left, Self.chunk)))) != nil, buffer.frameLength > 0 else { return }; left -= Int(buffer.frameLength) }
  }

  /// Called at the end of the loop, before the jump. False if the file has nothing more, and then there is nothing to blend.
  private func readOn() -> Bool {
    guard let f = file, (try? f.read(into: buffer, frameCount: AVAudioFrameCount(Self.blend))) != nil, buffer.frameLength == Self.blend, let d = buffer.floatChannelData else { return false }
    for c in 0..<2 { for i in 0..<Self.blend { after[c * Self.blend + i] = d[buffer.format.channelCount > 1 ? c : 0][i] } }
    return true
  }

  @discardableResult private func fill(_ chunks: Int) -> Bool {
    guard let f = file, let t = take else { return false }
    for _ in 0..<chunks {
      var w = written.load(ordering: .relaxed)
      let r = read.load(ordering: .acquiring)
      if w < r {                              // ran dry: catch up with the clock instead of playing late
        let p = from + r + Self.chunk
        if !loops, p >= t.frames { written.store(total.load(ordering: .relaxed), ordering: .releasing); next = t.frames; return false }
        next = loops ? p % t.frames : p
        w = r + Self.chunk
        seek(next)
        for i in 0..<Self.chunk { let q = (r + i) & (Self.size - 1); ring[q] = 0; ring[Self.size + q] = 0 }
      }
      guard w - r <= Self.size - Self.chunk else { return false }
      var joins = false
      if next >= t.frames {
        guard loops else { return false }
        joins = readOn()
        next = 0
        seek(0)
      }
      let k = min(Self.chunk, t.frames - next)
      guard (try? f.read(into: buffer, frameCount: AVAudioFrameCount(k))) != nil, buffer.frameLength > 0, let d = buffer.floatChannelData else { return false }
      let got = Int(buffer.frameLength), right = buffer.format.channelCount > 1 ? 1 : 0
      if joins, got >= Self.blend {
        for c in 0...right { for i in 0..<Self.blend { let u = (Float(i) + 0.5) / Float(Self.blend); d[c][i] = after[c * Self.blend + i] * (1 - u) + d[c][i] * u } }
      }
      let q = w & (Self.size - 1), a = min(got, Self.size - q)
      for c in 0..<2 {
        let s = d[c == 0 ? 0 : right], o = ring + c * Self.size
        memcpy(o + q, s, a * 4)
        if got > a { memcpy(o, s + a, (got - a) * 4) }
      }
      next += got
      written.store(w + got, ordering: .releasing)
    }
    return true
  }

  /// Audio thread: adds up to n samples to l and r. now is the mixer's clock at the first of them.
  func render(_ count: Int, _ left: UnsafeMutablePointer<Float>, _ right: UnsafeMutablePointer<Float>, now: Int) {
    guard phase.load(ordering: .acquiring) == Phase.playing else { return }
    let late = max(0, begin.load(ordering: .relaxed) - now), n = count - late
    guard n > 0 else { return }
    let l = left + late, r = right + late
    let p = read.load(ordering: .relaxed), have = min(n, max(0, written.load(ordering: .acquiring) - p))
    let u = fade.value, d = speed.value * Float(n) / Float(Bank.rate), aim = goal.value
    let v = aim > u ? min(aim, u + d) : max(aim, u - d)
    let to = sin(v * .pi / 2) * gain.value
    if have > 0, g != 0 || to != 0 {
      let dg = (to - g) / Float(n)
      var q = p & (Self.size - 1), i = 0
      while i < have {
        let k = min(have - i, Self.size - q)
        var a = g + dg * Float(i), b = a, da = dg
        vDSP_vrampmuladd(ring + q, 1, &a, &da, l + i, 1, vDSP_Length(k))
        vDSP_vrampmuladd(ring + Self.size + q, 1, &b, &da, r + i, 1, vDSP_Length(k))
        i += k
        q = 0
      }
    }
    g = to
    fade.value = v
    read.store(p + n, ordering: .releasing)
    if p + n >= total.load(ordering: .relaxed) { phase.store(Phase.done, ordering: .releasing) }
  }
}

/// Keeps the streams filled from its own thread, or on request when rendering offline.
final class Loader: @unchecked Sendable {
  let streams: [Stream]
  private let wake = DispatchSemaphore(value: 0)
  private let running = Atomic<Bool>(false)

  init(_ streams: [Stream]) { self.streams = streams }

  func start() {
    guard !running.exchange(true, ordering: .relaxed) else { return }
    let t = Thread { [weak self] in
      while let s = self, s.running.load(ordering: .relaxed) {
        var busy = false
        for x in s.streams { busy = x.service(patient: true) || busy }
        let w = s.wake
        if !busy { _ = w.wait(timeout: .now() + 0.1) }
      }
    }
    t.name = "HuskyFight.audio.loader"
    t.qualityOfService = .userInitiated
    t.start()
  }

  func nudge() { wake.signal() }
  func stop() { running.store(false, ordering: .relaxed); wake.signal() }

  /// Does everything that is due. For offline rendering.
  func drain() { for s in streams { while s.service(patient: false) {} } }
}
