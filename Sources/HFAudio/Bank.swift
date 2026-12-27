import AVFoundation
import Foundation
import HFCore
import os
import Synchronization

let audioLog = Logger(subsystem: "HuskyFight", category: "audio")

func decibels(_ gain: Float) -> Float { 20 * log10(max(gain, 1e-7)) }
func gain(_ decibels: Float) -> Float { decibels <= -90 ? 0 : pow(10, decibels / 20) }

/// All sounds: short ones decoded in memory as 16-bit samples, long ones as files to stream. Made by Tools/audio/build.py.
final class Bank: @unchecked Sendable {
  enum Group { case effects, music }

  /// Level over distance, straight lines on a log-distance axis, as a table so that asking costs nothing.
  struct Curve {
    static let steps = 160
    private var table: [Float]
    /// Beyond this distance the sound cannot be heard.
    let reach: Float
    init(_ points: [[Float]]) {
      reach = points.last?[0] ?? .infinity
      table = (0..<Self.steps).map { i in
        let d = exp2(Float(i) / 16)
        guard let first = points.first else { return 0 }
        if d <= first[0] { return first[1] }
        for (a, b) in zip(points, points.dropFirst()) where d <= b[0] { return a[1] + (b[1] - a[1]) * log(d / a[0]) / log(b[0] / a[0]) }
        return -90
      }
    }
    /// In decibels.
    func level(_ distance: Float) -> Float {
      if distance >= reach { return -90 }
      let x = log2(max(distance, 1)) * 16, i = min(Int(x), Self.steps - 2)
      return table[i] + (table[i + 1] - table[i]) * min(x - Float(i), 1)
    }
  }

  struct Kind {
    var name: String
    var group = Group.effects
    /// Without a curve a sound has no place in the world and plays in stereo.
    var curve: Curve?
    var limit = 8
    var send: Float = -90
    var wallLevel: Float = 0, wallCutoff: Float = 20000
    var delayed = false
    /// Keeps its level while a warning pushes the rest of the world down.
    var over = false
  }

  struct Take {
    var samples: UnsafePointer<Int16>?
    var file: URL
    var start: Int, frames: Int, channels: Int
    /// In decibels.
    var gain: Float
  }

  struct Entry {
    var name: String
    var kind: Int
    /// Loudness in the game at the reference distance, in LUFS.
    var level: Float
    var priority: Float
    var jitter: Float
    var takes: [Take]
    var loops = false, streamed = false, ducks = false
  }

  private struct File: Decodable {
    struct Kind: Decodable { var group: String; var limit: Int?; var send: Float?; var wall: [Float]?; var delayed: Bool?; var over: Bool?; var curve: [[Float]]? }
    struct Take: Decodable { var file: String; var start, frames, channels: Int; var gain: Float }
    struct Entry: Decodable { var `class`: String; var level, priority, jitter: Float; var takes: [Take]; var loop, stream, duck: Bool? }
    var format: Int
    var classes: [String: Kind]
    var sounds: [String: Entry]
  }

  static let rate = 48000.0
  /// Silence in front of every pack, so that interpolation may look one sample back.
  private static let margin = 8

  let kinds: [Kind]
  let entries: [Entry]
  private let index: [String: Int]
  private let memory: [UnsafeMutablePointer<Int16>]
  /// Decoded sounds in bytes.
  let size: Int

  /// Reads and decodes everything on several cores. Takes about 0.1 s, so call it while loading.
  init(folder: URL) throws {
    let f = try JSONDecoder().decode(File.self, from: Data(contentsOf: folder.appending(path: "bank.json")))
    guard f.format == 1 else { throw CocoaError(.fileReadUnknown, userInfo: [NSLocalizedDescriptionKey: "bank.json has format \(f.format), expected 1"]) }
    let kindNames = f.classes.keys.sorted()
    kinds = kindNames.map { n in
      let k = f.classes[n]!
      return Kind(name: n, group: k.group == "music" ? .music : .effects, curve: k.curve.map(Curve.init), limit: k.limit ?? 8, send: k.send ?? -90,
                  wallLevel: k.wall?[0] ?? 0, wallCutoff: k.wall?[1] ?? 20000, delayed: k.delayed ?? false, over: k.over ?? false)
    }
    let packs = Set(f.sounds.values.filter { $0.stream != true }.flatMap { $0.takes.map(\.file) }).sorted()
    nonisolated(unsafe) var loaded = [(UnsafeMutablePointer<Int16>, Int)?](repeating: nil, count: packs.count)
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: packs.count) { i in
      do {
        let p = try Self.decode(folder.appending(path: packs[i]))
        lock.withLock { loaded[i] = p }
      } catch { audioLog.error("cannot read \(packs[i], privacy: .public): \(error)") }
    }
    let place = Dictionary(uniqueKeysWithValues: packs.enumerated().map { ($1, $0) })
    var out: [Entry] = [], ix: [String: Int] = [:]
    for (name, s) in f.sounds.sorted(by: { $0.key < $1.key }) {
      guard let kind = kindNames.firstIndex(of: s.class) else { continue }
      let takes = s.takes.compactMap { t -> Take? in
        let file = folder.appending(path: t.file)
        if s.stream == true { return Take(samples: nil, file: file, start: t.start, frames: t.frames, channels: t.channels, gain: t.gain) }
        guard let i = place[t.file], let (base, count) = loaded[i], (t.start + t.frames) * t.channels <= count else {
          audioLog.error("\(name, privacy: .public) is not in \(t.file, privacy: .public)")
          return nil
        }
        return Take(samples: UnsafePointer(base + (Self.margin + t.start) * t.channels), file: file, start: t.start, frames: t.frames, channels: t.channels, gain: t.gain)
      }
      guard !takes.isEmpty else { continue }
      ix[name] = out.count
      out.append(Entry(name: name, kind: kind, level: s.level, priority: s.priority, jitter: s.jitter, takes: takes, loops: s.loop ?? false, streamed: s.stream ?? false, ducks: s.duck ?? false))
    }
    entries = out
    index = ix
    memory = loaded.compactMap { $0?.0 }
    size = loaded.reduce(0) { $0 + ($1?.1 ?? 0) } * 2
  }

  deinit { memory.forEach { $0.deallocate() } }

  func find(_ name: String) -> Int? { index[name] }

  /// Names that were asked for although the bank does not have them. Each is logged once.
  let missing = Mutex(Set<String>())
  func miss(_ name: String) {
    if missing.withLock({ $0.insert(name).inserted }) { audioLog.error("there is no sound called \(name, privacy: .public)") }
  }

  /// A whole file as interleaved 16-bit samples with silence around it. Returns the start and the number of samples without the silence.
  private static func decode(_ url: URL) throws -> (UnsafeMutablePointer<Int16>, Int) {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatInt16, interleaved: true)
    guard file.processingFormat.sampleRate == rate else { throw CocoaError(.fileReadCorruptFile) }
    let ch = Int(file.processingFormat.channelCount), n = Int(file.length)
    let out = UnsafeMutablePointer<Int16>.allocate(capacity: (n + 2 * margin) * ch)
    out.initialize(repeating: 0, count: (n + 2 * margin) * ch)
    let chunk = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 1 << 16)!
    var at = 0
    while at < n {
      try file.read(into: chunk)
      let k = min(Int(chunk.frameLength), n - at)
      if k == 0 { break }
      memcpy(out + (margin + at) * ch, chunk.int16ChannelData![0], k * ch * 2)
      at += k
    }
    return (out, n * ch)
  }
}
