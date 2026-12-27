// Listens to the audio engine without making a sound: renders through AVAudioEngine's manual mode and measures what comes out.
//   audioengine <project folder> [--device] [--wav folder] [name of one group]
import AVFoundation
import Foundation
@testable import HFAudio
import HFCore
import simd

let args = Array(CommandLine.arguments.dropFirst())
let root = URL(fileURLWithPath: args[0]), folder = root.appending(path: "Assets/audio")
let wavs = args.firstIndex(of: "--wav").map { URL(fileURLWithPath: args[$0 + 1]) }
let only = args.dropFirst().last { !$0.hasPrefix("--") && $0 != wavs?.path }
nonisolated(unsafe) var failures = 0

func check(_ ok: Bool, _ what: String) {
  print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
  if !ok { failures += 1 }
}
func group(_ name: String, _ body: () throws -> Void) rethrows {
  guard only == nil || only == name else { return }
  print("\n\(name)")
  try body()
}
func f1(_ x: Float) -> String { String(format: "%.1f", x) }

// MARK: Measuring

typealias Stereo = (left: [Float], right: [Float])
func db(_ power: Float) -> Float { 10 * log10(max(power, 1e-12)) }
func power(_ x: ArraySlice<Float>) -> Float { x.reduce(0) { $0 + $1 * $1 } / Float(max(x.count, 1)) }
func level(_ x: [Float], _ from: Double = 0, _ to: Double = .infinity) -> Float {
  let a = min(x.count, Int(from * 48000)), b = min(x.count, to == .infinity ? x.count : Int(to * 48000))
  return db(power(x[a..<b]))
}
func level(_ s: Stereo, _ from: Double = 0, _ to: Double = .infinity) -> Float { db(pow(10, level(s.left, from, to) / 10) + pow(10, level(s.right, from, to) / 10)) }
/// The loudest 50 ms.
func loudest(_ s: Stereo) -> Float {
  var best: Float = -120
  for i in stride(from: 0, to: s.left.count - 2400, by: 1200) { best = max(best, db(power(s.left[i..<(i + 2400)]) + power(s.right[i..<(i + 2400)]))) }
  return best
}
func peak(_ s: Stereo) -> Float { max(s.left.reduce(0) { max($0, abs($1)) }, s.right.reduce(0) { max($0, abs($1)) }) }
/// When the sound first gets within 20 dB of its loudest, in seconds.
func onset(_ x: [Float]) -> Double {
  let top = x.reduce(0) { max($0, abs($1)) }
  return Double(x.firstIndex { abs($0) > top * 0.1 } ?? 0) / 48000
}
/// Share of the energy above a frequency, behind a high-pass of 24 dB an octave.
func bright(_ x: [Float], _ hz: Float) -> Float {
  var y = x
  for q: Float in [0.541, 1.307] {
    let w = 2 * Float.pi * hz / 48000, c = cos(w), al = sin(w) / (2 * q), a0 = 1 + al, b = (1 + c) / 2 / a0, a1 = -2 * c / a0, a2 = (1 - al) / a0
    var (x1, x2, y1, y2): (Float, Float, Float, Float) = (0, 0, 0, 0)
    for i in y.indices {
      let v = b * y[i] - 2 * b * x1 + b * x2 - a1 * y1 - a2 * y2
      (x2, x1, y2, y1) = (x1, y[i], y1, v)
      y[i] = v
    }
  }
  return db(power(y[...]) / max(power(x[...]), 1e-12))
}
/// By how many samples the right ear hears it later than the left.
func lateness(_ s: Stereo) -> Int {
  var best = (0, -Float.infinity)
  let n = min(s.left.count, 24000)
  for lag in -48...48 {
    var c: Float = 0
    for i in 48..<(n - 48) { c += s.left[i] * s.right[i + lag] }
    if c > best.1 { best = (lag, c) }
  }
  return best.0
}

func write(_ s: Stereo, _ name: String) {
  guard let dir = wavs else { return }
  try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  let f = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!, b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: AVAudioFrameCount(s.left.count))!
  b.frameLength = b.frameCapacity
  for i in s.left.indices { b.floatChannelData![0][i] = s.left[i]; b.floatChannelData![1][i] = s.right[i] }
  if let file = try? AVAudioFile(forWriting: dir.appending(path: name + ".wav"), settings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false]) { try? file.write(from: b) }
}

/// A fresh engine that is quiet apart from what the test plays.
func fresh(ambience: Bool = false, seed: UInt64 = 7) throws -> AudioEngine {
  let a = try AudioEngine(folder: folder, offline: true, seed: seed)
  a.director.ambience = ambience
  a.setVolumes(master: 1, music: 1, effects: 1)
  a.setListener(position: SIMD3(0, 1.7, 0), yaw: 0, pitch: 0)
  return a
}
/// Lets everything ring out, then renders what act plays.
func hear(_ a: AudioEngine, _ seconds: Double = 1, binaural: Bool = false, _ act: () -> Void) throws -> Stereo {
  _ = try a.render(4 * 48000, binaural: binaural)
  act()
  return try a.render(Int(seconds * 48000), binaural: binaural)
}

// MARK: Checks

try group("bank") {
  let t0 = Date(), a = try fresh()
  print(String(format: "  %d sounds, %d variations, loaded in %.0f ms, %.1f MB in memory", a.sounds.count, a.bank.entries.reduce(0) { $0 + $1.takes.count }, Date().timeIntervalSince(t0) * 1000, Double(a.statistics.memory) / 1e6))
  // Everything that can happen in the game, once.
  let p = SIMD3<Float>(1, 1, -2)
  var all: [Happening] = [.tracer(from: SIMD3(-40, 1.7, -1), to: SIMD3(40, 1.7, -1)), .mantled(at: p, own: true), .useCancelled(owner: 3), .stormWarning, .stormClosing,
                          .supplyIncoming(at: p), .supplyLanded(at: p), .armorBroken(at: p, own: true), .armorBroken(at: p, own: false)]
  for i in AudioItem.allCases {
    all += [.shot(i, at: p, own: true), .shot(i, at: SIMD3(100, 0, 0), own: false), .pickup(i, at: p, own: true), .dropped(i, at: p), .reload(i, seconds: 1.7, at: p, owner: 3), .reload(i, seconds: 0, at: p, owner: 3),
            .reloadStep(i, at: p, owner: 3), .dryFire(i, at: p), .equipped(i, at: p, owner: 3), .melee(i, hit: true, at: p), .melee(i, hit: false, at: p), .thrown(i, at: p),
            .useStarted(i, seconds: 5, at: p, owner: 3), .used(i, at: p, own: true), .noise(i, at: p), .explosion(i, at: p)]
    for s in SurfaceTag.allCases { all.append(.impact(s, by: i, at: p)) }
  }
  for s in SurfaceTag.allCases {
    all += [.footstep(s, .walk, at: p, own: false), .footstep(s, .run, at: p, own: false), .footstep(s, .crouch, at: p, own: true), .landed(s, speed: 3, at: p, own: true), .landed(s, speed: 14, at: p, own: false),
            .skate(s, .left, speed: 5, at: p, own: false), .skate(s, .right, speed: 7, at: p, own: true), .skate(s, .stop, speed: 7, at: p, own: false)]
  }
  for e in [AudioLift.called, .departed, .arrived, .opening, .closing] { all.append(.elevator(e, at: p)) }
  for l in AudioTrain.allCases { all += [.trainHorn(l, at: p, own: true), .trainHorn(l, at: p, own: false)] }
  for d in [true, false] { for x: Float in [0.5, 1, 2, 4] { all.append(.glassBroken(size: x, door: d, at: p)) } }
  all.append(.eliminated(at: p, own: false, byOwn: false, train: true))
  for own in [true, false] {
    all += [.jumped(at: p, own: own), .leftAirship(at: p, own: own), .gliderOpened(at: p, own: own), .gliderClosed(at: p, own: own), .eliminated(at: p, own: own, byOwn: !own)]
    for (x, y, z) in [(false, false, false), (true, false, false), (false, true, false), (false, false, true)] { all.append(.damage(at: p, own: own, byOwn: !own, armor: x, head: y, storm: z)) }
  }
  for k in [AudioContainer.bin, .locker, .vending, .crate] { all.append(.opened(k, at: p)) }
  for k in [AudioDoor.wood, .metal, .glass] { all += [.door(k, opening: true, at: p), .door(k, opening: false, at: p)] }
  for i in 0...3 { all += [.emote(i, at: p), .countdown(i)] }
  for h in all { a.handle(h) }
  for n in ["hover", "click", "back", "error", "confirm", "tick"] { a.playUI(n); if a.bank.find("ui." + n) == nil { a.bank.miss("ui." + n) } }
  for (i, n) in ["vending.hum", "steamCan.hiss", "crate.beacon", "airship.engines", "health.low", "elevator.hum", "train.rails"].enumerated() { a.sustain(Sound(n), key: UInt32(i), at: p) }
  for m in [MusicState.menu, .lobby, .airship, .calm, .tension(0.5), .finale, .victory, .defeat, .silence] { a.setMusic(m); _ = try a.render(4800) }
  check(a.missing.isEmpty, "every name that the game can ask for exists\(a.missing.isEmpty ? "" : ", but not \(a.missing.joined(separator: " "))")")
  let bad = a.bank.entries.flatMap { e in e.takes.map { (e, $0) } }.filter { e, t in
    guard e.streamed else { return t.samples == nil }
    guard let f = try? AVAudioFile(forReading: t.file) else { return true }
    return f.length < Int64(t.start + t.frames) || f.processingFormat.sampleRate != 48000
  }
  check(bad.isEmpty, "every file is there and long enough\(bad.map { " " + $0.0.name }.joined())")
}

// What each happening starts, by name. The tables in Gameplay.swift once held the wrong names although every one of them existed.
try group("names") {
  let a = try fresh(), p = SIMD3<Float>(1, 1, -2), far = SIMD3<Float>(0, 1, -90)
  var wrong: [String] = [], asked = 0
  func expect(_ h: Happening, _ want: Set<String>, _ seconds: Double = 0.1) throws {
    while !a.director.playing.isEmpty { _ = try a.render(4800) }
    var got = Set<String>()
    a.handle(h)
    _ = try a.render(Int(seconds * 48000)) { for q in $0 { got.insert(q.sound) } }
    a.cancelAll()
    asked += 1
    if got != want { wrong.append("\(h) started \(got.sorted()) instead of \(want.sorted())") }
  }
  for i in AudioItem.allCases {
    let n = "\(i)", r = i.isRanged
    try expect(.shot(i, at: p, own: true), r ? [n + ".fire"] : [])
    try expect(.shot(i, at: far, own: false), r ? [n + ".fire", n + ".far"] : [], 0.5)
    try expect(.dryFire(i, at: p), [r ? n + ".dry" : "cloth"])
    try expect(.equipped(i, at: p, owner: 3), [r || i == .hockeyStick ? n + ".equip" : "cloth"])
    try expect(.reload(i, seconds: 1.7, at: p, owner: 3), r ? [n + ".reload1", n + ".reload2", n + ".reload3"] : [], 1.6)
    try expect(.reloadStep(i, at: p, owner: 3), r ? [n + ".reload2"] : [])
    try expect(.pickup(i, at: p, own: true), Set([i.rawValue < 10 ? "pickup.weapon" : "pickup." + n] + (i.isArmor ? ["armor.on." + n] : [])), 0.2)
    try expect(.useStarted(i, seconds: 2, at: p, owner: 3), i.isHealing ? ["use." + n] : i.isArmor ? ["armor.on." + n] : [])
  }
  for s in SurfaceTag.allCases {
    let g = switch s { case .ice, .brick, .wood, .snow, .grass, .carpet, .metal: "\(s)"; case .concrete, .asphalt, .tile, .glass: "stone"; case .dirt, .foliage: "grass"; case .water: "snow"; case .fabric, .flesh: "carpet"; case .plastic: "metal" }
    for (gait, n) in [(AudioGait.walk, "walk"), (.run, "run"), (.crouch, "crouch")] { try expect(.footstep(s, gait, at: p, own: false), ["step.\(s).\(n)"]) }
    try expect(.impact(s, by: .blizzard, at: p), ["impact.\(s)"])
    try expect(.skate(s, .left, speed: 7, at: p, own: false), ["skate.\(g).stroke"])
    try expect(.skate(s, .right, speed: 7, at: p, own: true), ["skate.\(g).stroke"])
    try expect(.skate(s, .stop, speed: 7, at: p, own: true), ["skate.\(g).stop"])
  }
  for (k, n) in [(AudioDoor.wood, "wood"), (.metal, "metal"), (.glass, "glass")] {
    try expect(.door(k, opening: true, at: p), ["door.\(n).open"])
    try expect(.door(k, opening: false, at: p), ["door.\(n).close"])
  }
  for (e, n) in [(AudioLift.called, "button"), (.departed, "start"), (.opening, "open"), (.closing, "close")] { try expect(.elevator(e, at: p), ["elevator." + n]) }
  try expect(.elevator(.arrived, at: p), ["elevator.stop", "elevator.ding"], 1)
  for (l, n) in [(AudioTrain.green, "train.bell"), (.orange, "train.horn.orange"), (.commuter, "train.horn.commuter")] { try expect(.trainHorn(l, at: p, own: true), [n]) }
  for (door, size, n) in [(false, Float(0.8), "small"), (false, 2, "large"), (true, 1.4, "door")] { try expect(.glassBroken(size: size, door: door, at: p), ["glass.break." + n]) }
  wrong.prefix(20).forEach { print("  \($0)") }
  check(wrong.isEmpty, "\(asked) happenings start what they should\(wrong.isEmpty ? "" : ", \(wrong.count) do not")")
}

try group("panning") {
  let a = try fresh()
  for binaural in [false, true] {
    var out: [String: (Float, Int)] = [:]
    for (name, p) in [("right", SIMD3<Float>(5, 1.7, 0)), ("left", SIMD3(-5, 1.7, 0)), ("ahead", SIMD3(0, 1.7, -5)), ("behind", SIMD3(0, 1.7, 5)), ("ahead right", SIMD3(3.5, 1.7, -3.5)), ("above", SIMD3(0, 6.7, 0))] {
      let s = try hear(a, 0.6, binaural: binaural) { a.play("frostbite.fire", at: p) }
      out[name] = (level(s.right) - level(s.left), lateness(s))
      print("  \(binaural ? "headphones" : "speakers  ")  \(name.padding(toLength: 12, withPad: " ", startingAt: 0)) left \(f1(level(s.left)))  right \(f1(level(s.right))) dB, right ear \(lateness(s)) samples later, peak \(f1(20 * log10(peak(s))))")
    }
    check(out["right"]!.0 > (binaural ? 3 : 10) && out["left"]!.0 < (binaural ? -3 : -10), "left and right are apart")
    check(abs(out["right"]!.0 + out["left"]!.0) < 1.5, "both sides are alike")
    check(abs(out["ahead"]!.0) < 1 && abs(out["behind"]!.0) < 1, "ahead and behind are in the middle")
    check(out["ahead right"]!.0 > 2, "half right lies between")
    if binaural { check(out["right"]!.1 < -15 && out["left"]!.1 > 15, "the far ear hears it later") }
  }
  // Turning the head: a sound in the north moves to the left when we look east.
  a.setListener(position: SIMD3(0, 1.7, 0), yaw: .pi / 2, pitch: 0)
  let s = try hear(a, 0.6) { a.play("frostbite.fire", at: SIMD3(0, 1.7, -5)) }
  check(level(s.left) > level(s.right) + 10, "a sound in the north is on the left when looking east")
}

try group("distance") {
  let a = try fresh(), b = try fresh(ambience: true)
  b.setEnvironment(indoors: 0)
  _ = try b.render(48000 * 6)
  let bed = level(try b.render(48000 * 8))
  print("  ambience by day outdoors \(f1(bed)) dB")
  for (name, sounds) in [("running steps on concrete", ["step.concrete.run"]), ("walking steps on snow", ["step.snow.walk"]), ("crouched steps on tile", ["step.tile.crouch"]), ("blizzard", ["blizzard.fire", "blizzard.far"]), ("slapshot", ["slapshot.fire", "slapshot.far"])] {
    var row: [Float] = []
    let steps = name.contains("steps"), at: [Float] = steps ? [2, 5, 10, 15, 20, 25, 30, 38] : [2, 10, 20, 40, 60, 90, 150, 250, 400, 600]
    for d in at {
      var sum: Float = 0
      for _ in 0..<3 { let s = try hear(a, steps ? 0.5 : 2.6) { for n in sounds { a.play(Sound(n), at: SIMD3(0, steps ? 0.1 : 1.4, -d)) } }; sum += loudest(s) / 3 }
      row.append(sum)
    }
    print("  \(name): " + zip(at, row).map { "\(Int($0)) m \(f1($1))" }.joined(separator: ", "))
    if name.contains("running") {
      check(row[1] > bed + 8 && row[3] > bed, "running steps stand out at 5 m and are above the ambience at 15 m")
      check(row[0] - row[4] > 10, "20 m sounds clearly farther than 2 m")
    }
    if name == "blizzard" { check(zip(row, row.dropFirst()).allSatisfy { $1 < $0 + 1.5 }, "shots only get quieter with distance") }
  }
}

try group("walls") {
  let a = try fresh()
  for n in ["blizzard.fire", "step.wood.run", "frostbite.far"] {
    var l: [Float] = [], b: [Float] = []
    for o: Float in [0, 0.5, 1] {
      var x: [Float] = [], loud: Float = 0
      for _ in 0..<8 { let s = try hear(a, 1) { a.play(Sound(n), at: SIMD3(0, 1.4, n.contains("far") ? -90 : -8), occlusion: o) }; x += s.left; loud += loudest(s) / 8 }     // the takes differ
      l.append(loud); b.append(bright(x, 1500))
    }
    print("  \(n): clear \(f1(l[0])) dB, half \(f1(l[1])), wall \(f1(l[2])); share above 1.5 kHz \(b.map(f1).joined(separator: ", ")) dB")
    check(l[2] < l[0] - 5 && l[1] < l[0], "a wall makes \(n) quieter")
    if !n.contains("far") { check(b[2] < b[0] - 4 && b[1] < b[0], "and duller") }          // a distant shot has no highs to lose
  }
  nonisolated(unsafe) var asked = 0
  a.setOccluder { _, _ in asked += 1; return 1 }
  let near = try hear(a, 0.5) { a.play("step.wood.run", at: SIMD3(0, 0, -8)) }, clear = try hear(a, 0.5) { a.play("step.wood.run", at: SIMD3(0, 0, -8), occlusion: 0) }
  a.play("step.wood.run", at: SIMD3(0, 0, -500))
  check(asked == 1 && loudest(near) < loudest(clear) - 4, "the occluder is asked once for a sound in reach, and never for one out of reach")
}

try group("time") {
  let a = try fresh()
  for d: Float in [5, 171.5, 343] {
    let s = try hear(a, 2) { a.play(d > 60 ? "slapshot.far" : "slapshot.fire", at: SIMD3(0, 1.7, -d)) }
    let t = onset(s.left), want = Double(d / 343)
    check(abs(t - want) < 0.02, String(format: "a shot from %.0f m arrives after %.3f s (%.3f expected)", d, t, want))
  }
  let s = try hear(a, 1) { a.play("ui.click", delay: 0.5) }
  check(abs(onset(s.left) - 0.5) < 0.015, String(format: "a delay of 0.5 s takes %.3f s", onset(s.left)))
  // A reload in three steps, and one that is broken off.
  let r = try hear(a, 2.4) { a.handle(.reload(.blizzard, seconds: 2.1, at: SIMD3(0, 1.2, -1), owner: 9)) }
  check(level(r, 0.1, 0.5) > -50 && level(r, 0.95, 1.3) > -50 && level(r, 1.7, 2.1) > -50, "a reload has three steps: \(f1(level(r, 0.1, 0.5))) \(f1(level(r, 0.95, 1.3))) \(f1(level(r, 1.7, 2.1))) dB")
  _ = try a.render(4 * 48000)
  a.handle(.reload(.blizzard, seconds: 2.1, at: SIMD3(0, 1.2, -1), owner: 9))
  _ = try a.render(Int(0.7 * 48000))
  a.cancel(owner: 9)
  let c = try a.render(Int(1.6 * 48000))
  check(level(c, 0.5, 1.6) < -65, "and nothing more after it is cancelled")
}

try group("spaces") {
  let a = try fresh()
  var tails: [String: Float] = [:]
  for (name, indoors, type) in [("outdoors", Float(0), ""), ("room", 1, "office"), ("corridor", 1, "corridor"), ("hall", 1, "lecture"), ("gym", 1, "gym"), ("tunnel", 1, "tunnel"), ("arena", 1, "arena")] {
    a.setEnvironment(indoors: indoors, roomType: type)
    let s = try hear(a, 4) { a.play("frostbite.fire", at: SIMD3(2, 1.7, -4)) }
    write(s, "space_\(name)")
    let direct = level(s, 0, 0.15), tail = level(s, 0.3, 0.8)
    // Decay from the slope between 0.3 and 0.9 s.
    let slope = (level(s, 0.8, 0.9) - level(s, 0.3, 0.4)) / 0.5
    tails[name] = tail - direct
    print("  \(name.padding(toLength: 9, withPad: " ", startingAt: 0)) tail \(f1(tail - direct)) dB below the shot, falls 60 dB in \(f1(-60 / slope)) s, left and right \(f1(level(s.left, 0.3, 0.8) - level(s.right, 0.3, 0.8))) dB apart")
  }
  check(tails["room"]! < tails["corridor"]! && tails["corridor"]! < tails["gym"]! && tails["hall"]! < tails["tunnel"]!, "a room is drier than a corridor, a corridor than the gym, a hall than the tunnel")
}

try group("voices") {
  let a = try fresh()
  _ = try a.render(4800)
  for i in 0..<400 {
    let angle = Float(i) * 0.7
    a.play(["step.concrete.run", "impact.concrete", "blizzard.fire", "squeakyToy.squeak", "slushBomb.explode", "door.wood.open", "hockeyStick.hit"][i % 7].asSound, at: SIMD3(cos(angle) * 12, 1, sin(angle) * 12))
  }
  a.play("hit.critical"); a.play("hurt")
  a.play("slapshot.fire", at: SIMD3(0, 1.5, -0.5))
  var most = 0, seen = Set<String>(), kinds: [String: Int] = [:]
  let s = try a.render(9600) { now in
    most = max(most, now.count)
    seen.formUnion(now.map(\.sound))
    for (k, n) in Dictionary(grouping: now, by: { a.bank.kinds[a.bank.entries[a.bank.find($0.sound)!].kind].name }).mapValues(\.count) { kinds[k] = max(kinds[k] ?? 0, n) }
  }
  print("  403 requests at once: \(most) voices, " + kinds.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ") + ", peak \(f1(20 * log10(peak(s)))) dB")
  check(most <= 64 && kinds.allSatisfy { k, n in n <= a.bank.kinds.first { $0.name == k }!.limit }, "limits are kept")
  check(["hit.critical", "hurt", "slapshot.fire"].allSatisfy(seen.contains), "the important ones are heard although they came last")
  check(peak(s) < 0.95, "and the sum does not clip")

  // Variations.
  var last = -1, again = 0, count = Set<Int>()
  for _ in 0..<40 {
    a.play("step.brick.walk", at: SIMD3(0, 0, -2))
    var v = -1
    _ = try a.render(24000) { now in if let x = now.first(where: { $0.sound == "step.brick.walk" }) { v = x.variation } }
    if v == last { again += 1 }
    last = v
    count.insert(v)
  }
  check(again == 0 && count.count == a.variations(of: "step.brick.walk"), "40 steps use all \(count.count) variations and never the same twice in a row")

  // The cost for the game thread.
  let t0 = DispatchTime.now().uptimeNanoseconds
  for i in 0..<4000 { a.play("impact.brick", at: SIMD3(Float(i % 20), 1, 5)) }
  let t1 = DispatchTime.now().uptimeNanoseconds
  for i in 0..<4000 { a.handle(.footstep(.snow, .run, at: SIMD3(Float(i % 20), 0, 5), own: false)) }
  let t2 = DispatchTime.now().uptimeNanoseconds
  print(String(format: "  play takes %.2f us, handle %.2f us", Double(t1 - t0) / 4e6, Double(t2 - t1) / 4e6))
  check(t2 - t0 < 80_000_000, "calls take less than 10 us each")
}

extension String { var asSound: Sound { Sound(self) } }

/// A train on a straight track along x that passes north of the listener, side metres away. go gives the x of its front, its speed and its doors at a time.
/// Renders sixty frames a second and calls look after each.
func ride(_ a: AudioEngine, _ kind: AudioTrain, side: Float, seconds: Double, depth: Float = 0, occlusion: Float = 0, go: (Double) -> (Float, Float, Float), look: (Double, Stereo) -> Void) throws -> Stereo {
  let (count, half): (Int, Float) = switch kind { case .green: (2, 11.6); case .orange: (6, 10.4); case .commuter: (6, 13.4) }
  var all: Stereo = ([], [])
  for i in 0..<Int(seconds * 60) {
    let t = Double(i) / 60, (front, speed, doors) = go(t)
    for k in 0..<count {
      a.train(kind, id: UInt32(kind.rawValue) << 24 | UInt32(k), index: k, position: SIMD3(front - half - Float(k) * (2 * half + 0.8), -depth, -side), direction: SIMD3(1, 0, 0), speed: speed, halfLength: half, doors: doors, occlusion: occlusion)
    }
    let s = try a.render(800)
    look(t, s)
    all.left += s.left; all.right += s.right
  }
  return all
}

try group("trains") {
  let day = try fresh(ambience: true)
  day.setEnvironment(indoors: 0)
  _ = try day.render(48000 * 6)
  let bed = level(try day.render(48000 * 8))
  for (kind, v) in [(AudioTrain.green, Float(11)), (.orange, 15), (.commuter, 30)] {
    let a = try fresh()
    // It is heard long before it is here: front 9 s away at the start.
    var heard = Set<String>(), at: [Int: Float] = [:], most = 0
    let long = Double(kind == .green ? 47 : kind == .orange ? 129 : 165) / Double(v)      // seconds until its end has gone by
    let s = try ride(a, kind, side: 6, seconds: 13 + long, go: { t in (v * Float(t - 9), v, 0) }) { t, s in
      at[Int((t - 9) * 2), default: -120] = max(at[Int((t - 9) * 2)] ?? -120, level(s))
      for x in a.director.playing { heard.insert(x.sound) }
      most = max(most, a.director.playing.count)
    }
    write(s, "train_\(kind)")
    let row = stride(from: -16, through: Int(long * 2) + 6, by: 2).map { "\(Double($0) / 2) s \(f1(at[$0] ?? -120))" }
    print("  \(kind) at \(Int(v)) m/s, 6 m away (ambience \(f1(bed)) dB): " + row.joined(separator: ", "))
    print("    peak \(f1(20 * log10(peak(s)))) dB, \(most) voices, " + heard.sorted().joined(separator: " "))
    check(at[-9]! > bed + 6, "4.5 s before it comes, the \(kind) line is \(f1(at[-9]! - bed)) dB above the ambience")
    check(peak(s) < 0.95, "and it does not clip")
    let l = level(s.left, 6, 8), r = level(s.right, 6, 8), l2 = level(s.left, 10.5 + long, 12.5 + long), r2 = level(s.right, 10.5 + long, 12.5 + long)
    check(l > r + 5 && r2 > l2 + 5, "it comes from the left and leaves to the right")
  }
  // A stop: it brakes, stands, opens, closes, leaves.
  for kind in [AudioTrain.green, .orange] {
    let a = try fresh(), v: Float = 11, slow: Float = 1.15
    var first: [(String, Double)] = []
    let brake = Double(v / slow), stand = 9.0
    let s = try ride(a, kind, side: 5, seconds: brake + stand + 12, go: { t in
      if t < brake { let u = Float(brake - t); return (10 - slow * u * u / 2, slow * u, 0) }
      let w = Float(t - brake)
      if w < Float(stand) { return (10, 0, min(saturate((w - 0.7) / 0.9), saturate((Float(stand) - w - 1) / 0.9))) }
      let u = w - Float(stand)
      return (10 + 0.6 * u * u, 1.2 * u, 0)
    }) { t, _ in for x in a.director.playing where !first.contains(where: { $0.0 == x.sound }) { first.append((x.sound, t)) } }
    write(s, "stop_\(kind)")
    print("  \(kind) stops at \(f1(Float(brake))) s and leaves at \(f1(Float(brake + stand))): " + first.map { "\($0.0) \(f1(Float($0.1)))" }.joined(separator: ", "))
    let when = { (n: String) in first.first { $0.0 == n }?.1 ?? -1 }
    check(when("train.brake") > 0 && when("train.brake") < brake && when("train.air") >= brake && when("train.doors.open") > brake + 0.6 && when("train.doors.close") > brake + 6 && when("train.chime.\(kind)") > brake + 6,
          "brakes, air, doors and chime come in order")
    if kind == .green { check(when("train.bell.soft") > when("train.doors.close"), "and two strokes of the bell before it leaves") }
  }
  // A curve of 80 m makes the flanges squeal, one of 400 m does not.
  for radius: Float in [80, 400] {
    let a = try fresh()
    var squeals = false
    for i in 0..<360 {
      let turn = 9 * Float(i) / 60 / radius
      a.train(.green, id: 5, index: 0, position: SIMD3(-radius * (1 - cos(turn)), 0, -12 - radius * sin(turn) + 27), direction: SIMD3(-sin(turn), 0, -cos(turn)), speed: 9, halfLength: 11.6)
      _ = try a.render(800)
      if a.director.playing.contains(where: { $0.sound == "train.squeal" }) { squeals = true }
    }
    check(squeals == (radius < 200), "the wheels \(squeals ? "squeal" : "are quiet") in a curve of \(Int(radius)) m")
  }
  // The warning for somebody on the track, against one that is meant for somebody else.
  for (kind, v) in [(AudioTrain.green, Float(11)), (.orange, 15), (.commuter, 30)] {
    var loud: [Float] = []
    for own in [true, false] {
      let a = try fresh()
      var top: Float = -120
      let s = try ride(a, kind, side: 0.5, seconds: 6.5, go: { t in
        if abs(t - 1.5) < 0.001 { a.handle(.trainHorn(kind, at: SIMD3(v * Float(t - 6), 2, -0.5), own: own), occlusion: own ? nil : 0.5) }
        return (v * Float(t - 6), v, 0)
      }) { t, s in if t > 1.5, t < 3.2 { top = max(top, level(s)) } }
      loud.append(top)
      if own { write(s, "warning_\(kind)") }
    }
    print("  \(kind): warning from \(Int(v * 4.5)) m \(f1(loud[0])) dB for the one on the track, \(f1(loud[1])) for others behind a corner")
    check(loud[0] > -22, "the one on the track cannot miss it")
  }
}

try group("ducking") {
  let a = try fresh()
  _ = try a.render(9600)
  for _ in 0..<20 { a.sustain("vending.hum", at: SIMD3(0, 1.7, -1.5)); _ = try a.render(4800) }
  func hum(_ seconds: Double) throws -> [Float] {      // measured in a band where the horn has nothing
    var out: [Float] = []
    for _ in 0..<Int(seconds * 10) { a.sustain("vending.hum", at: SIMD3(0, 1.7, -1.5)); _ = try a.render(4800); out.append(a.director.duck.world) }
    return out
  }
  let before = try hum(0.5).last!
  a.play("storm.warning")
  let during = try hum(1.5).min()!, after = try hum(12).last!
  print("  world pushed down by \(f1(before)), \(f1(during)) and \(f1(after)) dB before, during and after the horn")
  check(before > -0.1 && during < -5 && after > -0.5, "the storm warning ducks the world and lets it come back")
}

try group("loops") {
  let a = try fresh()
  // From one end of the loop to the other and beyond, a click would be a jump larger than any inside.
  for e in a.bank.entries where e.loops && !e.streamed {
    let t = e.takes[0], s = t.samples!, ch = t.channels
    var most: Float = 0, sum: Float = 0
    for i in 2..<t.frames { let d = abs(Float(s[i * ch]) - 2 * Float(s[(i - 1) * ch]) + Float(s[(i - 2) * ch])); most = max(most, d); sum += d * d }
    let n = t.frames, seam = (0..<2).map { k -> Float in
      func at(_ i: Int) -> Float { Float(s[((i + n) % n) * ch]) }
      return abs(at(k) - 2 * at(k - 1) + at(k - 2))
    }.max()!
    let rms = sqrt(sum / Float(n))
    check(seam <= max(most, 1), "\(e.name) (\(f1(Float(n) / 48000)) s) closes: bend at the seam \(f1(seam / max(rms, 0.01))) times the average, \(f1(most / max(rms, 0.01))) at most inside")
  }
  let h = a.startLoop("crate.beacon", at: SIMD3(5, 1, 0))
  let on = try a.render(48000 * 3)
  a.moveLoop(h, at: SIMD3(-5, 1, 0))
  _ = try a.render(9600)
  let moved = try a.render(48000 * 3)
  a.stopLoop(h)
  _ = try a.render(48000 * 4)
  let off = try a.render(24000)
  check(level(on.right) > level(on.left) + 6 && level(moved.left) > level(moved.right) + 6 && level(off) < -80, "a loop starts, moves from right to left, and stops")
  a.sustain("steamCan.hiss", at: SIMD3(0, 1, -2))
  _ = try a.render(9600)
  let steam = try a.render(4800)
  _ = try a.render(48000 * 3)
  let gone = try a.render(9600)
  check(level(steam) > -60 && level(gone) < -80, "a sustained loop fades when nobody asks for it any more")
}

// Every bed of ambience for longer than its file lasts. Where a file starts over there may be no tick: a single sample that bends the curve much
// more than its neighbours do.
try group("beds") {
  let longest = try fresh().bank.entries.filter { $0.name.hasPrefix("amb.") }.map { $0.takes[0].frames }.max()!
  for (name, room, storm, night, season) in [("day", AudioRoom?.none, Float.infinity, false, AudioSeason.winter), ("night", nil, .infinity, true, .winter), ("storm far", nil, 200, true, .winter), ("storm near", nil, 20, true, .winter), ("storm", nil, -60, true, .winter),
                                             ("room", .room, .infinity, true, .winter), ("corridor", .corridor, .infinity, true, .winter), ("library", .library, .infinity, true, .winter), ("gym", .gym, .infinity, true, .winter), ("tunnel", .tunnel, .infinity, true, .winter),
                                             ("arena", .arena, .infinity, true, .winter), ("storm outside", .room, -60, true, .winter)] {
    let a = try fresh(ambience: true)
    var e = AudioSurroundings()
    (e.indoors, e.room, e.stormDistance, e.night, e.season) = (room == nil ? 0 : 1, room ?? .room, storm, night, season)
    a.setEnvironment(e)
    _ = try a.render(48000 * 8)
    let x = try a.render(longest + 48000).left
    var worst: (Float, Double) = (0, 0)
    for i in stride(from: 0, to: x.count - 1026, by: 512) {
      var sum: Float = 0, top: Float = 0, at = 0
      for j in i..<(i + 1024) { let b = abs(x[j + 2] - 2 * x[j + 1] + x[j]); sum += b * b; if b > top { (top, at) = (b, j) } }
      let r = top / (sum / 1024).squareRoot()
      if r > worst.0 { worst = (r, Double(at) / 48000) }
    }
    check(worst.0 < 7, "\(name): \(f1(level(x))) dB, no tick in \(x.count / 48000) s (sharpest bend \(f1(worst.0)) times the usual at \(String(format: "%.2f", worst.1)) s)")
  }
}

/// A streamed file as the engine should play it, without its lead.
func original(_ a: AudioEngine, _ name: String) throws -> Stereo {
  let t = a.bank.entries[a.bank.find(name)!].takes[0], f = try AVAudioFile(forReading: t.file)
  let b = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
  try f.read(into: b)
  let l = Array(UnsafeBufferPointer(start: b.floatChannelData![0] + t.start, count: t.frames)), r = Array(UnsafeBufferPointer(start: b.floatChannelData![1] + t.start, count: t.frames))
  return (l, r)
}

try group("music") {
  // The menu theme starts two bars before its end. What comes out must be the file, across the seam, sample for sample.
  let a = try fresh()
  _ = try a.render(9600)
  a.setMusic(.menu)
  let s = try a.render(48000 * 14), x = try original(a, "music.menu")
  let start = Int(onset(s.left) * 48000), from = x.left.count - 2 * 4 * 26880
  var best = (0, Float.infinity)
  for lag in max(0, start - 6000)...(start + 200) {
    var e: Float = 0
    for i in stride(from: 24000, to: 30000, by: 11) { let d = s.left[lag + i] - 0.89 * x.left[(from + i) % x.left.count]; e += d * d }
    if e < best.1 { best = (lag, e) }
  }
  var err: Float = 0, sum: Float = 0
  for i in 24000..<(48000 * 12) { let w = 0.89 * x.left[(from + i) % x.left.count], d = s.left[best.0 + i] - w; err += d * d; sum += w * w }
  print("  menu theme: starts \(best.0) samples after the request, differs from the file by \(f1(db(err / sum))) dB over 11.5 s across the loop point")
  check(db(err / sum) < -40, "the loop point of a stream is seamless")

  // All four layers of the last circle in step.
  let b = try fresh()
  b.setVolumes(master: 1, music: 0.7, effects: 1)            // at full volume the limiter would join in
  _ = try b.render(9600)
  b.setMusic(.finale)
  _ = try b.render(48000 * 12)
  let mix = try b.render(48000 * 6), stems = try ["pulse", "drive", "brass", "final"].map { try original(b, "music.tension.\($0)") }
  let n = stems[0].left.count, played = b.mixer.streams.first { $0.take != nil }!.position - mix.left.count
  /// How far the output is from the files, as a share of their energy, if all four were heard so many samples late.
  func apart(_ late: Int, _ range: Range<Int>, _ step: Int) -> Float {
    var e: Float = 0, w: Float = 0
    for i in stride(from: range.lowerBound, to: range.upperBound, by: step) { let x = 0.89 * 0.49 * stems.reduce(0) { $0 + $1.left[(played - late + i + n) % n] }, d = mix.left[i] - x; e += d * d; w += x * x }
    return e / w
  }
  let late = (-600...1500).min { apart($0, 48000..<60000, 37) < apart($1, 48000..<60000, 37) }!, ee = apart(late, 0..<mix.left.count, 3)
  print("  last circle: the sum of the four layers, \(late) samples late, differs from the files by \(f1(db(ee))) dB, peak \(f1(20 * log10(peak(mix)))) dB")
  check(db(ee) < -20, "the four layers run in step")

  // Every state after every other, quickly. Nothing may stick or clip.
  let c = try fresh(), states: [MusicState] = [.menu, .lobby, .airship, .calm, .tension(0.1), .tension(0.6), .finale, .victory, .defeat, .silence]
  var top: Float = 0
  for x in states { for y in states { for z in [x, y] { c.setMusic(z); top = max(top, peak(try c.render(12000))) } } }
  c.setMusic(.silence)
  _ = try c.render(48000 * 6)
  let quiet = try c.render(9600)
  check(level(quiet) < -90 && c.mixer.streams.allSatisfy { $0.take == nil }, "after 200 changes silence is silent and every stream is free")
  check(top < 0.95, "no change clips (peak \(f1(20 * log10(top))) dB)")
  // The levels of the pieces at the default slider positions.
  for (state, name) in [(MusicState.menu, "menu"), (.lobby, "lobby"), (.airship, "airship"), (.calm, "calm"), (.tension(0.1), "tension 0.1"), (.tension(0.45), "tension 0.45"), (.tension(0.75), "tension 0.75"), (.finale, "finale"), (.victory, "victory"), (.defeat, "defeat")] {
    let d = try fresh()
    d.setVolumes(master: 0.8, music: 0.5, effects: 1)
    _ = try d.render(4800)
    d.setMusic(state)
    _ = try d.render(48000 * 2)
    let s = try d.render(48000 * (state == .defeat ? 3 : 14))
    write(s, "music_\(name)")
    print("  \(name.padding(toLength: 13, withPad: " ", startingAt: 0)) \(f1(level(s))) dB, peak \(f1(20 * log10(peak(s))))")
  }
}

// The real output device, at volume 0. A change of the device is only pretended, so that nobody's settings are touched.
if args.contains("--device") {
  try group("device") {
    let a = try AudioEngine(folder: folder)
    a.setVolumes(master: 0, music: 0.5, effects: 1)
    a.setListener(position: SIMD3(0, 1.7, 0), yaw: 0, pitch: 0)
    a.setMusic(.finale)
    a.start()
    func wait(_ seconds: Double) -> (played: Double, voices: Int) {
      let from = a.statistics.seconds, t = Date()
      var most = 0
      while Date().timeIntervalSince(t) < seconds {
        for i in 0..<3 { a.play("blizzard.fire", at: SIMD3(Float(i) * 4 - 4, 1, -6)) }
        a.setEnvironment(indoors: 0)
        most = max(most, a.statistics.voices)
        Thread.sleep(forTimeInterval: 1 / 60)
      }
      return (a.statistics.seconds - from, most)
    }
    _ = wait(1)
    let first = wait(3), load = a.statistics.load
    print(String(format: "  %@, %.2f s of sound in 3 s, %d voices, %.2f %% of a core", a.statistics.binaural ? "headphones" : "loudspeakers", first.played, first.voices, load * 100))
    check(a.statistics.running && abs(first.played - 3) < 0.15 && first.voices > 5, "the device runs in real time")
    for _ in 0..<3 { a.output.interrupted.store(true, ordering: .relaxed); _ = wait(0.4) }
    let again = wait(2)
    check(a.statistics.running && abs(again.played - 2) < 0.15 && again.voices > 5, "and goes on after the device changed three times")
    a.stop()
    Thread.sleep(forTimeInterval: 0.3)
    check(!a.statistics.running, "and stops")
  }
}

print(failures == 0 ? "\neverything passed" : "\n\(failures) checks failed")
exit(failures == 0 ? 0 : 1)
