// A match of bots on the real campus, heard by one of them, without making a sound. Runs through Sources/HuskyFight/MatchSound.swift like the app.
//   audiomatch <project folder> [seconds] [--seed n] [--wav folder] [--platforms | --lifts | --skates | --glass | --rooms]
// --platforms stands beside every line instead and listens to trains that stop or run through, --lifts rides one and waits for it, --skates
// runs and brakes on every kind of ground with and without skates and compares with the picture, --glass breaks panes and doors at several distances,
// --rooms asks what every room of the campus sounds like.
import AVFoundation
import Foundation
import HFAnim
@testable import HFAudio
import HFCore
import HFSim
import HFWorld
import simd

let args = Array(CommandLine.arguments.dropFirst())
let root = URL(fileURLWithPath: args[0])
func option(_ name: String) -> String? { args.firstIndex(of: name).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
let seconds = args.dropFirst().first.flatMap(Double.init) ?? 1500
let wavs = option("--wav").map { URL(fileURLWithPath: $0) }
setenv("HF_ROOT", root.path, 1)

nonisolated(unsafe) var failures = 0
func check(_ ok: Bool, _ what: String) {
  print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
  if !ok { failures += 1 }
}
func f1(_ x: Float) -> String { String(format: "%.1f", x) }
func power(_ l: [Float], _ r: [Float]) -> Float { (l.reduce(0) { $0 + $1 * $1 } + r.reduce(0) { $0 + $1 * $1 }) / Float(max(l.count, 1)) }
func db(_ p: Float) -> Float { 10 * log10(max(p, 1e-12)) }
func peak(_ x: [Float]) -> Float { x.reduce(0) { max($0, abs($1)) } }

/// Writes what was heard, a second at a time.
final class Tape {
  private let file: AVAudioFile?, format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
  init(_ name: String) {
    if let dir = wavs {
      try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
      file = try? AVAudioFile(forWriting: dir.appending(path: name + ".wav"), settings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false])
    } else { file = nil }
  }
  func add(_ l: [Float], _ r: [Float]) {
    guard let file, let b = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(l.count)) else { return }
    b.frameLength = b.frameCapacity
    for i in l.indices { b.floatChannelData![0][i] = l[i]; b.floatChannelData![1][i] = r[i] }
    try? file.write(from: b)
  }
}

let world = try CampusWorld(root: root)

func behind(_ p: PlayerState) -> CameraState {
  var c = CameraState()
  (c.yaw, c.pitch) = (p.yaw, p.pitch)
  c.position = p.position + SIMD3(0, p.eyeHeight + 0.2, 0) - forward(yaw: p.yaw) * 3 + right(yaw: p.yaw) * 0.6
  return c
}

func match() throws {
  let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5)
  audio.setVolumes(master: 0.8, music: 0.5, effects: 1)
  let sound = MatchSound(audio: audio, world: world), tape = Tape("match")
  var config = MatchConfig()
  config.seed = UInt64(option("--seed") ?? "1")!
  config.totalPlayers = 40
  let sim = Simulation(world: world, nav: try? NavWorld(world: world), config: config)
  sim.start()
  var ear = sim.state.players[0].id, heard: [String: Int] = [:], loud: [String: Float] = [:], known = Set<String>()
  var phase = "", energy: [String: (Float, Int, Float)] = [:], ending = 0.0, spent = 0.0, frames = 0, rendering = 0.0, most = 0
  var l: [Float] = [], r: [Float] = [], times: [Double] = []
  while Double(frames) / 60 < seconds, ending < 14 {
    let events = sim.step(inputs: [:]), s = sim.state
    if s.player(ear)?.isAlive != true, s.phase == .playing { ear = s.players.first { $0.isAlive && $0.id == s.player(ear)?.eliminatedBy }?.id ?? s.players.first { $0.isAlive }!.id }
    guard let v = s.player(ear) else { break }
    let t0 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
    sound.frame(s, events: events, local: ear, viewed: ear, camera: behind(v), season: "winter", night: false, dt: 1.0 / 60)
    let t1 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
    times.append(Double(t1 - t0) / 1e6)
    spent += Double(t1 - t0) / 1e9
    let x = try audio.render(800) { playing in
      most = max(most, playing.count)
      for p in playing {
        loud[p.sound] = max(loud[p.sound] ?? -200, p.loudness)
        if known.insert("\(p.sound) \(p.variation) \(p.began)").inserted { heard[p.sound, default: 0] += 1 }
      }
    }
    rendering += Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - t1) / 1e9
    l += x.left; r += x.right
    frames += 1
    if frames % 60 == 0 {
      phase = "\(s.phase)" + (s.phase == .playing ? s.storm.stage < 3 ? " early" : " late" : "")
      let e = energy[phase] ?? (0, 0, 0)
      energy[phase] = (e.0 + power(l, r), e.1 + 1, max(e.2, max(peak(l), peak(r))))
      tape.add(l, r)
      l.removeAll(keepingCapacity: true); r.removeAll(keepingCapacity: true)
    }
    if s.phase == .finished { ending += 1.0 / 60 }
  }
  print("\nmatch of 40 bots, \(frames / 60) s, heard by whoever is left")
  for (k, e) in energy.sorted(by: { $0.key < $1.key }) { print("  \(k): \(e.1) s, average \(f1(db(e.0 / Float(max(e.1, 1))))) dB, peak \(f1(20 * log10(max(e.2, 1e-6)))) dB") }
  print("  \(heard.count) different sounds, \(most) voices at most")
  print("  often: " + heard.sorted { $0.value > $1.value }.prefix(40).map { "\($0.key) \($0.value)" }.joined(separator: ", "))
  print("  loudest at the ears: " + loud.sorted { $0.value > $1.value }.prefix(24).map { "\($0.key) \(f1($0.value))" }.joined(separator: ", "))
  let never = audio.sounds.filter { heard[$0] == nil && !$0.hasPrefix("amb.") && !$0.hasPrefix("music.") && !$0.hasPrefix("space.") && !$0.hasPrefix("stinger.") && !$0.hasPrefix("ui.") }
  print("  never heard: " + never.joined(separator: " "))
  let sorted = times.sorted()
  print(String(format: "  the game thread spends %.3f ms a frame on it (99 %% below %.3f, worst %.3f), the audio side %.2f %% of a core", spent / Double(max(frames, 1)) * 1000, sorted[sorted.count * 99 / 100], sorted.last!, rendering / (Double(frames) / 60) * 100))
  check(audio.missing.isEmpty, "no sound was missing\(audio.missing.map { " " + $0 }.joined())")
  check(energy.allSatisfy { $0.value.2 < 0.95 }, "nothing clipped")
}

/// Beside every line where a train stops, or runs through where none does, and once on the track itself.
func platforms() throws {
  var config = MatchConfig()
  config.totalPlayers = 1
  let sim = Simulation(world: world, nav: nil, config: config)
  sim.start()
  _ = sim.step(inputs: [:])
  for (k, line) in world.trains.lines.enumerated() {
    // Where and when the second car of a train has its doors open, or passes the middle of the campus.
    var place: TrainCar?, moment = 0.0
    for i in 0..<6000 {
      let t = 60 + Double(i) * 0.1
      let c = world.trains.cars(at: t).first { $0.line == k && $0.index == 1 && (line.stops.isEmpty ? simd_length(SIMD2($0.position.x, $0.position.z)) < 260 : $0.doors > 0.9) }
      if let c { (place, moment) = (c, t); break }
    }
    guard let c = place else { print("  \(line.name): no train found"); continue }
    for onTrack in [false, true] {
      let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5), sound = MatchSound(audio: audio, world: world)
      audio.setVolumes(master: 1, music: 0, effects: 1)
      let tape = Tape("line\(k)_\(line.line)_\(onTrack ? "track" : "side")")
      var p = c.position + SIMD3(0, 0.1, 0)
      if !onTrack {
        p += right(yaw: c.yaw) * Float(c.doorSide) * (c.halfWidth + 2)
        p.y = world.collision.groundHeight(at: p + SIMD3(0, 2.2, 0)) ?? p.y
      }
      let from = moment - (onTrack ? 25 : 22), first = Int(from * 60)
      var row: [Float] = [], l: [Float] = [], r: [Float] = [], order: [(String, Int)] = [], horns = 0, pause = 0, warned: Float = -120
      var alerts = Set<Int>(), first8: Double?, coming = Set<Int>()           // "Get off the tracks", as in HUDLayer.trainAlarm
      for i in 0..<(onTrack ? 25 : 48) * 60 {
        var s = sim.state
        s.tick = UInt32(first + i)
        s.phase = .playing
        (s.players[0].position, s.players[0].mode, s.players[0].velocity) = (p, .grounded, .zero)
        s.players[0].yaw = c.yaw
        var events: [GameEvent] = []
        pause -= 1
        let now = TrainSchedule.time(tick: s.tick)
        if onTrack, let n = world.trains.nextTrain(at: p, time: now, margin: 0.6), n.arrives > 0, n.arrives < 8 { if coming.insert(n.line * 100_000 + n.train).inserted { first8 = first8 ?? Double(i) / 60 } }
        if onTrack, pause < 0, let n = world.trains.nextTrain(at: p, time: now), n.arrives > 0, n.arrives < 4.5, let f = world.trains.cars(at: now).first(where: { $0.line == n.line && $0.train == n.train && $0.index == 0 }) {
          events = [.trainHorn(line: n.line, position: f.position + forward(yaw: f.yaw) * f.halfLength + SIMD3(0, 2, 0), player: s.players[0].id, seconds: Float(n.arrives))]
          pause = 120; horns += 1
        }
        sound.frame(s, events: events, local: s.players[0].id, viewed: s.players[0].id, camera: behind(s.players[0]), season: "winter", night: false, dt: 1.0 / 60)
        let x = try audio.render(800) {
          for q in $0 where !order.contains(where: { o in o.0 == q.sound }) { order.append((q.sound, i / 60)) }
          for q in $0 where q.sound == "train.alert" { alerts.insert(q.began) }
        }
        l += x.left; r += x.right
        if pause > 40, pause < 110 { warned = max(warned, db(power(x.left, x.right))) }
        if l.count >= 48000 { row.append(db(power(l, r))); tape.add(l, r); l.removeAll(); r.removeAll() }
      }
      print("\n  \(line.name) (\(line.line)), \(onTrack ? "on the track" : "beside it") at \(f1(p.x)), \(f1(p.y)), \(f1(p.z))\(world.collision.isIndoors(p + SIMD3(0, 1.5, 0)) ? ", indoors" : "")")
      print("    each second: " + row.map { String(Int($0.rounded())) }.joined(separator: " "))
      print("    " + order.filter { !$0.0.hasPrefix("bird") }.map { "\($0.0) \($0.1)" }.joined(separator: ", ") + (onTrack ? ", \(horns) warnings" : ""))
      check(order.contains { $0.0.hasPrefix("train.roll") }, "the train is heard")
      if onTrack {
        check(horns > 0 && warned > -20, "and its warning too, \(f1(warned)) dB at its loudest")
        let late = alerts.min().map { Double($0) / 48000 - (first8 ?? 0) } ?? 99
        check(alerts.count == coming.count && late < 0.15, "the alert of the HUD rings once for each of \(coming.count) trains, \(String(format: "%.2f", late)) s after the words appear")
      }
    }
  }
}

/// From the lowest stop to the third and back again: once from inside, once from the landing up there.
func lifts() throws {
  var config = MatchConfig()
  config.totalPlayers = 1
  let sim = Simulation(world: world, nav: nil, config: config)
  sim.start()
  _ = sim.step(inputs: [:])
  guard let i = world.elevators.firstIndex(where: { $0.stops.count > 2 }) else { return }
  let l = world.elevators[i], up = l.stops[2], out = forward(yaw: l.yaw) * (up.rear == true ? -1 : 1)
  print("\n\(world.elevators.count) lifts, this one is \(l.name) with \(l.stops.count) stops at \(f1(l.position.x)), \(f1(l.position.z))")
  for inside in [true, false] {
    let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5), sound = MatchSound(audio: audio, world: world), tape = Tape("lift_\(inside ? "inside" : "landing")")
    audio.setVolumes(master: 1, music: 0, effects: 1)
    var s = sim.state, order: [(String, Double, Float)] = [], left: [Float] = [], right: [Float] = [], row: [Float] = [], fastest: Float = 0
    s.phase = .playing
    s.elevators[i] = ElevatorState(at: 0)
    for k in 0..<28 * 60 {
      s.tick = UInt32(5000 + k)
      var events: [GameEvent] = []
      func cab() -> ElevatorPose { l.pose(s.elevators[i], tick: s.tick) }
      func tell(_ e: ElevatorEvent) { events.append(.elevator(id: UInt32(i), event: e, position: SIMD3(l.position.x, cab().y + 1.2, l.position.z))) }
      if k == 120 || k == 1000 { s.elevators[i].calls |= 1 << (k == 120 ? 2 : 0) | (inside ? ElevatorState.hurry : 0); tell(.called) }
      if let e = s.elevators[i].advance(to: s.tick, l, blocked: false) { tell(e) }
      world.collision.movers.elevatorStates = s.elevators
      world.collision.movers.pose(tick: s.tick)
      fastest = max(fastest, abs(cab().speed))
      s.players[0].mode = .grounded
      s.players[0].velocity = .zero
      s.players[0].yaw = inside ? l.yaw : l.yaw + .pi
      s.players[0].position = inside ? SIMD3(l.position.x, cab().y, l.position.z) : SIMD3(l.position.x, up.y, l.position.z) + out * (l.landingDoorPlane + 1.6)
      var c = behind(s.players[0])
      c.position = s.players[0].position + SIMD3(0, 1.7, 0) - forward(yaw: s.players[0].yaw) * (inside ? 0 : 0.8)
      sound.frame(s, events: events, local: s.players[0].id, viewed: s.players[0].id, camera: c, season: "winter", night: false, dt: 1.0 / 60)
      let x = try audio.render(800) { for q in $0 where q.sound.hasPrefix("elevator") && order.last(where: { o in o.0 == q.sound }).map({ Double(k) / 60 - $0.1 > 3 }) ?? true { order.append((q.sound, Double(k) / 60, q.loudness)) } }
      left += x.left; right += x.right
      if left.count >= 48000 { row.append(db(power(left, right))); tape.add(left, right); left.removeAll(); right.removeAll() }
    }
    print("  \(inside ? "in the cab" : "on the landing"), up to \(f1(fastest)) m/s: " + order.map { "\($0.0.dropFirst(9)) \(f1(Float($0.1))) s (\(f1($0.2)))" }.joined(separator: ", "))
    print("    each second: " + row.map { String(Int($0.rounded())) }.joined(separator: " "))
    let names = Set(order.map(\.0))
    check(["button", "start", "hum", "stop", "ding", "open", "close"].allSatisfy { names.contains("elevator." + $0) } || !inside && names.isSuperset(of: ["elevator.ding", "elevator.open", "elevator.close", "elevator.button"]), "button, motor, bell and doors are heard \(inside ? "inside" : "outside")")
    check(audio.missing.isEmpty, "no sound was missing\(audio.missing.map { " " + $0 }.joined())")
  }

  // A whole bank of them, side by side and all under way at once, as in West Village H.
  func beside(_ i: Int) -> [Int] { world.elevators.indices.filter { simd_distance(SIMD2(world.elevators[$0].position.x, world.elevators[$0].position.z), SIMD2(world.elevators[i].position.x, world.elevators[i].position.z)) < 12 } }
  let h = world.manifest.pois.first { $0.name == "West Village H" }?.center ?? .zero
  guard let one = world.elevators.indices.min(by: { simd_distance_squared(SIMD2(world.elevators[$0].position.x, world.elevators[$0].position.z), SIMD2(h.x, h.z)) < simd_distance_squared(SIMD2(world.elevators[$1].position.x, world.elevators[$1].position.z), SIMD2(h.x, h.z)) }) else { return }
  let bank = beside(one), middle = bank.reduce(SIMD3<Float>()) { $0 + world.elevators[$1].position } / Float(bank.count)
  let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5), sound = MatchSound(audio: audio, world: world), tape = Tape("lift_bank")
  audio.setVolumes(master: 1, music: 0, effects: 1)
  var s = sim.state, heard: [String: Set<Int>] = [:], left: [Float] = [], right: [Float] = [], hums = 0
  s.phase = .playing
  for i in bank { s.elevators[i] = ElevatorState(at: 0) }
  let first = world.elevators[one], stand = SIMD3(first.position.x, first.stops[0].y, first.position.z) + forward(yaw: first.yaw) * (first.landingDoorPlane + 1.6)
  for k in 0..<20 * 60 {
    s.tick = UInt32(5000 + k)
    var events: [GameEvent] = []
    for i in bank {
      let l = world.elevators[i], at = SIMD3(l.position.x, l.pose(s.elevators[i], tick: s.tick).y + 1.2, l.position.z)
      if k == 60 { s.elevators[i].calls |= 1 << 1; events.append(.elevator(id: UInt32(i), event: .called, position: at)) }
      if k == 600 { s.elevators[i].calls |= 1 }
      if let e = s.elevators[i].advance(to: s.tick, l, blocked: false) { events.append(.elevator(id: UInt32(i), event: e, position: at)) }
    }
    (s.players[0].mode, s.players[0].velocity, s.players[0].position, s.players[0].yaw) = (.grounded, .zero, stand, first.yaw + .pi)
    var c = behind(s.players[0])
    c.position = stand + SIMD3(0, 1.7, 0)
    sound.frame(s, events: events, local: s.players[0].id, viewed: s.players[0].id, camera: c, season: "winter", night: false, dt: 1.0 / 60)
    let x = try audio.render(800) { q in
      hums = max(hums, q.count { $0.sound == "elevator.hum" })
      for q in q where q.sound.hasPrefix("elevator.") { heard[q.sound, default: []].insert(q.began) }
    }
    left += x.left; right += x.right
  }
  tape.add(left, right)
  print("  \(bank.count) side by side near \(f1(middle.x)), \(f1(middle.z)): \(hums) motors at once, " + heard.sorted { $0.key < $1.key }.map { "\($0.key.dropFirst(9)) \($0.value.count)" }.joined(separator: ", ") + ", peak \(f1(20 * log10(max(peak(left), peak(right), 1e-6)))) dBFS")
  check(hums >= min(bank.count, 2) && heard["elevator.ding"] != nil && max(peak(left), peak(right)) < 0.7 && audio.missing.isEmpty, "a whole bank of lifts is heard and does not get loud")
}

// MARK: Skates

/// A free stretch of one kind of ground, for running straight on.
func lane(_ surface: SurfaceTag, _ length: Float) -> (from: SIMD3<Float>, yaw: Float, inside: Bool)? {
  let w = world.collision
  func free(_ a: SIMD3<Float>, _ yaw: Float) -> Bool {
    let f = forward(yaw: yaw)
    for h: Float in [0.15, 0.4, 1.2] where w.raycast(from: a + SIMD3(0, h, 0), direction: f, maxDistance: length + 1.5) != nil { return false }
    return stride(from: Float(0), through: length, by: 1).allSatisfy { d in
      guard let g = w.raycast(from: a + f * d + SIMD3(0, 1.2, 0), direction: SIMD3(0, -1, 0), maxDistance: 2.4) else { return false }
      return g.surface == surface && abs(g.position.y - a.y) < 0.12
    }
  }
  func seek(_ p: SIMD3<Float>, middle: Bool) -> (SIMD3<Float>, Float)? {
    guard let g = w.raycast(from: p, direction: SIMD3(0, -1, 0), maxDistance: 4), g.surface == surface else { return nil }
    for k in 0..<8 {
      let yaw = Float(k) * .pi / 4, a = middle ? g.position - forward(yaw: yaw) * (length / 2) : g.position
      if free(a, yaw) { return (a, yaw) }
    }
    return nil
  }
  for r in world.chunks.flatMap({ $0.meta.rooms ?? [] }) {
    let c = (r.bounds.min + r.bounds.max) / 2
    if let (a, yaw) = seek(SIMD3(c.x, r.bounds.min.y + 1.4, c.z), middle: true) { return (a, yaw, true) }
  }
  for x in stride(from: Float(-560), to: 380, by: 11) {
    for z in stride(from: Float(-260), to: 330, by: 11) where !w.isIndoors(SIMD3(x, 1.5, z)) { if let (a, yaw) = seek(SIMD3(x, 2.5, z), middle: false) { return (a, yaw, false) } }
  }
  return nil
}

/// Somebody runs straight on for a while and then stops, in the real simulation. Heard through MatchSound and posed by the real animator, because
/// the scrape and the ice that the blades throw up have to start together.
struct Ride { var heard: [(sound: String, time: Double, loudness: Float)] = [], seen: [Double] = [], landed: [Double] = [], missing: [String] = [] }
func ride(_ l: (from: SIMD3<Float>, yaw: Float, inside: Bool), _ skin: String, _ library: AnimationLibrary, tape name: String, rate: Int = 60, sideways: Bool = false, sprint: Bool = true, back: Bool = false) throws -> Ride {
  let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5), sound = MatchSound(audio: audio, world: world), tape = Tape(name)
  audio.setVolumes(master: 1, music: 0, effects: 1)
  let animator = try Animator(library: library, mesh: skin, seed: 1)
  var config = MatchConfig()
  config.totalPlayers = 3
  let sim = Simulation(world: world, nav: nil, config: config), me = sim.addPlayer(name: "Test", skin: skin, isBot: false), yaw = l.yaw - (sideways ? .pi / 2 : 0)
  sim.start()
  _ = sim.step(inputs: [:])
  sim.debugEdit { s in
    s.phase = .playing
    for i in s.players.indices {
      s.players[i].mode = .grounded
      s.players[i].velocity = .zero
      s.players[i].position = s.players[i].id == me ? l.from + SIMD3(0, 0.05, 0) : SIMD3(-500, 0.1, 100 + Float(i) * 3)
      if s.players[i].id == me { s.players[i].yaw = yaw }
    }
  }
  var out = Ride(), known = Set<String>(), left: [Float] = [], right: [Float] = [], tick = 0, released: Int?
  let start = sim.state.player(me)!.position
  for f in 0..<rate * 4 {
    let now = Double(f) / Double(rate)
    var events: [GameEvent] = []
    while tick * rate <= f * 60 {
      var i = PlayerInput()
      (i.tick, i.yaw) = (sim.state.tick &+ 1, yaw)
      if simd_distance(sim.state.player(me)!.position, start) > 8.5, released == nil { released = tick }
      if tick > 20 {
        if released == nil { i.move = sideways ? SIMD2(1, 0) : SIMD2(0, 1); i.buttons = sprint ? [.sprint] : [] }
        else if back, tick < released! + 25 { i.move = SIMD2(0, -1) }
      }
      events += sim.step(inputs: [me: i])
      tick += 1
    }
    let s = sim.state, p = s.player(me)!
    var i = CharacterInput()                                       // as in CharacterCast.input
    (i.position, i.velocity, i.yaw, i.mode, i.crouch, i.sprinting) = (p.position, p.velocity, p.yaw, CharacterInput.Mode(rawValue: p.mode.rawValue) ?? .grounded, p.crouch, p.sprinting)
    (i.groundNormal, i.landingSpeed) = (p.motor.groundNormal, p.motor.landingSpeed)
    animator.update(i, dt: 1 / Float(rate)) { world.collision.groundHeight(at: $0) }
    if animator.pose.stop > 0 { out.seen.append(now) }
    for case .landed(let who, _, _) in events where who == me { out.landed.append(now) }
    sound.frame(s, events: events, local: me, viewed: me, camera: behind(p), season: "winter", night: false, dt: 1 / Float(rate))
    let x = try audio.render(48000 / rate) { for q in $0 where q.sound.hasPrefix("skate.") || q.sound.hasPrefix("step.") { if known.insert("\(q.sound) \(q.began)").inserted { out.heard.append((q.sound, now, q.loudness)) } } }
    left += x.left; right += x.right
  }
  tape.add(left, right)
  out.missing = audio.missing
  return out
}

/// On every kind of ground, only a pair of skates may glide and only shoes may step. On ice also in other ways and at other frame rates.
func skates() throws {
  let library = try AnimationLibrary()
  func report(_ name: String, _ r: Ride, skates: Bool, stops want: Int) {
    let strokes = r.heard.filter { $0.sound.hasSuffix(".stroke") }.count, stops = r.heard.filter { $0.sound.hasSuffix(".stop") }
    // Whoever jumps off an edge lands with a step, on skates too.
    let steps = r.heard.filter { h in h.sound.hasPrefix("step.") && !r.landed.contains { abs($0 - h.time) < 0.05 } }.count
    print("  \(name): " + r.heard.map { "\($0.sound) \(String(format: "%.2f", $0.time)) (\(f1($0.loudness)))" }.joined(separator: ", ") + (r.seen.isEmpty ? "" : ", in the picture " + r.seen.map { String(format: "%.2f", $0) }.joined(separator: " ")))
    if skates {
      check(strokes >= 2 && stops.count == want && steps == 0, "strokes, \(want == 0 ? "no" : "one") stop and no footstep")
      check(r.seen.count == stops.count && zip(r.seen, stops).allSatisfy { abs($0 - $1.time) < 0.001 }, "the picture brakes in the same frame")
    } else { check(strokes + stops.count + r.seen.count == 0 && steps >= 2, "footsteps only") }
    check(r.missing.isEmpty, "no sound was missing\(r.missing.map { " " + $0 }.joined())")
  }
  for surface in [SurfaceTag.ice, .brick, .concrete, .wood, .grass, .snow, .carpet, .tile, .metal] {
    guard let l = lane(surface, 15) ?? lane(surface, 11) else { print("  \(surface): no free stretch of it on the campus"); continue }
    print("\n\(surface)\(l.inside ? ", indoors" : "") at \(f1(l.from.x)), \(f1(l.from.y)), \(f1(l.from.z))")
    for skin in ["hockey", "husky"] { report(skin, try ride(l, skin, library, tape: "skates_\(surface)_\(skin)"), skates: skin == "hockey", stops: 1) }
    guard surface == .ice else { continue }
    report("from a run", try ride(l, "hockey", library, tape: "skates_run", sprint: false), skates: true, stops: 1)
    report("pulls back", try ride(l, "hockey", library, tape: "skates_back", back: true), skates: true, stops: 1)
    report("sideways, blades across already", try ride(l, "hockey", library, tape: "skates_side", sideways: true, sprint: false), skates: true, stops: 0)
    for rate in [30, 120] { report("\(rate) pictures a second", try ride(l, "hockey", library, tape: "skates_\(rate)", rate: rate), skates: true, stops: 1) }
  }
}

// MARK: Glass

/// Breaks real panes and doors through the collision world, as rounds do.
func glass() throws {
  let w = world.collision, sizes = w.panes.map(\.size).sorted()
  print("\n\(sizes.count) panes, sides from \(f1(sizes.first ?? 0)) to \(f1(sizes.last ?? 0)) m, half below \(f1(sizes[sizes.count / 2])), \(sizes.filter { $0 < 1.15 }.count * 100 / sizes.count) % count as small; \(world.doors.count) doors")
  var config = MatchConfig()
  config.totalPlayers = 1
  let sim = Simulation(world: world, nav: nil, config: config)
  sim.start()
  _ = sim.step(inputs: [:])
  /// Somewhere in front of the glass with nothing in between, or behind walls.
  func stand(_ p: SIMD3<Float>, _ n: SIMD3<Float>, _ d: Float) -> SIMD3<Float>? {
    for turn: Float in [0, 0.5, -0.5, 1, -1] {
      let yaw = yawPitch(of: n).yaw + turn, q = p + forward(yaw: yaw) * d
      if w.raycast(from: p + forward(yaw: yaw) * 0.3, direction: forward(yaw: yaw), maxDistance: d) == nil { return q }
    }
    return nil
  }
  var top: Float = 0
  func hear(_ name: String, at ear: SIMD3<Float>, facing p: SIMD3<Float>, _ smash: () -> Void) throws -> (sound: String, late: Double, loud: Float, length: Double)? {
    let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5), sound = MatchSound(audio: audio, world: world), tape = Tape("glass_\(name)")
    audio.setVolumes(master: 1, music: 0, effects: 1)
    var s = sim.state
    s.phase = .playing
    var found: (String, Double, Float, Double)?
    var left: [Float] = [], right: [Float] = []
    for k in 0..<240 {
      s.tick += 1
      s.players[0].mode = .grounded
      s.players[0].velocity = .zero
      s.players[0].position = ear - SIMD3(0, 1.6, 0)
      s.players[0].yaw = yawPitch(of: p - ear).yaw
      var c = CameraState()
      (c.position, c.yaw) = (ear, s.players[0].yaw)
      var events: [GameEvent] = []
      if k == 30 { smash(); events = w.takeShattered().map { .glassBroken(pane: $0.pane, position: $0.position, normal: $0.normal, size: $0.size) } }
      sound.frame(s, events: events, local: s.players[0].id, viewed: s.players[0].id, camera: c, season: "winter", night: false, dt: 1.0 / 60)
      let x = try audio.render(800) { for q in $0 where q.sound.hasPrefix("glass.") { let t = Double(k - 30) / 60; found = found.map { ($0.0, $0.1, max($0.2, q.loudness), t) } ?? (q.sound, t, q.loudness, t) } }
      left += x.left; right += x.right
    }
    tape.add(left, right)
    top = max(peak(left), peak(right))
    check(audio.missing.isEmpty, "no sound was missing\(audio.missing.map { " " + $0 }.joined())")
    return found.map { (sound: $0.0, late: $0.1, loud: $0.2, length: $0.3 - $0.1) }
  }
  let kinds: [(String, String, (GlassPane) -> Bool)] = [("window", "glass.break.small", { $0.size > 0.6 && $0.size < 1.1 }), ("wall of glass", "glass.break.large", { $0.size > 1.8 })]
  for (name, want, fits) in kinds {
    guard let i = w.panes.indices.first(where: { i in fits(w.panes[i]) && [Float(4), 20, 50].allSatisfy { stand(w.panes[i].center, w.panes[i].normal, $0) != nil } }) else { print("  no \(name) with a free view"); continue }
    let g = w.panes[i]
    for d: Float in [4, 20, 50] {
      w.setBrokenPanes([])
      let x = try hear("\(want.dropFirst(12))_\(Int(d))m", at: stand(g.center, g.normal, d)!, facing: g.center) { w.breakPane(i, towards: g.normal) }
      print("  \(name) of \(f1(g.size)) m from \(Int(d)) m: \(x.map { "\($0.sound) after \(String(format: "%.2f", $0.late)) s at \(f1($0.loud)) dB for \(f1(Float($0.length))) s" } ?? "nothing")")
      check(x?.sound == want, "it breaks like a \(name)")
    }
    w.setBrokenPanes([])
  }
  // A blast in front of a glass wall: everything within 3 m goes at once.
  func around(_ g: GlassPane) -> [Int] { w.panes.indices.filter { simd_distance_squared(w.panes[$0].center, g.center) < 9 } }
  let walls = stride(from: 0, to: w.panes.count, by: 97).map { w.panes[$0] }.filter { $0.size > 1.4 && stand($0.center, $0.normal, 4) != nil }
  if let g = walls.max(by: { around($0).count < around($1).count }) {
    let near = around(g), x = try hear("blast", at: stand(g.center, g.normal, 4)!, facing: g.center) { near.forEach { w.breakPane($0, towards: g.normal) } }
    print("  \(near.count) panes at once from 4 m: loudest \(x.map { f1($0.loud) } ?? "-") dB, peak \(f1(20 * log10(max(top, 1e-6)))) dBFS")
    check(near.count > 5 && x != nil && top < 0.97, "many panes together do not clip")
    w.setBrokenPanes([])
  }
  for whole in [true, false] {
    guard let i = world.doors.indices.first(where: { world.doors[$0].hasGlass && world.doors[$0].isGlass == whole }) else { print("  no such door"); continue }
    let k = world.doors[i], c = k.position + SIMD3(0, 1.3, 0), ear = stand(c, forward(yaw: k.yaw), 4) ?? stand(c, -forward(yaw: k.yaw), 4) ?? c + forward(yaw: k.yaw) * 3
    let x = try hear("door_\(whole ? "glass" : "wood")", at: ear, facing: c) { w.breakDoor(i, towards: forward(yaw: k.yaw)) }
    print("  \(k.prefab): \(x.map { "\($0.sound) at \(f1($0.loud)) dB" } ?? "nothing")")
    check(x?.sound == (whole ? "glass.break.door" : "glass.break.small"), "\(whole ? "a glass door crumbles" : "a wooden door loses a small window")")
    w.setDoorBroken(i, false)
  }
}

// MARK: Rooms

/// Stands in the middle of every room of the campus and asks the engine what kind of room it believes to be in.
func rooms() throws {
  let audio = try AudioEngine(folder: root.appending(path: "Assets/audio"), offline: true, seed: 5), sound = MatchSound(audio: audio, world: world)
  audio.setVolumes(master: 1, music: 0, effects: 1)
  var config = MatchConfig()
  config.totalPlayers = 1
  let sim = Simulation(world: world, nav: nil, config: config)
  sim.start()
  _ = sim.step(inputs: [:])
  var s = sim.state, table: [String: [String: Int]] = [:], open: [String: Int] = [:]
  s.phase = .playing
  /// nil under the open sky.
  func ask(_ ear: SIMD3<Float>) throws -> AudioRoom? {
    s.tick += 1
    (s.players[0].mode, s.players[0].velocity, s.players[0].position) = (.grounded, .zero, ear - SIMD3(0, 1.6, 0))
    var c = CameraState()
    c.position = ear
    sound.frame(s, events: [], local: s.players[0].id, viewed: s.players[0].id, camera: c, season: "winter", night: false, dt: 0.25)
    _ = try audio.render(256)
    return audio.director.around.indoors > 0.5 ? audio.director.around.room : nil
  }
  func middle(_ r: RoomDef) -> SIMD3<Float> {
    let o = r.outline ?? [], m = o.isEmpty ? SIMD2((r.bounds.min.x + r.bounds.max.x) / 2, (r.bounds.min.z + r.bounds.max.z) / 2) : o.reduce(SIMD2()) { $0 + $1 } / Float(o.count)
    return SIMD3(m.x, r.bounds.min.y + 1.7, m.y)
  }
  let all = world.chunks.flatMap { c in (c.meta.rooms ?? []).map { (building: c.meta.name, room: $0) } }
  for x in all where x.room.contains(middle(x.room)) {
    if let k = try ask(middle(x.room)) { table[x.room.type, default: [:]]["\(k)", default: 0] += 1 } else { open[x.room.type, default: 0] += 1 }
  }
  print("\n\(all.count) rooms")
  for (t, k) in table.sorted(by: { $0.value.values.reduce(0, +) > $1.value.values.reduce(0, +) }) { print("  \(t.padding(toLength: 13, withPad: " ", startingAt: 0)) " + k.sorted { $0.value > $1.value }.map { "\($0.key) \($0.value)" }.joined(separator: ", ") + (open[t].map { ", under the open sky \($0)" } ?? "")) }
  check(["office", "bedroom", "dorm", "living", "bath", "classroom"].allSatisfy { t in table[t].map { $0["room", default: 0] * 100 > $0.values.reduce(0, +) * 97 } ?? false }, "offices, dorms and classrooms are rooms")
  for (building, name, want) in [("Matthews Arena", "The Ice", AudioRoom.arena), ("Matthews Arena", "Section 5", .arena), ("Matthews Arena", "Section 40", .arena), ("Matthews Arena", "Lower Walkway", .arena), ("Matthews Arena", "Balcony, Street End", .arena),
                                 ("Matthews Arena", "Locker Room Corridor", .corridor), ("Matthews Arena", "Ticket Office", .room), ("Matthews Arena", "Lobby", .hall), ("Marino", "Marino Gymnasium", .gym), ("Ruggles", "Ruggles concourse", .hall), ("Ruggles", "Orange Line platform", .tunnel)] {
    guard let x = all.first(where: { $0.building.contains(building) && $0.room.name == name }) else { check(false, "there is no \(name) in \(building)"); continue }
    let got = try ask(middle(x.room))
    check(got == want, "\(name), \(building): \(got.map { "\($0)" } ?? "open sky")\(got == want ? "" : " instead of \(want)")")
  }
}

if args.contains("--platforms") { try platforms() }
else if args.contains("--lifts") { try lifts() }
else if args.contains("--skates") { try skates() }
else if args.contains("--glass") { try glass() }
else if args.contains("--rooms") { try rooms() }
else { try match() }
print(failures == 0 ? "\neverything passed" : "\n\(failures) checks failed")
exit(failures == 0 ? 0 : 1)
