import Foundation
import HFCore
import simd
import Synchronization

/// Decides what is heard: turns requests into voices, keeps loops alive, mixes ambience and music, and ducks. Belongs to the control thread.
final class Director {
  struct Request {
    var sound: Int
    /// nil plays it right in front, for the listener's own actions.
    var position: SIMD3<Float>?
    /// In decibels, on top of the level in the bank.
    var gain: Float = 0
    var pitch: Float = 1
    /// 0 is a clear path, 1 a solid wall in between.
    var occlusion: Float = 0
    /// Moves with this body, see `bodies`, or with a car of a train. 0 stays where it is.
    var owner: UInt32 = 0
    /// When to start, on the mixer's clock.
    var due = 0
  }

  struct Ear {
    var position = SIMD3<Float>(0, 0, 0)
    var yaw: Float = 0, pitch: Float = 0
  }

  private struct Active {
    var sound = -1, kind = 0, take = 0
    var priority: Float = 0
    /// At the ear, in LUFS.
    var loudness: Float = -90
    var request = Request(sound: -1)
    var level: Float = 0           // of the take
    var pitch: Float = 1           // random part
    var loop: UInt64 = 0
    var born = 0
    var leaving = false
  }

  private struct Loop {
    var request: Request
    var fade: Float = 0, goal: Float = 1, speed: Float = 8
    var voice = -1
    /// When it began. A random part keeps several loops of one sound from running in step.
    var born: Int
    /// For sustained loops: ends when nobody has asked for it for a while.
    var kept: Int?
  }

  private struct Heard { var level: Float, cutoff: Float, send: Float, direction: SIMD3<Float> }

  private struct Bed { var sound: Int; var stream = -1; var level: Float = 0; var want: Float = 0 }

  private struct Deck {
    var streams: [Int]
    var levels: [Float]            // of the takes, linear
    var layers: [Float]            // of the tension stems, moving towards their goals
    var starts: [Int]              // after the first one, in samples
    var started = false, leaving = false
    var fadeOut: Float = 0.6
  }

  static let threshold: Float = -62
  private static let seconds = Int(Bank.rate)

  let bank: Bank, mixer: Mixer, output: Output, loader: Loader
  var ear = Ear()
  var around = AudioSurroundings()
  var bodies: [UInt32: SIMD3<Float>] = [:]
  private(set) var state = MusicState.silence

  let trains: Trains
  var random: SplitMix
  private(set) var clock = 0
  private var active = [Active](repeating: Active(), count: Mixer.spatial + Mixer.flat)
  private var waiting: [Request] = []
  private var loops: [UInt64: Loop] = [:]
  private var history: [(Int, Int)]
  private var right = SIMD3<Float>(1, 0, 0), up = SIMD3<Float>(0, 1, 0), back = SIMD3<Float>(0, 0, 1)
  // Volumes, already as levels in decibels.
  private var effects: Float = 0, music: Float = 0
  private var duckWorld: Float = 0, duckBed: Float = 0, bang = 0, alarmed = 0
  var duck: (world: Float, bed: Float) { (duckWorld, duckBed) }
  private var beds: [Bed] = []
  private var decks: [Deck] = []
  private var rest = 0
  private var nextBird = 0
  private let bedIndex: [String: Int], wind: (fall: UInt64, glide: UInt64) = (1, 2)
  /// Tests that listen to single sounds switch the beds and birds off.
  var ambience = true

  init(bank: Bank, mixer: Mixer, output: Output, loader: Loader, seed: UInt64) {
    (self.bank, self.mixer, self.output, self.loader) = (bank, mixer, output, loader)
    random = SplitMix(state: seed)
    history = Array(repeating: (-1, -1), count: bank.entries.count)
    trains = Trains(bank)
    let names = ["campusDay", "wind", "night", "room", "corridor", "library", "gym", "tunnel", "arena", "stormFar", "stormNear", "stormInside", "stormIndoors"]
    var ix: [String: Int] = [:]
    for n in names { if let s = bank.find("amb." + n) { ix[n] = beds.count; beds.append(Bed(sound: s)) } }
    bedIndex = ix
    for (id, name) in [(wind.fall, "wind.fall"), (wind.glide, "glider.wind")] {
      if let s = bank.find(name) { loops[id] = Loop(request: Request(sound: s, gain: -90), fade: 1, born: 0) }
    }
  }

  /// The impulse responses in the order in which `Reverb.wanted` counts them: outdoors, then the rooms.
  static func spaces(_ bank: Bank) -> [Bank.Take?] {
    ["outdoors", "room", "corridor", "room", "hall", "gym", "tunnel", "arena"].map { bank.find("space." + $0).flatMap { i in bank.entries[i].takes.first } }
  }

  // MARK: Requests

  func play(_ q: Request) { waiting.append(q) }

  func cancel(owner: UInt32) { waiting.removeAll { $0.owner == owner } }

  func startLoop(_ id: UInt64, _ q: Request, kept: Bool, fade: Float) {
    if loops[id] != nil { moveLoop(id, q); loops[id]!.kept = kept ? clock : nil; loops[id]!.goal = 1; return }
    loops[id] = Loop(request: q, speed: 1 / max(fade, 0.01), born: clock - Int(random.next() % 4_800_000), kept: kept ? clock : nil)
  }

  func moveLoop(_ id: UInt64, _ q: Request) {
    guard var l = loops[id] else { return }
    let sound = l.request.sound
    l.request = q
    if q.sound < 0 { l.request.sound = sound }
    loops[id] = l
  }

  func stopLoop(_ id: UInt64, fade: Float) {
    loops[id]?.goal = 0
    loops[id]?.speed = 1 / max(fade, 0.01)
  }

  func setVolumes(master: Float, music m: Float, effects e: Float) {
    // Half way on a slider should sound half as loud, so the slider is squared.
    output.setVolume(master * master)
    effects = decibels(e * e)
    music = decibels(m * m)
  }

  func silence() { waiting.removeAll(); trains.clear() }

  /// Pushes the rest of the world down while the listener is being warned.
  func alarm(seconds: Float) { alarmed = clock + Int(seconds * Float(Bank.rate)) }

  private func body(_ owner: UInt32) -> SIMD3<Float>? { owner == 0 ? nil : bodies[owner] ?? trains.carrier(owner)?.position }

  // MARK: One step, about a hundred times a second

  func tick() {
    let now = mixer.clock.load(ordering: .acquiring)
    let dt = min(Float(now - clock) / Float(Bank.rate), 0.1)
    clock = now
    orient()
    for i in active.indices where active[i].sound >= 0 && mixer.voices[i].phase.load(ordering: .acquiring) == Voice.Phase.done {
      if active[i].loop != 0, loops[active[i].loop]?.voice == i { loops[active[i].loop]!.voice = -1 }
      active[i] = Active()
      mixer.voices[i].phase.store(Voice.Phase.idle, ordering: .releasing)
    }
    stepDucks(dt)
    trains.step(dt, self)
    // Whatever is due before the next step or two starts at its exact sample.
    if !waiting.isEmpty {
      let soon = now + 1024
      var later: [Request] = []
      for q in waiting { if q.due > soon { later.append(q) } else { start(q) } }
      waiting = later
    }
    stepLoops(dt)
    for i in active.indices where active[i].sound >= 0 && !active[i].leaving { refresh(i) }
    surround(dt)
    stepMusic(dt)
  }

  private func orient() {
    let f = forward(yaw: ear.yaw), c = cos(ear.pitch), s = sin(ear.pitch)
    right = HFCore.right(yaw: ear.yaw)
    up = SIMD3(0, 1, 0) * c - f * s
    back = -(f * c + SIMD3(0, 1, 0) * s)
  }

  /// Level, tone and direction of something at the ear.
  private func hear(_ k: Bank.Kind, _ q: Request) -> Heard {
    guard let curve = k.curve, let p = q.position else { return Heard(level: 0, cutoff: 20000, send: k.send - 6, direction: SIMD3(0, 0, -1)) }
    let d = p - ear.position, n = simd_length(d), o = saturate(q.occlusion)
    let far = curve.level(n)
    let u = n > 0.05 ? d / n : SIMD3(0, 0, -1)
    var dir = SIMD3(dot(u, right), dot(u, up), dot(u, back))
    // Right next to the head there is no direction, only here.
    if n < 1 { dir = simd_normalize(simd_mix(SIMD3(0, 0, -1), dir, SIMD3(repeating: n * n))) }
    // Air takes the highs of distant sounds, walls take more, and without binaural sound a dull tone tells what is behind.
    let air = 20000 / (1 + pow(n / 110, 1.3)), wall = exp(lerp(log(20000), log(k.wallCutoff), pow(o, 0.7)))
    var cut = 1 / sqrt(1 / (air * air) + 1 / (wall * wall))
    if !output.binaural { cut *= lerp(1, 0.5, saturate(dir.z * 1.4 - 0.2)) }
    // Reverberation fades more slowly than the sound itself, so distance is heard too.
    return Heard(level: far + o * k.wallLevel, cutoff: cut * 1.4, send: min(k.send - 0.45 * far + o * 3, 6), direction: dir)
  }

  private func bus(_ k: Bank.Kind, ducks: Bool) -> Float { (k.group == .music ? music : effects) + (ducks || k.over || k.curve == nil ? 0 : duckWorld) }

  private func start(_ request: Request) {
    var q = request
    if let b = body(q.owner) { q.position = b }
    begin(q, loop: 0, from: 0)
  }

  /// Finds a voice for a sound. Returns nil if it is too quiet or less important than what is playing.
  @discardableResult private func begin(_ q: Request, loop: UInt64, from: Int) -> Int? {
    let e = bank.entries[q.sound], k = bank.kinds[e.kind], h = hear(k, q)
    guard !e.streamed else { return nil }
    let loudness = e.level + q.gain + h.level
    if loop == 0, loudness < Self.threshold { return nil }
    let spatial = k.curve != nil && q.position != nil
    let range = spatial ? 0..<Mixer.spatial : Mixer.spatial..<(Mixer.spatial + Mixer.flat)
    var idle = -1, used = 0, same = 0
    var weakest = (voice: -1, score: Float.infinity), rival = weakest
    for i in range {
      if active[i].sound < 0 { if idle < 0 { idle = i }; continue }
      if active[i].leaving { continue }
      let s = active[i].loudness + active[i].priority * 0.6
      used += 1
      if s < weakest.score { weakest = (i, s) }
      if active[i].kind == e.kind { same += 1; if s < rival.score { rival = (i, s) } }
    }
    let score = loudness + e.priority * 0.6
    if same >= k.limit { if rival.score < score { retire(rival.voice) } else { return nil } }
    else if used >= range.count - 3 { if weakest.score < score { retire(weakest.voice) } else { return nil } }
    guard idle >= 0 else { return nil }

    let n = e.takes.count
    var t = 0
    if n > 1 {      // never the same twice in a row, and with many variations not the one before that either
      let (a, b) = history[q.sound]
      repeat { t = Int(random.next() % UInt64(n)) } while t == a || (n > 3 && t == b)
      history[q.sound] = (t, a)
    }
    let take = e.takes[t], v = mixer.voices[idle]
    var a = Active(sound: q.sound, kind: e.kind, take: t, priority: e.priority, loudness: loudness, request: q, level: take.gain, loop: loop, born: clock)
    a.pitch = 1 + e.jitter * (2 * random.unit() - 1)
    active[idle] = a
    v.sound = Voice.Source(samples: take.samples!, frames: take.frames, channels: take.channels, loops: e.loops, delay: max(output.lag, q.due - clock), start: from % take.frames)
    v.gain.value = loop != 0 ? 0 : gain(take.gain + q.gain + h.level + bus(k, ducks: e.ducks))
    v.send.value = gain(h.send)
    v.cutoff.value = h.cutoff
    v.rate.value = q.pitch * a.pitch * (trains.carrier(q.owner)?.doppler ?? 1)
    v.release.store(false, ordering: .relaxed)
    if spatial { output.place(idle, h.direction) }
    v.phase.store(Voice.Phase.armed, ordering: .releasing)
    if k.name == "explosion", loudness > -26 { bang = clock }
    return idle
  }

  private func retire(_ i: Int) {
    mixer.voices[i].release.store(true, ordering: .relaxed)
    active[i].leaving = true
    if active[i].loop != 0 { loops[active[i].loop]?.voice = -1 }
  }

  private func refresh(_ i: Int) {
    if let b = body(active[i].request.owner) { active[i].request.position = b }
    let a = active[i], e = bank.entries[a.sound], k = bank.kinds[a.kind]
    var q = a.request, fade: Float = 0
    if a.loop != 0 {
      guard let l = loops[a.loop] else { retire(i); return }
      q = l.request
      fade = decibels(l.fade)
      active[i].request = q
      mixer.voices[i].rate.value = q.pitch * a.pitch
    }
    if let t = trains.carrier(q.owner) { mixer.voices[i].rate.value = q.pitch * a.pitch * t.doppler }
    let h = hear(k, q)
    active[i].loudness = e.level + q.gain + h.level + fade
    let v = mixer.voices[i]
    v.gain.value = gain(a.level + q.gain + h.level + fade + bus(k, ducks: e.ducks))
    v.send.value = gain(h.send)
    v.cutoff.value = h.cutoff
    if i < Mixer.spatial { output.place(i, h.direction) }
  }

  private func stepLoops(_ dt: Float) {
    for (id, var l) in loops {
      if let k = l.kept, clock - k > Self.seconds / 4, l.goal > 0 { l.goal = 0; l.speed = 4 }
      l.fade = l.goal > l.fade ? min(l.goal, l.fade + l.speed * dt) : max(l.goal, l.fade - l.speed * dt)
      if l.goal == 0, l.fade == 0 {
        if l.voice >= 0 { retire(l.voice) }
        loops[id] = nil
        continue
      }
      if let b = body(l.request.owner) { l.request.position = b }
      let e = bank.entries[l.request.sound]
      let loudness = e.level + l.request.gain + hear(bank.kinds[e.kind], l.request).level + decibels(max(l.fade, 0.05))
      loops[id] = l
      if l.voice < 0, loudness > Self.threshold + 3 { loops[id]!.voice = begin(l.request, loop: id, from: clock - l.born) ?? -1 }
      else if l.voice >= 0, loudness < Self.threshold - 3 { retire(l.voice); loops[id]!.voice = -1 }
    }
  }

  /// Warnings push the world down, and a blast nearby takes the music's breath for a moment.
  private func stepDucks(_ dt: Float) {
    let loud = clock < alarmed || active.contains { $0.sound >= 0 && !$0.leaving && bank.entries[$0.sound].ducks }
    let shock = clock - bang < Self.seconds / 4 && bang > 0
    let world: Float = loud ? -7 : 0, bed: Float = loud ? -8 : shock ? -5 : 0
    duckWorld += (world - duckWorld) * damp(world < duckWorld ? 14 : 1.6, dt)
    duckBed += (bed - duckBed) * damp(bed < duckBed ? 18 : 1.8, dt)
  }

  // MARK: Surroundings

  private func surround(_ dt: Float) {
    let a = around, inside = saturate(a.indoors), outside = 1 - inside
    mixer.reverb.wanted.store(inside > 0.5 ? 1 + a.room.rawValue : 0, ordering: .relaxed)

    // How much of each bed we want, as a factor on its level in the bank.
    var want = [String: Float]()
    let storm = a.stormDistance, within = saturate(0.5 - storm / 16), near = saturate(1 - max(storm, 0) / 90) * (1 - within), far = saturate(1.15 - max(storm - 40, 0) / 380) * (1 - within) * (1 - near * 0.7)
    let calm = (1 - within) * (1 - 0.8 * near), high = saturate((a.height - 12) / 60)
    let cold: Float = a.season == .autumn ? 0.35 : a.season == .winter ? 0.8 : 1.3
    want["campusDay"] = a.night ? 0 : outside * calm * (1 - 0.75 * high) * (a.season == .snowDay ? 0.4 : 1)
    want["night"] = a.night ? outside * calm * (1 - 0.6 * high) : 0
    want["wind"] = outside * (1 - within) * (cold + 1.3 * high + 0.5 * near)
    want["stormFar"] = outside * far
    want["stormNear"] = outside * near
    want["stormInside"] = outside * within
    want["stormIndoors"] = inside * max(within, near * 0.7, far * 0.3) * (a.room == .tunnel ? 0.4 : 1)
    for (room, bed) in [(AudioRoom.room, "room"), (.corridor, "corridor"), (.library, "library"), (.hall, "room"), (.gym, "gym"), (.tunnel, "tunnel"), (.arena, "arena")] where room == a.room {
      want[bed] = inside * (room == .hall ? 1.3 : 1)
    }
    // Through walls and windows a little of the outdoors remains.
    if inside > 0, a.room != .tunnel { want[a.night ? "night" : "campusDay", default: 0] += inside * calm * 0.13 }
    for (name, i) in bedIndex { step(&beds[i], ambience ? want[name] ?? 0 : 0, dt) }

    // Rushing air.
    let rush = saturate((a.speed - 8) / 38)
    loops[wind.fall]?.request.gain = a.gliding || rush == 0 ? -90 : lerp(-26, 1, pow(rush, 0.55))
    loops[wind.fall]?.request.pitch = 0.82 + 0.3 * rush
    loops[wind.glide]?.request.gain = a.gliding ? lerp(-9, 2, saturate((a.speed - 5) / 20)) : -90
    loops[wind.glide]?.request.pitch = 0.9 + 0.2 * saturate((a.speed - 5) / 25)
    if ambience { wildlife(a, storm) }
  }

  private func step(_ b: inout Bed, _ want: Float, _ dt: Float) {
    b.level += (want - b.level) * damp(want > b.level ? 1.6 : 1.1, dt)
    if want < 0.004, b.level < 0.004 { b.level = 0 }
    let e = bank.entries[b.sound], t = e.takes[0]
    if b.stream < 0 {
      guard b.level > 0.004, let s = stream(t, loops: true, from: Int(random.next() % UInt64(t.frames))) else { return }
      b.stream = s
    }
    let s = mixer.streams[b.stream]
    if s.phase.load(ordering: .acquiring) == Stream.Phase.free { b.stream = -1; return }             // the file could not be read
    if s.phase.load(ordering: .acquiring) == Stream.Phase.ready { s.phase.store(Stream.Phase.playing, ordering: .releasing) }
    s.goal.value = 1
    s.speed.value = 4
    s.gain.value = b.level * gain(t.gain + effects + duckBed)
    if b.level == 0 { close(b.stream); b.stream = -1 }
  }

  /// Birds in the trees by day.
  private func wildlife(_ a: AudioSurroundings, _ storm: Float) {
    if nextBird == 0 { nextBird = clock + Self.seconds * 2 }
    if clock > nextBird {
      let quiet = a.night || storm < 150 || a.season == .snowDay
      nextBird = clock + Int(Float(Self.seconds) * lerp(3, a.season == .autumn ? 11 : 20, random.unit()))
      if !quiet, a.height < 40, let s = bank.find(random.unit() < (a.season == .autumn ? 0.45 : 0.75) ? "bird.chickadee" : "bird.sparrow") {
        let turn = random.unit() * 2 * .pi, d = lerp(14, 45, random.unit())
        play(Request(sound: s, position: ear.position + SIMD3(sin(turn) * d, lerp(3, 9, random.unit()), cos(turn) * d), occlusion: a.indoors, due: clock))
      }
    }
  }

  // MARK: Streams and music

  private func stream(_ t: Bank.Take, loops: Bool, from: Int) -> Int? {
    guard let i = mixer.streams.firstIndex(where: { $0.phase.load(ordering: .acquiring) == Stream.Phase.free && $0.take == nil }) else { return nil }
    let s = mixer.streams[i]
    (s.take, s.loops, s.from) = (t, loops, from)
    s.begin.store(0, ordering: .relaxed)
    s.goal.value = 0
    s.gain.value = 0
    s.phase.store(Stream.Phase.opening, ordering: .releasing)
    loader.nudge()
    return i
  }

  private func close(_ i: Int) {
    mixer.streams[i].phase.store(Stream.Phase.closing, ordering: .releasing)
    loader.nudge()
  }

  private static func piece(_ s: MusicState) -> [String] {
    switch s {
    case .silence: []
    case .menu: ["music.menu"]
    case .lobby: ["music.lobby"]
    case .airship: ["music.airship"]
    case .calm: ["music.calm"]
    case .tension, .finale: ["music.tension.pulse", "music.tension.drive", "music.tension.brass", "music.tension.final"]
    case .victory: ["stinger.victory", "music.victory"]
    case .defeat: ["stinger.defeat"]
    }
  }

  func setMusic(_ s: MusicState) {
    let old = Self.piece(state), new = Self.piece(s)
    state = s
    guard old != new else { return }
    let ending = s == .victory || s == .defeat
    for i in decks.indices { decks[i].leaving = true; decks[i].fadeOut = ending ? 4 : 0.6 }
    rest = 0
    raise(new)
  }

  /// Prepares the streams of a piece. They start together as soon as all of them are ready.
  private func raise(_ names: [String]) {
    var d = Deck(streams: [], levels: [], layers: [], starts: [])
    for (i, n) in names.enumerated() {
      guard let s = bank.find(n) else { bank.miss(n); continue }
      let e = bank.entries[s], t = e.takes[0]
      // The menu theme opens with its last two bars, a drum break that leads into the first.
      let from = n == "music.menu" ? t.frames - 2 * 4 * 26880 : 0
      guard let k = stream(t, loops: e.loops && n != "music.calm", from: max(0, from)) else { continue }
      d.streams.append(k)
      d.levels.append(gain(t.gain))
      d.layers.append(i == 0 || names.count < 4 ? 1 : 0)
      d.starts.append(n == "music.victory" ? Int(2.75 * Bank.rate) : 0)
    }
    if !d.streams.isEmpty { decks.append(d) }
  }

  private func stepMusic(_ dt: Float) {
    if rest > 0, clock > rest { rest = 0; if case .calm = state { raise(Self.piece(state)) } }
    let volume = gain(music + duckBed)
    for i in decks.indices.reversed() {
      let set = decks[i].streams.map { mixer.streams[$0] }
      if !decks[i].started {
        if decks[i].leaving { decks[i].streams.forEach(close); decks.remove(at: i); continue }
        guard set.allSatisfy({ $0.phase.load(ordering: .acquiring) == Stream.Phase.ready }) else { continue }
        for (j, s) in set.enumerated() {
          s.begin.store(clock + 4096 + decks[i].starts[j], ordering: .relaxed)
          s.phase.store(Stream.Phase.playing, ordering: .releasing)
        }
        decks[i].started = true
      }
      var level: Float = 1
      switch state { case .tension(let x): level = saturate(x); case .finale: level = 1.01; default: break }
      let layered = decks[i].streams.count == 4
      for (j, s) in set.enumerated() {
        if layered, !decks[i].leaving {
          let aim = [saturate(level / 0.12), saturate((level - 0.2) / 0.2), saturate((level - 0.5) / 0.2), saturate((level - 0.8) / 0.15)][j]
          decks[i].layers[j] += (aim - decks[i].layers[j]) * damp(0.9, dt)
        }
        s.goal.value = decks[i].leaving ? 0 : 1
        s.speed.value = decks[i].leaving ? decks[i].fadeOut : layered ? 0.7 : 6
        s.gain.value = decks[i].levels[j] * decks[i].layers[j] * volume
      }
      let over = set.allSatisfy { $0.phase.load(ordering: .acquiring) == Stream.Phase.done }
      if over || (decks[i].leaving && set.allSatisfy { $0.fade.value == 0 }) {
        if over, !decks[i].leaving, case .calm = state { rest = clock + Int(Float(Self.seconds) * lerp(35, 80, random.unit())) }
        decks[i].streams.forEach(close)
        decks.remove(at: i)
      }
    }
  }

  /// For tests. began is on the mixer's clock, in samples.
  var playing: [(sound: String, variation: Int, loudness: Float, began: Int)] { active.filter { $0.sound >= 0 && !$0.leaving }.map { (bank.entries[$0.sound].name, $0.take, $0.loudness, $0.born) } }
}

struct SplitMix {
  var state: UInt64
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
}
