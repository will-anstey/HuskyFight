import AVFoundation
import Foundation
import HFCore
import simd
import Synchronization

/// All sound of the game. Create it while loading (it decodes the short sounds, about 0.1 s) and call it from the game thread, or from any other:
/// every call only takes a lock for a moment and never waits for the disk, the device or the audio thread.
///
///     let audio = try AudioEngine(folder: AssetLocator.asset("audio"))
///     audio.start()
///     audio.setMusic(.menu)
///
/// Each frame: `setListener`, `setEnvironment`, `follow` for the people nearby, `sustain` for what hums and hisses, `handle` for what happened.
/// Positions are in the game's world coordinates. See Gameplay.swift for the table from game events to sounds.
public final class AudioEngine: @unchecked Sendable {
  private enum Command {
    case play(Director.Request)
    case cancel(UInt32)
    case loop(UInt64, Director.Request, kept: Bool, fade: Float)
    case move(UInt64, Director.Request)
    case stop(UInt64, Float)
    case music(MusicState)
    case volumes(Float, Float, Float)
    case train(Trains.Report)
    case warn(AudioTrain, SIMD3<Float>, own: Bool, occlusion: Float)
    case silence
  }

  /// What the callers leave for the control thread.
  private struct Inbox {
    var commands: [Command] = []
    var ear = Director.Ear()
    var around = AudioSurroundings()
    var bodies: [UInt32: SIMD3<Float>] = [:]
    var music = MusicState.silence
    var occluder: (@Sendable (_ source: SIMD3<Float>, _ ear: SIMD3<Float>) -> Float)?
    var nextLoop: UInt64 = 1 << 52        // sustained loops and trains count below that
    var lastWhizz = 0
  }

  let bank: Bank
  let mixer: Mixer
  let director: Director
  let output: Output
  private let loader: Loader
  private let inbox = Mutex(Inbox())
  private let alarm = DispatchSemaphore(value: 0)
  private let alive = Atomic<Bool>(false)
  private let offline: Bool
  private var spare: [Command] = []

  // MARK: Life

  /// folder holds bank.json and the sound files. offline renders on request instead of playing, see `render`.
  public init(folder: URL, offline: Bool = false, seed: UInt64 = 0) throws {
    self.offline = offline
    bank = try Bank(folder: folder)
    mixer = Mixer(reverb: Reverb(Director.spaces(bank)))
    output = Output(mixer: mixer, offline: offline)
    loader = Loader(mixer.streams)
    director = Director(bank: bank, mixer: mixer, output: output, loader: loader, seed: seed != 0 ? seed : UInt64(Date().timeIntervalSince1970 * 1000))
    inbox.withLock { $0.commands.reserveCapacity(512) }
    spare.reserveCapacity(512)
    let a = alarm
    output.wake = { a.signal() }
  }

  deinit { alive.store(false, ordering: .relaxed); loader.stop() }

  /// Opens the output device on the audio thread's own time. If there is none, or it disappears, it keeps trying.
  public func start() {
    guard !offline, !alive.exchange(true, ordering: .relaxed) else { return }
    loader.start()
    let t = Thread { [weak self] in
      var watch = Watch()
      while let s = self, s.alive.load(ordering: .relaxed) {
        s.supervise(&watch)
        s.step(running: s.output.running)
        let a = s.alarm
        _ = a.wait(timeout: .now() + .milliseconds(s.output.running ? 8 : 100))
      }
      self?.output.stop()
    }
    t.name = "HuskyFight.audio"
    t.qualityOfService = .userInteractive
    t.start()
  }

  public func stop() { alive.store(false, ordering: .relaxed); alarm.signal(); loader.stop() }

  private struct Watch { var beat = -1, since = DispatchTime.now(), retry = DispatchTime.now(), pause = 1.0 }

  /// Starts the device, and starts it again when it changed or when no sound has been asked for although it should run.
  private func supervise(_ w: inout Watch) {
    let now = DispatchTime.now(), beat = mixer.clock.load(ordering: .relaxed)
    if beat != w.beat { (w.beat, w.since, w.pause) = (beat, now, 1) }
    let changed = output.interrupted.exchange(false, ordering: .relaxed)
    if changed { (w.retry, w.pause) = (now, 1) }
    let stalled = output.running && now > w.since + 1.5
    guard changed || stalled || !output.running, now >= w.retry else { return }
    if stalled { audioLog.notice("the output device stopped asking for sound, starting again") }
    do {
      try output.start()
      audioLog.notice("audio runs, \(self.output.binaural ? "binaural" : "stereo", privacy: .public)")
    } catch {
      audioLog.error("audio cannot start: \(error.localizedDescription, privacy: .public)")
    }
    w.since = .now()
    w.retry = .now() + w.pause
    w.pause = min(w.pause * 2, 5)
  }

  /// Takes the mail and lets the director work.
  private func step(running: Bool) {
    spare.removeAll(keepingCapacity: true)
    inbox.withLock {
      swap(&$0.commands, &spare)
      director.ear = $0.ear
      director.around = $0.around
      director.bodies = $0.bodies
    }
    for c in spare {
      switch c {
      case .play(var q):
        guard running else { continue }           // nobody wants to hear all of it at once when the device comes back
        q.due += mixer.clock.load(ordering: .relaxed)
        director.play(q)
      case .cancel(let o): director.cancel(owner: o)
      case .loop(let id, let q, let kept, let fade): director.startLoop(id, q, kept: kept, fade: fade)
      case .move(let id, let q): director.moveLoop(id, q)
      case .stop(let id, let fade): director.stopLoop(id, fade: fade)
      case .music(let m): director.setMusic(m)
      case .volumes(let a, let m, let e): director.setVolumes(master: a, music: m, effects: e)
      case .train(let r): director.trains.report(r, mixer.clock.load(ordering: .relaxed))
      case .warn(let kind, let p, let own, let o): if running { director.trains.warn(kind, at: p, own: own, occlusion: o, director) }
      case .silence: director.silence()
      }
    }
    director.tick()
  }

  // MARK: Every frame

  /// Where the ears are: usually the camera. yaw 0 looks north and grows clockwise, positive pitch looks up.
  public func setListener(position: SIMD3<Float>, yaw: Float, pitch: Float) {
    inbox.withLock { $0.ear = Director.Ear(position: position, yaw: yaw, pitch: pitch) }
  }

  /// Chooses ambience, reverberation and wind. Changes fade by themselves.
  public func setEnvironment(_ s: AudioSurroundings) { inbox.withLock { $0.around = s } }

  /// The same with one argument for each value. roomType is the `type` of the `RoomDef` around the listener.
  public func setEnvironment(indoors: Float, roomType: String = "", stormDistance: Float = .infinity, height: Float = 1.7, speed: Float = 0,
                             season: String = "autumn", night: Bool = false, gliding: Bool = false) {
    var s = AudioSurroundings()
    (s.indoors, s.room, s.stormDistance, s.height, s.speed) = (indoors, AudioRoom(type: roomType), stormDistance, height, speed)
    (s.season, s.night, s.gliding) = (AudioSeason(rawValue: season) ?? .autumn, night, gliding)
    setEnvironment(s)
  }

  /// Tells where a player is, so that sounds which last a while (reloading, eating) move along. owner is any number except 0, best the player's id plus 1.
  public func follow(_ owner: UInt32, at position: SIMD3<Float>) { inbox.withLock { $0.bodies[owner] = position } }
  public func forget(_ owner: UInt32) { inbox.withLock { $0.bodies[owner] = nil } }

  /// Called for sounds that come without an occlusion value, on the calling thread and only if they could be heard: 0 for a clear path, 1 for walls.
  public func setOccluder(_ f: (@Sendable (_ source: SIMD3<Float>, _ ear: SIMD3<Float>) -> Float)?) { inbox.withLock { $0.occluder = f } }

  // MARK: Sounds

  /// Plays a sound once. Without a position it is the listener's own and plays in front. gain and pitch are factors on top of the mix,
  /// occlusion is 0...1 (nil asks the occluder), delay in seconds. With an owner it moves along with `follow` and can be cancelled.
  public func play(_ sound: Sound, at position: SIMD3<Float>? = nil, gain: Float = 1, pitch: Float = 1, occlusion: Float? = nil, delay: Float = 0, owner: UInt32 = 0) {
    guard gain > 0 else { return }
    emit(sound, at: position, db: decibels(gain), pitch: pitch, occlusion: occlusion, delay: delay, owner: owner)
  }

  /// The same with a level in decibels.
  func emit(_ sound: Sound, at position: SIMD3<Float>? = nil, db: Float = 0, pitch: Float = 1, occlusion: Float? = nil, delay: Float = 0, owner: UInt32 = 0) {
    guard let i = index(of: sound) else { return }
    let e = bank.entries[i], k = bank.kinds[e.kind]
    var q = Director.Request(sound: i, position: position, gain: db, pitch: min(max(pitch, 0.25), 4), occlusion: occlusion ?? 0, owner: owner, due: Int(delay * 48000))
    if let p = position, let curve = k.curve {
      let ear = inbox.withLock { $0.ear.position }, d = simd_distance(p, ear)
      guard d < curve.reach else { return }
      if occlusion == nil { q.occlusion = occlude(p, ear) }
      if k.delayed { q.due += Int(d / 343 * 48000) }
    }
    post(.play(q))
  }

  /// Drops what this owner still has scheduled, for example the rest of a reload.
  public func cancel(owner: UInt32) { post(.cancel(owner)) }

  /// Drops everything that is scheduled, for example when a match ends.
  public func cancelAll() { post(.silence) }

  /// Starts a sound that goes on until `stopLoop`.
  public func startLoop(_ sound: Sound, at position: SIMD3<Float>? = nil, gain: Float = 1, pitch: Float = 1, occlusion: Float? = nil, fade: Float = 0.1) -> LoopHandle {
    let (id, ear) = inbox.withLock { b in b.nextLoop += 1; return (b.nextLoop, b.ear.position) }
    if let i = index(of: sound) {
      post(.loop(id, Director.Request(sound: i, position: position, gain: decibels(gain), pitch: pitch, occlusion: occlusion ?? position.map { occlude($0, ear) } ?? 0), kept: false, fade: fade))
    }
    return LoopHandle(id: id)
  }

  /// Moves or changes a loop. All values replace the old ones.
  public func moveLoop(_ loop: LoopHandle, at position: SIMD3<Float>? = nil, gain: Float = 1, pitch: Float = 1, occlusion: Float = 0) {
    post(.move(loop.id, Director.Request(sound: -1, position: position, gain: decibels(gain), pitch: pitch, occlusion: occlusion)))
  }

  public func stopLoop(_ loop: LoopHandle, fade: Float = 0.2) { post(.stop(loop.id, fade)) }

  /// A loop without a handle: call it every frame for as long as it should go on, and it fades out when you stop calling.
  /// key tells loops of the same sound apart, for example the id of the vending machine.
  public func sustain(_ sound: Sound, key: UInt32 = 0, at position: SIMD3<Float>? = nil, gain: Float = 1, pitch: Float = 1, occlusion: Float? = nil) {
    guard let i = index(of: sound) else { return }
    var o = occlusion ?? 0
    if occlusion == nil, let p = position, let reach = bank.kinds[bank.entries[i].kind].curve?.reach {
      let ear = inbox.withLock { $0.ear.position }
      if simd_distance(p, ear) < reach { o = occlude(p, ear) }
    }
    post(.loop(UInt64(i + 1) << 32 | UInt64(key), Director.Request(sound: i, position: position, gain: decibels(gain), pitch: pitch, occlusion: o), kept: true, fade: 0.25))
  }

  /// One car of a running train. Call it every frame for every car within about 300 m; half a second after the last call it is gone. The engine
  /// makes the rest of it: wheels, joints, motors, curves, brakes, doors and chimes. id is any number of its own for each car, index 0 the first
  /// car, position the middle of the car on top of the rails, doors 0...1. Ask for the occlusion a few times a second, it glides in between.
  public func train(_ line: AudioTrain, id: UInt32, index: Int, position: SIMD3<Float>, direction: SIMD3<Float>, speed: Float, halfLength: Float, doors: Float = 0, occlusion: Float = 0) {
    post(.train(Trains.Report(id: id & 0x7FFF_FFFF, kind: line, first: index == 0, position: position, direction: direction, speed: speed, halfLength: halfLength, doors: doors, occlusion: saturate(occlusion))))
  }

  /// Bell or horn of the train whose front is at a place. own: it is the listener who stands on the track.
  func warn(_ line: AudioTrain, at p: SIMD3<Float>, own: Bool, occlusion: Float?) {
    let ear = earPosition
    if simd_distance(p, ear) < 700 { post(.warn(line, p, own: own, occlusion: own ? 0 : occlusion ?? occlude(p, ear))) }
  }

  /// Interface sounds: "hover", "click", "back", "error", "confirm" and "tick". Full names from the bank work too.
  public func playUI(_ name: String) {
    let full = "ui." + name
    play(Sound(bank.find(full) != nil ? full : bank.find(name) != nil ? name : "ui.click"))
  }

  // MARK: Music and volumes

  public func setMusic(_ state: MusicState) {
    let changed = inbox.withLock { b in
      guard b.music != state else { return false }
      b.music = state
      return true
    }
    if changed { post(.music(state)) }
  }

  /// Slider positions from 0 to 1.
  public func setVolumes(master: Float, music: Float, effects: Float) { post(.volumes(saturate(master), saturate(music), saturate(effects))) }

  // MARK: Looking inside

  public struct Statistics: Sendable {
    /// Voices heard in the last block, and the share of one core that mixing takes.
    public var voices = 0, load: Float = 0
    public var seconds = 0.0
    public var binaural = false, running = false
    public var memory = 0
  }

  public var statistics: Statistics {
    let c = mixer.clock.load(ordering: .relaxed), s = Double(c) / Bank.rate
    return Statistics(voices: mixer.sounding.load(ordering: .relaxed), load: s > 0 ? Float(Double(mixer.busy.load(ordering: .relaxed)) / 1e9 / s) : 0,
                      seconds: s, binaural: output.binaural, running: output.running, memory: bank.size)
  }

  /// All names in the bank, and those that were asked for in vain.
  public var sounds: [String] { bank.entries.map(\.name) }
  public var missing: [String] { bank.missing.withLock { $0.sorted() } }
  public func variations(of sound: Sound) -> Int { bank.find(sound.name).map { bank.entries[$0].takes.count } ?? 0 }

  // MARK: Offline

  /// Renders the next frames as left and right channel, with the same graph as when playing. Only for an engine made with `offline: true`.
  public func render(_ frames: Int, binaural: Bool = false, observe: (([(sound: String, variation: Int, loudness: Float, began: Int)]) -> Void)? = nil) throws -> (left: [Float], right: [Float]) {
    precondition(offline)
    if !output.running || output.binaural != binaural { try output.start(forceBinaural: binaural) }
    var l: [Float] = [], r: [Float] = []
    l.reserveCapacity(frames); r.reserveCapacity(frames)
    while l.count < frames {
      loader.drain()
      step(running: true)
      loader.drain()
      let n = min(512, frames - l.count), b = try output.render(n)
      l.append(contentsOf: UnsafeBufferPointer(start: b.floatChannelData![0], count: n))
      r.append(contentsOf: UnsafeBufferPointer(start: b.floatChannelData![1], count: n))
      observe?(director.playing)
    }
    return (l, r)
  }

  // MARK: Helpers

  private func post(_ c: Command) {
    inbox.withLock { b in if b.commands.count < 4096 { b.commands.append(c) } }
    alarm.signal()
  }

  private func index(of s: Sound) -> Int? {
    if let i = bank.find(s.name) { return i }
    bank.miss(s.name)
    return nil
  }

  private func occlude(_ p: SIMD3<Float>, _ ear: SIMD3<Float>) -> Float {
    guard let f = inbox.withLock({ $0.occluder }) else { return 0 }
    return saturate(f(p, ear))
  }

  var earPosition: SIMD3<Float> { inbox.withLock { $0.ear.position } }

  /// True at most once in 60 ms: several pellets that pass together make one sound.
  func mayWhizz() -> Bool {
    let now = mixer.clock.load(ordering: .relaxed)
    return inbox.withLock { b in
      guard now - b.lastWhizz > 2880 || now < b.lastWhizz || b.lastWhizz == 0 else { return false }
      b.lastWhizz = max(now, 1)
      return true
    }
  }
}
