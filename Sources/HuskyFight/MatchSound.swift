import Foundation
import HFAudio
import HFCore
import HFSim
import HFWorld
import simd

/// What a match sounds like. Feeds the audio engine once per frame from the state and its events: one-shots, loops, trains, skates, surroundings
/// and music. The headless test in Tools/audio/check plays a match of bots through this same file.
final class MatchSound {
  private let audio: AudioEngine, world: CampusWorld
  private let rooms: [(def: RoomDef, volume: Float, sound: AudioRoom)]
  private let rink: SIMD3<Float>?               // above the middle of the ice
  private let ears: Ears
  private var here = AudioRoom.room, nextLook: Float = 0
  private var clock: Float = 0
  private var tick = 0                          // last second of the countdown that was played
  private var heat: Float = 0                   // 1 right after a hit, given or taken, then cools down
  private var outAt: Float?                     // when the local player was knocked out

  private let lines: [AudioTrain]
  private var cars: [TrainCar] = []
  private var walls: [UInt32: (occlusion: Float, next: Float)] = [:]      // between the ears and each car
  private var singing: (level: Float, speed: Float) = (0, 0)              // of the rails that the viewed player stands on
  private var nextTrack: Float = 0
  private var alerted: (line: Int, train: Int, until: Float) = (-1, -1, 0) // the train that the viewed player has been told about
  private var lastTick: UInt32 = 0, still: Float = 0                      // for how long the match has stood still, because it is paused

  /// What the skates of somebody have done, see PlayerState.skates.
  private struct Skates { var position: SIMD3<Float>; var way: Float = 0, left = false, fast: Float = 0, stopped: Float = 9, ahead = true }
  private var skates: [PlayerID: Skates] = [:]

  /// Tells how much stands between a sound and the ears. A clear path costs one ray and a blocked one three, so a sound round the corner is less dull.
  private final class Ears: @unchecked Sendable {
    let world: CollisionWorld
    var budget = 0
    init(_ w: CollisionWorld) { world = w }
    func blocked(_ source: SIMD3<Float>, _ ear: SIMD3<Float>, mask: SurfaceMask = .all, reach: Float = 250) -> Float {
      func hit(_ p: SIMD3<Float>) -> Bool {
        let d = p - ear, n = simd_length(d)
        budget -= 1
        return n > 0.8 && world.raycast(from: ear, direction: d / n, maxDistance: n - 0.4, mask: mask) != nil
      }
      guard budget > 0, simd_distance(source, ear) < reach, hit(source) else { return 0 }
      let d = source - ear, side = simd_length(SIMD2(d.x, d.z)) > 0.1 ? simd_normalize(SIMD3(-d.z, 0, d.x)) * 1.6 : SIMD3(1.6, 0, 0)
      return 1 - (hit(source + side) ? 0 : 0.3) - (hit(source - side) ? 0 : 0.3)
    }
  }

  init(audio: AudioEngine, world: CampusWorld) {
    (self.audio, self.world) = (audio, world)
    rooms = world.chunks.flatMap { $0.meta.rooms ?? [] }.map { let v = Self.volume($0); return ($0, v, AudioRoom(type: $0.type, volume: v)) }
    rink = rooms.filter { $0.sound == .arena }.max { $0.volume < $1.volume }.map { let b = $0.def.bounds; return SIMD3((b.min.x + b.max.x) / 2, b.min.y + 5, (b.min.z + b.max.z) / 2) }
    ears = Ears(world.collision)
    lines = world.trains.lines.map { AudioTrain(line: $0.line) }
    audio.setOccluder { [ears] in ears.blocked($0, $1) }
  }

  /// viewed is the player whom the camera follows, local the one who sits at this Mac.
  func frame(_ s: MatchState, events: [GameEvent], local: PlayerID, viewed: PlayerID, camera c: CameraState, season: String, night: Bool, dt: Float) {
    guard let v = s.player(viewed) else { return }
    clock += dt
    ears.budget = 60
    // Half way between the camera and the head: what is beside the player is beside us, and turning the view turns the sound.
    let head = v.position + SIMD3(0, v.eyeHeight, 0)
    let ear = simd_distance(head, c.position) < 6 ? (head + c.position) / 2 : c.position
    audio.setListener(position: ear, yaw: c.yaw, pitch: c.pitch)
    for p in s.players where p.isAlive { audio.follow(owner(p.id), at: p.position + SIMD3(0, 1.1, 0)) }

    for e in events {
      note(e, viewed: viewed)
      if let h = happening(e, s, viewed: viewed) { audio.handle(h) }
    }
    if s.phase == .countdown {
      let left = Int((s.phaseDuration - s.phaseTime).rounded(.up))
      if left != tick, (1...5).contains(left) { audio.handle(.countdown(left)) }
      tick = left
    }
    loops(s, v, ear)
    skate(s, viewed: viewed, dt: dt)
    trains(s, v, ear, dt: dt)
    surroundings(s, v, ear, season: season, night: night)
    heat = max(0, heat - dt / 25)
    if s.player(local)?.isAlive == false { outAt = outAt ?? clock } else { outAt = nil }
    audio.setMusic(music(s, v, local: local))
  }

  private func owner(_ id: PlayerID) -> UInt32 { UInt32(id.rawValue) + 1 }
  private func item(_ k: ItemKind) -> AudioItem { AudioItem(rawValue: k.rawValue) ?? .none }

  private func note(_ e: GameEvent, viewed: PlayerID) {
    if case .damage(let target, let source, _, _, _, _) = e, source != .none, target == viewed || source == viewed { heat = 1 }
  }

  /// Every GameEvent in the words of the audio engine.
  private func happening(_ e: GameEvent, _ s: MatchState, viewed: PlayerID) -> Happening? {
    func at(_ id: PlayerID, _ height: Float = 1.1) -> SIMD3<Float> { (s.player(id)?.position ?? SIMD3(0, -1000, 0)) + SIMD3(0, height, 0) }
    switch e {
    case .shot(let id, let k, let p, _): return .shot(item(k), at: p, own: id == viewed)
    case .tracer(let id, _, let a, let b): return id == viewed ? nil : .tracer(from: a, to: b)
    case .impact(let p, _, let surface, let k): return .impact(surface, by: item(k), at: p)
    case .damage(let id, let by, _, let armor, let head, let p):
      return .damage(at: p, own: id == viewed, byOwn: by == viewed && id != viewed, armor: armor, head: head, storm: by == .none)
    case .eliminated(let id, let by, _, _): return .eliminated(at: at(id), own: id == viewed, byOwn: by == viewed && id != viewed, train: s.player(id)?.cause == .train)
    case .explosion(let p, let k, _): return .explosion(item(k), at: p)
    case .pickup(let id, let stack): return .pickup(item(stack.kind), at: at(id), own: id == viewed)
    case .dropped(_, let stack, let p): return .dropped(item(stack.kind), at: p)
    case .containerOpened(let id, let p):
      return .opened(AudioContainer(rawValue: s.containers.first { $0.id == id }?.kind ?? 1) ?? .bin, at: p + SIMD3(0, 0.8, 0))
    case .door(let id, let p, let opening): return .door(AudioDoor(prefab: Int(id) < world.doors.count ? world.doors[Int(id)].prefab : ""), opening: opening, at: p)     // already at the height of the handle
    case .jumped(let id): return .jumped(at: at(id, 0.3), own: id == viewed)
    case .landed(let id, let speed, let surface): return .landed(surface, speed: speed, at: at(id, 0.1), own: id == viewed)
    case .footstep(let id, let p, let surface, let loud):
      if s.player(id)?.skates == true { return nil }          // see skate
      return .footstep(surface, (s.player(id)?.crouch ?? 0) > 0.5 ? .crouch : loud ? .run : .walk, at: p + SIMD3(0, 0.1, 0), own: id == viewed)
    case .mantled(let id): return .mantled(at: at(id), own: id == viewed)
    case .reload(let id, let k):
      return .reload(item(k), seconds: Arsenal.weapon(k).singleLoad ? 0 : s.player(id)?.actionDuration ?? 0, at: at(id), owner: owner(id))
    case .reloadStep(let id, let k): return .reloadStep(item(k), at: at(id), owner: owner(id))
    case .dryFire(let id): return .dryFire(item(s.player(id)?.activeItem.kind ?? .none), at: at(id))
    case .equipped(let id, let k): return .equipped(item(k), at: at(id), owner: owner(id))
    case .melee(let id, let hit): return .melee(item(s.player(id)?.weapon.strikeKind ?? .none), hit: hit, at: at(id))
    case .thrown(_, let k, let p): return .thrown(item(k), at: p)
    case .useStarted(let id, let k): return .useStarted(item(k), seconds: s.player(id)?.actionDuration ?? 0, at: at(id, 1.4), owner: owner(id))
    case .useCancelled(let id, _): return .useCancelled(owner: owner(id))
    case .used(let id, let k): return .used(item(k), at: at(id), own: id == viewed && k.isHealing)
    case .armorBroken(let id): return .armorBroken(at: at(id), own: id == viewed)
    case .leftAirship(let id): return .leftAirship(at: at(id), own: id == viewed)
    case .gliderOpened(let id): return .gliderOpened(at: at(id, 2), own: id == viewed)
    case .gliderClosed(let id): return .gliderClosed(at: at(id, 2), own: id == viewed)
    case .noise(let p, let k): return .noise(item(k), at: p)
    case .emote(let id, let n): return .emote(Int(n), at: at(id, 1.6))
    case .stormWarning: return .stormWarning
    case .stormClosing: return .stormClosing
    case .phaseChanged(let p): return p == .airship ? .countdown(0) : nil
    case .supplyIncoming(_, let p): return .supplyIncoming(at: p)
    case .supplyLanded(_, let p): return .supplyLanded(at: p)
    // A wooden door with a small window in it breaks like a window.
    case .glassBroken(let pane, let p, _, let size): return .glassBroken(size: size, door: pane == CollisionWorld.noPane && size > 0.8, at: p)
    case .elevator(let id, let e, let p): return lift(Int(id), e, s, cab: p)
    case .trainHorn(let line, let p, let id, _): return .trainHorn(line < lines.count ? lines[line] : .commuter, at: p, own: id == viewed)
    case .victory: return nil                   // see music
    }
  }

  /// The bell, the doors and the buttons sit where the cab meets the landing, so they are heard on both sides of the doors.
  private func lift(_ i: Int, _ e: ElevatorEvent, _ s: MatchState, cab: SIMD3<Float>) -> Happening? {
    guard i < world.elevators.count, i < s.elevators.count else { return nil }
    let l = world.elevators[i], state = s.elevators[i]
    func landing(_ n: Int) -> SIMD3<Float> {
      let stop = l.stops[min(n, l.stops.count - 1)]
      return SIMD3(l.position.x, stop.y + 1.2, l.position.z) + forward(yaw: l.yaw) * (stop.rear == true ? -l.landingDoorPlane : l.landingDoorPlane)
    }
    switch e {
    case .departed: return .elevator(.departed, at: cab)
    case .arrived: return .elevator(.arrived, at: landing(Int(state.to)))
    case .opening: return .elevator(.opening, at: landing(Int(state.to)))
    case .closing: return .elevator(.closing, at: landing(Int(state.to)))
    case .called:
      // Nobody says who pressed it: the panel in the cab or the button of a landing that waits, whichever has somebody next to it.
      let buttons = [cab] + l.stops.indices.filter { state.calls >> UInt32($0) & 1 != 0 }.map(landing)
      func away(_ p: SIMD3<Float>) -> Float { s.players.reduce(.infinity) { $1.isAlive ? min($0, simd_distance_squared($1.position + SIMD3(0, 1.2, 0), p)) : $0 } }
      return buttons.min { away($0) < away($1) }.map { .elevator(.called, at: $0) }
    }
  }

  private func loops(_ s: MatchState, _ v: PlayerState, _ ear: SIMD3<Float>) {
    for c in s.containers where simd_distance_squared(c.position, ear) < (c.kind == ContainerState.supplyCrate ? 14400 : 196) {
      if c.kind == 3 { audio.sustain("vending.hum", key: c.id, at: c.position + SIMD3(0, 1, 0)) }
      if c.kind == ContainerState.supplyCrate, !c.opened { audio.sustain("crate.beacon", key: c.id, at: c.position + SIMD3(0, 1, 0)) }
    }
    for p in s.projectiles where p.kind == .steamCan && p.resting {
      audio.sustain("steamCan.hiss", key: p.id, at: p.position, gain: p.steamRadius / Projectile.steamRadius)
    }
    if s.airship.active { audio.sustain("airship.engines", at: s.airship.position, occlusion: 0) }
    for (i, l) in world.elevators.enumerated() where i < s.elevators.count && simd_distance_squared(SIMD2(l.position.x, l.position.z), SIMD2(ear.x, ear.z)) < 400 {
      let now = l.pose(s.elevators[i], tick: s.tick), v = abs(now.speed)
      if v > 0.05 { audio.sustain("elevator.hum", key: UInt32(i), at: SIMD3(l.position.x, now.y + 1.2, l.position.z), gain: 0.4 + 0.24 * v, pitch: 0.72 + 0.112 * v) }
    }
    if v.isAlive, v.health < 30 { audio.sustain("health.low", gain: 1 - 0.7 * v.health / 30) }
  }

  /// Every car in reach. The engine makes the noise; here it learns where they are and what stands in between.
  private func trains(_ s: MatchState, _ v: PlayerState, _ ear: SIMD3<Float>, dt: Float) {
    still = s.tick == lastTick ? still + dt : 0
    lastTick = s.tick
    guard still < 0.15 else { return }          // paused: whoever is not reported falls silent
    let now = TrainSchedule.time(tick: s.tick)
    world.trains.cars(at: now, into: &cars)
    for c in cars {
      let f = direction(yaw: c.yaw, pitch: c.pitch), along = min(max(simd_dot(ear - c.position, f), -0.8 * c.halfLength), 0.8 * c.halfLength)
      let near = c.position + f * along + SIMD3(0, 1.8, 0)
      guard simd_distance_squared(near, ear) < 330 * 330 else { continue }
      if clock >= walls[c.id]?.next ?? 0, ears.budget > 6 {      // some of them each frame, each about four times a second
        walls[c.id] = (ears.blocked(near, ear, mask: .all.subtracting(.movers), reach: 400), clock + 0.2 + Float(c.id % 8) * 0.01)
      }
      audio.train(lines[c.line], id: c.id, index: c.index, position: c.position, direction: f, speed: c.speed, halfLength: c.halfLength, doors: c.doors, occlusion: walls[c.id]?.occlusion ?? 1)
    }
    if walls.count > 200 { walls = walls.filter { $0.value.next > clock - 1 } }

    // Whoever stands on a track hears it in the rails first. A bell rings when the HUD says "Get off the tracks", see HUDLayer.trainAlarm.
    if clock >= nextTrack {
      nextTrack = clock + 0.1
      let here = v.isAlive && v.mode == .grounded
      let beside = here ? world.trains.nextTrain(at: v.position, time: now, margin: 1.2) : nil
      singing = beside.map { $0.arrives > 0 && $0.arrives < 9 && $0.speed > 3 ? (1 - Float($0.arrives) / 9, $0.speed) : (0, 0) } ?? (0, 0)
      if beside != nil, let n = world.trains.nextTrain(at: v.position, time: now, margin: 0.6), n.arrives > 0, n.arrives < 8 {
        if n.line != alerted.line || n.train != alerted.train || clock > alerted.until { audio.play("train.alert") }
        alerted = (n.line, n.train, clock + 3)
      }
    }
    if singing.level > 0.02 { audio.sustain("train.rails", at: v.position, gain: singing.level * (0.5 + 0.5 * singing.level), pitch: 0.85 + 0.012 * min(singing.speed, 25), occlusion: 0) }
  }

  /// Skaters push off about every three metres, left and right in turn, and throw both blades across the ground when they brake hard.
  private func skate(_ s: MatchState, viewed: PlayerID, dt: Float) {
    for p in s.players where p.isAlive && p.skates {
      var k = skates[p.id] ?? Skates(position: p.position)
      let moved = simd_distance(SIMD2(p.position.x, p.position.z), SIMD2(k.position.x, k.position.z)), v = simd_length(SIMD2(p.velocity.x, p.velocity.z)), feet = p.position + SIMD3(0, 0.05, 0)
      k.position = p.position
      k.stopped += dt
      k.fast = max(v, k.fast - 7 * dt)
      if v > 2 { k.ahead = abs(wrapAngle(yawPitch(of: p.velocity).yaw - p.yaw)) < 1.2 }
      if p.mode == .grounded, moved < 3 {
        k.way += moved
        if k.fast > 3.4, v < k.fast * 0.55, v < 2.4, k.stopped > 0.7, k.ahead {          // the same rule as Animator.brake
          audio.handle(.skate(p.ground, .stop, speed: k.fast, at: feet, own: p.id == viewed))
          (k.stopped, k.fast, k.way) = (0, 0, 1.5)
        } else if k.way > 3.1, v > 1 {
          audio.handle(.skate(p.ground, k.left ? .left : .right, speed: p.crouch > 0.5 ? min(v, 2) : v, at: feet, own: p.id == viewed))
          k.left.toggle()
          k.way = 0
        }
      }
      skates[p.id] = k
    }
  }

  /// In cubic metres.
  private static func volume(_ r: RoomDef) -> Float {
    let d = r.bounds.max - r.bounds.min
    guard let o = r.outline, o.count > 2 else { return d.x * d.y * d.z }
    return abs(o.indices.reduce(0) { let a = o[$1], b = o[($1 + 1) % o.count]; return $0 + a.x * b.y - b.x * a.y }) / 2 * d.y
  }

  /// The smallest room around the ears. Walkways and balconies that look down on the rink belong to its hall.
  private func room(_ ear: SIMD3<Float>) -> AudioRoom {
    if let rink, case let d = rink - ear, case let n = simd_length(d), n < 70,
       n < 1 || world.collision.raycast(from: ear, direction: d / n, maxDistance: n, mask: .sight.subtracting(.movers)) == nil { return .arena }
    return rooms.filter { $0.def.contains(ear) }.min { $0.volume < $1.volume }?.sound ?? here
  }

  private func surroundings(_ s: MatchState, _ v: PlayerState, _ ear: SIMD3<Float>, season: String, night: Bool) {
    var a = AudioSurroundings()
    let inside = world.collision.isIndoors(ear)
    if inside, clock >= nextLook { (nextLook, here) = (clock + 0.2, room(ear)) }        // five times a second is enough
    if v.mode == .skydiving || v.mode == .gliding || v.mode == .airborne { a.speed = simd_length(v.velocity) }
    (a.indoors, a.room, a.gliding) = (inside ? 1 : 0, here, v.mode == .gliding)
    if s.storm.stage > 0 { a.stormDistance = s.storm.radius - simd_distance(SIMD2(ear.x, ear.z), s.storm.center) }
    if !inside { a.height = ear.y - (world.collision.groundHeight(at: ear) ?? 0) }
    (a.season, a.night) = (AudioSeason(rawValue: season) ?? .autumn, night)
    audio.setEnvironment(a)
  }

  private func music(_ s: MatchState, _ v: PlayerState, local: PlayerID) -> MusicState {
    switch s.phase {
    case .lobby, .countdown: return .lobby
    case .airship: return .airship
    case .finished: return s.winner == local ? .victory : outAt.map { clock - $0 > 7 } == true ? .silence : .defeat
    case .playing:
      if let t = outAt, clock - t < 7 { return .defeat }
      if v.mode == .aboard || v.mode == .skydiving || v.mode == .gliding { return .airship }
      // The later the circle and the fewer people are left, the more of the band plays. A fight brings in the first two layers for a while.
      let circle = Float(s.storm.stage - 2) / 4, people = 1 - Float(s.aliveCount - 3) / 17
      let x = max(circle, people) + (s.storm.closing ? 0.08 : 0)
      if x >= 1 { return .finale }
      let y = max(x, heat > 0.1 ? 0.4 : 0)
      return y < 0.1 ? .calm : .tension((y * 50).rounded() / 50)
    }
  }
}
