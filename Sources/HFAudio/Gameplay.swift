import HFCore
import simd

public enum AudioGait: Int, Sendable { case walk = 0, run, crouch }

/// Raw values equal `ContainerState.kind`.
public enum AudioContainer: UInt8, Sendable { case bin = 1, locker, vending, crate, bed }

public enum AudioDoor: Int, Sendable {
  case wood = 0, metal, glass
  /// From the prefab name of a `DoorDef`, for example "door_glass_double".
  public init(prefab: String) { self = prefab.contains("metal") ? .metal : prefab.contains("glass") && !prefab.contains("wood") ? .glass : .wood }
}

/// What a pair of skates does. Strokes come one after the other, a stop throws both blades across the ground.
public enum AudioStep: Int, Sendable { case left = 0, right, stop }

/// Same names as `HFSim.ElevatorEvent`.
public enum AudioLift: String, Sendable { case called, departed, arrived, opening, closing }

/// What happened in the game, in words this module understands. `at` is where; `own` is true for the player whose ears we have (the viewed one).
public enum Happening: Sendable {
  case shot(AudioItem, at: SIMD3<Float>, own: Bool)
  /// Only for shots of others: whizzes if it passes close by.
  case tracer(from: SIMD3<Float>, to: SIMD3<Float>)
  case impact(SurfaceTag, by: AudioItem, at: SIMD3<Float>)
  /// storm is true when nobody did it.
  case damage(at: SIMD3<Float>, own: Bool, byOwn: Bool, armor: Bool, head: Bool, storm: Bool)
  /// train is true when a train ran over them.
  case eliminated(at: SIMD3<Float>, own: Bool, byOwn: Bool, train: Bool = false)
  case explosion(AudioItem, at: SIMD3<Float>)
  case pickup(AudioItem, at: SIMD3<Float>, own: Bool)
  case dropped(AudioItem, at: SIMD3<Float>)
  case opened(AudioContainer, at: SIMD3<Float>)
  case door(AudioDoor, opening: Bool, at: SIMD3<Float>)
  case jumped(at: SIMD3<Float>, own: Bool)
  /// speed is the vertical speed in m/s.
  case landed(SurfaceTag, speed: Float, at: SIMD3<Float>, own: Bool)
  case footstep(SurfaceTag, AudioGait, at: SIMD3<Float>, own: Bool)
  /// Instead of footsteps for whoever wears skates: one about every 3 m, and `stop` when they brake hard. speed in m/s.
  case skate(SurfaceTag, AudioStep, speed: Float, at: SIMD3<Float>, own: Bool)
  case mantled(at: SIMD3<Float>, own: Bool)
  /// seconds is how long the whole reload takes, 0 for weapons that are filled round by round. owner is the number used with `follow`.
  case reload(AudioItem, seconds: Float, at: SIMD3<Float>, owner: UInt32)
  case reloadStep(AudioItem, at: SIMD3<Float>, owner: UInt32)
  case dryFire(AudioItem, at: SIMD3<Float>)
  case equipped(AudioItem, at: SIMD3<Float>, owner: UInt32)
  case melee(AudioItem, hit: Bool, at: SIMD3<Float>)
  case thrown(AudioItem, at: SIMD3<Float>)
  /// Eating, drinking, unpacking. seconds is how long it takes.
  case useStarted(AudioItem, seconds: Float, at: SIMD3<Float>, owner: UInt32)
  case useCancelled(owner: UInt32)
  case used(AudioItem, at: SIMD3<Float>, own: Bool)
  case armorBroken(at: SIMD3<Float>, own: Bool)
  case leftAirship(at: SIMD3<Float>, own: Bool)
  case gliderOpened(at: SIMD3<Float>, own: Bool)
  case gliderClosed(at: SIMD3<Float>, own: Bool)
  case noise(AudioItem, at: SIMD3<Float>)
  /// 1 wave, 2 dance, 3 howl.
  case emote(Int, at: SIMD3<Float>)
  case stormWarning
  case stormClosing
  /// Whole seconds left before the match begins, 0 is the start.
  case countdown(Int)
  case supplyIncoming(at: SIMD3<Float>)
  case supplyLanded(at: SIMD3<Float>)
  /// size is the side in metres of a square as large as the pane.
  case glassBroken(size: Float, door: Bool, at: SIMD3<Float>)
  /// A train warns somebody on its track. at is its front. The sound moves along with the car given to `train`.
  case trainHorn(AudioTrain, at: SIMD3<Float>, own: Bool)
  case elevator(AudioLift, at: SIMD3<Float>)
}

// Game event (HFSim.GameEvent)      Happening            Sounds
// shot                              shot                 <weapon>.fire near, crossfading into <weapon>.far from about 60 m, late by the speed of sound
// tracer                            tracer               whizz, if it passes within 4 m of the ears
// impact                            impact               impact.<surface>, puck.boards for pucks on hard surfaces, throwable.bounce
// damage                            damage               own: hurt, hurt.armor, hurt.storm. By own: hit.marker, hit.armor, hit.critical. Others: impact.flesh
// eliminated                        eliminated           knockout.swirl there, knockout.confirm for whoever did it; train.hit before that for EliminationCause.train
// explosion                         explosion            slushBomb.explode, steamCan.burst, teeCannon.burst, squeakyToy.explode
// pickup                            pickup               pickup.<item>, pickup.weapon, and armor.on.<item> for armour
// dropped                           dropped              pickup.<item>, lower and softer
// containerOpened                   opened               bin.open, locker.open, vending.clunk, crate.open
// door                              door                 door.<wood|metal|glass>.<open|close>
// jumped, landed, mantled           the same             jump, land.soft or land.hard with step.<surface>.run, mantle
// footstep                          footstep             step.<surface>.<walk|run|crouch>
// (skaters, from their movement)    skate                skate.<ground>.<stroke|stop> with ground ice, brick, stone, wood, grass, snow, carpet or metal
// reload, reloadStep, equipped      the same             <weapon>.reload1...3 spread over the time it takes, <weapon>.equip
// dryFire                           dryFire              <weapon>.dry
// melee                             melee                hockeyStick.swing/hit, fists.swing/hit
// thrown                            thrown               throw
// useStarted, useCancelled, used    the same             use.<item> repeated for as long as it takes, then heal.done
// armorBroken                       armorBroken          armor.break
// leftAirship                       leftAirship          airship.leave (wind.fall follows from the listener's speed)
// gliderOpened, gliderClosed        the same             glider.open, glider.close (glider.wind follows from `gliding`)
// noise                             noise                squeakyToy.squeak
// emote                             emote                emote.howl for 3, cloth for the others
// stormWarning, stormClosing        the same             storm.warning, storm.closing
// phaseChanged                      countdown, setMusic  countdown.tick, countdown.go; music by phase
// victory                           setMusic(.victory)   stinger.victory, then music.victory; setMusic(.defeat) for the others
// supplyIncoming, supplyLanded      the same             crate.incoming, crate.land
// glassBroken                       glassBroken          glass.break.<small|large|door>
// trainHorn                         trainHorn            train.bell (Green Line), train.horn.orange, train.horn.commuter
// elevator                          elevator             elevator.button, .start, .stop and .ding, .open, .close
//
// Loops for `sustain`: vending.hum, steamCan.hiss (while a can lies and steams), crate.beacon, airship.engines, health.low, elevator.hum (while a
// cab moves), train.rails (for whoever stands on a track, before the train comes). Running trains have a call of their own: `AudioEngine.train`.

/// Names put together once, so that playing a sound builds no strings.
///
/// One `static let` for each table: Swift 6.4.2 gives every variable of a shared declaration (`let a = x.map { … }, b = x.map { … }`) the closure of
/// the first one, and does the same with the hidden closures of `??` and `&&`. Equipping a weapon sounded like firing it.
private enum Names {
  static let surfaces = SurfaceTag.allCases.map { "\($0)" }
  static let items = Dictionary(uniqueKeysWithValues: AudioItem.allCases.map { ($0, "\($0)") })
  static func table(_ make: (String) -> String) -> [AudioItem: Sound] { items.mapValues { Sound(make($0)) } }
  static let steps = surfaces.map { s in ["walk", "run", "crouch"].map { Sound("step.\(s).\($0)") } }
  static let impacts = surfaces.map { Sound("impact.\($0)") }
  static let fire = table { "\($0).fire" }
  static let far = table { "\($0).far" }
  static let equip = table { "\($0).equip" }
  static let dry = table { "\($0).dry" }
  static let reload = (1...3).map { i in table { "\($0).reload\(i)" } }
  static let pickup = table { "pickup.\($0)" }
  static let use = table { "use.\($0)" }
  static let armor = table { "armor.on.\($0)" }
  static let doors = ["wood", "metal", "glass"].map { k in ["open", "close"].map { Sound("door.\(k).\($0)") } }
  static let ground: [String] = SurfaceTag.allCases.map {
    switch $0 {
    case .ice: "ice"
    case .brick: "brick"
    case .concrete, .asphalt, .tile, .glass: "stone"
    case .wood: "wood"
    case .grass, .dirt, .foliage: "grass"
    case .snow, .water: "snow"
    case .carpet, .fabric, .flesh: "carpet"
    case .metal, .plastic: "metal"
    }
  }
  static let stroke = ground.map { Sound("skate.\($0).stroke") }
  static let brake = ground.map { Sound("skate.\($0).stop") }
  /// Surfaces that a puck clacks on.
  static let hard: Set<SurfaceTag> = [.concrete, .brick, .metal, .wood, .glass, .tile, .plastic, .asphalt, .ice]
}

extension AudioEngine {
  /// Plays what belongs to something that happened. occlusion as in `play`: nil asks the occluder.
  public func handle(_ h: Happening, occlusion o: Float? = nil) {
    switch h {
    case .shot(let w, let p, let own):
      guard w.isRanged, let near = Names.fire[w], let far = Names.far[w] else { return }
      emit(near, at: p, occlusion: own ? 0 : o)
      if !own { emit(far, at: p, occlusion: o) }

    case .tracer(let a, let b):
      let ear = earPosition, d = b - a, n = simd_length(d)
      guard n > 1 else { return }
      let t = dot(ear - a, d) / (n * n)
      guard t > 0, t < 1 else { return }
      let q = a + d * t, miss = simd_distance(q, ear)
      if miss < 4, mayWhizz() { emit("whizz", at: q, db: -2 * miss, occlusion: 0) }

    case .impact(let s, let by, let p):
      if by.isThrowable { emit("throwable.bounce", at: p, occlusion: o); return }
      if by == .slapshot, Names.hard.contains(s) { emit("puck.boards", at: p, occlusion: o); return }
      let g: Float = switch by { case .flurry: -5; case .snowblower: -7; case .frostbite: -2; case .icicle, .slapshot: 3; default: 0 }
      emit(Names.impacts[Int(s.rawValue)], at: p, db: g, occlusion: o)

    case .damage(let p, let own, let byOwn, let armor, let head, let storm):
      if own { emit(storm ? "hurt.storm" : armor ? "hurt.armor" : "hurt") }
      else if byOwn { emit(head ? "hit.critical" : armor ? "hit.armor" : "hit.marker") }
      else if !storm { emit("impact.flesh", at: p, occlusion: o) }

    case .eliminated(let p, let own, let byOwn, let train):
      if train { emit("train.hit", at: own ? nil : p, occlusion: o) }
      emit("knockout.swirl", at: own ? nil : p, db: train ? -5 : 0, occlusion: o, delay: train ? 0.22 : 0)
      if byOwn, !own { emit("knockout.confirm", delay: 0.06) }

    case .explosion(let k, let p):
      let s: Sound? = switch k { case .slushBomb: "slushBomb.explode"; case .steamCan: "steamCan.burst"; case .teeCannon: "teeCannon.burst"; case .squeakyToy: "squeakyToy.explode"; default: nil }
      if let s { emit(s, at: p, occlusion: o) }

    case .pickup(let k, let p, let own):
      emit((k.rawValue < 10 ? "pickup.weapon" : Names.pickup[k]) ?? "pickup.weapon", at: own ? nil : p, occlusion: o)
      if k.isArmor, let s = Names.armor[k] { emit(s, at: own ? nil : p, occlusion: o, delay: 0.12) }

    case .dropped(let k, let p):
      emit((k.rawValue < 10 ? "pickup.weapon" : Names.pickup[k]) ?? "pickup.weapon", at: p, db: -4, pitch: 0.86, occlusion: o)

    case .opened(let k, let p):
      let s: Sound = switch k { case .bin: "bin.open"; case .locker: "locker.open"; case .vending: "vending.clunk"; case .crate, .bed: "crate.open" }
      emit(s, at: p, occlusion: o)

    case .door(let k, let opening, let p): emit(Names.doors[k.rawValue][opening ? 0 : 1], at: p, occlusion: o)

    case .jumped(let p, let own): emit("jump", at: p, db: own ? -3 : 0, occlusion: own ? 0 : o)
    case .landed(let s, let v, let p, let own):
      let hard = v > 7.5, g = own ? -3 : Float(0), oo = own ? 0 : o
      emit(hard ? "land.hard" : "land.soft", at: p, db: g + min(0, (v - (hard ? 12 : 5)) * 0.8), occlusion: oo)
      emit(Names.steps[Int(s.rawValue)][1], at: p, db: g + 2, pitch: 0.92, occlusion: oo)
    case .footstep(let s, let gait, let p, let own): emit(Names.steps[Int(s.rawValue)][gait.rawValue], at: p, db: own ? -6 : 0, occlusion: own ? 0 : o)
    case .skate(let s, let step, let v, let p, let own):
      let g = lerp(-13, 0, saturate((v - 1.5) / 4)) + (own ? -6 : 0)
      if step == .stop { emit(Names.brake[Int(s.rawValue)], at: p, db: g, occlusion: own ? 0 : o) }
      else { emit(Names.stroke[Int(s.rawValue)], at: p, db: g, pitch: step == .left ? 0.965 : 1.035, occlusion: own ? 0 : o) }
    case .mantled(let p, let own): emit("mantle", at: p, db: own ? -3 : 0, occlusion: own ? 0 : o)

    case .reload(let w, let seconds, let p, let who):
      cancel(owner: who)
      guard w.isRanged else { return }
      emit(Names.reload[0][w]!, at: p, occlusion: o, delay: seconds > 0 ? 0.06 * seconds : 0, owner: who)
      if seconds > 0 {
        emit(Names.reload[1][w]!, at: p, occlusion: o, delay: 0.46 * seconds, owner: who)
        emit(Names.reload[2][w]!, at: p, occlusion: o, delay: max(0, seconds - 0.38), owner: who)
      }
    case .reloadStep(let w, let p, let who): if w.isRanged { emit(Names.reload[1][w]!, at: p, occlusion: o, owner: who) }
    case .dryFire(let w, let p): emit(w.isRanged ? Names.dry[w]! : "cloth", at: p, occlusion: o)
    case .equipped(let w, let p, let who):
      cancel(owner: who)
      if (1...8).contains(w.rawValue) { emit(Names.equip[w]!, at: p, occlusion: o, owner: who) } else { emit("cloth", at: p, db: 5, occlusion: o, owner: who) }

    case .melee(let w, let hit, let p):
      let stick = w == .hockeyStick
      emit(stick ? "hockeyStick.swing" : "fists.swing", at: p, db: hit ? -4 : 0, occlusion: o)
      if hit { emit(stick ? "hockeyStick.hit" : "fists.hit", at: p, occlusion: o) }
    case .thrown(_, let p): emit("throw", at: p, occlusion: o)

    case .useStarted(let k, let seconds, let p, let who):
      cancel(owner: who)
      if k.isHealing, let s = Names.use[k] {
        // One bite or sip after another until it is finished.
        let length = duration(of: s)
        var t: Float = 0
        repeat { emit(s, at: p, occlusion: o, delay: t, owner: who); t += length * 0.92 } while t < seconds - length * 0.5
      } else if k.isArmor, let s = Names.armor[k] { emit(s, at: p, occlusion: o, owner: who) }
    case .useCancelled(let who): cancel(owner: who)
    case .used(_, _, let own): if own { emit("heal.done") }
    case .armorBroken(let p, let own): emit("armor.break", at: own ? nil : p, occlusion: o)

    case .leftAirship(let p, let own): emit("airship.leave", at: own ? nil : p, occlusion: 0)
    case .gliderOpened(let p, let own): emit("glider.open", at: own ? nil : p, occlusion: 0)
    case .gliderClosed(let p, let own): emit("glider.close", at: own ? nil : p, occlusion: 0)
    case .noise(let k, let p): if k == .squeakyToy { emit("squeakyToy.squeak", at: p, occlusion: o) }
    case .emote(let e, let p): if e == 3 { emit("emote.howl", at: p, occlusion: o) } else { emit("cloth", at: p, db: 8, occlusion: o) }

    case .stormWarning: emit("storm.warning")
    case .stormClosing: emit("storm.closing")
    case .countdown(let n): emit(n > 0 ? "countdown.tick" : "countdown.go")
    case .supplyIncoming(let p): emit("crate.incoming", at: p, occlusion: 0)
    case .supplyLanded(let p): emit("crate.land", at: p, occlusion: o)

    case .glassBroken(let size, let door, let p):
      // Larger panes give a deeper, longer sound.
      if door { emit("glass.break.door", at: p, pitch: 1.05 - 0.05 * min(size, 2.5), occlusion: o) }
      else if size < 1.15 { emit("glass.break.small", at: p, db: min(0, 6 * (size - 0.9)), pitch: 1.12 - 0.12 * size, occlusion: o) }
      else { emit("glass.break.large", at: p, db: min(3, 2 * (size - 1.6)), pitch: max(0.8, 1.16 - 0.1 * size), occlusion: o) }
    case .trainHorn(let line, let p, let own): warn(line, at: p, own: own, occlusion: o)
    case .elevator(let e, let p):
      switch e {
      case .called: emit("elevator.button", at: p, occlusion: o)
      case .departed: emit("elevator.start", at: p, occlusion: o)
      case .arrived:
        emit("elevator.stop", at: p, occlusion: o)
        emit("elevator.ding", at: p, occlusion: o, delay: 0.12)
      case .opening: emit("elevator.open", at: p, occlusion: o)
      case .closing: emit("elevator.close", at: p, occlusion: o)
      }
    }
  }

  /// Length of the first variation in seconds.
  public func duration(of sound: Sound) -> Float { bank.find(sound.name).map { Float(bank.entries[$0].takes[0].frames) / 48000 } ?? 1 }
}
