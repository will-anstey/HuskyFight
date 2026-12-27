import HFCore
import HFWorld
import simd

/// Ways to play. Skill is something else: every one of them comes in all grades.
public enum BotTemper: Int, CaseIterable, Sendable {
  /// A bit of everything.
  case allRounder
  /// Finds a room and waits there.
  case camper
  /// Lands where many land and runs towards every shot.
  case rusher
  /// Wants the best of everything before the first fight.
  case looter
  /// Keeps away and shoots from afar.
  case sniper
  /// Always on the move.
  case wanderer
}

/// Plays one player like a person would: it gives the same PlayerInput, and knows only what it saw, heard and remembers.
///
///     let pilot = BotBrain(seed: 7, skill: 0.6)
///     let input = pilot.input(for: id, state: match.state, events: match.recentEvents, world: match.world, nav: match.nav)
///
/// Call it exactly once per tick. One brain is for one player and one match.
public final class BotBrain {
  /// What somebody knows about another player.
  struct Contact {
    /// Where they were seen or heard last, and how fast they moved.
    var position = SIMD3<Float>(), velocity = SIMD3<Float>()
    /// Tick when they were seen last, and when that began. 0 is never.
    var seen: UInt32 = 0, since: UInt32 = 0
    /// Grows to 1 while they are in view, and then they are noticed.
    var notice: Float = 0
    var checked: UInt32 = 0
    var misses: UInt8 = 0
    var visible = false
    var heard: UInt32 = 0
    /// How far off a place that was only heard may be, in metres.
    var error: Float = 0
    var hurtMe: UInt32 = 0
    /// Until when it is no use to look for a way there.
    var barred: UInt32 = 0
    var last: UInt32 { max(seen, heard) }
  }

  enum Goal: Equatable {
    case none
    /// A place where things may lie, by its number on the map.
    case spot(Int)
    case item(UInt32)
    case container(UInt32)
    /// On the way to a safer or a better part of the campus.
    case travel
    /// To where somebody was seen or heard.
    case search(Int)
    case cover
    case hold
  }

  /// What it did, for tools.
  public struct Stats: Sendable {
    public var stuckTime: Float = 0, longestStuck: Float = 0
    public var stuckCount = 0, lostRoutes = 0
    public var goal = "", site = ""
  }

  public let skill: Float
  public let temper: BotTemper
  // Character, 0 to 1 each.
  let aggression, patience, greed, crowds: Float
  let hands: Hands

  var g: SeededRandom
  let phase: UInt32
  var contacts: [Contact] = []
  var cursor = 0

  // Plans
  var goal = Goal.none
  var goalSince: UInt32 = 0, goalUntil: UInt32 = 0
  var goalPlace = SIMD3<Float>()
  var legs = BotLegs()
  /// Loot spots that were looked at, one bit each.
  var visited: [UInt64] = []
  var refused: [(id: UInt32, until: UInt32)] = []
  var nextLoot: UInt32 = 0
  var landing: (site: Int, place: SIMD3<Float>, leave: Float)?
  var landed: UInt32 = 0
  var flightTrouble: UInt32 = 0, detour: Float = 0

  // Fights
  /// What to do about somebody in sight: nothing, shoot at them while doing something else, or fight.
  enum Stance { case ignore, shoot, fight }
  var stance = Stance.ignore
  var target = -1
  var slot: UInt8 = 0
  var healing = false
  var throwing: UInt32 = 0, throwAt = SIMD3<Float>()
  var strafe: Float = 1, strafeUntil: UInt32 = 0, crouchUntil: UInt32 = 0
  var burst = 0, pauseUntil: UInt32 = 0, lastLoaded = 0
  var lastDanger: UInt32 = 0
  /// Metres of ground in the direction of the footwork.
  var footing: Float?
  /// Until when the feet stay where they are for want of room, and when they last had to turn round.
  var rooted: UInt32 = 0, turned: UInt32 = 0
  /// Where this exchange of fire began and when, when it was last going on, and until when to close in.
  var stand = SIMD3<Float>(), standSince: UInt32 = 0, fought: UInt32 = 0, pushUntil: UInt32 = 0
  var lastHealth: Float = 100

  // Eyes and hands
  var spin = SIMD2<Float>(0, 0), wobble = SIMD2<Float>(0, 0)
  var surprise: Float = 0
  /// What the hand pulls against the recoil.
  var steady = SIMD2<Float>(0, 0)
  /// How fast the target seems to move across the view, in radians per second. The hand moves along with it.
  var pursuit = SIMD2<Float>(0, 0)
  var glance: SIMD3<Float>?, glanceUntil: UInt32 = 0
  var scanYaw: Float = 0, scanUntil: UInt32 = 0
  var held: Buttons = []
  var pressAt: UInt32 = 0
  /// The way off the rails.
  private var railsWay = SIMD2<Float>(0, 0), railsUntil: UInt32 = 0, railsJump = false

  private var own: BotScene?
  /// Runs errands all over the campus and ignores everything else, to test the ways.
  public var walksOnly = false { didSet { legs.records = walksOnly } }
  /// Where it did not get on while running errands, and where it wanted to go next.
  public var troubles: [(at: SIMD3<Float>, to: NavStep)] { legs.record }

  /// What eyes and hands can do. It follows from the skill, but tests can also have somebody play who is as good as a certain kind of person.
  public struct Hands: Sendable {
    /// Error of the hand in radians once it has settled.
    public var tremor: Float
    /// How fast somebody nearby is noticed, per second, and how many seconds a surprise lasts.
    public var alertness: Float, startle: Float
    /// How far the first shots at somebody go astray, 0 for no farther than the others.
    public var haste: Float
    /// Up to which distance somebody is shot at who minds his own business, in metres.
    public var interest: Float

    public init(tremor: Float, alertness: Float, startle: Float, haste: Float, interest: Float) {
      (self.tremor, self.alertness, self.startle, self.haste, self.interest) = (tremor, alertness, startle, haste, interest)
    }

    /// Beginners are a lot worse than the average, masters only a little better: somebody new to the game has to have a chance on the lowest level.
    public init(skill: Float) {
      let lack = 1 - skill, green = max(0.4 - skill, 0)
      tremor = 0.0135 * pow(7.5, lack) * (1 + 1.2 * green)
      alertness = 5.5 * pow(0.3, lack) * (1 - 1.2 * green)
      startle = 0.3 * pow(3.5, lack) * (1 + green)
      haste = max(0.65 - skill, 0) * 5
      interest = 15 + 115 * skill
    }

    /// A person instead of a bot: 0.3 for somebody new, who hits with every fourth round at 18 m, 0.5 for the average and 0.85 for somebody very good.
    public static func person(_ grade: Float) -> Hands {
      let lack = 1 - grade
      return Hands(tremor: 0.0135 * pow(6, lack), alertness: 5.5 * pow(0.3, lack), startle: 0.3 * pow(3.5, lack), haste: 0, interest: 130)
    }
  }

  /// skill 0 is a beginner and 1 a master. Without a temper it gets one by chance.
  public init(seed: UInt64, skill: Float = 0.5, temper: BotTemper? = nil, hands: Hands? = nil) {
    g = SeededRandom(seed: seed)
    self.skill = saturate(skill)
    self.hands = hands ?? Hands(skill: saturate(skill))
    let t = temper ?? BotTemper(rawValue: g.weighted([30, 13, 17, 15, 11, 14]))!
    self.temper = t
    let v = SIMD4(g.float(-0.12, 0.12), g.float(-0.12, 0.12), g.float(-0.12, 0.12), g.float(-0.15, 0.15))
    let base: SIMD4<Float> = switch t {
    // aggression, patience, greed, liking for crowds
    case .allRounder: SIMD4(0.5, 0.45, 0.55, 0.5)
    case .camper: SIMD4(0.3, 0.9, 0.5, 0.25)
    case .rusher: SIMD4(0.9, 0.1, 0.35, 0.9)
    case .looter: SIMD4(0.35, 0.4, 0.9, 0.55)
    case .sniper: SIMD4(0.45, 0.75, 0.6, 0.3)
    case .wanderer: SIMD4(0.5, 0.15, 0.5, 0.15)
    }
    let c = simd_clamp(base + v, SIMD4(repeating: 0), SIMD4(repeating: 1))
    (aggression, patience, greed, crowds) = (c.x, c.y, c.z, c.w)
    phase = UInt32(g.int(60))
    strafe = g.chance(0.5) ? 1 : -1
  }

  public var stats: Stats {
    Stats(stuckTime: legs.stuckTime, longestStuck: legs.longestStuck, stuckCount: legs.stuckCount, lostRoutes: lostRoutes, goal: "\(goal)", site: site)
  }
  public var waitsForRoute: Bool { legs.isWaiting && !legs.hasRoute }
  /// Where it wanted to land and where it came down.
  public var aimedAt: SIMD3<Float> { landing?.place ?? .zero }
  public private(set) var touchdown = SIMD3<Float>()
  /// One line about what it is up to, for tools.
  public var thought: String { "\(goal), \(legs.thought)\(target >= 0 ? ", against \(target)\(contacts[target].visible ? " in sight" : "")" : "")\(healing ? ", healing" : "")" }
  var lostRoutes = 0, site = ""

  /// The input for one tick. `events` is what the last tick returned.
  public func input(for id: PlayerID, state: MatchState, events: [GameEvent], world: CampusWorld, nav: NavWorld?) -> PlayerInput {
    guard let i = state.players.firstIndex(where: { $0.id == id }) else { return PlayerInput() }
    if own == nil || own!.world !== world || own!.nav !== nav { own = BotScene(world: world, nav: nav) }
    own!.update(state, events)
    own!.planner?.advance(steps: 4000)
    return act(i, state, own!)
  }

  // MARK: One tick

  func act(_ i: Int, _ state: MatchState, _ s: BotScene) -> PlayerInput {
    var out = PlayerInput()
    let me = s.bodies[i]
    out.yaw = state.players[i].yaw
    out.pitch = state.players[i].pitch
    out.slot = slot
    guard me.alive else { return out }
    if contacts.count != s.bodies.count { contacts = Array(repeating: Contact(), count: s.bodies.count) }

    switch me.mode {
    case .aboard, .skydiving, .gliding: fly(i, me, state, s, &out)
    case .grounded, .airborne:
      if state.phase == .playing || state.phase == .airship {
        if landed == 0 { landed = s.tick; touchdown = me.position }
        watch(i, me, state, s)
        listen(i, me, s)
        if (s.tick &+ phase) % (s.tick &- lastDanger < 180 ? 6 : 12) == 0 { think(i, me, state, s) }
        play(i, me, state, s, &out)
      } else if state.phase == .finished { celebrate(state.players[i], s, &out) } else { idle(me, s, &out) }
    case .eliminated: break
    }
    held = out.buttons
    return out
  }

  /// Before the start: stands about and looks around.
  private func idle(_ me: BotBody, _ s: BotScene, _ out: inout PlayerInput) {
    if s.tick > scanUntil { scanUntil = s.tick + 60 + UInt32(g.int(200)); scanYaw = out.yaw + g.float(-1.2, 1.2) }
    turn(to: SIMD2(scanYaw, 0), stiffness: 3, &out)
  }

  private func celebrate(_ p: PlayerState, _ s: BotScene, _ out: inout PlayerInput) {
    if s.tick > scanUntil {
      scanUntil = s.tick + 150 + UInt32(g.int(120))
      slot = UInt8(g.int(3))
      if p.action == .ready { out.buttons.insert(.emote) }
      out.slot = slot
    } else { out.slot = p.activeSlot }
  }

  // MARK: Plans

  private func think(_ i: Int, _ me: BotBody, _ state: MatchState, _ s: BotScene) {
    let p = state.players[i]
    if p.health < lastHealth - 0.5, p.lastAttackAge < 0.5 { lastDanger = s.tick }
    lastHealth = p.health
    if walksOnly { errand(me, s); return }
    chooseTarget(i, me, p, s)
    markVisited(me, s)
    if target >= 0 { chooseWeapon(p, distance: simd_distance(contacts[target].position, me.position)) } else { chooseWeapon(p, distance: 18) }
    stance = target >= 0 && contacts[target].visible && hasGun(p) ? .shoot : .ignore
    plan(i, me, p, state, s)
  }

  private func errand(_ me: BotBody, _ s: BotScene) {
    if legs.failed { lostRoutes += 1; legs.stop(); goal = .none }
    if goal == .travel, !legs.arrived, s.tick < goalUntil { return }
    guard let map = s.map, !map.spots.isEmpty else { return }
    for _ in 0..<20 {
      let q = map.spots[g.int(map.spots.count)]
      guard q.valid, simd_distance(q.stand, me.position) < 260 else { continue }
      setGoal(.travel, q.stand, seconds: 150, s)
      return
    }
  }

  func setGoal(_ k: Goal, _ place: SIMD3<Float>, seconds: Float, _ s: BotScene) {
    if k != goal { goalSince = s.tick }
    goal = k
    goalPlace = place
    goalUntil = s.tick + UInt32(seconds * 60)
  }

  func options(_ state: MatchState) -> NavOptions {
    var o = NavOptions()
    let k = state.storm
    if state.phase == .playing {
      // While it closes, the next circle is what counts.
      let soon = k.closing || k.timer < 25
      o.safeCenter = soon ? k.nextCenter : k.center
      o.safeRadius = max(soon ? max(k.nextRadius, k.radius * 0.5) : k.radius, 8)
      o.stormCost = 1.5 + min(k.damagePerSecond, 4) * 0.6
    }
    return o
  }

  private func plan(_ i: Int, _ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene) {
    if legs.failed {
      lostRoutes += 1
      switch goal {
      case .item(let id), .container(let id): refuse(id, s)
      case .spot(let k): visit(k)
      case .search(let k): if k >= 0 { contacts[k].barred = s.tick + 1200 }
      default: break
      }
      goal = .none
      legs.stop()
    }

    // The storm comes first.
    if let urgent = stormPlan(me, p, state, s) {
      let away = simd_distance(SIMD2(goalPlace.x, goalPlace.z), state.storm.nextCenter) > max(state.storm.nextRadius, 6)
      if goal != .travel || away || s.tick > goalUntil || legs.arrived, let q = safePlace(me, state, s) { setGoal(.travel, q, seconds: 40, s) }
      if urgent { healing = false; if goal == .travel { return } }
    }

    // Wounds, when it is quiet enough.
    let quiet = s.tick &- lastDanger > 150 && (target < 0 || s.tick &- contacts[target].seen > 150)
    if !healing, quiet || goal == .cover && legs.arrived, let k = remedy(p, urgent: p.health < 55) { healing = true; slot = k }
    if healing, remedy(p, urgent: false) == nil { healing = false }

    // Somebody to deal with.
    if target >= 0, engage(i, me, p, state, s) { return }

    if goal == .travel, !legs.arrived, s.tick < goalUntil { return }
    if loot(me, p, state, s) { return }
    roam(me, p, state, s)
  }

  /// Nothing left to do here.
  private func roam(_ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene) {
    if goal == .hold, s.tick < goalUntil, !s.onTrack(me.position) { return }
    if goal == .travel || goal == .search(target), s.tick < goalUntil, !legs.arrived, !legs.failed { return }
    let small = state.storm.nextRadius < 45
    // Shots nearby attract some and are no reason to stay for others.
    if g.chance(0.25 + aggression * 0.5), let k = loudest(me, s, within: 60 + 120 * aggression) {
      setGoal(.search(k), contacts[k].position, seconds: 25, s)
      return
    }
    if !small, !s.onTrack(me.position), g.chance(patience * 0.8) { setGoal(.hold, me.position, seconds: 6 + 30 * patience * g.float(), s); return }
    if small, g.chance(0.35) { setGoal(.hold, me.position, seconds: 2 + 3 * g.float(), s); return }
    guard let nav = s.nav else { return }
    // Somewhere else inside the circle to come.
    let c = state.storm.nextCenter, r = max(state.storm.nextRadius, 5)
    var best: SIMD3<Float>?, highest = -Float.infinity
    for _ in 0..<4 {
      let far = small ? r : min(r, 110), around = small ? SIMD3(c.x, me.position.y, c.y) : me.position
      let near = SIMD3(around.x + g.float(-far, far), me.position.y, around.z + g.float(-far, far))
      guard let q = nav.randomPoint(near: near, radius: 12, using: &g) else { continue }
      let inside = r - simd_distance(SIMD2(q.x, q.z), c), d = simd_distance(q, me.position)
      let score = min(inside, 0) * 2 - abs(d - (small ? r * 0.7 : 55)) * 0.3 + g.float(0, 14)
      if score > highest { highest = score; best = q }
    }
    if let q = best { setGoal(.travel, q, seconds: 35, s) } else { setGoal(.hold, me.position, seconds: 2, s) }
  }

  // MARK: The storm

  /// nil: no need to think of it. false: time to go. true: run.
  private func stormPlan(_ me: BotBody, _ p: PlayerState, _ state: MatchState, _ s: BotScene) -> Bool? {
    guard state.phase == .playing else { return nil }
    let k = state.storm, q = SIMD2(me.position.x, me.position.z)
    if p.inStorm || simd_distance(q, k.center) > k.radius - 2 { return true }
    let out = simd_distance(q, k.nextCenter) - max(k.nextRadius - 4, k.nextRadius * 0.7)
    guard out > 0 else { return nil }
    // Seconds that the way takes, with stairs and corners, against those until the wall is here.
    let way = out * 1.45 / PlayerMotor.runSpeed + abs(me.position.y - 1) * 0.8 + 6
    let left: Float
    if k.closing {
      let from = k.radius - simd_distance(q, k.center), speed = max((k.fromRadius - k.nextRadius) / max(k.duration, 1), 0.05)
      left = min(k.timer, from / speed)
    } else {
      let from = max(k.radius - simd_distance(q, k.center), 0), length: Float = 80, speed = max((k.radius - k.nextRadius) / length, 0.05)
      left = k.timer + from / speed
    }
    let margin = 12 + 40 * (1 - greed * 0.7) * (0.6 + 0.4 * patience)
    if left < way { return true }
    return left < way + margin ? false : nil
  }

  private func safePlace(_ me: BotBody, _ state: MatchState, _ s: BotScene) -> SIMD3<Float>? {
    let c = state.storm.nextCenter, r = state.storm.nextRadius
    guard let nav = s.nav else { return SIMD3(c.x, me.position.y, c.y) }
    var best: SIMD3<Float>?, lowest = Float.infinity
    let v = SIMD2(me.position.x, me.position.z) - c, d = max(simd_length(v), 0.1)
    for n in 0..<6 {
      // On this side of the circle, some way in.
      let a = atan2(v.x, v.y) + g.float(-0.9, 0.9), rr = min(d, r) * g.float(0.15, 0.8)
      let at = SIMD3(c.x + sin(a) * rr, me.position.y, c.y + cos(a) * rr)
      guard let q = nav.randomPoint(near: SIMD3(at.x, groundLevel(at, s), at.z), radius: 8 + Float(n) * 4, using: &g) else { continue }
      let cost = simd_distance(q, me.position) + g.float(0, 40) + (patience > 0.6 && nav.place(at: q)?.indoor == false ? 30 : 0)
      if cost < lowest { lowest = cost; best = q }
    }
    return best
  }

  private func groundLevel(_ p: SIMD3<Float>, _ s: BotScene) -> Float {
    // Under a roof the ground floor is meant, not the roof.
    let c = s.world.collision
    guard let top = c.skyGround(x: p.x, z: p.z)?.position.y else { return p.y }
    return c.raycast(from: SIMD3(p.x, 1.6, p.z), direction: SIMD3(0, -1, 0), maxDistance: 8)?.position.y ?? top
  }

  // MARK: What the body does

  private func play(_ i: Int, _ me: BotBody, _ state: MatchState, _ s: BotScene, _ out: inout PlayerInput) {
    let p = state.players[i]
    // Falling far: the glider opens once more.
    if me.mode == .airborne, me.velocity.y < (legs.glides ? -0.1 : -4), s.world.collision.raycast(from: me.position + SIMD3(0, 0.1, 0), direction: SIMD3(0, -1, 0), maxDistance: PlayerMotor.gliderHeight + 0.15) == nil {
      landing = nil
      press(.jump, &out)
    }
    var step = BotStep(), look: SIMD3<Float>?, fighting = false, handy = false
    if surprise > 0 { surprise = max(0, surprise - tickDuration / hands.startle) }

    // Where to
    let fights = target >= 0 && contacts[target].visible && stance == .fight
    if fights || goal == .cover && legs.arrived { legs.pause() }
    if fights, goal != .cover || legs.arrived {
      step = duel(me, p, s)
    } else {
      move(i, me, state, s)
      step = legs.follow(me, state, s, slot: i, options: options(state))
    }
    if s.hasTrains { leaveRails(me, s, &step) }

    // Eyes and trigger
    if throwing > s.tick { look = lob(i, me, p, state, s, &out) } else if target >= 0, stance != .ignore, let a = aim(i, me, p, s, &out) { look = a; fighting = true }
    if step.look != nil, !fighting || step.interact || legs.still > 0.3 {
      look = step.look
      handy = true
      if fighting { out.buttons.remove(.fire); out.buttons.remove(.aim) }
      fighting = false
    }
    if look == nil { look = use(i, me, p, state, s, &out); handy = look != nil }
    if look == nil, glanceUntil > s.tick { look = glance; if goal != .travel { step.sprint = false } }
    if let look {
      // What the hand is to reach is looked at with the eyes, everything else along the line from the camera.
      turn(to: angles(look - (handy ? me.eye : pivot(me, p))) - (fighting ? steady : .zero), stiffness: fighting ? lerp(9, 17, skill) : 9, &out, wobbling: fighting, drift: fighting ? pursuit : .zero)
    } else if let a = legs.ahead(me.position, 4), simd_length(step.direction) > 0.1 {
      let v = a + SIMD3(0, 1.45, 0) - me.eye
      var t = angles(v)
      t.y = min(max(t.y * 0.7, -0.5), 0.5)
      turn(to: t, stiffness: 6.5, &out)
    } else { scan(me, s, &out) }

    // Legs
    let r = right(yaw: out.yaw), f = forward(yaw: out.yaw), d = step.direction
    out.move = SIMD2(d.x * r.x + d.y * r.z, d.x * f.x + d.y * f.z)
    if step.sprint, !fighting, !healing, out.move.y > 0.6, throwing <= s.tick { out.buttons.insert(.sprint) }
    if step.crouch || crouchUntil > s.tick { out.buttons.insert(.crouch) }
    if step.jump, !held.contains(.jump) { out.buttons.insert(.jump) }
    if step.interact { press(.interact, &out) }

    // Hands
    if healing, !fighting { heal(p, s, &out) } else if !fighting, throwing <= s.tick { reload(p, s, &out) }
    out.slot = slot
  }

  /// Gets off the tracks when a train comes, or when there is no reason to be there.
  private func leaveRails(_ me: BotBody, _ s: BotScene, _ step: inout BotStep) {
    if s.tick >= railsUntil {
      guard (s.tick &+ phase) % 4 == 0, let t = s.world.trains.nextTrain(at: me.position, time: s.now, margin: 0.5) else { return }
      let moves = simd_length(step.direction) > 0.5
      guard t.arrives < (moves ? 3 : 25) else { return }
      // The nearest edge, rather straight on than back.
      var best: Float = .infinity
      railsJump = false
      for n in 0..<12 {
        let a = Float(n) * (.pi / 6), d = SIMD2(sin(a), cos(a))
        for r in 1...6 {
          let q = me.position + SIMD3(d.x, 0, d.y) * (Float(r) * 0.8)
          guard !s.onTrack(q) else { continue }
          let free = s.room(me.position, d, Float(r) * 0.8 + 0.3) >= Float(r) * 0.8
          let cost = Float(r) * 0.8 - (moves ? simd_dot(d, step.direction) * 1.2 : 0) + (free ? 0 : 6)
          if cost < best { best = cost; railsWay = d; railsJump = !free }
          break
        }
      }
      guard best < .infinity else { return }
      railsUntil = s.tick + 12
    }
    step.direction = railsWay
    step.sprint = true
    step.jump = step.jump || railsJump && s.tick % 20 < 2
    step.crouch = false
  }

  /// Buttons that count when they go down.
  func press(_ b: Buttons, _ out: inout PlayerInput) { if !held.contains(b) { out.buttons.insert(b) } }

  /// Sends the legs to what is planned.
  private func move(_ i: Int, _ me: BotBody, _ state: MatchState, _ s: BotScene) {
    switch goal {
    case .none, .hold: if legs.isGoing { legs.stop() }
    default:
      legs.hurries = goal == .cover || goal == .travel && state.players[i].inStorm
      let near = switch goal { case .travel, .search, .cover: true; default: false }
      legs.go(to: goalPlace, from: me.position, s, slot: i, options: options(state), partial: near && !walksOnly)
    }
  }

  // MARK: Eyes

  func pivot(_ me: BotBody, _ p: PlayerState) -> SIMD3<Float> { me.eye + SIMD3(0, 0.12, 0) + right(yaw: me.yaw) * (p.motor.shoulder * 0.52) }
  @inline(__always) func angles(_ v: SIMD3<Float>) -> SIMD2<Float> { let a = yawPitch(of: v); return SIMD2(a.yaw, a.pitch) }

  /// Turns the head like something with weight: it takes a moment to get going, and overshoots a little.
  func turn(to t: SIMD2<Float>, stiffness w: Float, _ out: inout PlayerInput, wobbling: Bool = false, drift: SIMD2<Float> = .zero) {
    let dt = tickDuration
    var goal = t
    if wobbling { goal += wobble }
    let e = SIMD2(wrapAngle(goal.x - out.yaw), goal.y - out.pitch), damping = lerp(0.72, 0.95, skill)
    var a = e * (w * w) - (spin - drift) * (2 * damping * w)
    let most = lerp(70, 190, skill), l = simd_length(a)
    if l > most { a *= most / l }
    spin += a * dt
    let fastest = lerp(5, 11, skill), v = simd_length(spin)
    if v > fastest { spin *= fastest / v }
    out.yaw = wrapAngle(out.yaw + spin.x * dt)
    out.pitch = min(max(out.pitch + spin.y * dt, -1.5), 1.5)
  }

  /// Looks around while there is nothing to look at.
  private func scan(_ me: BotBody, _ s: BotScene, _ out: inout PlayerInput) {
    if s.tick > scanUntil {
      scanUntil = s.tick + 50 + UInt32(g.int(110))
      // Rather into the open than at a wall.
      var best = out.yaw, far: Float = -1
      for _ in 0..<3 {
        let y = out.yaw + g.float(-2.4, 2.4), f = forward(yaw: y)
        let d = s.world.collision.raycast(from: me.eye, direction: f, maxDistance: 25)?.distance ?? 25
        if d * g.float(0.6, 1) > far { far = d; best = y }
      }
      scanYaw = best
    }
    turn(to: SIMD2(scanYaw, 0), stiffness: 4, &out)
  }
}
