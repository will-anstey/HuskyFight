import HFCore
import HFWorld
import simd

/// What the body should do on this tick to get where it wants to go.
struct BotStep {
  /// On the plan, x east and y south, length 0 to 1.
  var direction = SIMD2<Float>(0, 0)
  var sprint = true
  var jump = false, crouch = false, interact = false
  /// Something that has to be looked at to get on, such as a door.
  var look: SIMD3<Float>?
}

/// Follows routes: corners, doors, ledges. Notices when it does not get on and tries something else.
struct BotLegs {
  private(set) var steps: [NavStep] = []
  private(set) var next = 0
  /// Where it goes. That is another place than was asked for when the way ends before.
  private(set) var goal = SIMD3<Float>()
  private var wanted = SIMD3<Float>(), partial = true
  /// Where the present leg of the route began.
  private var base = SIMD3<Float>()
  private var refuge = SIMD3<Float>(), escapeUntil: UInt32 = 0
  /// Directions that did not work, one bit each, and where that was.
  private var useless: UInt32 = 0, uselessAt = SIMD3<Float>(), tried = 0
  private var swerve = SIMD2<Float>(0, 0), swerveSide: Float = 1, swerveUntil: UInt32 = 0, slowed = 0
  private(set) var isGoing = false
  /// Asked for a route and has no answer yet.
  private(set) var isWaiting = false
  /// There is no way, or none that works. Cleared by the next `go`.
  private(set) var failed = false
  /// Seconds without getting on, how often that led to a new attempt, and all of both so far.
  private(set) var still: Float = 0
  private var tries = 0
  private(set) var stuckTime: Float = 0, stuckCount = 0, longestStuck: Float = 0
  private var stuckSince: Float = 0
  /// Runs to and fro at one place: since when, where that is, and how often it was sent another way because of it.
  private var dance: Float = 0, dances = 0, anchor = SIMD3<Float>()

  private var best = Float.infinity
  private var asked: UInt32 = 0
  /// Has to get away quickly, so its routes come first.
  var hurries = false
  /// Since when it is where it wanted to be, 0 while it is not.
  private(set) var there: UInt32 = 0
  private var hidden = 0
  private var doorTime: Float = 0
  /// How often a door did not open for somebody standing here.
  private var shutOut = 0, shutAt = SIMD3<Float>()
  private var pressed: UInt32 = 0, jumped: UInt32 = 0
  private var reach = -1, reachUntil: UInt32 = 0
  private var sidestep = SIMD2<Float>(0, 0), sidestepUntil: UInt32 = 0
  private var blocks: [(area: NavOptions.Area, until: UInt32, times: Int)] = []
  private var trouble = SIMD3<Float>()
  /// Where it did not get on and what came next, when somebody wants to know.
  var records = false
  private(set) var record: [(at: SIMD3<Float>, to: NavStep)] = []
  /// Waits in front of the rails until the train is gone.
  private(set) var waitsForTrain = false
  private var waited = 0, crossing = SIMD3<Float>()
  /// An open door whose leaf bars the way, and where to stand while it falls shut.
  private var leaf = -1, leafUntil: UInt32 = 0, aside = SIMD3<Float>()
  /// A door that opens this way, and where to wait for it.
  private var swinging = -1, swingingUntil: UInt32 = 0, room = SIMD3<Float>()

  var hasRoute: Bool { next < steps.count }
  /// About to leave a roof over its edge, or just doing it.
  var glides: Bool { hasRoute && steps[next].move == .glide }
  var thought: String {
    guard hasRoute else { return failed ? "no way" : isWaiting ? "waiting for a route" : isGoing ? "there" : "stands" }
    let t = steps[next]
    return "\(next + 1)/\(steps.count) \(t.move)\(t.door >= 0 ? " \(t.door)" : "") to \((t.position * 100).rounded(.toNearestOrAwayFromZero) / 100)\(tries > 0 ? ", try \(tries)" : "")"
  }
  /// The way leads to the end of its steps, and there it ends.
  var arrived: Bool { isGoing && !isWaiting && next >= steps.count }

  mutating func stop() { isGoing = false; isWaiting = false; steps.removeAll(keepingCapacity: true); next = 0; still = 0 }

  /// Stands still for something more important. The route stays.
  mutating func pause() { still = 0; best = .infinity }

  /// Sets out for a place. Does nothing when already on the way there, or there. With `partial` it goes as near as possible.
  mutating func go(to p: SIMD3<Float>, from: SIMD3<Float>, _ s: BotScene, slot: Int, options: NavOptions = NavOptions(), partial: Bool = true, again: Bool = false) {
    if isGoing, !again, simd_distance_squared(p, wanted) < 0.5 {
      if isWaiting || hasRoute || failed { return }
      // Unless something carried it away again.
      if s.tick &- asked < 40 || simd_distance_squared(SIMD2(from.x, from.z), SIMD2(goal.x, goal.z)) < 2 { return }
    }
    if !isGoing || simd_distance_squared(p, wanted) > 9 { steps.removeAll(keepingCapacity: true); next = 0 }
    (wanted, goal, self.partial) = (p, p, partial)
    isGoing = true
    failed = false
    best = .infinity
    // A new way from the same place does not mean that it gets on.
    if !again { still = 0; dance = 0; dances = 0 }
    guard let planner = s.planner else { steps = [NavStep(p)]; next = 0; return }
    var o = options
    for b in blocks where b.until > s.tick { o.avoid.append(b.area) }
    planner.request(slot, from: from, to: p, options: o, urgent: hurries)
    isWaiting = true
    asked = s.tick
  }

  /// A place some metres ahead on the way, to look at.
  func ahead(_ p: SIMD3<Float>, _ d: Float) -> SIMD3<Float>? {
    var from = p, left = d
    for i in next..<max(steps.count, next) {
      let q = steps[i].position, l = simd_distance(from, q)
      if l >= left { return from + (q - from) * (left / l) }
      left -= l
      from = q
    }
    return hasRoute ? from : nil
  }

  mutating func follow(_ me: BotBody, _ state: MatchState, _ s: BotScene, slot: Int, options: NavOptions) -> BotStep {
    var out = BotStep()
    if isWaiting, let answer = s.planner?.take(slot) {
      isWaiting = false
      if let r = answer, r.complete || partial && r.length > 3 {
        steps = r.steps
        next = 0
        base = me.position
        best = .infinity
        if !r.complete { goal = steps.last?.position ?? goal }
      } else { steps.removeAll(keepingCapacity: true); next = 0; failed = true; noWay(me, s) }
    }
    if s.tick < escapeUntil { return escape(me, s) }
    if !isGoing || hasRoute || isWaiting { there = 0 } else if there == 0 { there = s.tick }
    guard isGoing, hasRoute else { return out }

    // Corners that are done.
    let p = me.position, turn = s.tick &+ UInt32(slot)
    while next < steps.count {
      let t = steps[next], v = SIMD2(t.position.x - p.x, t.position.z - p.z), d = simd_length(v), dy = abs(t.position.y - p.y)
      if t.move == .walk || t.move == .door {
        let last = next == steps.count - 1
        if d < (last ? 0.3 : 0.16), dy < 0.6 { advance(p); continue }
        if t.move == .door, !last, d < 1.6, isThrough(t, p, s) { advance(p); continue }
        // Around the corner as soon as what comes next is in a straight line.
        if !last, d < 1.3, dy < 0.6, t.move == .walk, steps[next + 1].move == .walk || steps[next + 1].move == .door {
          guard let nav = s.nav else { advance(p); continue }
          if turn % 3 == 0 || d < 0.35, nav.isStraight(from: p, to: steps[next + 1].position, slack: 0.2) { advance(p); continue }
        }
      } else if t.move == .glide {
        // Down, wherever that is. From here it is a new way.
        if me.mode == .grounded, p.y < base.y - 2.5, !isWaiting { go(to: wanted, from: p, s, slot: slot, options: options, partial: partial, again: true); steps.removeAll(keepingCapacity: true); next = 0; return out }
      } else if me.mode == .grounded, d < 0.9, dy < (t.move == .drop ? 0.7 : 0.3) { advance(p); continue }
      break
    }
    guard next < steps.count else { return out }

    let t = steps[next], v = SIMD2(t.position.x - p.x, t.position.z - p.z), d = max(simd_length(v), 1e-3)
    let walks = t.move == .walk || t.move == .door
    out.direction = v / d
    out.crouch = t.crouch
    out.sprint = d > 2.2 || next < steps.count - 1
    var waits = false

    // Pushed aside, or fell down somewhere else? Then the next corner may be hidden by now, and a new route is better than running against a wall.
    if me.mode == .grounded, !isWaiting, turn % 10 == 0, let nav = s.nav {
      let lost = t.move == .walk ? !nav.isStraight(from: p, to: t.position) && nav.nearest(p, reach: 0.6, connected: false) != nil : t.move == .drop ? p.y < t.position.y - 0.9 : t.move == .door ? d > 3 : t.move != .glide && p.y < min(base.y, t.position.y) - 1.2
      hidden = lost ? hidden + 1 : 0
      if hidden >= 2, s.tick &- asked > 30 { hidden = 0; go(to: wanted, from: p, s, slot: slot, options: options, partial: partial, again: true) }
    }

    if walks {
      // Along the line of the route, not just towards its end: that keeps clear of posts and door leaves.
      let leg = SIMD2(t.position.x - base.x, t.position.z - base.z), l = simd_length(leg)
      if l > 0.3 {
        let u = leg / l, along = simd_dot(SIMD2(p.x - base.x, p.z - base.z), u), aside = abs((p.x - base.x) * u.y - (p.z - base.z) * u.x)
        let to = SIMD2(base.x, base.z) + u * min(max(along, 0) + max(0.7, 1.6 - aside), l) - SIMD2(p.x, p.z), n = simd_length(to)
        if n > 0.05 { out.direction = to / n }
      }
      // Slower into a sharp turn.
      if next + 1 < steps.count, d < 1.7 {
        let q = steps[next + 1].position, w = SIMD2(q.x - t.position.x, q.z - t.position.z), n = simd_length(w)
        let sharp = n > 0.2 ? saturate(0.75 - simd_dot(v / d, w / n)) : 0
        if sharp > 0.15 { out.sprint = false }
        out.direction *= 1 - 0.45 * min(sharp, 1) * saturate((1.5 - d) / 0.9)
      }
    }

    switch t.move {
    case .walk: break
    case .door:
      waits = open(Int(t.door), me, state, s, &out)
    case .drop:
      // Just fast enough to come down at the right place.
      let h = max(p.y - t.position.y, 0.1), fall = me.velocity.y, time = max((fall + (fall * fall + 2 * 26 * h).squareRoot()) / 26, 0.12)
      let want = v / (me.mode == .airborne ? time : max(time, 0.3)), change = want - SIMD2(me.velocity.x, me.velocity.z)
      out.sprint = false
      out.direction = (me.mode == .airborne ? want + change : simd_length(want) < 1.4 ? v / d * 1.4 : want) / 5.2
      if simd_length(out.direction) > 1 { out.direction = simd_normalize(out.direction) }
    case .climb, .vault:
      out.sprint = false
      if t.move == .vault, p.y > base.y + 0.3, p.y > t.position.y + 0.3 {
        // On top of the wall, or in the air beyond it: just let go on the other side.
        let leg = SIMD2(t.position.x - base.x, t.position.z - base.z), u = leg / max(simd_length(leg), 0.01), left = simd_dot(v, u)
        out.direction = u * (me.mode == .airborne ? min(max((left * 2.5 - simd_dot(SIMD2(me.velocity.x, me.velocity.z), u)) / 2, -1), 1) : max(0.35, min(left, 0.6)))
      } else if me.mode == .grounded, d < 2, s.tick &- jumped > 24, t.position.y - p.y > 0.35 || t.move == .vault { out.jump = true; jumped = s.tick }
    case .glide:
      // Over the edge, and over the rim if there is one. From a low roof it is better not to jump higher than necessary.
      out.sprint = false
      if me.mode == .grounded, s.tick &- jumped > 30, p.y - t.position.y > 6.1 || still > 0.2 { out.jump = true; jumped = s.tick }
    }
    // The next one is a door: look for it in time, so that nobody runs into it.
    if t.move == .walk, next + 1 < steps.count, steps[next + 1].move == .door, d < 1.6 { waits = open(Int(steps[next + 1].door), me, state, s, &out) }

    // On a narrow landing the open leaf leaves no room to get past it: shut the door behind oneself.
    if t.move == .walk, leaf < 0, still > 0.3, s.tick >= leafUntil { findLeaf(v / d, d, me, state, s) }
    if leaf >= 0, shut(me, state, s, &out) {
      progress(d + abs(t.position.y - p.y) * 0.5, waits: true, me, state, s, slot: slot, options, &out)
      return out
    }

    // The hand goes to a door that is in the way in some other sense.
    if reach >= 0 {
      let q = s.world.doors[reach].position + SIMD3(0, 1.15, 0), to = q - me.eye
      out.look = q
      if s.tick &- pressed > 14, simd_dot(simd_normalize(to), HFCore.direction(yaw: me.yaw, pitch: me.pitch)) > 0.9 { out.interact = true; pressed = s.tick; reach = -1 }
      if s.tick > reachUntil { reach = -1 }
    }
    if walks {
      // Through the middle of a doorway, and past everything else that stands about.
      let k = t.move == .door ? next : next + 1
      if k < steps.count, steps[k].move == .door, let v = through(steps[k], me, state, s) { if !waits { out.direction = v; out.sprint = false } } else if !waits { out.direction = around(out.direction, d, me, state, s) }
    }

    if s.hasTrains, turn % 4 == 0 {
      waitsForTrain = trainComes(me, s)
      waited = waitsForTrain ? waited + 1 : 0
      // It stands at a stop, or one comes after the other: across somewhere else.
      if waited > 80 {
        waited = 0
        block(crossing, 32, s)
        go(to: wanted, from: p, s, slot: slot, options: options, partial: partial, again: true)
      }
    }
    if waitsForTrain { out.direction = .zero; out.jump = false; waits = true } else if s.tick < sidestepUntil { out.direction = sidestep; out.sprint = false }
    progress(d + abs(t.position.y - p.y) * 0.5, waits: waits, me, state, s, slot: slot, options, &out)
    return out
  }

  /// On the far side of a doorway already, so that there is no need to go back to the middle of it.
  private func isThrough(_ t: NavStep, _ p: SIMD3<Float>, _ s: BotScene) -> Bool {
    guard t.door >= 0, Int(t.door) < s.world.doors.count, next + 1 < steps.count else { return false }
    let d = s.world.doors[Int(t.door)], f = forward(yaw: d.yaw)
    func side(_ q: SIMD3<Float>) -> Float { (q.x - d.position.x) * f.x + (q.z - d.position.z) * f.z }
    let after = side(steps[next + 1].position), way = abs(after) > 0.2 ? after : -side(base)
    return side(p) * (way > 0 ? 1 : -1) > 0.24 && abs(p.y - d.position.y) < 1
  }

  /// Lines up with the middle of a doorway, and then goes straight through. nil while it is too far away to matter.
  private func through(_ t: NavStep, _ me: BotBody, _ state: MatchState, _ s: BotScene) -> SIMD2<Float>? {
    let k = Int(t.door)
    guard k >= 0, k < state.doors.count else { return nil }
    let d = s.world.doors[k], f = forward(yaw: d.yaw), facing = f.x * (t.position.x - d.position.x) + f.z * (t.position.z - d.position.z) >= 0
    let n = SIMD2(f.x, f.z) * (facing ? 1 : -1), v = SIMD2(me.position.x - d.position.x, me.position.z - d.position.z)
    let along = simd_dot(v, n), side = v.x * -n.y + v.y * n.x, off = abs(side)
    guard along > -1.3, along < 0.6, off < 1.6 else { return nil }
    // A leaf that stands open on this side has to be walked around first.
    let ajar = state.doors[k].angle
    if along < -0.2, off > 0.35, ajar != 0, (ajar > 0) == (simd_dot(n, SIMD2(f.x, f.z)) < 0) { return nil }
    let ahead: Float = off < 0.13 ? 4.4 : off < 0.25 ? 2 : along < -0.75 ? 1.2 : along < -0.45 ? 0 : -1.5
    let w = n * ahead - SIMD2(-n.y, n.x) * min(max(side * 9, -3.4), 3.4)
    return w / 5.2
  }

  /// Turns a direction so that it leads past open doors and whatever else is not on the map.
  private mutating func around(_ dir: SIMD2<Float>, _ d: Float, _ me: BotBody, _ state: MatchState, _ s: BotScene) -> SIMD2<Float> {
    guard let nav = s.nav, me.mode == .grounded else { return dir }
    slowed = me.velocity.x * dir.x + me.velocity.z * dir.y < 1.2 ? slowed + 1 : 0
    let size = simd_length(dir)
    if s.tick < swerveUntil { return swerve * size }
    guard (s.tick &+ UInt32(truncatingIfNeeded: slowed)) % 3 == 0, size > 0.1 else { return dir }
    var near = slowed > 8
    if !near { s.world.doorGrid.visit(near: me.position, radius: 2.1) { k in if state.doors[k].angle != 0, abs(s.world.doors[k].position.y - me.position.y) < 1 { near = true } } }
    guard near else { return dir }
    let p = me.position, reach = min(1.05, max(d, 0.35)), u = dir / size
    func isFree(_ v: SIMD2<Float>, _ reach: Float) -> Bool {
      guard let e = nav.walkTowards(p + SIMD3(v.x, 0, v.y) * reach, from: p), simd_distance(SIMD2(e.x, e.z), SIMD2(p.x, p.z)) > reach * 0.75 else { return false }
      for f in [Float(0.35), 0.7, 1] as InlineArray<3, Float> where s.world.collision.overlapsCapsule(feet: p + (e - p) * f, height: 1.75, radius: 0.3, ignoringBelow: 0.4) { return false }
      return true
    }
    if isFree(u, reach) { return dir }
    for n in 1...6 {
      let a = Float(n) * 0.42
      for sign in [swerveSide, -swerveSide] as InlineArray<2, Float> {
        let c = cos(a), q = sin(a) * sign, v = SIMD2(u.x * c - u.y * q, u.x * q + u.y * c)
        if isFree(v, 0.8) {
          swerveSide = sign
          swerve = v
          swerveUntil = s.tick + 9
          return v * size
        }
      }
    }
    return dir
  }

  /// Out of a corner from where no route leads anywhere: straight towards the nearest ground that belongs to the rest of the world.
  private mutating func escape(_ me: BotBody, _ s: BotScene) -> BotStep {
    var out = BotStep()
    let v = SIMD2(refuge.x - me.position.x, refuge.z - me.position.z), l = simd_length(v)
    if l < 0.3 || s.nav?.place(at: me.position, reach: 0.4)?.connected == true && s.tick &+ 20 < escapeUntil && l < 1.5 { escapeUntil = s.tick }
    out.direction = l > 0.05 ? v / l : .zero
    out.sprint = false
    // Over whatever is in the way.
    out.jump = simd_length(SIMD2(me.velocity.x, me.velocity.z)) < 1.2 && s.tick % 24 < 2
    return out
  }

  /// No route from here. Decides whether that is because of the place where one stands, and then gets out of it.
  private mutating func noWay(_ me: BotBody, _ s: BotScene) {
    guard let nav = s.nav, me.mode == .grounded, nav.place(at: me.position, reach: 0.5)?.leads != true else { return }
    stuckCount += 1
    if records { record.append((me.position, NavStep(me.position, move: .climb))) }
    let p = me.position
    if simd_distance_squared(p, uselessAt) > 9 { useless = 0; uselessAt = p; tried = 16 }
    useless |= 1 << UInt32(tried)
    if useless & 1 << 16 == 0 || useless.nonzeroBitCount > 12 { useless = 0 }
    if useless & 1 << 17 == 0, let q = nav.nearest(p, reach: 6, connected: true), abs(q.y - p.y) < 1.3, s.world.collision.lineOfSight(from: p + SIMD3(0, 1.45, 0), to: q + SIMD3(0, 1.45, 0), mask: .all) { refuge = q; tried = 17 } else {
      // A roof with no way down: over the edge. The glider does the rest.
      let c = s.world.collision, chest = p + SIMD3(0, 1.45, 0)
      var best: Float = .infinity
      for n in 0..<16 where useless & 1 << UInt32(n) == 0 {
        let a = Float(n) * (.pi / 8), d = SIMD3(sin(a), 0, cos(a)), side = SIMD3(d.z, 0, -d.x) * 0.3
        var r: Float = 1.5
        while r < 45 {
          let q = chest + d * r
          guard c.lineOfSight(from: q - d * 1.5 + side, to: q + side, mask: .all), c.lineOfSight(from: q - d * 1.5 - side, to: q - side, mask: .all) else { break }
          let fall = p.y - (c.raycast(from: q, direction: SIMD3(0, -1, 0), maxDistance: 60)?.position.y ?? p.y - 60)
          if fall > 2.5 {
            let cost = r + (fall > 4.2 && fall < 8 ? 12 : 0)
            if cost < best { best = cost; refuge = p + d * (r + 1); tried = n }
            break
          }
          r += 1.5
        }
      }
      if best == .infinity { refuge = p + SIMD3(sin(Float(s.tick)) * 3, 0, cos(Float(s.tick)) * 3); useless = 0; tried = 16 }
    }
    escapeUntil = s.tick + 60 + UInt32(simd_distance(refuge, p) * 16)
  }

  /// Looks along the way: is there a track ahead, and will a train be there at the same time?
  private mutating func trainComes(_ me: BotBody, _ s: BotScene) -> Bool {
    let trains = s.world.trains
    guard !trains.isOnTrack(me.position, margin: 0.5) else { return false }
    var from = me.position, gone: Float = 0, i = next, x: Float = 0.7, on = false
    while x < 18 {
      while i < steps.count {
        let l = simd_distance(from, steps[i].position)
        if gone + l >= x { break }
        gone += l
        from = steps[i].position
        i += 1
      }
      guard i < steps.count else { return false }
      let l = simd_distance(from, steps[i].position), q = from + (steps[i].position - from) * ((x - gone) / max(l, 0.01))
      if let t = trains.nextTrain(at: q, time: s.now, margin: 0.5) {
        // Too far away to think about it yet.
        if !on, x > 3.4 { return false }
        on = true
        let at = Double(x) / 5
        if t.arrives < at + 1.4, t.leaves > at - 0.8 { crossing = q; return true }
      } else if on || x > 3.4 { return false }
      x += 0.7
    }
    return false
  }

  private mutating func advance(_ p: SIMD3<Float>) { next += 1; if next == steps.count { dance = 0; dances = 0 }; base = p; best = .infinity; doorTime = 0; if simd_distance_squared(trouble, .zero) == 0 { tries = 0 } }

  /// Opens a door that is in the way. Returns true while there is nothing to do but wait for it.
  private mutating func open(_ k: Int, _ me: BotBody, _ state: MatchState, _ s: BotScene, _ out: inout BotStep) -> Bool {
    guard k >= 0, k < state.doors.count else { return false }
    let d = s.world.doors[k], q = state.doors[k]
    if d.kind == .sliding || (q.broken && d.isGlass) || abs(q.angle) > 0.62 { return false }
    let v = SIMD2(d.position.x - me.position.x, d.position.z - me.position.z), l = simd_length(v)
    guard l < 2.1 else { return false }
    // On which side of it, how far from the middle, and on which side the leaf is.
    let f = forward(yaw: d.yaw), n = SIMD2(f.x, f.z), along = -simd_dot(v, n), aside = abs(v.x * n.y - v.y * n.x), leaf: Float = abs(q.angle) < 0.02 ? 0 : q.angle > 0 ? 1 : -1
    if q.target != 0, q.target * along > 0, abs(q.angle) < 0.5 || leaf == 0 {
      // It opens towards the one who stands here, so there has to be room for the leaf.
      if swinging != k || s.tick > swingingUntil { swinging = k; room = clear(of: k, from: q.angle, to: q.target, me.position, s) ?? me.position + SIMD3(n.x, 0, n.y) * (q.target * max(1.25 - abs(along), 0)) }
      swingingUntil = s.tick + 30
      let w = SIMD2(room.x - me.position.x, room.z - me.position.z), far = simd_length(w)
      out.direction = far > 0.08 ? w / max(far, 0.5) : .zero
      out.sprint = false
      out.look = d.position + SIMD3(0, 1.15, 0)
      doorTime += tickDuration
      if doorTime > 3 { giveUp(d.position, me, s) }
      return true
    }
    if abs(along) < (leaf == 0 ? 0.28 : 0.4), aside < 0.55 {
      // In the opening already, so it cannot fall shut. Straight on, or back when the leaf is in the way.
      let ahead: Float = simd_dot(out.direction, n) >= 0 ? 1 : -1
      if leaf == ahead { sidestep = n * -ahead; sidestepUntil = s.tick + 24 }
      return false
    }
    out.look = d.position + SIMD3(0, 1.15, 0)
    out.sprint = false
    if q.target == 0, s.tick &- pressed > 14 {
      // It counts only when the eyes are on it.
      let to = d.position + SIMD3(0, 1.1, 0) - me.eye
      if simd_dot(simd_normalize(to), HFCore.direction(yaw: me.yaw, pitch: me.pitch)) > 0.86 { out.interact = true; pressed = s.tick }
    }
    // Close enough is close enough: the leaf swings away.
    if leaf != 0, leaf * along > 0, abs(along) < 1.2, aside < 1 { out.direction = n * leaf } else if l < 0.75 { out.direction = .zero } else { out.direction *= 0.7 }
    doorTime += tickDuration
    if doorTime > 3 { giveUp(d.position, me, s) }
    return true
  }

  /// A door does not open. The second time at the same place means that it is out of reach from here, for instance from a ledge outside the window.
  private mutating func giveUp(_ door: SIMD3<Float>, _ me: BotBody, _ s: BotScene) {
    doorTime = 0
    stuckCount += 1
    stuckTime += 3
    block(door, 1.2, s)
    failed = true
    shutOut = simd_distance_squared(me.position, shutAt) < 2 ? shutOut + 1 : 1
    shutAt = me.position
    longestStuck = max(longestStuck, 3 * Float(shutOut))
    if shutOut > 1 { noWay(me, s) }
  }

  /// Looks for an open leaf next to the way ahead, and for a place out of its reach.
  private mutating func findLeaf(_ u: SIMD2<Float>, _ d: Float, _ me: BotBody, _ state: MatchState, _ s: BotScene) {
    let c = s.world.collision, p = me.position
    var found = -1
    s.world.doorGrid.visit(near: p, radius: 2.3) { k in
      // Not the one that is next on the way, and not a frame without glass.
      guard found < 0, state.doors[k].target != 0, s.world.doors[k].kind != .sliding, abs(s.world.doors[k].position.y - p.y) < 1, !(state.doors[k].broken && s.world.doors[k].isGlass),
            next + 1 >= steps.count || steps[next + 1].door != Int32(k) else { return }
      for x in [Float(0), 0.4, 0.8, 1.2] as InlineArray<4, Float> where x < d + 0.2 && c.doorTouches(index: k, angle: state.doors[k].angle, feet: p + SIMD3(u.x, 0, u.y) * x, height: 1.7, radius: 0.6) { found = k; return }
    }
    leafUntil = s.tick + 60
    guard found >= 0 else { return }
    // Nobody shuts a door in the face of somebody else.
    let at = s.world.doors[found].position
    for b in s.bodies where b.alive && simd_distance_squared(b.position, at) < 3.2 && simd_distance_squared(b.position, p) > 0.01 { return }
    guard let q = clear(of: found, from: state.doors[found].angle, to: 0, p, s) else { return }
    aside = q
    leaf = found
    leafUntil = s.tick + 150
  }

  /// The nearest place where a door does not touch anybody while its leaf swings from one angle to another.
  private func clear(of k: Int, from: Float, to: Float, _ p: SIMD3<Float>, _ s: BotScene) -> SIMD3<Float>? {
    let c = s.world.collision
    func isClear(_ q: SIMD3<Float>) -> Bool {
      for n in 0...9 where c.doorTouches(index: k, angle: from + (to - from) * Float(n) / 9, feet: q, height: 1.7, radius: 0.42) { return false }
      return true
    }
    if isClear(p) { return p }
    guard let nav = s.nav else { return nil }
    var best: Float = .infinity, place: SIMD3<Float>?
    for n in 0..<12 {
      let a = Float(n) * (.pi / 6), f = SIMD3(sin(a), 0, cos(a))
      var r: Float = 0.25
      while r < min(best, 1.9) {
        let q = p + f * r
        if c.overlapsCapsule(feet: q, height: 1.7, radius: 0.3, ignoringBelow: 0.45) { break }
        if isClear(q) {
          if let e = nav.walkTowards(q, from: p), simd_distance_squared(SIMD2(e.x, e.z), SIMD2(q.x, q.z)) < 0.04 { best = r; place = q }
          break
        }
        r += 0.25
      }
    }
    return place
  }

  /// Steps aside, shuts the door and waits until the way is free. Returns false when that is done.
  private mutating func shut(_ me: BotBody, _ state: MatchState, _ s: BotScene, _ out: inout BotStep) -> Bool {
    let d = s.world.doors[leaf], q = state.doors[leaf]
    guard s.tick < leafUntil, q.target != 0 || abs(q.angle) > 0.25, !q.broken || !d.isGlass else {
      // Not the same one again and again.
      leafUntil = s.tick + (s.tick < leafUntil ? 60 : 480)
      leaf = -1
      return false
    }
    let v = SIMD2(aside.x - me.position.x, aside.z - me.position.z), l = simd_length(v)
    out.direction = l > 0.12 ? v / max(l, 0.6) : .zero
    out.sprint = false
    out.jump = false
    out.look = d.position + SIMD3(0, 1.1, 0)
    out.interact = false
    if q.target != 0, l < 0.2, s.tick &- pressed > 14, isInHand(leaf, me, s) { out.interact = true; pressed = s.tick }
    return true
  }

  /// The button would move this door and not another one next to it.
  private func isInHand(_ k: Int, _ me: BotBody, _ s: BotScene) -> Bool {
    let look = HFCore.direction(yaw: me.yaw, pitch: me.pitch)
    func score(_ k: Int) -> Float { let v = s.world.doors[k].position + SIMD3(0, 1.1, 0) - me.eye; return 1.5 * simd_length(v) - simd_dot(look, v) }
    let own = score(k)
    var first = simd_dot(simd_normalize(s.world.doors[k].position + SIMD3(0, 1.1, 0) - me.eye), look) > 0.86
    s.world.doorGrid.visit(near: me.position, radius: 2.2) { i in if i != k, abs(s.world.doors[i].position.y - me.position.y) < 1.4, s.world.doors[i].kind != .sliding, score(i) <= own { first = false } }
    return first
  }

  private mutating func block(_ p: SIMD3<Float>, _ radius: Float, _ s: BotScene) {
    // What was in the way here before will be there the next time, too: the map may be older than the world.
    var times = 1
    if let k = blocks.firstIndex(where: { simd_distance_squared($0.area.center, p) < 2.3 }) { times = blocks[k].times + 1; blocks.remove(at: k) }
    if blocks.count >= 8 { blocks.removeFirst() }
    blocks.append((NavOptions.Area(center: p, radius: radius, cost: 40 * Float(times)), s.tick + 60 * 45 * UInt32(min(times * times, 16)), times))
  }

  /// Watches whether the next corner comes nearer.
  private mutating func progress(_ d: Float, waits: Bool, _ me: BotBody, _ state: MatchState, _ s: BotScene, slot: Int, _ options: NavOptions, _ out: inout BotStep) {
    if simd_distance_squared(me.position, anchor) > 2.6 { anchor = me.position; dance = 0 } else if !waits { dance += tickDuration }
    if dance > 3.5 {
      // Always getting nearer to something and still at the same place: another way, and then something else altogether.
      dance = 0
      dances += 1
      stuckCount += 1
      stuckTime += 3.5
      longestStuck = max(longestStuck, 3.5 * Float(dances))
      if records { record.append((me.position, steps[next])) }
      block(steps[next].position, 1.2, s)
      if dances > 1 { failed = true } else { out.jump = true; go(to: wanted, from: me.position, s, slot: slot, options: options, partial: partial, again: true) }
      return
    }
    if d < best - 0.08 { best = d; still = max(0, still - 0.1) } else if !waits, me.mode == .grounded || me.mode == .airborne { still += tickDuration }
    if tries > 0 {
      stuckTime += tickDuration
      stuckSince += tickDuration
      longestStuck = max(longestStuck, stuckSince)
      if simd_distance_squared(me.position, trouble) > 2.2 { tries = 0; still = 0; stuckSince = 0; trouble = .zero }
    }
    guard still > 0.8 else { return }
    still = 0.3
    best = .infinity
    if tries == 0 {
      trouble = me.position
      stuckCount += 1
      stuckSince = 0.8
      if records { record.append((me.position, steps[next])) }
    }
    tries += 1
    let f = out.direction, side = SIMD2(-f.y, f.x) * (tries % 2 == 0 ? 1 : -1)

    // A door that nobody expected here?
    var door = -1
    s.world.doorGrid.visit(near: me.position, radius: 1.6) { k in
      let q = s.world.doors[k].position
      if state.doors[k].target == 0, s.world.doors[k].kind != .sliding, !(state.doors[k].broken && s.world.doors[k].isGlass), abs(q.y - me.position.y) < 1, simd_distance_squared(q, me.position) < 2.6 { door = k }
    }
    // Shut in behind an open leaf? It has to be closed to get out.
    if tries >= 2, tries % 2 == 0, simd_length_squared(SIMD2(me.velocity.x, me.velocity.z)) < 0.5 {
      s.world.doorGrid.visit(near: me.position, radius: 1.9) { k in
        if state.doors[k].target != 0, s.world.doors[k].kind != .sliding, abs(s.world.doors[k].position.y - me.position.y) < 1,
           s.world.collision.doorTouches(index: k, angle: state.doors[k].angle, feet: me.position, height: 1.7, radius: 0.6) { door = k }
      }
    }
    if door >= 0, tries < 3 || state.doors[door].target != 0 {
      reach = door
      reachUntil = s.tick + 45
      return
    }
    switch tries {
    case 1: out.jump = true; sidestep = simd_normalize(f + side * 0.8); sidestepUntil = s.tick + 14
    case 2: sidestep = side; sidestepUntil = s.tick + 24
    case 3: sidestep = simd_normalize(side * 0.6 - f); sidestepUntil = s.tick + 34; out.jump = true
    case 4:
      let a = me.position + SIMD3(f.x, 0, f.y) * 0.9
      block(a, 1.1, s)
      sidestep = -f
      sidestepUntil = s.tick + 30
      go(to: wanted, from: me.position, s, slot: slot, options: options, partial: partial, again: true)
    default:
      block(me.position, 1.5, s)
      failed = true
      tries = 0
    }
  }
}
