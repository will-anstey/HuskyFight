import Foundation
import HFCore
import HFSim
import HFWorld
import simd

/// What a client knows about the match on the host, and what it shows of it: its own player ahead of the host,
/// everybody else a moment behind.
final class MatchView {
  let start: MatchStart
  /// Only its doors, its glass, its trains and its lifts are changed.
  private let world: CollisionWorld
  private let places: [PlayerID: Int]
  private var me: PlayerID { start.localID }

  /// What is shown. Players keep the order of the host.
  private(set) var state = MatchState()

  /// Snapshots as they were decoded, oldest first. Later ones refer to them, and the past is shown from them.
  private var worlds: [ReplicatedWorld] = []
  /// The newest one that was understood. 0 asks the host for a complete one.
  private var confirmed: UInt32 = 0
  private var clock = HostClock()
  private var render = RenderClock()
  private var lead = InputLead()
  private var roundTrip = 0.05
  private var tracks: [PlayerTrack]
  private var prediction: Prediction?
  private var lastInput = PlayerInput()

  private var airship = AirshipState()
  private var airshipTick: UInt32 = 0

  /// The snapshot whose items, containers and doors `state` contains.
  private var shown = ReplicatedWorld()
  private var drifting: Set<UInt32> = []
  /// Items whose height changes although they lie still: they are in a lift.
  private var riding: Set<UInt32> = []
  private var turning: [UInt32: Float] = [:]

  /// A pane, or whatever is in a door.
  private enum Glass: Equatable { case pane(UInt32), door(Int) }
  /// Gone on the host and here, but the moment in which it broke has not been shown yet.
  private var cracks: [(tick: UInt32, glass: Glass)] = []
  /// Broken by the local player, which the host has not confirmed yet.
  private var unconfirmed: [(tick: UInt32, glass: Glass)] = []
  private var ownPanes: Set<UInt32> = []
  /// How much of the host's list of panes, and of the lists of `world`, has been dealt with.
  private var seen = (host: 0, panes: 0, doors: 0)
  /// Glass that broke outside of a tick on the screen, while ticks were repeated or something flew on.
  private var shards: [GameEvent] = []

  private var events: [TimedEvent] = []
  /// What the prediction has shown already, so that the host's version of it is left out.
  private var foreseen: [(tick: UInt32, kind: Int, place: SIMD3<Float>)] = []
  /// Things that the local player has launched and that the host has not confirmed yet, each as it was after `flown`.
  private var launched: [(tick: UInt32, projectile: Projectile, flown: UInt32, hasLanded: Bool)] = []
  private var launches: UInt32 = 0
  /// Where the local player's projectiles were lately, to recognise what they hit.
  private var ownTraces: [(tick: UInt32, kind: ItemKind, place: SIMD3<Float>)] = []

  /// What lay around at the beginning, if this Mac could work it out.
  private let layout: ReplicatedWorld?
  /// The host does not refer to it yet.
  private var offersLayout: Bool

  init(_ s: MatchStart, world: CollisionWorld, layout: ReplicatedWorld? = nil) {
    start = s
    self.layout = layout
    offersLayout = layout != nil
    self.world = world
    places = Dictionary(uniqueKeysWithValues: s.roster.enumerated().map { ($1.id, $0) })
    tracks = s.roster.map { _ in PlayerTrack() }
    state.seed = s.seed
    state.players = s.roster.map { PlayerState(id: $0.id, name: $0.name, skin: $0.skin, isBot: $0.isBot) }
    state.doors = (0..<s.doors).map { DoorState(id: UInt32($0)) }
    state.elevators = world.movers.elevators.map { _ in ElevatorState() }
    close()
  }

  /// Closes all doors and makes everything whole again.
  func close() {
    for i in 0..<start.doors { world.setDoor(index: i, angle: 0) }
    for i in world.brokenDoors { world.setDoorBroken(i, false) }
    world.setBrokenPanes([])
    _ = world.takeShattered()
    world.movers.elevatorStates = world.movers.elevators.map { _ in ElevatorState() }
  }

  /// True once there is something to show.
  var isReady: Bool { !worlds.isEmpty }
  /// The moment, in ticks of the host, at which the other players are shown.
  var pastTime: Double { render.time }

  var statistics: PredictionStatistics {
    var s = prediction?.statistics ?? PredictionStatistics()
    if let t = worlds.last?.tick {
      s.lead = prediction.map { Int($0.tick) - Int(t) } ?? 0
      s.delay = Double(t) - render.time
      s.shownTick = render.time
    }
    return s
  }

  /// After a new connection the host starts over with a complete state.
  func resynchronise() {
    confirmed = 0
    offersLayout = layout != nil
  }

  // MARK: Receiving

  func receive(_ bytes: [UInt8], arrival: Double, roundTrip: Double) {
    var r = BitReader(bytes)
    guard let h = try? Snapshot.header(&r), h.match == start.match, worlds.last.map({ h.tick > $0.tick }) ?? true else { return }
    var base: ReplicatedWorld?
    if let t = h.base {
      base = worlds.last { $0.tick == t }
      guard base != nil else { confirmed = 0; return }
    } else if h.isFromLayout {
      guard let layout else { return }
      base = layout
      offersLayout = false
    }
    guard let (world, updated) = try? Snapshot.decode(&r, header: h, base: base) else { return }
    let before = worlds.last
    worlds.append(world)
    // Until the host refers to the layout, whatever it sends starts from nothing and is only good for a first picture.
    confirmed = offersLayout ? 0 : h.tick
    self.roundTrip = roundTrip
    clock.add(tick: h.tick, arrival: arrival)

    world.globals.withUnsafeBufferPointer { var s = MatchState(); Rows.readGlobals($0.baseAddress!, into: &s); airship = s.airship }
    airshipTick = h.tick
    for id in updated {
      guard let i = places[id] else { continue }
      world.players.with(orZeros: UInt32(id.rawValue)) { tracks[i].add(placement($0, at: h.tick), tick: h.tick, shownAt: render.time, ride: ride) }
    }
    EntityTable.differences(from: before?[.doors] ?? EntityTable(Rows.doors), to: world[.doors]) { id, row in
      guard Int(id) < start.doors else { return }
      self.world.setDoor(index: Int(id), angle: row.map { Float($0[DoorWord.angle]) / Rows.doorScale } ?? 0)
      if let row, row[DoorWord.broken] != 0 { confirm(.door(Int(id)), h.tick) }
    }
    for p in world.panes.dropFirst(seen.host) { confirm(.pane(p), h.tick) }
    seen.host = max(seen.host, world.panes.count)
    if world.hasAllPanes { mend(h.tick) }
    // What the host tells is shown when its moment comes.
    _ = self.world.takeShattered()
    (seen.panes, seen.doors) = (self.world.brokenPanes.count, self.world.brokenDoors.count)
    EntityTable.differences(from: before?[.elevators] ?? EntityTable(Rows.elevators), to: world[.elevators]) { id, row in
      if Int(id) < state.elevators.count { state.elevators[Int(id)] = row.map { Rows.elevator($0) } ?? ElevatorState() }
    }
    self.world.movers.elevatorStates = state.elevators
    if me != .none, let truth = ownPlayer(world) { reconcile(truth, h) }

    // The host never goes back to an older base than this one. The rest is needed as long as the past is shown from it.
    let past = worlds.last { Double($0.tick) <= render.time }?.tick ?? 0, oldest = min(h.base ?? h.tick, past)
    worlds.removeAll { $0.tick < oldest }
    if worlds.count > 128 { worlds.removeFirst(worlds.count - 128) }
  }

  func receive(_ list: [TimedEvent]) {
    events += list
    if events.count > 4096 { events.removeFirst(events.count - 4096) }
  }

  /// The airship some ticks after the newest snapshot, in exactly the steps that the simulation takes. See Simulation.runPhase.
  private func airship(at t: UInt32) -> AirshipState {
    var a = airship
    let length = simd_distance(a.start, a.end)
    guard a.active, length > 1, t > airshipTick else { return a }
    for _ in 0..<min(t - airshipTick, 240) { a.progress = min(1, a.progress + AirshipState.speed * tickDuration / length) }
    if a.progress >= 1 { a.active = false }
    return a
  }

  private func placement(_ row: UnsafePointer<Int32>, at t: UInt32) -> Placement {
    typealias W = PlayerWord
    var p = Placement(position: row.centimetres(W.x), velocity: row.centimetres(W.vx), yaw: Quantized.angle(row[W.yaw]), pitch: Quantized.angle(row[W.pitch]),
                 crouch: Float(row[W.crouch]) / 255, step: Float(row[W.step]) / 100, aboard: row[W.mode] == Int32(MoveMode.aboard.rawValue))
    if p.aboard { p.position -= airship(at: t).position; p.velocity = .zero }
    return p
  }

  private func ownPlayer(_ w: ReplicatedWorld) -> PlayerState? {
    let id = UInt32(me.rawValue)
    guard let i = places[me], w.players.contains(id), w.details.contains(id) else { return nil }
    let e = start.roster[i]
    var p = PlayerState(id: me, name: e.name, skin: e.skin, isBot: e.isBot)
    w.players.with(orZeros: id) { Rows.read($0, time: Double(w.tick), into: &p); Rows.readPose($0, into: &p) }
    w.details.with(orZeros: id) { Rows.readDetail($0, into: &p) }
    return p
  }

  private func reconcile(_ truth: PlayerState, _ h: SnapshotHeader) {
    if prediction == nil { prediction = Prediction(truth, tick: h.tick, seed: start.seed, world: world) } else {
      prediction!.correct(truth, at: h.tick, airship: airship(at:), shards: &shards)
    }
    defer { noticeOwnGlass(prediction!.tick) }
    if truth.isAlive, h.inputMargin != -128 { lead.observe(Int(h.inputMargin), now: clock.lastArrival, roundTrip: roundTrip) }
    guard prediction!.tick <= h.tick else { return }
    // The start, or the return after a long silence: run ahead far enough for the next input to be in time.
    prediction!.restart(truth, at: h.tick)
    lead.restart()
    launched = []
    var i = lastInput
    i.buttons = []
    var early: [GameEvent] = []
    for _ in 0..<min(Int(roundTrip * 60) + 3, 60) { _ = prediction!.advance(i, airship: airship(at: prediction!.tick &+ 1), events: &early) }
    shards += early.filter(\.isShards)
  }

  // MARK: Glass

  /// The host says that this is gone.
  private func confirm(_ g: Glass, _ tick: UInt32) {
    unconfirmed.removeAll { $0.glass == g }
    let isNews = switch g {
    case .pane(let p): world.breakPane(Int(p))
    case .door(let d): world.breakDoor(d)
    }
    if isNews { cracks.append((tick, g)) }
  }

  /// What the local player breaks is gone at once, for the eyes as well as for the legs.
  private func noticeOwnGlass(_ tick: UInt32) {
    for p in world.brokenPanes.dropFirst(seen.panes) { ownPanes.insert(p); unconfirmed.append((tick, .pane(p))); reveal(.pane(p)) }
    for d in world.brokenDoors.dropFirst(seen.doors) { unconfirmed.append((tick, .door(d))); reveal(.door(d)) }
    (seen.panes, seen.doors) = (world.brokenPanes.count, world.brokenDoors.count)
  }

  /// Puts back what has been broken here alone, for example because somebody else was in the line of fire. If it stayed open here,
  /// the local player would run into glass that it cannot see.
  private func mend(_ tick: UInt32) {
    var wrong: Set<UInt32> = []
    unconfirmed.removeAll { u in
      guard u.tick &+ 60 < tick else { return false }
      switch u.glass {
      case .pane(let p): wrong.insert(p)
      case .door(let d): world.setDoorBroken(d, false); state.doors[d].broken = false
      }
      return true
    }
    guard !wrong.isEmpty else { return }
    world.setBrokenPanes(world.brokenPanes.filter { !wrong.contains($0) })
    state.brokenPanes.removeAll { wrong.contains($0) }
    ownPanes.subtract(wrong)
  }

  private func reveal(_ g: Glass) {
    switch g {
    case .pane(let p): state.brokenPanes.append(p)
    case .door(let d): if d < state.doors.count { state.doors[d].broken = true }
    }
  }

  /// The glass has to vanish together with the event that throws its pieces.
  private func reveal(_ pane: UInt32, at place: SIMD3<Float>) {
    if pane != CollisionWorld.noPane, world.breakPane(Int(pane)) {
      // The event was faster than the snapshot.
      _ = world.takeShattered()
      seen.panes = world.brokenPanes.count
      state.brokenPanes.append(pane)
      return
    }
    guard let i = cracks.firstIndex(where: { c in
      switch c.glass {
      case .pane(let p): p == pane
      case .door(let d): pane == CollisionWorld.noPane && simd_distance(world.doors[d].position, place) < 2.5
      }
    }) else { return }
    reveal(cracks.remove(at: i).glass)
  }

  // MARK: Showing

  /// One tick on the screen. `isSilent` means that the host has not been heard for a while.
  func advance(_ input: PlayerInput, now: Double, isSilent: Bool) -> [GameEvent] {
    guard isReady else { return [] }
    var out: [GameEvent] = []
    lastInput = input
    if prediction != nil {
      // Without the host nobody knows what the next steps would lead to.
      let n = isSilent ? 0 : lead.steps()
      var i = input
      i.viewDelay = Float(max(0, Double(prediction!.tick) + 1 - render.time))
      for _ in 0..<n {
        let t = prediction!.tick &+ 1, first = out.count
        if let shot = prediction!.advance(i, airship: airship(at: t), events: &out) { show(shot, t, &out) }
        for e in out[first...] { foresee(e, t) }
      }
      if n != 1, !isSilent { prediction!.hide(ticks: n - 1) }
      prediction!.fade()
    }
    render.advance(clock, now: now)
    for i in tracks.indices { tracks[i].fade() }
    present(now)
    if prediction != nil { noticeOwnGlass(state.tick) }
    for e in shards { foresee(e, state.tick) }
    out += shards
    shards = []
    out += dueEvents()
    return out
  }

  /// Draws the local player's own shot without waiting for the host, which decides what it hits.
  private func show(_ s: FiredShot, _ t: UInt32, _ out: inout [GameEvent]) {
    let p = prediction!.player
    guard Ballistics.flies(s.kind) else { out += Ballistics.trace(s, shooter: p, world: world, others: state.players); return }
    var q = Ballistics.launch(s, shooter: p, world: world, nearest: HitBody.nearest(among: state.players, except: me))
    q.id = .max - launches % 1000
    launches += 1
    // Like on the host, the first move belongs to the tick of the launch.
    launched.append((t, q, t &- 1, false))
    out.append(s.kind.isThrowable ? .thrown(player: me, kind: s.kind, position: q.position) : .shot(player: me, kind: s.kind, origin: q.position, direction: simd_normalize(q.velocity)))
  }

  /// What to tell the host now.
  func frame(watching: PlayerID?) -> InputFrame {
    var f = InputFrame()
    f.match = start.match
    f.snapshot = confirmed
    f.watching = watching ?? me
    f.hasLayout = layout != nil
    if let p = prediction, p.player.isAlive { f.inputs = p.inputs(after: worlds.last?.tick ?? 0) }
    return f
  }

  private func present(_ now: Double) {
    guard let newest = worlds.last else { return }
    let present = clock.tick(at: now), past = worlds.last { Double($0.tick) <= render.time } ?? worlds[0]
    let playing = prediction?.player.isAlive == true
    state.tick = playing ? prediction!.tick : UInt32(min(max(present, 0), 4e9))
    let ahead = min(max(Float(Double(state.tick) - Double(newest.tick)) / 60, 0), 1)
    // Trains and lifts are at this tick, see `ride`.
    world.movers.pose(tick: state.tick)

    newest.globals.withUnsafeBufferPointer { Rows.readGlobals($0.baseAddress!, into: &state) }
    state.phaseTime += ahead
    state.storm.timer = max(0, state.storm.timer - ahead)
    state.airship = airship(at: state.tick)

    for (i, e) in start.roster.enumerated() {
      let id = UInt32(e.id.rawValue)
      if e.id == me, let p = prediction { state.players[i] = p.shown; continue }
      let w = past.players.contains(id) ? past : newest
      w.players.with(id) { row in if let row { Rows.read(row, time: render.time, into: &state.players[i]) } }
      let p = tracks[i].placement(at: render.time, ride: ride)
      state.players[i].position = p.aboard ? state.airship.position + p.position : p.position
      state.players[i].velocity = p.velocity
      state.players[i].yaw = p.yaw
      state.players[i].pitch = p.pitch
      state.players[i].crouch = p.crouch
      state.players[i].motor.stepOffset = p.step
      // Known about the player that the camera follows.
      w.details.with(id) { row in
        guard let row else { return }
        var q = state.players[i]
        Rows.readDetail(row, into: &q)
        state.players[i].motor.shoulder = q.motor.shoulder
        state.players[i].motor.boom = q.motor.boom
        state.players[i].recoil = q.recoil
        state.players[i].spread = q.spread
      }
    }

    if shown.tick != newest.tick { takeOver(newest) }
    cracks.removeAll { c in
      guard Double(c.tick) <= render.time else { return false }
      reveal(c.glass)
      return true
    }
    let since = Float(min(max(present - Double(newest.tick), 0), 4) / 60)
    for id in drifting {
      if let i = place(id, in: state.items) { newest[.items].with(orZeros: id) { state.items[i].position = $0.centimetres(ItemWord.x) + $0.centimetres(ItemWord.vx) * since } }
      if let i = place(id, in: state.containers) {
        newest[.containers].with(orZeros: id) { state.containers[i].position.y = Float($0[ContainerWord.y] - Int32(Float($0[ContainerWord.fallSpeed]) * since)) / Quantized.perMetre }
      }
    }
    for id in riding {
      if let i = place(id, in: state.items) { newest[.items].with(orZeros: id) { state.items[i].position = world.movers.carried($0.centimetres(ItemWord.x), from: Double(newest.tick), to: Double(state.tick)) } }
    }
    for (id, angle) in turning {
      let i = Int(id), d = angle - state.doors[i].angle
      state.doors[i].angle = abs(d) < 0.004 ? angle : state.doors[i].angle + d * 0.5
      if abs(d) < 0.004 { turning[id] = nil }
    }
    presentProjectiles(newest, past, playing: playing)
  }

  /// Where a place on a train or in a lift is now that was here at an earlier tick. Everybody else is shown a little in the past,
  /// but trains and lifts in the present of the local player, and whoever rides on one has to be drawn where it is.
  private func ride(_ p: SIMD3<Float>, _ from: Double) -> SIMD3<Float> { world.movers.carried(p, from: from, to: Double(state.tick)) }

  private func takeOver(_ w: ReplicatedWorld) {
    EntityTable.differences(from: shown[.items], to: w[.items]) { id, row in
      let isRiding = shown[.items].with(id) { old in
        guard let old, let row else { return false }
        return old[ItemWord.x] == row[ItemWord.x] && old[ItemWord.z] == row[ItemWord.z] && old[ItemWord.y] != row[ItemWord.y] && row[ItemWord.vx] | row[ItemWord.vy] | row[ItemWord.vz] == 0
      }
      if isRiding { riding.insert(id) } else { riding.remove(id) }
      let item = row.map { Rows.item(id, $0) }
      MatchView.put(item, id, into: &state.items)
      if let v = item?.velocity, v != .zero { drifting.insert(id) } else { drifting.remove(id) }
    }
    EntityTable.differences(from: shown[.containers], to: w[.containers]) { id, row in
      let c = row.map { Rows.container(id, $0) }
      MatchView.put(c, id, into: &state.containers)
      if let c, c.fallSpeed != 0 { drifting.insert(id) } else { drifting.remove(id) }
    }
    EntityTable.differences(from: shown[.doors], to: w[.doors]) { id, row in
      guard Int(id) < state.doors.count else { return }
      state.doors[Int(id)].target = row.map { Float($0[DoorWord.target]) / Rows.doorScale } ?? 0
      turning[id] = row.map { Float($0[DoorWord.angle]) / Rows.doorScale } ?? 0
    }
    shown = w
  }

  /// Lists stay sorted by id.
  private static func find<T: Identifiable>(_ id: UInt32, in list: [T]) -> (at: Int, found: Bool) where T.ID == UInt32 {
    var lo = 0, hi = list.count
    while lo < hi { let m = (lo + hi) / 2; if list[m].id < id { lo = m + 1 } else { hi = m } }
    return (lo, lo < list.count && list[lo].id == id)
  }
  private func place<T: Identifiable>(_ id: UInt32, in list: [T]) -> Int? where T.ID == UInt32 {
    let f = MatchView.find(id, in: list)
    return f.found ? f.at : nil
  }
  private static func put<T: Identifiable>(_ v: T?, _ id: UInt32, into list: inout [T]) where T.ID == UInt32 {
    let f = find(id, in: list)
    if let v { if f.found { list[f.at] = v } else { list.insert(v, at: f.at) } } else if f.found { list.remove(at: f.at) }
  }

  // MARK: Projectiles

  /// Those of the local player belong to its own time, the others to that of everybody else.
  private func presentProjectiles(_ newest: ReplicatedWorld, _ past: ReplicatedWorld, playing: Bool) {
    typealias W = ProjectileWord
    state.projectiles.removeAll(keepingCapacity: true)
    let own = playing ? Int32(me.rawValue) : -1
    past[.projectiles].forEach { id, row in
      guard row[W.owner] != own else { return }
      var p = Rows.projectile(id, row, time: max(render.time, Double(past.tick)))
      if p.resting { p.position = ride(p.position, Double(UInt32(bitPattern: row[W.tick]))) }
      state.projectiles.append(p)
    }
    guard playing else { launched = []; return }
    ownTraces.removeAll { $0.tick &+ 30 < state.tick }
    newest[.projectiles].forEach { id, row in
      guard row[W.owner] == own else { return }
      var p = Rows.projectile(id, row, time: Double(newest.tick))
      // The host has it now, so its stand-in goes.
      let born = UInt32(bitPattern: row[W.born])
      if let i = launched.firstIndex(where: { $0.projectile.kind == p.kind && abs(Int($0.tick) - Int(born)) <= 6 }) { launched.remove(at: i) }
      if p.resting { p.position = ride(p.position, Double(UInt32(bitPattern: row[W.tick]))) }
      var fate = Ballistics.Fate.flying, seen: [GameEvent] = []
      for _ in 0..<min(Int(state.tick &- newest.tick), 30) where fate == .flying { fate = Ballistics.fly(&p, world: world, events: &seen) }
      shards += seen.filter(\.isShards)
      if fate != .gone { state.projectiles.append(p) }
      ownTraces.append((state.tick, p.kind, p.position))
    }
    // The host would have shown it by now if it existed.
    launched.removeAll { $0.tick &+ 6 < newest.tick }
    for i in launched.indices {
      var fate = Ballistics.Fate.flying, seen: [GameEvent] = []
      while launched[i].flown < state.tick, !launched[i].hasLanded {
        fate = Ballistics.fly(&launched[i].projectile, world: world, events: &seen)
        launched[i].flown += 1
        launched[i].hasLanded = fate != .flying
      }
      shards += seen.filter(\.isShards)
      if fate != .gone { state.projectiles.append(launched[i].projectile) }
      ownTraces.append((state.tick, launched[i].projectile.kind, launched[i].projectile.position))
    }
  }

  // MARK: Events

  /// Kinds of `foreseen` that have a place instead of a player.
  private static let impact = 0, doorGlass = -1

  private func foresee(_ e: GameEvent, _ t: UInt32) {
    if let a = e.ownAction { foreseen.append((t, a.kind, .zero)) } else if case .impact(let at, _, _, _) = e { foreseen.append((t, MatchView.impact, at)) }
    // Panes have a number, see `ownPanes`.
    if case .glassBroken(CollisionWorld.noPane, let at, _, _) = e { foreseen.append((t, MatchView.doorGlass, at)) }
    if let f = foreseen.first, f.tick &+ 180 < t { foreseen.removeAll { $0.tick &+ 120 < t } }
  }

  /// Whether the local player has seen this happen already.
  private func wasForeseen(_ e: TimedEvent) -> Bool {
    var kind = MatchView.impact, place = SIMD3<Float>(0, 0, 0), reach: Float = 0.5
    switch e.event {
    case .impact(let at, _, _, _): place = at
    case .glassBroken(CollisionWorld.noPane, let at, _, _): (kind, place, reach) = (MatchView.doorGlass, at, 1.5)
    case .glassBroken(let pane, _, _, _): return ownPanes.contains(pane)
    default:
      guard let a = e.event.ownAction, a.actor == me else { return false }
      kind = a.kind
    }
    guard let i = foreseen.firstIndex(where: { $0.kind == kind && abs(Int($0.tick) - Int(e.tick)) <= 10 && simd_distance($0.place, place) < reach }) else { return false }
    foreseen.remove(at: i)
    return true
  }

  /// Events wait until the moment they belong to is shown, except for those that the local player waits for.
  private func dueEvents() -> [GameEvent] {
    guard !events.isEmpty else { return [] }
    var out: [GameEvent] = [], rest: [TimedEvent] = []
    for e in events {
      if wasForeseen(e) { continue }
      guard Double(e.tick) <= render.time || isUrgent(e.event) else { rest.append(e); continue }
      if case .glassBroken(let pane, let at, _, _) = e.event { reveal(pane, at: at) }
      out.append(e.event)
    }
    events = rest
    return out
  }

  private func isUrgent(_ e: GameEvent) -> Bool {
    switch e {
    case .phaseChanged, .stormWarning, .stormClosing, .victory, .supplyIncoming, .supplyLanded, .containerOpened, .door: return true
    // These are shown in the present.
    case .elevator, .trainHorn: return true
    default: break
    }
    guard me != .none else { return false }
    switch e {
    case .damage(let target, let source, _, _, _, _): return target == me || source == me
    case .eliminated(let p, let by, _, _): return p == me || by == me
    case .pickup(let p, _), .armorBroken(let p), .dropped(let p, _, _): return p == me
    // The local player's own fist, or what one of its rounds has set off.
    case .glassBroken(_, let at, _, _):
      guard let p = prediction?.player, p.isAlive else { return false }
      return simd_distance(p.position, at) < 3.5 || ownTraces.contains { simd_distance($0.place, at) < 8 }
    case .explosion(let at, let kind, _), .impact(let at, _, _, let kind): return ownTraces.contains { $0.kind == kind && simd_distance($0.place, at) < 5 }
    default: return e.ownAction?.actor == me
    }
  }
}
