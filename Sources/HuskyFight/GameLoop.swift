import Foundation
import HFAudio
import HFCore
import HFNet
import HFRender
import HFSim
import HFUI
import HFWorld
import QuartzCore
import simd

/// Runs the game on its own thread, paced by the display.
/// Everything in here belongs to the game thread, apart from the methods marked as callable from anywhere.
final class GameLoop: NSObject, CAMetalDisplayLinkDelegate, @unchecked Sendable {
  let renderer: Renderer
  private let layer: CAMetalLayer
  private let input: InputState
  /// Runs a closure with the interface model on the main thread.
  let ui: @Sendable (@escaping @MainActor @Sendable (AppModel) -> Void) -> Void

  private var link: CAMetalDisplayLink?
  private var runLoop: CFRunLoop?
  /// When the last frame was shown, and when the last picture. Pictures are more if MetalFX fills in the gaps.
  private var lastTime: CFTimeInterval = 0, lastPicture: CFTimeInterval = 0
  private var lastKeepAlive: CFTimeInterval = 0
  private var clock: Double = 0
  private(set) var intervals: [Double] = []
  /// Updates that came on the wrong thread, and updates for a time that had been drawn already.
  private(set) var strays = 0, repeats = 0
  private(set) var queue = PictureQueue()
  private(set) var costs = FrameCosts()

  // Loaded once.
  private(set) var world: CampusWorld!
  private(set) var nav: NavWorld?
  private var places: PlaceFinder!
  private var scene: SceneBuilder!
  private(set) var cast: CharacterCast!
  private(set) var sound: SoundStage!
  private let hud = HUDLayer()

  // Mirrors of interface state, updated through perform().
  private(set) var settings: GameSettings
  private(set) var screen = AppModel.Screen.mainMenu

  // Playing on the local network, see GameLoop+Network.swift.
  var session: NetSession? { didSet { stayAwake() } }
  var browser: LANBrowser?
  var lanGames: [String: LANBrowser.Game] = [:]
  /// Seconds until a host takes everybody back to the lobby after a match.
  var returnIn: Float?
  private var pollClock: Float = 0

  // The running match.
  private(set) var driver: (any MatchDriver)? { didSet { stayAwake() } }
  private var activity: (any NSObjectProtocol)?
  private var mapper = InputMapper()
  private var interpolator = TickInterpolator()
  private var view = ViewCamera()
  private var cruise = CruiseCamera()
  private var accumulator: Float = 0
  /// What happened in ticks since the last frame, which shows it, and whether the mouse was clicked meanwhile.
  private var early: (events: [GameEvent], click: Bool) = ([], false)
  private var spectated: PlayerID?
  /// Seconds since the local player was knocked out. The camera stays with them for a moment before it follows somebody else.
  private var outFor: Float = 0
  private static let lingering: Float = 2.8
  /// From which side the camera looks at that place, and from how far.
  private var farewell: (yaw: Float, reach: Float)?
  private var clicked = false
  private var finishedFor: Float = 0
  private var reportedResults = false
  private var survived: Float = 0
  private var cutNextFrame = true
  private var graphicsFailed = false
  private var frame = RenderFrame()
  /// What it looks like outside right now. The host decides in a shared match.
  private var season = Season.autumn
  private var dayTime = DayTime.goldenHour

  /// Testing hooks, set through the automation socket.
  var debugCamera: CameraState?
  /// The player can be moved although one looks through the debug camera.
  var debugCameraPlays = false
  var debugEnvironment: ((inout EnvironmentState) -> Void)?
  var hideHUD = false
  /// A bot plays in place of the person at this Mac.
  var autopilot = false { didSet { pilot = nil } }
  private(set) var pilot: BotBrain?
  private var pilotEvents: [GameEvent] = []

  init(layer: CAMetalLayer, input: InputState, settings: GameSettings,
       ui: @escaping @Sendable (@escaping @MainActor @Sendable (AppModel) -> Void) -> Void) throws {
    self.layer = layer
    self.input = input
    self.settings = settings
    self.ui = ui
    renderer = try Renderer(layer: layer, settings: settings.graphics)
    renderer.interpolation = settings.graphics.frameInterpolation
    super.init()
  }

  // MARK: Lifecycle

  /// Loads everything on a background thread, then starts drawing. Callable from anywhere.
  func start() {
    let t = Thread { [self] in
      do { try load() } catch {
        log.error("loading failed: \(error)")
        let text = "The campus could not be loaded. \(error)"
        ui { $0.errorMessage = text }
        return
      }
      runLoop = CFRunLoopGetCurrent()
      let l = CAMetalDisplayLink(metalLayer: layer)
      l.delegate = self
      l.preferredFrameLatency = 2
      l.add(to: .current, forMode: .default)
      link = l
      keepRate()
      // The display link rests while the window is hidden. A match that others take part in has to go on regardless.
      let timer = Timer(timeInterval: 1.0 / 60, repeats: true) { [weak self] _ in self?.keepSharedMatchAlive() }
      RunLoop.current.add(timer, forMode: .default)
      ui { $0.loadingProgress = 1; $0.screen = .mainMenu }
      CFRunLoopRun()
      link?.invalidate()
    }
    t.name = "HuskyFight.game"
    t.qualityOfService = .userInteractive
    t.stackSize = 16 << 20
    t.start()
  }

  func stop() { if let r = runLoop { CFRunLoopStop(r) } }

  private func keepRate() {
    let fps = Float(settings.graphics.targetFPS)
    guard let link, link.preferredFrameRateRange.preferred != fps else { return }
    link.preferredFrameRateRange = CAFrameRateRange(minimum: min(fps, 60), maximum: fps, preferred: fps)
    queue.expect(1 / Double(fps))
  }

  /// Runs work on the game thread before the next frame. Callable from anywhere.
  func perform(_ work: @escaping @Sendable () -> Void) {
    guard let r = runLoop else { return }
    CFRunLoopPerformBlock(r, CFRunLoopMode.defaultMode.rawValue, work)
    CFRunLoopWakeUp(r)
  }

  private func load() throws {
    let report: @Sendable (Float, String) -> Void = { [ui] p, s in ui { $0.loadingProgress = p; $0.loadingMessage = s } }
    report(0.02, "Unlocking the buildings")
    world = try CampusWorld(root: AssetLocator.root)
    // A chunk that cannot be read is left out, and a hole in the campus must not go unnoticed.
    if !world.problems.isEmpty { log.error("the world has \(self.world.problems.count) problems, first: \(self.world.problems[0], privacy: .public)") }
    places = PlaceFinder(manifest: world.manifest, chunks: world.chunks.map(\.meta))
    scene = SceneBuilder(world: world)
    report(0.15, "Teaching the bots their way around")
    nav = try? NavWorld(world: world)
    if nav == nil { log.error("no navigation data: bots will wander") }
    report(0.3, "Dressing the students")
    cast = try CharacterCast()
    let roster = cast.roster
    ui { $0.roster = roster }
    sound = SoundStage(settings: settings)
    try renderer.loadWorld(world.manifest) { p, s in report(0.35 + 0.64 * p, s) }
  }

  // MARK: Commands from the interface. Call these through perform().

  func apply(_ s: GameSettings) {
    settings = s
    renderer.settings = s.graphics
    keepRate()
    sound.apply(s)
    updateSession()
  }

  func playInterfaceSound(_ name: String) { sound.interface(name) }

  func show(_ s: AppModel.Screen) {
    screen = s
    input.releaseAll()
  }

  func begin(_ d: any MatchDriver) {
    driver = d
    mapper = InputMapper()
    interpolator = TickInterpolator()
    interpolator.push(d.state)
    view = ViewCamera()
    cruise = CruiseCamera()
    (accumulator, spectated, outFor, finishedFor, reportedResults, survived, cutNextFrame) = (0, nil, 0, 0, false, 0, true)
    early = ([], false)
    farewell = nil
    (pilot, pilotEvents) = (nil, [])
    cast.reset()
    hud.reset()
    sound.begin(world: world)
    ui { $0.results = nil; $0.screen = .inGame }
    screen = .inGame
  }

  func startSolo(players: Int, botSkill: Float) {
    var c = MatchConfig()
    c.seed = UInt64.random(in: 1...UInt64(UInt32.max))
    c.totalPlayers = players
    c.botSkill = botSkill
    endSession()
    begin(SoloDriver(world: world, nav: nav, name: settings.playerName, skin: settings.skin, botSkins: cast.roster.map(\.id), config: c))
  }

  func leaveMatch() {
    endMatch()
    endSession()
    ui { $0.lobby = nil; $0.notice = nil; $0.screen = .mainMenu }
    screen = .mainMenu
  }

  /// Drops the match but stays in the session, if there is one.
  func endMatch() {
    if driver != nil { sound.end() }
    driver = nil
    cutNextFrame = true
  }

  /// Keeps macOS from slowing the app down or dimming the screen during a match and while others are connected, even when the window is hidden.
  private func stayAwake() {
    let busy = driver != nil || session != nil
    if busy, activity == nil {
      activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical, .idleDisplaySleepDisabled], reason: "A match is running")
    } else if !busy, let a = activity {
      ProcessInfo.processInfo.endActivity(a)
      activity = nil
    }
  }

  func spectateNext() {
    guard let s = driver?.state else { return }
    let alive = s.players.filter(\.isAlive).map(\.id)
    guard !alive.isEmpty else { return }
    let i = spectated.flatMap { alive.firstIndex(of: $0) }.map { ($0 + 1) % alive.count } ?? 0
    spectated = alive[i]
    cutNextFrame = true
  }

  // MARK: Frame

  /// Core Animation calls this on the game thread, where the link belongs. But when AppKit flushes its windows, it also deals out updates that
  /// wait for other threads, on the main thread and now and then at the very moment when the game thread draws (seen on macOS 27.2). Two threads
  /// at work on one frame ruin each other's memory and what the GPU reads, so such an update goes back to where it belongs.
  func metalDisplayLink(_: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
    if CFRunLoopGetCurrent() === runLoop { return step(update) }
    nonisolated(unsafe) let stray = update
    perform { [self] in autoreleasepool { strays += 1; step(stray) } }
  }

  /// Has macOS put the screen together itself, or show the drawables as they are. With a layer that is not quite opaque it has no other choice.
  /// Behind it the window is black, and nobody can see the difference.
  private func compose(_ on: Bool) {
    DispatchQueue.main.async { [layer] in
      CATransaction.begin()
      CATransaction.setDisableActions(true)
      layer.opacity = on ? 0.998 : 1
      CATransaction.commit()
    }
  }

  private func step(_ update: CAMetalDisplayLink.Update) {
    let now = update.targetPresentationTimestamp
    // What the main thread sent back may have been drawn already, or be late.
    if now <= lastPicture { repeats += 1; return }
    let composed = queue.composed
    queue.follow(update.drawable, target: now)
    if queue.composed != composed { compose(queue.composed) }
    // A display with half the rate that is asked for, such as many external ones, has time enough for real frames only. Every change of this
    // costs new textures and a moment without the pictures from before.
    renderer.refresh = queue.pace
    renderer.interpolation = settings.graphics.frameInterpolation && queue.pace * Double(settings.graphics.targetFPS) < 1.5
    if lastPicture != 0 { intervals.append((now - lastPicture) * 1000); if intervals.count > 600 { intervals.removeFirst(300) } }
    let passed = lastPicture == 0 ? 1.0 / 120 : min(max(now - lastPicture, 1.0 / 480), 0.1)
    lastPicture = now
    // What is ready goes out first. Every second refresh needs nothing else.
    if !renderer.showNext(to: update.drawable, at: queue.handOver(for: now)) { return moveOn(Float(passed)) }
    let dt = lastTime == 0 ? 1.0 / 120 : min(max(now - lastTime, 1.0 / 480), 0.1)
    lastTime = now
    clock += dt
    costs.begin()

    frame.time = clock
    frame.deltaTime = Float(dt)
    frame.characters.removeAll(keepingCapacity: true)
    frame.palettes.removeAll(keepingCapacity: true)
    frame.shades.removeAll(keepingCapacity: true)
    frame.props.removeAll(keepingCapacity: true)
    frame.effects.removeAll(keepingCapacity: true)
    frame.lights.removeAll(keepingCapacity: true)
    frame.hud.commands.removeAll(keepingCapacity: true)
    let scale = Float(max(layer.contentsScale, 1))
    frame.hud.size = SIMD2(Float(update.drawable.texture.width) / scale, Float(update.drawable.texture.height) / scale)
    let shared = driver?.isShared == true ? session?.lobby.settings : nil
    season = shared.flatMap { Season(rawValue: $0.season) } ?? settings.season
    dayTime = shared.flatMap { DayTime(rawValue: $0.dayTime) } ?? settings.dayTime
    frame.environment = EnvironmentState(season: season, dayTime: dayTime)
    frame.camera.cut = cutNextFrame
    (frame.damageVignette, frame.frost, frame.fade) = (0, 0, 0)
    cutNextFrame = false

    var raw = input.take()
    if driver == nil { pollLobby(Float(dt)) }
    if let d = driver { matchFrame(d, raw: &raw, dt: Float(dt), passed: Float(passed)) } else { menuFrame(dt: Float(dt)) }
    frame.menuBlur += ((screen == .inGame || screen == .skins || driver == nil ? 0 : 1) - frame.menuBlur) * damp(9, Float(dt))
    debugEnvironment?(&frame.environment)
    // Outside of a match all glass is whole again.
    renderer.setBrokenPanes(driver?.state.brokenPanes ?? [])
    if let c = debugCamera { let cut = frame.camera.cut; frame.camera = c; frame.camera.cut = cut }
    if hideHUD { frame.hud.commands.removeAll(keepingCapacity: true) }
    costs.skip()
    renderer.render(frame, to: update.drawable)
    costs.mark(.picture)
    costs.end()
    if renderer.failure != nil, !graphicsFailed {
      graphicsFailed = true
      if screen == .inGame { screen = .paused }
      let s = screen
      ui { $0.screen = s; $0.graphicsFailed = true }
    }
  }

  private var menuTurn: Float = 0

  private func menuFrame(dt: Float) {
    let cameras = world.manifest.cameras ?? []
    let stage = screen == .skins ? cameras.first { $0.name == "skins" } ?? cameras.first : cameras.first { $0.name == "menu" } ?? cameras.first
    let t = Float(clock)
    var c = CameraState()
    if let s = stage {
      c.position = s.position + right(yaw: s.yaw) * (0.25 * sin(t * 0.11))
      // On the network screens panels stand where the character does, so the camera turns until there is room for them.
      let turn: Float = screen == .lan ? 0.40 : screen == .lobby ? 0.155 : 0
      menuTurn = frame.camera.cut ? turn : menuTurn + (turn - menuTurn) * damp(3.5, dt)
      c.yaw = s.yaw + menuTurn + 0.012 * sin(t * 0.13)
      c.pitch = s.pitch + 0.006 * sin(t * 0.17)
    }
    c.fovY = radians(38)
    c.cut = frame.camera.cut
    frame.camera = c
    // The chosen character stands in front of the camera, a little to the right of the menu. On their own screen they are seen from head to toe.
    let ahead = c.position + forward(yaw: stage?.yaw ?? 0) * (screen == .skins ? 4.9 : 4.2) + right(yaw: stage?.yaw ?? 0) * (screen == .skins ? 0 : 0.95)
    let ground = world.collision.groundHeight(at: ahead) ?? ahead.y - 1.5
    // Whoever stands there gets some light of their own, as in a photo studio: warm from the front, cool along the edge from behind.
    let feet = SIMD3(ahead.x, ground, ahead.z), f = forward(yaw: c.yaw), r = right(yaw: c.yaw), dusk: Float = dayTime == .night ? 0.35 : dayTime == .goldenHour ? 1 : 0.6
    frame.lights.append(DynamicLight(position: feet - f * 2.4 - r * 1.5 + SIMD3(0, 2.3, 0), range: 6, color: SIMD3(1, 0.88, 0.75), intensity: 15 * dusk))
    frame.lights.append(DynamicLight(position: feet + f * 1.5 + r * 1.2 + SIMD3(0, 2.5, 0), range: 5, color: SIMD3(0.7, 0.85, 1), intensity: 22 * dusk))
    scene.addTrains(at: clock, camera: c.position, to: &frame)
    cast.addMenuCharacter(skin: settings.skin, at: feet, yaw: (stage?.yaw ?? 0) + .pi - (screen == .skins ? 0 : 0.25), eye: c.position, dt: dt, to: &frame)
    sound.menu(screen: screen, camera: c, settings: settings)
  }

  /// A refresh that only shows what is ready has time to spare, a new frame has not. So the rules move on here as well.
  private func moveOn(_ passed: Float) {
    guard let d = driver else { return }
    let start = CACurrentMediaTime()
    var raw = input.take()
    guard let events = rules(d, raw: &raw, passed: passed) else { return }
    early.events += events
    if raw.left { early.click = true }
    costs.add(.rules, CACurrentMediaTime() - start)
    // A tick lasts as long as two refreshes. The clock runs up to 1.5 % fast or slow until all of them are due here, a quarter of the way to
    // the next one.
    if screen != .inGame, !d.isShared { return }
    let off = accumulator - tickDuration / 4, way = off > tickDuration / 2 ? off - tickDuration : off
    accumulator -= min(max(way, -0.00025), 0.00025)
  }

  /// Takes in what the player does and runs the ticks that are due.
  /// - Parameter passed: seconds since the last refresh
  /// - Returns: what happened in them. Nil when the match is over because its host has left or ended it.
  private func rules(_ d: any MatchDriver, raw: inout InputState.Snapshot, passed: Float) -> [GameEvent]? {
    let playing = screen == .inGame, me = d.state.player(d.localID)
    if playing, me?.mode == .aboard {
      cruise.zoom(raw.scroll)
      raw.scroll = 0
    }
    var lift: (stops: [String], current: Int)?
    if case .rideElevator(_, let current, _, let stops)? = d.interaction { lift = (stops, current) }
    if playing, debugCamera == nil || debugCameraPlays { mapper.update(raw, settings: settings, aiming: me?.aiming ?? false, zoom: view.zoom, lift: lift, dt: passed) }
    // Solo matches stop while paused. Shared ones cannot.
    guard playing || d.isShared else { return [] }
    accumulator = min(accumulator + passed, tickDuration * 5)
    let events = advance(d, playing: playing)
    return driver === d ? events : nil
  }

  private func matchFrame(_ d: any MatchDriver, raw: inout InputState.Snapshot, dt: Float, passed: Float) {
    let playing = screen == .inGame, me = d.state.player(d.localID)
    costs.skip()
    guard let latest = rules(d, raw: &raw, passed: passed) else { return }
    costs.mark(.rules)
    let events = early.events + latest, click = raw.left || early.click
    early = ([], false)
    let s = d.state, alpha = accumulator / tickDuration
    if s.phase == .playing || s.phase == .airship, me?.isAlive == true { survived += dt }

    // Whom the camera follows. A click moves on to the next player.
    if me?.isAlive == false { outFor += dt }
    if playing, me?.isAlive != true, click, !clicked, me == nil || outFor > 0.9 { spectateNext() }
    clicked = click
    var viewedID = d.localID
    let lingers = me?.isAlive == false && spectated == nil && outFor < Self.lingering
    if me?.isAlive != true, !lingers {
      if let v = spectated, s.player(v)?.isAlive == true { viewedID = v } else {
        spectated = s.player(me?.eliminatedBy ?? .none)?.isAlive == true ? me!.eliminatedBy : s.players.first { $0.isAlive }?.id
        viewedID = spectated ?? d.localID
        cutNextFrame = true
      }
    }
    d.watch(viewedID == d.localID ? nil : viewedID)
    guard let viewed = s.player(viewedID) else { return }
    let local = viewedID == d.localID && viewed.isAlive
    for e in events {
      view.note(e, viewed: viewedID)
      // The flight begins with a look ahead and down at the campus.
      if case .phaseChanged(.airship) = e, local { mapper.face(yaw: yawPitch(of: s.airship.end - s.airship.start).yaw, pitch: -0.42) }
    }
    view.update(viewed, settings: settings.graphics.fieldOfView, aimZoom: Arsenal.aimZoom(viewed.activeItem.kind), dt: dt)

    let feet = interpolator.position(viewed, alpha: alpha)
    let rig = CameraRig.thirdPerson(feet: feet, state: viewed, yaw: local ? mapper.yaw : viewed.yaw, pitch: local ? mapper.pitch : viewed.pitch,
                                    shoulder: mapper.shoulder, world: world.collision)
    var c = CameraState()
    (c.position, c.yaw, c.pitch) = (rig.position, rig.yaw, rig.pitch)
    c.cut = frame.camera.cut
    view.apply(to: &c)
    let ship = SceneBuilder.airship(s, progress: interpolator.airshipProgress(alpha: alpha), time: Float(clock))
    cruise.update(aboard: viewed.mode == .aboard ? ship : nil, dt: dt)
    cruise.apply(to: &c, head: feet + SIMD3(0, 1.7, 0))
    if lingers { knockoutView(&c, feet: feet, train: me?.cause == .train) } else { farewell = nil }
    if let d = debugCamera { let cut = c.cut; c = d; c.cut = cut }
    frame.camera = c

    let indoors: Float = world.collision.isIndoors(c.position) ? 1 : 0
    frame.environment.indoors = indoors
    applyStorm(s.storm, active: s.phase == .playing || s.phase == .finished, camera: c.position)
    costs.skip()
    cast.add(s, viewed: viewedID, localYaw: local ? mapper.yaw : nil, localPitch: local ? mapper.pitch : nil, camera: c, ship: ship, events: events,
             position: { interpolator.position($0, alpha: alpha) }, world: world.collision, dt: dt, to: &frame)
    costs.mark(.people)
    for e in events {
      frame.effects += EffectMapper.effects(for: e, position: { id in s.player(id).map { interpolator.position($0, alpha: alpha) } }, muzzle: cast.muzzle)
      if case .damage(let id, _, let amount, _, _, _) = e, id == viewedID { frame.damageVignette = min(1, frame.damageVignette + amount / 50) }
    }
    scene.add(s, camera: c.position, scale: renderer.lodScale(c), time: Float(clock), alpha: alpha, airshipProgress: interpolator.airshipProgress(alpha: alpha), to: &frame)
    costs.mark(.things)

    let place = places.name(at: feet, indoors: world.collision.isIndoors(feet), dt: dt)
    sound.match(s, events: events, local: d.localID, viewed: viewedID, camera: c, season: season, dayTime: dayTime, dt: dt)
    costs.mark(.sound)
    // The results have the screen to themselves.
    if !reportedResults {
      hud.build(state: s, localID: d.localID, viewedID: viewedID, camera: c, events: events, time: clock, dt: dt, manifest: world.manifest,
                trains: world.trains, cars: scene.cars, place: place, interaction: local ? d.interaction : nil, settings: settings, mapper: mapper, stats: renderer.stats, fps: fps, into: &frame.hud)
    }
    costs.mark(.hud)

    if s.phase == .finished || me?.isAlive != true { finishedFor += dt }
    if !reportedResults, s.phase == .finished, finishedFor > 5 { report(s, me: me) }
    if s.phase == .finished { returnToLobbyLater(dt) }
  }

  /// Around whoever was just knocked out, further away with time. A train is seen from beside the track, from where it does not hide everything.
  private func knockoutView(_ c: inout CameraState, feet: SIMD3<Float>, train: Bool) {
    let head = feet + SIMD3(0, 1, 0), full: Float = train ? 8.5 : 4.8
    func free(_ yaw: Float, _ pitch: Float, _ n: Float) -> Float {
      let hit = world.collision.raycast(from: head, direction: -direction(yaw: yaw, pitch: pitch), maxDistance: n + 0.3, mask: .all.subtracting(.movers))
      return max(0.4, min(n, (hit?.distance ?? .infinity) - 0.3))
    }
    if farewell == nil {
      // The way the player looked, unless there is clearly more room elsewhere.
      var best: (yaw: Float, reach: Float) = (mapper.yaw, 0), top = -Float.infinity
      for k in 0..<16 {
        let turn = Float((k + 1) / 2) * (k % 2 == 0 ? 1 : -1) * .pi / 8, yaw = wrapAngle(mapper.yaw + turn), n = free(yaw, -0.32, full)
        let there = head - direction(yaw: yaw, pitch: -0.32) * n
        let score = n - 0.5 * abs(turn) - (world.trains.isOnTrack(there, margin: 1) ? full : 0)
        if score > top { (top, best) = (score, (yaw, n)) }
      }
      farewell = best
      if best.yaw != mapper.yaw || train { c.cut = true }
    }
    let t = train ? 1 : smoothstep01(outFor / 1.2), view = farewell!
    (c.yaw, c.pitch) = (wrapAngle(view.yaw + 0.1 * outFor), lerp(max(mapper.pitch, -0.6), -0.32, t))
    c.position = head - direction(yaw: c.yaw, pitch: c.pitch) * free(c.yaw, c.pitch, min(lerp(2.4, full, t), max(view.reach, 1)))
  }

  /// Runs the ticks that are due and returns what happened in them.
  private func advance(_ d: any MatchDriver, playing: Bool) -> [GameEvent] {
    var events: [GameEvent] = []
    while accumulator >= tickDuration {
      accumulator -= tickDuration
      pollSession()
      guard driver === d else { return [] }
      var i = mapper.take(tick: d.state.tick &+ 1)
      if !playing { i.buttons = []; i.move = SIMD2(0, 0) }
      if autopilot, playing {
        let b = pilot ?? BotBrain(seed: 7, skill: 0.6)
        pilot = b
        let tick = i.tick
        i = b.input(for: d.localID, state: d.state, events: pilotEvents, world: world, nav: nav)
        i.tick = tick
        mapper.face(yaw: i.yaw, pitch: i.pitch)
      }
      pilotEvents = d.tick(i)
      events += pilotEvents
      interpolator.push(d.state)
    }
    return events
  }

  /// In the lobby the session needs attention about as often as in a match.
  private func pollLobby(_ dt: Float) {
    guard session != nil else { return }
    pollClock += dt
    guard pollClock >= tickDuration else { return }
    pollClock = 0
    pollSession()
    _ = session?.send(PlayerInput())
  }

  /// Runs 60 times per second and only does something when the display link has stopped, for example because the window is minimised.
  private func keepSharedMatchAlive() {
    guard session != nil else { return }
    let now = CACurrentMediaTime(), hidden = now - lastTime
    guard hidden > 0.1 else { lastKeepAlive = now; return }
    let dt = Float(min(now - lastKeepAlive, 0.25))
    lastKeepAlive = now
    guard let d = driver else { return pollLobby(dt) }
    accumulator = min(accumulator + dt, 0.25)
    _ = advance(d, playing: false)
    if driver === d, d.state.phase == .finished { returnToLobbyLater(dt) }
  }

  private func applyStorm(_ storm: StormState, active: Bool, camera: SIMD3<Float>) {
    var v = StormVisual()
    v.active = active
    v.center = storm.center
    v.radius = storm.radius
    let depth = simd_distance(SIMD2(camera.x, camera.z), storm.center) - storm.radius
    v.cameraInside = active ? saturate(depth / 12) : 0
    frame.environment.storm = v
    frame.frost = v.cameraInside * 0.7
  }

  private func report(_ s: MatchState, me: PlayerState?) {
    reportedResults = true
    let winner = s.player(s.winner)
    let r = MatchResults(placement: max(1, me?.placement ?? s.players.count), totalPlayers: s.players.count, eliminations: me?.eliminations ?? 0,
                         damage: Int(me?.damageDealt ?? 0), survivedSeconds: Int(survived), winnerName: winner?.name ?? "Nobody", won: me != nil && winner?.id == me?.id)
    screen = .results
    ui { $0.results = r; $0.screen = .results }
  }

  /// Pictures that really appeared on the display.
  var fps: Double { queue.rate }

  /// Changes the local player in a match against bots, for automation.
  func testEdit(_ body: (inout PlayerState) -> Void) {
    let id = localPlayer
    testEditMatch { s in if let i = s.players.firstIndex(where: { $0.id == id }) { body(&s.players[i]) } }
    cutNextFrame = true
  }
  /// Changes the whole match, in a match against bots only.
  func testEditMatch(_ body: (inout MatchState) -> Void) {
    guard let d = driver as? SoloDriver else { return }
    d.simulation.debugEdit(body)
    interpolator.push(d.state)
  }
  func look(yaw: Float, pitch: Float) { mapper.face(yaw: yaw, pitch: pitch) }

  /// For automation.
  var currentState: MatchState? { driver?.state }
  var localPlayer: PlayerID? { driver?.localID }
}
