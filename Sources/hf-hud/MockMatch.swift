import Foundation
import HFCore
import HFSim
import HFUI
import simd

/// Rich, repeatable match states for every part of the HUD.
enum MockMatch {
  static let states = ["combat", "looting", "storm", "airship", "glide", "map", "airshipMap", "spectate", "victory", "defeat", "scoreboard", "reload", "healing", "empty", "sniper", "countdown", "door", "emotes", "marks"]

  static let names = [
    "Merge Conflict", "On Rounds", "Peer Reviewed", "Load Bearing", "Elevator Pitch", "Final Crit", "Primary Source", "Second Shift", "Moot Point", "Coast to Coast",
    "8am Lab", "Bouvé Bouncer", "Snell Yeah", "Ctrl Alt Defeat", "Co-op Carl", "Iced Coffee Ida", "Green Line Greta", "Decaf Dan", "Quad God", "Husky Hugo",
    "Tunnel Rat", "Syllabus Sam", "Ruggles Ray", "Huntington Hank", "Matty’s Ghost", "Late Pass Lee", "Beanpot Ben", "Curry Queen", "Squashbuster", "Library Lurker",
    "Overcast Otto", "Finals Fiona", "Thesis Theo", "Blue Light Bea", "Dorm Dorothea", "Parking Ticket Pete", "Pom-Pom Pat", "Shovel Shelly", "Wi-Fi Willa",
  ]

  /// The contexts of a second and a half of play, to run in order.
  static func scene(_ name: String, size: SIMD2<Float>, campus: CampusManifest, settings base: GameSettings) throws -> [HUDContext] {
    var s = MatchState()
    s.phase = .playing
    var random = SeededRandom(seed: 11)
    let me = PlayerID(rawValue: 0)
    for i in 0..<40 {
      var p = PlayerState(id: PlayerID(rawValue: UInt16(i)), name: i == 0 ? "Frosty Phil" : names[(i - 1) % names.count], skin: "husky", isBot: i > 3)
      p.mode = .grounded
      p.position = SIMD3(random.float(-300, 300), 0, random.float(-300, 300))
      p.eliminations = i % 7 == 0 ? random.int(5) : random.int(3)
      p.damageDealt = Float(p.eliminations) * 90 + random.float(0, 160)
      s.players.append(p)
    }
    for (rank, i) in [38, 5, 17, 24, 31, 9, 12, 20, 33, 36, 7].enumerated() { s.players[i].mode = .eliminated; s.players[i].placement = 40 - rank }
    s.players[0].eliminations = 3
    s.players[0].damageDealt = 418
    s.players[0].position = SIMD3(70, 0.2, -6)
    s.players[0].yaw = radians(318)
    s.players[0].health = 87
    s.players[0].armor = 62
    s.players[0].armorKind = .parka
    s.players[0].spread = 0.022
    s.players[0].slots = [
      ItemStack(.flurry, rarity: .junior, loaded: 24), ItemStack(.snowblower, rarity: .senior, loaded: 5), ItemStack(.icicle, rarity: .legend, loaded: 4),
      ItemStack(.icedCoffee, rarity: .sophomore, count: 3), ItemStack(.slushBomb, rarity: .freshman, count: 2),
    ]
    s.players[0].reserve = [96, 40, 6, 11, 2]
    s.storm.stage = 3
    s.storm.center = SIMD2(20, 30)
    s.storm.radius = 260
    s.storm.nextCenter = SIMD2(-40, -70)
    s.storm.nextRadius = 120
    s.storm.timer = 84
    s.storm.duration = 120
    s.storm.damagePerSecond = 2

    var camera = CameraState()
    camera.yaw = radians(318)
    camera.position = SIMD3(70, 1.9, -4)
    camera.fovY = radians(62)
    var settings = base
    var viewed = me, events: [GameEvent] = [], place: String? = "Centennial Common", interaction: HUDContext.Interaction?, map = false, board = false, emotes = false, marks: [HUDMark] = []
    var stats = RenderStats()
    stats.gpuMilliseconds = 6.84; stats.cpuEncodeMilliseconds = 2.21; stats.internalWidth = 1512; stats.internalHeight = 982; stats.outputWidth = 3024; stats.outputHeight = 1964; stats.visibleTriangles = 2_140_000
    let enemy = SIMD3<Float>(62, 1.3, -18)
    func out(_ i: Int, by: Int, _ kind: ItemKind) -> GameEvent { .eliminated(player: PlayerID(rawValue: UInt16(i)), by: by < 0 ? .none : PlayerID(rawValue: UInt16(by)), kind: kind, placement: 30) }
    var before: [GameEvent] = [], late: [GameEvent] = []

    switch name {
    case "combat":
      settings.showStats = true
      s.players[1].position = SIMD3(40, 0, 8)
      before = [out(9, by: 14, .teeCannon), out(24, by: 6, .blizzard), out(33, by: -1, .none), out(12, by: 0, .flurry)]
      late = [
        .damage(target: PlayerID(rawValue: 2), source: me, amount: 32, armorHit: false, headshot: true, position: enemy),
        .damage(target: PlayerID(rawValue: 4), source: me, amount: 15, armorHit: true, headshot: false, position: enemy + SIMD3(-3, 0, -4)),
        .armorBroken(player: PlayerID(rawValue: 4)),
        .damage(target: me, source: PlayerID(rawValue: 1), amount: 24, armorHit: true, headshot: false, position: s.players[0].position),
        .pickup(player: me, stack: ItemStack(.pellets, count: 30)), .pickup(player: me, stack: ItemStack(.icedCoffee, rarity: .sophomore)),
      ]
    case "looting":
      place = "Snell Library"
      s.players[0].slots[1] = ItemStack(.frostbite, rarity: .freshman, loaded: 3)
      s.players[0].activeSlot = 1
      s.players[0].armor = 25
      s.players[0].spread = 0.008
      interaction = .item(ItemStack(.blizzard, rarity: .senior, loaded: 28), replacing: ItemStack(.frostbite, rarity: .freshman, loaded: 3))
      before = [.supplyIncoming(id: 900, position: SIMD3(100, 180, 60))]
      late = [.pickup(player: me, stack: ItemStack(.slush, count: 45))]
    case "marks", "map":
      map = name == "map"
      place = "Krentzman Quad"
      s.players[0].reserve[0] = 0
      func mark(_ x: Float, _ y: Float, _ z: Float, _ k: HUDMark.Kind) -> HUDMark { var m = HUDMark(position: SIMD3(x, y, z), kind: k); m.age = 2; return m }
      marks = [mark(-60, 0, -120, .place), mark(56, 0, -30, .item(ItemStack(.slapshot, rarity: .legend, loaded: 8))), mark(20, 0, -62, .danger)]
      var crate = ContainerState(id: 900, kind: ContainerState.supplyCrate, position: SIMD3(-10, 38, -160), yaw: 0)
      crate.fallSpeed = 4
      s.containers = [crate]
      interaction = map ? nil : .item(ItemStack(.pellets, count: 32), replacing: nil)
      before = [.supplyIncoming(id: 900, position: SIMD3(-10, 0, -160))]
    case "emotes":
      emotes = true
      place = "Krentzman Quad"
    case "storm":
      place = "Huntington Avenue"
      s.players[0].position = SIMD3(330, 0, -90)
      s.players[0].health = 24
      s.players[0].armor = 0
      s.players[0].inStorm = true
      s.players[0].activeSlot = 2
      s.players[0].spread = 0.004
      s.storm.closing = true
      s.storm.timer = 17
      s.storm.duration = 45
      late = [.damage(target: me, source: .none, amount: 2, armorHit: false, headshot: false, position: s.players[0].position)]
    case "airship", "glide", "airshipMap":
      s.phase = .airship
      s.phaseDuration = 45
      s.phaseTime = 23
      s.airship.active = true
      s.airship.start = SIMD3(-430, 210, 330)
      s.airship.end = SIMD3(380, 210, -400)
      s.airship.progress = 0.52
      s.storm = StormState()
      for i in s.players.indices { s.players[i].mode = i % 3 == 0 ? .aboard : .skydiving; s.players[i].eliminations = 0; s.players[i].damageDealt = 0 }
      s.players[0].slots = [ItemStack](repeating: .empty, count: 5)
      s.players[0].armor = 0
      s.players[0].health = 100
      s.players[0].eliminations = 0
      s.players[0].position = s.airship.position
      place = nil
      if name == "glide" {
        s.players[0].mode = .skydiving
        s.players[0].position = SIMD3(30, 87, -40)
        s.players[0].velocity = SIMD3(6, -23, 3)
        interaction = .openGlider
      } else { s.players[0].mode = .aboard; interaction = .leaveAirship }
      map = name == "airshipMap"
    case "scoreboard": board = true
    case "spectate":
      s.players[0].mode = .eliminated
      s.players[0].placement = 17
      s.players[0].eliminatedBy = PlayerID(rawValue: 14)
      viewed = PlayerID(rawValue: 14)
      s.players[14].position = SIMD3(10, 0, -40)
      s.players[14].slots = [ItemStack(.blizzard, rarity: .legend, loaded: 7), ItemStack(.slapshot, rarity: .junior, loaded: 2), .empty, ItemStack(.pizzaSlice, count: 2), .empty]
      s.players[14].reserve = [30, 58, 4, 0, 0]
      s.players[14].armor = 100
      s.players[14].eliminations = 6
      before = [out(0, by: 14, .blizzard)]
    case "victory", "defeat":
      if name == "victory" {
        s.phase = .finished
        s.winner = me
        for i in 1..<40 { s.players[i].mode = .eliminated }
        s.players[0].eliminations = 9
        s.players[0].damageDealt = 1184
      } else {
        s.players[0].mode = .eliminated
        s.players[0].placement = 12
        s.players[0].cause = .player
        s.players[0].eliminatedBy = PlayerID(rawValue: 14)
        for i in 1..<30 where i != 14 { s.players[i].mode = .eliminated }
        late = [out(0, by: 14, .slapshot)]
      }
    case "reload":
      s.players[0].activeSlot = 1
      s.players[0].slots[1].loaded = 1
      s.players[0].action = .reloading
      s.players[0].actionDuration = 2.4
      s.players[0].actionRemaining = 0.9
      s.players[0].spread = 0.05
      s.storm.timer = 7
    case "healing":
      s.players[0].activeSlot = 3
      s.players[0].health = 43
      s.players[0].armor = 0
      s.players[0].action = .using
      s.players[0].actionDuration = 3
      s.players[0].actionRemaining = 1.35
    case "empty":
      s.players[0].slots = [ItemStack(.frostbite, rarity: .sophomore, loaded: 0), .empty, .empty, .empty, .empty]
      s.players[0].armor = 0
      s.players[0].spread = 0.012
      interaction = .container(.vending)
    case "sniper":
      s.players[0].activeSlot = 2
      s.players[0].aiming = true
      s.players[0].spread = 0.001
      late = [.damage(target: PlayerID(rawValue: 2), source: me, amount: 118, armorHit: false, headshot: true, position: enemy), out(2, by: 0, .icicle)]
    case "countdown":
      s.phase = .countdown
      s.phaseDuration = 8
      s.phaseTime = 4.7
      s.storm = StormState()
      for i in s.players.indices { s.players[i].mode = .grounded; s.players[i].eliminations = 0 }
      s.players[0].slots = [ItemStack](repeating: .empty, count: 5)
      s.players[0].armor = 0
      s.players[0].health = 100
      place = "Krentzman Quad"
    case "door":
      s.players[0].slots[0] = .empty
      s.players[0].slots[1] = ItemStack(.slapshot, rarity: .junior, loaded: 3)
      s.players[0].activeSlot = 1
      interaction = .door(open: false)
    default: throw ToolError("unknown HUD state \(name); one of: \(states.joined(separator: " "))")
    }

    let view = simd_float4x4.lookAt(eye: camera.position, direction: direction(yaw: camera.yaw, pitch: -0.03))
    let aspect = size.x / size.y, f = 1 / tan(camera.fovY / 2)
    let project: (SIMD3<Float>) -> SIMD2<Float>? = { w in
      let v = view.transformPoint(w)
      guard v.z < -0.1 else { return nil }
      return SIMD2(v.x / -v.z * f / aspect * 0.5 + 0.5, 0.5 - v.y / -v.z * f * 0.5) * size
    }
    // A second and a half of frames, so that fades, trails and pops are caught part way.
    var out: [HUDContext] = []
    let frames = 150
    for i in 0..<frames {
      if i == 20 { events = before } else if i == frames - 9 { events = late } else { events = [] }
      var now = s
      if name == "combat", i < frames - 9 { now.players[0].health = 100 }
      var context = HUDContext(
        state: now, localID: me, viewedID: viewed, camera: camera, events: events, time: 100 + Double(i) / 90, deltaTime: 1 / 90, size: size, manifest: campus, placeName: place,
        interaction: interaction, settings: settings, showMap: map, showScoreboard: board, stats: stats, fps: 119.6, project: project)
      context.showEmotes = emotes
      context.marks = marks
      out.append(context)
    }
    return out
  }
}
