import Foundation
import HFCore

/// Everything a key can be bound to. Values are macOS virtual key codes.
public enum GameAction: String, Codable, CaseIterable, Sendable {
  case forward, back, left, right, jump, crouch, sprint, reload, interact, drop, melee, emote
  case slot1, slot2, slot3, slot4, slot5, map, swapShoulder, scoreboard, mark

  public var title: String {
    switch self {
    case .forward: "Move forward"
    case .back: "Move back"
    case .left: "Strafe left"
    case .right: "Strafe right"
    case .jump: "Jump / leave airship / glider"
    case .crouch: "Crouch"
    case .sprint: "Sprint"
    case .reload: "Reload"
    case .interact: "Interact / pick up"
    case .drop: "Drop item"
    case .melee: "Melee"
    case .emote: "Emote"
    case .slot1: "Slot 1"
    case .slot2: "Slot 2"
    case .slot3: "Slot 3"
    case .slot4: "Slot 4"
    case .slot5: "Slot 5"
    case .map: "Campus map"
    case .swapShoulder: "Swap shoulder"
    case .scoreboard: "Scoreboard"
    case .mark: "Mark a spot"
    }
  }

  public static let defaults: [GameAction: UInt16] = [
    .forward: 13, .back: 1, .left: 0, .right: 2, .jump: 49, .crouch: 8, .sprint: 56, .reload: 15, .interact: 14,
    .drop: 5, .melee: 3, .emote: 11, .slot1: 18, .slot2: 19, .slot3: 20, .slot4: 21, .slot5: 23, .map: 46,
    .swapShoulder: 7, .scoreboard: 48, .mark: 12,
  ]
}

public enum Season: String, Codable, CaseIterable, Sendable { case autumn, winter, snowDay }
public enum DayTime: String, Codable, CaseIterable, Sendable { case morning, afternoon, goldenHour, night }
/// Crosshair colours that stay visible on snow and at night.
public enum CrosshairTint: String, Codable, CaseIterable, Sendable { case snow, ice, amber, mint, rose }

public struct GameSettings: Codable, Sendable, Equatable {
  public init() {}

  public var playerName = "Husky"
  public var skin = "husky"
  public var graphics = GraphicsSettings()
  public var bindings = GameAction.defaults
  public var mouseSensitivity: Float = 1
  /// Multiplies mouseSensitivity while aiming.
  public var aimSensitivity: Float = 0.6
  public var invertY = false
  public var toggleCrouch = false
  public var toggleAim = false
  public var masterVolume: Float = 0.8
  public var musicVolume: Float = 0.5
  public var effectsVolume: Float = 1
  public var season = Season.autumn
  public var dayTime = DayTime.goldenHour
  public var hudScale: Float = 1
  public var showStats = false
  public var startFullScreen = true
  public var damageNumbers = true
  /// Turns the minimap with the player. Off keeps north up.
  public var rotateMinimap = true
  public var crosshair = CrosshairTint.snow
  /// Less movement in the interface. The menus also follow the system's Reduce Motion setting.
  public var reduceMotion = false
  /// Last choices for a match against bots, also used for hosting.
  public var matchPlayers = 40
  public var botSkill: Float = 0.5

  /// Fields that are missing or no longer valid keep their defaults, so that an update does not reset everything.
  public init(from decoder: any Decoder) throws {
    self.init()
    let c = try decoder.container(keyedBy: CodingKeys.self)
    func read<T: Decodable>(_ key: CodingKeys, _ value: inout T) { if let v = try? c.decode(T.self, forKey: key) { value = v } }
    read(.playerName, &playerName); read(.skin, &skin); read(.graphics, &graphics); read(.bindings, &bindings)
    read(.mouseSensitivity, &mouseSensitivity); read(.aimSensitivity, &aimSensitivity); read(.invertY, &invertY)
    read(.toggleCrouch, &toggleCrouch); read(.toggleAim, &toggleAim)
    read(.masterVolume, &masterVolume); read(.musicVolume, &musicVolume); read(.effectsVolume, &effectsVolume)
    read(.season, &season); read(.dayTime, &dayTime); read(.hudScale, &hudScale); read(.showStats, &showStats)
    read(.startFullScreen, &startFullScreen); read(.damageNumbers, &damageNumbers); read(.rotateMinimap, &rotateMinimap)
    read(.crosshair, &crosshair); read(.reduceMotion, &reduceMotion); read(.matchPlayers, &matchPlayers); read(.botSkill, &botSkill)
  }

  private static let url = AssetLocator.support.appending(path: "settings.json")

  /// Falls back to defaults if the file is missing or from an incompatible version.
  public static func load() -> GameSettings {
    guard let d = try? Data(contentsOf: url), var s = try? JSONDecoder().decode(GameSettings.self, from: d) else { return GameSettings() }
    for (a, k) in GameAction.defaults where s.bindings[a] == nil { s.bindings[a] = k }
    return s
  }

  public func save() {
    do { try JSONEncoder().encode(self).write(to: Self.url, options: .atomic) } catch { log.error("could not save settings: \(error)") }
  }
}
