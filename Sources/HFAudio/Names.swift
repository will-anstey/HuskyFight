import HFCore

/// Name of a sound in `Assets/audio/bank.json`. A name that does not exist is reported once in the log and stays silent.
public struct Sound: Hashable, Sendable, ExpressibleByStringLiteral, CustomStringConvertible {
  public let name: String
  public init(_ name: String) { self.name = name }
  public init(stringLiteral name: String) { self.name = name }
  public var description: String { name }
}

/// Everything that can be held or picked up. Raw values equal `HFSim.ItemKind`, so `AudioItem(rawValue: kind.rawValue)` converts.
public enum AudioItem: UInt8, Sendable, CaseIterable {
  case none = 0
  case hockeyStick = 1, frostbite, flurry, blizzard, snowblower, slapshot, icicle, teeCannon
  case slushBomb = 20, steamCan, squeakyToy
  case icedCoffee = 30, pizzaSlice, carePackage, handWarmers
  case hoodie = 40, parka, goaliePads
  case pellets = 50, slush, pucks, icicles, shirts

  public var isRanged: Bool { (2...8).contains(rawValue) }
  public var isThrowable: Bool { (20...22).contains(rawValue) }
  public var isHealing: Bool { (30...33).contains(rawValue) }
  public var isArmor: Bool { (40...42).contains(rawValue) }
}

/// What the room around the listener sounds like.
public enum AudioRoom: Int, Sendable, CaseIterable {
  case room = 0, corridor, library, hall, gym, tunnel, arena

  /// From `RoomDef.type`, for example "lecture", "stair" or "dorm". Types that say nothing about the sound are normal rooms, or halls from
  /// 900 cubic metres on. Words match anywhere in the type, so "ice" must not be one of them: it would turn every office into a rink.
  public init(type: String, volume: Float = 0) {
    let t = type.lowercased()
    func has(_ words: String...) -> Bool { words.contains { t.contains($0) } }
    self = if has("tunnel", "platform", "garage", "subway", "station", "busway") { .tunnel }
      else if has("arena", "rink", "sports", "seating") { .arena }
      else if has("gym", "court", "pool", "track", "fitness", "dance") { .gym }
      else if has("library", "study", "reading", "stacks", "book") { .library }
      else if has("corridor", "stair", "elevator", "hallway", "passage", "vestibule") { .corridor }
      else if has("auditorium", "lecture", "atrium", "lobby", "dining", "chapel", "theater", "theatre", "hall", "cafeteria", "concourse") { .hall }
      else if has("office") { .room }
      else { volume > 900 ? .hall : .room }
  }
}

/// Raw values equal `HFUI.Season`.
public enum AudioSeason: String, Sendable { case autumn, winter, snowDay }

/// What the music does. Set it whenever you like, also every frame: only changes have an effect, and they fade.
public enum MusicState: Sendable, Equatable {
  case silence
  /// Main menu and skins.
  case menu
  /// Waiting for players, and the countdown.
  case lobby
  /// Aboard the airship and falling.
  case airship
  /// Exploring while the end is far away. Leaves long rests.
  case calm
  /// 0...1 fades in one layer after another: a pulse, running strings, brass, the full drumline.
  case tension(Float)
  /// The last circle: every layer.
  case finale
  /// Plays the stinger and the victory cue once, then falls silent.
  case victory
  /// Plays the defeat stinger once, then falls silent.
  case defeat
}

/// A sound that goes on until it is stopped. Handles are never reused.
public struct LoopHandle: Hashable, Sendable { let id: UInt64 }

/// Where the listener is. See `AudioEngine.setEnvironment`.
public struct AudioSurroundings: Sendable, Equatable {
  /// 0 under the open sky, 1 fully inside.
  public var indoors: Float = 0
  public var room = AudioRoom.room
  /// Metres to the storm's wall, negative inside the storm. Leave it at infinity when there is no storm.
  public var stormDistance = Float.infinity
  /// Metres above the ground.
  public var height: Float = 1.7
  /// Metres a second. From about 8 on the wind rushes past the ears.
  public var speed: Float = 0
  public var gliding = false
  public var season = AudioSeason.autumn
  public var night = false
  public init() {}
}
