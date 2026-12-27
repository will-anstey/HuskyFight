import Foundation
import HFCore
import HFSim
import simd

/// Everything the in-game HUD needs for one frame.
public struct HUDContext {
  public init(state: MatchState, localID: PlayerID, viewedID: PlayerID, camera: CameraState, events: [GameEvent], time: Double, deltaTime: Float, size: SIMD2<Float>, manifest: CampusManifest, placeName: String?, interaction: Interaction?, settings: GameSettings, showMap: Bool, showScoreboard: Bool, stats: RenderStats, fps: Double, project: @escaping (SIMD3<Float>) -> SIMD2<Float>?) {
    self.state = state; self.localID = localID; self.viewedID = viewedID; self.camera = camera; self.events = events; self.time = time; self.deltaTime = deltaTime; self.size = size; self.manifest = manifest; self.placeName = placeName; self.interaction = interaction; self.settings = settings; self.showMap = showMap; self.showScoreboard = showScoreboard; self.stats = stats; self.fps = fps; self.project = project
  }

  public var state: MatchState
  /// The player on this machine.
  public var localID: PlayerID
  /// The player the camera follows. Differs from localID while spectating.
  public var viewedID: PlayerID
  public var camera: CameraState
  /// Events since the previous frame.
  public var events: [GameEvent]
  public var time: Double
  public var deltaTime: Float
  public var size: SIMD2<Float>
  public var manifest: CampusManifest
  /// Room or outdoor area the viewed player is in, for the location label.
  public var placeName: String?
  /// What the interact key would do right now, if anything.
  public var interaction: Interaction?
  public var settings: GameSettings
  public var showMap: Bool
  public var showScoreboard: Bool
  /// Set while the emote key is held, to show which key plays which emote.
  public var showEmotes = false
  /// Every car of every train, for the maps.
  public var trains: [TrainMark] = []
  /// Set while the viewed player stands on a track and a train is on its way there.
  public var trainAlarm: TrainAlarm?
  /// Spots that the player has pointed out, see MarkKeeper.
  public var marks: [HUDMark] = []
  public var stats: RenderStats
  public var fps: Double
  /// Projects a world position to screen points, or nil when it is behind the camera.
  public var project: (SIMD3<Float>) -> SIMD2<Float>?

  /// line is green, orange or commuter, as in TrainLine.
  public struct TrainMark: Sendable {
    public var line: String, position: SIMD3<Float>, yaw: Float, halfLength: Float
    public init(line: String, position: SIMD3<Float>, yaw: Float, halfLength: Float) { (self.line, self.position, self.yaw, self.halfLength) = (line, position, yaw, halfLength) }
  }

  /// from is where the train is now, seconds how long it takes to get here.
  public struct TrainAlarm: Sendable {
    public var line: String, from: SIMD3<Float>, seconds: Float
    public init(line: String, from: SIMD3<Float>, seconds: Float) { (self.line, self.from, self.seconds) = (line, from, seconds) }
  }

  public enum Interaction {
    case item(ItemStack, replacing: ItemStack?), container(LootSpotKind), door(open: Bool), leaveAirship, openGlider, supplyCrate
    /// called is true while the cab is on its way.
    case callElevator(called: Bool)
    /// Inside a cab. A tap goes to stops[next]. marked is set while the list of floors is open, which is as long as the key is held.
    case rideElevator(stops: [String], current: Int, next: Int, marked: Int?)
  }
}
