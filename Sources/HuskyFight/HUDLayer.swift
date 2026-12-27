import Foundation
import HFCore
import HFSim
import HFUI
import HFWorld
import simd

/// Hands the HUD layout everything it needs for one frame.
final class HUDLayer {
  private let layout = HUDLayout()

  func reset() { layout.reset() }

  private var alarm: TrainSchedule.Passage?
  private var nextLook = 0.0

  /// cars are the trains as they are drawn in this frame.
  func build(state: MatchState, localID: PlayerID, viewedID: PlayerID, camera: CameraState, events: [GameEvent], time: Double, dt: Float,
             manifest: CampusManifest, trains: TrainSchedule, cars: [TrainCar], place: String?, interaction: InteractionTarget?, settings: GameSettings, mapper: InputMapper,
             stats: RenderStats, fps: Double, into list: inout HUDDrawList) {
    let me = state.player(localID)
    var c = HUDContext(state: state, localID: localID, viewedID: viewedID, camera: camera, events: events, time: time, deltaTime: dt, size: list.size,
                       manifest: manifest, placeName: place, interaction: Self.prompt(interaction, for: me, mapper), settings: settings,
                       showMap: mapper.showMap, showScoreboard: mapper.showScoreboard, stats: stats, fps: fps,
                       project: Self.projection(camera, size: list.size))
    c.showEmotes = mapper.showEmotes && me?.mode == .grounded
    // The open rail cut lies 3.1 m below the streets. Deeper means in a tunnel, where a train is no danger to anybody.
    c.trains = cars.filter { $0.position.y > -3.6 }
      .map { HUDContext.TrainMark(line: trains.lines[$0.line].line, position: $0.position, yaw: $0.yaw, halfLength: $0.halfLength) }
    c.trainAlarm = trainAlarm(state, viewedID, trains, cars, time, dt)
    layout.draw(c, into: &list)
  }

  /// Looked up ten times a second, counted down in between.
  private func trainAlarm(_ s: MatchState, _ viewed: PlayerID, _ trains: TrainSchedule, _ cars: [TrainCar], _ time: Double, _ dt: Float) -> HUDContext.TrainAlarm? {
    if time >= nextLook || time < nextLook - 1 {
      nextLook = time + 0.1
      let p = s.player(viewed)
      alarm = p?.isAlive == true && p?.mode == .grounded ? trains.nextTrain(at: p!.position, time: TrainSchedule.time(tick: s.tick), margin: 0.6) : nil
    } else { alarm?.arrives -= Double(dt) }
    guard let a = alarm, a.arrives < 8, a.speed > 1 || a.arrives > 0, let p = s.player(viewed)?.position,
          let front = cars.filter({ $0.line == a.line && $0.train == a.train }).min(by: { simd_distance_squared($0.position, p) < simd_distance_squared($1.position, p) }) else { return nil }
    return HUDContext.TrainAlarm(line: trains.lines[a.line].line, from: front.position, seconds: Float(max(a.arrives, 0)))
  }

  /// What the interact or jump key would do right now.
  private static func prompt(_ t: InteractionTarget?, for me: PlayerState?, _ mapper: InputMapper) -> HUDContext.Interaction? {
    guard let me, me.isAlive else { return nil }
    switch me.mode {
    case .aboard: return .leaveAirship
    case .skydiving: return .openGlider
    default: break
    }
    switch t {
    case .item(_, let stack, let replacing): return .item(stack, replacing: replacing)
    case .container(_, let kind): return kind == ContainerState.supplyCrate ? .supplyCrate : .container(LootSpotKind(rawValue: kind) ?? .bin)
    case .door(_, let open): return .door(open: open)
    case .callElevator(_, _, let called): return .callElevator(called: called)
    case .rideElevator(_, let current, let next, let stops): return .rideElevator(stops: stops, current: current, next: next, marked: mapper.markedFloor)
    case nil: return nil
    }
  }

  /// World position to HUD points, with the same camera basis as the renderer.
  static func projection(_ c: CameraState, size: SIMD2<Float>) -> (SIMD3<Float>) -> SIMD2<Float>? {
    let f = direction(yaw: c.yaw, pitch: c.pitch), level = right(yaw: c.yaw), up0 = simd_cross(level, f)
    let r = level * cos(c.roll) + up0 * sin(c.roll), u = simd_cross(r, f)
    let t = tan(c.fovY / 2), aspect = size.x / max(size.y, 1), eye = c.position
    return { p in
      let d = p - eye, z = simd_dot(d, f)
      guard z > 0.1 else { return nil }
      let x = simd_dot(d, r) / (z * t * aspect), y = simd_dot(d, u) / (z * t)
      return SIMD2((x * 0.5 + 0.5) * size.x, (0.5 - y * 0.5) * size.y)
    }
  }
}
