import Foundation
import HFAudio
import HFCore
import HFSim
import HFUI
import HFWorld
import simd

/// Owns the audio engine. Without one, for example because the sounds are missing, the game goes on silently.
final class SoundStage {
  private let audio: AudioEngine?
  private var current: MatchSound?

  init(settings: GameSettings) {
    do { audio = try AudioEngine(folder: AssetLocator.asset("audio")) } catch {
      log.error("no sound: \(error)")
      audio = nil
    }
    apply(settings)
    audio?.start()
  }

  func apply(_ s: GameSettings) { audio?.setVolumes(master: s.masterVolume, music: s.musicVolume, effects: s.effectsVolume) }
  func interface(_ name: String) { audio?.playUI(name) }

  func begin(world: CampusWorld) {
    audio?.cancelAll()
    current = audio.map { MatchSound(audio: $0, world: world) }
  }

  func end() {
    current = nil
    audio?.cancelAll()
    audio?.setOccluder(nil)
  }

  func menu(screen: AppModel.Screen, camera c: CameraState, settings s: GameSettings) {
    guard let audio else { return }
    audio.setListener(position: c.position, yaw: c.yaw, pitch: c.pitch)
    audio.setEnvironment(indoors: 0, season: s.season.rawValue, night: s.dayTime == .night)
    audio.setMusic(screen == .lobby ? .lobby : .menu)
  }

  func match(_ s: MatchState, events: [GameEvent], local: PlayerID, viewed: PlayerID, camera: CameraState, season: Season, dayTime: DayTime, dt: Float) {
    current?.frame(s, events: events, local: local, viewed: viewed, camera: camera, season: season.rawValue, night: dayTime == .night, dt: dt)
  }

  /// For automation.
  var summary: String {
    guard let s = audio?.statistics else { return "silent" }
    return String(format: "voices %d load %.3f running %@ binaural %@ memory %.1f MB", s.voices, s.load, s.running ? "yes" : "no", s.binaural ? "yes" : "no", Double(s.memory) / 1e6)
  }
}
