import Foundation
import simd

// Everything the game hands to the renderer for one frame. The renderer never sees the simulation.

public struct CameraState: Sendable {
  public var position = SIMD3<Float>(0, 1.7, 0)
  public var yaw: Float = 0
  public var pitch: Float = 0
  public var roll: Float = 0
  /// Vertical field of view in radians.
  public var fovY: Float = radians(60)
  public var near: Float = 0.08
  /// Set on a teleport or a camera cut so that temporal history is dropped.
  public var cut = false
  public init() {}
}

public struct StormVisual: Sendable {
  public var active = false
  public var center = SIMD2<Float>(0, 0)
  public var radius: Float = 10_000
  /// 0 when the camera is safe, rising to 1 when it is deep in the storm.
  public var cameraInside: Float = 0
  public init() {}
}

public struct EnvironmentState: Sendable {
  /// Hours, 0 to 24. The renderer derives the sun from it for Boston's latitude.
  public var timeOfDay: Float = 15.2
  public var dayOfYear: Float = 290
  public var cloudCover: Float = 0.35
  /// 0 is bare ground, 1 is a fresh snowfall on every upward surface outdoors.
  public var snowCover: Float = 0
  public var snowfall: Float = 0
  public var wetness: Float = 0
  public var wind = SIMD2<Float>(1.5, 0.6)
  /// 0 is bare branches, 1 is full leaf.
  public var foliage: Float = 1
  public var storm = StormVisual()
  /// 1 when the camera is indoors, for exposure and ambience.
  public var indoors: Float = 0
  public init() {}
}

/// A posed character. Matrices take bind-space vertices to world space.
public struct CharacterInstance: Sendable {
  public var id: UInt32
  public var skin: String
  public var paletteOffset: Int
  public var jointCount: Int
  public var bounds: AABB
  /// Below 1 the character dissolves in blowing snow (used when somebody is eliminated).
  public var visibility: Float = 1
  /// Below 1 the picture shows less of somebody who stands in the camera's way. Their shadow and their mirror image stay.
  public var presence: Float = 1
  public var hitFlash: Float = 0
  public init(id: UInt32, skin: String, paletteOffset: Int, jointCount: Int, bounds: AABB) {
    self.id = id; self.skin = skin; self.paletteOffset = paletteOffset; self.jointCount = jointCount; self.bounds = bounds
  }
}

/// Feet, shins and trunk of somebody as five capsules. They darken the ground around the feet, which are too small for the bounced light.
public struct BodyShade: Sendable {
  /// Its middle, and in w how far the shade reaches from there.
  public var bounds: SIMD4<Float>
  /// The two ends of each capsule, with its radius in w of the first.
  public var ends: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)

  public init(footL: (SIMD3<Float>, SIMD3<Float>), footR: (SIMD3<Float>, SIMD3<Float>), shinL: (SIMD3<Float>, SIMD3<Float>), shinR: (SIMD3<Float>, SIMD3<Float>),
              trunk: (SIMD3<Float>, SIMD3<Float>), middle: SIMD3<Float>) {
    func a(_ p: SIMD3<Float>, _ r: Float) -> SIMD4<Float> { SIMD4(p, r) }
    ends = (a(footL.0, 0.062), a(footL.1, 0), a(footR.0, 0.062), a(footR.1, 0), a(shinL.0, 0.07), a(shinL.1, 0), a(shinR.0, 0.07), a(shinR.1, 0), a(trunk.0, 0.18), a(trunk.1, 0))
    bounds = SIMD4(middle, 1.7)
  }

  public mutating func move(by d: SIMD3<Float>) {
    let t = SIMD4(d, 0)
    bounds += t
    ends.0 += t; ends.1 += t; ends.2 += t; ends.3 += t; ends.4 += t; ends.5 += t; ends.6 += t; ends.7 += t; ends.8 += t; ends.9 += t
  }
}

/// A moving or removable rigid object: doors, dropped items, held weapons, projectiles, the airship.
public struct PropInstance: Sendable {
  /// Stable from frame to frame, for motion vectors.
  public var id: UInt64
  public var mesh: String
  public var transform: simd_float4x4
  public var tint = SIMD4<Float>(1, 1, 1, 1)
  /// Extra emission, used for rarity glow.
  public var glow = SIMD3<Float>(0, 0, 0)
  /// Like that of a character, for what they hold.
  public var presence: Float = 1
  /// The number of its first pane of glass, for `Renderer.setBrokenPanes`. Without one its glass stays whole.
  public var firstPane: UInt32 = 1 << 30
  public init(id: UInt64, mesh: String, transform: simd_float4x4) { self.id = id; self.mesh = mesh; self.transform = transform }
}

public enum EffectKind: UInt8, Sendable, CaseIterable {
  case muzzleFlash, impact, snowBurst, explosion, smoke, tracer, puckTrail, iceShards, footstepPuff, landingPuff
  case elimination, heal, armorBreak, pickup, containerOpen, glassBreak, gliderDeploy, airshipExhaust, supplyBeacon, confetti
  /// Skates set across the way: vector is the way the skater moves, scale how hard they brake, 0 to 1.
  case skateSpray
}

/// A one-shot effect. The renderer owns its lifetime.
public struct EffectEvent: Sendable {
  public var kind: EffectKind
  public var position: SIMD3<Float>
  /// Surface normal, travel direction, or for a tracer the end point.
  public var vector: SIMD3<Float>
  public var color: SIMD3<Float>
  public var scale: Float
  public var surface: SurfaceTag
  public init(_ kind: EffectKind, at position: SIMD3<Float>, vector: SIMD3<Float> = worldUp, color: SIMD3<Float> = SIMD3(1, 1, 1),
              scale: Float = 1, surface: SurfaceTag = .concrete) {
    self.kind = kind; self.position = position; self.vector = vector; self.color = color; self.scale = scale; self.surface = surface
  }
}

public struct DynamicLight: Sendable {
  public var position: SIMD3<Float>
  public var range: Float
  public var color: SIMD3<Float>
  public var intensity: Float
  public init(position: SIMD3<Float>, range: Float, color: SIMD3<Float>, intensity: Float) {
    self.position = position; self.range = range; self.color = color; self.intensity = intensity
  }
}

public struct RenderFrame: Sendable {
  public var time: Double = 0
  public var deltaTime: Float = 1 / 120
  public var camera = CameraState()
  public var environment = EnvironmentState()
  public var characters: [CharacterInstance] = []
  /// Skinning matrices for all characters, indexed by paletteOffset.
  public var palettes: [simd_float4x4] = []
  public var shades: [BodyShade] = []
  public var props: [PropInstance] = []
  public var effects: [EffectEvent] = []
  public var lights: [DynamicLight] = []
  public var hud = HUDDrawList()
  /// Full-screen effects: red vignette on damage, frost in the storm, blur behind menus.
  public var damageVignette: Float = 0
  public var frost: Float = 0
  public var menuBlur: Float = 0
  public var fade: Float = 0
  public init() {}
}

public enum UpscalerMode: String, Codable, Sendable, CaseIterable { case temporal, native }

public struct GraphicsSettings: Codable, Sendable, Equatable {
  public var upscaler: UpscalerMode = .temporal
  /// Output pixels per internal pixel along one axis, 1 to 3. With dynamicResolution this is the starting point.
  public var upscaleFactor: Float = 2
  public var dynamicResolution = true
  public var targetFPS = 120
  /// Draws a picture between every two frames where the GPU cannot fill each refresh of the display by itself.
  public var frameInterpolation = true
  public var rtShadows = true
  public var rtGlobalIllumination = true
  public var rtReflections = true
  public var volumetrics = true
  public var hdr = true
  public var fieldOfView: Float = 70
  public var motionBlur = false
  public var viewDistance: Float = 1
  public init() {}

  /// Fields that are missing or no longer valid keep their defaults, so that an update does not reset everything.
  public init(from decoder: any Decoder) throws {
    self.init()
    let c = try decoder.container(keyedBy: CodingKeys.self)
    func read<T: Decodable>(_ key: CodingKeys, _ value: inout T) { if let v = try? c.decode(T.self, forKey: key) { value = v } }
    read(.upscaler, &upscaler); read(.upscaleFactor, &upscaleFactor); read(.dynamicResolution, &dynamicResolution); read(.targetFPS, &targetFPS)
    read(.frameInterpolation, &frameInterpolation); read(.rtShadows, &rtShadows); read(.rtGlobalIllumination, &rtGlobalIllumination)
    read(.rtReflections, &rtReflections); read(.volumetrics, &volumetrics); read(.hdr, &hdr); read(.fieldOfView, &fieldOfView)
    read(.motionBlur, &motionBlur); read(.viewDistance, &viewDistance)
  }
}

/// Filled in by the renderer after each frame.
public struct RenderStats: Codable, Sendable {
  public var gpuMilliseconds: Double = 0
  public var cpuEncodeMilliseconds: Double = 0
  public var internalWidth = 0
  public var internalHeight = 0
  public var outputWidth = 0
  public var outputHeight = 0
  public var visibleInstances = 0
  /// Things and people that the game handed over with the last frame. There is room for SceneStore.maxDynamic.
  public var movingInstances = 0
  public var visibleTriangles = 0
  /// How often the picture had to start without its history: at camera cuts, and when a frame was lost.
  public var resets = 0
  public var passMilliseconds: [String: Double] = [:]
  public init() {}
}
