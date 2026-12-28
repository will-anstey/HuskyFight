import Foundation
import simd

// Decoded forms of the JSON metadata in Assets/. The full contract is in docs/ARCHITECTURE.md.

/// What a surface is made of, for footsteps, impacts and bullet holes.
public enum SurfaceTag: UInt8, Codable, Sendable, CaseIterable {
  case concrete = 0, brick, metal, wood, glass, grass, dirt, carpet, tile, snow, fabric, foliage, water, asphalt, plastic, flesh
  /// Slippery for everybody who does not wear skates.
  case ice
}

public struct Submesh: Codable, Sendable {
  public var material: String
  public var indexOffset: Int
  public var indexCount: Int
  public init(material: String, indexOffset: Int, indexCount: Int) {
    self.material = material; self.indexOffset = indexOffset; self.indexCount = indexCount
  }
}

/// Used while the camera is closer than maxDistance (metres, at a 70 degree vertical field of view).
public struct MeshLOD: Codable, Sendable {
  public var maxDistance: Float
  public var submeshes: [Submesh]
}

public struct CollisionBox: Codable, Sendable {
  public var center: SIMD3<Float>
  public var half: SIMD3<Float>
  public var yaw: Float
  public var surface: SurfaceTag?
}

public struct Socket: Codable, Sendable {
  public var position: SIMD3<Float>
  /// Quaternion as x, y, z, w.
  public var rotation: SIMD4<Float>
}

/// Metadata of a "mesh" file. Arrays: position, normal, uv, index; optional tangent, color, joints, weights.
public struct MeshMeta: Codable, Sendable {
  public var name: String
  public var bounds: AABB
  public var lods: [MeshLOD]
  public var collision: [CollisionBox]?
  public var sockets: [String: Socket]?
  /// Skinned meshes only: this character's own joint offsets, in skeleton order.
  public var bindTranslations: [SIMD3<Float>]?
  public var hipsHeight: Float?
}

public struct SkeletonMeta: Codable, Sendable {
  public struct Joint: Codable, Sendable {
    public var name: String
    public var parent: Int
    public var translation: SIMD3<Float>
    public var rotation: SIMD4<Float>
  }
  public var joints: [Joint]
}

public struct AnimationSetMeta: Codable, Sendable {
  public struct Marker: Codable, Sendable { public var time: Float; public var name: String }
  public struct Clip: Codable, Sendable {
    public var name: String
    public var fps: Float
    public var frames: Int
    public var loop: Bool
    /// Ground speed at which the feet do not slide, in metres per second.
    public var speed: Float?
    public var events: [Marker]?
  }
  public var clips: [Clip]
}

/// Which part of a chunk a piece of geometry belongs to.
public struct ChunkSection: Codable, Sendable {
  public enum Role: String, Codable, Sendable { case exterior, interior, terrain, backdrop }
  public var name: String
  public var role: Role
  public var floor: Int?
  public var bounds: AABB
  /// Not drawn at all when the camera is farther away than this. Interiors use roughly 60 m.
  public var drawDistance: Float?
  public var lods: [MeshLOD]
}

public struct DoorDef: Codable, Sendable {
  public enum Kind: String, Codable, Sendable { case single, double, sliding }
  public var id: Int
  public var kind: Kind
  /// Centre of the opening at floor level.
  public var position: SIMD3<Float>
  /// Direction that you face when you walk in through the door.
  public var yaw: Float
  public var width: Float
  public var height: Float
  public var prefab: String
  public var exterior: Bool
  public var section: Int?
}

public struct RoomDef: Codable, Sendable {
  public var name: String
  public var type: String
  public var floor: Int
  public var bounds: AABB
  /// Corners on the floor as x and z, for rooms that do not run along the axes.
  public var outline: [SIMD2<Float>]?

  public func contains(_ p: SIMD3<Float>) -> Bool {
    guard bounds.contains(p) else { return false }
    guard let o = outline, o.count > 2 else { return true }
    var inside = false, b = o[o.count - 1]
    for a in o {
      if (a.y > p.z) != (b.y > p.z), p.x < (b.x - a.x) * (p.z - a.y) / (b.y - a.y) + a.x { inside.toggle() }
      b = a
    }
    return inside
  }
}

public struct FloorDef: Codable, Sendable {
  public var level: Int
  public var y: Float
  public var ceiling: Float
}

/// Metadata of a "chunk" file: one building, or one tile of terrain.
public struct ChunkMeta: Codable, Sendable {
  public var id: String
  public var name: String
  public var bounds: AABB
  public var sections: [ChunkSection]
  public var prefabs: [String]
  public var doors: [DoorDef]?
  public var rooms: [RoomDef]?
  public var floors: [FloorDef]?
  public var enterable: Bool?
  public var elevators: [ElevatorDef]?
}

/// A lift. The generator leaves its shaft open from the lowest to the highest stop; the game draws cab and doors and moves them.
public struct ElevatorDef: Codable, Sendable {
  /// Counts from 0 within the chunk.
  public var id: Int
  public var name: String
  /// Middle of the cab's floor at the lowest stop.
  public var position: SIMD3<Float>
  /// Doors are on the local -Z side.
  public var yaw: Float
  /// Inside of the cab.
  public var width: Float
  public var depth: Float
  public var height: Float
  public var doorWidth: Float
  /// From the bottom to the top.
  public var stops: [ElevatorStop]
}

public struct ElevatorStop: Codable, Sendable {
  public var level: Int
  /// What the button says, for example "2" or "G".
  public var name: String
  /// World height of the floor.
  public var y: Float
  /// The door is on the local +Z side at this stop.
  public var rear: Bool?
}

public struct PointOfInterest: Codable, Sendable {
  public var name: String
  public var center: SIMD3<Float>
  public var radius: Float
  /// Relative share of good loot. 1 is average.
  public var lootTier: Float
}

/// Assets/world/campus.json
public struct CampusManifest: Codable, Sendable {
  public var name: String
  public var attribution: String
  public var playBounds: AABB
  public var stormStartRadius: Float
  public var chunks: [String]
  public var pois: [PointOfInterest]
  /// World rectangle covered by Assets/world/minimap.png, as minX, minZ, maxX, maxZ.
  public var minimapRect: SIMD4<Float>
  /// Optional signed-off camera spots for menus and screenshots.
  public var cameras: [NamedCamera]?
  public var trains: [TrainLine]?
}

/// Trains on one track. Where they are follows from the clock of the match alone.
public struct TrainLine: Codable, Sendable {
  /// green, orange or commuter.
  public var line: String
  /// For messages, for example "Green Line to Heath Street".
  public var name: String
  /// Middle between the rails, along their top, in the direction of travel. Trains appear at the first point and vanish at the last.
  public var path: [SIMD3<Float>]
  public var cars: Int
  public var mesh: String
  /// Metres.
  public var carLength: Float
  public var gap: Float
  /// Metres per second between stops.
  public var speed: Float
  /// Seconds between trains, and when the first one sets off.
  public var headway: Float
  public var offset: Float
  public var stops: [TrainStop]
}

public struct TrainStop: Codable, Sendable {
  /// Metres along the path at which the front of the train comes to rest.
  public var at: Float
  /// Seconds.
  public var dwell: Float
}

public struct NamedCamera: Codable, Sendable {
  public var name: String
  public var position: SIMD3<Float>
  public var yaw: Float
  public var pitch: Float
}

public enum LightKind: Int, Sendable { case point = 0, spot = 1, panel = 2 }

/// Row layout of the chunk array "light": position.xyz, kind, direction.xyz, range, color.rgb, intensity, size.xy, section, 0.
public struct LightDef: BitwiseCopyable, Sendable {
  public var positionKind: SIMD4<Float>
  public var directionRange: SIMD4<Float>
  public var colorIntensity: SIMD4<Float>
  public var sizeSection: SIMD4<Float>
  /// The section of the chunk that the light belongs to.
  public var section: Int { Int(sizeSection.z) }
}

/// Row values of the chunk array "loot_kind". 4 is taken by the supply crate, see ContainerState. A bed lies at its middle and faces its open side.
public enum LootSpotKind: UInt8, Sendable { case floor = 0, bin = 1, locker = 2, vending = 3, bed = 5 }

/// One row of Assets/characters/roster.json
public struct SkinDef: Codable, Sendable, Identifiable {
  public var id: String
  public var name: String
  public var subtitle: String
  public var bio: String
  /// File in Assets/characters without its extension.
  public var mesh: String
  /// Accent color as linear RGB, for menus.
  public var accent: SIMD3<Float>
  /// A way of moving that differs from walking and running: "skates".
  public var style: String?
}

/// Assets/materials/materials.json maps a material name to this.
public struct MaterialDef: Codable, Sendable {
  public var albedo: String?
  public var normal: String?
  /// Occlusion, roughness and metalness in R, G and B.
  public var orm: String?
  public var emissiveMap: String?
  public var baseColor: SIMD4<Float>?
  public var roughness: Float?
  public var metallic: Float?
  public var emissive: SIMD3<Float>?
  /// World size of one texture repeat, in metres. Architecture meshes use metric UVs.
  public var tileSize: Float?
  /// Mean linear albedo including textures, for ray-traced bounces.
  public var averageAlbedo: SIMD3<Float>?
  /// Any of: alphaTest, twoSided, glass, foliage, skin, cloth, noSnow, metricUV, water, screen, lamplit, daylit
  public var flags: [String]?
  public var surface: SurfaceTag?
}
