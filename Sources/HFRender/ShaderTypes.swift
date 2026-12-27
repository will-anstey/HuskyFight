import HFCore
import Metal
import simd

// Mirrors of the structs in Shaders/Common.metal and the pass headers. Renderer.init compares the sizes with the compiled shaders.

typealias Float4x4 = simd_float4x4
typealias Rows = (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)

struct FrameUniforms {
  struct Flags: OptionSet {
    var rawValue: UInt32
    static let shadows = Flags(rawValue: 1), globalIllumination = Flags(rawValue: 2), reflections = Flags(rawValue: 4), cut = Flags(rawValue: 8)
    static let volumetrics = Flags(rawValue: 16), skyMap = Flags(rawValue: 32), lights = Flags(rawValue: 64)
  }

  var viewProj = matrix_identity_float4x4
  var prevViewProj = matrix_identity_float4x4
  var view = matrix_identity_float4x4
  var rayX = SIMD4<Float>(), rayY = SIMD4<Float>(), rayZ = SIMD4<Float>()
  var prevRayX = SIMD4<Float>(), prevRayY = SIMD4<Float>(), prevRayZ = SIMD4<Float>()
  var camera = SIMD4<Float>()
  var prevCamera = SIMD4<Float>()
  var frustum: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) = (.zero, .zero, .zero, .zero)
  var sunDirection = SIMD4<Float>(0, 1, 0, 0.99999)
  var sunColor = SIMD4<Float>()
  var skyAmbient: SkyHarmonics = .init()
  var wind = SIMD4<Float>()
  var storm = SIMD4<Float>()
  var openSkyMap = SIMD4<Float>()
  var lightGridOrigin = SIMD4<Float>()
  var lightGridSize = SIMD4<UInt32>()
  var renderSize = SIMD2<Float>(), invRenderSize = SIMD2<Float>()
  var prevRenderSize = SIMD2<Float>(), invPrevRenderSize = SIMD2<Float>()
  var textureSize = SIMD2<Float>(), invTextureSize = SIMD2<Float>()
  var outputSize = SIMD2<Float>(), invOutputSize = SIMD2<Float>()
  var jitter = SIMD2<Float>(), prevJitter = SIMD2<Float>()
  var snowCover: Float = 0, snowfall: Float = 0, wetness: Float = 0, foliage: Float = 1
  var time: Float = 0, deltaTime: Float = 0, indoors: Float = 0, cloudCover: Float = 0
  var frameIndex: UInt32 = 0, flags: Flags = [], dynamicLightCount: UInt32 = 0, instanceCount: UInt32 = 0
  var lodScale: Float = 1, mipBias: Float = 0, fogDensity: Float = 0, fogHeight: Float = 60
  var fogColor = SIMD4<Float>()
  /// Projection scale xy, mips of the occlusion pyramid, roughness above which reflections are not traced.
  var lens = SIMD4<Float>()
  /// Cells of the light cache that are updated in this frame, more or less. The rest is free.
  var effort = SIMD4<Float>()
}

/// Second-order spherical harmonics of the sky's irradiance / pi. See skyIrradiance in Common.metal for the basis.
struct SkyHarmonics {
  var c: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) =
    (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
}

struct VertexAttributes { var normal: UInt32 = 0, tangent: UInt32 = 0, u: Float = 0, v: Float = 0, color: UInt32 = 0 }

struct MeshletGPU {
  var center: (Float, Float, Float) = (0, 0, 0)
  var radius: Float = 0
  var cone: SIMD4<Int8> = SIMD4(0, 0, 0, 127)
  var vertexStart: UInt32 = 0
  var triangleStart: UInt32 = 0
  var vertexCount: UInt8 = 0, triangleCount: UInt8 = 0
  var material: UInt16 = 0
}

enum GeometryClass: Int, CaseIterable { case opaque = 0, alpha = 1, glass = 2 }

struct LodGPU {
  var maxDistance: Float = 0
  var start: (UInt32, UInt32, UInt32) = (0, 0, 0)
  var count: (UInt32, UInt32, UInt32) = (0, 0, 0)
  var rtGeometry: (UInt32, UInt32, UInt32) = (0, 0, 0)
  var vertexStart: UInt32 = 0, vertexCount: UInt32 = 0
  var blas: (UInt64, UInt64, UInt64) = (0, 0, 0)
}

struct MeshGPU {
  var positions: UInt64 = 0, attributes: UInt64 = 0, indices: UInt64 = 0
  var meshlets: UInt64 = 0, meshletVertices: UInt64 = 0, meshletTriangles: UInt64 = 0
  var boundsMin: (Float, Float, Float) = (0, 0, 0)
  var lodCount: UInt32 = 0
  var boundsMax: (Float, Float, Float) = (0, 0, 0)
  var flags: UInt32 = 0
  var lods: (LodGPU, LodGPU, LodGPU, LodGPU) = (LodGPU(), LodGPU(), LodGPU(), LodGPU())
  var rayTurn = SIMD2<Float>(1, 0)
  var indexCount: UInt32 = 0, pad: UInt32 = 0
}

struct InstanceGPU {
  static let outdoor: UInt32 = 1, moving: UInt32 = 2, skinned: UInt32 = 4, world: UInt32 = 8
  /// Not part of a chunk, but its glass is numbered as well. vertexStart is the first number then.
  static let panes: UInt32 = 16
  /// In the camera's way: a visibility below 255 lets the picture see through it, and 0 leaves only shadow and mirror image.
  static let thin: UInt32 = 32
  static let lodShift: UInt32 = 8, visibilityShift: UInt32 = 16
  static func thinned(to presence: Float) -> UInt32 { thin | UInt32(min(max(presence, 0), 1) * 255) << visibilityShift }

  var rows: Rows = (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0))
  var prevRows: Rows = (SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0))
  var mesh: UInt32 = 0
  var flags: UInt32 = 255 << InstanceGPU.visibilityShift
  var tint: UInt32 = 0xffff_ffff
  var vertexStart: UInt32 = 0
  var blas: UInt64 = 0
  var glow: (Float16, Float16, Float16) = (0, 0, 0)
  var hitFlash: Float16 = 0
}

struct RTGeometry { var indexStart: UInt32 = 0, material: UInt32 = 0 }

struct MaterialGPU {
  struct Flags: OptionSet {
    var rawValue: UInt32
    static let alphaTest = Flags(rawValue: 1), twoSided = Flags(rawValue: 2), glass = Flags(rawValue: 4), foliage = Flags(rawValue: 8)
    static let skin = Flags(rawValue: 16), cloth = Flags(rawValue: 32), noSnow = Flags(rawValue: 64), water = Flags(rawValue: 128)
    static let light = Flags(rawValue: 256), normalMap = Flags(rawValue: 512), ormMap = Flags(rawValue: 1024), albedoMap = Flags(rawValue: 2048)
    static let emissiveMap = Flags(rawValue: 4096), frosted = Flags(rawValue: 8192), seasonal = Flags(rawValue: 16384), metric = Flags(rawValue: 32768)
    /// Glass of any kind: in chunks, and in props with panes, its vertex colour is the number of its pane.
    static let pane = Flags(rawValue: 65536)
    /// Lit by lamps that travel with it. Their light lies in the green of its vertex colours, `emissive` is what 1 means.
    static let lamplit = Flags(rawValue: 131072)
    /// Milky glass in a roof. `emissive` is the share of the daylight that comes through it, so it is dark at night.
    static let daylit = Flags(rawValue: 262144)
    /// Not read by the shaders: the average colour still has to be measured on the GPU.
    static let measure = Flags(rawValue: 1 << 31)
  }

  var albedo: UInt64 = 0, normal: UInt64 = 0, orm: UInt64 = 0, emissiveMap: UInt64 = 0
  var baseColor = SIMD4<Float>(1, 1, 1, 1)
  var emissive: (Float, Float, Float) = (0, 0, 0)
  var roughness: Float = 1
  var averageAlbedo: (Float, Float, Float) = (0.5, 0.5, 0.5)
  var metallic: Float = 0
  var uvScale: Float = 1
  var flags: Flags = []
  var alphaCutoff: Float = 0.5
  var pad: Float = 0
}

struct LightGPU {
  var position: (Float, Float, Float) = (0, 0, 0)
  var kind: UInt32 = 0
  var direction: (Float, Float, Float) = (0, -1, 0)
  var range: Float = 0
  var color: (Float, Float, Float) = (0, 0, 0)
  var radius: Float = 0.05
  var tangent: (Float, Float, Float) = (1, 0, 0)
  var size: SIMD2<Float16> = SIMD2(0, 0)
}

struct SceneGPU {
  var meshes: UInt64 = 0, instances: UInt64 = 0, materials: UInt64 = 0, rtGeometries: UInt64 = 0
  var lights: UInt64 = 0, lightGrid: UInt64 = 0, lightIndices: UInt64 = 0
  var skinnedPositions: UInt64 = 0, skinnedPrevPositions: UInt64 = 0, skinnedFrames: UInt64 = 0
  var tlas = MTLResourceID()
  var openSky = MTLResourceID(), sky = MTLResourceID(), blueNoise = MTLResourceID()
  var brokenPanes: UInt64 = 0
  var lastMesh: UInt32 = 0, lastGeometry: UInt32 = 0, lastInstance: UInt32 = 0, lastMaterial: UInt32 = 0, lastPosed: UInt32 = 0, pad: UInt32 = 0
}

struct TaskGPU { var instance: UInt32 = 0, info: UInt32 = 0, start: UInt32 = 0, count: UInt32 = 0 }

/// Draw lists in the order of Geometry.metal.
enum DrawList: Int, CaseIterable { case opaque = 0, moving, alpha, skinned, glass }

struct DrawCounters {
  struct Arguments { var x: UInt32 = 0, y: UInt32 = 1, z: UInt32 = 1 }
  var draws: (Arguments, Arguments, Arguments, Arguments, Arguments) = (.init(), .init(), .init(), .init(), .init())
  var rayInstances: UInt32 = 0
  var visibleInstances: UInt32 = 0
  var visibleTriangles: UInt32 = 0
  /// How many there would be without a limit.
  var wantedRayInstances: UInt32 = 0, wantedTasks: UInt32 = 0
}

struct RayInstance {
  static let stride = 72
  var columns: (Float, Float, Float, Float, Float, Float, Float, Float, Float, Float, Float, Float) = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)
  var options: UInt32 = 0, mask: UInt32 = 0, functionTableOffset: UInt32 = 0, userID: UInt32 = 0
  var blas: UInt64 = 0
}

/// Places where something stood in the last frame that is gone or has started to move. See depthReproject.
struct VacatedGPU {
  static let capacity = 32
  var count: UInt32 = 0, pad: (UInt32, UInt32, UInt32) = (0, 0, 0)
  var lo = InlineArray<32, SIMD4<Float>>(repeating: .zero), hi = InlineArray<32, SIMD4<Float>>(repeating: .zero)

  /// When there is no room left, the last box grows around everything else.
  mutating func add(_ b: AABB) {
    let i = min(Int(count), Self.capacity - 1), merge = Int(count) == Self.capacity
    lo[i] = SIMD4(merge ? simd_min(SIMD3(lo[i].x, lo[i].y, lo[i].z), b.min) : b.min, 0)
    hi[i] = SIMD4(merge ? simd_max(SIMD3(hi[i].x, hi[i].y, hi[i].z), b.max) : b.max, 0)
    count = UInt32(i + 1)
  }
}

struct CullConstants {
  var candidates: UInt32 = 0, taskCapacity: UInt32 = 0, rayCapacity: UInt32 = 0, fixedInstances: UInt32 = 0
  var raySize: Float = 0.006
  var fadeStart: Float = 0.9
  var roomRays: Float = 45, homeRays: Float = 110
  var homeMin = SIMD4<Float>(), homeMax = SIMD4<Float>()
}

/// The axes of the sun map in the world with their offsets, then 1 / its size along them and a bias. See sunReaches in Common.metal.
struct SunAxes { var x = SIMD4<Float>(), y = SIMD4<Float>(), z = SIMD4<Float>(), scale = SIMD4<Float>() }

// MARK: Packing

@inline(__always) func octEncode(_ v: SIMD3<Float>) -> SIMD2<Float> {
  let n = v / max(abs(v.x) + abs(v.y) + abs(v.z), 1e-9)
  if n.z >= 0 { return SIMD2(n.x, n.y) }
  return SIMD2((1 - abs(n.y)) * (n.x >= 0 ? 1 : -1), (1 - abs(n.x)) * (n.y >= 0 ? 1 : -1))
}

@inline(__always) func packNormal(_ n: SIMD3<Float>) -> UInt32 {
  let e = simd_clamp(octEncode(n), SIMD2(repeating: -1), SIMD2(repeating: 1)) * 32767
  return UInt32(UInt16(bitPattern: Int16(e.x.rounded()))) | UInt32(UInt16(bitPattern: Int16(e.y.rounded()))) << 16
}

@inline(__always) func packTangent(_ t: SIMD3<Float>, negative: Bool) -> UInt32 {
  let e = simd_clamp(octEncode(t), SIMD2(repeating: -1), SIMD2(repeating: 1)) * 16383
  return (UInt32(bitPattern: Int32(e.x.rounded())) & 0x7fff) << 1 | (UInt32(bitPattern: Int32(e.y.rounded())) & 0x7fff) << 17 | (negative ? 1 : 0)
}

@inline(__always) func packColor(_ c: SIMD4<Float>) -> UInt32 {
  let v = SIMD4<UInt32>(simd_clamp(c, SIMD4(repeating: 0), SIMD4(repeating: 1)) * 255 + 0.5)
  return v.x | v.y << 8 | v.z << 16 | v.w << 24
}

extension simd_float4x4 {
  /// The top three rows, as the shaders store affine transforms.
  @inline(__always) var affineRows: Rows {
    let c = columns
    return (SIMD4(c.0.x, c.1.x, c.2.x, c.3.x), SIMD4(c.0.y, c.1.y, c.2.y, c.3.y), SIMD4(c.0.z, c.1.z, c.2.z, c.3.z))
  }
}

extension SIMD3 where Scalar == Float {
  @inline(__always) var tuple: (Float, Float, Float) { (x, y, z) }
  @inline(__always) init(_ t: (Float, Float, Float)) { self.init(t.0, t.1, t.2) }
}
