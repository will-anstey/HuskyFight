// Shared by every shader. ShaderLibrary puts this file in front of each module, so there is no #include.
// Structs here are mirrored in Sources/HFRender/ShaderTypes.swift, which checks their sizes at start-up.
//
// Units: 1.0 is the radiance of white paper in a normally lit room (about 500 lux). Irradiance is stored divided by pi,
// so a diffuse surface simply reflects albedo * E.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using raytracing::instance_acceleration_structure;

constant float PI = 3.14159265;

// MARK: Frame constants

struct FrameUniforms {
  float4x4 viewProj;            // without jitter
  float4x4 prevViewProj;
  float4x4 view;
  float4 rayX, rayY, rayZ;      // view ray = rayZ + ndc.x * rayX + ndc.y * rayY, with view depth 1
  float4 prevRayX, prevRayY, prevRayZ;
  float4 camera;                // xyz position, w near plane
  float4 prevCamera;
  float4 frustum[4];            // inward planes through the camera: left, right, bottom, top
  float4 sunDirection;          // xyz towards the sun (or the moon at night), w cosine of its angular radius
  float4 sunColor;              // irradiance at normal incidence, w is 1 by day and 0 when the moon lights the scene
  float4 skyAmbient[9];         // spherical harmonics of the sky irradiance, see skyIrradiance
  float4 wind;                  // xy m/s, z time, w previous time
  float4 storm;                 // centre xz, radius, how far inside the camera is (0...1)
  float4 openSkyMap;            // world xz origin, 1 / extent xz. See openToSky
  float4 lightGridOrigin;       // xyz corner, w 1 / cell size in xz
  uint4 lightGridSize;          // xyz cells, w index of the first dynamic light
  float2 renderSize, invRenderSize;
  float2 prevRenderSize, invPrevRenderSize;
  float2 textureSize, invTextureSize;   // allocated size of internal targets, of which renderSize pixels are used
  float2 outputSize, invOutputSize;
  float2 jitter, prevJitter;    // NDC
  float snowCover, snowfall, wetness, foliage;
  float time, deltaTime, indoors, cloudCover;
  uint frameIndex, flags, dynamicLightCount, instanceCount;
  float lodScale, mipBias, fogDensity, fogHeight;
  float4 fogColor;              // rgb radiance of thick fog lit by the sky
  float4 lens;                  // projection scale xy, mips of the occlusion pyramid, roughness above which reflections are not traced
  float4 effort;                // x cells of the light cache that are updated in this frame, more or less
};

constant uint FRAME_RT_SHADOWS = 1;
constant uint FRAME_RT_GI = 2;
constant uint FRAME_RT_REFLECTIONS = 4;
constant uint FRAME_CUT = 8;           // history is worthless
constant uint FRAME_VOLUMETRICS = 16;
constant uint FRAME_HAS_SKY_MAP = 32;  // openSkyMap is valid
constant uint FRAME_HAS_LIGHTS = 64;   // the light grid is valid

// MARK: Geometry

struct VertexAttributes {      // 20 bytes
  uint normal;                 // octahedral snorm16x2
  uint tangent;                // octahedral snorm15x2, bitangent sign in bit 0
  packed_float2 uv;
  uint color;                  // rgba8: occlusion, wear, wind weight, variation
};

struct MeshletGPU {            // 32 bytes
  packed_float3 center;
  float radius;
  packed_char4 cone;           // axis and cutoff, snorm8. A cutoff of 127 never culls
  uint vertexStart;
  uint triangleStart;
  uchar vertexCount;
  uchar triangleCount;
  ushort material;
};

// Geometry classes. Each has its own meshlet range, acceleration structure and pipelines.
constant uint CLASS_OPAQUE = 0;
constant uint CLASS_ALPHA = 1;         // alpha tested or two-sided
constant uint CLASS_GLASS = 2;

struct LodGPU {                // 72 bytes
  float maxDistance;
  uint start[3], count[3];     // meshlets by class
  uint rtGeometry[3];          // first RTGeometry of the acceleration structure of each class
  uint vertexStart, vertexCount;  // skins only: the range that has to be skinned
  ulong blas[3];               // resource ids, 0 when there is none
};

constant uint MESH_LEAVES_FALL = 1;    // everything alpha tested disappears in winter

struct MeshGPU {               // 384 bytes
  device const packed_float3* positions;
  device const VertexAttributes* attributes;
  device const uint* indices;
  device const MeshletGPU* meshlets;
  device const uint* meshletVertices;
  device const uint* meshletTriangles;   // three bytes per triangle in a uint
  packed_float3 boundsMin;
  uint lodCount;
  packed_float3 boundsMax;
  uint flags;
  LodGPU lods[4];
  float2 rayTurn;              // cosine and sine of the angle by which chunks are turned back for rays. See MeshBuilder.wallDirection
  uint indexCount, pad;
};

struct InstanceGPU {           // 128 bytes
  float4 rows[3];              // object to world, row-major
  float4 prevRows[3];
  uint mesh;
  uint flags;
  uint tint;                   // rgba8
  uint vertexStart;            // first vertex in the skinning buffers, or first pane of glass, see paneBroken
  ulong blas;                  // replaces the mesh's own structure for skinned characters
  packed_half3 glow;
  half hitFlash;
};

constant uint INSTANCE_OUTDOOR = 1;    // may collect snow and rain
constant uint INSTANCE_MOVING = 2;     // needs its own motion vectors
constant uint INSTANCE_SKINNED = 4;
constant uint INSTANCE_WORLD = 8;      // vertices are already in world space
constant uint INSTANCE_PANES = 16;     // a prop whose glass has numbers, see paneBroken
constant uint INSTANCE_THIN = 32;      // in the camera's way: the picture sees through it, shadow and mirror image stay
constant uint INSTANCE_LOD_SHIFT = 8;  // skinned: which LOD has been skinned
constant uint INSTANCE_VISIBILITY_SHIFT = 16;  // 8 bits: 255 is solid, lower values dissolve

struct RTGeometry { uint indexStart; uint material; };

struct Material {              // 96 bytes
  texture2d<half> albedo;
  texture2d<half> normal;
  texture2d<half> orm;
  texture2d<half> emissiveMap;
  float4 baseColor;
  packed_float3 emissive;
  float roughness;
  packed_float3 averageAlbedo;
  float metallic;
  float uvScale;
  uint flags;
  float alphaCutoff;
  float pad;
};

constant uint MATERIAL_ALPHA_TEST = 1;
constant uint MATERIAL_TWO_SIDED = 2;
constant uint MATERIAL_GLASS = 4;
constant uint MATERIAL_FOLIAGE = 8;
constant uint MATERIAL_SKIN = 16;
constant uint MATERIAL_CLOTH = 32;
constant uint MATERIAL_NO_SNOW = 64;
constant uint MATERIAL_WATER = 128;
constant uint MATERIAL_LIGHT = 256;     // its light is sampled explicitly, so bounce rays must not count it again
constant uint MATERIAL_NORMAL_MAP = 512;
constant uint MATERIAL_ORM_MAP = 1024;
constant uint MATERIAL_ALBEDO_MAP = 2048;
constant uint MATERIAL_EMISSIVE_MAP = 4096;
constant uint MATERIAL_FROSTED = 8192;
constant uint MATERIAL_SEASONAL = 16384;  // leaves that environment.foliage removes
constant uint MATERIAL_PANE = 65536;      // glass of any kind: in chunks and in props with panes its vertex colour is the number of its pane
constant uint MATERIAL_LAMPLIT = 131072;  // lit by lamps that travel with it: the root of their light is the green of its vertex colour, `emissive` the light at 1
constant uint MATERIAL_DAYLIT = 262144;   // milky glass in a roof: `emissive` is the share of the daylight that comes through, see daylight()
constant uint MATERIAL_METRIC = 32768;    // architecture: gets large-scale colour variation

struct LightGPU {              // 64 bytes
  packed_float3 position; uint kind;
  packed_float3 direction; float range;
  packed_float3 color; float radius;         // color includes intensity: irradiance at 1 m
  packed_float3 tangent; packed_half2 size;  // panel half extents, or cosines of the outer and inner spot angles
};
constant uint LIGHT_POINT = 0;
constant uint LIGHT_SPOT = 1;
constant uint LIGHT_PANEL = 2;

struct Scene {                 // 144 bytes
  device const MeshGPU* meshes;
  device const InstanceGPU* instances;
  device const Material* materials;
  device const RTGeometry* rtGeometries;
  device const LightGPU* lights;
  device const uint* lightGrid;            // offset << 8 | count
  device const uint* lightIndices;
  device const packed_float3* skinnedPositions;
  device const packed_float3* skinnedPrevPositions;
  device const uint2* skinnedFrames;       // normal and tangent as in VertexAttributes
  instance_acceleration_structure tlas;
  texture2d<float> openSky;                // height of the highest solid surface, seen from above
  texture2d<half> sky;                     // octahedral radiance with mips
  texture2d<half> blueNoise;               // 64x64 rgba, tiling
  device const uint* brokenPanes;          // how many panes there are, then a bit for each
  uint lastMesh, lastGeometry, lastInstance, lastMaterial, lastPosed, pad;   // the last row of each table, see hitRows
};

// Props have few panes, so their colour has room for more than the number in its lowest byte.
constant uint PANE_GONE = 1u << 31;    // nothing of this glass is left when it breaks
constant uint PANE_OUTLINE = 1u << 30; // the second and third byte are the place on the pane, from edge to edge

/// Occlusion of the dark hole that glass without anything modelled behind it leaves. Nothing else is as dark.
constant half HOLE = 0;

/// Whether a pane of the world is gone. Its number is the vertex colour of its glass, see MATERIAL_PANE; 0 is glass that cannot break.
static inline bool paneBroken(constant Scene& s, device const InstanceGPU& inst, uint color) {
  if (inst.flags & INSTANCE_PANES) color &= 255;
  uint i = inst.vertexStart + color - 1;
  return color != 0 && i < s.brokenPanes[0] && (s.brokenPanes[1 + (i >> 5)] >> (i & 31)) & 1;
}

// Instance masks for rays.
constant uint MASK_OPAQUE = 1;
constant uint MASK_ALPHA = 2;
constant uint MASK_GLASS = 4;
constant uint MASK_CHARACTER = 8;
constant uint MASK_SOLID = MASK_OPAQUE | MASK_ALPHA | MASK_CHARACTER;
constant uint LEAF_PIECES = 16;       // triangles for rays that stand for one alpha tested triangle, see cutLeaves

// MARK: Maths

static inline float sq(float x) { return x * x; }
static inline half sq(half x) { return x * x; }
static inline float luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
static inline half luminance(half3 c) { return dot(c, half3(0.2126h, 0.7152h, 0.0722h)); }
static inline float max3(float3 v) { return max(v.x, max(v.y, v.z)); }

static inline float2 octWrap(float2 v) { return (1.0 - abs(v.yx)) * select(float2(-1), float2(1), v >= 0.0); }
static inline float2 octEncode(float3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  return n.z >= 0 ? n.xy : octWrap(n.xy);
}
static inline float3 octDecode(float2 e) {
  float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
  float t = saturate(-n.z);
  n.xy += select(float2(t), float2(-t), n.xy >= 0.0);
  return normalize(n);
}
static inline float3 unpackNormal(uint n) { return octDecode(unpack_snorm2x16_to_float(n)); }
static inline float4 unpackTangent(uint t) {
  float2 e = float2(int(t << 16) >> 17, int(t) >> 17) / 16383.0;
  return float4(octDecode(e), (t & 1) ? -1.0 : 1.0);
}
static inline uint packTangent(float3 t, bool negative) {
  int2 e = int2(round(octEncode(t) * 16383.0));
  return (uint(e.x & 0x7fff) << 1) | (uint(e.y & 0x7fff) << 17) | uint(negative);
}

static inline float3 transformPoint(device const float4* rows, float3 p) { float4 q = float4(p, 1); return float3(dot(rows[0], q), dot(rows[1], q), dot(rows[2], q)); }
static inline float3 transformVector(device const float4* rows, float3 v) { return float3(dot(rows[0].xyz, v), dot(rows[1].xyz, v), dot(rows[2].xyz, v)); }
/// Correct for any scale, because it uses the cofactor matrix.
static inline float3 transformNormal(device const float4* rows, float3 n) {
  float3 a = rows[0].xyz, b = rows[1].xyz, c = rows[2].xyz;
  float3 ca = cross(b, c), cb = cross(c, a), cc = cross(a, b);
  float3 r = float3(dot(ca, n), dot(cb, n), dot(cc, n));
  return normalize(dot(a, ca) < 0 ? -r : r);
}

/// Orthonormal basis (Duff et al. 2017).
static inline void basis(float3 n, thread float3& t, thread float3& b) {
  float s = n.z >= 0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), c = n.x * n.y * a;
  t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = float3(c, s + n.y * n.y * a, -n.y);
}

// MARK: Camera

static inline float viewDepth(constant FrameUniforms& f, float depth) { return f.camera.w / max(depth, 1e-9); }
/// NDC without jitter for a position in internal pixels.
static inline float2 pixelNDC(constant FrameUniforms& f, float2 pixel) {
  float2 uv = pixel * f.invRenderSize;
  return float2(uv.x * 2 - 1, 1 - uv.y * 2) - f.jitter;
}
static inline float3 viewRay(constant FrameUniforms& f, float2 ndc) { return f.rayZ.xyz + ndc.x * f.rayX.xyz + ndc.y * f.rayY.xyz; }
static inline float3 worldPosition(constant FrameUniforms& f, uint2 pixel, float depth) {
  return f.camera.xyz + viewRay(f, pixelNDC(f, float2(pixel) + 0.5)) * viewDepth(f, depth);
}
static inline float2 ndcToUV(float2 ndc) { return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5); }
/// Offset in UV from a point's position now to its position in the previous frame, both without jitter.
static inline float2 motionVector(constant FrameUniforms& f, float2 ndc, float3 prevWorld) {
  float4 p = f.prevViewProj * float4(prevWorld, 1);
  return p.w > 1e-4 ? ndcToUV(p.xy / p.w) - ndcToUV(ndc) : float2(0);
}

// MARK: Random numbers

static inline uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u; return (w >> 22) ^ w; }
static inline uint hash2(uint2 v) { return pcg(v.x + pcg(v.y)); }
static inline uint hash3(uint3 v) { return pcg(v.x + pcg(v.y + pcg(v.z))); }
struct Random {
  uint state;
  Random(uint2 pixel, uint frame) { state = hash3(uint3(pixel, frame)); }
  Random(uint seed) { state = pcg(seed); }
  float next() { state = pcg(state); return float(state >> 8) * 0x1p-24; }
  float2 next2() { float a = next(); return float2(a, next()); }
};
/// Blue noise that also covers the unit square evenly over time. Use a different dimension for each decision in a pixel.
static inline float2 blueNoise(constant Scene& s, constant FrameUniforms& f, uint2 pixel, uint dimension) {
  uint2 p = (pixel + uint2(dimension * 23 + 5, dimension * 41 + 11)) & 63;
  float4 n = float4(s.blueNoise.read(p));
  float2 v = (dimension & 1) ? n.zw : n.xy;
  return fract(v + float2(0.7548776662, 0.5698402910) * float(f.frameIndex & 1023));
}

static inline float3 cosineDirection(float3 n, float2 u) {
  float a = 2 * PI * u.x, z = 1 - 2 * u.y, r = sqrt(max(0.0, 1 - z * z));
  return normalize(n + float3(r * cos(a), r * sin(a), z) * 0.9995);
}
static inline float3 coneDirection(float3 axis, float cosAngle, float2 u) {
  float3 t, b; basis(axis, t, b);
  float z = 1 - u.y * (1 - cosAngle), r = sqrt(max(0.0, 1 - z * z)), a = 2 * PI * u.x;
  return normalize(t * (r * cos(a)) + b * (r * sin(a)) + axis * z);
}

// MARK: Reflectance

static inline float ggxD(float NoH, float a) { float a2 = a * a, d = (NoH * a2 - NoH) * NoH + 1; return a2 / (PI * d * d + 1e-7); }
static inline float ggxV(float NoV, float NoL, float a) {
  float a2 = a * a;
  return 0.5 / max(NoL * sqrt(NoV * NoV * (1 - a2) + a2) + NoV * sqrt(NoL * NoL * (1 - a2) + a2), 1e-5);
}
static inline float3 fresnel(float3 F0, float VoH) { float x = 1 - saturate(VoH), x2 = x * x; return F0 + (saturate(50.0 * F0.g) - F0) * (x2 * x2 * x); }
/// Scale and bias for F0 of the preintegrated GGX lobe (Karis 2014).
static inline float2 environmentBRDF(float roughness, float NoV) {
  const float4 c0 = float4(-1, -0.0275, -0.572, 0.022), c1 = float4(1, 0.0425, 1.04, -0.04);
  float4 r = roughness * c0 + c1;
  float a = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
  return float2(-1.04, 1.04) * a + r.zw;
}
/// Returns the energy that single scattering loses between microfacets.
static inline float3 energyCompensation(float3 F0, float2 ab) { return 1 + F0 * (1 / max(ab.x + ab.y, 0.05) - 1); }
/// Visible normal of a GGX surface (Dupuy and Benyoub 2023).
static inline float3 sampleGGX(float3 n, float3 v, float a, float2 u) {
  float3 t, b; basis(n, t, b);
  float3 w = float3(dot(v, t), dot(v, b), dot(v, n));
  float3 h = normalize(float3(a * w.xy, w.z));
  float phi = 2 * PI * u.x, z = (1 - u.y) * (1 + h.z) - h.z, s = sqrt(saturate(1 - z * z));
  float3 c = float3(s * cos(phi), s * sin(phi), z) + h;
  float3 m = normalize(float3(a * c.xy, max(c.z, 0.0)));
  return normalize(t * m.x + b * m.y + n * m.z);
}

// MARK: G-buffer

// 0 albedo   rgba8 srgb   base colour, occlusion
// 1 normal   rg16 snorm   shading normal
// 2 material rgba8        roughness, metallic (high 4 bits) | shading model (low 4 bits), smooth geometric normal
//                         plants are never metal: their high 4 bits hold how much they sway, see calmPosition
// 3 emissive rg11b10f
// 4 motion   rg16f        see motionVector
constant uint SHADE_DEFAULT = 0;
constant uint SHADE_FOLIAGE = 1;
constant uint SHADE_SKIN = 2;
constant uint SHADE_CLOTH = 3;
constant uint SHADE_SNOW = 4;
constant uint SHADE_WOOD = 5;     // like the default, but sways in the wind
constant uint SHADE_MOVING = 8;   // bit: the pixel belongs to something that moves on its own

constant float MAX_SWAY = 0.5;    // greatest wind weight that the G-buffer can hold
static inline bool isPlant(uint model) { return model == SHADE_FOLIAGE || model == SHADE_WOOD; }

struct Surface {
  float3 baseColor; float occlusion;
  float3 normal; float roughness;
  float3 geometricNormal; float metallic;
  uint model;
  bool moving;
};
static inline half4 packMaterial(float roughness, float metallic, uint model, float3 geometricNormal) {
  float2 g = octEncode(geometricNormal) * 0.5 + 0.5;
  return half4(half(roughness), half(float(uint(saturate(metallic) * 15 + 0.5) << 4 | model) / 255.0), half2(g));
}
static inline float3 readGeometricNormal(texture2d<half, access::read> material, uint2 p) { return octDecode(float2(material.read(p).zw) * 2 - 1); }
static inline Surface readSurface(texture2d<half, access::read> albedo, texture2d<float, access::read> normal, texture2d<half, access::read> material, uint2 p) {
  half4 a = albedo.read(p), m = material.read(p);
  Surface s;
  s.baseColor = float3(a.rgb); s.occlusion = a.a;
  s.normal = octDecode(normal.read(p).xy);
  s.geometricNormal = octDecode(float2(m.zw) * 2 - 1);
  s.roughness = max(float(m.x), 0.045);
  uint bits = uint(float(m.y) * 255 + 0.5);
  s.model = bits & 7; s.moving = bits & 8;
  s.metallic = isPlant(s.model) ? 0 : float(bits >> 4) / 15;
  return s;
}

// MARK: Wind

/// Sway of plants. The weight is painted into the vertices.
static inline float3 windOffset(constant FrameUniforms& f, float3 p, float weight, float time) {
  float speed = length(f.wind.xy);
  float2 dir = f.wind.xy / max(speed, 0.01);
  float phase = dot(p.xz, float2(0.35, 0.27)), gust = 0.65 + 0.35 * sin(time * 0.6 + phase * 0.31);
  float sway = 0.5 + 0.35 * sin(time * 1.7 + phase) + 0.15 * sin(time * 3.9 + phase * 2.3);
  float flutter = sin(time * 8.3 + dot(p, float3(5.1, 7.3, 4.7)));
  float bend = weight * min(speed, 15.0) * 0.02 * gust * sway, shake = weight * min(speed, 12.0) * 0.0012 * flutter;
  return float3(dir.x * bend - dir.y * shake, shake - bend * 0.15, dir.y * bend + dir.x * shake);
}
/// Where a visible point would be without wind. The ray tracing scene holds plants still, so rays that leave them have to start there:
/// otherwise leaves move in and out of their own shadow.
static inline float3 calmPosition(constant FrameUniforms& f, float3 p, half4 material) {
  uint bits = uint(float(material.y) * 255 + 0.5);
  return isPlant(bits & 7) && bits >> 4 ? p - windOffset(f, p, float(bits >> 4) / 15 * MAX_SWAY, f.wind.z) : p;
}

// MARK: Sky and weather

/// Radiance of the sky, without the sun's disc.
static inline float3 skyRadiance(constant Scene& s, float3 d, float lod) {
  constexpr sampler smp(filter::linear, mip_filter::linear, address::clamp_to_edge);
  return float3(s.sky.sample(smp, octEncode(d.xzy) * 0.5 + 0.5, level(lod)).rgb);
}
/// Irradiance / pi from an open sky for a surface facing n.
static inline float3 skyIrradiance(constant FrameUniforms& f, float3 n) {
  constant float4* c = f.skyAmbient;
  float3 r = c[0].rgb + c[1].rgb * n.y + c[2].rgb * n.z + c[3].rgb * n.x + c[4].rgb * (n.x * n.y) + c[5].rgb * (n.y * n.z)
    + c[6].rgb * (3 * n.z * n.z - 1) + c[7].rgb * (n.x * n.z) + c[8].rgb * (n.x * n.x - n.y * n.y);
  return max(r, 0.0);
}

/// Irradiance / pi on a flat roof under the open sky.
static inline float3 daylight(constant FrameUniforms& f) { return skyIrradiance(f, float3(0, 1, 0)) + f.sunColor.rgb * max(f.sunDirection.y, 0.0); }

/// 1 where nothing solid is overhead, 0 under a roof, with soft edges.
static inline float openToSky(constant FrameUniforms& f, constant Scene& s, float3 p) {
  if (!(f.flags & FRAME_HAS_SKY_MAP)) return 1;
  constexpr sampler smp(filter::nearest, address::clamp_to_edge);
  float2 uv = (p.xz - f.openSkyMap.xy) * f.openSkyMap.zw;
  if (any(uv < 0) || any(uv > 1)) return 1;
  float4 h = s.openSky.gather(smp, uv);
  float2 w = fract(uv * float2(s.openSky.get_width(), s.openSky.get_height()) - 0.5);
  float4 open = select(float4(0), float4(1), p.y > h - 0.35);
  return mix(mix(open.w, open.z, w.x), mix(open.x, open.y, w.x), w.y);
}

/// The same for a point on a surface. A map texel that a wall runs through holds the height of its roof, so step away from the wall first.
static inline float openToSky(constant FrameUniforms& f, constant Scene& s, float3 p, float3 n) {
  float texel = 1 / max(f.openSkyMap.z * float(s.openSky.get_width()), 1e-3);
  float3 q = p + n * 0.05, away = float3(n.x, 0, n.z) * texel;
  float open = openToSky(f, s, q + away * 1.5);
  // Recessed windows need a longer step.
  return abs(n.y) < 0.7 ? max(open, openToSky(f, s, q + away * 3.5)) : open;
}

/// The axes of the sun map in the world with their offsets, then 1 / its size along them and a bias.
struct SunAxes { float4 x, y, z, scale; };
/// Share of sunlight (or moonlight) that reaches a point. The map holds how far the light gets along each of its rays, at points 0.3 m apart.
static inline float sunReaches(SunAxes a, texture2d<float> map, float3 p) {
  constexpr sampler smp(filter::nearest, address::clamp_to_edge);
  float2 uv = float2(dot(a.x.xyz, p) + a.x.w, dot(a.y.xyz, p) + a.y.w) * a.scale.xy;
  float h = (dot(a.z.xyz, p) + a.z.w) * a.scale.z + a.scale.w;
  if (any(uv <= 0) || any(uv >= 1)) return 1;
  float4 lit = select(float4(0), float4(1), h > map.gather(smp, uv));
  float2 w = fract(uv * float2(map.get_width(), map.get_height()) - 0.5);
  return mix(mix(lit.w, lit.z, w.x), mix(lit.x, lit.y, w.x), w.y);
}

static inline float valueNoise(float2 p) {
  float2 i = floor(p), t = p - i; t = t * t * (3 - 2 * t);
  uint2 k = uint2(int2(i) + 65536);
  float a = hash2(k) * 0x1p-32, b = hash2(k + uint2(1, 0)) * 0x1p-32, c = hash2(k + uint2(0, 1)) * 0x1p-32, d = hash2(k + 1) * 0x1p-32;
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
/// How much sooner than elsewhere snow melts here. It stays in drifts many metres across, and longer on roofs than on the ground.
/// Right after it has snowed there is no difference yet.
static inline float snowMelt(constant FrameUniforms& f, float3 p, bool leaves) {
  float drifts = valueNoise(p.xz * 0.085 + 11) * 0.65 + valueNoise(p.xz * 0.31 + 17) * 0.35 - 0.5, roof = leaves ? 0 : smoothstep(3.5, 7.0, p.y);
  return (drifts * 2.4 - 0.7 * roof) * saturate(1 - f.snowCover);
}
/// How well snow lies on a surface. On leaves and needles it lies in clumps, most of them on top of the crown.
static inline float snowHold(float3 p, float3 n, bool leaves) {
  if (!leaves) return smoothstep(0.25, 0.8, n.y);
  float clumps = valueNoise(p.xz * 2.3 + p.y * float2(1.9, -1.3)) * 0.6 + valueNoise(p.xz * 6.1 + p.y * float2(4.7, 3.9)) * 0.4;
  return smoothstep(0.48, 0.66, clumps + n.y * 0.25);
}
/// Share of a surface that lies under snow.
static inline float snowAmount(constant FrameUniforms& f, constant Scene& s, float3 p, float3 n, bool leaves = false) {
  if (f.snowCover <= 0) return 0;
  float lies = snowHold(p, n, leaves);
  if (lies <= 0) return 0;
  float edge = valueNoise(p.xz * 1.7) * 0.6 + valueNoise(p.xz * 7.1 + 3) * 0.4 + snowMelt(f, p, leaves);
  return saturate((f.snowCover * 1.6 - edge) * 2.5) * lies * openToSky(f, s, p, n);
}
constant float3 SNOW_ALBEDO = float3(0.84, 0.87, 0.90);

/// Exponential height fog: transmittance between the camera and a point. The effects module can replace it.
static inline float fogTransmittance(constant FrameUniforms& f, float3 from, float3 to) {
  float3 d = to - from;
  float l = length(d), k = 1 / max(f.fogHeight, 1.0), a = d.y * k;
  float slope = abs(a) > 1e-3 ? (1 - exp(-a)) / a : 1 - a * 0.5;
  return exp(-f.fogDensity * l * exp(-max(from.y, 0.0) * k) * slope);
}
