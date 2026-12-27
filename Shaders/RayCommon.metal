// Tracing and shading of secondary rays. Needs Common.metal.
using namespace raytracing;

struct RayHit {
  float distance;          // negative for a miss
  uint userID, geometry, primitive;
  float2 bary;
  bool valid() const { return distance >= 0; }
};

struct HitVertex { float3 position, normal; float2 uv; float4 color; };

/// The rows of all tables that belong to a hit.
struct HitRows {
  device const InstanceGPU* instance;
  device const MeshGPU* mesh;
  device const LodGPU* lod;
  device const Material* material;
  uint first;              // where the three indices of the triangle start
};

/// No number leads out of its table. Should a ray ever meet a scene that is older than the tables, it gets a wrong colour, and not an address
/// from nowhere that stops the GPU.
static inline HitRows hitRows(constant Scene& s, RayHit h) {
  HitRows r;
  r.instance = &s.instances[min(h.userID >> 4, s.lastInstance)];
  r.mesh = &s.meshes[min(r.instance->mesh, s.lastMesh)];
  r.lod = &r.mesh->lods[h.userID & 3];
  RTGeometry g = s.rtGeometries[min(r.lod->rtGeometry[min((h.userID >> 2) & 3, CLASS_GLASS)] + h.geometry, s.lastGeometry)];
  r.material = &s.materials[min(g.material, s.lastMaterial)];
  r.first = min(g.indexStart + h.primitive * 3, max(r.mesh->indexCount, 3u) - 3);
  return r;
}

/// Whether a ray met glass that is broken. It is still there in the structure that rays run through. With `gone`, only glass of which
/// nothing is left counts, and not what is drawn as a hole.
static inline bool hitsBroken(constant Scene& s, RayHit h, bool gone) {
  if (!(s.instances[min(h.userID >> 4, s.lastInstance)].flags & (gone ? INSTANCE_PANES : INSTANCE_PANES | INSTANCE_WORLD))) return false;
  HitRows r = hitRows(s, h);
  if (!(r.material->flags & MATERIAL_PANE)) return false;
  uint color = r.mesh->attributes[r.mesh->indices[r.first]].color;
  return (!gone || (color & PANE_GONE)) && paneBroken(s, *r.instance, color);
}

/// Whether a ray hit a character.
static inline bool hitsBody(constant Scene& s, RayHit h) { return s.instances[min(h.userID >> 4, s.lastInstance)].flags & INSTANCE_SKINNED; }

// Everything that rays meet is opaque, so they run through the ray tracing hardware in one go. Leaves are cut from solid triangles, see cutLeaves.

/// True if nothing in `mask` blocks the ray.
static inline bool traceVisible(constant FrameUniforms& f, constant Scene& s, float3 origin, float3 direction, float maxDistance, uint mask) {
  intersector<triangle_data, instancing> i;
  i.assume_geometry_type(geometry_type::triangle);
  i.force_opacity(forced_opacity::opaque);
  i.accept_any_intersection(true);
  return i.intersect(ray(origin, direction, 0, maxDistance), s.tlas, mask).type == intersection_type::none;
}

static inline RayHit traceClosest(constant FrameUniforms& f, constant Scene& s, float3 origin, float3 direction, float maxDistance, uint mask) {
  intersector<triangle_data, instancing> i;
  i.assume_geometry_type(geometry_type::triangle);
  i.force_opacity(forced_opacity::opaque);
  RayHit h;
  float start = 0;
  for (uint n = 0; n < 4; n++) {
    auto a = i.intersect(ray(origin, direction, start, maxDistance), s.tlas, mask);
    h.distance = -1;
    if (a.type == intersection_type::none) return h;
    h.distance = a.distance; h.userID = a.user_instance_id; h.geometry = a.geometry_id; h.primitive = a.primitive_id; h.bary = a.triangle_barycentric_coord;
    if (((h.userID >> 2) & 3) == CLASS_ALPHA) h.primitive /= LEAF_PIECES;
    if (!hitsBroken(s, h, true)) return h;
    start = h.distance * 1.0001 + 0.0005;
  }
  return h;
}

struct HitSurface {
  float3 position, normal;     // the normal faces the origin of the ray
  float3 albedo, emissive;
  float roughness, metallic;
  uint flags;                  // of the material
  bool outdoor;
  bool isLight() const { return flags & MATERIAL_LIGHT; }
};

/// Looks up what a ray hit. With `detail`, textures are sampled at the mip that a cone of the given spread would see; otherwise
/// the material's mean colour is used, which is cheaper and less noisy.
static inline HitSurface surfaceAt(constant FrameUniforms& f, constant Scene& s, RayHit h, float3 origin, float3 direction, bool detail, float spread) {
  HitRows row = hitRows(s, h);
  device const InstanceGPU& inst = *row.instance;
  device const MeshGPU& mesh = *row.mesh;
  device const Material& m = *row.material;
  uint3 i = uint3(mesh.indices[row.first], mesh.indices[row.first + 1], mesh.indices[row.first + 2]);
  float w = 1 - h.bary.x - h.bary.y;
  float3 n;
  HitSurface r;
  r.flags = m.flags;
  r.outdoor = inst.flags & INSTANCE_OUTDOOR;
  r.position = origin + direction * h.distance;
  if (inst.flags & INSTANCE_SKINNED) {
    uint3 k = min(i + inst.vertexStart - row.lod->vertexStart, s.lastPosed);
    n = unpackNormal(s.skinnedFrames[k.x].x) * w + unpackNormal(s.skinnedFrames[k.y].x) * h.bary.x + unpackNormal(s.skinnedFrames[k.z].x) * h.bary.y;
  } else {
    n = unpackNormal(mesh.attributes[i.x].normal) * w + unpackNormal(mesh.attributes[i.y].normal) * h.bary.x + unpackNormal(mesh.attributes[i.z].normal) * h.bary.y;
    if (!(inst.flags & INSTANCE_WORLD)) n = transformNormal(inst.rows, n);
  }
  n = normalize(n);
  r.normal = dot(n, direction) > 0 ? -n : n;
  float3 tint = unpack_unorm4x8_to_float(inst.tint).rgb;
  if ((m.flags & MATERIAL_PANE) && (inst.flags & (INSTANCE_WORLD | INSTANCE_PANES)) && paneBroken(s, inst, mesh.attributes[i.x].color)) {
    // A dark hole, as in gbufferFragment.
    r.albedo = 0.01; r.emissive = 0; r.roughness = 1; r.metallic = 0;
    return r;
  }
  r.emissive = float3(m.emissive) + float3(inst.glow) * 0.3;
  r.roughness = m.roughness; r.metallic = m.metallic;
  r.albedo = float3(m.averageAlbedo);
  // Solid leaves are not where they are in the picture, so they have their mean colour.
  if (detail && !(m.flags & MATERIAL_ALPHA_TEST) && (m.flags & (MATERIAL_ALBEDO_MAP | MATERIAL_ORM_MAP | MATERIAL_EMISSIVE_MAP))) {
    float2 a = mesh.attributes[i.x].uv, b = mesh.attributes[i.y].uv, c = mesh.attributes[i.z].uv, e1 = b - a, e2 = c - a;
    float2 uv = (a + e1 * h.bary.x + e2 * h.bary.y) * m.uvScale;
    float3 p0 = mesh.positions[i.x], p1 = mesh.positions[i.y], p2 = mesh.positions[i.z];
    float density = sqrt(abs(e1.x * e2.y - e1.y * e2.x) / max(length(cross(p1 - p0, p2 - p0)), 1e-9)) * m.uvScale;
    float footprint = h.distance * spread * density / max(sqrt(abs(dot(n, direction))), 0.3);
    constexpr sampler smp(filter::linear, mip_filter::linear, address::repeat);
    if (m.flags & MATERIAL_ALBEDO_MAP) r.albedo = float3(m.albedo.sample(smp, uv, level(log2(max(footprint * m.albedo.get_width(), 1.0)))).rgb) * m.baseColor.rgb;
    if (m.flags & MATERIAL_ORM_MAP) {
      float3 orm = float3(m.orm.sample(smp, uv, level(log2(max(footprint * m.orm.get_width(), 1.0)))).rgb);
      r.roughness *= orm.g; r.metallic *= orm.b;
    }
    if (m.flags & MATERIAL_EMISSIVE_MAP) r.emissive *= float3(m.emissiveMap.sample(smp, uv, level(log2(max(footprint * m.emissiveMap.get_width(), 1.0)))).rgb);
  }
  r.albedo *= tint;
  if (m.flags & MATERIAL_LAMPLIT) {
    float3 g = float3((uint3(mesh.attributes[i.x].color, mesh.attributes[i.y].color, mesh.attributes[i.z].color) >> 8) & 255) / 255;
    r.emissive *= r.albedo * sq(g.x * w + g.y * h.bary.x + g.z * h.bary.y);
  }
  if (m.flags & MATERIAL_DAYLIT) r.emissive *= daylight(f);
  if (r.outdoor && !(m.flags & MATERIAL_NO_SNOW)) {
    float snow = snowAmount(f, s, r.position, r.normal, m.flags & MATERIAL_FOLIAGE);
    r.albedo = mix(r.albedo, SNOW_ALBEDO, snow); r.roughness = mix(r.roughness, 0.8, snow); r.metallic *= 1 - snow;
  }
  return r;
}

/// Start of a ray that leaves a surface seen by the camera. The offset grows with distance, like the error of the depth buffer.
static inline float3 leaveSurface(constant FrameUniforms& f, float3 p, float3 n) { return p + n * (0.003 + 0.0006 * distance(p, f.camera.xyz)); }
