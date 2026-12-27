// GPU-driven geometry: culling, level of detail, instance list for ray tracing, mesh shaders and the G-buffer.
//
// Occlusion: last frame's depth is reprojected to this frame's camera, texel by texel, and holes count as "far away".
// Things that move on their own never occlude. The result is conservative, so one pass draws everything.

struct Task { uint instance, info, start, count; };   // up to 32 meshlets
constant uint TASK_FADE_SHIFT = 2;        // info: LOD in 2 bits, share of pixels to keep in 8 bits, then flags
constant uint TASK_FADE_INVERTED = 1024;
constant uint TASK_FADE_TIMED = 2048;     // the change takes a moment, so the dither may vary over time

// Draw lists, one per pipeline.
constant uint LIST_STATIC = 0;    // opaque and motionless, no discard
constant uint LIST_DYNAMIC = 1;   // opaque, moving or fading
constant uint LIST_ALPHA = 2;
constant uint LIST_SKINNED = 3;
constant uint LIST_GLASS = 4;
constant uint LIST_COUNT = 5;

struct DrawCounters {
  struct { atomic_uint x; uint y, z; } draws[LIST_COUNT];
  atomic_uint rayInstances;
  atomic_uint visibleInstances;
  atomic_uint visibleTriangles;
  uint wantedRayInstances, wantedTasks;   // how many there would be without a limit; tasks of the longest list
};

struct RayInstance {            // Metal's indirect instance descriptor, 72 bytes
  packed_float3 columns[4];
  uint options, mask, functionTableOffset, userID;
  ulong blas;
};

struct CullConstants {
  uint candidates, taskCapacity, rayCapacity;
  uint fixedInstances;          // instances below this index keep their place from frame to frame
  float raySize;                // smallest radius / distance that still goes into the ray tracing scene
  float fadeStart;              // share of maxDistance at which a LOD of other instances starts to dissolve
  float roomRays, homeRays;     // furniture farther away than this is not in the ray tracing scene: in general, and in the box of the building around the camera
  float4 homeMin, homeMax;
};

// MARK: Occlusion pyramid

/// Farthest depth in each texel of a fixed 1024x512 grid. Pixels of moving things are holes.
kernel void depthFootprint(constant FrameUniforms& f [[buffer(0)]], depth2d<float, access::read> depth [[texture(0)]],
                           texture2d<half, access::read> material [[texture(1)]], texture2d<float, access::write> out [[texture(2)]],
                           uint2 id [[thread_position_in_grid]]) {
  float2 scale = f.renderSize / float2(out.get_width(), out.get_height());
  uint2 a = uint2(float2(id) * scale), b = min(uint2(ceil(float2(id + 1) * scale)), uint2(f.renderSize)) - 1;
  float d = 1;
  for (uint y = a.y; y <= b.y; y++) for (uint x = a.x; x <= b.x; x++) d = min(d, depth.read(uint2(x, y)));
  uint bits = uint(float(material.read((a + b) / 2).y) * 255 + 0.5);
  out.write((bits & SHADE_MOVING) ? 0 : d, id);
}

/// Places where something stood in the last frame that is gone or has started to move. It must not hide anything any more.
struct Vacated { uint count, pad[3]; float4 lo[32], hi[32]; };

kernel void depthReproject(constant FrameUniforms& f [[buffer(0)]], constant Vacated& gone [[buffer(2)]], device atomic_uint* cells [[buffer(3)]],
                           texture2d<float, access::read> previous [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  float d = previous.read(id).r;
  if (d <= 0) return;
  float2 size = float2(previous.get_width(), previous.get_height());
  float2 uv = (float2(id) + 0.5) / size, ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2) - f.prevJitter;
  float3 p = f.prevCamera.xyz + (f.prevRayZ.xyz + ndc.x * f.prevRayX.xyz + ndc.y * f.prevRayY.xyz) * (f.prevCamera.w / d);
  for (uint i = 0; i < min(gone.count, 32u); i++) if (all(p >= gone.lo[i].xyz) && all(p <= gone.hi[i].xyz)) return;
  float4 c = f.viewProj * float4(p, 1);
  if (c.w <= f.camera.w) return;
  float2 t = ndcToUV(c.xy / c.w) * size;
  if (any(t < 0) || any(t >= size)) return;
  uint2 q = uint2(t);
  atomic_fetch_min_explicit(&cells[q.y * uint(size.x) + q.x], as_type<uint>(c.z / c.w), memory_order_relaxed);
}

/// Closes the cracks that magnification leaves and shrinks occluders by one texel, so that errors only ever show too much.
kernel void depthFill(device const uint* cells [[buffer(3)]], texture2d<float, access::write> out [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  int2 size = int2(out.get_width(), out.get_height());
  uint nearest = 0xffffffff, valid = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    int2 q = int2(id) + int2(x, y);
    if (any(q < 0) || any(q >= size)) continue;
    uint v = cells[q.y * size.x + q.x];
    if (v != 0xffffffff) { valid++; nearest = min(nearest, v); }
  }
  bool own = cells[id.y * size.x + id.x] != 0xffffffff;
  out.write(own || valid >= 5 ? as_type<float>(nearest) : 0, id);
}

/// Five mips in one go.
kernel void depthMips(texture2d<float, access::read> source [[texture(0)]], array<texture2d<float, access::write>, 5> out [[texture(1)]],
                      uint2 id [[thread_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]],
                      threadgroup float* tile [[threadgroup(0)]]) {
  uint2 last = uint2(source.get_width(), source.get_height()) - 1, p = id * 2;
  float v = min(min(source.read(min(p, last)).r, source.read(min(p + uint2(1, 0), last)).r),
                min(source.read(min(p + uint2(0, 1), last)).r, source.read(min(p + 1, last)).r));
  tile[lid.y * 16 + lid.x] = v;
  if (id.x < out[0].get_width() && id.y < out[0].get_height()) out[0].write(v, id);
  for (uint level = 1; level < 5; level++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = 16 >> level, step = 1u << level, h = step >> 1;
    if (any(lid >= n)) continue;
    uint2 q = lid * step;
    uint c = q.y * 16 + q.x;
    float m = min(min(tile[c], tile[c + h]), min(tile[c + h * 16], tile[c + h * 17]));
    // Written to the corner that the next level reads. Other threads of this level only touch their own cells.
    tile[c] = m;
    uint2 o = group * n + lid;
    if (o.x < out[level].get_width() && o.y < out[level].get_height()) out[level].write(m, o);
  }
}

static inline bool hiddenBehind(texture2d<float, access::read> pyramid, constant FrameUniforms& f, float2 lo, float2 hi, float nearest) {
  float2 size = float2(pyramid.get_width(), pyramid.get_height());
  lo = clamp(lo * size - 0.5, 0.0, size - 1); hi = clamp(hi * size + 0.5, 0.0, size - 1);
  float2 span = hi - lo;
  uint level = uint(clamp(ceil(log2(max(max(span.x, span.y), 1.0))), 0.0, f.lens.z - 1));
  uint2 a = uint2(lo) >> level, b = uint2(hi) >> level;
  float d = min(min(pyramid.read(a, level).r, pyramid.read(b, level).r), min(pyramid.read(uint2(b.x, a.y), level).r, pyramid.read(uint2(a.x, b.y), level).r));
  return nearest < d;
}

static inline bool boxHidden(texture2d<float, access::read> pyramid, constant FrameUniforms& f, float3 center, float3 extent) {
  float2 lo = 1e9, hi = -1e9;
  float nearest = 0;
  for (uint i = 0; i < 8; i++) {
    float4 c = f.viewProj * float4(center + extent * select(float3(-1), float3(1), bool3(i & 1, i & 2, i & 4)), 1);
    if (c.w <= f.camera.w * 1.5) return false;
    float2 uv = ndcToUV(c.xy / c.w);
    lo = min(lo, uv); hi = max(hi, uv); nearest = max(nearest, c.z / c.w);
  }
  return hiddenBehind(pyramid, f, saturate(lo), saturate(hi), nearest);
}

/// Bounds of a projected sphere after Mara and McGuire 2013.
static inline bool sphereHidden(texture2d<float, access::read> pyramid, constant FrameUniforms& f, float3 center, float r) {
  float3 c = (f.view * float4(center, 1)).xyz; c.z = -c.z;
  if (c.z < r + f.camera.w) return false;
  float3 cr = c * r;
  float czr2 = c.z * c.z - r * r, vx = sqrt(c.x * c.x + czr2), vy = sqrt(c.y * c.y + czr2);
  float2 lo = float2((vx * c.x - cr.z) / (vx * c.z + cr.x), (vy * c.y - cr.z) / (vy * c.z + cr.y)) * f.lens.xy;
  float2 hi = float2((vx * c.x + cr.z) / (vx * c.z - cr.x), (vy * c.y + cr.z) / (vy * c.z - cr.y)) * f.lens.xy;
  float2 a = saturate(float2(lo.x, -hi.y) * 0.5 + 0.5), b = saturate(float2(hi.x, -lo.y) * 0.5 + 0.5);
  return hiddenBehind(pyramid, f, a, b, f.camera.w / (c.z - r));
}

// MARK: Instance culling

kernel void cullInstances(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant CullConstants& c [[buffer(2)]],
                          device const uint* candidates [[buffer(3)]], device DrawCounters& counters [[buffer(4)]], device Task* tasks [[buffer(5)]],
                          device RayInstance* rays [[buffer(6)]], device uint* states [[buffer(7)]], texture2d<float, access::read> pyramid [[texture(0)]],
                          uint id [[thread_position_in_grid]]) {
  uint index = candidates[id];
  device const InstanceGPU& inst = s.instances[index];
  device const MeshGPU& mesh = s.meshes[inst.mesh];
  bool skinned = inst.flags & INSTANCE_SKINNED, inWorld = inst.flags & INSTANCE_WORLD;

  float3 lo = mesh.boundsMin, hi = mesh.boundsMax, center = (lo + hi) * 0.5, extent = (hi - lo) * 0.5;
  if (skinned) {
    // The rows of a skinned instance hold its bounds: its vertices are already in world space.
    center = inst.rows[0].xyz; extent = inst.rows[1].xyz;
  } else if (!inWorld) {
    center = transformPoint(inst.rows, center);
    extent = float3(dot(abs(inst.rows[0].xyz), extent), dot(abs(inst.rows[1].xyz), extent), dot(abs(inst.rows[2].xyz), extent));
  }
  float3 toCenter = center - f.camera.xyz;
  float away = length(max(abs(toCenter) - extent, 0.0)), distance = away * f.lodScale;

  // `lod` is drawn with the share `keep` of its pixels, `other` with the rest. A level beyond the last one is nothing.
  uint lod = 0, other, fade = 0;
  float keep = 1;
  if (skinned) lod = (inst.flags >> INSTANCE_LOD_SHIFT) & 3;
  else while (lod < min(mesh.lodCount, 4u) && distance >= mesh.lods[lod].maxDistance) lod++;
  other = lod;
  if (index < c.fixedInstances) {
    // Levels change over a fifth of a second, wherever the camera stops: state is current 3 bits, previous 3, share 8, frame 18.
    uint word = states[index], current = min(word & 7, mesh.lodCount), previous = min((word >> 3) & 7, mesh.lodCount);
    float share = float((word >> 6) & 255) / 255;
    if (word == 0 || ((f.frameIndex - (word >> 14)) & 0x3ffff) != 1 || (f.flags & FRAME_CUT)) { current = previous = lod; share = 1; }
    else if (share >= 1) {
      // Leave a range clearly before changing, so that small steps back and forth do nothing.
      bool near = (lod == current + 1 && distance < mesh.lods[current].maxDistance * 1.03) || (lod + 1 == current && distance > mesh.lods[lod].maxDistance * 0.97);
      if (lod != current && !near) { previous = current; current = lod; share = 0; }
    }
    if (share < 1) share = min(1.0, share + max(f.deltaTime * 5, 0.01));
    states[index] = current | previous << 3 | uint(share * 255 + 0.5) << 6 | f.frameIndex << 14;
    lod = current; other = previous; keep = share; fade = TASK_FADE_TIMED;
  } else if (!skinned && lod < mesh.lodCount && mesh.lods[lod].maxDistance < 1e6) {
    // Things without a memory dissolve over the last part of the range.
    keep = 1 - saturate((distance / mesh.lods[lod].maxDistance - c.fadeStart) / (1 - c.fadeStart));
    if (keep < 1) other = lod + 1;
  }
  if (lod >= mesh.lodCount && (keep >= 1 || other >= mesh.lodCount)) return;
  uint seen = keep < 0.5 ? other : lod;    // by rays

  // Rays see everything around the camera, not just what is on screen. What they see must not depend on the zoom, and above all it must
  // never run into the limit: the threads would race for the last places, and shadows would come and go from frame to frame.
  // Furniture would fill most of the scene, which is built anew for every frame. Through the windows of another building its shadows only
  // show from nearby, but across a hall they do from one end to the other.
  float radius = length(extent);
  bool furniture = index < c.fixedInstances && !inWorld && !(inst.flags & INSTANCE_OUTDOOR), home = all(center > c.homeMin.xyz) && all(center < c.homeMax.xyz);
  if (radius > away * c.raySize && seen < mesh.lodCount && !(furniture && away > (home ? c.homeRays : c.roomRays))) {
    for (uint k = 0; k < 3; k++) {
      ulong blas = skinned ? (k == 0 ? inst.blas : 0) : mesh.lods[seen].blas[k];
      if (blas == 0 || (k == CLASS_ALPHA && (mesh.flags & MESH_LEAVES_FALL) && f.foliage < 0.5)) continue;
      uint slot = atomic_fetch_add_explicit(&counters.rayInstances, 1, memory_order_relaxed);
      if (slot >= c.rayCapacity) break;
      device RayInstance& r = rays[slot];
      if (inWorld || skinned) {
        float2 t = skinned ? float2(1, 0) : mesh.rayTurn;
        r.columns[0] = float3(t.x, 0, t.y); r.columns[1] = float3(0, 1, 0); r.columns[2] = float3(-t.y, 0, t.x); r.columns[3] = float3(0);
      } else {
        for (uint j = 0; j < 4; j++) r.columns[j] = float3(inst.rows[0][j], inst.rows[1][j], inst.rows[2][j]);
      }
      r.options = 2 | 4;       // front faces are counter-clockwise, everything is opaque
      r.mask = skinned ? MASK_CHARACTER : k == CLASS_OPAQUE ? MASK_OPAQUE : k == CLASS_ALPHA ? MASK_ALPHA : MASK_GLASS;
      r.functionTableOffset = 0;
      r.userID = index << 4 | k << 2 | seen;
      r.blas = blas;
    }
  }

  for (uint i = 0; i < 4; i++) if (dot(f.frustum[i].xyz, toCenter) + dot(abs(f.frustum[i].xyz), extent) < 0) return;
  if (boxHidden(pyramid, f, center, extent)) return;
  atomic_fetch_add_explicit(&counters.visibleInstances, 1, memory_order_relaxed);

  uint visibility = (inst.flags >> INSTANCE_VISIBILITY_SHIFT) & 255;
  if (visibility == 0) return;
  for (uint pass = 0; pass < 2; pass++) {
    uint level = pass ? other : lod;
    if (level >= mesh.lodCount || (pass && keep >= 1)) continue;
    uint info = level | uint(keep * 255 + 0.5) << TASK_FADE_SHIFT | (pass ? TASK_FADE_INVERTED : 0) | fade;
    for (uint k = 0; k < 3; k++) {
      uint count = mesh.lods[level].count[k];
      if (count == 0) continue;
      uint list = skinned ? LIST_SKINNED : k == CLASS_GLASS ? LIST_GLASS : k == CLASS_ALPHA ? LIST_ALPHA
        : (inst.flags & INSTANCE_MOVING) || keep < 1 || visibility < 255 ? LIST_DYNAMIC : LIST_STATIC;
      uint n = (count + 31) / 32, base = atomic_fetch_add_explicit(&counters.draws[list].x, n, memory_order_relaxed);
      for (uint j = 0; j < n && base + j < c.taskCapacity; j++)
        tasks[list * c.taskCapacity + base + j] = Task{index, info, mesh.lods[level].start[k] + j * 32, min(count - j * 32, 32u)};
    }
  }
}

/// Clamps the counters, because they are read as indirect arguments.
kernel void cullFinish(constant CullConstants& c [[buffer(2)]], device DrawCounters& counters [[buffer(4)]]) {
  counters.wantedTasks = 0;
  for (uint i = 0; i < LIST_COUNT; i++) {
    uint n = atomic_load_explicit(&counters.draws[i].x, memory_order_relaxed);
    counters.wantedTasks = max(counters.wantedTasks, n);
    atomic_store_explicit(&counters.draws[i].x, min(n, c.taskCapacity), memory_order_relaxed);
  }
  uint n = atomic_load_explicit(&counters.rayInstances, memory_order_relaxed);
  counters.wantedRayInstances = n;
  atomic_store_explicit(&counters.rayInstances, min(n, c.rayCapacity), memory_order_relaxed);
}

// MARK: Meshlets

struct Payload { uint instance, info; uint meshlets[32]; };

[[object, max_total_threadgroups_per_mesh_grid(32)]]
void meshletCull(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], device const Task* tasks [[buffer(3)]],
                 device DrawCounters& counters [[buffer(4)]], texture2d<float, access::read> pyramid [[texture(0)]],
                 object_data Payload& payload [[payload]], mesh_grid_properties grid,
                 uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  device const Task& t = tasks[group];
  device const InstanceGPU& inst = s.instances[t.instance];
  device const MeshGPU& mesh = s.meshes[inst.mesh];
  bool visible = lid < t.count;
  uint triangles = 0;
  if (visible) {
    MeshletGPU m = mesh.meshlets[t.start + lid];
    triangles = m.triangleCount;
    if (!(inst.flags & INSTANCE_SKINNED)) {
      float3 center = m.center, axis = float3(char3(m.cone.xyz)) / 127;
      float radius = m.radius;
      if (!(inst.flags & INSTANCE_WORLD)) {
        center = transformPoint(inst.rows, center);
        radius *= sqrt(max3(float3(length_squared(inst.rows[0].xyz), length_squared(inst.rows[1].xyz), length_squared(inst.rows[2].xyz))) + 1e-6);
        axis = transformNormal(inst.rows, axis);
      }
      float3 d = center - f.camera.xyz;
      for (uint i = 0; i < 4; i++) visible = visible && dot(f.frustum[i].xyz, d) > -radius;
      if (m.cone.w < 127) visible = visible && dot(d, axis) < float(m.cone.w) / 127 * length(d) + radius;
      visible = visible && !sphereHidden(pyramid, f, center, radius);
    }
  }
  uint slot = simd_prefix_exclusive_sum(uint(visible)), total = simd_sum(uint(visible));
  uint drawn = simd_sum(visible ? triangles : 0);
  if (visible) payload.meshlets[slot] = t.start + lid;
  if (lid == 0) {
    payload.instance = t.instance; payload.info = t.info;
    atomic_fetch_add_explicit(&counters.visibleTriangles, drawn, memory_order_relaxed);
    grid.set_threadgroups_per_grid(uint3(total, 1, 1));
  }
}

constant bool MOVING [[function_constant(0)]];    // writes its own motion vectors
constant bool DISCARDS [[function_constant(1)]];  // alpha test, LOD dither or dissolve
constant bool SKINNED [[function_constant(2)]];

struct VertexOut {
  float4 position [[position]];
  float3 world;
  float3 prevWorld [[function_constant(MOVING)]];
  float3 normal;
  half4 tangent;
  float2 uv;
  half4 color;
};
struct PrimitiveOut { uint instance [[flat]]; uint material [[flat]]; uint info [[flat]]; };
struct FragmentIn { VertexOut v; PrimitiveOut p; };
using MeshOut = metal::mesh<VertexOut, PrimitiveOut, 64, 124, topology::triangle>;

[[mesh]]
void meshletMesh(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], object_data const Payload& payload [[payload]],
                 MeshOut out, uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  device const InstanceGPU& inst = s.instances[payload.instance];
  device const MeshGPU& mesh = s.meshes[inst.mesh];
  device const MeshletGPU& m = mesh.meshlets[payload.meshlets[group]];
  device const Material& material = s.materials[m.material];
  if (lid == 0) out.set_primitive_count(m.triangleCount);

  if (lid < m.vertexCount) {
    uint index = mesh.meshletVertices[m.vertexStart + lid];
    VertexAttributes a = mesh.attributes[index];
    float3 p, prev, normal; float4 tangent;
    if (SKINNED) {
      uint k = inst.vertexStart + index - mesh.lods[payload.info & 3].vertexStart;
      p = s.skinnedPositions[k]; prev = s.skinnedPrevPositions[k];
      uint2 frame = s.skinnedFrames[k];
      normal = unpackNormal(frame.x); tangent = unpackTangent(frame.y);
    } else {
      p = mesh.positions[index]; normal = unpackNormal(a.normal); tangent = unpackTangent(a.tangent);
      if (!(inst.flags & INSTANCE_WORLD)) {
        float3 local = p;
        p = transformPoint(inst.rows, local); prev = MOVING ? transformPoint(inst.prevRows, local) : p;
        normal = transformNormal(inst.rows, normal);
        tangent.xyz = normalize(transformVector(inst.rows, tangent.xyz) + 1e-9);
      } else prev = p;
    }
    bool pane = (material.flags & MATERIAL_PANE) && (inst.flags & (INSTANCE_WORLD | INSTANCE_PANES)), broken = pane && paneBroken(s, inst, a.color);
    float4 color = unpack_unorm4x8_to_float(a.color);
    // Broken glass is told from its red: 0 is a plain hole, 0.25 one with an outline, see paneRest.
    if (pane) color = !broken ? float4(1, 0, 0, 0.5) : (inst.flags & INSTANCE_PANES) && (a.color & PANE_OUTLINE) ? float4(0.25, color.gb, color.r) : float4(0, 0, 0, 0.5);
    if (!SKINNED && !pane && color.b > 0) {
      if (MOVING) prev += windOffset(f, prev, color.b, f.wind.w);
      p += windOffset(f, p, color.b, f.wind.z);
    }
    VertexOut v;
    v.position = f.viewProj * float4(p, 1);
    v.position.xy += f.jitter * v.position.w;
    // Leaves that have fallen collapse to nothing. All corners of a leaf share their random value.
    if (DISCARDS && (material.flags & MATERIAL_SEASONAL) && color.a >= f.foliage) v.position = float4(NAN);
    if (broken && ((material.flags & MATERIAL_GLASS) || ((inst.flags & INSTANCE_PANES) && (a.color & PANE_GONE)))) v.position = float4(NAN);
    v.world = p;
    if (MOVING) v.prevWorld = prev;
    v.normal = normal;
    v.tangent = half4(tangent);
    v.uv = float2(a.uv) * material.uvScale;
    v.color = half4(color);
    out.set_vertex(lid, v);
  }
  for (uint i = lid; i < min(uint(m.triangleCount), 124u); i += 64) {
    uint t = mesh.meshletTriangles[m.triangleStart + i];
    out.set_index(i * 3, t & 255); out.set_index(i * 3 + 1, (t >> 8) & 255); out.set_index(i * 3 + 2, (t >> 16) & 255);
    out.set_primitive(i, PrimitiveOut{payload.instance, m.material, payload.info});
  }
}

// MARK: G-buffer

struct GBuffer {
  half4 albedo [[color(0)]];
  float2 normal [[color(1)]];
  half4 material [[color(2)]];
  half3 emissive [[color(3)]];
  float2 motion [[color(4)]];
};

static inline float gradientNoise(float2 pixel, uint frame) {
  pixel += 5.588238 * float(frame & 63);
  return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

struct Shaded { float3 albedo; float alpha; float3 normal; float occlusion, roughness, metallic; float3 emissive; };

static inline Shaded sampleMaterial(device const Material& m, float2 uv, float mipBias) {
  constexpr sampler smp(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(6));
  Shaded r;
  float4 c = m.baseColor;
  if (m.flags & MATERIAL_ALBEDO_MAP) c *= float4(m.albedo.sample(smp, uv, bias(mipBias)));
  r.albedo = c.rgb; r.alpha = c.a;
  r.normal = float3(0, 0, 1);
  if (m.flags & MATERIAL_NORMAL_MAP) {
    r.normal.xy = float2(m.normal.sample(smp, uv, bias(mipBias)).xy) * 2 - 1;
    r.normal.z = sqrt(saturate(1 - dot(r.normal.xy, r.normal.xy)));
  }
  r.occlusion = 1; r.roughness = m.roughness; r.metallic = m.metallic;
  if (m.flags & MATERIAL_ORM_MAP) {
    float3 orm = float3(m.orm.sample(smp, uv, bias(mipBias)).rgb);
    r.occlusion = orm.r; r.roughness *= orm.g; r.metallic *= orm.b;
  }
  r.emissive = m.emissive;
  if (m.flags & MATERIAL_EMISSIVE_MAP) r.emissive *= float3(m.emissiveMap.sample(smp, uv, bias(mipBias)).rgb);
  return r;
}

/// Noise as in valueNoise, with its slope in y and z.
static inline float3 valueNoiseSlope(float2 p) {
  float2 i = floor(p), t = p - i, u = t * t * (3 - 2 * t), du = 6 * t * (1 - t);
  uint2 k = uint2(int2(i) + 65536);
  float a = hash2(k) * 0x1p-32, b = hash2(k + uint2(1, 0)) * 0x1p-32 - a, c = hash2(k + uint2(0, 1)) * 0x1p-32 - a, d = hash2(k + 1) * 0x1p-32 - a - b - c;
  return float3(a + b * u.x + c * u.y + d * u.x * u.y, du * (float2(b, c) + d * u.yx));
}

struct Snow { float cover, rim; float2 slope; };

/// The cover of snowAmount as it looks from close by: it has a grainy edge, starts in the joints of the ground and is a layer with a surface of its own.
/// hollow: 1 deep in a joint. pixel: mean size of a pixel on the ground in metres; what is finer than that is left out.
static inline Snow snowLayer(constant FrameUniforms& f, constant Scene& s, float3 p, float3 n, float hollow, float pixel, bool leaves) {
  Snow r = {0, 0, 0};
  float lies = snowHold(p, n, leaves);
  if (f.snowCover <= 0 || lies <= 0) return r;
  lies *= openToSky(f, s, p, n);
  if (lies <= 0) return r;
  float3 a = valueNoiseSlope(p.xz * 1.7), b = valueNoiseSlope(p.xz * 7.1 + 3);
  // From far away only the drifts are left of the pattern.
  float patches = saturate(1.5 - pixel * 2.2), small = saturate(1.5 - pixel * 9);
  float edge = 0.5 + (a.x - 0.5) * 0.6 * patches + (b.x - 0.5) * 0.4 * small + snowMelt(f, p, leaves);
  float2 slope = a.yz * (0.6 * 1.7 * patches) + b.yz * (0.4 * 7.1 * small);
  float crumbs = saturate(1.5 - pixel * 18), fine = saturate(1.5 - pixel * 40), grain = saturate(1.5 - pixel * 130), sharp = saturate(1.5 - pixel * 6);
  if (crumbs > 0) { float3 c = (valueNoiseSlope(p.xz * 15 + 5) - float3(0.5, 0, 0)) * (0.16 * crumbs); edge += c.x; slope += c.yz * 15; }
  if (fine > 0) { float3 c = (valueNoiseSlope(p.xz * 34 + 7) - float3(0.5, 0, 0)) * (0.16 * fine); edge += c.x; slope += c.yz * 34; }
  if (grain > 0) { float3 c = (valueNoiseSlope(p.xz * 95 + 1) - float3(0.5, 0, 0)) * (0.12 * grain); edge += c.x; slope += c.yz * 95; }
  float x = f.snowCover * 1.6 - edge - 0.2 + (hollow - 0.15) * 0.22 * crumbs;
  r.cover = saturate(x * mix(2.5, 8.0, sharp) + 0.5) * lies;
  r.rim = saturate(1 + x * 5) * sharp * lies;
  r.slope = slope * mix(0.035, 0.012, saturate(x * 3));        // a lip at the edge, gentle waves further in
  return r;
}

/// Lets the temporal filter blend between levels of detail.
static inline bool ditheredAway(constant FrameUniforms& f, uint info, float2 pixel) {
  float keep = float((info >> TASK_FADE_SHIFT) & 255) / 255, noise = gradientNoise(pixel, info & TASK_FADE_TIMED ? f.frameIndex : 0);
  return (info & TASK_FADE_INVERTED) ? noise < keep : noise > keep;
}

/// Whoever stands in the camera's way fades within a few frames. The temporal filter turns the pattern into an even veil.
static inline bool thinnedAway(constant FrameUniforms& f, device const InstanceGPU& inst, float2 pixel) {
  return (inst.flags & INSTANCE_THIN) && gradientNoise(pixel, f.frameIndex) * 255 >= float((inst.flags >> INSTANCE_VISIBILITY_SHIFT) & 255);
}

/// Jagged pieces that stay in the frame of a broken pane. p is the place on it, -1 to 1 from edge to edge. Below 0 is the hole; the pieces begin at 0.
static inline float paneRest(float2 p, uint seed) {
  float most = -1;
  for (uint k = 0; k < 4; k++) {
    float away = 1 - (k & 2 ? p.y : p.x) * (k & 1 ? -1 : 1), along = (k & 2 ? p.x : p.y) * 3 + 8;
    uint cell = uint(along), h = hash2(uint2(cell + k * 32, seed));
    float x = along - float(cell), tip = 0.15 + 0.7 * float(h & 255) / 255, size = 0.07 + 0.55 * sq(float((h >> 8) & 255) / 255);
    most = max(most, size * (x < tip ? x / tip : (1 - x) / (1 - tip)) + 0.02 - away);
  }
  return most;
}

fragment GBuffer gbufferFragment(FragmentIn in [[stage_in]], bool front [[front_facing]], constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]]) {
  VertexOut v = in.v;
  device const InstanceGPU& inst = s.instances[in.p.instance];
  device const Material& m = s.materials[in.p.material];
  uint flags = m.flags;
  if (DISCARDS && (ditheredAway(f, in.p.info, v.position.xy) || thinnedAway(f, inst, v.position.xy))) discard_fragment();

  // Leaves take a softer mip: their edges would crawl otherwise. The mips keep the covered area constant.
  Shaded r = sampleMaterial(m, v.uv, flags & MATERIAL_ALPHA_TEST ? max(f.mipBias, -0.5) : f.mipBias);
  if (DISCARDS && (flags & MATERIAL_ALPHA_TEST) && r.alpha < m.alphaCutoff) discard_fragment();

  float3 N = normalize(v.normal);
  // Leaves keep the normal of the crown on both sides, so that they do not flash when they turn over. So do strands of hair and fur.
  // People are drawn from both sides: without this, the inside of a coat would be lit by the sky behind it.
  if (!front && !(flags & MATERIAL_FOLIAGE) && ((flags & MATERIAL_TWO_SIDED) || (SKINNED && !(flags & MATERIAL_ALPHA_TEST)))) N = -N;
  float3 T = float3(v.tangent.xyz); T = normalize(T - N * dot(N, T) + 1e-6);
  float3 B = cross(N, T) * float(v.tangent.w);
  float3 n = normalize(T * r.normal.x + B * r.normal.y + N * r.normal.z);

  float4 color = float4(v.color), tint = unpack_unorm4x8_to_float(inst.tint);
  bool broken = (flags & MATERIAL_PANE) && (inst.flags & (INSTANCE_WORLD | INSTANCE_PANES)) && color.r < 0.5;
  float rest = -1;
  if (broken) {
    if (color.r > 0.1) rest = paneRest(color.gb * 2 - 1, inst.vertexStart + uint(color.a * 255 + 0.5));
    color = float4(1, 0, 0, 0.5);
  }
  float3 albedo = r.albedo * tint.rgb;
  float occlusion = r.occlusion * color.r, roughness = r.roughness, metallic = r.metallic;
  float3 emissive = r.emissive;
  if (flags & MATERIAL_LAMPLIT) { emissive *= albedo * sq(color.g); color.g = 0; }
  if (flags & MATERIAL_DAYLIT) emissive *= daylight(f);
  uint model = (flags & MATERIAL_FOLIAGE) ? SHADE_FOLIAGE : (flags & MATERIAL_SKIN) ? SHADE_SKIN : (flags & MATERIAL_CLOTH) ? SHADE_CLOTH : !SKINNED && color.b > 0.004 ? SHADE_WOOD : SHADE_DEFAULT;

  if (broken) {
    emissive = 0;
    // Alpha tested glass has something behind it: the hole is cut out.
    if (DISCARDS && rest < 0 && (flags & MATERIAL_ALPHA_TEST)) discard_fragment();
    // Glass with nothing modelled behind it: a hole that one cannot see into. The edges of what is left catch the light.
    if (rest < 0) { albedo = 0.01; roughness = 1; metallic = 0; n = N; }
    else if (rest < 0.02) { albedo = float3(0.42, 0.5, 0.48); roughness = 0.3; metallic = 0; }
  }
  if (!SKINNED) {
    // Large surfaces repeat their texture many times. Slow variation in brightness hides that.
    if (flags & MATERIAL_METRIC) albedo *= 0.88 + 0.24 * mix(valueNoise(v.world.xz * 0.21 + v.world.y * 0.13), valueNoise(v.world.xz * 0.9 + v.world.y * 0.7), 0.35);
    albedo *= 0.9 + 0.2 * color.a;
    albedo *= 1 - 0.45 * color.g;
    roughness = mix(roughness, max(roughness, 0.8), color.g * 0.7);
  }

  if ((inst.flags & INSTANCE_OUTDOOR) && !(flags & MATERIAL_NO_SNOW)) {
    Snow layer = {0, 0, 0};
    if (f.snowCover > 0) {
      layer = snowLayer(f, s, v.world, normalize(mix(N, n, 0.5)), saturate((1 - r.occlusion) * 1.5), sqrt(length(dfdx(v.world)) * length(dfdy(v.world))), model == SHADE_FOLIAGE);
      albedo *= 1 - 0.3 * layer.rim * (1 - metallic);           // the ground is wet where snow melts
    }
    float snow = layer.cover;
    float open = f.wetness > 0 ? openToSky(f, s, v.world, N) * f.wetness : 0;
    if (open > 0) {
      float puddle = smoothstep(0.55, 0.75, valueNoise(v.world.xz * 0.31) * 0.7 + valueNoise(v.world.xz * 1.9) * 0.3 + open * 0.25) * smoothstep(0.96, 0.995, N.y) * open;
      float porous = saturate(roughness * 1.5 - 0.3) * (1 - metallic);
      albedo *= 1 - 0.5 * open * porous;
      roughness = mix(roughness, roughness * 0.45, open);
      roughness = mix(roughness, 0.05, puddle);
      n = normalize(mix(n, N, puddle * 0.95));
    }
    if (snow > 0) {
      albedo = mix(albedo, SNOW_ALBEDO, snow); roughness = mix(roughness, 0.72, snow); metallic *= 1 - snow;
      occlusion = mix(occlusion, 1.0, snow * 0.6); emissive *= 1 - snow;
      n = normalize(mix(n, normalize(N + float3(layer.slope.x, 0, layer.slope.y)), snow));
      if (snow > 0.5 && !isPlant(model)) model = SHADE_SNOW;
    }
  }

  float3 V = normalize(f.camera.xyz - v.world);
  float rim = pow(1 - saturate(dot(N, V)), 3.0);
  uint visibility = (inst.flags >> INSTANCE_VISIBILITY_SHIFT) & 255;
  if (DISCARDS && visibility < 255 && !(inst.flags & INSTANCE_THIN)) {
    // Somebody is swept away in a whirl of snow: dissolve from noise, with a frosted edge.
    float3 q = v.world * 9;
    float a = float(visibility) / 255, d = valueNoise(q.xy + q.z * 1.7) * 0.6 + valueNoise(q.zy * 2.3 + q.x) * 0.4;
    if (d > a) discard_fragment();
    float edge = smoothstep(0.16, 0.0, a - d);
    albedo = mix(albedo, SNOW_ALBEDO, edge); emissive += edge * float3(0.7, 0.9, 1.2);
  }
  float3 glow = float3(inst.glow);
  emissive += glow * (0.12 + 0.88 * rim);
  if (inst.hitFlash > 0) {
    // Snow bursts on somebody who is hit. That makes them white and not bright: at night, light of a fixed strength would turn them into a lamp.
    float white = float(inst.hitFlash) * (0.55 + 0.4 * rim);
    albedo = mix(albedo, SNOW_ALBEDO, white); roughness = mix(roughness, 0.8, white); metallic *= 1 - white;
    emissive += float(inst.hitFlash) * rim * 0.15 * float3(1.0, 1.1, 1.25);
  }

  // Normals that vary within a pixel widen highlights instead of flickering.
  float3 dx = dfdx(n), dy = dfdy(n);
  roughness = saturate(sqrt(sq(roughness) + min(0.18, 0.35 * (dot(dx, dx) + dot(dy, dy)))));

  bool moving = SKINNED || (MOVING && any(v.world != v.prevWorld));
  if (isPlant(model)) metallic = color.b / MAX_SWAY;
  GBuffer o;
  o.albedo = half4(half3(saturate(albedo)), broken && rest < 0 ? HOLE : half(max(occlusion, 0.004)));
  o.normal = octEncode(n);
  o.material = packMaterial(roughness, metallic, model | (moving ? SHADE_MOVING : 0), N);
  o.emissive = half3(emissive);
  float2 ndc = float2(v.position.x * f.invRenderSize.x * 2 - 1, 1 - v.position.y * f.invRenderSize.y * 2) - f.jitter;
  o.motion = motionVector(f, ndc, MOVING ? v.prevWorld : v.world);
  return o;
}

// MARK: Glass

struct GlassOut { half4 tint [[color(0)]]; float4 normal [[color(1)]]; };

/// The nearest pane in each pixel. The lighting pass adds reflection and tint to what lies behind it.
fragment GlassOut glassFragment(FragmentIn in [[stage_in]], bool front [[front_facing]], constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]],
                                depth2d<float, access::read> opaque [[texture(1)]]) {
  VertexOut v = in.v;
  if (v.position.z < opaque.read(uint2(v.position.xy))) discard_fragment();
  if (ditheredAway(f, in.p.info, v.position.xy) || thinnedAway(f, s.instances[in.p.instance], v.position.xy)) discard_fragment();
  device const Material& m = s.materials[in.p.material];
  Shaded r = sampleMaterial(m, v.uv, f.mipBias);
  float3 N = normalize(v.normal);
  if (!front) N = -N;
  float3 T = float3(v.tangent.xyz); T = normalize(T - N * dot(N, T) + 1e-6);
  float3 n = normalize(T * r.normal.x + cross(N, T) * float(v.tangent.w) * r.normal.y + N * r.normal.z);
  GlassOut o;
  o.tint = half4(half3(r.albedo), half(r.alpha));
  o.normal = float4(octEncode(n), r.roughness, (m.flags & MATERIAL_FROSTED) ? 1 : 0);
  return o;
}

// MARK: Background

/// Fills the motion of the sky, which only depends on how the camera turns.
struct BackgroundOut { float4 position [[position]]; };
vertex BackgroundOut backgroundVertex(uint id [[vertex_id]]) {
  float2 p = float2((id << 1) & 2, id & 2) * 2 - 1;
  return BackgroundOut{float4(p, 0, 1)};
}
fragment GBuffer backgroundFragment(BackgroundOut in [[stage_in]], constant FrameUniforms& f [[buffer(0)]]) {
  GBuffer o = {};
  float2 ndc = float2(in.position.x * f.invRenderSize.x * 2 - 1, 1 - in.position.y * f.invRenderSize.y * 2) - f.jitter;
  float4 p = f.prevViewProj * float4(viewRay(f, ndc), 0);
  o.motion = p.w > 1e-4 ? ndcToUV(p.xy / p.w) - ndcToUV(ndc) : float2(0);
  return o;
}
