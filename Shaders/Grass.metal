// Blades of grass on lawns near the camera, and fallen leaves between them. Needs Geometry (for the G-buffer and the occlusion test) and EffectsCommon.
//
// A lawn is cut into patches of 2 x 2 m. Every blade has a fixed place in its patch and a fixed rank. The farther away a patch is, the
// fewer ranks grow there and the wider their blades are, so the covered area falls off slowly until only the ground texture is left.
// Structs are mirrored in Sources/HFRender/Effects/Grass.swift.

struct GrassConstants {
  float4 wind;          // direction xz, strength 0 to 1, height of a blade in m
  float4 look;          // share of dry blades, frost on the tips, fallen leaves for each square metre, how brown those are
  float4 reach;         // up to where the lawn is dense, where blades end, most blades in a patch, width of a pixel at 1 m
  uint4 ground;         // material of lawns and of artificial turf, people near the camera, 0
  float4 walkers[32];   // feet of people and where they have just been, w: radius
};
struct GrassPatch { float2 corner; float low, high; uint first, count, kind, seed; };
struct GrassTriangle { float4 a, b, c; };

constant float PATCH = 2.0;
constant uint BLADE_VERTICES = 224, BLADE_TRIANGLES = 160;

struct GrassPayload { uint index; uint walkers; ushort perGroup, corners; };

/// Share of all ranks that grow at a distance.
static inline float grassDensity(constant GrassConstants& g, float d) {
  float near = g.reach.x, far = g.reach.y;
  return min(1.0, pow(near / max(d, near), 1.22)) * smoothstep(far, far * 0.6, d);
}

[[object, max_total_threadgroups_per_mesh_grid(128)]]
void grassObject(constant FrameUniforms& f [[buffer(0)]], constant GrassConstants& g [[buffer(2)]], device const GrassPatch* patches [[buffer(3)]], device const uint* visible [[buffer(5)]],
                 texture2d<float, access::read> pyramid [[texture(0)]], object_data GrassPayload& payload [[payload]], mesh_grid_properties grid, uint id [[threadgroup_position_in_grid]]) {
  uint index = visible[id];
  device const GrassPatch& p = patches[index];
  float3 lo = float3(p.corner.x, p.low, p.corner.y), hi = float3(p.corner.x + PATCH, p.high + 0.16, p.corner.y + PATCH), c = (lo + hi) * 0.5, e = (hi - lo) * 0.5;
  float3 o = f.camera.xyz;
  float d = length(max(abs(o - c) - e, 0.0));
  if (d > 1.5 && boxHidden(pyramid, f, c, e)) { grid.set_threadgroups_per_grid(uint3(0)); return; }
  uint walkers = 0;
  for (uint i = 0; i < min(g.ground.z, 32u); i++) if (all(abs(g.walkers[i].xyz - c) < e + float3(0.7, 1.2, 0.7))) walkers |= 1u << i;
  float blades = grassDensity(g, d) * g.reach.z;
  payload.index = index; payload.walkers = walkers;
  payload.corners = d < 5 ? 7 : d < 14 ? 5 : 3;
  payload.perGroup = d < 5 ? 32 : d < 14 ? 44 : 64;
  grid.set_threadgroups_per_grid(uint3(uint(ceil(blades / float(payload.perGroup))), 1, 1));
}

struct GrassVertex {
  float4 position [[position]];
  float3 before;
  half3 normal;
  half3 ground [[flat]];
  half4 color;             // a: occlusion
  half4 place;             // across and along a blade or a leaf, how much it belongs to the ground, 1 for leaves and -1 for blades that are shaded like the ground
};
struct GrassFragment { GrassVertex v; };
using GrassMesh = metal::mesh<GrassVertex, void, BLADE_VERTICES, BLADE_TRIANGLES, topology::triangle>;

/// Height and normal of the lawn at a point of a patch, and whether it is artificial turf: a patch can hold both. False where nothing grows.
static inline bool lawnAt(device const GrassTriangle* triangles, device const GrassPatch& patch, float2 q, thread float& y, thread float3& n, thread bool& turf) {
  for (uint i = patch.first; i < patch.first + min(patch.count, 4096u); i++) {
    float3 a = triangles[i].a.xyz, b = triangles[i].b.xyz, c = triangles[i].c.xyz;
    float2 u = b.xz - a.xz, v = c.xz - a.xz, w = q - a.xz;
    float det = u.x * v.y - u.y * v.x, s = (w.x * v.y - w.y * v.x) / det, t = (u.x * w.y - u.y * w.x) / det;
    if (s < 0 || t < 0 || s + t > 1) continue;
    y = a.y + (b.y - a.y) * s + (c.y - a.y) * t;
    n = normalize(cross(b - a, c - a));
    if (n.y < 0) n = -n;
    turf = triangles[i].a.w > 0.5;
    return true;
  }
  return false;
}

/// How far the wind bends a blade, and its trembling. Gusts run over the lawn as waves.
static inline float2 grassWind(constant GrassConstants& g, texture3d<half> noise, float2 p, float time, float phase, float calm) {
  float2 along = g.wind.xy;
  float wave = noise3(noise, float3(p * 0.035 - along * time * 0.11, time * 0.02), 1).a, ripple = noise3(noise, float3(p * 0.16 - along * time * 0.42, 0.4 + time * 0.05), 1).a;
  float gust = smoothstep(0.3, 0.75, wave) * 0.75 + smoothstep(0.35, 0.7, ripple) * 0.35;
  float tremble = sin(time * (7 + phase * 5) + phase * 40) * 0.10 * gust * (1 - calm);
  float bend = g.wind.z * (0.18 + gust * 1.05) + tremble * g.wind.z;
  return along * bend + float2(-along.y, along.x) * tremble * 0.6 * g.wind.z;
}

[[mesh]]
void grassMesh(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant GrassConstants& g [[buffer(2)]], device const GrassPatch* patches [[buffer(3)]],
               device const GrassTriangle* triangles [[buffer(4)]], texture3d<half> noise [[texture(1)]], object_data const GrassPayload& payload [[payload]], GrassMesh out,
               uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint corners = clamp(uint(payload.corners), 3u, 7u), per = min(uint(payload.perGroup), 64u), sides = corners - 2;
  if (lid == 0) out.set_primitive_count(per * sides);
  if (lid >= per) return;
  for (uint i = 0; i < sides; i++) {
    uint t = (lid * sides + i) * 3, v = lid * corners + i;
    out.set_index(t, v); out.set_index(t + 1, v + ((i & 1) ? 2 : 1)); out.set_index(t + 2, v + ((i & 1) ? 1 : 2));
  }

  device const GrassPatch& patch = patches[payload.index];
  uint rank = group * per + lid, h = pcg(patch.seed + rank * 7919), h2 = pcg(h), h3 = pcg(h2);
  float r0 = float(h & 0xffff) / 65535, r1 = float(h >> 16) / 65535, r2 = float(h2 & 0xffff) / 65535, r3 = float(h2 >> 16) / 65535, r4 = float(h3 & 0xffff) / 65535, r5 = float(h3 >> 16) / 65535;
  // Any first part of this sequence covers the patch evenly.
  float2 q = fract(float2(float(patch.seed & 0xffff), float(patch.seed >> 16)) / 65535 + float(rank) * float2(0.7548776662, 0.5698402910) + (float2(r0, r1) - 0.5) * 0.05);
  // Blades stand in clumps.
  // The cells of the clumps are turned against the axes and are not all as strong, so no rows show.
  const float2x2 skew = float2x2(float2(0.829, 0.559), float2(-0.559, 0.829));
  float2 at = patch.corner + q * PATCH, cell = floor(at * skew / 0.13);
  uint clump = hash2(uint2(int2(cell)) + 77);
  float2 middle = skew * ((cell + float2(clump & 255, (clump >> 8) & 255) / 255) * 0.13);
  at = mix(at, middle, (0.15 + 0.55 * float((clump >> 16) & 255) / 255) * (0.4 + 0.8 * r5));
  bool turf = false;
  float y = 0; float3 up = float3(0, 1, 0);
  bool grows = lawnAt(triangles, patch, at, y, up, turf);
  float3 root = float3(at.x, y, at.y), eye = f.camera.xyz - root;
  float d = length(eye), keep = grows ? saturate((grassDensity(g, d) - (float(rank) + 0.5) / g.reach.z) * 9) : 0;
  float cover = grows && f.snowCover > 0 ? snowAmount(f, s, root, up) : 0;
  keep *= 1 - smoothstep(0.35, 0.95, cover);
  if (keep <= 0.02) {
    GrassVertex v = {};
    v.position = float4(NAN);
    for (uint i = 0; i < corners; i++) out.set_vertex(lid * corners + i, v);
    return;
  }

  // Shape: patches of taller grass, a few tufts, no two blades alike.
  float tall = valueNoise(at * 1.3 + 9), tuft = smoothstep(0.80, 0.92, valueNoise(at * 2.7 + 40)) * (turf ? 0 : 1);
  float height = g.wind.w * (turf ? 0.6 + 0.15 * r2 : (0.55 + 0.85 * r2) * (0.75 + 0.5 * tall) + tuft * (0.35 + 0.6 * r3)) * keep;
  float width = max((turf ? 0.0045 : mix(0.0042, 0.0085, r3)) * (1 + tuft * 0.2), g.reach.w * d * 1.4) * min(1.0, keep * 2);
  float turn = 2 * PI * r4;
  float2 facing = float2(cos(turn), sin(turn));
  float lean = mix(0.12, 1.15, r5 * r5) * (turf ? 0.35 : 1.0) + tuft * 0.15;
  float calm = smoothstep(4.0, 14.0, d);
  float2 now = grassWind(g, noise, at, f.wind.z, r2, calm), old = grassWind(g, noise, at, f.wind.w, r2, calm);
  float2 push = 0; float flat = 0;
  for (uint w = payload.walkers; w != 0; w &= w - 1) {
    float4 k = g.walkers[ctz(w)];
    float2 away = at - k.xz;
    float l = length(away), near = saturate(1 - l / k.w) * saturate(1 - abs(k.y - y) * 2);
    push += away / max(l, 0.02) * near * 2.0; flat = max(flat, near);
  }
  // Seen from above or edge-on, a blade turns a little towards the eye, so it never thins out to nothing.
  float2 side = float2(-facing.y, facing.x), across = normalize(float2(-eye.z, eye.x) + 1e-4);
  if (dot(side, across) < 0) across = -across;
  side = normalize(mix(side, across, d < 5 ? 0.35 : 0.75));

  // Colour from the ground under the root, so a lawn stays one lawn.
  device const Material& m = s.materials[turf ? g.ground.y : g.ground.x];
  constexpr sampler smp(filter::linear, mip_filter::linear, address::repeat);
  float3 base = m.baseColor.rgb;
  if (m.flags & MATERIAL_ALBEDO_MAP) base *= float3(m.albedo.sample(smp, at * m.uvScale, level(5)).rgb);
  if (m.flags & MATERIAL_METRIC) base *= 0.88 + 0.24 * mix(valueNoise(at * 0.21 + y * 0.13), valueNoise(at * 0.9 + y * 0.7), 0.35);
  float far = smoothstep(3.0, g.reach.y * 0.48, d);
  float3 tint = turf ? float3(0.94, 1, 0.94) + 0.12 * r3 : mix(float3(0.74, 0.98, 0.62), float3(1.24, 1.16, 0.80), r3);
  if (!turf && r1 < g.look.x) tint = mix(tint, float3(2.1, 1.5, 1.1), 0.5 + 0.45 * r0);
  float3 color = base * mix(tint, float3(1), far * 0.8);
  float3 white = float3(0.62, 0.68, 0.74);

  float3 tip = float3(facing.x * lean, 1, facing.y * lean);
  uint rows = (corners - 1) / 2;
  float3 face = normalize(float3(facing.x, 0.35, facing.y));
  if (dot(face, eye) < 0) face = float3(-face.x, face.y, -face.z);
  for (uint i = 0; i < corners; i++) {
    float t = float(i / 2) / float(rows), edge = i + 1 == corners ? 0.0 : (i & 1) ? 1.0 : -1.0;
    float curve = t * t;
    float2 bent = tip.xz * curve, a = bent + now * curve + push * t, b = bent + old * curve + push * t;
    // The length stays the same however far a blade bends.
    float down = 1 - 0.75 * saturate(flat * 1.4), ya = t * down / sqrt(1 + dot(a, a) * 0.8), yb = t * down / sqrt(1 + dot(b, b) * 0.8);
    float w = width * 0.5 * (1 - t * t * 0.85) * edge;
    float3 o = float3(side.x * w, 0, side.y * w);
    float3 p = root + float3(a.x * height, ya * height, a.y * height) + o, before = root + float3(b.x * height, yb * height, b.y * height) + o;
    GrassVertex v;
    v.position = f.viewProj * float4(p, 1);
    v.position.xy += f.jitter * v.position.w;
    v.before = before;
    float3 n = normalize(face + float3(side.x, 0, side.y) * edge * 0.55 + float3(0, 0.5, 0));
    v.normal = half3(normalize(mix(n, up, 0.45 + 0.5 * far)));
    v.ground = half3(up);
    // From afar only the upper parts show, so they must not be brighter than the lawn as a whole.
    float light = mix(mix(0.42, 1.55, t), 1.0, far);
    v.color = half4(half3(mix(color * light, white, saturate(g.look.y * smoothstep(0.35, 1.0, t) * (0.5 + 0.7 * r4) + cover * 0.7))), half(mix(mix(0.30, 1.0, sqrt(t)), 1.0, far * 0.9)));
    // Far away a blade is shaded like the ground, because there it stands for the lawn. Each one changes at its own distance.
    v.place = half4(half(edge), half(t), half(far), r1 < far * 1.1 - 0.05 ? -1 : 0);
    out.set_vertex(lid * corners + i, v);
  }
}

fragment GBuffer grassFragment(GrassFragment in [[stage_in]], constant FrameUniforms& f [[buffer(0)]]) {
  GrassVertex v = in.v;
  float3 n = normalize(float3(v.normal)), up = float3(v.ground), color = float3(v.color.rgb);
  float2 q = float2(v.place.xy);
  if (v.place.w > 0) {
    // A leaf: ribs from the stem into the lobes, darker towards the rim.
    float rib = min(abs(q.x), min(abs(abs(q.x) - (q.y + 0.35) * 0.95), abs(abs(q.x) - (q.y + 0.35) * 2.6)) * 0.7);
    color *= mix(1.22, 0.92, smoothstep(0.0, 0.07, rib)) * (1.05 - 0.25 * dot(q, q));
  } else color *= 1 - 0.16 * smoothstep(0.5, 0.0, abs(q.x)) * (1 - float(v.place.z));
  GBuffer o;
  o.albedo = half4(half3(color), v.color.a);
  o.normal = octEncode(n);
  // The normals of far blades lean towards that of the lawn. With the gloss of a single blade a low sun or moon would turn all of it white.
  o.material = packMaterial(v.place.w > 0 ? 0.7 : mix(0.70, 0.92, sqrt(float(v.place.z))), 0, v.place.w < 0 ? SHADE_DEFAULT : SHADE_FOLIAGE, up);
  o.emissive = half3(0);
  o.motion = motionVector(f, pixelNDC(f, v.position.xy), v.before);
  return o;
}

// MARK: Leaves

struct LeafPayload { uint index; uint count; };

[[object, max_total_threadgroups_per_mesh_grid(12)]]
void leafObject(constant FrameUniforms& f [[buffer(0)]], constant GrassConstants& g [[buffer(2)]], device const GrassPatch* patches [[buffer(3)]], device const uint* visible [[buffer(5)]],
                texture2d<float, access::read> pyramid [[texture(0)]], object_data LeafPayload& payload [[payload]], mesh_grid_properties grid, uint id [[threadgroup_position_in_grid]]) {
  uint index = visible[id];
  device const GrassPatch& p = patches[index];
  float3 lo = float3(p.corner.x, p.low, p.corner.y), hi = float3(p.corner.x + PATCH, p.high + 0.16, p.corner.y + PATCH), c = (lo + hi) * 0.5, e = (hi - lo) * 0.5;
  float d = length(max(abs(f.camera.xyz - c) - e, 0.0));
  if (p.kind == 1 || (d > 1.5 && boxHidden(pyramid, f, c, e))) { grid.set_threadgroups_per_grid(uint3(0)); return; }
  // Leaves gather in drifts.
  float drift = smoothstep(0.30, 0.85, valueNoise(p.corner * 0.11 + 70)) * 1.6 + 0.12;
  uint count = min(uint(g.look.z * PATCH * PATCH * drift * grassDensity(g, d * 0.8)), 160u);
  payload.index = index; payload.count = count;
  grid.set_threadgroups_per_grid(uint3((count + 15) / 16, 1, 1));
}

// Outline of a maple leaf with its stem, around a point in the middle.
constant uint LEAF_CORNERS = 12;
constant float2 LEAF[LEAF_CORNERS] = {float2(0, 1), float2(0.20, 0.42), float2(0.78, 0.60), float2(0.46, 0.12), float2(0.86, -0.24), float2(0.16, -0.46),
                                      float2(0, -1.05), float2(-0.16, -0.46), float2(-0.86, -0.24), float2(-0.46, 0.12), float2(-0.78, 0.60), float2(-0.20, 0.42)};

[[mesh]]
void leafMesh(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant GrassConstants& g [[buffer(2)]], device const GrassPatch* patches [[buffer(3)]],
              device const GrassTriangle* triangles [[buffer(4)]], object_data const LeafPayload& payload [[payload]],
              metal::mesh<GrassVertex, void, 16 * (LEAF_CORNERS + 1), 16 * LEAF_CORNERS, topology::triangle> out, uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint corners = LEAF_CORNERS + 1;
  uint count = min(payload.count - group * 16, 16u);
  if (lid == 0) out.set_primitive_count(count * LEAF_CORNERS);
  if (lid >= count) return;
  for (uint i = 0; i < LEAF_CORNERS; i++) {
    uint t = (lid * LEAF_CORNERS + i) * 3, v = lid * corners;
    out.set_index(t, v); out.set_index(t + 1, v + 1 + i); out.set_index(t + 2, v + 1 + (i + 1) % LEAF_CORNERS);
  }
  device const GrassPatch& patch = patches[payload.index];
  uint h = pcg(patch.seed * 31 + (group * 16 + lid) * 104729), h2 = pcg(h), h3 = pcg(h2);
  float r0 = float(h & 0xffff) / 65535, r1 = float(h >> 16) / 65535, r2 = float(h2 & 0xffff) / 65535, r3 = float(h2 >> 16) / 65535, r4 = float(h3 & 0xffff) / 65535, r5 = float(h3 >> 16) / 65535;
  float2 at = patch.corner + float2(r0, r1) * PATCH;
  bool turf = false;
  float y = 0; float3 up = float3(0, 1, 0);
  bool lies = lawnAt(triangles, patch, at, y, up, turf) && !turf;
  // Some lie on top, others have sunk in between the blades.
  float3 root = float3(at.x, y + g.wind.w * (0.15 + 0.65 * r2), at.y);
  float cover = lies && f.snowCover > 0 ? snowAmount(f, s, root, up) : 0;
  if (!lies || cover > 0.5) {
    GrassVertex v = {};
    v.position = float4(NAN);
    for (uint i = 0; i < corners; i++) out.set_vertex(lid * corners + i, v);
    return;
  }
  // Maple red, orange and gold, and brown for what has lain there for longer.
  float3 bright = r3 < 0.30 ? mix(float3(0.26, 0.030, 0.018), float3(0.36, 0.075, 0.022), r4) : r3 < 0.65 ? mix(float3(0.40, 0.13, 0.022), float3(0.44, 0.21, 0.035), r4) : mix(float3(0.46, 0.30, 0.055), float3(0.25, 0.23, 0.05), r4);
  float3 color = mix(bright, mix(float3(0.11, 0.055, 0.028), float3(0.22, 0.125, 0.062), r4), r5 < g.look.w ? 0.95 : 0.35 * r5);
  float d = distance(f.camera.xyz, root), size = max(mix(0.022, 0.044, r2 * r3 + 0.2 * r0), g.reach.w * d * 0.8), turn = 2 * PI * r3 * 7;
  float3 x = normalize(float3(cos(turn), (r5 - 0.4) * 0.8, sin(turn))), z = normalize(cross(x, float3((r0 - 0.5) * 0.5, 1, (r4 - 0.5) * 0.5))), n = normalize(cross(z, x));
  if (n.y < 0) n = -n;
  float narrow = r1 < 0.6 ? 1.0 : 0.5, cup = (r4 - 0.25) * 0.55, fold = (r2 - 0.5) * 0.5;
  for (uint i = 0; i < corners; i++) {
    float2 c = i == 0 ? float2(0) : LEAF[i - 1] * float2(narrow, 1);
    float lift = cup * dot(c, c) + fold * c.x * c.y + (i > 0 ? (float(pcg(h3 + i) & 255) / 255 - 0.5) * 0.3 : 0.0);
    float3 p = root + (x * c.x + z * c.y + n * lift) * size;
    GrassVertex v;
    v.position = f.viewProj * float4(p, 1);
    v.position.xy += f.jitter * v.position.w;
    v.before = p;
    v.normal = half3(normalize(n - (x * c.x + z * c.y) * cup * 1.6));
    v.ground = half3(up);
    v.color = half4(half3(mix(color * (0.8 + 0.4 * r0), float3(0.62, 0.68, 0.74), saturate(cover * 0.8 + g.look.y * 0.4 * r4))), 0.8);
    v.place = half4(half(c.x), half(c.y), 0, 1);
    out.set_vertex(lid * corners + i, v);
  }
}
