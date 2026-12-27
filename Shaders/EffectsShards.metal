// Broken panes: shards that cover the pane at first, fall, bounce once and lie on the floor, dust, and jagged rests in the frame.
// Needs RayCommon, LightCommon, EffectsCommon, EffectsTone and EffectsFine. Structs are mirrored in Sources/HFRender/Effects/ShardPass.swift.
//
// Rays find out once where each shard lands. After that its place at any time is a formula, so a broken pane costs nothing but its triangles.

struct ShardPane {
  float4 center;           // w: seconds since it broke
  float4 u, v;             // from the middle to the edges. w: lengths of these
  float4 side;             // where the shards fly, w: seconds until they are gone
  uint4 info;              // seed, first path, columns, rows
};
struct ShardPath {
  packed_float3 start; float wait;     // seconds that it still hangs
  packed_float3 velocity; float fall;  // seconds until it hits something
  packed_float3 hit; float hop;        // and how long it bounces
  packed_float3 rest; float turn;
};

constant uint SHARD_CELLS = 192;       // of a pane at most, two shards each
constant float GRAVITY = 9.8;

static inline float unit(uint h, uint shift) { return float((h >> shift) & 1023) / 1023; }

/// Corners of the pieces on the pane, -1 to 1. Pieces are smaller in the middle, where the blow went.
static inline float2 shardCorner(uint seed, uint2 c, uint2 n) {
  uint h = hash3(uint3(c, seed));
  float2 p = float2(c);
  if (c.x > 0 && c.x < n.x) p.x += (unit(h, 0) - 0.5) * 0.9;
  if (c.y > 0 && c.y < n.y) p.y += (unit(h, 10) - 0.5) * 0.9;
  p = p / float2(n) * 2 - 1;
  return sign(p) * pow(abs(p), 1.22);
}

struct ShardShape { float2 p[3]; float2 middle; uint hash; bool whole; };
static inline ShardShape shardShape(uint seed, uint2 n, uint index) {
  uint cell = index / 2;
  uint2 c = uint2(cell % n.x, cell / n.x);
  float2 a = shardCorner(seed, c, n), b = shardCorner(seed, c + uint2(1, 0), n), d = shardCorner(seed, c + 1, n), e = shardCorner(seed, c + uint2(0, 1), n);
  uint h = hash3(uint3(c + 1000, seed));
  bool second = index & 1;
  ShardShape s;
  if (h & 8) { s.p[0] = second ? d : a; s.p[1] = second ? e : b; s.p[2] = second ? a : d; } else { s.p[0] = second ? d : b; s.p[1] = second ? b : e; s.p[2] = second ? e : a; }
  // Some cells stay in one piece.
  s.whole = (h & 7) < 2;
  s.middle = s.whole ? (a + b + d + e) * 0.25 : (s.p[0] + s.p[1] + s.p[2]) / 3;
  s.hash = s.whole ? pcg(h) : pcg(h + index * 7 + 1);
  return s;
}

/// Floor below a point: how far down, or -1. Steep things such as posts do not hold a shard, it slips off beside them.
static inline float dropBelow(constant FrameUniforms& f, constant Scene& s, thread float3& p, float reach) {
  float down = 0;
  for (int i = 0; i < 4; i++) {
    float3 o = p - float3(0, down, 0);
    RayHit h = traceClosest(f, s, o, float3(0, -1, 0), reach - down, MASK_OPAQUE);
    if (!h.valid()) return -1;
    // What falls into the window of a car is not seen again.
    if (hitsBroken(s, h, false)) { down += h.distance + 0.01; continue; }
    float3 n = surfaceAt(f, s, h, o, float3(0, -1, 0), false, 0).normal;
    down += h.distance;
    if (abs(n.y) > 0.6) return down;
    p.xz += normalize(n.xz + 1e-5) * 0.12;
  }
  return -1;
}

/// Where each shard of a pane goes.
kernel void shardPaths(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant ShardPane& pane [[buffer(2)]], device ShardPath* paths [[buffer(3)]],
                       uint id [[thread_position_in_grid]]) {
  uint2 n = min(pane.info.zw, uint2(64));
  if (id >= min(n.x * n.y, SHARD_CELLS) * 2) return;
  ShardShape shape = shardShape(pane.info.x, n, id);
  uint h = shape.hash, g = pcg(h);
  float3 side = pane.side.xyz, u = normalize(pane.u.xyz), v = normalize(pane.v.xyz);
  float3 start = pane.center.xyz + pane.u.xyz * shape.middle.x + pane.v.xyz * shape.middle.y + side * 0.01;
  float near = saturate(1 - length(shape.middle) * 0.7), speed = 0.25 + 2.3 * unit(h, 0) * unit(h, 0) + near * 1.3 * unit(h, 10);
  float3 velocity = side * speed + u * ((unit(h, 20) - 0.5) * 0.9 + shape.middle.x * 0.5) + v * ((unit(g, 0) - 0.4) * 0.8 + shape.middle.y * 0.3);
  // A few pieces hang on for a moment.
  float wait = unit(g, 10) < 0.12 ? 0.08 + 0.5 * unit(g, 20) : 0.05 * unit(g, 20);

  // Not through the next wall.
  float3 level = float3(velocity.x, 0, velocity.z);
  float pace = length(level), reach = pace * 0.8 + 0.1;
  if (pace > 0.05) {
    RayHit wall = traceClosest(f, s, start + side * 0.03, level / pace, reach, MASK_OPAQUE | MASK_ALPHA);
    if (wall.valid()) { float k = max(wall.distance - 0.08, 0.0) / reach; velocity.x *= k; velocity.z *= k; }
  }
  float3 hit = start;
  float fall = 0.6;
  for (int i = 0; i < 2; i++) {
    float3 q = float3(start.x + velocity.x * fall, start.y, start.z + velocity.z * fall);
    float drop = dropBelow(f, s, q, 80);
    if (drop < 0) drop = max(start.y, 0.1);
    fall = (velocity.y + sqrt(max(velocity.y * velocity.y + 2 * GRAVITY * drop, 0.0))) / GRAVITY;
    // It may have moved aside, then it flies there from the start.
    velocity.x = (q.x - start.x) / max(fall, 0.1); velocity.z = (q.z - start.z) / max(fall, 0.1);
    hit = float3(q.x, start.y - drop, q.z);
  }
  float up = min((GRAVITY * fall - velocity.y) * (0.12 + 0.2 * unit(h, 5)), 1.7), hop = 2 * up / GRAVITY;
  float3 slide = float3(velocity.x, 0, velocity.z) * 0.45 + float3(unit(g, 3) - 0.5, 0, unit(g, 13) - 0.5) * 0.9;
  float3 rest = hit + slide * hop;
  float3 above = rest + float3(0, 0.25, 0);
  float second = dropBelow(f, s, above, 0.6);
  if (second >= 0 && abs(second - 0.25) < 0.05) rest = above - float3(0, second, 0); else rest = hit;
  ShardPath p;
  p.start = start; p.wait = wait; p.velocity = velocity; p.fall = fall; p.hit = hit; p.hop = hop; p.rest = rest; p.turn = 2 * PI * unit(g, 7);
  paths[pane.info.y + id] = p;
}

// MARK: Drawing

struct ShardVertex { float4 position [[position]]; half3 corner; float z; };
struct ShardLook { half4 body [[flat]]; half4 rim [[flat]]; half3 edges [[flat]]; half slack [[flat]]; };   // premultiplied light of the display. edges: how strong each one shines
struct ShardFragment { ShardVertex v; ShardLook look; };

static inline float3 turned(float3 p, float3 axis, float angle) { float s = sin(angle), c = cos(angle); return p * c + cross(axis, p) * s + axis * dot(axis, p) * (1 - c); }

/// Light that a small piece of glass sends to the eye. rgb and cover of its face, and of its rim.
static inline ShardLook glassLook(constant FrameUniforms& f, constant Scene& s, constant Finish& k, constant Effects& x, texture2d<float> map, float gain, float3 p, float3 n, float edge, float fade) {
  float3 v = normalize(p - f.camera.xyz);
  if (dot(n, v) > 0) n = -n;
  float3 r = reflect(v, n), sun = f.sunDirection.xyz;
  float open = openToSky(f, s, p + float3(0, 0.1, 0)), lit = sunReaches(x, map, p + sun * 0.05), facing = saturate(dot(r, sun));
  Lamps lamps = lampsAround(f, s, p, r);
  float3 sky = max(f.skyAmbient[0].rgb, 0.0), around = sky * mix(0.035, 1.0, open) + lamps.around + f.sunColor.rgb * lit * 0.22;
  float3 mirror = mix(around, skyRadiance(s, r, 2), open * smoothstep(-0.1, 0.1, r.y));
  float grazing = 1 - saturate(-dot(n, v)), F = min(0.075 + 0.9 * grazing * grazing * grazing * grazing * grazing, 1.0);
  float c16 = pow(facing, 16.0), c500 = pow(facing, 500.0);
  float3 flash = f.sunColor.rgb * lit * (c16 * 0.8 + c500 * 60) + lamps.glint;
  float3 tint = float3(0.80, 0.95, 0.90);
  ShardLook o;
  float solid = saturate(0.10 + F * 0.9), cover = solid * fade;
  float bright = saturate(luminance(flash) * F * gain * 1.5);
  o.body = half4(half3(finishOutput(k, finishColor(k, (mirror * F + flash * F + around * 0.03 * tint) / solid * gain), 0) * (max(cover, bright * fade) * (1 - k.screen.w))), half(max(cover, bright * fade)));
  o.rim = half4(half3(finishOutput(k, finishColor(k, (around * tint * 0.9 + mirror * 0.25 + flash * 0.3 + f.sunColor.rgb * lit * edge * 0.8) * gain), 0) * (fade * (1 - k.screen.w))), half(fade));
  return o;
}

using ShardMesh = metal::mesh<ShardVertex, ShardLook, 192, 64, topology::triangle>;

[[mesh]]
void shardMesh(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Finish& k [[buffer(2)]], constant Effects& x [[buffer(3)]],
               device const ShardPane* panes [[buffer(4)]], device const ShardPath* paths [[buffer(5)]], device const uint* tasks [[buffer(6)]],
               texture2d<float, access::read> exposure [[texture(1)]], texture2d<float> map [[texture(2)]], ShardMesh out,
               uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint task = tasks[group], kind = (task >> 8) & 15, part = task >> 12;
  device const ShardPane& pane = panes[task & 255];
  uint seed = pane.info.x;
  uint2 cells = min(pane.info.zw, uint2(64));
  float age = pane.center.w, life = pane.side.w, gain = exposure.read(uint2(0)).x * k.tone.z;
  uint count = kind == 0 ? min(min(cells.x * cells.y, SHARD_CELLS) * 2 - min(part * 64, min(cells.x * cells.y, SHARD_CELLS) * 2), 64u) : 64;
  if (lid == 0) out.set_primitive_count(count);
  if (lid >= count) return;
  for (uint i = 0; i < 3; i++) out.set_index(lid * 3 + i, lid * 3 + i);

  float3 q[3], n, middle;
  half3 edges = half3(1);       // 0: not a real one
  float fade = 1, slack = 0.01;
  uint hash;
  if (kind == 0) {
    uint index = part * 64 + lid;
    ShardShape shape = shardShape(seed, cells, index);
    device const ShardPath& path = paths[pane.info.y + index];
    hash = shape.hash;
    if (shape.whole) edges.y = 0;
    float3 flat = normalize(cross(pane.u.xyz, pane.v.xyz)), axis = normalize(float3(unit(hash, 0), unit(hash, 10), unit(hash, 20)) - 0.5 + pane.u.xyz * 0.4);
    float t = max(age - path.wait, 0.0), spin = mix(3.0, 15.0, unit(hash, 4)) * (unit(hash, 14) < 0.5 ? -1 : 1), fall = path.fall, land = saturate((t - fall * 0.92) / max(path.hop + fall * 0.08, 0.05));
    if (t < fall) middle = float3(path.start) + float3(path.velocity) * t - float3(0, 0.5 * GRAVITY * t * t, 0);
    else if (t < fall + path.hop) { float a = (t - fall) / max(path.hop, 1e-3); middle = mix(float3(path.hit), float3(path.rest), a) + float3(0, 0.5 * GRAVITY * path.hop * path.hop * a * (1 - a), 0); }
    else middle = path.rest;
    // At rest it lies flat, a little crooked on the others.
    float3 down = normalize(cross(flat, float3(0, 1, 0)) + 1e-4), leaning = float3(unit(hash, 6) - 0.5, 0, unit(hash, 16) - 0.5) * 0.22;
    for (int i = 0; i < 3; i++) {
      float2 c = shape.p[i] - shape.middle;
      float3 o = pane.u.xyz * c.x + pane.v.xyz * c.y, air = turned(o, axis, spin * min(t, fall + path.hop));
      float3 lying = turned(turned(o, down, acos(clamp(flat.y, -1.0, 1.0))), float3(0, 1, 0), path.turn);
      lying.y = 0.004 + dot(lying, leaning) * 0.5 + abs(leaning.x) * 0.02;
      q[i] = middle + mix(air, lying, land * land);
    }
    fade = saturate((life - age - unit(hash, 9) * 2.5) / 1.2);
    float d = distance(middle, f.camera.xyz);
    slack = 0.02 + d * d * 0.0012 * land;
  } else if (kind == 1) {
    // Rests along the frame.
    hash = hash2(uint2(lid + part * 64, seed + 77));
    float w = pane.u.w, h = pane.v.w, total = 4 * (w + h), each = max(total / 128, 0.07), at = (float(lid + part * 64) + 0.5) * each, wide = each * (0.5 + 0.9 * unit(hash, 0)), deep = each * (0.4 + 1.8 * unit(hash, 10) * unit(hash, 20));
    if (at > total || unit(hash, 5) < 0.3) { for (uint i = 0; i < 3; i++) out.set_vertex(lid * 3 + i, ShardVertex{float4(NAN), half3(0), 0}); return; }
    float2 a, along, in;
    if (at < 2 * w) { a = float2(at - w, -h); along = float2(1, 0); in = float2(0, 1); }
    else if (at < 2 * w + 2 * h) { a = float2(w, at - 2 * w - h); along = float2(0, 1); in = float2(-1, 0); }
    else if (at < 4 * w + 2 * h) { a = float2(3 * w + 2 * h - at, h); along = float2(-1, 0); in = float2(0, -1); }
    else { a = float2(-w, 4 * w + 3 * h - at); along = float2(0, -1); in = float2(1, 0); }
    float3 U = pane.u.xyz / w, V = pane.v.xyz / h;
    float2 c[3] = {a - along * wide * 0.5, a + along * wide * 0.5, a + in * deep + along * wide * (unit(hash, 15) - 0.5)};
    for (int i = 0; i < 3; i++) { c[i] = clamp(c[i], -float2(w, h), float2(w, h)); q[i] = pane.center.xyz + U * c[i].x + V * c[i].y; }
    middle = (q[0] + q[1] + q[2]) / 3;
    edges.z = 0;
    fade = saturate((life - age) / 1.5);
    slack = 0.03;
  } else {
    // Dust: tiny splinters that flash while they sink.
    hash = hash2(uint2(lid + part * 64, seed + 177));
    uint g = pcg(hash);
    float2 c = float2(unit(hash, 0), unit(hash, 10)) * 2 - 1;
    float drag = 1 - exp(-3.2 * age), slow = drag / 3.2;
    float3 away = pane.side.xyz * (0.4 + 3.4 * unit(hash, 20)) + (float3(unit(g, 0), unit(g, 10), unit(g, 20)) - 0.5) * 2.2;
    middle = pane.center.xyz + pane.u.xyz * c.x + pane.v.xyz * c.y + away * slow - float3(0, (age - slow) * 1.5, 0);
    float d = distance(middle, f.camera.xyz), size = max(0.0016 + 0.0016 * unit(g, 5), 1.1 * 2 * length(f.rayY.xyz) * k.size.w * d);
    float turn = age * mix(6.0, 22.0, unit(g, 15)) + 6 * unit(g, 3);
    float3 a = normalize(f.rayX.xyz), b = normalize(f.rayY.xyz);
    q[0] = middle + b * size * 1.3; q[1] = middle - b * size * 0.75 - a * size * 1.2; q[2] = middle - b * size * 0.75 + a * size * 1.2;
    fade = saturate((1.5 - age) * 1.4) * saturate(age * 20) * pow(abs(sin(turn)), 6.0);
  }
  n = normalize(cross(q[1] - q[0], q[2] - q[0]) + 1e-9);
  if (kind == 2) n = normalize(float3(unit(hash, 2), unit(hash, 12), unit(hash, 22)) - 0.5);
  if (kind == 1) n = normalize(n + (float3(unit(hash, 2), unit(hash, 12), unit(hash, 22)) - 0.5) * 0.12);
  // An edge is a thin bright line, and flashes when it lies across the way of the light.
  float3 half_ = normalize(f.sunDirection.xyz - normalize(middle - f.camera.xyz)), across;
  for (uint i = 0; i < 3; i++) {
    float t = dot(normalize(q[(i + 2) % 3] - q[(i + 1) % 3] + 1e-9), half_);
    across[i] = pow(saturate(1 - t * t), 24.0) * float(edges[i]);
    edges[i] *= half(saturate(0.12 + 0.55 * unit(pcg(hash + i), 8) * unit(pcg(hash + i), 18) + across[i] * 0.5));
  }
  ShardLook look = glassLook(f, s, k, x, map, gain, middle, n, max3(across.x, across.y, across.z), fade);
  if (kind == 2) look.body = look.rim;
  look.edges = edges; look.slack = half(slack);
  if (fade <= 0) middle = float3(NAN);
  for (int i = 0; i < 3; i++) {
    ShardVertex v;
    v.position = fade > 0 ? f.viewProj * float4(q[i], 1) : float4(NAN);
    v.z = v.position.w;
    v.corner = half3(i == 0, i == 1, i == 2);
    out.set_vertex(lid * 3 + i, v);
  }
  out.set_primitive(lid, look);
}

fragment half4 shardFragment(ShardFragment in [[stage_in]], constant FrameUniforms& f [[buffer(0)]], constant Finish& k [[buffer(2)]], depth2d<float, access::read> depth [[texture(0)]]) {
  float seen = inFront(f, k, depth, in.v.position.xy, in.v.z, float(in.look.slack), 0.01);
  if (seen <= 0) discard_fragment();
  // Distance to the edges in pixels.
  float3 b = float3(in.v.corner), line = saturate(1.5 - b / max(fwidth(b), 1e-5)) * float3(in.look.edges);
  return mix(in.look.body, max(in.look.rim, in.look.body), half(max3(line.x, line.y, line.z))) * half(seen);
}
