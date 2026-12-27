// Short effects: puffs of snow, bits, sparks, paper, beams of light. Drawn at full resolution over the finished picture.
// Needs RayCommon, LightCommon, EffectsCommon, EffectsTone and EffectsFine. The struct is mirrored in Sources/HFRender/Effects/BurstPass.swift.
//
// Nothing is simulated. The number of a particle gives its start, and a formula with drag, gravity, wind and swirl its place at any time.
// One ray for each burst finds the floor below it.

struct Burst {
  float4 origin;   // w: seconds since it began
  float4 axis;     // main direction, w: 0 along it, 1 anywhere in its half space, 2 all around
  float4 speed;    // slowest and fastest in m/s, drag in 1/s, gravity in m/s^2
  float4 size;     // radius at the start and in the end, seconds of its way that a streak shows, life
  float4 color;    // w: opacity
  float4 more;     // share that shines by itself, radius of the place where they start, seconds over which they start, turbulence in m
  float4 turn;     // swirl around the axis in rad/s, rise in m/s, share of the wind, flatness of the fan
  uint4 info;      // seed, count, style, slot of its floor
};

constant uint BURST_SLOTS = 192;
constant uint STYLE_PUFF = 0, STYLE_BIT = 1, STYLE_CHIP = 2, STYLE_PAPER = 3, STYLE_BEAM = 4;

/// Height of the floor below each new burst.
kernel void burstFloors(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant uint4& range [[buffer(2)]], device const Burst* bursts [[buffer(3)]],
                        device float* floors [[buffer(4)]], uint id [[thread_position_in_grid]]) {
  if (id >= min(range.x, BURST_SLOTS)) return;
  float3 o = bursts[id].origin.xyz + float3(0, 0.2, 0);
  RayHit h = traceClosest(f, s, o, float3(0, -1, 0), 40, MASK_OPAQUE);
  floors[min(bursts[id].info.w, BURST_SLOTS - 1)] = h.valid() ? o.y - h.distance : o.y - 40;
}

struct BurstVertex { float4 position [[position]]; half2 at; };
struct BurstLook {
  half4 bright [[flat]], dark [[flat]];   // light of the side towards the sun and of the other one, premultiplied. a: cover
  half4 form [[flat]];                    // half the length of the streak and the radius in pixels, style, seed
  half3 sun [[flat]];                     // direction as seen on the screen
  float2 depth [[flat]];                  // view depth, thickness in m
};
struct BurstFragment { BurstVertex v; BurstLook look; };
using BurstMesh = metal::mesh<BurstVertex, BurstLook, 256, 128, topology::triangle>;

static inline float3 spun(float3 p, float3 axis, float angle) { float s = sin(angle), c = cos(angle); return p * c + cross(axis, p) * s + axis * dot(axis, p) * (1 - c); }

[[mesh]]
void burstMesh(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Finish& k [[buffer(2)]], constant Effects& x [[buffer(3)]],
               device const Burst* bursts [[buffer(4)]], device const float* floors [[buffer(5)]], device const uint* tasks [[buffer(6)]],
               texture2d<float, access::read> exposure [[texture(1)]], texture2d<float> map [[texture(2)]], texture3d<half> air [[texture(3)]], texture3d<half> noise [[texture(4)]],
               BurstMesh out, uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint task = tasks[group], part = task >> 8;
  device const Burst& b = bursts[min(task & 255, BURST_SLOTS - 1)];
  uint count = min(b.info.y - min(part * 64, b.info.y), 64u), style = b.info.z;
  if (lid == 0) out.set_primitive_count(count * 2);
  if (lid >= count) return;
  uint v0 = lid * 4, t0 = lid * 6;
  out.set_index(t0, v0); out.set_index(t0 + 1, v0 + 1); out.set_index(t0 + 2, v0 + 2); out.set_index(t0 + 3, v0 + 2); out.set_index(t0 + 4, v0 + 1); out.set_index(t0 + 5, v0 + 3);

  uint h = hash2(uint2(part * 64 + lid, b.info.x)), g = pcg(h), j = pcg(g), m = pcg(j);
  float r0 = float(h & 0xffff) / 65535, r1 = float(h >> 16) / 65535, r2 = float(g & 0xffff) / 65535, r3 = float(g >> 16) / 65535;
  float r4 = float(j & 0xffff) / 65535, r5 = float(j >> 16) / 65535, r6 = float(m & 0xffff) / 65535, r7 = float(m >> 16) / 65535;
  float3 axis = b.axis.xyz;
  float height = r0 * 2 - 1, wide = sqrt(max(1 - height * height, 0.0));
  float3 ball = float3(wide * cos(2 * PI * r1), height, wide * sin(2 * PI * r1));
  if (b.axis.w <= 1 && dot(ball, axis) < 0) ball -= 2 * dot(ball, axis) * axis;
  ball = normalize(ball - axis * dot(ball, axis) * b.turn.w + 1e-4);
  float3 way = normalize(mix(axis, ball, min(b.axis.w, 1.0)) + 1e-4), place = float3(r2, r6, r7) * 2 - 1;

  float t = b.origin.w - b.more.z * r3, life = b.size.w * (style == STYLE_BEAM ? 1.0 : mix(0.55, 1.0, r4)), old = t / life;
  bool alive = t > 0 && old < 1;
  float drag = max(b.speed.z, 0.02), slow = exp(-drag * max(t, 0.0)), run = (1 - slow) / drag, late = (max(t, 0.0) - run) / drag, pace = mix(b.speed.x, b.speed.y, r5 * r5);
  float3 wind = float3(f.wind.x, 0, f.wind.y) * b.turn.z, start = b.origin.xyz + place * b.more.y;
  float3 p = start + way * (pace * run) + wind * (max(t, 0.0) - run) - float3(0, b.speed.w * late, 0);
  float3 velocity = way * (pace * slow) + wind * (1 - slow) - float3(0, b.speed.w * run, 0);
  if (b.turn.x != 0 || b.turn.y != 0) {
    float3 o = p - b.origin.xyz;
    float along = dot(o, axis);
    float3 flat = spun(o - axis * along, axis, b.turn.x * t * (1.25 - 0.5 * r6));
    p = b.origin.xyz + axis * (along + b.turn.y * t * (0.5 + r7)) + flat;
    velocity += cross(axis, flat) * b.turn.x + axis * b.turn.y;
  }
  if (b.more.w > 0) p += (float3(noise3(noise, p * 0.30 + float3(r6, f.wind.z * 0.07, r7) * 0.6, 0).gba) - 0.5) * 2 * b.more.w * saturate(t * 1.5);

  float radius = mix(b.size.x, b.size.y, 1 - exp(-3.5 * old)) * mix(0.7, 1.35, r7);
  float floor = floors[min(b.info.w, BURST_SLOTS - 1)] + (style == STYLE_PUFF ? radius * 0.45 : 0.006);
  if (style != STYLE_BEAM && p.y < floor && b.origin.y > floor - 0.6) { p.y = floor; velocity = float3(0); }
  float fade = style == STYLE_PUFF ? saturate(t * 22) * pow(saturate(1 - old), 1.35) : style == STYLE_BEAM ? saturate(t * 3) * saturate((1 - old) * 6) : saturate((1 - old) * 3.0);
  float alpha = alive ? b.color.a * fade : 0;
  if (style == STYLE_BEAM) {
    // From afar a beam has to stand out, next to it one has to see through it.
    float3 to = f.camera.xyz - b.origin.xyz;
    alpha *= mix(0.26, 1.0, smoothstep(3.0, 30.0, length(to - axis * dot(to, axis))));
  }

  float4 clip = f.viewProj * float4(p, 1);
  float z = clip.w, metres = 2 * length(f.rayY.xyz) * k.size.w * max(z, 0.05), pixels = radius / metres;
  // Close to the eye they fade, so nothing covers the view.
  if (style != STYLE_BEAM) alpha *= style == STYLE_PUFF ? saturate((z - 0.25 - radius * 0.35) / (0.3 + radius)) : saturate((z - 0.25) * 3);
  if (style != STYLE_BEAM && (z < 0.1 || any(abs(clip.xy) > z + radius * 2.5))) alpha = 0;
  if (alpha < 0.004) {
    for (uint i = 0; i < 4; i++) out.set_vertex(v0 + i, BurstVertex{float4(NAN), half2(0)});
    out.set_primitive(lid * 2, BurstLook{}); out.set_primitive(lid * 2 + 1, BurstLook{});
    return;
  }

  float glow = b.more.x;
  float3 v = normalize(p - f.camera.xyz), L = f.sunDirection.xyz, albedo = b.color.rgb;
  if (style == STYLE_PAPER) {
    // Paper in the colours of a party.
    float3 c = r6 < 0.3 ? float3(0.80, 0.02, 0.03) : r6 < 0.5 ? float3(0.90, 0.90, 0.88) : r6 < 0.68 ? float3(0.95, 0.62, 0.05) : r6 < 0.84 ? float3(0.03, 0.03, 0.035) : float3(0.08, 0.40, 0.85);
    albedo *= c;
  }
  const float least = 0.8;
  if (pixels < least && style != STYLE_BEAM) { float q = pixels / least; alpha *= mix(q * q, q, glow); radius *= least / max(pixels, 1e-4); pixels = least; }

  float lit = sunReaches(x, map, p + L * 0.05), open = openToSky(f, s, p + float3(0, 0.1, 0)), mu = saturate(dot(v, L));
  // Light that comes back from the ground and from walls takes the blue out of the sky's.
  float3 around = max(f.skyAmbient[0].rgb, 0.0);
  around = mix(around, float3(luminance(around)) * float3(1.03, 1.0, 0.96), 0.6) * mix(0.05, 0.85, open);
  if (z < 60) around += lampsAround(f, s, p, v).around * 1.5;
  float3 sun = f.sunColor.rgb * lit;
  float3 n = float3(0);
  float3 corner[4];
  bool flat3d = style == STYLE_CHIP || style == STYLE_PAPER;
  if (flat3d) {
    // A small plate that tumbles.
    float3 about = normalize(float3(r1, r3, r6) - 0.5 + 1e-3);
    float angle = 6.28 * r2 + mix(5.0, 17.0, r5) * (style == STYLE_PAPER ? t * 0.6 : run * 1.2 + 0.1 * min(t, 0.5));
    float3 a = spun(float3(1, 0, 0), about, angle), c = spun(float3(0, 0, 1), about, angle);
    n = cross(a, c);
    float slim = style == STYLE_PAPER ? 0.62 : mix(0.3, 0.9, r4);
    for (uint i = 0; i < 4; i++) {
      float2 q = float2(i & 1 ? 1 : -1, i & 2 ? 1 : -1);
      if (style == STYLE_CHIP) q = i == 0 ? float2(-1, -0.4) : i == 1 ? float2(0.9, -1) : i == 2 ? float2(-0.3, 0.8) : float2(0.5, 0.5);
      corner[i] = p + (a * q.x + c * (q.y * slim)) * radius;
    }
    float shine = style == STYLE_CHIP ? pow(saturate(dot(reflect(v, n), L)), 30.0) * 5 + 0.25 * pow(1 - abs(dot(n, v)), 3.0) : 0.0;
    sun *= abs(dot(n, L)) * 0.75 + 0.15 + shine;
  }
  float gain = exposure.read(uint2(0)).x * k.tone.z;
  float2 uv = clip.w > 0.05 ? ndcToUV(clip.xy / clip.w) : float2(0.5);
  float4 fog = airBefore(x, air, saturate(uv), z);
  // What shines by itself is given in light of the display, so it looks the same by day and by night.
  float3 own = b.color.rgb * glow * 2.6 * fog.w;
  float3 light = albedo * (1 - glow), high = (around + sun * (flat3d ? 1.0 : 0.62 + 0.9 * mu * mu * mu * mu)) * light, low = (around * 0.66 + sun * 0.12) * light;
  float cover = alpha * (1 - glow * 0.9);
  BurstLook look;
  look.bright = half4(half3(finishOutput(k, finishColor(k, (high * fog.w + fog.rgb * (1 - glow)) * gain + own), 0) * ((1 - k.screen.w) * alpha)), half(cover));
  look.dark = half4(half3(finishOutput(k, finishColor(k, (low * fog.w + fog.rgb * (1 - glow)) * gain + own), 0) * ((1 - k.screen.w) * alpha)), half(cover));
  look.sun = half3(normalize(float3(dot(L, normalize(f.rayX.xyz)), dot(L, normalize(f.rayY.xyz)), -dot(L, normalize(f.rayZ.xyz)))));
  look.depth = float2(z, style == STYLE_PUFF ? radius * 0.8 : 0.03);

  float streak = 0;
  float2 along = float2(1, 0), middle = uv * k.size.xy;
  if (style == STYLE_BIT && b.size.z > 0) {
    float4 before = f.viewProj * float4(p - velocity * b.size.z, 1);
    if (before.w > 0.1) {
      float2 d = (clip.xy / z - before.xy / before.w) * float2(0.5, -0.5) * k.size.xy;
      streak = min(length(d), 0.35 * k.size.y);
      if (streak > 0.01) along = d / length(d);
      middle -= along * streak * 0.5;
    }
  }
  look.form = half4(half(streak * 0.5), half(pixels), half(style), half(r3));
  float2 across = float2(-along.y, along.x);
  for (uint i = 0; i < 4; i++) {
    float2 q = float2(i & 1 ? 1 : -1, i & 2 ? 1 : -1);
    BurstVertex o;
    if (flat3d) { o.position = f.viewProj * float4(corner[i], 1); o.at = half2(q); }
    else if (style == STYLE_BEAM) {
      float3 side = normalize(cross(axis, v) + 1e-5);
      float broad = max(b.size.x, metres * 1.5);
      o.position = f.viewProj * float4(b.origin.xyz + axis * ((q.y * 0.5 + 0.5) * b.size.y) + side * (q.x * broad), 1);
      o.at = half2(q);
    } else {
      float2 c = q * float2(streak * 0.5 + pixels + 0.75, pixels + 0.75), at = (middle + along * c.x + across * c.y) * k.size.zw;
      o.position = float4((at.x * 2 - 1) * z, (1 - at.y * 2) * z, clip.z, z);
      o.at = half2(c);
    }
    out.set_vertex(v0 + i, o);
  }
  out.set_primitive(lid * 2, look); out.set_primitive(lid * 2 + 1, look);
}

fragment half4 burstFragment(BurstFragment in [[stage_in]], constant FrameUniforms& f [[buffer(0)]], constant Finish& k [[buffer(2)]], depth2d<float, access::read> depth [[texture(0)]],
                             texture3d<half> noise [[texture(4)]]) {
  uint style = uint(in.look.form.z + 0.5h);
  float2 at = float2(in.v.at);
  float z = in.look.depth.x, radius = float(in.look.form.y);
  if (style == STYLE_BEAM) {
    // Brightest at the foot, thinning out into the sky.
    float2 uv = in.v.position.xy * k.size.zw + f.jitter * float2(0.5, -0.5);
    float scene = viewDepth(f, depth.read(min(uint2(saturate(uv) * f.renderSize), uint2(f.renderSize) - 1))), own = viewDepth(f, in.v.position.z);
    float up = at.y * 0.5 + 0.5, core = min(exp(-at.x * at.x * 18) + 0.34 * exp(-at.x * at.x * 4.0) * saturate(1 - abs(at.x)), 1.0);
    return in.look.bright * half(core * pow(1 - up, 0.9) * saturate((scene - own) * 0.8 + 0.4));
  }
  if (style == STYLE_CHIP || style == STYLE_PAPER) return in.look.bright * half(inFront(f, k, depth, in.v.position.xy, z, 0.02, 0.02));
  if (style == STYLE_BIT) {
    float d = length(float2(max(abs(at.x) - float(in.look.form.x), 0.0), at.y));
    return in.look.bright * half(saturate(radius + 0.5 - d) * inFront(f, k, depth, in.v.position.xy, z, 0.03, 0.02));
  }
  // A puff: a cloud that is thick in the middle and frays towards its rim, lighter where it faces the sun.
  float2 q = at / radius;
  float d2 = dot(q, q);
  if (d2 >= 1) discard_fragment();
  float seed = float(in.look.form.w), turn = seed * 40;
  float2 o = float2(q.x * cos(turn) - q.y * sin(turn), q.x * sin(turn) + q.y * cos(turn));
  float coarse = noise3(noise, float3(o * 0.30 + seed * 7, seed * 3 + f.time * 0.05), 0).r, fine = noise3(noise, float3(o * 0.95 + seed * 11, seed * 5 - f.time * 0.08), 0).r;
  float rag = saturate((coarse * 0.62 + fine * 0.38 - 0.22) * 2.1), thick = sqrt(1 - d2);
  float body = smoothstep(0.05, 0.95, thick * 1.25 + (rag - 1.0) * 1.15);
  float2 uv = in.v.position.xy * k.size.zw + f.jitter * float2(0.5, -0.5);
  float scene = viewDepth(f, depth.read(min(uint2(saturate(uv) * f.renderSize), uint2(f.renderSize) - 1)));
  body *= saturate((scene - z) / in.look.depth.y + 0.35);
  float side = saturate(dot(float3(q.x, -q.y, thick), float3(in.look.sun)) * 0.5 + 0.42 + (rag - 0.5) * 0.8);
  return mix(in.look.dark, in.look.bright, half(side)) * half(body);
}
