// Bloom, blur for menus, motion blur, frost and the final image. Needs EffectsCommon and EffectsTone.

constexpr sampler edge(filter::linear, address::clamp_to_edge);

// MARK: Bloom

/// Half size. Four bilinear reads cover 4 x 4 pixels. Single very bright pixels count less, or they would flicker.
kernel void bloomFirst(texture2d<half> image [[texture(0)]], texture2d<float, access::read> exposure [[texture(1)]], texture2d<half, access::write> out [[texture(2)]],
                       uint2 id [[thread_position_in_grid]]) {
  float2 t = 1 / float2(image.get_width(), image.get_height()), uv = (float2(id) + 0.5) / float2(out.get_width(), out.get_height());
  half e = half(exposure.read(uint2(0)).x);
  half3 sum = 0; half weight = 0;
  for (int i = 0; i < 4; i++) {
    half3 c = image.sample(edge, uv + (float2(i & 1, i >> 1) * 2 - 1) * t).rgb * e;
    half w = 1 / (1 + luminance(c) * 0.5h);
    sum += c * w; weight += w;
  }
  out.write(half4(min(sum / weight, 400.0h), 1), id);
}

kernel void bloomDown(texture2d<half> image [[texture(0)]], texture2d<half, access::write> out [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  float2 t = 1 / float2(image.get_width(), image.get_height()), uv = (float2(id) + 0.5) / float2(out.get_width(), out.get_height());
  half3 c = image.sample(edge, uv).rgb * 0.5h;
  for (int i = 0; i < 4; i++) c += image.sample(edge, uv + (float2(i & 1, i >> 1) * 2 - 1) * t).rgb * 0.125h;
  out.write(half4(c, 1), id);
}

/// Blurs a smaller level into a larger one. `share`: how much of the result comes from the smaller one.
kernel void bloomUp(constant float& share [[buffer(2)]], texture2d<half> smaller [[texture(0)]], texture2d<half> same [[texture(1)]], texture2d<half, access::write> out [[texture(2)]],
                    uint2 id [[thread_position_in_grid]]) {
  float2 t = 1 / float2(smaller.get_width(), smaller.get_height()), uv = (float2(id) + 0.5) / float2(out.get_width(), out.get_height());
  half3 c = 0;
  for (int i = 0; i < 4; i++) {
    c += smaller.sample(edge, uv + (float2(i & 1, i >> 1) - 0.5) * t).rgb * 0.1667h;
    c += smaller.sample(edge, uv + (i < 2 ? float2(i * 2 - 1, 0) : float2(0, i * 2 - 5)) * t).rgb * 0.0833h;
  }
  if (share < 1) c = mix(same.read(id).rgb, c, half(share));
  out.write(half4(c, 1), id);
}

// MARK: Motion blur

/// Longest motion in each block of 16 x 16 pixels, in UV per frame.
kernel void motionTiles(constant FrameUniforms& f [[buffer(0)]], texture2d<float, access::read> motion [[texture(0)]], texture2d<float, access::write> out [[texture(1)]],
                        uint2 id [[thread_position_in_grid]]) {
  float2 best = 0;
  uint2 limit = uint2(f.renderSize) - 1;
  for (uint y = 0; y < 8; y++) for (uint x = 0; x < 8; x++) {
    float2 m = motion.read(min(id * 16 + uint2(x, y) * 2 + 1, limit)).xy;
    if (dot(m, m) > dot(best, best)) best = m;
  }
  out.write(float4(best, 0, 0), id);
}

/// Half a frame's motion as a camera shutter would see it. Things blur over their surroundings, and the background never bleeds over them.
kernel void motionBlur(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant float& shutter [[buffer(2)]], texture2d<half> image [[texture(0)]],
                       texture2d<float, access::read> motion [[texture(1)]], depth2d<float, access::read> depth [[texture(2)]], texture2d<float, access::read> tiles [[texture(3)]],
                       texture2d<half, access::write> out [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  float2 size = float2(out.get_width(), out.get_height()), uv = (float2(id) + 0.5) / size;
  uint2 p = uint2(uv * f.renderSize), limit = uint2(f.renderSize) - 1;
  int2 tile = int2(p / 16), last = int2(limit / 16);
  float2 longest = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    float2 m = tiles.read(uint2(clamp(tile + int2(x, y), int2(0), last))).xy;
    if (dot(m, m) > dot(longest, longest)) longest = m;
  }
  half4 own = image.read(id);
  float2 v = longest * shutter;
  float pixels = length(v * size);
  if (pixels < 1.5) { out.write(own, id); return; }
  if (pixels > 48) v *= 48 / pixels;
  float n = float(s.blueNoise.read(id & 63).x), z = depth.read(p), mine = length(motion.read(p).xy * shutter * size);
  float4 sum = float4(float3(own.rgb), 1);
  const int count = 10;
  for (int i = 0; i < count; i++) {
    float t = (float(i) + n) / count - 0.5;
    float2 q = uv + v * t;
    if (any(q < 0) || any(q > 1)) continue;
    uint2 k = min(uint2(q * f.renderSize), limit);
    float d = depth.read(k), way = abs(t) * min(pixels, 48.0), theirs = length(motion.read(k).xy * shutter * size);
    // In front: its own motion decides whether it reaches this pixel. Behind: only if this pixel moves itself.
    float w = d > z * 1.03 ? saturate(theirs - way + 1) : saturate(mine - way + 1);
    sum += float4(float3(image.sample(edge, q).rgb), 1) * w;
  }
  out.write(half4(half3(sum.rgb / sum.a), own.a), id);
}

// MARK: Frost

/// Growth of ice on a hexagonal lattice (after Reiter 2005). Rows are shifted by half a cell. State: water in a cell, 1 or more is ice.
kernel void frostSeed(texture2d<float, access::write> state [[texture(0)]], texture2d<float, access::write> time [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  float2 size = float2(state.get_width(), state.get_height()), p = float2(id);
  float border = min(min(p.x, size.x - 1 - p.x), min(p.y, size.y - 1 - p.y));
  bool seed = border < 1 && (hash2(id) & 15) == 0;
  // Damp patches and dry patches make ferns of different width.
  float damp = 0.30 + 0.24 * valueNoise(p * 0.017 + 5) + 0.10 * valueNoise(p * 0.06 + 31);
  state.write(seed ? 1 : damp, id);
  time.write(seed ? 0 : 1, id);
}
kernel void frostGrow(constant float2& step [[buffer(2)]], texture2d<float, access::read> before [[texture(0)]], texture2d<float, access::write> after [[texture(1)]],
                      texture2d<float, access::read_write> time [[texture(2)]], uint2 id [[thread_position_in_grid]]) {
  int2 size = int2(before.get_width(), before.get_height()), p = int2(id);
  int side = (p.y & 1) ? 1 : -1;
  int2 around[6] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(side, 1), int2(side, -1)};
  float own = before.read(id).x, sum = 0;
  bool wet = own >= 1;
  float v[6]; int2 q[6];
  for (int i = 0; i < 6; i++) { q[i] = clamp(p + around[i], int2(0), size - 1); v[i] = before.read(uint2(q[i])).x; if (v[i] >= 1) wet = true; }
  // Only water that is not next to ice moves. Whether a neighbour is next to ice needs its own neighbours.
  for (int i = 0; i < 6; i++) {
    bool held = v[i] >= 1;
    int s = (q[i].y & 1) ? 1 : -1;
    int2 b[6] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(s, 1), int2(s, -1)};
    for (int k = 0; k < 6 && !held; k++) held = before.read(uint2(clamp(q[i] + b[k], int2(0), size - 1))).x >= 1;
    if (!held) sum += v[i];
  }
  float free = wet ? 0 : own, next = free + 0.5 * (sum / 6 - free) + (wet ? own + 0.0022 + 0.0016 * valueNoise(float2(p) * 0.03) : 0);
  after.write(next, id);
  if (own < 1 && next >= 1) time.write(step.x, id);
}
/// r: when a place freezes (0 first, 1 never), g: thickness, ba: slope.
kernel void frostBake(texture2d<float, access::read> state [[texture(0)]], texture2d<float, access::read> time [[texture(1)]], texture2d<half, access::write> out [[texture(2)]],
                      uint2 id [[thread_position_in_grid]]) {
  int2 size = int2(state.get_width(), state.get_height()), p = int2(id);
  auto height = [&](int2 q) { q = clamp(q, int2(0), size - 1); return saturate((state.read(uint2(q)).x - 0.92) * 0.9); };
  float h = 0, t = 0, w = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    float k = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
    h += height(p + int2(x, y)) * k; t += time.read(uint2(clamp(p + int2(x, y), int2(0), size - 1))).x * k; w += k;
  }
  float2 slope = float2(height(p + int2(1, 0)) - height(p - int2(1, 0)), height(p + int2(0, 1)) - height(p - int2(0, 1)));
  out.write(half4(half(t / w), half(h / w), half2(slope * 0.5 + 0.5)), id);
}

// MARK: Final image

struct FinishVertex { float4 position [[position]]; float2 uv; };
vertex FinishVertex finishVertex(uint id [[vertex_id]]) {
  float2 p = float2((id << 1) & 2, id & 2);
  return FinishVertex{float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1), p};
}

/// Brings a smaller picture to full size: a cubic filter with five bilinear reads, which sharpen it at the same time.
static inline float3 enlarge(texture2d<half> image, float2 uv) {
  float2 size = float2(image.get_width(), image.get_height()), p = uv * size, c = floor(p - 0.5) + 0.5, x = p - c;
  float2 w0 = x * (-0.5 + x * (1 - 0.5 * x)), w1 = 1 + x * x * (-2.5 + 1.5 * x), w2 = x * (0.5 + x * (2 - 1.5 * x)), w3 = x * x * (-0.5 + 0.5 * x), w = w1 + w2;
  float2 a = (c - 1) / size, m = (c + w2 / w) / size, b = (c + 2) / size;
  float3 middle = float3(image.sample(edge, m).rgb), l = float3(image.sample(edge, float2(a.x, m.y)).rgb), r = float3(image.sample(edge, float2(b.x, m.y)).rgb);
  float3 u = float3(image.sample(edge, float2(m.x, a.y)).rgb), d = float3(image.sample(edge, float2(m.x, b.y)).rgb);
  float k = w.x * w.y, kl = w0.x * w.y, kr = w3.x * w.y, ku = w.x * w0.y, kd = w.x * w3.y;
  float3 sum = (middle * k + l * kl + r * kr + u * ku + d * kd) / (k + kl + kr + ku + kd), lo = min(middle, min(min(l, r), min(u, d))), hi = max(middle, max(max(l, r), max(u, d)));
  return clamp(sum + (sum - (l + r + u + d) * 0.25) * 0.30, lo, hi);
}

fragment float4 finishFragment(FinishVertex in [[stage_in]], constant Scene& s [[buffer(1)]], constant Finish& k [[buffer(2)]], texture2d<half> image [[texture(0)]],
                               texture2d<float, access::read> exposure [[texture(1)]], texture2d<half> bloom [[texture(2)]], texture2d<half> blurred [[texture(3)]],
                               texture2d<half> wide [[texture(4)]], texture2d<half> frost [[texture(5)]]) {
  float2 uv = in.uv, q = uv * 2 - 1;
  float gain = exposure.read(uint2(0)).x * k.tone.z, rim = dot(q, q);
  float ice = 0, film = 0, relief = 0;
  if (k.screen.y > 0) {
    constexpr sampler smp(filter::linear, mip_filter::linear, address::mirrored_repeat);
    // The same crystals at three sizes: ferns that reach in from the rim, feathers on them, and grain.
    float4 z = float4(frost.sample(smp, uv)), y = float4(frost.sample(smp, uv * 2.7 + float2(0.21, 0.43))), w = float4(frost.sample(smp, uv.yx * 6.3 + 0.3));
    float near = min(min(uv.x, 1 - uv.x) * k.gamutZ.w, min(uv.y, 1 - uv.y)), body = z.g * 0.40 + y.g * 0.36 + w.g * 0.24;
    float reach = k.screen.y * (0.07 + 0.20 * (1 - z.r)) * (0.75 + 0.35 * rim), cover = smoothstep(reach, reach * 0.1, near);
    float2 slope = (z.ba - 0.5) * 0.7 + (y.ba - 0.5) * 0.9 + (w.ba - 0.5) * 0.6;
    ice = cover * (0.14 + 0.86 * smoothstep(0.08, 0.60, body));
    film = smoothstep(reach * 1.6, 0.0, near);
    relief = dot(slope, float2(-0.55, -0.83));
    uv -= slope * float2(1, k.gamutZ.w) * 0.022 * cover;
  }
  bool smaller = float(image.get_width()) < k.size.x - 1;
  float3 c = smaller && k.screen.z <= 0 ? enlarge(image, uv) : float3(image.sample(edge, uv).rgb);
  if (k.screen.z <= 0 && !smaller) {
    // The upscaler leaves edges a little soft. Sharpen within the range of the neighbours, so nothing rings.
    float3 a = float3(image.sample(edge, uv, int2(0, -1)).rgb), b = float3(image.sample(edge, uv, int2(-1, 0)).rgb);
    float3 d = float3(image.sample(edge, uv, int2(1, 0)).rgb), e = float3(image.sample(edge, uv, int2(0, 1)).rgb);
    float3 lo = min(min(a, b), min(d, e)), hi = max(max(a, b), max(d, e));
    c = clamp(c + (c - (a + b + d + e) * 0.25) * 0.45, min(lo, c), max(hi, c));
  }
  c *= gain;
  float3 glow = float3(bloom.sample(edge, uv).rgb), broad = float3(wide.sample(edge, uv).rgb);
  if (k.screen.z > 0) {
    float3 soft = float3(blurred.sample(edge, uv).rgb);
    c = mix(mix(c, glow, saturate(k.screen.z * 3)), soft, saturate(k.screen.z * 1.5 - 0.5));
  }
  c = mix(c, glow, k.shadows.w);
  if (k.screen.y > 0) {
    float3 light = broad * 0.75 + 0.16;
    c = mix(c, broad * 0.85 + 0.04, film * 0.45);
    c = mix(c, light * float3(0.94, 1.01, 1.08) * max(0.72 + 0.45 * ice + relief * 1.3, 0.3), ice * 0.68);
  }
  c *= 1 - k.lights.w * smoothstep(0.3, 2.0, rim);
  if (k.screen.x > 0) {
    // A hit shows as a red rim that leaves the middle of the view alone.
    float hurt = k.screen.x * smoothstep(0.45, 1.75, rim);
    c = mix(c, float3(luminance(c)) * float3(1.0, 0.16, 0.14) + float3(0.30, 0.008, 0.012), hurt * 0.85);
  }
  c = finishColor(k, c) * (1 - k.screen.w);
  float n = float(s.blueNoise.read(uint2(in.position.xy) & 63).x) - 0.5;
  return float4(finishOutput(k, c, n), 1);
}
