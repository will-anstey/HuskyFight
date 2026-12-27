// The picture halfway between the last frame and this one. Needs Common.metal.
//
// Each of its pixels asks what was there at that moment. Mostly it has moved on to a place nearby in the new picture, and the motion vectors
// say where. Something nearer may have been in front, which is why each square of the picture knows its nearest thing. And what the new
// picture hides is still in the last one. MetalFX does the same without knowing the scene, for ten times the price.

constant uint BETWEEN_TILE = 16;

/// How the nearest and the farthest thing in each square of pixels move, and how far away they are.
kernel void betweenTiles(constant FrameUniforms& f [[buffer(0)]], depth2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> motion [[texture(1)]],
                         texture2d<float, access::write> front [[texture(2)]], texture2d<float, access::write> back [[texture(3)]], uint2 id [[thread_position_in_grid]]) {
  uint2 limit = uint2(f.renderSize) - 1, a = min(id * BETWEEN_TILE, limit), b = a;
  float most = -1, least = 2;
  for (uint i = 0; i < 64; i++) {
    uint2 p = min(id * BETWEEN_TILE + uint2((i & 7) * 2 + (i >> 3 & 1), (i >> 3) * 2), limit);
    float d = depth.read(p);
    if (d > most) { most = d; a = p; }
    if (d < least) { least = d; b = p; }
  }
  front.write(float4(motion.read(a).xy, most, least), id);
  back.write(float4(motion.read(b).xy, 0, 0), id);
}

/// The same for each square together with its neighbours: motion of the nearest thing in xy, of the farthest in zw.
kernel void betweenSpread(constant FrameUniforms& f [[buffer(0)]], texture2d<float, access::read> front [[texture(0)]], texture2d<float, access::read> back [[texture(1)]],
                          texture2d<float, access::write> out [[texture(2)]], uint2 id [[thread_position_in_grid]]) {
  int2 last = (int2(f.renderSize) - 1) / int(BETWEEN_TILE);
  float most = -1, least = 2;
  float4 r = 0;
  for (int i = 0; i < 9; i++) {
    uint2 q = uint2(clamp(int2(id) + int2(i % 3, i / 3) - 1, int2(0), last));
    float4 v = front.read(q);
    if (v.z > most) { most = v.z; r.xy = v.xy; }
    if (v.w < least) { least = v.w; r.zw = back.read(q).xy; }
  }
  out.write(r, id);
}

/// Cubic filter with five bilinear reads, so that a shifted picture stays as sharp as it was. Bright spots do not ring.
static inline half3 readSharp(texture2d<half> t, float2 uv, float2 size) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  float2 p = uv * size, c = floor(p - 0.5) + 0.5, x = p - c;
  float2 w0 = x * (-0.5 + x * (1 - 0.5 * x)), w1 = 1 + x * x * (-2.5 + 1.5 * x), w2 = x * (0.5 + x * (2 - 1.5 * x)), w3 = x * x * (-0.5 + 0.5 * x), w = w1 + w2;
  float2 a = (c - 1) / size, m = (c + w2 / w) / size, b = (c + 2) / size;
  half3 middle = t.sample(smp, m).rgb, l = t.sample(smp, float2(a.x, m.y)).rgb, r = t.sample(smp, float2(b.x, m.y)).rgb, u = t.sample(smp, float2(m.x, a.y)).rgb, d = t.sample(smp, float2(m.x, b.y)).rgb;
  half k = half(w.x * w.y), kl = half(w0.x * w.y), kr = half(w3.x * w.y), ku = half(w.x * w0.y), kd = half(w.x * w3.y);
  half3 sum = (middle * k + l * kl + r * kr + u * ku + d * kd) / (k + kl + kr + ku + kd);
  return clamp(sum, min(middle, min(min(l, r), min(u, d))), max(middle, max(max(l, r), max(u, d))));
}

kernel void between(constant FrameUniforms& f [[buffer(0)]], texture2d<half> now [[texture(0)]], texture2d<half> before [[texture(1)]], texture2d<float, access::read> motion [[texture(2)]],
                    texture2d<float, access::read> tiles [[texture(3)]], texture2d<half, access::write> out [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  float2 size = float2(now.get_width(), now.get_height()), uv = (float2(id) + 0.5) / size, px = f.renderSize, shift = f.jitter * float2(0.5, -0.5) * px;
  auto moves = [&](float2 at) { return motion.read(uint2(clamp(at * px + shift, 0.0, px - 1))).xy; };
  float2 first = moves(uv);
  float4 around = tiles.read(uint2(uv * px) / BETWEEN_TILE);
  if (max3(float3(length(first * px), length(around.xy * px), length(around.zw * px))) < 0.03) { out.write(now.read(id), id); return; }

  // Where the thing at this place is in the new picture. The second guess is good, because motion changes slowly across a surface.
  float2 m = moves(uv - first * 0.5), p = uv - m * 0.5;
  float wrong = length((moves(p) - m) * px), apart = length((around.xy - m) * px);
  float2 n = moves(uv - around.xy * 0.5);
  if (apart > 1 && length((n - around.xy) * px) < 0.25 * apart + 0.25) { p = uv - n * 0.5; m = n; wrong = 0; }

  half3 c;
  if (wrong > 1 + 0.15 * apart) c = readSharp(before, uv + around.zw * 0.5, size);
  else if (any(p < 0) || any(p > 1)) c = readSharp(before, uv + m * 0.5, size);
  else c = readSharp(now, p, size);
  out.write(half4(c, 1), id);
}
