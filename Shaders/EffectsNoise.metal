// Noise volumes, made once when the game starts. Everything tiles.

static inline float3 hashCell(int3 c, int period, uint seed) {
  uint3 k = uint3((c % period + period) % period);
  uint h = hash3(k + seed * 7919u);
  return float3(float(h & 1023), float((h >> 10) & 1023), float((h >> 20) & 1023)) / 1023;
}

/// Distance to the nearest point of a jittered grid: 1 at a point, 0 far away.
static inline float cells(float3 p, int period, uint seed) {
  float3 q = p * float(period), f = fract(q);
  int3 i = int3(floor(q));
  float d = 1e9;
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    int3 o = int3(x, y, z);
    float3 v = float3(o) + hashCell(i + o, period, seed) - f;
    d = min(d, dot(v, v));
  }
  return saturate(1 - sqrt(d));
}

/// Gradient noise, about -1...1.
static inline float gradient(float3 p, int period, uint seed) {
  float3 q = p * float(period), f = fract(q), u = f * f * f * (f * (f * 6 - 15) + 10);
  int3 i = int3(floor(q));
  float v[8];
  for (int k = 0; k < 8; k++) {
    int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
    v[k] = dot(normalize(hashCell(i + o, period, seed) * 2 - 1 + 1e-3), f - float3(o));
  }
  return mix(mix(mix(v[0], v[1], u.x), mix(v[2], v[3], u.x), u.y), mix(mix(v[4], v[5], u.x), mix(v[6], v[7], u.x), u.y), u.z) * 1.5;
}
static inline float fbm(float3 p, int period, int octaves, uint seed) {
  float s = 0, a = 0.5;
  for (int i = 0; i < octaves; i++) { s += gradient(p, period << i, seed + uint(i)) * a; a *= 0.5; }
  return s;
}

kernel void makeNoise(texture3d<half, access::write> out [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
  float3 p = (float3(id) + 0.5) / float3(out.get_width(), out.get_height(), out.get_depth());
  float big = cells(p, 4, 1) * 0.625 + cells(p, 8, 2) * 0.25 + cells(p, 16, 3) * 0.125;
  float small = cells(p, 10, 4) * 0.55 + cells(p, 20, 5) * 0.3 + cells(p, 40, 6) * 0.15;
  float soft = saturate(fbm(p, 4, 5, 10) * 0.75 + 0.5);
  // Perlin noise with rounded, billowing bulges.
  float lump = saturate(remap(saturate(abs(fbm(p, 3, 5, 20) * 0.55 + 0.5)), big - 1, 1));
  out.write(half4(half3(float3(lump, big, small)), half(soft)), id);
}

/// Divergence-free turbulence for particles, and a scalar.
kernel void makeCurl(texture3d<half, access::write> out [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
  float n = float(out.get_width()), e = 1 / n;
  float3 p = (float3(id) + 0.5) * e;
  auto potential = [](float3 q) { return float3(fbm(q, 4, 3, 40), fbm(q, 4, 3, 50), fbm(q, 4, 3, 60)); };
  float3 x0 = potential(p - float3(e, 0, 0)), x1 = potential(p + float3(e, 0, 0)), y0 = potential(p - float3(0, e, 0)), y1 = potential(p + float3(0, e, 0));
  float3 z0 = potential(p - float3(0, 0, e)), z1 = potential(p + float3(0, 0, e));
  float3 c = float3((y1.z - y0.z) - (z1.y - z0.y), (z1.x - z0.x) - (x1.z - x0.z), (x1.y - x0.y) - (y1.x - y0.x)) / (2 * e);
  out.write(half4(half3(clamp(c * 0.14, -1.0, 1.0)), half(fbm(p, 6, 4, 70))), id);
}
