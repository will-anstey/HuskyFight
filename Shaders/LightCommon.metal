// Light sources. Needs Common.metal.

struct LightSample { float3 direction; float distance; float3 irradiance; };   // irradiance / pi at normal incidence

/// How bright the lamps out of doors are: off by day, except in thick weather. They come on in the late afternoon and go off soon after sunrise.
static inline float streetLamps(constant FrameUniforms& f) {
  float day = (f.sunDirection.x < 0 ? smoothstep(0.19, 0.30, f.sunDirection.y) : smoothstep(0.02, 0.12, f.sunDirection.y)) * f.sunColor.w;
  return 1 - day * (1 - smoothstep(0.75, 0.95, f.cloudCover));
}

/// A light of the table. Those out of doors are marked with a negative colour.
static inline LightGPU lightAt(constant FrameUniforms& f, constant Scene& s, uint i) {
  LightGPU l = s.lights[i];
  float3 c = float3(l.color);
  if (min3(c.x, c.y, c.z) < 0) l.color = packed_float3(-c * streetLamps(f));
  return l;
}

/// Smooth end of a light's range.
static inline float rangeWindow(float d, float range) { return sq(saturate(1 - sq(sq(d / range)))); }

/// Light that arrives at p from the middle of a light, ignoring what is in between. Good enough to choose lights.
static inline float3 lightEstimate(LightGPU l, float3 p, float3 n) {
  float3 d = float3(l.position) - p;
  float d2 = dot(d, d), len = sqrt(d2);
  if (len >= l.range) return 0;
  float3 dir = d / max(len, 1e-4);
  float extent = l.kind == LIGHT_PANEL ? max(float(l.size.x), float(l.size.y)) : l.radius;
  // A large panel still lights surfaces that its centre is slightly behind of.
  float wrap = saturate(extent / max(len, extent)) * 0.5;
  float facing = saturate((dot(n, dir) + wrap) / (1 + wrap)), shape = 1;
  if (l.kind == LIGHT_PANEL) shape = saturate(-dot(float3(l.direction), dir) + 0.02);
  else if (l.kind == LIGHT_SPOT) shape = smoothstep(float(l.size.x), float(l.size.y), -dot(float3(l.direction), dir));
  return float3(l.color) * (facing * shape * rangeWindow(len, l.range) / max(d2, 0.04 + extent * extent * 0.5));
}

/// A random point of a light as seen from p.
static inline LightSample sampleLight(LightGPU l, float3 p, float2 u) {
  float3 q = l.position;
  if (l.kind == LIGHT_PANEL) {
    float3 T = l.tangent, B = cross(float3(l.direction), T);
    u = (u * 2 - 1) * 0.98;
    q += T * (u.x * l.size.x) + B * (u.y * l.size.y);
  } else {
    float3 toward = normalize(p - q), T, B; basis(toward, T, B);
    float a = 2 * PI * u.x, r = sqrt(u.y) * l.radius;
    q += T * (cos(a) * r) + B * (sin(a) * r) + toward * l.radius * 0.5;
  }
  float3 d = q - p;
  float d2 = max(dot(d, d), 0.01), len = sqrt(d2);
  LightSample s;
  s.direction = d / len; s.distance = len;
  float shape = 1;
  if (l.kind == LIGHT_PANEL) shape = saturate(-dot(float3(l.direction), s.direction));
  else if (l.kind == LIGHT_SPOT) shape = smoothstep(float(l.size.x), float(l.size.y), -dot(float3(l.direction), s.direction));
  // A lamp has a globe around it. Without this, leaves and the post right at a street lamp burn out to white.
  s.irradiance = float3(l.color) * (shape * rangeWindow(len, l.range) / (l.kind == LIGHT_PANEL ? d2 : d2 + 0.5));
  return s;
}

/// The lights that can reach a point: first index and count in Scene.lightIndices.
static inline uint2 lightCell(constant FrameUniforms& f, constant Scene& s, float3 p) {
  if (!(f.flags & FRAME_HAS_LIGHTS)) return 0;
  int3 c = int3(floor((p - f.lightGridOrigin.xyz) * float3(f.lightGridOrigin.w, 0.5, f.lightGridOrigin.w)));
  if (any(c < 0) || any(c >= int3(f.lightGridSize.xyz))) return 0;
  uint v = s.lightGrid[(uint(c.y) * f.lightGridSize.z + uint(c.z)) * f.lightGridSize.x + uint(c.x)];
  return uint2(v >> 8, v & 255);
}

/// Picks one light with probability proportional to its estimated contribution. Returns the index and 1 / probability.
static inline float chooseLight(constant FrameUniforms& f, constant Scene& s, float3 p, float3 n, float u, bool withDynamic, thread uint& chosen) {
  uint2 cell = lightCell(f, s, p);
  float total = 0, best = 0;
  uint count = cell.y + (withDynamic ? min(f.dynamicLightCount, 64u) : 0);
  for (uint i = 0; i < count; i++) {
    uint index = i < cell.y ? uint(s.lightIndices[cell.x + i]) : f.lightGridSize.w + i - cell.y;
    float w = luminance(lightEstimate(lightAt(f, s, index), p, n));
    if (w <= 0) continue;
    total += w;
    // Weighted reservoir with a single random number.
    float pick = w / total;
    if (u < pick) { chosen = index; best = w; u /= pick; } else u = (u - pick) / (1 - pick);
  }
  return best > 0 ? total / best : 0;
}
