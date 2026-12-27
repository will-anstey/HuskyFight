// Sky: light scattered by the air (after Hillaire 2020), clouds, sun, moon and stars. Needs EffectsCommon. Lengths in kilometres.
//
// transmittance and multiple are tables that never change. skyTable is redrawn when the sun moves. Two cloud maps are complete and
// fade into each other while a third one is drawn a tile at a time. Everything that shows the sky puts these together in skyColor().

constant float EARTH_KM = 6371, AIR_KM = 6471, VIEW_KM = 0.05;

// MARK: Air

struct Medium { float3 rayleigh; float mie; float3 extinction; };
static inline Medium medium(float h, float haze) {
  Medium m;
  m.rayleigh = float3(5.802, 13.558, 33.1) * 1e-3 * exp(-h / 8);
  float a = exp(-h / 1.2) * haze;
  m.mie = 3.996e-3 * a;
  m.extinction = m.rayleigh + 4.44e-3 * a + float3(0.65, 1.881, 0.085) * 1e-3 * max(0.0, 1 - abs(h - 25) / 15);
  return m;
}
static inline float shellDistance(float3 p, float3 d, float r) { float b = dot(p, d), c = dot(p, p) - r * r, q = b * b - c; return q < 0 ? -1 : -b + sqrt(q); }
static inline bool hitsEarth(float3 p, float3 d) { float b = dot(p, d); return b < 0 && b * b - dot(p, p) + EARTH_KM * EARTH_KM > 0; }

constexpr sampler tableSampler(filter::linear, address::clamp_to_edge);

/// Share of light that crosses the air from space to a height, by the cosine of its angle to the vertical.
static inline float2 transmittanceUV(float h, float mu) {
  float r = EARTH_KM + h, H = sqrt(AIR_KM * AIR_KM - EARTH_KM * EARTH_KM), rho = sqrt(max(0.0, r * r - EARTH_KM * EARTH_KM));
  float d = max(0.0, -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1) + AIR_KM * AIR_KM))), lo = AIR_KM - r, hi = rho + H;
  return float2((d - lo) / (hi - lo), rho / H);
}
static inline float3 sunlightAt(texture2d<half> table, float h, float mu) {
  // The disc sinks below the horizon over half a degree.
  float r = EARTH_KM + h, horizon = -sqrt(max(0.0, 1 - sq(EARTH_KM / r)));
  return float3(table.sample(tableSampler, transmittanceUV(h, max(mu, horizon + 0.002))).rgb) * smoothstep(horizon - 0.006, horizon + 0.004, mu);
}

kernel void makeTransmittance(texture2d<half, access::write> out [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  float2 uv = float2(id) / float2(out.get_width() - 1, out.get_height() - 1);
  float H = sqrt(AIR_KM * AIR_KM - EARTH_KM * EARTH_KM), rho = H * uv.y, r = sqrt(rho * rho + EARTH_KM * EARTH_KM);
  float lo = AIR_KM - r, hi = rho + H, d = lo + uv.x * (hi - lo), mu = d == 0 ? 1 : clamp((H * H - rho * rho - d * d) / (2 * r * d), -1.0, 1.0);
  float3 p = float3(0, r, 0), dir = float3(sqrt(max(0.0, 1 - mu * mu)), mu, 0), t = 0;
  float dt = shellDistance(p, dir, AIR_KM) / 40;
  for (int i = 0; i < 40; i++) t += medium(length(p + dir * (float(i) + 0.5) * dt) - EARTH_KM, 1).extinction * dt;
  out.write(half4(half3(exp(-t)), 1), id);
}

/// Light that has been scattered twice or more, for sunlight of brightness 1. x: cosine of the sun's angle, y: height.
kernel void makeMultiple(texture2d<half> transmittance [[texture(0)]], texture2d<half, access::write> out [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  float2 uv = float2(id) / float2(out.get_width() - 1, out.get_height() - 1);
  float mu = uv.x * 2 - 1, h = uv.y * uv.y * 60 + 0.01;
  float3 p = float3(0, EARTH_KM + h, 0), sun = float3(sqrt(max(0.0, 1 - mu * mu)), mu, 0), light = 0, again = 0;
  for (int i = 0; i < 64; i++) {
    float z = 1 - 2 * (float(i) + 0.5) / 64, a = float(i) * 2.3999632, r = sqrt(max(0.0, 1 - z * z));
    float3 d = float3(cos(a) * r, z, sin(a) * r), through = 1;
    bool ground = hitsEarth(p, d);
    float b = dot(p, d), len = ground ? -b - sqrt(max(0.0, b * b - dot(p, p) + EARTH_KM * EARTH_KM)) : shellDistance(p, d, AIR_KM), dt = len / 20;
    for (int k = 0; k < 20; k++) {
      float3 q = p + d * (float(k) + 0.3) * dt;
      float l = length(q);
      Medium m = medium(l - EARTH_KM, 1);
      float3 s = m.rayleigh + m.mie, e = exp(-m.extinction * dt), part = (1 - e) / m.extinction * through;
      light += part * s * sunlightAt(transmittance, l - EARTH_KM, dot(q, sun) / l) / (4 * PI);
      again += part * s;
      through *= e;
    }
    if (ground) { float3 q = normalize(p + d * len); light += through * sunlightAt(transmittance, 0, dot(q, sun)) * saturate(dot(q, sun)) * 0.25 / PI; }
  }
  light /= 64; again /= 64;
  out.write(half4(half3(light / (1 - again)), 1), id);
}

/// Radiance of clear air by direction. First table: everything but the glow around the sun. Second: that glow, without its phase function.
kernel void makeSkyTable(constant Effects& x [[buffer(2)]], texture2d<half> transmittance [[texture(0)]], texture2d<half> multiple [[texture(1)]],
                         texture2d<half, access::write> scattered [[texture(2)]], texture2d<half, access::write> forward [[texture(3)]], uint2 id [[thread_position_in_grid]]) {
  float2 size = float2(scattered.get_width(), scattered.get_height()), uv = float2(float(id.x) + 0.5, float(id.y)) / float2(size.x, size.y - 1);
  float a = (uv.x - 0.5) * 2 * PI, e = max(uv.y * uv.y * PI / 2, 0.0005);
  float3 d = float3(sin(a) * cos(e), sin(e), -cos(a) * cos(e)), p = float3(0, EARTH_KM + VIEW_KM, 0), through = 1, sum = 0, glow = 0;
  float len = shellDistance(p, d, AIR_KM), last = 0;
  float3 lights[2] = {x.sunLight.rgb, x.moonLight.rgb}, dirs[2] = {x.sun.xyz, x.moon.xyz};
  for (int i = 0; i < 40; i++) {
    float t = len * sq((float(i) + 1) / 40), dt = t - last;
    float3 q = p + d * (last + dt * 0.5);
    last = t;
    float l = length(q), h = l - EARTH_KM;
    Medium m = medium(h, x.sunLight.w);
    float3 s = m.rayleigh + m.mie, ext = exp(-m.extinction * dt), part = (1 - ext) / m.extinction * through;
    for (int k = 0; k < 2; k++) {
      if (lights[k].g <= 0) continue;
      float up = dot(q, dirs[k]) / l, mu = dot(d, dirs[k]);
      float3 lit = sunlightAt(transmittance, h, up) * lights[k] * PI;
      sum += part * (m.rayleigh * lit * (3 / (16 * PI) * (1 + mu * mu))
                     + s * float3(multiple.sample(tableSampler, float2(up * 0.5 + 0.5, sqrt(saturate(h / 60)))).rgb) * lights[k] * PI);
      if (k == 0) glow += part * m.mie * lit; else sum += part * m.mie * lit * phaseHG(mu, 0.76);
    }
    through *= ext;
  }
  scattered.write(half4(half3(sum), 1), id);
  forward.write(half4(half3(glow), 1), id);
}

// MARK: Clouds

/// Upper half of the sphere on a square, the horizon along its border.
static inline float2 domeUV(float3 d) { float2 p = d.xz / (abs(d.x) + abs(d.y) + abs(d.z)); return float2(p.x + p.y, p.x - p.y) * 0.5 + 0.5; }
static inline float3 domeDirection(float2 uv) { float2 e = uv * 2 - 1, p = float2(e.x + e.y, e.x - e.y) * 0.5; return normalize(float3(p.x, 1 - abs(p.x) - abs(p.y), p.y)); }

/// Distance to a height above the ground, allowing for the curve of the earth.
static inline float heightDistance(float3 d, float h) { float b = EARTH_KM * d.y; return -b + sqrt(b * b + 2 * EARTH_KM * h + h * h); }

/// 0 for single clouds, 1 for a closed layer, which is thick everywhere and has no edges to speak of.
static inline float cloudClosed(constant Effects& x) { return saturate(x.cloud.x * 2.5 - 1.25); }

static inline float cloudShape(constant Effects& x, texture3d<half> noise, float3 p, float cover, bool fine) {
  float h = (p.y - x.cloud.y) / x.cloud.z;
  if (h <= 0 || h >= 1) return 0;
  float2 drift = p.xz;
  float weather = noise3(noise, float3(drift * 0.031 + 0.37, 0.5), 2).a, c = saturate(cover * 1.12 + (weather - 0.5) * 1.1 * (1 - cover * 0.6));
  if (c <= 0.02) return 0;
  // Flat bases, rounded tops that only the densest clouds fill.
  float round = saturate(h * 9) * saturate((1 - h) * mix(1.4, 5.0, cover)), wide = mix(0.17, 0.11, saturate(cover * 1.4 - 0.4));
  float4 n = noise3(noise, float3(drift.x + h * 0.25, p.y * 1.4, drift.y) * wide + float3(0, 0.11, 0), 1);
  float shape = saturate(remap(n.r * 0.72 + n.g * 0.28, 0.22, 0.86)) * round;
  float closed = cloudClosed(x), d = saturate((shape - (1 - c)) / max(c, 0.05) * mix(1.0, 1.5, closed));
  if (d <= 0) return 0;
  if (fine) {
    // Two sizes of wisps: rounded above, torn below.
    float4 f = noise3(noise, float3(drift.x, p.y * 1.2, drift.y) * 0.83 + float3(0.3, 0, 0.7));
    float4 g = noise3(noise, float3(drift.x, p.y, drift.y) * 2.9 + float3(0.1, 0, 0.4));
    float torn = mix(f.b, g.b, 0.42 * (1 - closed)), wisp = mix(torn, 1 - torn, saturate(h * 4));
    d = saturate((d - wisp * 0.42 * (1 - d * 0.6)) / (1 - 0.42 * wisp));
  }
  return d * (0.45 + 0.55 * h);
}

/// One tile of a cloud map: light in rgb, what shows through in a.
kernel void drawClouds(constant Effects& x [[buffer(2)]], constant float4& tile [[buffer(3)]], texture3d<half> noise [[texture(0)]], texture2d<half> transmittance [[texture(1)]],
                       texture2d<half> scattered [[texture(2)]], texture2d<half> forward [[texture(3)]], texture2d<half, access::write> out [[texture(4)]],
                       uint2 id [[thread_position_in_grid]]) {
  uint2 px = id + uint2(tile.xy);
  if (px.x >= out.get_width() || px.y >= out.get_height()) return;
  float3 d = domeDirection((float2(px) + 0.5) / float2(out.get_width(), out.get_height()));
  float2 moved = tile.zw;                 // km, by the wind since the start
  float cover = x.cloud.x, closed = cloudClosed(x);
  float3 light = 0, L = x.sun.w > 0 ? x.sun.xyz : x.moon.xyz;
  float through = 1, first = 0, weight = 0;
  // Direct sunlight must never disagree with the picture, so clouds leave a gap around the sun.
  // Its rim wanders, or it would show as a clean circle.
  float2 plane = d.xz / max(d.y + 0.2, 0.05);
  float wander = noise3(noise, float3(plane * 0.21 + 0.3, 0.7), 1).r * 0.65 + noise3(noise, float3(plane * 0.7, 0.2), 1).r * 0.35;
  float gap = 1 - x.cloudLight.w * (1 - smoothstep(0.03, 0.30, acos(clamp(dot(d, L), -1.0, 1.0)) * clamp(1 + (wander - 0.42) * 3.4, 0.3, 2.2)));
  if (cover > 0.01 && d.y > 0.004) {
    float near = heightDistance(d, x.cloud.y), far = min(heightDistance(d, x.cloud.y + x.cloud.z), near + 14), len = far - near;
    int steps = int(clamp(28 + len * 5, 30.0, 72.0));
    float dt = len / float(steps), mu = dot(d, L), jitter = hash01(px.x * 1973 + px.y * 9277);
    float ph[3] = {mix(phaseHG(mu, 0.82), phaseHG(mu, -0.15), 0.35), mix(phaseHG(mu, 0.45), phaseHG(mu, -0.1), 0.35), 1 / (4 * PI)};
    // Close to the sun real clouds blind. On a display that would be a white patch without any shape, so the peak is lower here.
    ph[0] /= 1 + ph[0] * 6 * (1 - closed); ph[1] /= 1 + ph[1] * 3 * (1 - closed);
    int empty = 0;
    for (int i = 0; i < steps && through > 0.01; i++) {
      float t = near + (float(i) + jitter) * dt;
      float3 p = d * t;
      p.y = p.y + dot(p.xz, p.xz) / (2 * EARTH_KM);
      p.xz -= moved;
      float s = cloudShape(x, noise, p, cover * gap, true);
      if (s <= 0) { empty++; continue; }
      // Depth of cloud towards the light, with ever longer steps.
      float toward = 0, ds = 0.06, at = 0;
      for (int k = 0; k < 6; k++) { at += ds; toward += cloudShape(x, noise, p + L * at, cover, k < 2) * ds; ds *= 1.75; }
      float h = saturate((p.y - x.cloud.y) / x.cloud.z), e = s * x.cloud.w, tau = toward * x.cloud.w * mix(2.2, 1.0, closed);
      // Thin folds in the sun are darker than what lies behind them. That draws the billows, except against the sun, where rims shine.
      float powder = 1 - 0.55 * exp(-tau * 1.2) * saturate(0.6 - 0.6 * mu) * (1 - closed);
      float3 share = mix(float3(2.0, 0.70, 0.26), float3(1, 0.55, 0.35), closed);
      float3 direct = x.cloudLight.rgb * PI * (exp(-tau) * ph[0] * share.x * powder + exp(-tau * 0.36) * ph[1] * share.y + exp(-tau * 0.11) * ph[2] * share.z);
      // Light that has wandered through the cloud, and the sky around it. Both fade under what lies overhead: that gives grey bases.
      float over = cloudShape(x, noise, p + float3(0, 0.12, 0), cover, false) * 0.62 + cloudShape(x, noise, p + float3(0, 0.40, 0), cover, false) * 0.88;
      float above = mix(over, (1 - h) * x.cloud.z * 0.5 * cover, closed) * x.cloud.w, open = 1 / (1 + 0.16 * above);
      // What comes in on the sunny side gets weaker on its way to the other. Without this a cloud is one flat patch of light.
      float inside = mix(0.22 + 0.78 * exp(-tau * 0.10), 1.0, closed);
      float3 spread = x.cloudLight.rgb * max(L.y, 0.06) * 0.62 * open * inside + x.cloudSky.rgb * mix((0.3 + 0.7 * open) * (0.6 + 0.4 * h), 0.45 + 0.55 * h, closed) + x.ground.rgb * 0.18 * (1 - h);
      float3 S = (direct + spread * mix(0.60, 0.75, closed)) * (1 - exp(-e * dt));
      light += through * S;
      first += t * through * (1 - exp(-e * dt)); weight += through * (1 - exp(-e * dt));
      through *= exp(-e * dt);
    }
  }
  // Ice clouds high above.
  if (x.cloudSky.w > 0 && d.y > 0.01) {
    float t = heightDistance(d, 8);
    float2 q = (d * t).xz - moved * 1.7;
    q = float2(q.x * 0.8 + q.y * 0.6, q.y * 0.8 - q.x * 0.6);
    float warp = noise3(noise, float3(q * 0.011, 0.2), 1).a - 0.5;
    float2 r = q * float2(0.012, 0.085) + warp * float2(0.10, 0.42);
    float streak = noise3(noise, float3(r, 0.71)).a * 0.5 + noise3(noise, float3(r * float2(2.3, 2.9), 0.13)).a * 0.3 + noise3(noise, float3(r * float2(6.1, 7.7), 0.41)).a * 0.2;
    float patchy = noise3(noise, float3(q * 0.009 + 0.4, 0.9), 1).a;
    float a = smoothstep(0.42, 0.85, streak) * smoothstep(0.4, 0.68, patchy) * x.cloudSky.w * mix(0.2, 1.0, gap);
    float mu = dot(d, L);
    float3 c = x.cloudLight.rgb * PI * (phaseHG(mu, 0.7) * 0.8 + 0.09) + x.cloudSky.rgb * 0.8;
    float fade = exp(-t * 0.016);
    light += through * c * a * fade * 0.5; through *= 1 - a * 0.5 * fade;
    if (weight <= 0) { first = t; weight = 1; }
  }
  // Clouds near the horizon sink into the haze.
  if (weight > 0) {
    float t = first / weight;
    float3 clear = exp(-float3(0.018, 0.026, 0.042) * t);
    light = light * clear + airColor(x, scattered, forward, d) * (1 - through) * (1 - clear);
  }
  float low = smoothstep(0.0, 0.03, d.y);
  out.write(half4(half3(min(light, 6000.0) * low), half(mix(1.0, through, low))), px);
}

/// Two finished maps, each moved to where the wind has carried its clouds by now.
static inline float4 cloudsAt(constant Effects& x, texture2d<half> a, texture2d<half> b, float3 d) {
  if (x.cloudMix.y <= 0 || d.y <= 0) return float4(0, 0, 0, 1);
  float3 p = d * heightDistance(d, x.cloud.y + x.cloud.z * 0.3);
  float3 q0 = p - float3(x.cloudDrift.x, 0, x.cloudDrift.y), q1 = p - float3(x.cloudDrift.z, 0, x.cloudDrift.w);
  return mix(float4(a.sample(tableSampler, domeUV(q0))), float4(b.sample(tableSampler, domeUV(q1))), x.cloudMix.x);
}

// MARK: Night

static inline float3 starColor(float t) { return mix(float3(0.65, 0.78, 1.0), float3(1.0, 0.82, 0.6), t); }

/// Stars on a grid over the six faces of a cube that turns with the sky.
static inline float3 stars(constant Effects& x, float3 d, float pixel) {
  float3 e = float3(dot(x.star[0].xyz, d), dot(x.star[1].xyz, d), dot(x.star[2].xyz, d)), a = abs(e), sum = 0;
  uint face = a.x > a.y && a.x > a.z ? 0 : a.y > a.z ? 1 : 2;
  float m = face == 0 ? e.x : face == 1 ? e.y : e.z;
  float2 q = (face == 0 ? e.yz : face == 1 ? e.zx : e.xy) / abs(m);
  face = face * 2 + (m < 0);
  for (uint layer = 0; layer < 2; layer++) {
    float n = layer == 0 ? 22 : 64;
    float2 c = (q * 0.5 + 0.5) * n, i = floor(c);
    for (int y = -1; y <= 1; y++) for (int z = -1; z <= 1; z++) {
      float2 k = i + float2(z, y);
      if (any(k < 0) || any(k >= n)) continue;
      uint h = hash3(uint3(uint2(k), face * 2 + layer));
      if (layer == 1 && (h & 7) > 4) continue;
      float2 s = (k + float2(float(h & 1023), float((h >> 10) & 1023)) / 1023) / n * 2 - 1;
      float rnd = float((h >> 20) & 1023) / 1023, power = layer == 0 ? pow(rnd, 7.0) * 1.0 + 0.05 : pow(rnd, 5.0) * 0.07;
      float r = length(q - s) / (pixel * (1 + dot(q, q)) * 0.75);
      sum += starColor(fract(rnd * 37.7)) * power * exp(-r * r);
    }
  }
  return sum;
}

static inline float3 moonDisc(constant Effects& x, float3 d) {
  float cosine = dot(d, x.moon.xyz);
  const float radius = 0.0062;    // a little larger than life
  if (x.moon.w <= 0 || cosine < cos(radius * 1.3)) return 0;
  float3 t, b; basis(x.moon.xyz, t, b);
  float2 p = float2(dot(d, t), dot(d, b)) / radius;
  float r2 = dot(p, p), edge = smoothstep(1.06, 0.94, sqrt(r2));
  float3 n = normalize(t * p.x + b * p.y - x.moon.xyz * sqrt(max(0.0, 1 - r2)));
  float light = saturate(dot(n, x.sun.xyz) * 3 + 0.1);
  float seas = valueNoise(p * 1.7 + 11) * 0.65 + valueNoise(p * 4.3 + 3) * 0.35;
  return float3(1.0, 0.97, 0.9) * edge * (light * mix(1.0, 0.55, smoothstep(0.45, 0.62, seas)) + 0.012) * x.moon.w;
}

// MARK: Outputs

/// The whole sky at low resolution for rays and reflections. Octahedral, y up in the centre.
kernel void drawSkyMap(constant Effects& x [[buffer(2)]], texture2d<half> scattered [[texture(0)]], texture2d<half> forward [[texture(1)]], texture2d<half> cloudsA [[texture(2)]],
                       texture2d<half> cloudsB [[texture(3)]], texture2d<half, access::write> out [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  float2 size = float2(out.get_width(), out.get_height());
  float3 d = octDecode((float2(id) + 0.5) / size * 2 - 1).xzy, up = normalize(float3(d.x, max(d.y, 0.003), d.z)), t, b;
  basis(up, t, b);
  float4 c = 0;
  for (int i = 0; i < 4; i++) c += cloudsAt(x, cloudsA, cloudsB, normalize(up + (t * (float(i & 1) - 0.5) + b * (float(i >> 1) - 0.5)) * 0.012)) * 0.25;
  float3 sky = airColor(x, scattered, forward, up) * c.a + c.rgb;
  out.write(half4(half3(mix(x.ground.rgb, sky, smoothstep(-0.05, 0.015, d.y))), 1), id);
}

/// Whoever looks around in the shade has eyes, or a camera, set to the shade, and then the sky above is a white sheet. A photographer puts a
/// graduated filter in front of the sky, and so do we. It only changes the picture: light and reflections keep the real brightness.
static inline float skyFilter(constant Effects& x, float exposure) {
  float seen = (luminance(x.cloudSky.rgb) + luminance(x.cloudLight.rgb) * 0.25 * saturate(x.cloud.x * 2)) * exposure;
  return seen > 0.8 ? pow(0.8 / seen, 0.85) : 1;
}

/// Everything behind the scene.
kernel void drawBackground(constant FrameUniforms& f [[buffer(0)]], constant Effects& x [[buffer(2)]], depth2d<float, access::read> depth [[texture(0)]],
                           texture2d<half, access::write> lit [[texture(1)]], texture2d<half> scattered [[texture(2)]], texture2d<half> forward [[texture(3)]],
                           texture2d<half> cloudsA [[texture(4)]], texture2d<half> cloudsB [[texture(5)]], texture2d<half> transmittance [[texture(6)]],
                           texture2d<float, access::read> exposure [[texture(7)]], uint2 id [[thread_position_in_grid]]) {
  if (depth.read(id) > 0) return;
  float3 d = normalize(viewRay(f, pixelNDC(f, float2(id) + 0.5)));
  float3 up = normalize(float3(d.x, max(d.y, 0.0005), d.z));
  float4 c = cloudsAt(x, cloudsA, cloudsB, up);
  float3 sky = airColor(x, scattered, forward, up);
  if (d.y > -0.01) {
    float clear = c.a * c.a;
    if (x.moonLight.w > 0 && clear > 0.02) sky += stars(x, d, 2 * length(f.rayY.xyz) * f.invRenderSize.y) * x.moonLight.w * smoothstep(0.0, 0.3, d.y) * clear;
    float3 seen = sunlightAt(transmittance, VIEW_KM, d.y);
    sky += moonDisc(x, d) * seen * clear;
    // The disc is a little larger and softer than the real one, and darker towards its edge.
    float mu = dot(d, x.sun.xyz);
    if (x.sun.w > 0 && mu > 0.9999) {
      float r = acos(min(mu, 1.0)) / 0.0052;
      sky += x.sunLight.rgb * seen * x.sun.w * smoothstep(1.12, 0.88, r) * (0.55 + 0.45 * sqrt(saturate(1 - r * r))) * clear;
    }
  }
  sky = (sky * c.a + c.rgb) * skyFilter(x, exposure.read(uint2(0)).x);
  // The earth is round: seen from the airship the ground ends a little below eye level, where haze already covers it.
  float edge = -sqrt(max(f.camera.y, 0.0) * 2 / (EARTH_KM * 1000));
  float3 ground = x.ground.rgb, L = f.sunDirection.xyz;
  if (d.y < edge && L.y > 0) {
    // The land of the map (roughness 0.95) shines towards a low sun. So does the plain beyond it, or one would see where the land ends.
    float3 H = normalize(L - d);
    ground += f.sunColor.rgb * PI * L.y * ggxD(H.y, 0.9) * ggxV(max(-d.y, 0.02), L.y, 0.9) * fresnel(float3(0.04), dot(L, H));
  }
  lit.write(half4(half3(min(mix(ground, sky, smoothstep(edge - 0.0035, edge + 0.0005, d.y)), 30000.0)), 1), id);
}

/// Irradiance / pi of the sky map as harmonics, for haze, storm and particles on the GPU. Same basis as skyIrradiance.
kernel void measureSky(texture2d<half> sky [[texture(0)]], device float4* out [[buffer(3)]], uint id [[thread_position_in_grid]]) {
  float4 h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  const int n = 256;
  for (int i = 0; i < n; i++) {
    float y = 1 - 2 * (float(i) + 0.5) / float(n), r = sqrt(max(0.0, 1 - y * y)), a = float(i) * 2.3999632;
    float3 d = float3(cos(a) * r, y, sin(a) * r);
    float4 l = float4(float3(sky.sample(tableSampler, octEncode(d.xzy) * 0.5 + 0.5, level(4)).rgb) * (4 * PI / float(n)), 0);
    float first = 2.0 / 3 * 0.488603 * 0.488603, second = 0.25 * 1.092548 * 1.092548;
    h[0] += l * (0.282095 * 0.282095);
    h[1] += l * (first * d.y); h[2] += l * (first * d.z); h[3] += l * (first * d.x);
    h[4] += l * (second * d.x * d.y); h[5] += l * (second * d.y * d.z);
    h[6] += l * (0.25 * 0.315392 * 0.315392 * (3 * d.z * d.z - 1));
    h[7] += l * (second * d.x * d.z);
    h[8] += l * (0.25 * 0.546274 * 0.546274 * (d.x * d.x - d.y * d.y));
  }
  for (int i = 0; i < 9; i++) out[i] = h[i];
}
