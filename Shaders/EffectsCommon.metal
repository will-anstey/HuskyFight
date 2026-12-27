// Shared by all effects. Needs Common.metal. The struct is mirrored by EffectsUniforms in Sources/HFRender/Effects/EffectsShared.swift.

struct Effects {
  float4 sun;            // direction of the sun, also when it is below the horizon. w: brightness of its disc
  float4 sunLight;       // irradiance / pi above the atmosphere, with the gain that keeps twilight visible. w: haze, 1 is clean air
  float4 moon;           // direction, w: brightness of its disc
  float4 moonLight;      // irradiance / pi above the atmosphere, w: brightness of the stars
  float4 night;          // radiance of the sky without sun and moon
  float4 city;           // radiance of the city's glow at the horizon, w: how fast it falls off with height
  float4 ground;         // radiance of the ground beyond the map
  float4 cloud;          // cover, base and thickness in km, extinction per km
  float4 cloudLight;     // irradiance / pi that reaches the clouds, w: how much of a gap the sun gets
  float4 cloudSky;       // radiance of the sky as clouds see it, w: cirrus
  float4 cloudDrift;     // km that the two cloud maps have moved since they were drawn
  float4 cloudMix;       // share of the second map, time of the map being drawn, first texel of the tile being drawn
  float4 star[3];        // rows of the rotation from the world to the fixed stars
  float4 mapX, mapY, mapZ;  // axes of the sun map, w: offset. See sunReaches
  float4 mapScale;       // 1 / size along the axes, w: bias
  float4 air;            // density of the haze outdoors at y = 0, 1 / its scale height, density of dust indoors, density of low mist
  float4 airLight;       // rgb factor on scattered sunlight, w: how strongly it is directed forward
  float4 grid;           // first and last depth of the air grid, slices / log(last / first), slices
  float4 gridSize;       // cells across and down, 1 / those
  float4 storm;          // centre xz, radius, height of the wall
  float4 stormShape;     // turn in radians, extinction, share that the air grid draws, share that the distant wall draws
  float4 stormLight;     // light scattered inside, w: how much sun comes through
  float4 weather;        // snowfall, rain, blowing snow, metres that the snow in the storm has risen
};

// MARK: Noise

/// Tiling noise, 128^3: r billowy fbm, g and b cells in two sizes (1 in their middle), a soft fbm.
static inline float4 noise3(texture3d<half> t, float3 p, float lod = 0) {
  constexpr sampler smp(filter::linear, mip_filter::linear, address::repeat);
  return float4(t.sample(smp, p, level(lod)));
}
static inline float remap(float x, float a, float b) { return saturate((x - a) / (b - a)); }
static inline float hash01(uint v) { return float(pcg(v) >> 8) * 0x1p-24; }

// MARK: Light

/// Henyey-Greenstein, integrates to 1 over the sphere.
static inline float phaseHG(float mu, float g) { float d = 1 + g * g - 2 * g * mu; return (1 - g * g) / (4 * PI * d * sqrt(d)); }

static inline float sunReaches(constant Effects& x, texture2d<float> map, float3 p) { return sunReaches(SunAxes{x.mapX, x.mapY, x.mapZ, x.mapScale}, map, p); }

// MARK: Sky

static inline float2 skyUV(float3 d) {
  float e = asin(clamp(d.y, 0.0, 1.0));
  return float2(atan2(d.x, -d.z) / (2 * PI) + 0.5, sqrt(e / (PI / 2)));
}

/// Sky without clouds and discs.
static inline float3 airColor(constant Effects& x, texture2d<half> scattered, texture2d<half> forward, float3 d) {
  constexpr sampler smp(filter::linear, s_address::repeat, t_address::clamp_to_edge);
  float2 uv = skyUV(d), size = float2(scattered.get_width(), scattered.get_height());
  uv.y = (uv.y * (size.y - 1) + 0.5) / size.y;
  float mu = dot(d, x.sun.xyz);
  float3 c = float3(scattered.sample(smp, uv).rgb) + float3(forward.sample(smp, uv).rgb) * mix(phaseHG(mu, 0.78), phaseHG(mu, 0.93), 0.12);
  float low = exp(-max(d.y, 0.0) * x.city.w);
  // Downtown lies to the north-east.
  return c + x.night.rgb * (1 + 0.7 * low) + x.city.rgb * low * (0.75 + 0.35 * dot(d.xz, float2(0.7, -0.7)));
}

// MARK: Air grid

// Slice k of the grid ends at the view depth sliceDepth(k), and holds everything between there and the camera.
static inline float sliceDepth(constant Effects& x, float k) { return x.grid.x * exp(k / x.grid.z); }
static inline float depthSlice(constant Effects& x, float z) { return log(max(z, 1e-3) / x.grid.x) * x.grid.z; }

/// Light that the air adds in front of a point (rgb), and the share of the light behind it that comes through (a).
static inline float4 airBefore(constant Effects& x, texture3d<half> air, float2 uv, float z) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  return float4(air.sample(smp, float3(uv, (depthSlice(x, min(z, x.grid.y)) + 0.5) / x.grid.w), level(0)));
}

/// Average radiance of the sky, from the harmonics that measureSky writes.
static inline float3 skyAverage(device const float4* ambient) { return max(ambient[0].rgb, 0.0); }

// MARK: Storm

/// Where the storm begins at a height, as an offset from its radius in metres. Straight at eye level, leaning back above.
static inline float stormEdge(float height) { return mix(1.0, 20.0, smoothstep(3.0, 70.0, height)); }

static inline float2 stormTurn(constant Effects& x, float2 p, float speed) {
  float a = x.stormShape.x * speed, s = sin(a), c = cos(a);
  p -= x.storm.xy;
  return float2(p.x * c + p.y * s, p.y * c - p.x * s);
}

/// Veils of thicker and thinner snow that the wind draws out along the wall, 0 to 1. They give it structure from close by.
static inline float stormVeil(constant Effects& x, texture3d<half> noise, float3 p) {
  float2 q = stormTurn(x, p.xz, 2.2);
  // A whole number of tiles around the circle leaves no seam.
  float around = atan2(q.y, q.x) / (2 * PI) * 22, r = length(q);
  float a = noise3(noise, float3(around, p.y / 34 - x.weather.w * 0.05 + r * 0.006, r / 46)).a, b = noise3(noise, float3(around * 3, p.y / 13 - x.weather.w * 0.09, r / 17 + 0.3)).a;
  return saturate((a * 0.65 + b * 0.35 - 0.28) * 2.2);
}

/// How dense the storm is at a point, 0 to 1. Everything outside its circle is storm, up to a ragged top.
static inline float stormDensity(constant Effects& x, texture3d<half> noise, float3 p, bool fine) {
  float r = distance(p.xz, x.storm.xy), h = max(p.y, 0.0), inside = r - x.storm.z - stormEdge(h);
  if (inside < -46 || h > x.storm.w * 1.35) return 0;
  float rise = x.weather.w;
  // Far behind the edge and near the ground the shape of the wall no longer matters.
  if (inside > 60 && h < 56) return fine ? mix(0.5 + stormVeil(x, noise, p), 1.0, smoothstep(1.5, 34.0, h) * 0.6) : 1.0;
  float2 a = stormTurn(x, p.xz, 1.0), b = stormTurn(x, p.xz, 1.6);
  float4 big = noise3(noise, float3(a.x, h * 0.8 - rise * 1.5, a.y) * (1.0 / 260), 1);
  float4 mid = noise3(noise, float3(b.x, h * 0.9 - rise * 3.0, b.y) * (1.0 / 92), 1);
  float high = smoothstep(1.5, 34.0, h);
  inside += ((big.r - 0.42) * 74 + (mid.g - 0.5) * 24) * high;
  float top = x.storm.w * (0.62 + 0.75 * big.g) + (mid.r - 0.4) * 40;
  float d = saturate(inside / mix(7.0, 16.0, high)) * saturate((top - h) / 34);
  if (d <= 0) return 0;
  if (fine) {
    float4 f = noise3(noise, float3(b.x, h * 1.2 - rise * 5.0, b.y) * (1.0 / 31));
    d = saturate((d - (1 - f.r) * 0.62 * (1 - d) * high) / (1 - 0.30 * (1 - f.r) * high));
    d *= mix(0.5 + 1.0 * stormVeil(x, noise, p), 1.0, high * 0.6);
  }
  return d;
}
