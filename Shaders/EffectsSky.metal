// Default sky: single scattering in a clear atmosphere, greyed by clouds. The effects module can replace all of this.

struct SkyConstants {
  float4 sun;          // direction, cloud cover
  float4 sunLight;     // irradiance / pi above the atmosphere
  float4 ground;       // radiance of the ground, seen by rays that leave the map
  float4 night;        // radiance of the night sky
  float4 overcast;     // radiance of clouds overhead
};

constant float EARTH = 6371, AIR = 6471;   // km
static inline float3 extinction(float h) {
  return float3(5.802, 13.558, 33.1) * 1e-3 * exp(-h / 8) + 4.4e-3 * 2.0 * exp(-h / 1.2) + float3(0.65, 1.881, 0.085) * 1e-3 * max(0.0, 1 - abs(h - 25) / 15);
}
static inline float toShell(float3 p, float3 d, float r) { float b = dot(p, d), c = dot(p, p) - r * r, q = b * b - c; return q < 0 ? -1 : -b + sqrt(q); }
static inline float3 sunTransmittance(float3 p, float3 sun) {
  float b = dot(p, sun), c = dot(p, p) - EARTH * EARTH;
  if (b < 0 && b * b - c > 0) return 0;
  float step = toShell(p, sun, AIR) / 6;
  float3 t = 0;
  for (int i = 0; i < 6; i++) t += extinction(length(p + sun * (float(i) + 0.5) * step) - EARTH) * step;
  return exp(-t);
}
static inline float3 clearSky(float3 d, float3 sun, float3 light) {
  float3 p = float3(0, EARTH + 0.05, 0);
  d.y = max(d.y, 0.002); d = normalize(d);
  float len = toShell(p, d, AIR), mu = dot(d, sun);
  float rayleigh = 3 / (16 * PI) * (1 + mu * mu), g = 0.78;
  float mie = 3 / (8 * PI) * (1 - g * g) * (1 + mu * mu) / ((2 + g * g) * pow(1 + g * g - 2 * g * mu, 1.5));
  float3 sum = 0, through = 1;
  float last = 0;
  for (int i = 0; i < 16; i++) {
    float t = len * sq((float(i) + 1) / 16), step = t - last; last = t;
    float3 q = p + d * (t - step * 0.5);
    float h = length(q) - EARTH;
    float3 r = float3(5.802, 13.558, 33.1) * 1e-3 * exp(-h / 8);
    float m = 4e-3 * 2.0 * exp(-h / 1.2);
    float3 e = exp(-extinction(h) * step), lit = sunTransmittance(q, sun);
    // The last term stands in for light that is scattered more than once.
    sum += through * (r * (rayleigh * lit + 0.045 * (lit + 0.15)) + m * (mie * lit + 0.03 * lit)) * step;
    through *= e;
  }
  return sum * light * PI;
}

/// Octahedral map with y up in the centre. Rays, reflections and the background read it.
kernel void skyMap(constant SkyConstants& c [[buffer(2)]], texture2d<half, access::write> out [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  float3 d = octDecode((float2(id) + 0.5) / float2(out.get_width(), out.get_height()) * 2 - 1).xzy;
  float3 sky = clearSky(d, c.sun.xyz, c.sunLight.rgb);
  float cloud = c.sun.w;
  sky = mix(sky, c.overcast.rgb * (0.65 + 0.35 * max(d.y, 0.0)), smoothstep(0.0, 1.0, cloud));
  sky += c.night.rgb * (1 + 1.5 * exp(-max(d.y, 0.0) * 6));
  out.write(half4(half3(mix(c.ground.rgb, sky, smoothstep(-0.06, 0.02, d.y))), 1), id);
}

/// Sky and sun behind everything, then distance fog in front.
kernel void skyBackground(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], depth2d<float, access::read> depth [[texture(0)]],
                          texture2d<half, access::read_write> lit [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  if (depth.read(id) > 0) return;
  float3 d = normalize(viewRay(f, pixelNDC(f, float2(id) + 0.5)));
  float3 c = skyRadiance(s, d, 0);
  float cosine = dot(d, f.sunDirection.xyz), edge = f.sunDirection.w;
  c += f.sunColor.rgb * smoothstep(edge, mix(edge, 1.0, 0.15), cosine) * (f.sunColor.w > 0 ? 600.0 : 30.0);
  lit.write(half4(half3(min(c, 30000.0)), 1), id);
}

kernel void applyFog(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], depth2d<float, access::read> depth [[texture(0)]],
                     texture2d<half, access::read_write> lit [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  float d = depth.read(id);
  if (d <= 0 || f.fogDensity <= 0) return;
  float3 p = worldPosition(f, id, d), v = p - f.camera.xyz;
  float t = fogTransmittance(f, f.camera.xyz, p);
  if (t > 0.998) return;
  float3 glow = f.sunColor.rgb * 0.05 * pow(saturate(dot(normalize(v), f.sunDirection.xyz)), 8.0);
  half4 c = lit.read(id);
  lit.write(half4(half3(float3(c.rgb) * t + (f.fogColor.rgb + glow) * (1 - t)), c.a), id);
}
