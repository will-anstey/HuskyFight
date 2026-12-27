// Falling snow and the snow that the storm drives along, drawn over the finished picture.
// Needs LightCommon, EffectsCommon, EffectsTone and EffectsFine. The struct is mirrored in Sources/HFRender/Effects/SnowPass.swift.
//
// Nothing is stored for a flake. Its number gives its place in a box that repeats in all directions, and the box follows the camera.

struct SnowLayer {
  float4 box;        // middle, w: length of a side in m
  float4 shift[4];   // how far flakes have moved, for four speeds of falling
  float4 speed;      // relative to the camera in m/s, w: how far flakes swing in m
  float4 look;       // radius of a flake in m, opacity, 1 for snow of the storm, seconds that the shutter is open
  uint4 info;        // seed
};

struct SnowVertex { float4 position [[position]]; half2 at; };                   // in pixels from the middle
struct SnowLook { half4 color [[flat]]; half2 size [[flat]]; };                  // half the length of the streak, radius
struct SnowFragment { SnowVertex v; SnowLook look; };
using SnowMesh = metal::mesh<SnowVertex, SnowLook, 256, 128, topology::triangle>;

[[mesh]]
void snowMesh(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Finish& k [[buffer(2)]], constant Effects& x [[buffer(3)]],
              constant SnowLayer& layer [[buffer(4)]], depth2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> exposure [[texture(1)]],
              texture2d<float> map [[texture(2)]], texture3d<half> air [[texture(3)]], texture3d<half> noise [[texture(4)]], SnowMesh out,
              uint group [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  if (lid == 0) out.set_primitive_count(128);
  if (lid >= 64) return;
  uint v0 = lid * 4, t0 = lid * 6;
  out.set_index(t0, v0); out.set_index(t0 + 1, v0 + 1); out.set_index(t0 + 2, v0 + 2); out.set_index(t0 + 3, v0 + 2); out.set_index(t0 + 4, v0 + 1); out.set_index(t0 + 5, v0 + 3);

  uint h = hash2(uint2(group * 64 + lid, layer.info.x)), g = pcg(h), j = pcg(g);
  float3 r = float3(h & 1023, (h >> 10) & 1023, (h >> 20) & 1023) / 1024 + float3(j & 1023, (j >> 10) & 1023, (j >> 20) & 1023) / 1048576;
  float side = layer.box.w, r0 = float(g & 1023) / 1023, r1 = float((g >> 10) & 1023) / 1023, r2 = float((g >> 20) & 1023) / 1023;
  float3 low = layer.box.xyz - side * 0.5, p = low + fract((r * side + layer.shift[g >> 30].xyz - low) / side) * side;
  // Flakes swing while they fall.
  float beat = f.wind.z * mix(0.8, 2.2, r0);
  p.xz += float2(sin(beat + 6.28 * r1), cos(beat * 0.83 + 6.28 * r2)) * layer.speed.w;

  float alpha = layer.look.y;
  float3 rim = 1 - abs(p - layer.box.xyz) / (side * 0.5);
  alpha *= saturate(min(rim.x, min(rim.y, rim.z)) * 5);
  float4 clip = f.viewProj * float4(p, 1);
  float z = clip.w;
  alpha *= saturate((z - 0.5) * 1.2);
  if (alpha > 0 && any(abs(clip.xy) > z * 1.05)) alpha = 0;
  float2 uv = float2(0);
  if (alpha > 0) {
    uv = ndcToUV(clip.xy / z);
    uint2 pixel = min(uint2(saturate(uv + f.jitter * float2(0.5, -0.5)) * f.renderSize), uint2(f.renderSize) - 1);
    if (viewDepth(f, depth.read(pixel)) < z) alpha = 0;
  }
  float inside = 0;
  if (alpha > 0) {
    alpha *= openToSky(f, s, p);
    // The storm has its own snow, and calm flakes do not fall in it.
    if (x.stormShape.y > 0 || layer.look.z > 0) inside = stormDensity(x, noise, p, false);
    alpha *= layer.look.z > 0 ? smoothstep(r2 * 0.8, r2 * 0.8 + 0.2, inside) : 1 - inside;
  }
  if (alpha <= 0.004) {
    for (uint i = 0; i < 4; i++) out.set_vertex(v0 + i, SnowVertex{float4(NAN), half2(0)});
    out.set_primitive(lid * 2, SnowLook{}); out.set_primitive(lid * 2 + 1, SnowLook{});
    return;
  }

  // Size in pixels. What would be smaller than a pixel gets fainter instead.
  float metres = 2 * length(f.rayY.xyz) * k.size.w * z, radius = layer.look.x * mix(0.65, 1.45, r1 * r1) / metres;
  const float least = 0.85;
  if (radius < least) { alpha *= radius * radius / (least * least); radius = least; }
  if (radius > 9) { alpha *= max(9 / radius, 0.35); radius = min(radius, 16.0); }
  float4 before = f.viewProj * float4(p - layer.speed.xyz * layer.look.w, 1);
  float2 way = before.w > 0.1 ? (clip.xy / z - before.xy / before.w) * float2(0.5, -0.5) * k.size.xy : float2(0);
  float streak = length(way);
  float2 along = streak > 0.01 ? way / streak : float2(1, 0), across = float2(-along.y, along.x);
  streak = min(streak, 60.0);
  alpha *= pow(2 * radius / (2 * radius + streak), 0.55);

  // Light: the sky from all sides, the sun mostly from behind, and lamps nearby.
  float3 v = normalize(p - f.camera.xyz), L = f.sunDirection.xyz;
  float mu = saturate(dot(v, L)), lit = sunReaches(x, map, p) * (1 - inside);
  float3 light = max(f.skyAmbient[0].rgb, 0.0) * 0.85 + f.sunColor.rgb * lit * (0.24 + 0.9 * mu * mu * mu * mu);
  light = mix(light, x.stormLight.rgb * 2.4, inside * 0.8);
  if (z < 45) light += lampsAround(f, s, p, v).around * 1.6;
  float4 fog = airBefore(x, air, uv, z);
  float gain = exposure.read(uint2(0)).x * k.tone.z;
  SnowLook look;
  look.color = half4(half3(finishOutput(k, finishColor(k, (light * fog.w + fog.rgb) * gain), 0) * (1 - k.screen.w)) * half(alpha), half(alpha));
  look.size = half2(half(streak * 0.5), half(radius));
  out.set_primitive(lid * 2, look); out.set_primitive(lid * 2 + 1, look);
  float2 middle = (uv * k.size.xy) - way / max(length(way), 1e-3) * streak * 0.5;
  for (uint i = 0; i < 4; i++) {
    float2 c = float2(i & 1 ? 1 : -1, i & 2 ? 1 : -1) * float2(streak * 0.5 + radius + 0.75, radius + 0.75);
    float2 at = (middle + along * c.x + across * c.y) * k.size.zw;
    out.set_vertex(v0 + i, SnowVertex{float4((at.x * 2 - 1) * z, (1 - at.y * 2) * z, clip.z, z), half2(c)});
  }
}

fragment half4 snowFragment(SnowFragment in [[stage_in]]) {
  float2 at = float2(in.v.at);
  float radius = float(in.look.size.y), d = length(float2(max(abs(at.x) - float(in.look.size.x), 0.0), at.y));
  // Small flakes are crisp, those close to the eye are out of focus.
  float crisp = saturate(radius + 0.5 - d), soft = smoothstep(radius + 0.5, 0.0, d);
  return in.look.color * half(mix(crisp, soft, mix(0.35, 1.0, smoothstep(2.0, 7.0, radius))));
}
