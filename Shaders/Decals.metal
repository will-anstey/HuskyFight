// Marks that impacts leave on the world: splashes of snow and bursts of frost. They are drawn into the G-buffer before it is lit.

struct Decal {                 // 64 bytes
  packed_float3 position; float radius;
  packed_float3 normal; uint seed;
  packed_float3 color; float amount;     // 1 fresh, 0 melted
  uint kind; uint pad[3];
};
constant uint DECAL_BURST = 1;

struct DecalOut {
  float4 position [[position]];
  uint index [[flat]];
};
struct DecalTargets {
  half4 albedo [[color(0)]];
  float2 normal [[color(1)]];
  half4 material [[color(2)]];
};

vertex DecalOut decalVertex(constant FrameUniforms& f [[buffer(0)]], device const Decal* decals [[buffer(3)]], uint id [[vertex_id]], uint index [[instance_id]]) {
  // A cube as one strip of 14 vertices.
  float3 c = float3((0x287a >> id) & 1, (0x02af >> id) & 1, (0x31e3 >> id) & 1) * 2 - 1;
  device const Decal& d = decals[index];
  float3 n = d.normal, t, b; basis(n, t, b);
  float depth = min(d.radius * 0.6, 0.6) + 0.05;
  DecalOut o;
  o.position = f.viewProj * float4(float3(d.position) + (t * c.x + b * c.y) * d.radius + n * c.z * depth, 1);
  o.position.xy += f.jitter * o.position.w;
  o.index = index;
  return o;
}

fragment DecalTargets decalFragment(DecalOut in [[stage_in]], DecalTargets now, constant FrameUniforms& f [[buffer(0)]], device const Decal* decals [[buffer(3)]],
                                    depth2d<float, access::read> depth [[texture(0)]]) {
  uint2 id = uint2(in.position.xy);
  float z = depth.read(id);
  uint bits = uint(float(now.material.y) * 255 + 0.5);
  // Marks stay where they are, so they must not stick to things that pass through.
  // Nor do they hang in the hole that a window left (HOLE).
  if (z <= 0 || (bits & SHADE_MOVING) || now.albedo.a == HOLE) discard_fragment();
  device const Decal& d = decals[in.index];
  float3 n = d.normal, t, b; basis(n, t, b);
  float3 q = worldPosition(f, id, z) - float3(d.position);
  float2 uv = float2(dot(q, t), dot(q, b)) / d.radius;
  float r = length(uv), above = abs(dot(q, n)) / (min(d.radius * 0.6, 0.6) + 0.05);
  float3 G = octDecode(float2(now.material.zw) * 2 - 1);
  float facing = smoothstep(0.25, 0.7, dot(G, n));
  if (r >= 1 || above >= 1 || facing <= 0) discard_fragment();

  float2 s = float2(d.seed & 1023, (d.seed >> 10) & 1023) * 0.37;
  float angle = atan2(uv.y, uv.x);
  float2 ring = float2(cos(angle), sin(angle));
  float lobes = valueNoise(ring * 2.3 + s), streaks = valueNoise(ring * (d.kind == DECAL_BURST ? 9.0 : 5.0) + s.yx), grain = valueNoise(uv * 7 + s), fine = valueNoise(uv * 23 + s.yx);
  float edge = d.kind == DECAL_BURST ? 0.35 + 0.6 * streaks * (0.6 + 0.4 * lobes) : 0.35 + 0.3 * lobes + 0.3 * streaks;
  float cover = smoothstep(edge, edge * 0.55, r) * (0.75 + 0.5 * grain);
  // Splashes throw a few crumbs beyond their edge.
  cover += smoothstep(0.78, 0.9, fine * 0.6 + grain * 0.5) * smoothstep(1.0, 0.5, r) * 0.8;
  cover *= 1 - sq(above);
  // It melts from the thin parts inwards.
  float melted = 1 - d.amount;
  cover = saturate((cover - melted * 1.2) / max(1 - melted * 0.6, 0.2)) * facing;
  if (cover < 0.01) discard_fragment();

  half k = half(saturate(cover));
  DecalTargets o = now;
  o.albedo = half4(mix(now.albedo.rgb, half3(float3(d.color)), k), mix(now.albedo.a, 1.0h, k * 0.6h));
  o.material.x = mix(now.material.x, d.kind == DECAL_BURST ? 0.45h : 0.75h, k);
  float3 N = octDecode(now.normal);
  float2 slope = float2(valueNoise(uv * 9 + s + 0.15) - valueNoise(uv * 9 + s - 0.15), valueNoise(uv.yx * 9 + s + 0.15) - valueNoise(uv.yx * 9 + s - 0.15));
  o.normal = octEncode(normalize(mix(N, normalize(G + (t * slope.x + b * slope.y) * 0.6), float(k) * 0.8)));
  if (k > 0.5h && !(bits & 0xf0)) o.material.y = half(float((bits & ~7u) | SHADE_SNOW) / 255);
  return o;
}
