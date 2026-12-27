// Small things that are drawn at full resolution over the finished picture: shards, bits, snowflakes. They stay crisp, because the
// upscaler never sees them. Needs LightCommon, EffectsCommon and EffectsTone.

/// How much of a point at a view depth shows in front of the scene. `slack`: metres that it may lie behind the surface, for things on the floor.
static inline float inFront(constant FrameUniforms& f, constant Finish& k, depth2d<float, access::read> depth, float2 pixel, float z, float slack, float soft) {
  float2 uv = pixel * k.size.zw + f.jitter * float2(0.5, -0.5);
  uint2 p = min(uint2(saturate(uv) * f.renderSize), uint2(f.renderSize) - 1);
  return saturate((viewDepth(f, depth.read(p)) + slack - z) / soft + 1);
}

/// Lamps around a point: their light from all sides, and what a mirror at the point shows of them towards the eye.
struct Lamps { float3 around, glint; };
static inline Lamps lampsAround(constant FrameUniforms& f, constant Scene& s, float3 p, float3 mirrored) {
  Lamps r = {float3(0), float3(0)};
  uint2 cell = lightCell(f, s, p);
  uint fixed = min(cell.y, 8u), moving = min(f.dynamicLightCount, 8u);
  for (uint i = 0; i < fixed + moving; i++) {
    LightGPU l = lightAt(f, s, i < fixed ? uint(s.lightIndices[cell.x + i]) : f.lightGridSize.w + i - fixed);
    float3 d = float3(l.position) - p;
    float d2 = max(dot(d, d), 0.02), len = sqrt(d2);
    if (len >= l.range) continue;
    float3 dir = d / len;
    float shape = l.kind == LIGHT_PANEL ? saturate(-dot(float3(l.direction), dir)) : l.kind == LIGHT_SPOT ? smoothstep(float(l.size.x), float(l.size.y), -dot(float3(l.direction), dir)) : 1.0;
    float3 e = float3(l.color) * (shape * rangeWindow(len, l.range) / d2);
    float c = saturate(dot(mirrored, dir)), c4 = c * c * c * c, c16 = c4 * c4 * c4 * c4, c64 = c16 * c16 * c16 * c16;
    r.around += e * 0.35;
    r.glint += e * (c16 * 1.2 + c64 * c64 * 26);
  }
  return r;
}
