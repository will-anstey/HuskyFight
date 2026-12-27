// Default bloom, tone map and final image. The effects module can replace all of this.

// MARK: Bloom

struct PostConstants {
  float peak;            // brightest value of the display relative to its white
  float bloom, vignette, damage, frost, blur, fade, dither;
  float4 gamutX, gamutY, gamutZ;   // rows of the matrix from linear sRGB to the display's primaries
};

/// First step: quarter size, exposed, with single bright pixels held back.
kernel void bloomPrefilter(texture2d<half, access::sample> source [[texture(0)]], texture2d<float, access::read> exposure [[texture(1)]],
                           texture2d<half, access::write> out [[texture(2)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler smp(coord::pixel, filter::linear, address::clamp_to_edge);
  half e = half(exposure.read(uint2(0)).x);
  half3 sum = 0; half weight = 0;
  for (int i = 0; i < 4; i++) {
    half3 c = source.sample(smp, float2(id * 4) + float2(i & 1, i >> 1) * 2 + 1).rgb * e;
    half w = 1 / (1 + luminance(c));
    sum += c * w; weight += w;
  }
  out.write(half4(min(sum / weight, 200.0h), 1), id);
}

kernel void bloomDown(texture2d<half, access::sample> source [[texture(0)]], texture2d<half, access::write> out [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  float2 t = 1 / float2(source.get_width(), source.get_height()), uv = (float2(id) + 0.5) / float2(out.get_width(), out.get_height());
  half3 c = source.sample(smp, uv).rgb * 0.5h;
  for (int i = 0; i < 4; i++) c += source.sample(smp, uv + (float2(i & 1, i >> 1) * 2 - 1) * t).rgb * 0.125h;
  out.write(half4(c, 1), id);
}

/// Adds a blurred smaller level to a larger one.
kernel void bloomUp(texture2d<half, access::sample> smaller [[texture(0)]], texture2d<half, access::read_write> larger [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  float2 t = 1 / float2(smaller.get_width(), smaller.get_height()), uv = (float2(id) + 0.5) / float2(larger.get_width(), larger.get_height());
  half3 c = smaller.sample(smp, uv).rgb * 0.25h;
  for (int i = 0; i < 4; i++) {
    c += smaller.sample(smp, uv + (float2(i & 1, i >> 1) * 2 - 1) * t).rgb * 0.0625h;
    c += smaller.sample(smp, uv + (i < 2 ? float2(i * 2 - 1, 0) : float2(0, i * 2 - 5)) * t).rgb * 0.125h;
  }
  larger.write(half4(mix(larger.read(id).rgb, c, 0.62h), 1), id);
}

// MARK: Final image

struct FullScreen { float4 position [[position]]; float2 uv; };
vertex FullScreen fullScreenVertex(uint id [[vertex_id]]) {
  float2 p = float2((id << 1) & 2, id & 2);
  return FullScreen{float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1), p};
}

/// Linear up to a shoulder, then rolls off towards the peak of the display while bright colours fade to white. After Khronos PBR Neutral.
static inline float3 toneMap(float3 c, float peak) {
  float x = min(c.r, min(c.g, c.b));
  c -= x < 0.08 ? x - 6.25 * x * x : 0.04;
  float start = 0.72, p = max3(c);
  if (p <= start) return c;
  float d = peak - start, q = peak - d * d / (p + d - start);
  c *= q / p;
  return mix(c, float3(q), 1 - 1 / (0.12 * (p - q) + 1));
}

fragment float4 compositeFragment(FullScreen in [[stage_in]], constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant PostConstants& c [[buffer(2)]],
                                  texture2d<half> image [[texture(0)]], texture2d<float, access::read> exposure [[texture(1)]], texture2d<half> bloom [[texture(2)]],
                                  texture2d<half> blurred [[texture(3)]]) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  float3 x = float3(image.sample(smp, in.uv).rgb) * exposure.read(uint2(0)).x;
  if (c.blur > 0) x = mix(x, float3(blurred.sample(smp, in.uv).rgb), c.blur);
  x = mix(x, float3(bloom.sample(smp, in.uv).rgb), c.bloom);
  float2 q = in.uv * 2 - 1;
  float edge = dot(q, q);
  x *= 1 - c.vignette * smoothstep(0.4, 2.2, edge);
  if (c.frost > 0) x = mix(x, float3(0.72, 0.86, 1.0) * 0.75, c.frost * smoothstep(0.7, 2.0, edge + valueNoise(in.uv * float2(38, 24)) * 0.5));
  if (c.damage > 0) x = mix(x, float3(0.55, 0.02, 0.02), c.damage * 0.75 * smoothstep(0.55, 2.0, edge));
  x = toneMap(max(x, 0.0), c.peak) * (1 - c.fade);
  x = float3(dot(c.gamutX.xyz, x), dot(c.gamutY.xyz, x), dot(c.gamutZ.xyz, x));
  float n = float(s.blueNoise.read(uint2(in.position.xy) & 63).x) - 0.5;
  // Dither in the display's own encoding, where the steps are.
  float3 g = sqrt(max(x, 0.0)) + n * c.dither;
  return float4(g * abs(g), 1);
}
