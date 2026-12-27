// Mirror images: polished floors, metal, wet ground, ice and window panes. Needs RadianceCache and Temporal.

/// What a mirror ray sees. Textures are sampled as finely as the reflection is sharp. `distance` is that of the image, `place` that for a request.
static inline float3 mirrorRadiance(constant FrameUniforms& f, constant Scene& s, device CacheCell* cells, device CacheRequest* asked, uint place, float3 origin, float3 direction,
                                    float3 home, float roughness, float2 u, thread float& distance) {
  float3 c = 0, share = 1, from = origin, side = home;
  distance = 0;
  // Smooth metal is a mirror too: the ray goes on once to what the metal shows. With only the average of all light around it, the edge of a
  // metal plate would shine in the plate beside it although both show a dark floor.
  for (uint bounce = 0; bounce < 2; bounce++) {
    RayHit hit = traceClosest(f, s, from, direction, 500, MASK_SOLID);
    if (!hit.valid()) { distance = 1000; return c + share * skyRadiance(s, direction, roughness * 7); }
    distance += hit.distance;
    HitSurface h = surfaceAt(f, s, hit, from, direction, true, 0.0015 + roughness * roughness * 0.7);
    float t = fogTransmittance(f, from, h.position);
    c += share * f.fogColor.rgb * (1 - t); share *= t;
    c += share * h.emissive;
    bool body = hitsBody(s, hit), smooth = h.roughness < 0.35, metal = h.metallic > 0.5;
    float3 r = reflect(direction, h.normal), F = fresnel(mix(float3(0.04), h.albedo, h.metallic), saturate(-dot(direction, h.normal)));
    if (smooth && metal && !body && bounce == 0) {
      share *= F; from = h.position + h.normal * (0.003 + 0.0006 * distance); side = h.normal; direction = r;
      continue;
    }
    half4 light;
    if (body) light = cachePeek(f, s, cells, from, side, 0.5);
    else {
      cacheAsk(asked, place, f, h.position, h.normal);
      light = roughness < 0.2 ? cacheSmooth(f, s, cells, h.position, h.normal) : cachePeek(f, s, cells, h.position, h.normal, u);
    }
    // The cache only knows roughly where shadows fall, which shows in a sharp mirror. Where it has never seen the sun, or only sun, it is right.
    if (roughness < 0.2 && dot(h.normal, f.sunDirection.xyz) > 0 && light.a > 0.01h && light.a < 0.99h && max3(f.sunColor.rgb) > 0)
      light.a = traceVisible(f, s, h.position + h.normal * (0.01 + 0.001 * hit.distance), f.sunDirection.xyz, 500, MASK_SOLID) ? 1 : 0;
    float3 seen = hitRadiance(f, h, light);
    if (smooth && !metal) {
      float3 around = float3(light.rgb) * 0.5;
      if (r.y > 0 && h.outdoor) {
        // The sky, as far as the light at that place tells that one sees it from there. In a station it is dark.
        float open = saturate(1.3 * luminance(float3(light.rgb)) / max(luminance(skyIrradiance(f, h.normal)), 1e-5));
        around = mix(around, skyRadiance(s, r, 3), open);
      }
      seen += F * around;
    }
    return c + share * seen;
  }
  return c;
}

static inline float reflectionShare(constant FrameUniforms& f, float roughness) { return smoothstep(f.lens.w, f.lens.w * 0.75, roughness); }

/// The pixel nearby that has a mirror ray in this frame. Rays start from the squares of one colour of a chessboard, and for blurred images only
/// in every second row. The filter fills in the rest, and the squares change from frame to frame.
static inline int2 mirrorPixel(constant FrameUniforms& f, int2 p, bool blurred) {
  int turn = int(f.frameIndex & 3);
  if (blurred) p.y = (p.y & ~1) | (turn >> 1);
  p.x = (p.x & ~1) | ((p.y + turn) & 1);
  return p;
}
constant float MIRROR_BLURRED = 0.16;

/// rgb radiance, a distance of the hit or 0 where nothing was traced. One thread for two pixels.
kernel void traceReflections(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], device CacheCell* cells [[buffer(3)]], device CacheRequest* asked [[buffer(4)]],
                             depth2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> normal [[texture(1)]], texture2d<half, access::read> material [[texture(2)]],
                             texture2d<half, access::write> out [[texture(3)]], uint2 pair [[thread_position_in_grid]]) {
  uint2 id = uint2(mirrorPixel(f, int2(pair.x * 2, pair.y), false)), other = uint2(id.x ^ 1, id.y);
  if (float(other.x) < f.renderSize.x) out.write(0, other);
  if (float(id.x) >= f.renderSize.x) return;
  float d = depth.read(id);
  half4 m = d > 0 ? material.read(id) : half4(1);
  float roughness = (uint(float(m.y) * 255 + 0.5) & 7) == SHADE_FOLIAGE ? 1 : float(m.x);
  if (roughness >= f.lens.w || (roughness > MIRROR_BLURRED && mirrorPixel(f, int2(id), true).y != int(id.y))) { out.write(0, id); return; }
  float3 P = calmPosition(f, worldPosition(f, id, d), m), V = normalize(f.camera.xyz - P), n = octDecode(float2(m.zw) * 2 - 1), N = octDecode(normal.read(id).xy);
  float NoV = dot(N, V);
  if (NoV < 0.02) N = normalize(N + V * (0.02 - NoV));
  float a = roughness < 0.07 ? 0 : sq(roughness);
  float3 H = a > 0 ? sampleGGX(N, V, a, blueNoise(s, f, id, 5) * float2(1, 0.92)) : N, R = reflect(-V, H);
  float below = dot(R, n);
  if (below < 0.01) R = normalize(R + n * (0.02 - below));
  float far = distance(P, f.camera.xyz), t = 1000;
  float3 c;
  if (far > 260) c = R.y > -0.02 ? skyRadiance(s, R, roughness * 7) : f.fogColor.rgb * 0.5;
  else c = mirrorRadiance(f, s, cells, asked, cachePlace(f, id, 1, 1), leaveSurface(f, P, n), R, n, roughness, blueNoise(s, f, id, 6), t);
  out.write(half4(half3(min(c, 2000.0)), half(min(t, 1000.0) + 0.001)), id);
}

kernel void filterReflections(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], depth2d<float, access::read> depth [[texture(0)]],
                              texture2d<float, access::read> normal [[texture(1)]], texture2d<half, access::read> material [[texture(2)]],
                              texture2d<half, access::read> raw [[texture(3)]], texture2d<half, access::write> out [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  half4 c = raw.read(id);
  float d = depth.read(id);
  half4 m = d > 0 ? material.read(id) : half4(1);
  float roughness = float(m.x);
  if (roughness >= f.lens.w || (roughness < 0.07 && c.a > 0)) { out.write(roughness < 0.07 ? c : 0, id); return; }
  int2 p = int2(id), size = int2(f.renderSize);
  DepthPlane plane = depthPlane(f, depth, p, size, octDecode(float2(m.zw) * 2 - 1));
  float3 N = octDecode(normal.read(id).xy);
  if (roughness < 0.07) {
    // A sharp image: only the four neighbours, which all have rays.
    float4 sum = 0; float total = 0;
    for (int i = 0; i < 4; i++) {
      int2 o = int2(i == 0 ? 1 : i == 1 ? -1 : 0, i == 2 ? 1 : i == 3 ? -1 : 0), q = p + o;
      if (any(q < 0) || any(q >= size)) continue;
      half4 v = raw.read(uint2(q));
      if (v.a <= 0) continue;
      float w = plane.weight(float2(o), depth.read(uint2(q)), 1) * pow(saturate(dot(N, octDecode(normal.read(uint2(q)).xy))), 64.0) + 1e-5;
      sum += float4(v) * w; total += w;
    }
    out.write(total > 0 ? half4(sum / total) : half4(0), id);
    return;
  }
  bool blurred = roughness > MIRROR_BLURRED;
  // Everything a lobe covers at the distance of the hit, measured in pixels. Near things stay sharp.
  float reach = 0, known = 0;
  for (int i = 0; i < 5; i++) {
    half4 q = raw.read(uint2(clamp(mirrorPixel(f, p + int2(i == 1 ? 2 : i == 2 ? -2 : 0, i == 3 ? 2 : i == 4 ? -2 : 0), blurred), int2(0), size - 1)));
    if (q.a > 0) { reach += float(q.a); known += 1; }
  }
  float t = known > 0 ? reach / known : 1, view = viewDepth(f, d);
  float radius = clamp(sq(roughness) * 1.6 * t / (t + view) * f.lens.y * f.renderSize.y * 0.5, 1.5, 14.0);
  float turn = blueNoise(s, f, id, 7).x * 2 * PI;
  float3 sum = 0; float weight = 0, distances = 0;
  if (c.a > 0) { weight = 1 / (1 + luminance(float3(c.rgb)) * 0.2); sum = float3(c.rgb) * weight; distances = float(c.a) * weight; }
  for (int i = 0; i < 12; i++) {
    float r = sqrt((float(i) + 0.5) / 12) * radius, angle = float(i) * 2.3999632 + turn;
    int2 q = mirrorPixel(f, p + int2(round(float2(cos(angle), sin(angle)) * r)), blurred), o = q - p;
    if (any(q < 0) || any(q >= size) || all(o == 0)) continue;
    half4 v = raw.read(uint2(q));
    if (v.a <= 0) continue;
    float w = plane.weight(float2(o), depth.read(uint2(q)), 1) * pow(saturate(dot(N, octDecode(normal.read(uint2(q)).xy))), 32.0) * exp(-2 * sq(r / radius));
    w /= 1 + luminance(float3(v.rgb)) * 0.2;
    sum += float3(v.rgb) * w; distances += float(v.a) * w; weight += w;
  }
  out.write(weight > 1e-5 ? half4(half3(sum / weight), half(distances / weight)) : half4(0), id);
}

/// What the surroundings of a pixel see on average. Bright samples count less, however bright the scene is. Rays start in every second row and
/// column only, so the places are taken from all of them.
static inline half3 mirrorAround(texture2d<half, access::read> filtered, int2 p, int2 size) {
  half level = 0, count = 0, total = 0; half3 sum = 0;
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
    half4 q = filtered.read(uint2(clamp(p + int2(x * 2 + (y & 1), y * 2 + (x & 1)), int2(0), size - 1)));
    if (q.a > 0) { level += min(luminance(q.rgb), 2000.0h); count += 1; }
  }
  level = max(level / max(count, 1.0h), 1e-4h);
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
    half4 q = filtered.read(uint2(clamp(p + int2(x * 2 + (y & 1), y * 2 + (x & 1)), int2(0), size - 1)));
    if (q.a > 0) { half w = level / (level + luminance(q.rgb)); sum += q.rgb * w; total += w; }
  }
  return total > 0 ? sum / total : 0;
}

/// Follows the mirror image rather than the mirror while the surface is smooth.
kernel void temporalReflections(constant FrameUniforms& f [[buffer(0)]], depth2d<float, access::read> depth [[texture(0)]], texture2d<half, access::read> material [[texture(1)]],
                                texture2d<float, access::read> motion [[texture(2)]], texture2d<half, access::read> filtered [[texture(3)]],
                                texture2d<half, access::sample> previous [[texture(4)]], texture2d<half, access::write> out [[texture(5)]], uint2 id [[thread_position_in_grid]]) {
  half4 c = filtered.read(id);
  if (c.a <= 0) { out.write(0, id); return; }
  half4 m = material.read(id);
  float roughness = float(m.x);
  bool moving = uint(float(m.y) * 255 + 0.5) & SHADE_MOVING;
  half share = half(reflectionShare(f, roughness));
  float2 uv = (float2(id) + 0.5) * f.invRenderSize + motion.read(id).xy;
  if (roughness < 0.25 && !moving) {
    float3 P = worldPosition(f, id, depth.read(id)), image = P + normalize(P - f.camera.xyz) * float(c.a);
    float4 q = f.prevViewProj * float4(image, 1);
    if (q.w > 1e-3) uv = ndcToUV(q.xy / q.w) + (uv - ((float2(id) + 0.5) * f.invRenderSize + motion.read(id).xy));
  }
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  bool known = !(f.flags & FRAME_CUT) && all(uv > 0) && all(uv < 1);
  half4 h = known ? previous.sample(smp, uv * f.prevRenderSize * f.invTextureSize) : 0;
  if (h.a <= 0.01h) {
    // Without a past a blurred image starts from what its surroundings see. Its own few rays would glitter until it has settled.
    out.write(half4(roughness < 0.07 ? c.rgb : mirrorAround(filtered, int2(id), int2(f.renderSize)), share), id);
    return;
  }
  half3 mean = c.rgb, square = c.rgb * c.rgb; half count = 1;
  int2 size = int2(f.renderSize);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) continue;
    half4 q = filtered.read(uint2(clamp(int2(id) + int2(x, y), int2(0), size - 1)));
    if (q.a > 0) { mean += q.rgb; square += q.rgb * q.rgb; count += 1; }
  }
  mean /= count;
  half3 spread = sqrt(max(square / count - mean * mean, 0.0h)) * (roughness < 0.07 ? 1.0h : 1.75h) + mean * 0.02h;
  out.write(half4(mix(clamp(h.rgb, mean - spread, mean + spread), c.rgb, roughness < 0.07 ? 0.25h : 0.1h), share), id);
}

// MARK: Glass

/// Adds what the nearest pane of glass reflects, and tints and blurs what lies behind it.
kernel void resolveGlass(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant SunAxes& axes [[buffer(2)]], device CacheCell* cells [[buffer(3)]],
                         device CacheRequest* asked [[buffer(4)]],
                         depth2d<float, access::read> glassDepth [[texture(0)]], texture2d<half, access::read> tint [[texture(1)]], texture2d<float, access::read> normal [[texture(2)]],
                         texture2d<half, access::read_write> lit [[texture(3)]], texture2d<float, access::write> motion [[texture(4)]], texture2d<float> sunMap [[texture(5)]],
                         uint2 id [[thread_position_in_grid]]) {
  float d = glassDepth.read(id);
  if (d <= 0) return;
  half4 g = tint.read(id);
  float4 q = normal.read(id);
  float3 P = worldPosition(f, id, d), toCamera = f.camera.xyz - P, N = octDecode(q.xy);
  float far = length(toCamera);
  float3 V = toCamera / far;
  float roughness = q.z, NoV = saturate(abs(dot(N, V)));
  // Both faces of a pane reflect.
  float once = 0.04 + 0.96 * pow(1 - NoV, 5.0), F = 2 * once / (1 + once);
  float3 behind = float3(lit.read(id).rgb), R = reflect(-V, N), mirror;
  float t = 1000;
  if ((f.flags & FRAME_RT_REFLECTIONS) && far < 260 && roughness < 0.3) mirror = mirrorRadiance(f, s, cells, asked, cachePlace(f, id, 2, 1), P + N * (0.01 + 0.0006 * far), R, N, roughness, blueNoise(s, f, id, 6), t);
  else mirror = skyRadiance(s, R, roughness * 7) * (R.y > -0.02 ? 1.0 : 0.4);
  // A glint of the sun. The disc is drawn a little larger and dimmer than it is, so that it does not flicker.
  float glint = dot(R, f.sunDirection.xyz);
  if (t > 900 && glint > 0.9985) mirror += f.sunColor.rgb * 60 * smoothstep(0.9985, 0.9998, glint);

  // From far away the rooms behind are not drawn. Show what they look like on average, each one a little different.
  float hollow = smoothstep(42.0, 56.0, far * f.lodScale);
  if (hollow > 0) {
    uint room = hash3(uint3(int3(floor((P - N * 0.4) * float3(0.21, 0.27, 0.21)) + 4096)));
    float bright = float(room & 255) / 255;
    float3 inside = mix(float3(0.05, 0.055, 0.06), float3(0.62, 0.52, 0.38) * (0.4 + bright), step(0.45, bright));
    behind = mix(behind, inside, hollow);
  }
  float cover = float(g.a);
  float3 milk = 0;
  if (cover > 0.02) {
    // Dust on clear glass shows where the sun falls on it. Frosted glass scatters all light, from both sides.
    milk = f.sunColor.rgb * (saturate(abs(dot(N, f.sunDirection.xyz))) * 0.25 * sunReaches(axes, sunMap, P));
    if (roughness >= 0.3) {
      cacheAsk(asked, cachePlace(f, id, 2, 1), f, P, f.frameIndex & 1 ? N : -N);
      milk += (float3(cacheSmooth(f, s, cells, P, N).rgb) + float3(cacheSmooth(f, s, cells, P, -N).rgb)) * 0.5;
    }
  }
  float3 through = mix(behind * float3(g.rgb), milk * float3(g.rgb), cover) * (1 - F);
  lit.write(half4(half3(min(through + mirror * F, 60000.0)), 1), id);
  // The upscaler can only follow one thing in each pixel: the mirror image if that is brighter, else what lies behind, or the pane itself.
  bool image = luminance(mirror) * F > luminance(through);
  if (image || hollow > 0.5 || cover > 0.5) {
    float2 ndc = float2((float(id.x) + 0.5) * f.invRenderSize.x * 2 - 1, 1 - (float(id.y) + 0.5) * f.invRenderSize.y * 2) - f.jitter;
    motion.write(float4(motionVector(f, ndc, image ? P - V * t : P), 0, 0), id);
  }
}
