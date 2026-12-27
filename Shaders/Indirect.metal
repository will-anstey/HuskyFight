// Light on visible surfaces that does not come straight from the sun: one bounce ray and one lamp ray for every second pixel in each
// direction, then a filter over time and space. Colour and direction are filtered together. Needs RadianceCache and Temporal.
//
// diffuse:   rgb irradiance / pi, a number of frames behind it / 64
// direction: xyz direction that the light comes from, weighted with its luminance, a variance of single samples
// guide:     xy octahedral normal, z device depth, w 1 for things that move on their own, 2 for leaves

constant float HISTORY = 64;
/// Texels around the four of a footprint, see `reproject`.
constant int2 AROUND[8] = { int2(-1, -1), int2(2, -1), int2(-1, 2), int2(2, 2), int2(-2, 0), int2(3, 1), int2(1, -2), int2(0, 3) };

kernel void traceIndirect(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], device CacheCell* cells [[buffer(3)]], device CacheRequest* asked [[buffer(4)]],
                          depth2d<float, access::read> depth [[texture(0)]], texture2d<half, access::read> material [[texture(1)]],
                          texture2d<half, access::write> diffuse [[texture(2)]], texture2d<half, access::write> direction [[texture(3)]],
                          texture2d<half, access::write> guide [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  uint2 p = min(id * 2, uint2(f.renderSize) - 1);
  float d = depth.read(p);
  if (d <= 0) { diffuse.write(0, id); direction.write(0, id); guide.write(0, id); return; }
  half4 m = material.read(p);
  uint bits = uint(float(m.y) * 255 + 0.5);
  float3 n = octDecode(float2(m.zw) * 2 - 1), P = calmPosition(f, worldPosition(f, p, d), m), origin = leaveSurface(f, P, n);
  bool leaf = (bits & 7) == SHADE_FOLIAGE;
  // Leaves get the light around their twig. Right at the leaf it would be different for each of them.
  if (leaf) origin += n * 0.12;
  guide.write(half4(half2(octEncode(n)), half(d), leaf ? 2 : (bits & SHADE_MOVING) ? 1 : 0), id);

  float3 towards = cosineDirection(n, blueNoise(s, f, id, 1)), bounce;
  RayHit hit = traceClosest(f, s, origin, towards, 200, MASK_SOLID);
  if (!hit.valid()) bounce = skyRadiance(s, towards, 2.5);
  else {
    HitSurface h = surfaceAt(f, s, hit, origin, towards, false, 0);
    bounce = h.isLight() ? 0 : h.emissive;
    bool body = hitsBody(s, hit);
    // Characters do not stay in place, so they borrow the light of the surface that sees them.
    bounce += hitRadiance(f, h, body ? cachePeek(f, s, cells, P, n, 0.5) : cacheLight(f, s, cells, h.position, h.normal));
    if (!body) cacheAsk(asked, cachePlace(f, id * 2, 0, 2), f, h.position, h.normal);
  }
  bounce = min(bounce, 30.0);

  float3 lamp = 0, lampDirection = 0;
  float2 u = blueNoise(s, f, id, 2);
  uint chosen = 0;
  float w = chooseLight(f, s, P, n, u.x, true, chosen);
  if (w > 0) {
    LightGPU l = lightAt(f, s, chosen);
    LightSample q = sampleLight(l, P, blueNoise(s, f, id, 3));
    float cosine = dot(n, q.direction);
    if (cosine > 0 && max3(q.irradiance) > 0 && traceVisible(f, s, origin, q.direction, freeDistance(l, q), MASK_SOLID)) {
      lamp = min(q.irradiance * (cosine * w), 60.0); lampDirection = q.direction;
    }
  }
  float3 e = bounce + lamp;
  diffuse.write(half4(half3(e), 0), id);
  direction.write(half4(half3(towards * luminance(bounce) + lampDirection * luminance(lamp)), 0), id);
}

/// In steps of the half-size picture.
static inline DepthPlane guidePlane(constant FrameUniforms& f, texture2d<half, access::read> guide, half4 g, int2 p, int2 size) {
  float d = float(g.z);
  if (g.w > 1) return crownPlane(d);
  float2 before = float2(p.x > 0 ? d - float(guide.read(uint2(p - int2(1, 0))).z) : 1e9, p.y > 0 ? d - float(guide.read(uint2(p - int2(0, 1))).z) : 1e9);
  float2 after = float2(p.x < size.x - 1 ? float(guide.read(uint2(p + int2(1, 0))).z) - d : 1e9, p.y < size.y - 1 ? float(guide.read(uint2(p + int2(0, 1))).z) - d : 1e9);
  DepthPlane r = planeThrough(f, p * 2, octDecode(float2(g.xy)), d, before, after, 2);
  r.slope *= 2;
  return r;
}

kernel void indirectTemporal(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], device CacheCell* cells [[buffer(3)]],
                             texture2d<half, access::read> diffuse [[texture(0)]], texture2d<half, access::read> direction [[texture(1)]],
                             texture2d<half, access::read> guide [[texture(2)]], texture2d<float, access::read> motion [[texture(3)]],
                             depth2d<float, access::read> prevDepth [[texture(4)]], texture2d<half, access::read> prevMaterial [[texture(5)]],
                             texture2d<half, access::read> oldDiffuse [[texture(6)]], texture2d<half, access::read> oldDirection [[texture(7)]],
                             texture2d<half, access::write> outDiffuse [[texture(8)]], texture2d<half, access::write> outDirection [[texture(9)]],
                             texture2d<half, access::read> material [[texture(10)]], uint2 id [[thread_position_in_grid]]) {
  half4 g = guide.read(id);
  if (g.z <= 0) { outDiffuse.write(0, id); outDirection.write(0, id); return; }
  uint2 p = min(id * 2, uint2(f.renderSize) - 1);
  float d = float(g.z);
  float3 n = octDecode(float2(g.xy)), P = worldPosition(f, p, d);
  float3 c = float3(diffuse.read(id).rgb), way = float3(direction.read(id).rgb);
  float l = luminance(c);

  // Spread of the neighbours' samples, for pixels without a past of their own.
  int2 size = (int2(f.renderSize) + 1) / 2;
  DepthPlane plane = guidePlane(f, guide, g, int2(id), size);
  float sum = l, square = l * l, count = 1, strictness = g.w > 1 ? CROWN_STRICTNESS : 1;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    int2 q = int2(id) + int2(x, y) * 2;
    if ((x == 0 && y == 0) || any(q < 0) || any(q >= size)) continue;
    float w = plane.weight(float2(x, y) * 2, float(guide.read(uint2(q)).z), strictness), v = luminance(float3(diffuse.read(uint2(q)).rgb));
    sum += v * w; square += v * v * w; count += w;
  }
  float mean = sum / count, spread = max(0.0, square / count - mean * mean);

  bool moving = uint(float(material.read(p).y) * 255 + 0.5) & SHADE_MOVING;
  Reprojection r = reproject(f, prevDepth, prevMaterial, (float2(p) + 0.5) * f.invRenderSize + motion.read(p).xy, P, n, d, moving, 2);
  float3 past, pastWay; float frames, variance;
  if (r.total > 0) {
    half4 a = history(r, oldDiffuse), b = history(r, oldDirection);
    past = float3(a.rgb); pastWay = float3(b.xyz); variance = float(b.a);
    // Where only part of the footprint survived, trust the past less.
    frames = float(a.a) * HISTORY * saturate(r.total * 2);
  } else {
    // Behind a fence or leaves another part of a wall shows in every frame, but what lies right beside it on the same wall has a past.
    float4 a = 0, b = 0; float found = 0;
    if (!moving && any(r.base != 0)) for (int i = 0; i < 8; i++) {
      int2 q = r.base + AROUND[i];
      if (any(q < 0) || any(q * 2 >= int2(f.prevRenderSize)) || !sameSurface(f, prevDepth, prevMaterial, q * 2, P, n, viewDepth(f, d), false)) continue;
      a += float4(oldDiffuse.read(uint2(q))); b += float4(oldDirection.read(uint2(q))); found += 1;
    }
    if (found > 0) {
      a /= found; b /= found;
      past = a.rgb; pastWay = b.xyz; variance = b.w; frames = a.w * HISTORY * 0.75;
    } else {
      // Newly visible: start from what the cache knows about this place.
      past = float3(cachePeek(f, s, cells, P, n, blueNoise(s, f, id, 4)).rgb);
      pastWay = n * luminance(past) * 0.66; variance = max(spread, sq(luminance(past)) * 0.5); frames = 3;
    }
  }
  float longest = g.w == 1 ? 14 : 32;
  frames = min(frames + 1, longest);
  float blend = 1 / frames, difference = l - luminance(past);
  variance = mix(variance, difference * difference, max(blend, 0.08));
  if (frames < 6) variance = max(variance, spread);
  // Single bright samples come in at a pace that the history can digest.
  float limit = luminance(past) + 6 * sqrt(variance) + 0.05;
  if (l > limit) { c *= limit / l; way *= limit / l; }
  outDiffuse.write(half4(half3(mix(past, c, blend)), half(frames / HISTORY)), id);
  outDirection.write(half4(half3(mix(pastWay, way, blend)), half(min(variance, 60000.0))), id);
}

struct FilterConstants { int step; float tolerance; float2 pad; };

/// One step of an edge-aware wavelet filter. It smooths as much as the noise of a pixel requires.
kernel void indirectFilter(constant FrameUniforms& f [[buffer(0)]], constant FilterConstants& c [[buffer(2)]],
                           texture2d<half, access::read> diffuse [[texture(0)]], texture2d<half, access::read> direction [[texture(1)]], texture2d<half, access::read> guide [[texture(2)]],
                           texture2d<half, access::write> outDiffuse [[texture(3)]], texture2d<half, access::write> outDirection [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  half4 g = guide.read(id), a = diffuse.read(id), b = direction.read(id);
  if (g.z <= 0) { outDiffuse.write(a, id); outDirection.write(b, id); return; }
  int2 size = (int2(f.renderSize) + 1) / 2;
  DepthPlane plane = guidePlane(f, guide, g, int2(id), size);
  float3 n = octDecode(float2(g.xy));
  float l = float(luminance(a.rgb)), frames = max(float(a.a) * HISTORY, 1.0);
  float tolerance = c.tolerance * sqrt(float(b.a) / frames) + l * 0.03 + 1e-4;
  float strictness = g.w > 1 ? CROWN_STRICTNESS : 1.2, sharpness = g.w > 1 ? 2 : 24;
  float4 sumA = float4(float3(a.rgb), 1), sumB = float4(b);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) continue;
    int2 q = int2(id) + int2(x, y) * c.step;
    if (any(q < 0) || any(q >= size)) continue;
    half4 h = guide.read(uint2(q));
    if (h.z <= 0) continue;
    half4 qa = diffuse.read(uint2(q)), qb = direction.read(uint2(q));
    float w = (x == 0 || y == 0 ? 0.6 : 0.36) * plane.weight(float2(x, y) * float(c.step), float(h.z), strictness);
    w *= pow(saturate(dot(n, octDecode(float2(h.xy)))), sharpness) * exp(-abs(float(luminance(qa.rgb)) - l) / tolerance);
    sumA += float4(float3(qa.rgb), 1) * w; sumB += float4(qb) * w;
  }
  outDiffuse.write(half4(half3(sumA.rgb / sumA.a), a.a), id);
  outDirection.write(half4(sumB / sumA.a), id);
}
