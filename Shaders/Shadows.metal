// Sunlight: one shadow ray per pixel towards a random point of the sun's disc, then a filter that only works in penumbrae.
//
// Most of a picture lies in full sun or in full shade, and rays there only confirm what the last frame knew. Tiles of 8x8 pixels remember
// the least and the greatest visibility and for how many frames both have been the same. In quiet surroundings one pixel in sixteen
// keeps watch, another one in each frame. As soon as it sees something else, the whole tile is traced again.

/// Stands for pixels that get no sun because they look away from it. They say nothing about shadows nearby.
constant half AWAY = 128.0h / 255;
static inline half shadeOf(half raw) { return abs(raw - AWAY) < 0.1h ? 0.0h : raw; }

/// 1 if everything around this place has been in the sun for a while, 0 if it has been in the shade, -1 if that is not certain.
static inline float settledShade(constant FrameUniforms& f, texture2d<half, access::read> tiles, depth2d<float, access::read> prevDepth, float2 prevUV, float3 p) {
  if ((f.flags & FRAME_CUT) || any(prevUV <= 0) || any(prevUV >= 1)) return -1;
  float2 q = prevUV * f.prevRenderSize;
  // Something else may have been in front.
  float d = prevDepth.read(uint2(q)), was = f.prevCamera.w / max(d, 1e-7), z = (f.prevViewProj * float4(p, 1)).w;
  if (d <= 0 || abs(was - z) > 0.03 * z + 0.02) return -1;
  int2 t = int2(floor(q / 8 - 0.5)), last = int2(f.prevRenderSize - 1) / 8;
  half lo = 1, hi = 0, age = 1;
  for (int i = 0; i < 4; i++) {
    half4 v = tiles.read(uint2(clamp(t + int2(i & 1, i >> 1), int2(0), last)));
    lo = min(lo, v.x); hi = max(hi, v.y); age = min(age, v.z);
  }
  return lo >= hi && age > 7.5h / 255 ? (lo > hi ? 1.0 : float(lo)) : -1;
}

kernel void traceSun(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], depth2d<float, access::read> depth [[texture(0)]],
                     texture2d<half, access::read> material [[texture(1)]], texture2d<half, access::write> out [[texture(2)]], texture2d<float, access::read> motion [[texture(3)]],
                     depth2d<float, access::read> prevDepth [[texture(4)]], texture2d<half, access::read> tiles [[texture(5)]], uint2 id [[thread_position_in_grid]]) {
  float d = depth.read(id);
  if (d <= 0) { out.write(AWAY, id); return; }
  half4 m = material.read(id);
  uint model = uint(float(m.y) * 255 + 0.5) & 7;
  float3 n = octDecode(float2(m.zw) * 2 - 1), sun = f.sunDirection.xyz;
  float facing = dot(n, sun);
  if (facing <= 0 && model != SHADE_FOLIAGE) { out.write(AWAY, id); return; }
  if (!(f.flags & FRAME_RT_SHADOWS)) { out.write(1, id); return; }
  float3 place = worldPosition(f, id, d);
  float settled = settledShade(f, tiles, prevDepth, (float2(id) + 0.5) * f.invRenderSize + motion.read(id).xy, place);
  uint turn = (f.frameIndex * 7) & 15;
  if (settled >= 0 && any((id & 3) != uint2(turn & 3, turn >> 2))) { out.write(settled, id); return; }
  float3 p = calmPosition(f, place, m), direction = coneDirection(sun, f.sunDirection.w, blueNoise(s, f, id, 0));
  float3 origin = model == SHADE_FOLIAGE ? p + sun * 0.08 : leaveSurface(f, p, n) + n * 0.012 * saturate(1 - facing * 3);
  out.write(traceVisible(f, s, origin, direction, 1000, MASK_SOLID) ? 1 : 0, id);
}

/// Least and greatest visibility in each tile of 8x8 pixels, and for how many frames they have been the same.
kernel void shadowTiles(constant FrameUniforms& f [[buffer(0)]], texture2d<half, access::sample> raw [[texture(0)]], texture2d<half, access::write> out [[texture(1)]],
                        texture2d<float, access::read> motion [[texture(2)]], texture2d<half, access::read> previous [[texture(3)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler smp(coord::pixel, filter::nearest, address::clamp_to_edge);
  half lo = 1, hi = 0;
  for (uint y = 0; y < 8; y += 2) for (uint x = 0; x < 8; x += 2) {
    half4 v = raw.gather(smp, min(float2(id * 8 + uint2(x, y)) + 1, f.renderSize - 1));
    bool4 counts = abs(v - AWAY) > 0.1h;
    half4 a = select(1.0h, v, counts), b = select(0.0h, v, counts);
    lo = min(lo, min(min(a.x, a.y), min(a.z, a.w))); hi = max(hi, max(max(b.x, b.y), max(b.z, b.w)));
  }
  // Nobody knows anything here, so nothing can be wrong.
  if (lo > hi) { out.write(half4(1, 0, 1, 0), id); return; }
  half age = 0;
  if (lo == hi && !(f.flags & FRAME_CUT)) {
    uint2 center = min(id * 8 + 4, uint2(f.renderSize) - 1);
    float2 uv = (float2(center) + 0.5) * f.invRenderSize + motion.read(center).xy;
    if (all(uv > 0) && all(uv < 1)) {
      int2 t = int2(floor(uv * f.prevRenderSize / 8 - 0.5)), last = int2(f.prevRenderSize - 1) / 8;
      age = 1;
      for (int i = 0; i < 4; i++) age = min(age, previous.read(uint2(clamp(t + int2(i & 1, i >> 1), int2(0), last))).z);
      age = min(age + 1.0h / 255, 1.0h);
    }
  }
  out.write(half4(lo, hi, age, 0), id);
}

/// Where one ray in a hundred gets through, as below a tree, all rays of a tile often miss together. Until it has been the same for this
/// many frames, a tile keeps what it remembers. Otherwise faint light would end at the borders of tiles, and come and go in squares.
constant half CERTAIN = 32.0h / 255;

/// Averages the noise of penumbrae in space. Tiles without a shadow edge nearby pass through.
kernel void shadowFilter(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], texture2d<half, access::read> raw [[texture(0)]],
                         texture2d<half, access::read> tiles [[texture(1)]], depth2d<float, access::read> depth [[texture(2)]], texture2d<half, access::read> material [[texture(3)]],
                         texture2d<half, access::write> out [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  int2 tile = int2(id / 8), last = int2(f.renderSize - 1) / 8;
  half lo = 1, hi = 0, age = 1;
  // The nearest neighbour tiles are enough for a filter that reaches four pixels.
  int2 side = select(int2(-1), int2(1), (id & 7) >= 4);
  for (int i = 0; i < 4; i++) {
    half4 t = tiles.read(uint2(clamp(tile + side * int2(i & 1, i >> 1), int2(0), last)));
    lo = min(lo, t.x); hi = max(hi, t.y); age = min(age, t.z);
  }
  half c = shadeOf(raw.read(id).x);
  if (lo >= hi) { out.write(half4(c, age < CERTAIN ? 1 : 0, 0, 0), id); return; }
  int2 p = int2(id), size = int2(f.renderSize);
  half4 m = material.read(id);
  float3 n = octDecode(float2(m.zw) * 2 - 1);
  DepthPlane plane = depthPlane(f, depth, p, size, n);
  if (plane.depth <= 0) { out.write(half4(1, 0, 0, 0), id); return; }
  // Light must not leak around corners onto faces that look away from the sun.
  bool leaf = (uint(float(m.y) * 255 + 0.5) & 7) == SHADE_FOLIAGE;
  if (leaf) plane = crownPlane(plane.depth);
  float strictness = leaf ? CROWN_STRICTNESS : 1.5;
  if (c == 0 && !leaf && dot(n, f.sunDirection.xyz) <= 0) { out.write(0, id); return; }
  float sum = float(c), weight = 1, turn = blueNoise(s, f, id, 8).x * 2 * PI;
  float2 r = float2(cos(turn), sin(turn));
  for (int i = 0; i < 12; i++) {
    r = float2(r.x * -0.7373688 - r.y * 0.6754903, r.x * 0.6754903 - r.y * 0.7373688);   // golden angle
    int2 o = int2(round(r * sqrt((float(i) + 0.8) / 12) * 4)), q = p + o;
    if (any(q < 0) || any(q >= size)) continue;
    float w = exp(-float(dot(float2(o), float2(o))) * 0.1) * plane.weight(float2(o), depth.read(uint2(q)), strictness);
    sum += float(shadeOf(raw.read(uint2(q)).x)) * w; weight += w;
  }
  out.write(half4(half(sum / weight), 1, 0, 0), id);
}

constant float SHADOW_HISTORY = 20;

/// And over time, as long as the same surface was visible before. The second channel counts the frames behind the result.
kernel void shadowTemporal(constant FrameUniforms& f [[buffer(0)]], texture2d<half, access::read> filtered [[texture(0)]], texture2d<half, access::read> previous [[texture(1)]],
                           texture2d<float, access::read> motion [[texture(2)]], depth2d<float, access::read> depth [[texture(3)]], texture2d<half, access::read> material [[texture(4)]],
                           depth2d<float, access::read> prevDepth [[texture(5)]], texture2d<half, access::read> prevMaterial [[texture(6)]],
                           texture2d<half, access::write> out [[texture(7)]], uint2 id [[thread_position_in_grid]]) {
  half2 c = filtered.read(id).xy;
  if (c.y == 0) { out.write(half4(c.x, 1, 0, 0), id); return; }
  float d = depth.read(id);
  half4 m = material.read(id);
  bool moving = uint(float(m.y) * 255 + 0.5) & SHADE_MOVING;
  float3 n = octDecode(float2(m.zw) * 2 - 1);
  Reprojection r = reproject(f, prevDepth, prevMaterial, (float2(id) + 0.5) * f.invRenderSize + motion.read(id).xy, worldPosition(f, id, d), n, d, moving, 1);
  if (r.total <= 0) { out.write(half4(c.x, 2 / SHADOW_HISTORY, 0, 0), id); return; }
  int2 p = int2(id), size = int2(f.renderSize);
  bool leaf = (uint(float(m.y) * 255 + 0.5) & 7) == SHADE_FOLIAGE;
  DepthPlane plane = leaf ? crownPlane(d) : depthPlane(f, depth, p, size, n);
  float mean = float(c.x), count = 1, strictness = leaf ? CROWN_STRICTNESS : 1.5;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    int2 o = int2(x, y) * 2, q = p + o;
    if ((x == 0 && y == 0) || any(q < 0) || any(q >= size)) continue;
    float v = float(filtered.read(uint2(q)).x), w = plane.weight(float2(o), depth.read(uint2(q)), strictness);
    mean += v * w; count += w;
  }
  mean /= count;
  // Rays either hit or miss, so their mean says how far apart they are. The past may differ by half of that.
  float spread = 0.5 * sqrt(max(mean * (1 - mean), 0.0)) + 0.02;
  float2 h = float2(history(r, previous).xy);
  float frames = min(h.y * SHADOW_HISTORY + 1, SHADOW_HISTORY);
  out.write(half4(half(mix(clamp(h.x, mean - spread, mean + spread), float(c.x), 1 / frames)), half(frames / SHADOW_HISTORY), 0, 0), id);
}
