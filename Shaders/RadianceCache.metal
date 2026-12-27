// World-space cache of the light on surfaces. Needs RayCommon and LightCommon.
//
// A hash grid: each cell is a patch of surface that faces one of six directions, and patches grow with their distance from the camera.
// It stores the light that arrives (irradiance / pi) without the sun, and separately how much of the sun is visible from there.
// Rays read it where they hit something instead of tracing on, so light bounces endlessly for the price of one ray.
//
// While rays are traced nobody writes to the cache. Some of them leave a request in a place of their own, and the upkeep at the start of the
// next frame makes the cells, lets the request with the highest number win in each of them, and traces from there. So nothing depends on
// which thread came first: the same view gives the same picture. The upkeep runs beside the G-buffer, which it does not need.

constant uint CACHE_SIZE = 1u << 19, CACHE_PROBES = 8, CACHE_QUEUE = 1u << 17;
constant uint CACHE_BLOCKS = 1u << 17;   // places for the requests of each kind of ray: bounce, mirror, glass
constant uint CACHE_CHOSEN = 16384;      // cells that are updated in each frame at most. FrameUniforms.effort says how many it should be
constant uint CACHE_ASKED = CACHE_BLOCKS * 3 + CACHE_CHOSEN;   // the last ones are those of the upkeep itself
constant uint CACHE_CLAIMED = 0x80000000u, CACHE_NOBODY = ~0u;

struct CacheCell {             // 32 bytes
  atomic_uint key;             // 0 is empty
  atomic_uint used;            // frame that last needed it. During the upkeep the highest request: CACHE_CLAIMED, a random number, the place
  packed_float3 position;      // a point in it that was hit recently
  uint normalCount;            // octahedral 12 + 12 bits, updates so far in the low 8 bits
  half4 light;                 // rgb without the sun, a visibility of the sun
};
struct CacheQueue { atomic_uint count; uint pad[3]; uint cells[CACHE_QUEUE]; };
struct CacheRequest { packed_float3 position; uint normalStamp; };   // octahedral 12 + 12 bits, frame in the low 8 bits
struct CacheWork {
  uint choose[3], total;       // threadgroups that look through the queue, and its length
  uint update[3];              // threadgroups that trace
  atomic_uint count;
  uint cells[CACHE_CHOSEN];
  half4 light[CACHE_CHOSEN];
};

struct CacheKey { uint slot, print; };

static inline float cacheCellSize(constant FrameUniforms& f, float3 p) {
  return 0.25 * exp2(clamp(floor(log2(max(distance(p, f.camera.xyz), 1.0) / 8)), 0.0, 8.0));
}
static inline CacheKey cacheKey(float3 p, float3 n, float size) {
  float3 a = abs(n);
  uint face = a.y >= a.x && a.y >= a.z ? (n.y < 0 ? 1 : 0) : a.x >= a.z ? (n.x < 0 ? 3 : 2) : (n.z < 0 ? 5 : 4);
  uint3 c = uint3(int3(floor((p + n * size * 0.2) / size)));
  uint scale = as_type<uint>(size) >> 20;
  CacheKey k;
  k.slot = pcg(c.x + pcg(c.y + pcg(c.z + pcg(face + scale * 8))));
  k.print = pcg((c.z ^ 0x5bd1e995u) + pcg((c.x ^ 0x1b873593u) + pcg(c.y * 31 + face * 7 + scale))) | 1;
  return k;
}
static inline uint packCacheNormal(float3 n, uint count) {
  uint2 e = uint2((octEncode(n) * 0.5 + 0.5) * 4095 + 0.5);
  return e.x << 20 | e.y << 8 | count;
}
static inline float3 cacheNormal(uint v) { return octDecode(float2(v >> 20, (v >> 8) & 4095) / 4095 * 2 - 1); }

static inline uint cacheStamp(uint frame) { return 1 + frame % 255; }

/// Where a ray leaves its request. One ray in each block of pixels has a place, another one in each frame. See IndirectPass.blocks.
/// - Parameters: pixel is counted in internal pixels, `spacing` is the distance between two rays
static inline uint cachePlace(constant FrameUniforms& f, uint2 pixel, uint source, uint spacing) {
  float n = f.renderSize.x * f.renderSize.y;
  uint shift = n <= 2.0e6 ? 2 : n <= 8.0e6 ? 3 : 4, side = 1u << shift, per = side / spacing, turn = (f.frameIndex * 7 + source) % (per * per);
  if (any((pixel & (side - 1)) != uint2(turn % per, turn / per) * spacing)) return CACHE_NOBODY;
  uint i = (pixel.y >> shift) * ((uint(f.renderSize.x) + side - 1) >> shift) + (pixel.x >> shift);
  return i < CACHE_BLOCKS ? source * CACHE_BLOCKS + i : CACHE_NOBODY;
}
/// The upkeep of the next frame answers it.
static inline void cacheAsk(device CacheRequest* asked, uint place, constant FrameUniforms& f, float3 p, float3 n) {
  if (place >= CACHE_ASKED) return;
  asked[place].position = p; asked[place].normalStamp = packCacheNormal(n, cacheStamp(f.frameIndex + 1));
}

static inline int cacheFind(device CacheCell* cells, CacheKey k) {
  for (uint i = 0; i < CACHE_PROBES; i++) {
    uint s = (k.slot + i) & (CACHE_SIZE - 1), v = atomic_load_explicit(&cells[s].key, memory_order_relaxed);
    if (v == k.print) return int(s);
    if (v == 0) return -1;
  }
  return -1;
}

/// Finds a cell or makes it, replacing one that nobody needed for a while.
static inline int cacheObtain(device CacheCell* cells, CacheKey k, uint frame, thread bool& fresh) {
  uint oldest = 0, victim = 0, victimKey = 0;
  for (uint i = 0; i < CACHE_PROBES; i++) {
    uint s = (k.slot + i) & (CACHE_SIZE - 1), v = atomic_load_explicit(&cells[s].key, memory_order_relaxed);
    if (v == k.print) return int(s);
    if (v == 0) {
      // The exchange may fail for no reason. Going on to the next slot then would give the same place two cells.
      uint expected = 0;
      for (uint attempt = 0; attempt < 8 && expected == 0; attempt++)
        if (atomic_compare_exchange_weak_explicit(&cells[s].key, &expected, k.print, memory_order_relaxed, memory_order_relaxed)) { fresh = true; return int(s); }
      if (expected == k.print) return int(s);
      continue;
    }
    uint used = atomic_load_explicit(&cells[s].used, memory_order_relaxed), age = frame - used;
    if (used < CACHE_CLAIMED && age < CACHE_CLAIMED && age > oldest) { oldest = age; victim = s; victimKey = v; }
  }
  if (oldest > 180 && atomic_compare_exchange_weak_explicit(&cells[victim].key, &victimKey, k.print, memory_order_relaxed, memory_order_relaxed)) { fresh = true; return int(victim); }
  return -1;
}

/// A first guess for places that the cache does not know: the open sky and the lamps nearby.
static inline half4 cacheGuess(constant FrameUniforms& f, constant Scene& s, float3 p, float3 n) {
  float open = openToSky(f, s, p, n);
  float3 e = skyIrradiance(f, n) * open * 0.7;
  uint2 cell = lightCell(f, s, p);
  for (uint i = 0; i < min(cell.y, 4u); i++) e += lightEstimate(lightAt(f, s, s.lightIndices[cell.x + i]), p, n) * 0.7;
  return half4(half3(e), half(open * 0.7));
}

/// Light at a point on a surface. Where the camera has just arrived, cells of another size may know it.
static inline half4 cacheLight(constant FrameUniforms& f, constant Scene& s, device CacheCell* cells, float3 p, float3 n) {
  float size = cacheCellSize(f, p);
  int i = cacheFind(cells, cacheKey(p, n, size));
  if (i < 0) i = cacheFind(cells, cacheKey(p, n, size * 2));
  if (i < 0 && size > 0.25) i = cacheFind(cells, cacheKey(p, n, size * 0.5));
  return i < 0 ? cacheGuess(f, s, p, n) : cells[i].light;
}

/// The same with a random offset that hides the edges of the cells.
static inline half4 cachePeek(constant FrameUniforms& f, constant Scene& s, device CacheCell* cells, float3 p, float3 n, float2 u) {
  float size = cacheCellSize(f, p);
  float3 t, b; basis(n, t, b);
  float3 q = p + (t * (u.x - 0.5) + b * (u.y - 0.5)) * size;
  int i = cacheFind(cells, cacheKey(q, n, size));
  if (i < 0) i = cacheFind(cells, cacheKey(p, n, size));
  if (i < 0) i = cacheFind(cells, cacheKey(p, n, size * 2));
  return i < 0 ? cacheGuess(f, s, p, n) : cells[i].light;
}

/// The same, blended between the cells around the point, for sharp mirror images: no edges and no noise.
static inline half4 cacheSmooth(constant FrameUniforms& f, constant Scene& s, device CacheCell* cells, float3 p, float3 n) {
  float size = cacheCellSize(f, p);
  float3 a = abs(n), q = (p + n * size * 0.2) / size - 0.5, t = q - floor(q);
  uint axis = a.y >= a.x && a.y >= a.z ? 1 : a.x >= a.z ? 0 : 2, u = axis == 0 ? 1 : 0, v = axis == 2 ? 1 : 2;
  float4 sum = 0; float total = 0;
  for (uint i = 0; i < 4; i++) {
    // The middles of the four columns of cells around the point, each at the height that the surface has there. Most walls stand at an angle
    // to the cells: at the height of the point itself there would often be no cell at all, and the edges would show.
    float2 d = (float2(i & 1, i >> 1) - float2(t[u], t[v])) * size;
    float3 r = p;
    r[u] += d.x; r[v] += d.y; r[axis] -= (n[u] * d.x + n[v] * d.y) / n[axis];
    int k = cacheFind(cells, cacheKey(r, n, size));
    if (k < 0) k = cacheFind(cells, cacheKey(r, n, size * 2));
    if (k < 0) continue;
    float w = ((i & 1) ? t[u] : 1 - t[u]) * ((i >> 1) ? t[v] : 1 - t[v]) + 1e-4;
    sum += float4(cells[k].light) * w; total += w;
  }
  return total > 0 ? half4(sum / total) : cachePeek(f, s, cells, p, n, 0.5);
}

/// What a ray sees where it hit something.
static inline float3 hitRadiance(constant FrameUniforms& f, HitSurface h, half4 light) {
  float3 e = float3(light.rgb) + f.sunColor.rgb * (saturate(dot(h.normal, f.sunDirection.xyz)) * float(light.a));
  return h.albedo * e;
}

/// Distance along a shadow ray that has to be free. It ends before the lamp's own housing.
static inline float freeDistance(LightGPU l, LightSample s) { return max(0.0, s.distance - (l.kind == LIGHT_PANEL ? 0.05 : max(0.3, float(l.radius) * 1.4))); }

// MARK: Upkeep


kernel void cacheStart(device CacheQueue& queue [[buffer(5)]], device CacheWork& work [[buffer(6)]]) {
  atomic_store_explicit(&queue.count, 0, memory_order_relaxed);
  atomic_store_explicit(&work.count, 0, memory_order_relaxed);
}

/// Makes the cells that rays asked for. `region` is the first place and the number of places.
kernel void cacheInsert(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant uint4& region [[buffer(2)]], device CacheCell* cells [[buffer(3)]],
                        device const CacheRequest* asked [[buffer(4)]], device CacheQueue& queue [[buffer(5)]], uint id [[thread_position_in_grid]]) {
  uint place = region.x + id;
  if (id >= region.y || place >= CACHE_ASKED || (asked[place].normalStamp & 255) != cacheStamp(f.frameIndex)) return;
  float3 p = asked[place].position, n = cacheNormal(asked[place].normalStamp);
  float size = cacheCellSize(f, p);
  bool fresh = false;
  int i = cacheObtain(cells, cacheKey(p, n, size), f.frameIndex, fresh);
  if (i < 0) return;
  device CacheCell& c = cells[i];
  if (fresh) {
    // When the camera moves, places change to cells of another size. Take over what those know.
    int j = cacheFind(cells, cacheKey(p, n, size * 2));
    if (j < 0 && size > 0.25) j = cacheFind(cells, cacheKey(p, n, size * 0.5));
    bool known = j >= 0 && (cells[j].normalCount & 255) > 0;
    c.light = known ? cells[j].light : cacheGuess(f, s, p, n); c.normalCount = known ? 6 : 0;
  }
  uint claim = CACHE_CLAIMED | (pcg(place ^ pcg(f.frameIndex)) & 0x7ff80000u) | place;
  if (atomic_fetch_max_explicit(&c.used, claim, memory_order_relaxed) >= CACHE_CLAIMED) return;
  uint q = atomic_fetch_add_explicit(&queue.count, 1, memory_order_relaxed);
  if (q < CACHE_QUEUE) queue.cells[q] = uint(i);
}

kernel void cachePrepare(device CacheQueue& queue [[buffer(5)]], device CacheWork& work [[buffer(6)]]) {
  uint n = min(atomic_load_explicit(&queue.count, memory_order_relaxed), CACHE_QUEUE);
  work.choose[0] = (n + 63) / 64; work.choose[1] = 1; work.choose[2] = 1; work.total = n;
}

/// Gives each cell the place that won. With more requests than time, chance decides who gets a turn, and it depends on the cell only.
kernel void cacheChoose(constant FrameUniforms& f [[buffer(0)]], device CacheCell* cells [[buffer(3)]], device const CacheRequest* asked [[buffer(4)]],
                        device const CacheQueue& queue [[buffer(5)]], device CacheWork& work [[buffer(6)]], uint id [[thread_position_in_grid]]) {
  uint total = min(work.total, CACHE_QUEUE);
  if (id >= total) return;
  uint index = queue.cells[id];
  if (index >= CACHE_SIZE) return;
  device CacheCell& c = cells[index];
  uint place = atomic_load_explicit(&c.used, memory_order_relaxed) & 0x7ffffu;
  atomic_store_explicit(&c.used, f.frameIndex & 0x7fffffffu, memory_order_relaxed);
  if (place >= CACHE_ASKED) return;
  c.position = asked[place].position; c.normalCount = (asked[place].normalStamp & ~255u) | (c.normalCount & 255);
  float share = f.effort.x / float(total);
  if (share < 1 && pcg(atomic_load_explicit(&c.key, memory_order_relaxed) ^ pcg(f.frameIndex)) >= uint(share * 4294967040.0)) return;
  uint slot = atomic_fetch_add_explicit(&work.count, 1, memory_order_relaxed);
  if (slot < CACHE_CHOSEN) work.cells[slot] = index;
}

kernel void cacheArguments(device CacheWork& work [[buffer(6)]]) {
  work.update[0] = (min(atomic_load_explicit(&work.count, memory_order_relaxed), CACHE_CHOSEN) + 63) / 64; work.update[1] = 1; work.update[2] = 1;
}

static inline uint cacheSamples(uint normalCount) { return (normalCount & 255) < 4 ? 3 : 1; }

/// Traces a few rays from each chosen cell. The result waits until all are done, because they read each other.
kernel void cacheUpdate(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], device CacheCell* cells [[buffer(3)]],
                        device CacheRequest* asked [[buffer(4)]], device CacheWork& work [[buffer(6)]], uint id [[thread_position_in_grid]]) {
  if (id >= min(atomic_load_explicit(&work.count, memory_order_relaxed), CACHE_CHOSEN)) return;
  device CacheCell& c = cells[work.cells[id]];
  float3 p = c.position, n = cacheNormal(c.normalCount), sun = f.sunDirection.xyz;
  uint count = c.normalCount & 255;
  float3 origin = p + n * (0.006 + 0.0006 * distance(p, f.camera.xyz));
  // The seed, too, belongs to the place and not to its slot, which depends on the thread that came first.
  Random r(uint2(atomic_load_explicit(&c.key, memory_order_relaxed), 7), f.frameIndex);
  uint samples = cacheSamples(c.normalCount);
  float3 e = 0; float visible = 0;
  for (uint i = 0; i < samples; i++) {
    if (dot(n, sun) > 0 && max3(f.sunColor.rgb) > 0) visible += traceVisible(f, s, origin, coneDirection(sun, f.sunDirection.w, r.next2()), 600, MASK_SOLID & ~MASK_CHARACTER) ? 1 : 0;
    uint chosen = 0;
    float w = chooseLight(f, s, p, n, r.next(), false, chosen);
    if (w > 0) {
      LightGPU l = lightAt(f, s, chosen);
      LightSample q = sampleLight(l, p, r.next2());
      float cosine = dot(n, q.direction);
      if (cosine > 0 && max3(q.irradiance) > 0 && traceVisible(f, s, origin, q.direction, freeDistance(l, q), MASK_SOLID & ~MASK_CHARACTER)) e += q.irradiance * (cosine * w);
    }
    float3 d = cosineDirection(n, r.next2());
    RayHit hit = traceClosest(f, s, origin, d, 200, MASK_SOLID & ~MASK_CHARACTER);
    if (!hit.valid()) e += skyRadiance(s, d, 3);
    else {
      HitSurface h = surfaceAt(f, s, hit, origin, d, false, 0);
      float3 l = h.isLight() ? 0 : h.emissive;
      l += hitRadiance(f, h, cacheLight(f, s, cells, h.position, h.normal));
      // Surfaces that light only reaches over several bounces are found here. They come into the cache in the next frame.
      cacheAsk(asked, CACHE_BLOCKS * 3 + id, f, h.position, h.normal);
      e += min(l, 24.0);
    }
  }
  e /= float(samples); visible /= float(samples);
  float blend = max(1 / float(count + 1), 0.012);
  work.light[id] = half4(mix(float4(c.light), float4(min(e, 1000.0), visible), blend));
}

kernel void cacheStore(device CacheCell* cells [[buffer(3)]], device CacheWork& work [[buffer(6)]], uint id [[thread_position_in_grid]]) {
  if (id >= min(atomic_load_explicit(&work.count, memory_order_relaxed), CACHE_CHOSEN)) return;
  device CacheCell& c = cells[work.cells[id]];
  c.light = work.light[id];
  c.normalCount = (c.normalCount & ~255u) | min((c.normalCount & 255) + cacheSamples(c.normalCount), 255u);
}
