// Automatic exposure from the internal image.

struct ExposureState { float value, average, pad0, pad1; };
constant uint EXPOSURE_BINS = 64;

/// Histogram of log luminance on a sparse grid. The middle of the view counts more.
/// Snow, ice and white walls have to end up white and not grey, so they count as if they were darker.
kernel void exposureHistogram(constant FrameUniforms& f [[buffer(0)]], device atomic_uint* bins [[buffer(3)]], texture2d<half, access::read> lit [[texture(0)]],
                              texture2d<half, access::read> albedo [[texture(1)]], depth2d<float, access::read> depth [[texture(2)]],
                              uint2 id [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
  float2 uv = (float2(id) + 0.5) / float2(size);
  uint2 at = uint2(uv * f.renderSize);
  float l = float(luminance(lit.read(at).rgb));
  bool solid = depth.read(at) > 0;
  if (solid) l *= pow(0.25 / max(float(luminance(albedo.read(at).rgb)), 0.25), 0.7);
  uint bin = uint(clamp((log2(max(l, 1e-5)) + 10) / 18 * float(EXPOSURE_BINS), 0.0, float(EXPOSURE_BINS - 1)));
  float2 c = uv * 2 - 1;
  uint weight = uint(16 * (0.35 + exp(-dot(c, c) * 1.6)));
  atomic_fetch_add_explicit(&bins[bin], weight, memory_order_relaxed);
  // The second half of the table holds everything but the sky, which has a filter of its own (`skyFilter`).
  if (solid) atomic_fetch_add_explicit(&bins[EXPOSURE_BINS + bin], weight, memory_order_relaxed);
}

kernel void exposureResolve(constant FrameUniforms& f [[buffer(0)]], device uint* bins [[buffer(3)]], device ExposureState& state [[buffer(4)]],
                            texture2d<float, access::write> out [[texture(0)]]) {
  float total = 0, solid = 0;
  for (uint i = 0; i < EXPOSURE_BINS; i++) { total += float(bins[i]); solid += float(bins[EXPOSURE_BINS + i]); }
  // Leave out the darkest parts and the brightest spots.
  float skip = total * 0.35, limit = total * 0.96, seen = 0, below = 0, sum = 0, weight = 0, high = 0, highest = 0;
  for (uint i = 0; i < EXPOSURE_BINS; i++) {
    float n = float(bins[i]), stop = (float(i) + 0.5) / float(EXPOSURE_BINS) * 18 - 10, a = max(seen, skip), b = min(seen + n, limit);
    if (b > a) { sum += (b - a) * stop; weight += b - a; }
    float m = float(bins[EXPOSURE_BINS + i]);
    a = max(below, solid - total * 0.20); b = min(below + m, solid - total * 0.08);
    if (b > a) { high += (b - a) * stop; highest += b - a; }
    seen += n; below += m; bins[i] = 0; bins[EXPOSURE_BINS + i] = 0;
  }
  float average = exp2(weight > 0 ? sum / weight : 0), bright = highest > 0 ? exp2(high / highest) : 0;
  // Not a full correction: night stays darker than noon. Large bright parts, like a wall in the light of lamps at night, must not burn out.
  float target = clamp(min(0.2 * pow(average, -0.88), 0.75 / max(bright, 1e-4)), 0.012, 9.0);
  float old = state.value;
  bool fresh = (f.flags & FRAME_CUT) || !(old > 0);
  float rate = target < old ? 3.5 : 1.3;
  state.value = fresh ? target : old * pow(target / old, 1 - exp(-rate * f.deltaTime));
  state.average = average;
  out.write(state.value, uint2(0));
}

