// Air: sunlight, lamps and sky in haze, falling snow and the storm. Needs RayCommon, LightCommon and EffectsCommon.
//
// A map of what the sun reaches, traced once and refreshed bit by bit, gives every point in the air its sunlight. A grid that follows
// the camera collects the light along each view ray. Beyond the grid, haze is a formula. The storm is marched on its own while the
// camera is outside, because its shapes are larger than the grid and farther away.

// MARK: Sun map

struct SunMapJob { float4 corner, stepX, stepY, direction; };   // the plane where rays start, their direction, w: length

kernel void traceSunMap(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant SunMapJob& j [[buffer(2)]], constant uint2& tile [[buffer(3)]],
                        texture2d<float, access::write> map [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  uint2 px = id + tile;
  float3 o = j.corner.xyz + j.stepX.xyz * (float(px.x) + 0.5) + j.stepY.xyz * (float(px.y) + 0.5);
  RayHit h = traceClosest(f, s, o, j.direction.xyz, j.direction.w, MASK_OPAQUE | MASK_ALPHA);
  map.write(h.valid() ? 1 - h.distance / j.direction.w : 0, px);
}

// MARK: Grid

/// Sunlight and sky inside the storm. The sun has to get through everything between the point and the open circle, or the top.
static inline float3 stormGlow(constant Effects& x, constant FrameUniforms& f, float3 p, float3 v, float phase) {
  float3 L = f.sunDirection.xyz;
  // Distance to the circle along the light, or to the top, whichever comes first.
  float2 o = p.xz - x.storm.xy, d = L.xz;
  float R = x.storm.z + 4, a = dot(d, d), b = dot(o, d), c = dot(o, o) - R * R, q = b * b - a * c;
  float out = c <= 0 ? 0 : q > 0 && b < 0 ? (-b - sqrt(q)) / a : 1e5, up = max(x.storm.w - p.y, 0.0) / max(L.y, 0.05);
  float path = min(out, up) * x.stormShape.y;
  float3 sun = f.sunColor.rgb * (exp(-path) * phase * PI + 0.30 * exp(-path * 0.18));
  return x.stormLight.rgb * (0.62 + 0.38 * saturate(p.y / x.storm.w)) + sun * x.stormLight.w;
}

static inline float3 lampsInAir(constant FrameUniforms& f, constant Scene& s, float3 p, float3 v, float u) {
  float3 sum = 0;
  uint2 cell = lightCell(f, s, p);
  uint count = min(cell.y, 10u) + min(f.dynamicLightCount, 64u);
  for (uint i = 0; i < count; i++) {
    bool own = i >= min(cell.y, 10u);
    LightGPU l = lightAt(f, s, own ? f.lightGridSize.w + i - min(cell.y, 10u) : uint(s.lightIndices[cell.x + i]));
    float3 d = float3(l.position) - p;
    float d2 = dot(d, d), range = l.range;
    if (d2 >= range * range) continue;
    float len = sqrt(d2);
    float3 dir = d / max(len, 1e-3);
    float shape = 1;
    if (l.kind == LIGHT_PANEL) shape = saturate(-dot(float3(l.direction), dir));
    else if (l.kind == LIGHT_SPOT) shape = smoothstep(float(l.size.x), float(l.size.y), -dot(float3(l.direction), dir));
    if (shape <= 0) continue;
    // The map of roofs tells whether walls stand between a lamp and the open air. A random place on the way is enough, because the grid averages over time.
    float open = own ? 1.0 : openToSky(f, s, mix(p, float3(l.position), min(u, 1 - min(1.2 / max(len, 1.3), 0.9))));
    sum += float3(l.color) * (shape * open * rangeWindow(len, range) / (d2 + 0.12) * PI * mix(phaseHG(dot(v, dir), 0.55), 0.08, 0.5));
  }
  return sum;
}

kernel void fillAir(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Effects& x [[buffer(2)]], device const float4* ambient [[buffer(3)]],
                    texture3d<half, access::write> out [[texture(0)]], texture3d<half, access::write> kept [[texture(1)]], texture3d<half> before [[texture(2)]],
                    texture2d<float> map [[texture(3)]], texture3d<half> noise [[texture(4)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  uint slices = min(uint(x.grid.w), 64u);
  float2 uv = (float2(id) + 0.5) * x.gridSize.zw, ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2), j = blueNoise(s, f, id, 0), k = blueNoise(s, f, id, 1);
  float3 middle = viewRay(f, ndc), ray = viewRay(f, ndc + (j - 0.5) * 2 * x.gridSize.zw);
  float len = length(ray), last = 0, through = 1;
  float3 v = ray / len, sum = 0, sky = skyAverage(ambient);
  float mu = dot(v, f.sunDirection.xyz), g = x.airLight.w;
  float phase = mix(phaseHG(mu, g), phaseHG(mu, 0.15), 0.35), snowy = mix(phaseHG(mu, 0.72), phaseHG(mu, 0.0), 0.45);
  bool storm = x.stormShape.z > 0, history = !(f.flags & FRAME_CUT);
  for (uint i = 0; i < slices; i++) {
    float end = sliceDepth(x, float(i)), z = mix(last, end, fract(k.x + float(i) * 0.618034)), step = (end - last) * len;
    float3 p = f.camera.xyz + ray * z;
    float open = openToSky(f, s, p), low = max(p.y, 0.0);
    float haze = mix(x.air.z, x.air.x * exp(-low * x.air.y) + x.air.w * exp(-low * 0.45), open);
    float3 sun = f.sunColor.rgb * PI * sunReaches(x, map, p);
    // Some daylight comes in through windows, but none below the ground: in cellars, and in tunnels, where the ground is the roof.
    float inside = p.y > 2 ? 0.12 : 0.12 * saturate(1 + p.y * 0.5) * (1 - openToSky(f, s, float3(p.x, 2, p.z)));
    float3 light = haze * (sun * x.airLight.rgb * phase + sky * mix(inside, 1.0, open));
    float density = haze;
    if (storm) {
      // What lies behind thick snow is not seen, so it needs no detail.
      bool deep = through < 0.03;
      float d = (deep ? 1.0 : stormDensity(x, noise, p, step < 6)) * open;
      if (d > 0) {
        // Gusts chase through the snow.
        float gust = deep ? 0.5 : noise3(noise, float3(p.xz * 0.045 - f.wind.xy * f.time * 0.16, p.y * 0.07 + f.time * 0.11).xzy).a;
        d *= x.stormShape.y * x.stormShape.z * (0.55 + 0.9 * gust);
        light += d * stormGlow(x, f, p, v, snowy);
        density += d;
      }
    }
    if (density * step > 0.0008 && through > 0.03) light += density * lampsInAir(f, s, p, v, k.y);
    float4 now = float4(light, density);
    if (history) {
      float4 q = f.prevViewProj * float4(f.camera.xyz + middle * sliceDepth(x, float(i) - 0.5), 1);
      float3 w = float3(ndcToUV(q.xy / max(q.w, 1e-3)), (depthSlice(x, q.w) + 1) / x.grid.w);
      if (q.w > 0 && all(w.xy > 0) && all(w.xy < 1) && w.z < 1) now = mix(float4(before.sample(smp, w, level(0))), now, 0.085);
    }
    kept.write(half4(now), uint3(id, i));
    float e = exp(-now.a * step);
    sum += through * now.rgb * (now.a > 1e-6 ? (1 - e) / now.a : step);
    through *= e;
    out.write(half4(float4(sum, through)), uint3(id, i));
    last = end;
  }
}

// MARK: Storm seen from outside

/// Distance and density of the storm between four points of its picture, z: 1 when all four have been marched. Each point counts by how much
/// storm it shows. Where there is none its distance means nothing, and mixed in evenly it would pull the foot of the storm in front of walls.
static inline float3 stormBetween(texture2d<half> color, texture2d<half> shape, float2 uv) {
  constexpr sampler four(filter::nearest, address::clamp_to_edge);
  float2 size = float2(shape.get_width(), shape.get_height()), p = uv * size - 0.5, c = floor(p), t = p - c, at = (c + 1) / size;
  float4 share = float4((1 - t.x) * t.y, t.x * t.y, t.x * (1 - t.y), (1 - t.x) * (1 - t.y)) * (1 - float4(color.gather(four, at, int2(0), component::w)));
  float4 far = float4(shape.gather(four, at, int2(0), component::x)), thick = float4(shape.gather(four, at, int2(0), component::y));
  float sum = share.x + share.y + share.z + share.w, known = min(min(thick.x, thick.y), min(thick.z, thick.w)) >= 0 ? 1 : 0;
  return sum > 1e-4 ? float3(dot(share, far) / sum, max(dot(share, thick) / sum, 0.0), known) : float3(1000, 0, known);
}

/// How far away the farthest thing is in each block of 8 x 8 pixels of the pictures of the storm, along the view axis. `block` is its size in
/// internal pixels.
kernel void stormBlocks(constant FrameUniforms& f [[buffer(0)]], constant float2& block [[buffer(2)]], depth2d<float> depth [[texture(0)]],
                        texture2d<float, access::write> farthest [[texture(1)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler four(coord::pixel, filter::nearest, address::clamp_to_edge);
  uint2 a = uint2(float2(id) * block), b = min(uint2(ceil(float2(id + 1) * block)), uint2(f.renderSize));
  float least = 1;
  for (uint y = a.y; y < b.y; y += 2) for (uint x = a.x; x < b.x; x += 2) {
    float4 d = depth.gather(four, float2(x, y) + 1);
    least = min(least, min(min(d.x, d.y), min(d.z, d.w)));
  }
  farthest.write(viewDepth(f, least), id);
}

/// Marches where the storm can be seen, and a little beyond, so that what a building uncovers has been marched for some frames already. Elsewhere
/// the second value of `shape` is negative.
kernel void marchStorm(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Effects& x [[buffer(2)]], device const float4* ambient [[buffer(3)]],
                       constant uint& first [[buffer(4)]], texture2d<half, access::write> color [[texture(0)]], texture2d<half, access::write> shape [[texture(1)]],
                       texture3d<half> noise [[texture(2)]], texture2d<half> oldColor [[texture(3)]], texture2d<half> oldShape [[texture(4)]],
                       texture2d<float, access::read> farthest [[texture(5)]], uint2 id [[thread_position_in_grid]]) {
  constexpr sampler smp(filter::linear, address::clamp_to_edge);
  float2 size = float2(color.get_width(), color.get_height()), u = blueNoise(s, f, id, 2), w = blueNoise(s, f, id, 4);
  float2 uv = (float2(id) + 0.5) / size, ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2);
  // Every frame takes other samples, and the average over the last frames is what shows.
  float3 middle = normalize(viewRay(f, ndc)), v = normalize(viewRay(f, ndc + (w - 0.5) * 2 / size)), o = f.camera.xyz;
  // The first point that can be storm: behind the circle and below the top.
  float top = x.storm.w * 1.35, a = dot(v.xz, v.xz), b = dot(o.xz - x.storm.xy, v.xz), R = max(x.storm.z - 40, 0.0), c = length_squared(o.xz - x.storm.xy) - R * R;
  float start = c < 0 && a > 1e-6 ? (-b + sqrt(max(0.0, b * b - a * c))) / a : c < 0 ? 1e6 : 0.0, stop = 1e6;
  if (o.y > top) start = v.y < 0 ? max(start, (o.y - top) / -v.y) : 1e6; else if (v.y > 1e-4) stop = (top - o.y) / v.y;
  if (v.y < -1e-4) stop = min(stop, (o.y + 4) / -v.y);
  int2 most = int2(farthest.get_width(), farthest.get_height()) - 1;
  float back = 0;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) back = max(back, farthest.read(uint2(clamp(int2(id / 8) + int2(i, j), int2(0), most))).x);
  // `applyAir` lets things fade out from 9 m before the front of the storm.
  if (back * length(viewRay(f, ndc)) * 1.05 + 10 < start) { color.write(half4(0, 0, 0, 1), id); shape.write(half4(1000, -60, 0, 0), id); return; }
  bool history = !first && !(f.flags & FRAME_CUT);
  // Without earlier frames to average with, the samples of this one have to do.
  int steps = history && oldShape.read(id).g >= 0 ? 18 : 36;
  float reach = start < 4000 ? clamp(stop - start, 0.0, 260 + start * 0.25) : 0;
  float3 sum = 0, L = f.sunDirection.xyz;
  // Snow scatters light so often that it turns nearly white, except near sunset. Its shade is lit by the sky.
  float3 sunlight = mix(f.sunColor.rgb, float3(luminance(f.sunColor.rgb)) * float3(0.95, 1.0, 1.07), 0.65 * smoothstep(0.06, 0.32, L.y));
  float through = 1, front = 0, weight = 0, mu = dot(v, L), phase = mix(phaseHG(mu, 0.72), phaseHG(mu, 0.0), 0.45), last = 0, sigma = x.stormShape.y * x.stormShape.w, dense = 0;
  for (int i = 0; i < steps && reach > 0 && through > 0.015; i++) {
    float e = (float(i) + 1) / steps, at = reach * e * mix(0.45, 1.0, e), dt = at - last, t = start + last + dt * u.x;
    last = at;
    float3 p = o + v * t;
    float d = stormDensity(x, noise, p, true);
    if (d <= 0) continue;
    // Shape from light: how much snow lies towards the sun nearby, and how deep the point is.
    float toward = stormDensity(x, noise, p + L * 16, false) * 0.6 + stormDensity(x, noise, p + L * 44, false) * 0.4;
    float up = stormDensity(x, noise, p + float3(0, 26, 0), false), h = saturate(p.y / x.storm.w);
    float3 sun = sunlight * (exp(-toward * 3.2) * (0.52 + phase * PI * 0.8) + 0.10 * exp(-toward * 0.9));
    float3 sky = max(ambient[0].rgb + ambient[1].rgb * 0.5, 0.0) * float3(0.95, 1.0, 1.06) * mix(0.72, 1.12, h) * mix(1.0, 0.62, up) + x.ground.rgb * 0.06 * (1 - h) + x.city.rgb * mix(1.8, 0.5, h);
    float k = 1 - exp(-d * sigma * dt);
    sum += through * k * (sun * x.stormLight.w * 1.6 + sky) * mix(0.78, 1.22, stormVeil(x, noise, p));
    front += through * k * t; weight += through * k; dense += through * k * d;
    through *= 1 - k;
  }
  // What goes on behind the last sample is storm as well, unless the ray has left it through the top.
  if (reach > 0 && stop - start > reach + 1 && weight > 0) { float rest = saturate((0.5 - through) * 2.2); sum /= max(1 - through, 1e-3); through *= 1 - rest; sum *= 1 - through; }
  float4 now = float4(sum, through);
  float2 form = weight > 0 ? float2(front / weight, dense / weight * sigma) : float2(start < 4000 ? start : 1000.0, 0);
  if (history) {
    float4 q = f.prevViewProj * float4(o + middle * form.x, 1);
    float2 at = ndcToUV(q.xy / max(q.w, 1e-3));
    float3 old = stormBetween(oldColor, oldShape, at);
    if (q.w > 0 && all(at > 0) && all(at < 1) && old.z > 0) {
      now = mix(float4(oldColor.sample(smp, at)), now, 0.09);
      // Distances only mix where both frames saw the storm.
      if (weight > 0) form = old.y > 0 ? mix(old.xy, form, 0.09) : form; else form = old.y > 0 ? old.xy * float2(1, 0.91) : form;
    }
  }
  color.write(half4(now), id);
  shape.write(half4(half(form.x), half(form.y), 0, 0), id);
}

// MARK: Result

/// Optical depth of haze that thins out with height, along a ray between two distances.
static inline float hazeDepth(constant Effects& x, float3 o, float3 v, float from, float to) {
  float k = x.air.y, y = max(o.y + v.y * from, 0.0), a = v.y * (to - from) * k;
  float slope = abs(a) > 1e-3 ? (1 - exp(-clamp(a, -30.0, 60.0))) / a : 1 - a * 0.5;
  return x.air.x * (to - from) * exp(-y * k) * slope;
}

kernel void applyAir(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Effects& x [[buffer(2)]], device const float4* ambient [[buffer(3)]],
                     depth2d<float, access::read> depth [[texture(0)]], texture2d<half, access::read_write> lit [[texture(1)]], texture3d<half> air [[texture(2)]],
                     texture2d<half> scattered [[texture(3)]], texture2d<half> forward [[texture(4)]], texture2d<half> stormColor [[texture(5)]], texture2d<half> stormShape [[texture(6)]],
                     uint2 id [[thread_position_in_grid]]) {
  float d = depth.read(id);
  float2 ndc = pixelNDC(f, float2(id) + 0.5), uv = ndcToUV(ndc), u = blueNoise(s, f, id, 3);
  float3 ray = viewRay(f, ndc), o = f.camera.xyz, c = float3(lit.read(id).rgb);
  float len = length(ray), z = viewDepth(f, d);
  float3 v = ray / len;
  bool open = d <= 0;
  // Beyond the map lies a plain at height 0.
  if (open) z = v.y < -1e-4 ? min(max(o.y, 0.5) / -ray.y, 60000.0) : 60000.0;
  float seen = z;
  if (x.stormShape.w > 0) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float4 w = float4(stormColor.sample(smp, uv));
    if (w.a < 0.999) {
      float2 q = stormBetween(stormColor, stormShape, uv).xy;
      // A wall or a tree that stands in the snow fades out behind its front.
      float all = 1 - w.a, part = open && v.y > -0.02 ? all : min(all, 1 - exp(-max(z * len - q.x + 9, 0.0) * q.y));
      c = c * (1 - part) + w.rgb * (part / max(all, 1e-3));
      seen = mix(z, min(z, q.x / len), saturate(part));
    }
  }
  if (seen > x.grid.y) {
    float t = hazeDepth(x, o, v, x.grid.y * len, seen * len);
    // Haze is outdoor air, so a long tunnel has none.
    if (o.y < 0) t *= 0.5 * (openToSky(f, s, o) + (open ? 1.0 : openToSky(f, s, o + ray * (seen * 0.998))));
    float mu = dot(v, f.sunDirection.xyz);
    float3 far = airColor(x, scattered, forward, normalize(float3(v.x, clamp(v.y, 0.012, 0.3), v.z)));
    float3 thick = skyAverage(ambient) + f.sunColor.rgb * PI * phaseHG(mu, 0.5);
    c = mix(mix(far, thick, saturate(x.weather.x * 3)), c, exp(-t));
  }
  float4 a = airBefore(x, air, uv + (u - 0.5) * x.gridSize.zw, min(seen, x.grid.y) * mix(0.96, 1.04, u.x));
  lit.write(half4(half3(c * a.a + a.rgb), 1), id);
}
