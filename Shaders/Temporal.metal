// Reprojection and edge-aware weights shared by the denoisers. Needs Common.metal.

/// Four history texels and how much each of them can be trusted.
struct Reprojection { int2 base; float4 weights; float total; };

/// Whether a pixel of the previous frame showed the surface through a point. `z` is the distance of the point.
static inline bool sameSurface(constant FrameUniforms& f, depth2d<float, access::read> prevDepth, texture2d<half, access::read> prevMaterial,
                               int2 p, float3 world, float3 normal, float z, bool moving) {
  float d = prevDepth.read(uint2(p));
  if (d <= 0) return false;
  half4 m = prevMaterial.read(uint2(p));
  if (((uint(float(m.y) * 255 + 0.5) & SHADE_MOVING) != 0) != moving) return false;
  float zp = f.prevCamera.w / d;
  if (moving) return abs(zp - z) <= 0.08 * z + 0.05;
  float2 ndc = (float2(p) + 0.5) * f.invPrevRenderSize; ndc = float2(ndc.x * 2 - 1, 1 - ndc.y * 2) - f.prevJitter;
  float3 was = f.prevCamera.xyz + (f.prevRayZ.xyz + ndc.x * f.prevRayX.xyz + ndc.y * f.prevRayY.xyz) * zp;
  return abs(dot(was - world, normal)) <= 0.004 * z + 0.01 && dot(octDecode(float2(m.zw) * 2 - 1), normal) >= 0.8;
}

/// Finds a surface point in the previous frame. A history texel (x, y) belongs to the full-size pixel (x, y) * scale.
/// Texels on another surface get no weight: this is what keeps moving characters from leaving trails.
static inline Reprojection reproject(constant FrameUniforms& f, depth2d<float, access::read> prevDepth, texture2d<half, access::read> prevMaterial,
                                     float2 prevUV, float3 world, float3 normal, float depth, bool moving, int scale) {
  Reprojection r;
  r.weights = 0; r.total = 0; r.base = 0;
  if ((f.flags & FRAME_CUT) || any(prevUV <= 0) || any(prevUV >= 1)) return r;
  float2 q = (prevUV * f.prevRenderSize - 0.5) / float(scale), b = floor(q), t = q - b;
  r.base = int2(b);
  float4 w = float4((1 - t.x) * (1 - t.y), t.x * (1 - t.y), (1 - t.x) * t.y, t.x * t.y);
  int2 limit = int2(f.prevRenderSize);
  float z = viewDepth(f, depth);
  for (int i = 0; i < 4; i++) {
    int2 p = (r.base + int2(i & 1, i >> 1)) * scale;
    if (any(p < 0) || any(p >= limit) || !sameSurface(f, prevDepth, prevMaterial, p, world, normal, z, moving)) w[i] = 0;
  }
  r.total = dot(w, 1);
  r.weights = r.total > 0.02 ? w / r.total : 0;
  if (r.total <= 0.02) r.total = 0;
  return r;
}

template <typename T> static inline vec<T, 4> history(Reprojection r, texture2d<T, access::read> t) {
  vec<T, 4> c = 0;
  for (int i = 0; i < 4; i++) if (r.weights[i] > 0) c += t.read(uint2(r.base + int2(i & 1, i >> 1))) * T(r.weights[i]);
  return c;
}

/// Device depth is linear in screen space on a plane, so its slope predicts the depth of every neighbour on the same surface.
struct DepthPlane {
  float depth; float2 slope;
  float expected(float2 offset) const { return depth + dot(slope, offset); }
  /// 1 on the plane, falling to 0 a few percent of the distance away from it.
  float weight(float2 offset, float other, float strictness) const { return exp(-abs(other - expected(offset)) / (depth * 0.01) * strictness); }
};
/// For leaves, which are too small to have a plane: everything about as far away belongs together.
static inline DepthPlane crownPlane(float depth) { DepthPlane r; r.depth = depth; r.slope = 0; return r; }
constant float CROWN_STRICTNESS = 0.12;

/// The plane through a pixel, from how much deeper the pixels before and after it are, `step` pixels away. The one that fits the normal
/// counts. Through a fence or between leaves neither may belong to the same surface, and then the normal alone has to do. It has eight bits
/// for each axis, which is too little at grazing angles, so everything within that doubt is left to the neighbours.
static inline DepthPlane planeThrough(constant FrameUniforms& f, int2 p, float3 normal, float depth, float2 before, float2 after, float step) {
  float facing = dot(viewRay(f, pixelNDC(f, float2(p) + 0.5)), normal);
  facing = facing < 0 ? min(facing, -0.002) : max(facing, 0.002);
  float2 pixel = 2 * step * f.invRenderSize, tilt = float2(dot(f.rayX.xyz, normal), -dot(f.rayY.xyz, normal)) * pixel / facing;
  float2 doubt = depth * ((pixel * float2(length(f.rayX.xyz), length(f.rayY.xyz)) + abs(tilt)) * 0.03 / abs(facing) + 0.002);
  tilt *= depth;
  float2 best = select(after, before, abs(before - tilt) < abs(after - tilt));
  DepthPlane r;
  r.depth = depth;
  r.slope = select(tilt, best, abs(best - tilt) < doubt) / step;
  return r;
}

static inline DepthPlane depthPlane(constant FrameUniforms& f, depth2d<float, access::read> depth, int2 p, int2 size, float3 normal) {
  float d = depth.read(uint2(p));
  float2 before = float2(p.x > 0 ? d - depth.read(uint2(p - int2(1, 0))) : 1e9, p.y > 0 ? d - depth.read(uint2(p - int2(0, 1))) : 1e9);
  float2 after = float2(p.x < size.x - 1 ? depth.read(uint2(p + int2(1, 0))) - d : 1e9, p.y < size.y - 1 ? depth.read(uint2(p + int2(0, 1))) - d : 1e9);
  return planeThrough(f, p, normal, d, before, after, 1);
}
