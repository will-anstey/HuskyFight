// Shows intermediate images. The order matches DebugView in Renderer.swift.

/// White where both neighbours in a row or in a column belong to one plane and the pixel itself does not, without being in front of it: a gap
/// between two pieces of the same wall. Bars and grids that are a pixel apart count as well.
static inline float loneGap(constant FrameUniforms& f, depth2d<float, access::read> depth, texture2d<half, access::read> material, uint2 id) {
  int2 p = int2(id), size = int2(f.renderSize);
  float d = depth.read(id);
  for (int i = 0; i < 2; i++) {
    int2 o = i == 0 ? int2(1, 0) : int2(0, 1), a = p - o, b = p + o;
    if (any(a < 0) || any(b >= size)) continue;
    float da = depth.read(uint2(a)), db = depth.read(uint2(b));
    if (da <= 0 || db <= 0) continue;
    half4 ma = material.read(uint2(a)), mb = material.read(uint2(b));
    uint kinds = uint(float(ma.y) * 255 + 0.5) | uint(float(mb.y) * 255 + 0.5);
    if (kinds & (SHADE_MOVING | 7)) continue;
    float3 n = octDecode(float2(ma.zw) * 2 - 1), A = worldPosition(f, uint2(a), da), B = worldPosition(f, uint2(b), db);
    if (dot(n, octDecode(float2(mb.zw) * 2 - 1)) < 0.995 || abs(dot(B - A, n)) > 0.003 + 0.02 * distance(A, B)) continue;
    // Either something behind the surface, or the end of one of the pieces, which faces another way.
    float z = viewDepth(f, 0.5 * (da + db)), behind = viewDepth(f, max(d, 1e-6)) - z, step = 0.0005 * z + 0.0015;
    if (behind > step || (behind > -step && dot(n, octDecode(float2(material.read(id).zw) * 2 - 1)) < 0.9)) return 1;
  }
  return 0;
}

kernel void debugView(constant FrameUniforms& f [[buffer(0)]], constant uint& view [[buffer(2)]], texture2d<half, access::read> albedo [[texture(0)]],
                      texture2d<float, access::read> normal [[texture(1)]], texture2d<half, access::read> material [[texture(2)]], texture2d<half, access::read> emissive [[texture(3)]],
                      texture2d<float, access::read> motion [[texture(4)]], depth2d<float, access::read> depth [[texture(5)]], texture2d<half, access::read> shadow [[texture(6)]],
                      texture2d<half, access::read> diffuse [[texture(7)]], texture2d<half, access::read> direction [[texture(8)]], texture2d<half, access::read> reflection [[texture(9)]],
                      texture2d<half, access::read> glass [[texture(10)]], depth2d<float, access::read> glassDepth [[texture(11)]], texture2d<float, access::read> pyramid [[texture(12)]],
                      texture2d<float, access::read> exposure [[texture(13)]], texture2d<half, access::write> out [[texture(14)]], uint2 id [[thread_position_in_grid]]) {
  float d = depth.read(id), e = exposure.read(uint2(0)).x;
  Surface s = readSurface(albedo, normal, material, id);
  float3 c = 0;
  bool scene = false;   // already in scene units
  switch (view) {
    case 0: c = s.baseColor; break;
    case 1: c = s.normal * 0.5 + 0.5; break;
    case 2: c = s.geometricNormal * 0.5 + 0.5; break;
    case 3: c = s.roughness; break;
    case 4: c = s.metallic; break;
    case 5: c = s.occlusion; break;
    case 6: c = float3(emissive.read(id).rgb); scene = true; break;
    case 7: c = float3(motion.read(id).xy * f.renderSize * 0.1 + 0.5, 0.5); break;
    case 8: c = saturate(1 / (1 + viewDepth(f, d) * 0.05)); break;
    case 9: c = float(shadow.read(id).x); break;
    case 10: c = float3(diffuse.read(id / 2).rgb); scene = true; break;
    case 11: c = float3(direction.read(id / 2).rgb) / max(luminance(float3(diffuse.read(id / 2).rgb)), 1e-4) * 0.5 + 0.5; break;
    case 12: c = float3(reflection.read(id).rgb); scene = true; break;
    case 13: c = glassDepth.read(id) > 0 ? float3(glass.read(id).rgb) : 0; break;
    case 14: c = s.moving ? float3(1, 0.3, 0.1) : float3(0.1); break;
    case 16: c = loneGap(f, depth, material, id); break;
    case 15: c = sqrt(pyramid.read(uint2(float2(id) * f.invRenderSize * float2(1024, 512)), 0).r * 4); break;
  }
  if (d <= 0 && view != 7 && view != 13 && view != 15 && view != 16) c = 0;
  out.write(half4(half3(scene ? c : c / e * 0.72), 1), id);
}
