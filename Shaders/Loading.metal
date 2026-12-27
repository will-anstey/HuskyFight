// One-time work while a world loads.
using namespace raytracing;

kernel void structSizes(device uint* out [[buffer(0)]]) {
  uint i = 0;
  out[i++] = sizeof(FrameUniforms); out[i++] = sizeof(VertexAttributes); out[i++] = sizeof(MeshletGPU); out[i++] = sizeof(LodGPU);
  out[i++] = sizeof(MeshGPU); out[i++] = sizeof(InstanceGPU); out[i++] = sizeof(RTGeometry); out[i++] = sizeof(Material);
  out[i++] = sizeof(LightGPU); out[i++] = sizeof(Scene);
}

/// Average colour of each albedo texture, weighted by coverage.
kernel void measureMaterials(device Material* materials [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  device Material& m = materials[id];
  if (!(m.flags & (1u << 31))) return;
  constexpr sampler smp(filter::linear, mip_filter::nearest, address::repeat);
  float level = max(0.0, float(m.albedo.get_num_mip_levels()) - 5);
  float4 sum = 0;
  for (uint i = 0; i < 256; i++) {
    float4 c = float4(m.albedo.sample(smp, (float2(i & 15, i >> 4) + 0.5) / 16, metal::level(level)));
    sum += float4(c.rgb * c.a, c.a);
  }
  m.averageAlbedo = sum.rgb / max(sum.a, 1e-3) * m.baseColor.rgb;
  m.flags &= ~(1u << 31);
}

struct LeafJob { uint first, count, mesh, geometry; };   // first triangle, how many, whose they are, their row in the geometry table

/// Cuts each triangle of leaves into LEAF_PIECES and shrinks each piece to the area that the picture covers there, around the middle of
/// what is covered. These solid pieces have the outline of the leaves, more or less, and block as much light, and rays never have to come
/// back to the shader for an alpha test, which made them three times slower.
kernel void cutLeaves(device const LeafJob* jobs [[buffer(0)]], constant uint& jobCount [[buffer(1)]], device const MeshGPU* meshes [[buffer(2)]],
                      device const RTGeometry* geometries [[buffer(3)]], device const Material* materials [[buffer(4)]], device packed_float3* out [[buffer(5)]],
                      uint id [[thread_position_in_grid]]) {
  uint triangle = id / LEAF_PIECES, piece = id % LEAF_PIECES, lo = 0, hi = jobCount;
  for (uint i = 0; i < 24 && lo + 1 < hi; i++) { uint middle = (lo + hi) / 2; if (jobs[middle].first <= triangle) lo = middle; else hi = middle; }
  LeafJob j = jobs[lo];
  if (triangle - j.first >= j.count) return;
  device const MeshGPU& mesh = meshes[j.mesh];
  RTGeometry g = geometries[j.geometry];
  device const Material& m = materials[g.material];
  uint first = g.indexStart + (triangle - j.first) * 3;
  uint3 v = uint3(mesh.indices[first], mesh.indices[first + 1], mesh.indices[first + 2]);
  float3 a = mesh.positions[v.x], e1 = float3(mesh.positions[v.y]) - a, e2 = float3(mesh.positions[v.z]) - a;
  // Four rows with 1, 3, 5 and 7 pieces. Every other one stands on its head.
  uint row = piece < 1 ? 0 : piece < 4 ? 1 : piece < 9 ? 2 : 3, k = piece - row * row, i = k / 2;
  float2 p0 = float2(row - i, i) / 4, p1 = p0 + ((k & 1) ? float2(0, 0.25) : float2(0.25, 0)), p2 = p0 + ((k & 1) ? float2(-0.25, 0.25) : float2(0, 0.25));
  float2 middle = 1.0 / 3;
  float share = 1;
  if ((m.flags & MATERIAL_ALPHA_TEST) && (m.flags & MATERIAL_ALBEDO_MAP)) {
    constexpr sampler smp(filter::linear, mip_filter::nearest, address::repeat);
    float2 ua = float2(mesh.attributes[v.x].uv) * m.uvScale, u1 = float2(mesh.attributes[v.y].uv) * m.uvScale - ua, u2 = float2(mesh.attributes[v.z].uv) * m.uvScale - ua;
    float texels = abs(u1.x * u2.y - u1.y * u2.x) * 0.5 / 16 * float(m.albedo.get_width()) * float(m.albedo.get_height()), mip = 0.5 * log2(max(texels / 64, 1.0));
    float2 sum = 0; float covered = 0;
    for (uint n = 0; n < 64; n++) {
      float2 b = fract(float2(0.7548777, 0.5698403) * float(n) + 0.5);
      if (b.x + b.y > 1) b = 1 - b;
      float2 q = p0 + (p1 - p0) * b.x + (p2 - p0) * b.y;
      if (float(m.albedo.sample(smp, ua + u1 * q.x + u2 * q.y, level(mip)).a) * m.baseColor.a >= m.alphaCutoff) { sum += b; covered += 1; }
    }
    share = covered / 64;
    if (covered > 0) middle = sum / covered;
  }
  float3 o = a + e1 * p0.x + e2 * p0.y, f1 = e1 * (p1.x - p0.x) + e2 * (p1.y - p0.y), f2 = e1 * (p2.x - p0.x) + e2 * (p2.y - p0.y);
  float3 center = o + f1 * middle.x + f2 * middle.y, own = (f1 + f2) / 3;
  float s = sqrt(share);
  out[id * 3] = center - own * s; out[id * 3 + 1] = center + (f1 - own) * s; out[id * 3 + 2] = center + (f2 - own) * s;
}

/// Height of the highest roof or ground below the sky, for snow, rain and ambient light. The middle one of 3 x 3 values: that leaves out
/// wires, poles and rails, which keep no snow from the ground.
kernel void bakeOpenSky(constant float4& area [[buffer(0)]], instance_acceleration_structure world [[buffer(1)]],
                        texture2d<float, access::write> out [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
  intersector<instancing> trace;
  trace.assume_geometry_type(geometry_type::triangle);
  float heights[9];
  for (uint i = 0; i < 9; i++) {
    float2 p = area.xy + (float2(id) + float2(i % 3, i / 3) - 0.5) / float2(out.get_width(), out.get_height()) * area.zw;
    auto hit = trace.intersect(ray(float3(p.x, 400, p.y), float3(0, -1, 0), 0, 800), world, MASK_OPAQUE | MASK_GLASS);
    float y = hit.type == intersection_type::none ? -100 : 400 - hit.distance;
    uint k = i;
    for (; k > 0 && heights[k - 1] > y; k--) heights[k] = heights[k - 1];
    heights[k] = y;
  }
  out.write(heights[4], id);
}

struct LightCell { packed_float3 origin; uint light; };

/// Finds out whether light from a lamp comes into a grid cell anywhere. Errs on the side of yes.
/// Only what stands in front of the cell counts. A wall that runs through a cell has a bright side, even if nearly all of the cell lies behind it.
kernel void bakeLightCells(constant float4& cell [[buffer(0)]], instance_acceleration_structure world [[buffer(1)]], device const LightCell* pairs [[buffer(2)]],
                           device const LightGPU* lights [[buffer(3)]], device uchar* visible [[buffer(4)]], uint id [[thread_position_in_grid]]) {
  LightCell c = pairs[id];
  LightGPU l = lights[c.light];
  Random rnd(id);
  intersector<instancing> trace;
  trace.assume_geometry_type(geometry_type::triangle);
  trace.accept_any_intersection(true);
  float3 T = l.tangent, B = cross(float3(l.direction), T), low = float3(c.origin) - cell.xyz * 0.05, high = float3(c.origin) + cell.xyz * 1.05;
  visible[id] = 0;
  for (uint i = 0; i < 16; i++) {
    float3 p = mix(low, high, float3(rnd.next(), rnd.next(), rnd.next()));
    float3 q = float3(l.position) + float3(l.direction) * 0.04;
    if (l.kind == LIGHT_PANEL) { float2 u = rnd.next2() * 2 - 1; q += (T * u.x * l.size.x + B * u.y * l.size.y) * 0.9; }
    float3 d = p - q;
    float len = length(d);
    if (len < 0.3) { visible[id] = 1; return; }
    if (l.kind == LIGHT_PANEL && dot(d, float3(l.direction)) < 0) continue;   // behind the panel
    d /= len;
    float3 near = min((low - q) / d, (high - q) / d);
    float entry = max(near.x, max(near.y, near.z)) - 0.01;
    if (entry < 0.13) { visible[id] = 1; return; }
    if (trace.intersect(ray(q, d, 0.12, entry), world, MASK_OPAQUE).type == intersection_type::none) { visible[id] = 1; return; }
  }
}
