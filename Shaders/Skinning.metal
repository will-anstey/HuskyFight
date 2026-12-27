// Poses characters in world space before anything is drawn, as they are now and as they were in the previous frame.

struct SkinConstants {
  device const packed_float3* positions;
  device const VertexAttributes* attributes;
  device const uchar4* influences;        // four joints, then four weights, for each vertex
  device const float4* palette;           // three rows for each joint
  device const float4* prevPalette;
  device packed_float3* outPositions;
  device packed_float3* outPrevPositions;
  device uint2* outFrames;
  uint first, count, pad0, pad1;
};

kernel void skinVertices(constant SkinConstants& c [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  uint v = c.first + id;
  uchar4 joint = c.influences[v * 2];
  float4 weight = float4(c.influences[v * 2 + 1]);
  weight /= max(dot(weight, float4(1)), 1.0);
  float4 r0 = 0, r1 = 0, r2 = 0, q0 = 0, q1 = 0, q2 = 0;
  for (uint i = 0; i < 4; i++) {
    if (weight[i] <= 0) continue;
    uint k = uint(joint[i]) * 3;
    r0 += c.palette[k] * weight[i]; r1 += c.palette[k + 1] * weight[i]; r2 += c.palette[k + 2] * weight[i];
    q0 += c.prevPalette[k] * weight[i]; q1 += c.prevPalette[k + 1] * weight[i]; q2 += c.prevPalette[k + 2] * weight[i];
  }
  float4 p = float4(float3(c.positions[v]), 1);
  c.outPositions[id] = float3(dot(r0, p), dot(r1, p), dot(r2, p));
  c.outPrevPositions[id] = float3(dot(q0, p), dot(q1, p), dot(q2, p));
  VertexAttributes a = c.attributes[v];
  float3 n = unpackNormal(a.normal);
  float4 t = unpackTangent(a.tangent);
  n = normalize(float3(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n)) + 1e-9);
  t.xyz = normalize(float3(dot(r0.xyz, t.xyz), dot(r1.xyz, t.xyz), dot(r2.xyz, t.xyz)) + 1e-9);
  c.outFrames[id] = uint2(pack_float_to_snorm2x16(octEncode(n)), packTangent(t.xyz, t.w < 0));
}
