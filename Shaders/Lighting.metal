// Puts together sunlight, bounced light, lamps and reflections for every opaque pixel.

struct Indirect { float3 irradiance; float3 direction; };

/// The ring around the four texels between which a pixel lies.
constant int2 BESIDE[12] = { int2(-1, 0), int2(-1, 1), int2(2, 0), int2(2, 1), int2(0, -1), int2(1, -1), int2(0, 2), int2(1, 2), int2(-1, -1), int2(2, -1), int2(-1, 2), int2(2, 2) };

/// Upsamples the half-size lighting to a pixel, using only neighbours on the same surface.
static inline Indirect gatherIndirect(constant FrameUniforms& f, depth2d<float, access::read> depth, texture2d<half, access::read> material,
                                      texture2d<half, access::read> diffuse, texture2d<half, access::read> direction, uint2 id, float3 n, DepthPlane plane) {
  int2 base = int2(id >> 1), limit = int2(f.renderSize - 1);
  float2 t = float2(id & 1) * 0.5;
  float4 b = float4((1 - t.x) * (1 - t.y), t.x * (1 - t.y), (1 - t.x) * t.y, t.x * t.y) + 0.02;
  Indirect r; r.irradiance = 0; r.direction = 0;
  float total = 0;
  for (int i = 0; i < 4; i++) {
    int2 q = base + int2(i & 1, i >> 1), p = q * 2;
    if (any(p > limit)) continue;
    float w = b[i] * plane.weight(float2(p - int2(id)), depth.read(uint2(p)), 1) * pow(saturate(dot(readGeometricNormal(material, uint2(p)), n)), 6.0) + 1e-6;
    r.irradiance += float3(diffuse.read(uint2(q)).rgb) * w;
    r.direction += float3(direction.read(uint2(q)).rgb) * w;
    total += w;
  }
  // Seen through a fence or between leaves, all four may lie on something else.
  if (total < 0.01) for (int i = 0; i < 12; i++) {
    int2 q = base + BESIDE[i], p = q * 2;
    if (any(q < 0) || any(p > limit)) continue;
    float w = plane.weight(float2(p - int2(id)), depth.read(uint2(p)), 1) * pow(saturate(dot(readGeometricNormal(material, uint2(p)), n)), 6.0);
    r.irradiance += float3(diffuse.read(uint2(q)).rgb) * w;
    r.direction += float3(direction.read(uint2(q)).rgb) * w;
    total += w;
  }
  r.irradiance /= total; r.direction /= total * max(luminance(r.irradiance), 1e-4);
  return r;
}

constant uint BODIES = 16;
/// Feet, shins and trunk of somebody: BodyShade in HFCore.
struct Body { float4 bounds, ends[10]; };
struct Bodies { uint4 count; Body all[BODIES]; };

/// Share of the light from all around that people leave to a surface next to them. The bounced light is far too coarse for a foot on the ground.
static inline float besideBodies(constant Bodies& bodies, float3 p, float3 n) {
  float light = 1;
  for (uint i = 0; i < min(bodies.count.x, BODIES); i++) {
    constant Body& b = bodies.all[i];
    float3 m = p - b.bounds.xyz;
    if (dot(m, m) > sq(b.bounds.w)) continue;
    // It ends softly, otherwise everybody would walk around in a circle that shows on the walls.
    float near = 1 - smoothstep(b.bounds.w * 0.45, b.bounds.w, length(m));
    for (uint k = 0; k < 10; k += 2) {
      float3 a = b.ends[k].xyz, along = b.ends[k + 1].xyz - a, q = p - a;
      float r = b.ends[k].w;
      float3 d = along * saturate(dot(q, along) / max(dot(along, along), 1e-6)) - q;
      float l = max(length(d), 1e-3);
      // A sphere at the nearest point of the limb, which covers more of the sky because it goes on to both sides.
      light *= 1 - near * saturate(1.5 * saturate(dot(n, d) / l) * sq(r / max(l, r)));
    }
  }
  // Stronger than in nature: this shade is what tells the eye that somebody stands on the ground.
  return light * light * sqrt(light);
}

kernel void resolveLighting(constant FrameUniforms& f [[buffer(0)]], constant Scene& s [[buffer(1)]], constant Bodies& bodies [[buffer(2)]],
                            texture2d<half, access::read> albedoGB [[texture(0)]], texture2d<float, access::read> normalGB [[texture(1)]],
                            texture2d<half, access::read> materialGB [[texture(2)]], texture2d<half, access::read> emissiveGB [[texture(3)]],
                            depth2d<float, access::read> depth [[texture(4)]], texture2d<half, access::read> shadow [[texture(5)]],
                            texture2d<half, access::read> diffuse [[texture(6)]], texture2d<half, access::read> direction [[texture(7)]],
                            texture2d<half, access::read> reflection [[texture(8)]], texture2d<half, access::write> out [[texture(9)]],
                            texture2d<half, access::write> reactive [[texture(10)]], uint2 id [[thread_position_in_grid]]) {
  float d = depth.read(id);
  reactive.write(0, id);
  if (d <= 0) { out.write(half4(0, 0, 0, 1), id); return; }
  Surface g = readSurface(albedoGB, normalGB, materialGB, id);
  float3 p = worldPosition(f, id, d), V = normalize(f.camera.xyz - p), N = g.normal, L = f.sunDirection.xyz;
  // Normal maps can point away from the camera at grazing angles.
  float NoV = dot(N, V);
  if (NoV < 0.02) { N = normalize(N + V * (0.02 - NoV)); NoV = 0.02; }
  // Leaves are lit by the normal of their crown, which says little about highlights.
  bool leaf = g.model == SHADE_FOLIAGE;
  if (leaf) { NoV = max(NoV, 0.4); g.roughness = max(g.roughness, 0.55); }
  float3 F0 = mix(float3(0.04), g.baseColor, g.metallic), diffuseColor = g.baseColor * (1 - g.metallic);
  float a = sq(g.roughness);
  float2 ab = environmentBRDF(g.roughness, NoV);
  float3 specularColor = (F0 * ab.x + ab.y) * energyCompensation(F0, ab);

  // Sun
  float visible = float(shadow.read(id).x), NoL = dot(N, L);
  float3 color = float3(emissiveGB.read(id).rgb);
  if (visible > 0) {
    float3 sun = f.sunColor.rgb * visible;
    float lambert = saturate(NoL);
    if (g.model == SHADE_SKIN) lambert = saturate((NoL + 0.18) / 1.18);
    color += diffuseColor * sun * lambert;
    if (leaf) color += g.baseColor * float3(1.15, 1.25, 0.45) * sun * saturate(-NoL * 0.7 + 0.12);
    if (NoL > 0) {
      float3 H = normalize(V + L);
      float wide = max(a, 0.006);
      color += sun * (leaf ? 0.3 : 1.0) * PI * NoL * ggxD(saturate(dot(N, H)), wide) * ggxV(NoV, NoL, wide) * fresnel(F0, dot(V, H)) * energyCompensation(F0, ab);
    }
  }

  // Everything else
  float occlusion = g.occlusion;
  float3 E, D = 0;
  if (f.flags & FRAME_RT_GI) {
    Indirect i = gatherIndirect(f, depth, materialGB, diffuse, direction, id, g.geometricNormal, depthPlane(f, depth, int2(id), int2(f.renderSize), g.geometricNormal));
    E = i.irradiance; D = i.direction;
  } else {
    E = skyIrradiance(f, N) * openToSky(f, s, p, g.geometricNormal) + 0.02 * skyIrradiance(f, float3(0, 1, 0));
    uint2 cell = lightCell(f, s, p);
    for (uint i = 0; i < min(cell.y, 12u); i++) E += lightEstimate(lightAt(f, s, s.lightIndices[cell.x + i]), p, N);
    for (uint i = 0; i < min(f.dynamicLightCount, 64u); i++) E += lightEstimate(lightAt(f, s, f.lightGridSize.w + i), p, N);
  }
  if (!g.moving) E *= besideBodies(bodies, p, g.geometricNormal);
  // Where the light mostly comes from turns the smooth normal's irradiance into that of the bumpy one.
  float focus = 0, len = length(D);
  float3 from = N;
  if (len > 0.05) {
    from = D / len; focus = saturate((len - 0.62) * 2.6);
    E *= clamp(mix(1.0, saturate(dot(from, N)) / max(dot(from, g.geometricNormal), 0.2), saturate(focus + 0.25)), 0.0, 2.0);
  }
  float3 bounced = diffuseColor * E * (leaf ? 1.25 : 1.0);
  color += bounced * mix(float3(occlusion), float3(1), diffuseColor * (1 - occlusion) * 0.8);
  if (g.model == SHADE_CLOTH) color += E * sq(sq(1 - NoV)) * 0.35 * mix(luminance(g.baseColor), 1.0, 0.25) * occlusion;

  half4 mirror = (f.flags & FRAME_RT_REFLECTIONS) ? reflection.read(id) : half4(0);
  float traced = float(mirror.a);
  float3 specular = 0;
  if (traced > 0) specular += float3(mirror.rgb) * specularColor * traced;
  if (traced < 1) {
    float3 H = normalize(V + from), R = reflect(-V, N);
    float3 broad = E * specularColor * mix(0.6, 1.0, saturate(dot(R, g.geometricNormal) + 0.5));
    float w = max(mix(1.0, a, focus), 0.12);
    float3 sharp = E * PI * ggxD(saturate(dot(N, H)), w) * ggxV(NoV, saturate(dot(N, from)), w) * fresnel(F0, dot(V, H));
    specular += mix(broad, sharp, focus) * (1 - traced);
  }
  // Creases of the texture shade highlights too, more so on rough surfaces (Lagarde 2014).
  color += specular * saturate(pow(NoV + occlusion, exp2(-16 * g.roughness - 1)) - 1 + occlusion);
  out.write(half4(half3(min(color, 60000.0)), 1), id);
}

/// Edges move with whatever is nearest around them, so that the upscaler finds their past.
kernel void dilateMotion(constant FrameUniforms& f [[buffer(0)]], depth2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> motion [[texture(1)]],
                         texture2d<float, access::write> out [[texture(2)]], uint2 id [[thread_position_in_grid]]) {
  int2 best = int2(id), size = int2(f.renderSize);
  float nearest = depth.read(id);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    int2 q = clamp(int2(id) + int2(x, y), int2(0), size - 1);
    float d = depth.read(uint2(q));
    if (d > nearest) { nearest = d; best = q; }
  }
  out.write(motion.read(uint2(best)), id);
}
