// Draws a HUDDrawList in one instanced call. Sources/HFRender/HUD/HUDRenderer.swift fills the instances.
//
// Every shape is a quad with an analytic signed distance in pixels. Blending happens in the fragment shader in a
// gamma 2 space, so translucent panels and text edges look the same on an sRGB, a P3 and an extended range (HDR) target.
#include <metal_stdlib>
using namespace metal;

enum HUDKind : uint {
  kindRect = 0, kindGlyph = 1, kindEmoji = 2, kindImage = 3, kindLine = 4, kindArc = 5,
  // Procedural fills, requested as images named "fx/...". Parameters travel in uv.
  kindShadow = 6, kindFade = 7, kindStorm = 8, kindRing = 9, kindCone = 10, kindGlow = 11,
  kindArrow = 12, kindTriangle = 13, kindSlant = 14, kindFlake = 15,
};

struct HUDInstance {
  float2 center;    // pixels
  float2 extent;    // half size of the shape in pixels
  float2 axis;      // cosine and sine of the rotation
  float2 shape;     // corner radius and border width, or ring radius and half width
  float4 uv;        // texture rectangle, or parameters of the kind
  float4 clip;      // min and max in pixels
  half4 top;        // linear RGB, straight alpha
  half4 bottom;
  half4 border;
  uint kind;
  uint texture;
};

struct HUDUniforms {
  float2 toClip;    // 2 / size in pixels
  float white;      // linear value of UI white in the target
  float time;
  float3x3 gamut;   // linear sRGB to the target's primaries
};

struct HUDTexture { texture2d<float> image; };

struct HUDVertex {
  float4 position [[position]];
  float clip [[clip_distance]] [4];
  float2 local [[user(local)]];     // pixels from the centre, before rotation
  float2 uv [[user(uv)]];
  uint instance [[user(instance), flat]];
};

/// The same without the clip distances, which only the rasteriser reads.
struct HUDFragment {
  float2 local [[user(local)]];
  float2 uv [[user(uv)]];
  uint instance [[user(instance), flat]];
};

vertex HUDVertex hud_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                             constant HUDInstance* instances [[buffer(0)]], constant HUDUniforms& u [[buffer(1)]]) {
  constant HUDInstance& i = instances[iid];
  const float2 corner = float2(vid & 1, vid >> 1) * 2 - 1;
  // Room for the antialiased edge. Glyphs are pixel aligned and carry their own padding.
  float margin = (i.kind == kindGlyph || i.kind == kindEmoji) ? 0 : 1;
  if (i.kind == kindShadow) { margin += i.uv.x * 2; }
  const float2 local = corner * (i.extent + margin);
  const float2 p = i.center + float2(local.x * i.axis.x - local.y * i.axis.y, local.x * i.axis.y + local.y * i.axis.x);
  HUDVertex o;
  o.position = float4(p.x * u.toClip.x - 1, 1 - p.y * u.toClip.y, 0, 1);
  o.clip[0] = p.x - i.clip.x;
  o.clip[1] = p.y - i.clip.y;
  o.clip[2] = i.clip.z - p.x;
  o.clip[3] = i.clip.w - p.y;
  o.local = local;
  const float2 t = local / max(i.extent, 1e-4f) * 0.5f + 0.5f;
  o.uv = mix(i.uv.xy, i.uv.zw, t);
  o.instance = iid;
  return o;
}

static inline float coverage(float d) { return saturate(0.5f - d); }

static inline float roundBox(float2 p, float2 b, float r) {
  r = min(r, min(b.x, b.y));
  const float2 q = abs(p) - b + r;
  return min(max(q.x, q.y), 0.0f) + length(max(q, 0.0f)) - r;
}

/// Ring segment, symmetric about the upward axis. n is the cosine and sine of half the opening angle.
static inline float ringSegment(float2 p, float2 n, float r, float halfWidth) {
  p = float2(abs(p.x), -p.y);
  p = float2(p.x * n.x - p.y * n.y, p.x * n.y + p.y * n.x);
  return max(abs(length(p) - r) - halfWidth, length(float2(p.x, max(0.0f, abs(r - p.y) - halfWidth))) * sign(p.x));
}

static inline float polygon(float2 p, constant float2* v, int n) {
  float d = dot(p - v[0], p - v[0]), s = 1;
  for (int i = 0, j = n - 1; i < n; j = i, i++) {
    const float2 e = v[j] - v[i], w = p - v[i];
    const float2 b = w - e * saturate(dot(w, e) / dot(e, e));
    d = min(d, dot(b, b));
    const bool3 c = bool3(p.y >= v[i].y, p.y < v[j].y, e.x * w.y > e.y * w.x);
    if (all(c) || all(not(c))) { s = -s; }
  }
  return s * sqrt(d);
}

constant float2 arrowShape[4] = {{0, -0.94}, {0.74, 0.86}, {0, 0.46}, {-0.74, 0.86}};
constant float2 triangleShape[3] = {{0, -1}, {1, 1}, {-1, 1}};

static inline float hash21(float2 p) {
  p = fract(p * float2(123.34f, 456.21f));
  p += dot(p, p + 45.32f);
  return fract(p.x * p.y);
}

static inline float valueNoise(float2 p) {
  const float2 i = floor(p), f = fract(p), u = f * f * (3 - 2 * f);
  return mix(mix(hash21(i), hash21(i + float2(1, 0)), u.x), mix(hash21(i + float2(0, 1)), hash21(i + 1), u.x), u.y);
}

fragment float4 hud_fragment(HUDFragment in [[stage_in]], float4 target [[color(0)]],
                             constant HUDInstance* instances [[buffer(0)]], constant HUDUniforms& u [[buffer(1)]],
                             constant HUDTexture* images [[buffer(2)]],
                             texture2d<float> glyphs [[texture(0)]], texture2d<float> emoji [[texture(1)]]) {
  constexpr sampler nearest(coord::pixel, filter::linear, address::clamp_to_edge);
  constexpr sampler trilinear(filter::linear, mip_filter::linear, address::clamp_to_edge, max_anisotropy(4));
  constant HUDInstance& i = instances[in.instance];
  const float2 p = in.local, b = i.extent;
  float3 color = float3(i.top.rgb);
  float alpha = i.top.a;

  switch (i.kind) {
  case kindGlyph:
    alpha *= glyphs.sample(nearest, in.uv).r;
    break;
  case kindEmoji: {
    const float4 t = emoji.sample(nearest, in.uv);
    color = t.rgb / max(t.a, 1e-3f);
    alpha *= t.a;
    break;
  }
  case kindRect: {
    const float g = saturate(p.y / (2 * b.y) + 0.5f);
    const float4 fill = mix(float4(i.top), float4(i.bottom), g);
    const float d = roundBox(p, b, i.shape.x);
    const float edge = i.shape.y > 0 ? coverage(-(d + i.shape.y)) * i.border.a : 0;
    alpha = fill.a + edge * (1 - fill.a);
    color = mix(fill.rgb, float3(i.border.rgb), alpha > 0 ? edge / alpha : 0);
    alpha *= coverage(d);
    break;
  }
  case kindImage: {
    // Premultiplied in the texture so that mipmaps do not bleed.
    const float4 t = images[i.texture].image.sample(trilinear, in.uv, bias(-0.35f));
    color *= t.rgb / max(t.a, 1e-3f);
    // Nothing beyond the edges of the picture, which the minimap reaches at the border of the campus.
    const float2 inside = min(in.uv, 1 - in.uv) / max(fwidth(in.uv), 1e-6f);
    alpha *= t.a * coverage(roundBox(p, b, i.shape.x)) * saturate(min(inside.x, inside.y) + 0.5f);
    break;
  }
  case kindLine:
    alpha *= coverage(roundBox(p, b, i.shape.x));
    break;
  case kindArc:
    alpha *= i.uv.w > 0 ? coverage(abs(length(p) - i.shape.x) - i.shape.y) : coverage(ringSegment(p, i.uv.xy, i.shape.x, i.shape.y));
    break;
  case kindShadow: {
    const float t = saturate(0.5f - roundBox(p, b, i.shape.x) / (3 * i.uv.x));
    alpha *= t * t * (3 - 2 * t);
    break;
  }
  case kindFade: {
    // Solid in the middle. uv holds the share of the size that the left, right, top and bottom fades take.
    const float2 q = p / (2 * b) + 0.5f;
    const float4 t = smoothstep(0, max(i.uv, 1e-4f), float4(q.x, 1 - q.x, q.y, 1 - q.y));
    alpha *= t.x * t.y * (i.uv.z > 0 ? t.z : 1) * (i.uv.w > 0 ? t.w : 1) * coverage(abs(p.y) - b.y);
    break;
  }
  case kindStorm: {
    // Everything outside a circle, inside a rounded mask: drifting snow with a bright front.
    const float2 q = p - i.uv.xy;
    const float d = length(q) - i.uv.z;
    if (d < -1.5f * i.uv.w - 1) { return target; }
    const float2 w = p / max(i.uv.w, 1e-3f);
    const float drift = valueNoise(w * float2(0.055f, 0.16f) + float2(u.time * 0.9f, w.x * 0.02f));
    const float body = coverage(-d), snow = drift * drift;
    const float front = saturate(exp(-max(d, 0.0f) / (7 * i.uv.w)) * body * 0.6f + coverage(abs(d) - 0.9f * i.uv.w));
    // Dim and cold inside the storm, so that white labels stay readable on it.
    color *= mix(0.07f + 0.17f * snow, 1.0f, front);
    alpha *= saturate(body * (0.62f + 0.12f * snow) + front) * coverage(roundBox(p, b, i.shape.x));
    break;
  }
  case kindRing: {
    const float d = abs(length(p - i.uv.xy) - i.uv.z) - i.uv.w;
    alpha *= coverage(d) * coverage(roundBox(p, b, i.shape.x));
    break;
  }
  case kindCone: {
    const float r = length(p) / b.x;
    const float side = abs(p.x) * i.uv.x + p.y * i.uv.y;   // distance outside the opening angle
    alpha *= coverage(side) * saturate(1 - r) * saturate(1.6f - r) * step(p.y, 1.0f);
    break;
  }
  case kindGlow: {
    const float t = saturate(1 - length(p / b));
    alpha *= t * t * (3 - 2 * t);
    break;
  }
  case kindArrow:
    alpha *= coverage(polygon(p / b, arrowShape, 4) * min(b.x, b.y) - i.shape.x);
    break;
  case kindTriangle:
    alpha *= coverage(polygon(p / b, triangleShape, 3) * min(b.x, b.y) - i.shape.x);
    break;
  case kindSlant: {
    // Parallelogram, leaning like a skate cut. uv.x is the horizontal lean across the full height, in pixels.
    const float lean = i.uv.x;
    const float s = 2 * b.y / length(float2(lean, 2 * b.y));
    const float d = max(abs(p.y) - b.y, (abs(p.x + lean * p.y / (2 * b.y)) - (b.x - abs(lean) * 0.5f)) * s);
    color *= mix(1.0f, i.uv.y, saturate(p.y / (2 * b.y) + 0.5f));
    alpha *= coverage(d);
    break;
  }
  case kindFlake: {
    // Six-armed snow crystal.
    float2 q = p / b.x;
    const float seg = M_PI_F / 3;
    const float a = atan2(q.x, -q.y);
    const float m = a - seg * round(a / seg);
    const float r = length(q);
    q = float2(abs(sin(m)) * r, cos(m) * r);
    const float w = i.uv.x;
    float d = max(q.x - w, q.y - 0.96f);
    const float2 n = normalize(float2(1, -1.05f));
    for (float y : {0.40f, 0.68f}) {
      const float2 t = q - float2(0, y);
      const float len = y < 0.5f ? 0.40f : 0.28f;
      const float along = dot(t, float2(0.69f, 0.724f));
      d = min(d, max(abs(dot(t, n)) - w * 0.92f, max(-along, along - len)));
    }
    alpha *= coverage(d * b.x);
    break;
  }
  default: break;
  }

  // Gamma 2 blending is close to what AppKit does in sRGB and stays defined above 1.
  const float3 src = sqrt(max(u.gamut * color * u.white, 0.0f));
  const float3 dst = sqrt(max(target.rgb, 0.0f));
  const float3 r = mix(dst, src, saturate(alpha));
  return float4(r * r, target.a);
}
