// The look of the final image. Shared by the full-screen pass and by the particles that are drawn over it. Needs EffectsCommon.
// The struct is mirrored by FinishConstants in Sources/HFRender/Effects/FinishPass.swift.

struct Finish {
  float4 tone;                     // brightest value of the display relative to its white, start of the shoulder, factor on the exposure, contrast
  float4 balance;                  // white balance, w: saturation
  float4 shadows, lights;          // tints of the dark and of the bright parts, w: share of bloom, natural vignette
  float4 screen;                   // damage, frost, blur, fade
  float4 gamutX, gamutY, gamutZ;   // rows of the matrix from linear sRGB to the display's primaries, w: dither, time, aspect
  float4 size;                     // pixels, 1 / pixels
};

/// Exposed radiance to light of the display, 1 is its white. Straight up to a long shoulder that ends at the peak, so mid-tones look the
/// same on every display, only highlights use its extra range, and clouds and snow in the sun keep their shapes. Bright colours lose some
/// colour instead of clipping.
static inline float3 finishColor(constant Finish& k, float3 c) {
  c = max(c * k.balance.rgb, 0.0);
  float l = luminance(c);
  c = max(mix(float3(l), c, k.balance.w), 1e-6);
  c = 0.18 * exp2(log2(c / 0.18) * k.tone.w);
  c *= mix(k.shadows.rgb, k.lights.rgb, l / (l + 0.4));
  float start = k.tone.y, room = k.tone.x - start, p = max3(c);
  if (p <= start) return c;
  float q = start + room * (1 - 1 / sq(1 + (p - start) / (2 * room)));
  c *= q / p;
  return mix(c, float3(q), 1 - 1 / (0.10 * (p - q) + 1));
}

/// Converts to the primaries of the display and hides the steps of its encoding in noise.
static inline float3 finishOutput(constant Finish& k, float3 c, float noise) {
  c = float3(dot(k.gamutX.xyz, c), dot(k.gamutY.xyz, c), dot(k.gamutZ.xyz, c));
  float3 g = sqrt(max(c, 0.0)) + noise * k.gamutX.w;
  return g * abs(g);
}
