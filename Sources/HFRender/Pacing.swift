import HFCore
import Metal
import simd

/// Decides from the GPU's times how large the internal picture is, and whether every second picture is an interpolated one.
struct Pacing {
  /// Output pixels per internal pixel along one axis.
  private(set) var factor: Float = 0
  /// Whether real frames take longer than the display's rhythm, so that it needs pictures between them.
  private(set) var interpolates = true
  private var range: ClosedRange<Float> = 1...3, first: Float = 0
  private var recent = SIMD8<Double>(repeating: 0), known = 0
  private var pause = 0, spare = 0, fast = 0, slow = 0

  /// The factors to choose from, around the one from the settings. The textures are made for the lowest.
  static func range(around f: Float) -> ClosedRange<Float> { max(1.4, min(f, 3) * 0.85)...min(3.6, max(f, 1.4) * 1.7) }

  /// Goes back to the start when the settings change.
  /// - Parameter most: what the upscaler can do
  mutating func set(_ f: Float, most: Float) {
    let r = Self.range(around: f), limits = r.lowerBound...max(r.lowerBound, min(r.upperBound, most))
    if f == first, limits == range { return }
    (first, factor, range) = (f, min(f, limits.upperBound), limits)
    (known, pause, spare) = (0, GPU.framesInFlight, 0)
  }

  /// From 0 to 1: how much other work should be put off, because a small internal picture alone does not save enough.
  var thrift: Float {
    let from = first * 1.3
    return factor > from ? min((factor - from) / max(range.upperBound - from, 0.01), 1) : 0
  }

  /// Takes in what a finished frame cost.
  /// - Parameters:
  ///   - total: GPU time of everything between two real frames, in milliseconds
  ///   - extra: the part of it that only interpolation needs
  ///   - rhythm: time between two pictures on the display
  ///   - mayInterpolate: whether the player wants that
  mutating func finished(total: Double, extra: Double, rhythm: Double, mayInterpolate: Bool) {
    // The frames that were under way still had the old size.
    if pause > 0 { pause -= 1; return }
    recent[known % 5] = total
    known += 1
    let budget = rhythm * (mayInterpolate && interpolates ? 2 : 1)
    // Two frames in a row took longer than the display leaves them. From now on every picture is late, so there is no time to make sure.
    let latest = known > 1 ? min(recent[(known - 1) % 5], recent[(known - 2) % 5]) : 0, hurry = latest > budget
    if known < 5, !hurry { return }
    // Otherwise the middle one of five: a single hiccup, often another program's, changes nothing.
    var v = [recent[0], recent[1], recent[2], recent[3], recent[4]]
    v.sort()
    let t = hurry ? latest : v[2]
    if mayInterpolate {
      // It adds latency, so it is only for those who cannot do without.
      let alone = t - extra
      fast = interpolates && alone < rhythm * 0.72 && factor <= first ? fast + 1 : 0
      slow = !interpolates && t > rhythm * 0.93 ? slow + 1 : 0
      if fast > 240 { interpolates = false; fast = 0; restart(); return }
      if slow > 4 { interpolates = true; slow = 0; restart(); return }
    } else { interpolates = true }

    // About half of a frame costs the same at any size: upscaling, the scene for rays, the final pass.
    func ratio(_ goal: Double) -> Double { (goal - 0.45 * t) / (0.55 * t) }
    if t > budget * 0.93 {
      spare = 0
      if !(mayInterpolate && !interpolates) { change(min(max(ratio(budget * 0.86), 0.7), 0.97)) }
    } else if t < budget * 0.78 {
      spare += 1
      // Up slowly, because the clock of the GPU also follows the load.
      if spare > 40 { spare = 25; change(min(max(ratio(budget * 0.86), 1.01), 1.08)) }
    } else { spare = 0 }
  }

  private mutating func change(_ pixels: Double) {
    let f = min(max(factor / Float(pixels.squareRoot()), range.lowerBound), range.upperBound)
    if f == factor { return }
    factor = f
    restart()
  }

  private mutating func restart() { (known, pause) = (0, GPU.framesInFlight) }
}

/// Draws the picture halfway between the last two frames. Both are finished except for the final pass and the HUD. See Between.metal.
/// MetalFX can do this too, but takes 9 ms for it at the size of the built-in display, more than the rest of the frame may cost.
final class BetweenPass {
  private let pipelines: Pipelines

  init(_ shaders: ShaderLibrary) throws { pipelines = try Pipelines(shaders, ["betweenTiles", "betweenSpread", "between"].map { ($0, ["Between"]) }) }

  func encode(_ e: FrameEncoder, _ t: RenderTargets, size: SIMD2<Int>) {
    guard let picture = t.between, let near = t.nearMotion, let far = t.farMotion, let spread = t.spreadMotion else { return }
    let tiles = (size &+ 15) / 16
    e.pass("between")
    e.dispatch(pipelines["betweenTiles"], tiles, textures: [t.depth, t.wideMotion, near, far])
    e.barrier()
    e.dispatch(pipelines["betweenSpread"], tiles, textures: [near, far, spread])
    e.barrier()
    e.dispatch(pipelines["between"], SIMD2(picture.width, picture.height), textures: [t.output, t.previousOutput, t.wideMotion, spread, picture])
    e.barrier()
  }
}
