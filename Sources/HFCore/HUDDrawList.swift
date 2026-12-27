import Foundation
import simd

public enum HUDFont: UInt8, Sendable { case regular, medium, bold, heavy, mono }
public enum HUDAlign: UInt8, Sendable { case left, center, right }

/// Immediate-mode 2D commands in points, origin at the top left. Drawn at native resolution after upscaling.
public struct HUDDrawList: Sendable {
  public enum Command: Sendable {
    /// Rounded rectangle with a vertical gradient and an optional border.
    case rect(min: SIMD2<Float>, max: SIMD2<Float>, radius: Float, top: SIMD4<Float>, bottom: SIMD4<Float>, border: Float, borderColor: SIMD4<Float>)
    case text(String, at: SIMD2<Float>, size: Float, font: HUDFont, align: HUDAlign, color: SIMD4<Float>, shadow: Float)
    /// Named image from Assets/ui, tinted. rotation is in radians about the centre.
    case image(String, min: SIMD2<Float>, max: SIMD2<Float>, uvMin: SIMD2<Float>, uvMax: SIMD2<Float>, rotation: Float, radius: Float, tint: SIMD4<Float>)
    case line(SIMD2<Float>, SIMD2<Float>, width: Float, color: SIMD4<Float>)
    /// Ring segment. Angles are clockwise from the top.
    case arc(center: SIMD2<Float>, radius: Float, width: Float, start: Float, end: Float, color: SIMD4<Float>)
    case pushClip(min: SIMD2<Float>, max: SIMD2<Float>)
    case popClip
  }

  public var commands: [Command] = []
  /// Logical size of the screen in points.
  public var size = SIMD2<Float>(1512, 982)
  public init() {}

  public mutating func rect(_ min: SIMD2<Float>, _ max: SIMD2<Float>, radius: Float = 0, color: SIMD4<Float>, bottom: SIMD4<Float>? = nil,
                            border: Float = 0, borderColor: SIMD4<Float> = SIMD4(1, 1, 1, 1)) {
    commands.append(.rect(min: min, max: max, radius: radius, top: color, bottom: bottom ?? color, border: border, borderColor: borderColor))
  }

  public mutating func text(_ s: String, _ at: SIMD2<Float>, size: Float, font: HUDFont = .medium, align: HUDAlign = .left,
                            color: SIMD4<Float> = SIMD4(1, 1, 1, 1), shadow: Float = 0.5) {
    commands.append(.text(s, at: at, size: size, font: font, align: align, color: color, shadow: shadow))
  }

  public mutating func image(_ name: String, _ min: SIMD2<Float>, _ max: SIMD2<Float>, uvMin: SIMD2<Float> = SIMD2(0, 0),
                             uvMax: SIMD2<Float> = SIMD2(1, 1), rotation: Float = 0, radius: Float = 0, tint: SIMD4<Float> = SIMD4(1, 1, 1, 1)) {
    commands.append(.image(name, min: min, max: max, uvMin: uvMin, uvMax: uvMax, rotation: rotation, radius: radius, tint: tint))
  }

  public mutating func line(_ a: SIMD2<Float>, _ b: SIMD2<Float>, width: Float = 1, color: SIMD4<Float>) {
    commands.append(.line(a, b, width: width, color: color))
  }

  public mutating func arc(_ center: SIMD2<Float>, radius: Float, width: Float, start: Float, end: Float, color: SIMD4<Float>) {
    commands.append(.arc(center: center, radius: radius, width: width, start: start, end: end, color: color))
  }
}
