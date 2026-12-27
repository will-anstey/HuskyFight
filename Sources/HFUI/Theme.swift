import HFCore
import HFSim
import simd
import SwiftUI

/// An sRGB colour that both the HUD (SIMD4) and the menus (Color) use.
public struct Ink: Sendable, Equatable {
  public var rgb: SIMD3<Float>
  public init(_ hex: UInt32) { rgb = SIMD3(Float(hex >> 16 & 255), Float(hex >> 8 & 255), Float(hex & 255)) / 255 }
  public init(rgb: SIMD3<Float>) { self.rgb = rgb }
  public func callAsFunction(_ alpha: Float = 1) -> SIMD4<Float> { SIMD4(rgb, alpha) }
  public var color: Color { Color(.sRGB, red: Double(rgb.x), green: Double(rgb.y), blue: Double(rgb.z)) }
  public func color(_ alpha: Double) -> Color { color.opacity(alpha) }
  public func mixed(_ o: Ink, _ t: Float) -> Ink { Ink(rgb: rgb + (o.rgb - rgb) * t) }

  /// SkinDef.accent is linear RGB.
  public init(linear c: SIMD3<Float>) {
    func f(_ x: Float) -> Float { x <= 0.0031308 ? x * 12.92 : 1.055 * powf(x, 1 / 2.4) - 0.055 }
    let s = c.clamped(lowerBound: SIMD3(repeating: 0), upperBound: SIMD3(repeating: 1))
    rgb = SIMD3(f(s.x), f(s.y), f(s.z))
  }
}

/// A clear winter night: navy glass, one red, ice blue for armour and cold, amber for warnings.
public enum Theme {
  public static let night = Ink(0x070C16)
  public static let glassTop = Ink(0x17233A)
  public static let glass = Ink(0x0B1322)
  public static let raised = Ink(0x22314C)
  public static let frost = Ink(0xD3E8FF)
  public static let snow = Ink(0xF5F9FE)
  public static let mist = Ink(0xB9C7DA)
  public static let haze = Ink(0x8595AD)
  public static let red = Ink(0xD5152F)
  /// The red for text and thin shapes on dark glass.
  public static let redBright = Ink(0xFF4A5E)
  public static let ice = Ink(0x7FD2FF)
  public static let iceDeep = Ink(0x2E8FD6)
  public static let amber = Ink(0xFFB02E)
  /// Lean of the skate cut, the slanted edge that marks bars, headings and selections: horizontal shift per unit of height.
  public static let lean: Float = 0.27
}

extension Rarity {
  public var title: String {
    switch self {
    case .freshman: "Freshman"
    case .sophomore: "Sophomore"
    case .junior: "Junior"
    case .senior: "Senior"
    case .legend: "Legend"
    }
  }

  public var ink: Ink {
    switch self {
    case .freshman: Ink(0xA9B8CB)
    case .sophomore: Ink(0x3FCB9B)
    case .junior: Ink(0x7391FF)
    case .senior: Ink(0xCB7DF5)
    case .legend: Ink(0xFFD45C)
    }
  }
}

extension CrosshairTint {
  var ink: Ink {
    switch self {
    case .snow: Theme.snow
    case .ice: Theme.ice
    case .amber: Ink(0xFFC24D)
    case .mint: Ink(0x7DFFC0)
    case .rose: Ink(0xFF7DB2)
    }
  }
}
