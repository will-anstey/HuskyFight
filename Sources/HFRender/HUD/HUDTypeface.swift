import CoreText
import Foundation
import HFCore

/// The fonts behind `HUDFont`. HFUI measures text with the same rules (Sources/HFUI/HUD/HUDText.swift), and
/// `hf-hud --check` compares the two.
enum HUDTypeface {
  /// Small bold text is set wide and slightly tracked, for labels in capitals.
  static let labelSize: Float = 11.5

  static func font(_ f: HUDFont, size: Float) -> CTFont {
    let s = CGFloat(size)
    if f == .mono {
      return feature(CTFontCreateUIFontForLanguage(.userFixedPitch, s, nil)!, weight: 0.23, width: 0, size: s)
    }
    let base = CTFontCreateUIFontForLanguage(.system, s, nil)!
    switch f {
    case .regular: return feature(base, weight: 0, width: 0, size: s)
    case .medium: return feature(base, weight: 0.23, width: 0, size: s)
    case .bold: return feature(base, weight: 0.4, width: size <= labelSize ? 0.2 : 0, size: s)
    case .heavy: return feature(base, weight: 0.62, width: -0.2, size: s)
    case .mono: return base
    }
  }

  static func tracking(_ f: HUDFont, size: Float) -> Float { f == .bold && size <= labelSize ? size * 0.05 : f == .heavy ? size * 0.012 : 0 }

  /// Figures share one width, so that timers and counters do not wobble.
  private static func feature(_ base: CTFont, weight: CGFloat, width: CGFloat, size: CGFloat) -> CTFont {
    let attributes: [CFString: Any] = [
      kCTFontTraitsAttribute: [kCTFontWeightTrait: weight, kCTFontWidthTrait: width],
      kCTFontFeatureSettingsAttribute: [[kCTFontFeatureTypeIdentifierKey: kNumberSpacingType, kCTFontFeatureSelectorIdentifierKey: kMonospacedNumbersSelector]],
    ]
    return CTFontCreateWithFontDescriptor(CTFontDescriptorCreateCopyWithAttributes(CTFontCopyFontDescriptor(base), attributes as CFDictionary), size, nil)
  }

  static func line(_ s: String, font: CTFont, tracking: Float) -> CTLine {
    var a: [NSAttributedString.Key: Any] = [NSAttributedString.Key(kCTFontAttributeName as String): font]
    if tracking != 0 { a[NSAttributedString.Key(kCTTrackingAttributeName as String)] = CGFloat(tracking) }
    return CTLineCreateWithAttributedString(NSAttributedString(string: s, attributes: a))
  }
}
