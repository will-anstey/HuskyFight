import CoreText
import Foundation
import HFCore

/// Measures HUD text. The fonts must match Sources/HFRender/HUD/HUDTypeface.swift; `hf-hud --check` compares the two.
/// Used from one thread at a time, like the layout that owns it.
public final class HUDText {
  private struct Key: Hashable { var string: String; var font: UInt8; var size: Float }
  private var widths: [Key: Float] = [:]
  private var fonts: [UInt32: CTFont] = [:]
  public init() {}

  public func width(_ s: String, _ size: Float, _ font: HUDFont) -> Float {
    let k = Key(string: s, font: font.rawValue, size: size)
    if let w = widths[k] { return w }
    if widths.count > 4000 { widths.removeAll(keepingCapacity: true) }
    let id = UInt32(font.rawValue) << 24 | UInt32(size * 32)
    let f: CTFont
    if let c = fonts[id] { f = c } else { f = Self.font(font, size: size); fonts[id] = f }
    let t = Self.tracking(font, size: size)
    var a: [NSAttributedString.Key: Any] = [NSAttributedString.Key(kCTFontAttributeName as String): f]
    if t != 0 { a[NSAttributedString.Key(kCTTrackingAttributeName as String)] = CGFloat(t) }
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: s, attributes: a))
    let w = max(0, Float(CTLineGetTypographicBounds(line, nil, nil, nil)) - t)
    widths[k] = w
    return w
  }

  /// Shortens with an ellipsis until the text fits.
  public func fitted(_ s: String, _ size: Float, _ font: HUDFont, _ limit: Float) -> String {
    if width(s, size, font) <= limit { return s }
    var t = s
    while t.count > 1 {
      t.removeLast()
      let c = t.trimmingCharacters(in: .whitespaces) + "…"
      if width(c, size, font) <= limit { return c }
    }
    return "…"
  }

  static func font(_ f: HUDFont, size: Float) -> CTFont {
    let s = CGFloat(size)
    if f == .mono { return make(CTFontCreateUIFontForLanguage(.userFixedPitch, s, nil)!, 0.23, 0, s) }
    let base = CTFontCreateUIFontForLanguage(.system, s, nil)!
    switch f {
    case .regular: return make(base, 0, 0, s)
    case .medium: return make(base, 0.23, 0, s)
    case .bold: return make(base, 0.4, size <= 11.5 ? 0.2 : 0, s)
    case .heavy: return make(base, 0.62, -0.2, s)
    case .mono: return base
    }
  }

  static func tracking(_ f: HUDFont, size: Float) -> Float { f == .bold && size <= 11.5 ? size * 0.05 : f == .heavy ? size * 0.012 : 0 }

  static func make(_ base: CTFont, _ weight: CGFloat, _ width: CGFloat, _ size: CGFloat) -> CTFont {
    let a: [CFString: Any] = [
      kCTFontTraitsAttribute: [kCTFontWeightTrait: weight, kCTFontWidthTrait: width],
      kCTFontFeatureSettingsAttribute: [[kCTFontFeatureTypeIdentifierKey: kNumberSpacingType, kCTFontFeatureSelectorIdentifierKey: kMonospacedNumbersSelector]],
    ]
    return CTFontCreateWithFontDescriptor(CTFontDescriptorCreateCopyWithAttributes(CTFontCopyFontDescriptor(base), a as CFDictionary), size, nil)
  }
}
