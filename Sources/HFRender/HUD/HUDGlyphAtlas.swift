import Accelerate
import CoreGraphics
import CoreText
import Foundation
import HFCore
import Metal
import simd

/// A glyph placed relative to the text origin (left end of the baseline), in pixels.
struct HUDGlyphQuad {
  var offset: SIMD2<Float>
  var extent: SIMD2<Float>
  var uv: SIMD4<Float>
  var emoji: Bool
}

/// One string in one font and size. Holds the resolved quads for each quarter-pixel phase.
final class HUDShapedText {
  struct Glyph { var font: Int; var id: CGGlyph; var x: Float; var y: Float }
  let glyphs: [Glyph]
  /// Advance in points.
  let width: Float
  var sharp: [[HUDGlyphQuad]?] = [nil, nil, nil, nil]
  var soft: [HUDGlyphQuad]?
  var lastUsed: UInt64 = 0
  init(glyphs: [Glyph], width: Float) { self.glyphs = glyphs; self.width = width }
}

/// CoreText shaping and rasterisation at the exact output size, cached in one coverage texture and one colour texture.
/// Not thread safe: the renderer uses it from the thread that encodes frames.
final class HUDGlyphAtlas {
  private struct TextKey: Hashable { var string: String; var font: UInt8; var size: UInt16 }
  private struct GlyphKey: Hashable { var bits: UInt64 }
  /// Place in the atlas and offset from the glyph origin, in texels. `down` is how many output pixels one texel covers.
  private struct Slot {
    var x = 0, y = 0, w = 0, h = 0, left = 0, top = 0, down = 1
  }

  private struct Shelves {
    struct Shelf { var y: Int, height: Int, x: Int }
    var size: Int
    var shelves: [Shelf] = []
    var bottom = 0

    mutating func allocate(_ w: Int, _ h: Int) -> (Int, Int)? {
      if w > size || h > size { return nil }
      var best = -1
      for (i, s) in shelves.enumerated() where s.height >= h && s.x + w <= size && s.height <= h + h / 3 + 4 {
        if best < 0 || s.height < shelves[best].height { best = i }
      }
      if best < 0 {
        // Some headroom, so that round letters fit on the shelf of the flat ones.
        let height = min(size, (h + h / 8 + 3) & ~3)
        guard bottom + height <= size else { return nil }
        shelves.append(Shelf(y: bottom, height: height, x: 0))
        bottom += height
        best = shelves.count - 1
      }
      defer { shelves[best].x += w }
      return (shelves[best].x, shelves[best].y)
    }
  }

  private let device: any MTLDevice
  private(set) var coverage: any MTLTexture
  private(set) var color: any MTLTexture
  /// Called with textures that are no longer used by new frames, and with their replacements.
  var onReplace: ((_ old: [any MTLTexture], _ new: [any MTLTexture]) -> Void)?

  private var coverageShelves: Shelves
  private var colorShelves: Shelves
  private var fonts: [CTFont] = []
  private var fontIndex: [CTFont: Int] = [:]
  private var fontIsColor: [Bool] = []
  private var texts: [TextKey: HUDShapedText] = [:]
  private var slots: [GlyphKey: Slot] = [:]
  private var baseFonts: [UInt32: CTFont] = [:]
  private var scale: Float = 0
  private var frame: UInt64 = 0
  /// A glyph did not fit into the frame that is being built.
  private var overflowed = false
  private var usedBefore = 0

  init(device: any MTLDevice, size: Int = 2048) throws {
    self.device = device
    coverage = try Self.texture(device, size, .r8Unorm, "HUD glyphs")
    color = try Self.texture(device, 512, .rgba8Unorm_srgb, "HUD emoji")
    coverageShelves = Shelves(size: size)
    colorShelves = Shelves(size: 512)
  }

  private static func texture(_ device: any MTLDevice, _ size: Int, _ format: MTLPixelFormat, _ label: String) throws -> any MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size, height: size, mipmapped: false)
    d.usage = .shaderRead
    d.storageMode = .shared
    guard let t = device.makeTexture(descriptor: d) else { throw HUDRenderer.Failure.resource(label) }
    t.label = label
    return t
  }

  /// Glyph quads are in pixels for this many pixels per point. A change drops the cache.
  func beginFrame(scale s: Float) {
    frame += 1
    if s != scale { scale = s; reset(grow: false) }
    if texts.count > 3000 { texts = texts.filter { frame - $0.value.lastUsed < 240 } }
    usedBefore = coverageShelves.bottom
  }

  /// Call after building a frame. If glyphs were missing, this makes room and returns true: the frame has to be built again.
  func makeRoom() -> Bool {
    guard overflowed else { return false }
    overflowed = false
    // Mostly glyphs of earlier frames: starting afresh is enough. Otherwise this frame alone needs more space.
    let stale = usedBefore > coverageShelves.size / 2
    guard stale || coverageShelves.size < 8192 else { return false }
    reset(grow: !stale)
    usedBefore = 0
    return true
  }

  /// Frames in flight may still read the old texture, so a new one takes its place.
  private func reset(grow: Bool) {
    slots.removeAll(keepingCapacity: true)
    texts.removeAll(keepingCapacity: true)
    fonts.removeAll(); fontIndex.removeAll(); fontIsColor.removeAll(); baseFonts.removeAll()
    guard coverageShelves.bottom > 0 || colorShelves.bottom > 0 || grow else { return }
    let size = grow ? min(coverageShelves.size * 2, 8192) : coverageShelves.size
    guard let c = try? Self.texture(device, size, .r8Unorm, "HUD glyphs"), let e = try? Self.texture(device, 512, .rgba8Unorm_srgb, "HUD emoji") else { return }
    onReplace?([coverage, color], [c, e])
    coverage = c
    color = e
    coverageShelves = Shelves(size: size)
    colorShelves = Shelves(size: 512)
  }

  /// Sizes that change continuously (animations) share a few rasterised steps. Returns the size to draw with.
  func quantize(_ size: Float) -> Float {
    let px = size * scale
    let step: Float = px < 40 ? 0.25 : px < 90 ? 1 : 3
    return (px / step).rounded() * step / scale
  }

  func shape(_ s: String, font f: HUDFont, size: Float) -> HUDShapedText {
    let key = TextKey(string: s, font: f.rawValue, size: UInt16(min(size * 32, 65535)))
    if let t = texts[key] { t.lastUsed = frame; return t }
    let fontKey = UInt32(f.rawValue) << 16 | UInt32(key.size)
    let base: CTFont
    if let b = baseFonts[fontKey] { base = b } else { base = HUDTypeface.font(f, size: size); baseFonts[fontKey] = base }
    let tracking = HUDTypeface.tracking(f, size: size)
    let line = HUDTypeface.line(s, font: base, tracking: tracking)
    var out: [HUDShapedText.Glyph] = []
    for run in CTLineGetGlyphRuns(line) as! [CTRun] {
      let n = CTRunGetGlyphCount(run)
      guard n > 0, let any = (CTRunGetAttributes(run) as NSDictionary)[kCTFontAttributeName] else { continue }
      let font = index(of: any as! CTFont)
      var ids = [CGGlyph](repeating: 0, count: n), at = [CGPoint](repeating: .zero, count: n)
      CTRunGetGlyphs(run, CFRange(location: 0, length: n), &ids)
      CTRunGetPositions(run, CFRange(location: 0, length: n), &at)
      for i in 0..<n { out.append(.init(font: font, id: ids[i], x: Float(at[i].x), y: Float(at[i].y))) }
    }
    let width = Float(CTLineGetTypographicBounds(line, nil, nil, nil)) - tracking
    let t = HUDShapedText(glyphs: out, width: max(0, width))
    t.lastUsed = frame
    texts[key] = t
    return t
  }

  private func index(of f: CTFont) -> Int {
    if let i = fontIndex[f] { return i }
    fonts.append(f)
    fontIsColor.append(CTFontGetSymbolicTraits(f).contains(.traitColorGlyphs))
    fontIndex[f] = fonts.count - 1
    return fonts.count - 1
  }

  /// Quads for a text whose origin sits `phase` quarter pixels after a whole pixel.
  func quads(_ t: HUDShapedText, phase: Int) -> [HUDGlyphQuad] {
    if let q = t.sharp[phase] { return q }
    let q = resolve(t, phase: Float(phase) * 0.25, soft: false)
    t.sharp[phase] = q
    return q
  }

  /// Blurred copies for shadows.
  func softQuads(_ t: HUDShapedText) -> [HUDGlyphQuad] {
    if let q = t.soft { return q }
    let q = resolve(t, phase: 0, soft: true)
    t.soft = q
    return q
  }

  private func resolve(_ t: HUDShapedText, phase: Float, soft: Bool) -> [HUDGlyphQuad] {
    var out: [HUDGlyphQuad] = []
    out.reserveCapacity(t.glyphs.count)
    for g in t.glyphs {
      let x = g.x * scale + phase, whole = floor(x)
      let sub = soft ? 0 : Int((x - whole) * 4) & 3
      let emoji = fontIsColor[g.font]
      if emoji && soft { continue }
      let key = GlyphKey(bits: UInt64(g.font) << 32 | UInt64(g.id) << 8 | UInt64(sub) << 1 | (soft ? 1 : 0))
      let slot: Slot
      if let s = slots[key] { slot = s } else {
        slot = rasterize(font: fonts[g.font], glyph: g.id, phase: Float(sub) * 0.25, soft: soft, emoji: emoji)
        slots[key] = slot
      }
      if slot.w == 0 { continue }
      let k = Float(slot.down), half = SIMD2(Float(slot.w), Float(slot.h)) * 0.5 * k
      out.append(HUDGlyphQuad(
        offset: SIMD2(whole + Float(slot.left) * k, Float(slot.top) * k - (g.y * scale).rounded()) + half, extent: half,
        uv: SIMD4(Float(slot.x), Float(slot.y), Float(slot.x + slot.w), Float(slot.y + slot.h)), emoji: emoji))
    }
    return out
  }

  /// Returns an empty slot for spaces, and when the atlas is full. See `makeRoom`.
  private func rasterize(font: CTFont, glyph: CGGlyph, phase: Float, soft: Bool, emoji: Bool) -> Slot {
    var g = glyph, box = CGRect.zero
    CTFontGetBoundingRectsForGlyphs(font, .horizontal, &g, &box, 1)
    guard box.width > 0, box.height > 0, !box.isInfinite else { return Slot() }
    // The halo of large text is so soft that a half or a quarter of the resolution is enough.
    let spread = soft ? max(1, Int((Float(CTFontGetSize(font)) * scale * 0.055).rounded())) : 0
    let down = spread >= 8 ? 4 : spread >= 4 ? 2 : 1, blur = spread / down
    let k = CGFloat(scale) / CGFloat(down)
    let pad = 1 + blur * 3
    let x0 = Int(floor(box.minX * k + CGFloat(phase))) - pad, x1 = Int(ceil(box.maxX * k + CGFloat(phase))) + pad
    let y0 = Int(floor(box.minY * k)) - pad, y1 = Int(ceil(box.maxY * k)) + pad
    let w = x1 - x0, h = y1 - y0
    guard let (x, y) = emoji ? colorShelves.allocate(w, h) : coverageShelves.allocate(w, h) else {
      overflowed = true
      return Slot()
    }
    let row = emoji ? w * 4 : w
    var px8 = [UInt8](repeating: 0, count: row * h)
    px8.withUnsafeMutableBytes { m in
      let ctx = emoji
        ? CGContext(data: m.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: row, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        : CGContext(data: m.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: row, space: CGColorSpaceCreateDeviceGray(),
                    bitmapInfo: CGImageAlphaInfo.none.rawValue)
      guard let ctx else { return }
      ctx.setAllowsFontSmoothing(false)
      ctx.setShouldSmoothFonts(false)
      ctx.setAllowsFontSubpixelPositioning(true)
      ctx.setShouldSubpixelPositionFonts(true)
      ctx.setAllowsFontSubpixelQuantization(false)
      ctx.setShouldSubpixelQuantizeFonts(false)
      ctx.setFillColor(gray: 1, alpha: 1)
      ctx.translateBy(x: CGFloat(-x0) + CGFloat(phase), y: CGFloat(-y0))
      ctx.scaleBy(x: k, y: k)
      var at = CGPoint.zero
      CTFontDrawGlyphs(font, &g, &at, 1, ctx)
    }
    if soft { Self.blur(&px8, w, h, radius: blur) }
    px8.withUnsafeBytes { m in
      (emoji ? color : coverage).replace(region: MTLRegionMake2D(x, y, w, h), mipmapLevel: 0, withBytes: m.baseAddress!, bytesPerRow: row)
    }
    return Slot(x: x, y: y, w: w, h: h, left: x0, top: -y1, down: down)
  }

  /// Three box passes, close to a Gaussian. The result is strengthened so that thin strokes still cast a dense shadow.
  private static func blur(_ px: inout [UInt8], _ w: Int, _ h: Int, radius r: Int) {
    var tmp = [UInt8](repeating: 0, count: px.count)
    let k = UInt32(2 * r + 1)
    px.withUnsafeMutableBytes { a in
      tmp.withUnsafeMutableBytes { b in
        var s = vImage_Buffer(data: a.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w)
        var d = vImage_Buffer(data: b.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w)
        let flags = vImage_Flags(kvImageBackgroundColorFill)
        vImageBoxConvolve_Planar8(&s, &d, nil, 0, 0, k, k, 0, flags)
        vImageBoxConvolve_Planar8(&d, &s, nil, 0, 0, k, k, 0, flags)
        vImageBoxConvolve_Planar8(&s, &d, nil, 0, 0, k, k, 0, flags)
      }
    }
    for i in 0..<px.count { px[i] = UInt8(min(255, Int(tmp[i]) * 9 / 5)) }
  }
}
