import AppKit
import CoreGraphics
import Foundation
import HFCore

/// Draws the interface icons in Assets/ui/icons: white shapes on a 100 unit grid, y down. `hf-hud --make-icons` writes them.
enum Icons {
  static let size = 256

  static func writeAll() throws {
    let folder = AssetLocator.asset("ui/icons")
    for (name, draw) in all { try writePNG(render(draw), to: folder.appending(path: "\(name).png").path) }
  }

  static func render(_ draw: (CGContext) -> Void) -> CGImage {
    let c = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    c.translateBy(x: 0, y: CGFloat(size))
    c.scaleBy(x: CGFloat(size) / 100, y: -CGFloat(size) / 100)
    c.setFillColor(.white)
    c.setStrokeColor(.white)
    c.setLineCap(.round)
    c.setLineJoin(.round)
    c.setLineWidth(8)
    draw(c)
    return c.makeImage()!
  }

  private static func p(_ x: Double, _ y: Double) -> CGPoint { CGPoint(x: x, y: y) }

  /// Path data with the commands M, L, C, Q and Z in absolute coordinates.
  static func path(_ s: String) -> CGPath {
    let out = CGMutablePath()
    var numbers: [Double] = [], command: Character = "M"
    func flush() {
      let n = numbers
      numbers = []
      var i = 0
      switch command {
      case "M": out.move(to: p(n[0], n[1]))
      case "L": while i + 1 < n.count { out.addLine(to: p(n[i], n[i + 1])); i += 2 }
      case "C": while i + 5 < n.count { out.addCurve(to: p(n[i + 4], n[i + 5]), control1: p(n[i], n[i + 1]), control2: p(n[i + 2], n[i + 3])); i += 6 }
      case "Q": while i + 3 < n.count { out.addQuadCurve(to: p(n[i + 2], n[i + 3]), control: p(n[i], n[i + 1])); i += 4 }
      case "Z": out.closeSubpath()
      default: break
      }
    }
    var word = ""
    func number() { if let d = Double(word) { numbers.append(d) }; word = "" }
    var started = false
    for ch in s {
      if "MLCQZ".contains(ch) { number(); if started { flush() }; command = ch; started = true } else if ch == " " || ch == "," { number() } else { word.append(ch) }
    }
    number()
    if started { flush() }
    return out
  }

  private static func fill(_ c: CGContext, _ s: String) { c.addPath(path(s)); c.fillPath() }
  private static func stroke(_ c: CGContext, _ s: String, _ w: Double = 8) { c.setLineWidth(w); c.addPath(path(s)); c.strokePath() }
  private static func round(_ c: CGContext, _ x: Double, _ y: Double, _ w: Double, _ h: Double, _ r: Double) {
    c.addPath(CGPath(roundedRect: CGRect(x: x, y: y, width: w, height: h), cornerWidth: r, cornerHeight: r, transform: nil)); c.fillPath()
  }
  private static func circle(_ c: CGContext, _ x: Double, _ y: Double, _ r: Double) { c.fillEllipse(in: CGRect(x: x - r, y: y - r, width: 2 * r, height: 2 * r)) }
  private static func cut(_ c: CGContext, _ body: () -> Void) { c.setBlendMode(.clear); body(); c.setBlendMode(.normal) }

  static let all: [(String, @Sendable (CGContext) -> Void)] = [
    ("beanie", { c in
      // A head in a pom-pom hat.
      fill(c, "M 28 66 L 72 66 C 72 82 62 94 50 94 C 38 94 28 82 28 66 Z")
      fill(c, "M 23 46 C 23 26 34 15 50 15 C 66 15 77 26 77 46 Z")
      round(c, 17, 49, 66, 14, 6)
      cut(c) { circle(c, 50, 13, 13) }
      circle(c, 50, 12, 9.5)
    }),
    ("whirl", { c in
      // A gust that carries somebody off.
      let q = CGMutablePath()
      for i in 0...140 {
        let t = Double(i) / 140, a = t * 2 * .pi * 1.9 - 0.6, r = 4 + 37 * t
        let v = p(50 + cos(a) * r, 50 + sin(a) * r)
        if i == 0 { q.move(to: v) } else { q.addLine(to: v) }
      }
      c.setLineWidth(9)
      c.addPath(q)
      c.strokePath()
      circle(c, 9, 13, 5.5); circle(c, 88, 87, 5.5); circle(c, 92, 24, 4)
    }),
    ("airship", { c in
      // Flies to the right.
      c.translateBy(x: 100, y: 0)
      c.scaleBy(x: -1, y: 1)
      fill(c, "M 3 40 C 10 22 28 14 48 14 C 68 14 84 26 94 40 C 84 54 68 66 48 66 C 28 66 10 58 3 40 Z")
      fill(c, "M 70 18 L 84 4 L 97 4 L 93 32 Z")
      fill(c, "M 70 62 L 84 76 L 97 76 L 93 48 Z")
      round(c, 28, 74, 34, 13, 5)
      stroke(c, "M 36 66 L 36 74", 4); stroke(c, "M 54 66 L 54 74", 4)
      cut(c) { stroke(c, "M 15 40 L 74 40", 4) }
    }),
    ("glider", { c in
      fill(c, "M 3 44 C 8 20 28 7 50 7 C 72 7 92 20 97 44 Q 89 35 81 44 Q 73 35 65.5 44 Q 58 35 50 44 Q 42 35 34.5 44 Q 27 35 19 44 Q 11 35 3 44 Z")
      stroke(c, "M 9 46 L 46 78", 4); stroke(c, "M 91 46 L 54 78", 4)
      circle(c, 50, 84, 10)
    }),
    ("eye", { c in
      fill(c, "M 3 50 C 18 26 34 18 50 18 C 66 18 82 26 97 50 C 82 74 66 82 50 82 C 34 82 18 74 3 50 Z")
      cut(c) { circle(c, 50, 50, 19) }
      circle(c, 50, 50, 11)
    }),
    ("crown", { c in
      // Icicles standing on their heads.
      fill(c, "M 12 72 L 6 30 L 27 50 L 34 12 L 46 44 L 50 4 L 54 44 L 66 12 L 73 50 L 94 30 L 88 72 Z")
      round(c, 12, 78, 76, 12, 5)
      cut(c) { stroke(c, "M 50 26 L 50 62", 3.4); stroke(c, "M 33 32 L 31 62", 3); stroke(c, "M 67 32 L 69 62", 3) }
    }),
    ("shield", { c in fill(c, "M 50 5 L 88 18 L 88 46 C 88 70 72 87 50 96 C 28 87 12 70 12 46 L 12 18 Z") }),
    ("pin", { c in
      fill(c, "M 50 97 C 34 74 18 60 18 39 C 18 19 32 5 50 5 C 68 5 82 19 82 39 C 82 60 66 74 50 97 Z")
      cut(c) { circle(c, 50, 39, 13) }
    }),
    ("crate", { c in
      round(c, 10, 34, 80, 56, 7)
      cut(c) { stroke(c, "M 10 54 L 90 54", 5); stroke(c, "M 50 36 L 50 90", 5) }
      fill(c, "M 50 32 C 36 32 24 24 28 14 C 32 6 46 12 50 28 C 54 12 68 6 72 14 C 76 24 64 32 50 32 Z")
    }),
    ("item", { c in
      round(c, 14, 40, 72, 48, 7); round(c, 9, 26, 82, 18, 6)
      cut(c) { stroke(c, "M 50 24 L 50 90", 7); stroke(c, "M 10 46 L 90 46", 3) }
      stroke(c, "M 50 26 C 38 8 24 14 30 24", 6); stroke(c, "M 50 26 C 62 8 76 14 70 24", 6)
    }),
    ("mouse_left", { c in mouse(c, left: true) }),
    ("mouse_right", { c in mouse(c, left: false) }),
    ("bot", { c in
      round(c, 14, 32, 72, 54, 16); stroke(c, "M 50 30 L 50 16", 7); circle(c, 50, 12, 8)
      round(c, 2, 48, 8, 22, 4); round(c, 90, 48, 8, 22, 4)
      cut(c) { circle(c, 36, 55, 7.5); circle(c, 64, 55, 7.5); stroke(c, "M 38 73 L 62 73", 5) }
    }),
  ]

  private static func mouse(_ c: CGContext, left: Bool) {
    let body = CGPath(roundedRect: CGRect(x: 22, y: 5, width: 56, height: 90), cornerWidth: 28, cornerHeight: 28, transform: nil)
    c.saveGState()
    c.addPath(body)
    c.clip()
    c.fill([CGRect(x: left ? 22 : 50, y: 5, width: 28, height: 41)])
    c.restoreGState()
    c.addPath(CGPath(roundedRect: CGRect(x: 25.5, y: 8.5, width: 49, height: 83), cornerWidth: 24.5, cornerHeight: 24.5, transform: nil))
    c.setLineWidth(7)
    c.strokePath()
    stroke(c, "M 26 46 L 74 46", 5)
    stroke(c, "M 50 10 L 50 46", 5)
  }
}
