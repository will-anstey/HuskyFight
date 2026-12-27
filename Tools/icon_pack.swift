// usage: swift icon_pack.swift art.png out.iconset previewDir
// The icon fills its whole square and has no transparent pixel. macOS 27 cuts it into its own rounded shape, but it shrinks
// an icon that brings another shape of its own and puts it on a grey plate.
import AppKit

let a = CommandLine.arguments
let art = NSImage(contentsOfFile: a[1])!.cgImage(forProposedRect: nil, context: nil, hints: nil)!
try FileManager.default.createDirectory(atPath: a[2], withIntermediateDirectories: true)

func draw(_ px: Int) -> CGImage {
  let c = CGContext(data: nil, width: px, height: px, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.displayP3)!,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
  c.interpolationQuality = .high
  // Small sizes crop closer to the face so that it stays readable.
  let zoom = px <= 32 ? 1.16 : px <= 64 ? 1.08 : 1.0, more = -Double(px) * (zoom - 1) / 2
  c.draw(art, in: CGRect(x: 0, y: 0, width: px, height: px).insetBy(dx: more, dy: more))
  return c.makeImage()!
}

func save(_ i: CGImage, _ path: String) throws {
  try NSBitmapImageRep(cgImage: i).representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: path))
}

for s in [16, 32, 128, 256, 512] {
  try save(draw(s), "\(a[2])/icon_\(s)x\(s).png")
  try save(draw(s * 2), "\(a[2])/icon_\(s)x\(s)@2x.png")
}
try save(draw(1024), "\(a[3])/icon_1024.png")

// Contact sheet for checking legibility at small sizes on light and dark, cut about as macOS does it.
let sheet = CGContext(data: nil, width: 1100, height: 600, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
for (row, g) in [0.93, 0.12].enumerated() {
  sheet.setFillColor(CGColor(gray: g, alpha: 1)); sheet.fill(CGRect(x: 0, y: row * 300, width: 1100, height: 300))
  var x = 20.0
  for s in [256.0, 128, 64, 32, 16] {
    let r = CGRect(x: x, y: Double(row) * 300 + (300 - s) / 2, width: s, height: s).insetBy(dx: s * 0.098, dy: s * 0.098)
    sheet.saveGState()
    sheet.addPath(CGPath(roundedRect: r, cornerWidth: r.width * 0.225, cornerHeight: r.width * 0.225, transform: nil)); sheet.clip()
    sheet.draw(draw(Int(s) * 2), in: r)
    sheet.restoreGState()
    x += s + 40
  }
}
try save(sheet.makeImage()!, "\(a[3])/icon_sheet.png")
