import AppKit
import CoreGraphics
import Foundation
import HFCore
import HFRender
import HFSim
import HFUI

/// Stand-ins for item pictures that are not in Assets/ui/items yet.
enum MockItems {
  private static let symbols: [ItemKind: String] = [
    .hockeyStick: "figure.hockey", .frostbite: "snowflake", .flurry: "wind.snow", .blizzard: "cloud.snow.fill", .snowblower: "fan.fill", .slapshot: "hockey.puck.fill", .icicle: "arrowtriangle.down.fill",
    .teeCannon: "tshirt.fill", .slushBomb: "drop.fill", .steamCan: "humidity.fill", .squeakyToy: "dog.fill", .icedCoffee: "takeoutbag.and.cup.and.straw.fill", .pizzaSlice: "fork.knife", .carePackage: "shippingbox.fill",
    .handWarmers: "hand.raised.fill", .hoodie: "tshirt", .parka: "jacket.fill", .goaliePads: "shield.lefthalf.filled", .pellets: "circle.grid.3x3.fill", .slush: "drop.fill", .pucks: "hockey.puck.fill", .icicles: "arrowtriangle.down.fill", .shirts: "tshirt.fill",
  ]

  static func add(to hud: HUDRenderer) throws {
    for k in ItemKind.allCases where k != .none && !AssetLocator.exists("ui/items/\(k).png") {
      if let i = image(k) { hud.setImage(i, named: k.icon) }
    }
  }

  static func image(_ k: ItemKind) -> CGImage? {
    let base = NSImage(systemSymbolName: symbols[k] ?? "shippingbox.fill", accessibilityDescription: nil) ?? NSImage(systemSymbolName: "shippingbox.fill", accessibilityDescription: nil)
    guard let s = base?.withSymbolConfiguration(.init(pointSize: 100, weight: .medium)) else { return nil }
    let side = 256, c = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let f = min(200 / s.size.width, 200 / s.size.height), w = s.size.width * f, h = s.size.height * f
    let r = CGRect(x: (256 - w) / 2, y: (256 - h) / 2, width: w, height: h)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(cgContext: c, flipped: false)
    s.draw(in: r)
    NSGraphicsContext.restoreGraphicsState()
    c.setBlendMode(.sourceIn)
    let g = CGGradient(colorsSpace: nil, colors: [CGColor(red: 0.95, green: 0.98, blue: 1, alpha: 1), CGColor(red: 0.55, green: 0.68, blue: 0.82, alpha: 1)] as CFArray, locations: nil)!
    c.drawLinearGradient(g, start: CGPoint(x: 0, y: 256), end: CGPoint(x: 0, y: 0), options: [])
    return c.makeImage()
  }
}
