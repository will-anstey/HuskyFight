import AppKit
import CoreGraphics
import Foundation
import HFCore
import HFRender
import HFSim
import HFUI
import simd

let usage = """
usage: hf-hud --hud <state> [options] --out file.png      one HUD state with mock data
       hf-hud --menu <screen> [options] --out file.png    one menu screen with mock data
       hf-hud --bench                                     CPU and GPU time of every HUD state at 3024x1964
       hf-hud --check                                     text measurement against the renderer
       hf-hud --check-menus                               walks through the menus with keys and the pointer
       hf-hud --make-icons                                writes Assets/ui/icons

options: --size 1512x982       points
         --scale 2             pixels per point
         --background <x>      bright, dark, white, or a picture
         --hud-scale 1         the player's interface size
         --keys "125 125 36"   key codes to press before the picture, for menus
         --all <folder>        every HUD state, instead of --hud and --out
         --all-menus <folder>  every menu state
         --elements            also lists what VoiceOver finds on a menu screen

HUD states: \(MockMatch.states.joined(separator: " "))
menu states: \(MenuStage.states.joined(separator: " "))
"""

struct Options {
  var values: [String: String] = [:]
  init(_ a: [String]) {
    var i = 0
    while i < a.count {
      if a[i].hasPrefix("--") {
        if i + 1 < a.count, !a[i + 1].hasPrefix("--") { values[String(a[i].dropFirst(2))] = a[i + 1]; i += 1 } else { values[String(a[i].dropFirst(2))] = "" }
      }
      i += 1
    }
  }
  subscript(_ k: String) -> String? { values[k] }
  var size: SIMD2<Float> {
    let p = (values["size"] ?? "1512x982").split(separator: "x").compactMap { Float($0) }
    return p.count == 2 ? SIMD2(p[0], p[1]) : SIMD2(1512, 982)
  }
  var scale: Float { Float(values["scale"] ?? "2") ?? 2 }
}

/// A picture, or a simple drawn scene.
func backdrop(_ name: String, _ w: Int, _ h: Int) throws -> CGImage {
  if name != "bright", name != "dark", name != "white" { return try loadImage(name) }
  let c = Offscreen.bitmap(w, h), W = CGFloat(w), H = CGFloat(h), dark = name == "dark"
  if name == "white" { c.setFillColor(CGColor(gray: 0.97, alpha: 1)); c.fill(CGRect(x: 0, y: 0, width: w, height: h)); return c.makeImage()! }
  func gradient(_ a: UInt32, _ b: UInt32, _ y0: CGFloat, _ y1: CGFloat) {
    let g = CGGradient(colorsSpace: nil, colors: [Ink(a).color, Ink(b).color].map { NSColor($0).cgColor } as CFArray, locations: nil)!
    c.saveGState(); c.clip(to: CGRect(x: 0, y: min(y0, y1), width: W, height: abs(y1 - y0))); c.drawLinearGradient(g, start: CGPoint(x: 0, y: y0), end: CGPoint(x: 0, y: y1), options: []); c.restoreGState()
  }
  gradient(dark ? 0x0B1526 : 0xA9C3DF, dark ? 0x24344F : 0xE6EEF6, H, H * 0.5)
  gradient(dark ? 0x4C5A70 : 0xF7FAFD, dark ? 0x232E40 : 0xDCE6F0, H * 0.5, 0)
  var r = SeededRandom(seed: 5)
  var x: CGFloat = 0
  while x < W {
    let bw = W * CGFloat(r.float(0.08, 0.2)), bh = H * CGFloat(r.float(0.14, 0.4))
    c.setFillColor(NSColor((dark ? Ink(0x2A1B1E) : Ink(0x9B4A3C)).mixed(dark ? Ink(0x0E1420) : Ink(0xC9A08E), r.float()).color).cgColor)
    c.fill(CGRect(x: x, y: H * 0.48, width: bw - 6, height: bh))
    for i in 0..<5 { for j in 0..<4 where r.chance(0.8) {
      c.setFillColor(NSColor((dark && r.chance(0.5) ? Ink(0xFFD28A) : dark ? Ink(0x141C2A) : Ink(0x4A5D73)).color).cgColor)
      c.fill(CGRect(x: x + bw * (0.1 + 0.17 * CGFloat(i)), y: H * 0.5 + bh * (0.1 + 0.22 * CGFloat(j)), width: bw * 0.1, height: bh * 0.13))
    } }
    x += bw
  }
  return c.makeImage()!
}

@MainActor func run() throws {
  let o = Options(Array(CommandLine.arguments.dropFirst()))
  if o["make-icons"] != nil { try Icons.writeAll(); print("wrote \(Icons.all.count) icons"); return }

  func hud(_ names: [String], _ path: (String) -> String) throws {
    let gpu = try Offscreen(), campus = MockCampus.load(), w = Int(o.size.x * o.scale), h = Int(o.size.y * o.scale)
    if let m = campus.minimap { gpu.hud.setImage(m, named: "minimap") }
    try MockItems.add(to: gpu.hud)
    gpu.hud.waitForImages()
    let back = try backdrop(o["background"] ?? "bright", w, h)
    var settings = GameSettings()
    settings.hudScale = Float(o["hud-scale"] ?? "1") ?? 1
    for name in names {
      let layout = HUDLayout()
      var list = HUDDrawList()
      for c in try MockMatch.scene(name, size: o.size, campus: campus.manifest, settings: settings) { layout.draw(c, into: &list) }
      let t = try gpu.target(w, h, back)
      try gpu.draw(list, to: t)
      try writePNG(Offscreen.image(t), to: path(name))
      gpu.release(t)
      print("\(path(name))  \(list.commands.count) commands, \(gpu.hud.instanceCount) quads")
    }
  }

  func menu(_ names: [String], _ path: (String) -> String) throws {
    let w = Int(o.size.x * o.scale), h = Int(o.size.y * o.scale), back = try backdrop(o["background"] ?? "bright", w, h)
    for name in names {
      var settings = GameSettings()
      (settings.playerName, settings.skin) = ("Frosty Phil", "khoury")
      let stage = MenuStage(size: o.size, settings: settings)
      try stage.show(name)
      for k in (o["keys"] ?? "").split(separator: " ").compactMap({ UInt16($0) }) { stage.key(k) }
      try writePNG(stage.picture(over: back, scale: o.scale), to: path(name))
      if o["elements"] != nil { for e in stage.elements() { print("  \(e.label)  [\(e.value)]  \(e.frame.integral)") } }
      stage.close()
      print("\(path(name))  \(stage.model.screen)")
    }
  }

  if o["check"] != nil { try Checks.typefaces(); return }
  if o["check-menus"] != nil { try Checks.menus(); return }
  if o["bench"] != nil { try Checks.bench(size: o["size"] == nil ? SIMD2(1512, 982) : o.size, scale: o.scale); return }
  if let folder = o["all"] { try hud(MockMatch.states) { folder + "/\($0).png" }; return }
  if let folder = o["all-menus"] { try menu(MenuStage.states) { folder + "/\($0).png" }; return }
  if let name = o["menu"] { try menu([name]) { _ in o["out"] ?? "menu.png" }; return }
  if let name = o["hud"] { try hud([name]) { _ in o["out"] ?? "hud.png" }; return }
  print(usage)
}

do { try run() } catch { FileHandle.standardError.write(Data("hf-hud: \(error)\n".utf8)); exit(1) }
