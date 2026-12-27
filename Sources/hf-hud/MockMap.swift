import CoreGraphics
import Foundation
import HFCore
import simd

/// Stand-in for Assets/world: a minimap and places of interest from the raw OpenStreetMap extract.
struct MockCampus {
  var manifest: CampusManifest
  var minimap: CGImage?

  static func load() -> MockCampus {
    let real = AssetLocator.asset("world/campus.json")
    if let d = try? Data(contentsOf: real), let m = try? JSONDecoder().decode(CampusManifest.self, from: d) { return MockCampus(manifest: m, minimap: nil) }
    let rect = SIMD4<Float>(-520, -480, 480, 520)
    let bounds = ["min": [rect.x, -5, rect.y], "max": [rect.z, 80, rect.w]]
    func manifest(_ pois: [[String: Any]]) -> CampusManifest {
      // These types have no public initialiser: go through JSON as the game does.
      let json: [String: Any] = ["name": "Northeastern University, Boston", "attribution": "© OpenStreetMap contributors", "playBounds": bounds, "stormStartRadius": 620, "chunks": [String](), "pois": pois,
                                 "minimapRect": [rect.x, rect.y, rect.z, rect.w]]
      return try! JSONDecoder().decode(CampusManifest.self, from: JSONSerialization.data(withJSONObject: json))
    }
    let file = AssetLocator.root.appending(path: "Data/osm/campus_raw.json")
    guard let d = try? Data(contentsOf: file), let root = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let elements = root["elements"] as? [[String: Any]]
    else { return MockCampus(manifest: manifest([]), minimap: nil) }

    let side = 2048, k = CGFloat(side) / CGFloat(rect.z - rect.x)
    let c = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    func hex(_ h: UInt32, _ a: CGFloat = 1) -> CGColor { CGColor(srgbRed: CGFloat(h >> 16 & 255) / 255, green: CGFloat(h >> 8 & 255) / 255, blue: CGFloat(h & 255) / 255, alpha: a) }
    c.setFillColor(hex(0x35465F)); c.fill(CGRect(x: 0, y: 0, width: side, height: side))
    c.setLineJoin(.round); c.setLineCap(.round)
    func outline(_ g: [[String: Any]]) -> CGPath {
      let p = CGMutablePath()
      for (i, v) in g.enumerated() {
        let w = CampusGeo.world(latitude: v["lat"] as? Double ?? 0, longitude: v["lon"] as? Double ?? 0)
        let q = CGPoint(x: CGFloat(w.x - rect.x) * k, y: CGFloat(side) - CGFloat(w.y - rect.y) * k)
        if i == 0 { p.move(to: q) } else { p.addLine(to: q) }
      }
      return p
    }
    struct Shape { var path: CGPath; var layer: Int; var fill: CGColor?; var stroke: CGColor?; var width: CGFloat }
    var shapes: [Shape] = []
    for e in elements {
      let t = e["tags"] as? [String: String] ?? [:]
      var rings: [[[String: Any]]] = []
      if let g = e["geometry"] as? [[String: Any]] { rings = [g] }
      if let m = e["members"] as? [[String: Any]] { rings = m.compactMap { $0["geometry"] as? [[String: Any]] } }
      if rings.isEmpty { continue }
      let path = CGMutablePath()
      for r in rings { path.addPath(outline(r)) }
      if t["building"] != nil {
        let campus = (t["operator"] ?? t["owner"] ?? "").contains("Northeastern")
        shapes.append(Shape(path: path, layer: 5, fill: hex(campus ? 0xD8E2EE : 0x8D9DB3), stroke: hex(0x202E45), width: 0.6 * k))
      } else if t["leisure"] == "pitch" || t["leisure"] == "park" || t["landuse"] == "grass" || t["leisure"] == "garden" {
        shapes.append(Shape(path: path, layer: 0, fill: hex(0x3E5A62), stroke: nil, width: 0))
      } else if t["natural"] == "water" { shapes.append(Shape(path: path, layer: 1, fill: hex(0x2C6E9C), stroke: nil, width: 0)) } else if let h = t["highway"] {
        let wide: CGFloat = ["primary": 15, "secondary": 13, "tertiary": 11, "residential": 9, "unclassified": 8, "service": 5][h] ?? 1.8
        shapes.append(Shape(path: path, layer: wide > 4 ? 3 : 2, fill: nil, stroke: hex(wide > 4 ? 0x5C6E8A : 0x7C8DA6, wide > 4 ? 1 : 0.7), width: wide * k))
      } else if t["railway"] == "rail" || t["railway"] == "light_rail" || t["railway"] == "subway" { shapes.append(Shape(path: path, layer: 4, fill: nil, stroke: hex(0x1F2B40), width: 1.2 * k)) }
    }
    for s in shapes.sorted(by: { $0.layer < $1.layer }) {
      if let f = s.fill { c.addPath(s.path); c.setFillColor(f); c.fillPath(using: .evenOdd) }
      if let st = s.stroke { c.addPath(s.path); c.setStrokeColor(st); c.setLineWidth(s.width); c.strokePath() }
    }

    let places: [(String, Double, Double, Float, Float)] = [
      ("Snell Library", 42.33834, -71.08795, 52, 2), ("Curry Student Center", 42.33911, -71.08756, 45, 2), ("Krentzman Quad", 42.34003, -71.08850, 40, 1.4),
      ("ISEC", 42.33775, -71.08690, 48, 2.2), ("West Village H", 42.33855, -71.09229, 38, 1.6), ("Marino Center", 42.34034, -71.09034, 45, 1.9),
      ("Cabot Center", 42.33954, -71.08971, 46, 1.5), ("Centennial Common", 42.33720, -71.09050, 55, 1.2), ("Ruggles Station", 42.33654, -71.08940, 50, 1.6),
      ("Shillman Hall", 42.33761, -71.09026, 32, 1), ("Dodge Hall", 42.34029, -71.08780, 34, 1), ("Ell Hall", 42.33979, -71.08807, 34, 1.3), ("Hayden Hall", 42.33928, -71.08845, 30, 0.9),
      ("Richards Hall", 42.33987, -71.08884, 34, 1), ("Forsyth Building", 42.33861, -71.08958, 30, 0.9), ("Egan Center", 42.33772, -71.08883, 34, 1.2), ("Mugar Life Sciences", 42.33988, -71.08717, 34, 1),
      ("Behrakis Center", 42.33697, -71.09172, 42, 1.3), ("Stetson East", 42.34141, -71.08965, 40, 1.2), ("International Village", 42.33504, -71.08920, 48, 1.7), ("Symphony Hall", 42.34284, -71.08568, 40, 1.1),
      ("Matthews Arena Site", 42.34119, -71.08445, 48, 1.4), ("White Hall", 42.34190, -71.09020, 30, 1), ("Churchill Hall", 42.33877, -71.08890, 26, 0.9), ("Willis Hall", 42.33805, -71.09145, 30, 1),
      ("Museum of Fine Arts", 42.33930, -71.09400, 60, 1.2), ("Back Bay Fens", 42.34230, -71.09300, 60, 0.8), ("Columbus Garage", 42.33818, -71.08644, 40, 1.3), ("Davenport Commons", 42.33790, -71.08440, 45, 0.9),
    ]
    let pois: [[String: Any]] = places.map {
      let w = CampusGeo.world(latitude: $0.1, longitude: $0.2)
      return ["name": $0.0, "center": [w.x, 0, w.y], "radius": $0.3, "lootTier": $0.4]
    }
    return MockCampus(manifest: manifest(pois), minimap: c.makeImage())
  }
}
