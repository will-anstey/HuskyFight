import Foundation
import HFCore
import Metal
import Synchronization
import simd

/// Resolves material names to slots of one GPU table and loads their textures.
/// Missing materials get a plausible look from their name, missing textures a constant colour. Both are logged once.
final class MaterialLibrary: @unchecked Sendable {
  static let capacity = 4096

  struct TextureMeta: Codable { var width: Int; var height: Int; var format: String; var srgb: Bool; var mips: Int }
  private struct Entry { var def: MaterialDef; var folder: URL? }
  private struct State {
    var entries: [String: Entry] = [:]
    var slots: [String: Int] = [:]
    var defs: [MaterialDef] = []
    var folders: [URL?] = []
    var loaded = 0
    var textures: [String: any MTLTexture] = [:]
    var missing: Set<String> = []
  }

  let table: any MTLBuffer
  private let gpu: GPU
  private let state = Locked(State())
  private var rows: UnsafeMutablePointer<MaterialGPU> { table.contents().bindMemory(to: MaterialGPU.self, capacity: Self.capacity) }

  init(_ gpu: GPU) throws {
    self.gpu = gpu
    table = try gpu.buffer(Self.capacity * MemoryLayout<MaterialGPU>.stride, "materials", in: gpu.scene)
    readDefinitions()
  }

  var count: Int { state.withLock { $0.defs.count } }
  var textureBytes: Int { state.withLock { $0.textures.values.reduce(0) { $0 + $1.allocatedSize } } }

  /// Merges Assets/materials/materials.json with every materials*.json below world, props and characters.
  func readDefinitions() {
    var files = [AssetLocator.asset("materials/materials.json")]
    for folder in ["world", "props", "characters"] {
      guard let e = FileManager.default.enumerator(at: AssetLocator.asset(folder), includingPropertiesForKeys: nil) else { continue }
      for case let u as URL in e where u.pathExtension == "json" && u.lastPathComponent.hasPrefix("materials") { files.append(u) }
    }
    for f in files {
      guard let data = try? Data(contentsOf: f) else { continue }
      do {
        let map = try JSONDecoder().decode([String: MaterialDef].self, from: data)
        state.withLock { s in for (k, v) in map { s.entries[k] = Entry(def: v, folder: f.deletingLastPathComponent()) } }
      } catch { Problems.shared.report("\(f.path): \(error)") }
    }
  }

  /// Adds a material from code, for test scenes.
  func define(_ name: String, _ def: MaterialDef) { state.withLock { $0.entries[name] = Entry(def: def, folder: nil) } }
  func define(texture name: String, _ t: any MTLTexture) { gpu.scene.add(t); state.withLock { $0.textures[name] = t } }

  // MARK: Slots

  func slot(_ name: String) -> Int {
    state.withLock { s in
      if let i = s.slots[name] { return i }
      if s.defs.count >= Self.capacity { log.error("too many materials"); return 0 }
      var entry = s.entries[name]
      if entry == nil {
        Problems.shared.report("material \(name) is not in any materials.json, using a guess")
        entry = Entry(def: MaterialGuess.definition(name), folder: nil)
      }
      let i = s.defs.count
      s.slots[name] = i
      s.defs.append(entry!.def)
      s.folders.append(entry!.folder)
      rows[i] = Self.constants(name, entry!.def)
      return i
    }
  }

  func flags(_ slot: Int) -> MaterialGPU.Flags { rows[slot].flags }
  func emissive(_ slot: Int) -> SIMD3<Float> { SIMD3(rows[slot].emissive) }

  func geometryClass(_ slot: Int) -> GeometryClass {
    let f = rows[slot].flags
    return f.contains(.glass) ? .glass : f.isDisjoint(with: [.alphaTest, .twoSided]) ? .opaque : .alpha
  }

  private static func constants(_ name: String, _ d: MaterialDef) -> MaterialGPU {
    var m = MaterialGPU()
    m.baseColor = d.baseColor ?? SIMD4(1, 1, 1, 1)
    m.roughness = d.roughness ?? (d.orm == nil ? 0.7 : 1)
    m.metallic = d.metallic ?? (d.orm == nil ? 0 : 1)
    m.emissive = (d.emissive ?? SIMD3(0, 0, 0)).tuple
    m.uvScale = d.tileSize.map { 1 / max($0, 0.001) } ?? 1
    m.averageAlbedo = (d.averageAlbedo ?? SIMD3(m.baseColor.x, m.baseColor.y, m.baseColor.z)).tuple
    let known: [String: MaterialGPU.Flags] = [
      "alphaTest": .alphaTest, "twoSided": .twoSided, "glass": .glass, "foliage": [.foliage, .twoSided], "skin": .skin, "cloth": .cloth,
      "noSnow": .noSnow, "metricUV": .metric, "water": .water, "screen": .noSnow, "lamplit": .lamplit, "daylit": .daylit,
    ]
    for f in d.flags ?? [] { m.flags.formUnion(known[f] ?? []) }
    if d.tileSize != nil { m.flags.insert(.metric) }
    if m.flags.contains(.glass) || max(m.emissive.0, m.emissive.1, m.emissive.2) > 0 { m.flags.insert(.noSnow) }
    if name == "glass_frosted" { m.flags.insert(.frosted) }
    if d.surface == .glass { m.flags.insert(.pane) }
    if name == "light_panel" || name == "light_warm" { m.flags.insert(.light) }
    if name.hasPrefix("leaves_"), name != "leaves_hedge" { m.flags.insert(.seasonal) }
    return m
  }

  // MARK: Textures

  /// Loads the textures of all slots that were handed out since the last call.
  func loadTextures(progress: (@Sendable (Float) -> Void)? = nil) {
    struct Job { var name: String; var folder: URL? }
    let (from, to, jobs) = state.withLock { s -> (Int, Int, [Job]) in
      var jobs: [Job] = [], seen: Set<String> = []
      for i in s.loaded..<s.defs.count {
        let d = s.defs[i]
        for t in [d.albedo, d.normal, d.orm, d.emissiveMap].compactMap({ $0 }) where s.textures[t] == nil && !s.missing.contains(t) && seen.insert(t).inserted {
          jobs.append(Job(name: t, folder: s.folders[i]))
        }
      }
      let r = (s.loaded, s.defs.count, jobs)
      s.loaded = s.defs.count
      return r
    }
    if from == to { return }
    let done = Atomic(0)
    DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
      let t = readTexture(jobs[i].name, jobs[i].folder)
      state.withLock { s in if let t { s.textures[jobs[i].name] = t } else { s.missing.insert(jobs[i].name) } }
      progress?(Float(done.add(1, ordering: .relaxed).newValue) / Float(jobs.count))
    }
    state.withLock { s in
      for i in from..<to {
        let d = s.defs[i], r = rows + i
        func set(_ name: String?, _ path: WritableKeyPath<MaterialGPU, UInt64>, _ flag: MaterialGPU.Flags) -> (any MTLTexture)? {
          guard let name, let t = s.textures[name] else { return nil }
          r.pointee[keyPath: path] = unsafeBitCast(t.gpuResourceID, to: UInt64.self)
          r.pointee.flags.insert(flag)
          return t
        }
        if set(d.albedo, \.albedo, .albedoMap) != nil {
          if d.averageAlbedo == nil { r.pointee.flags.insert(.measure) }
        } else if d.albedo != nil, d.baseColor == nil {
          // The picture is missing, so fall back to the colour that the name suggests.
          let g = d.averageAlbedo ?? SIMD3(0.5, 0.5, 0.5)
          r.pointee.baseColor = SIMD4(g, 1)
        }
        _ = set(d.normal, \.normal, .normalMap)
        if set(d.orm, \.orm, .ormMap) == nil, d.orm != nil { r.pointee.roughness = d.roughness ?? 0.7; r.pointee.metallic = d.metallic ?? 0 }
        _ = set(d.emissiveMap, \.emissiveMap, .emissiveMap)
      }
    }
  }

  private static func pixelFormat(_ format: String, srgb: Bool) -> (format: MTLPixelFormat, block: Int, bytes: Int)? {
    switch format {
    case "astc4x4": (srgb ? .astc_4x4_srgb : .astc_4x4_ldr, 4, 16)
    case "astc5x5": (srgb ? .astc_5x5_srgb : .astc_5x5_ldr, 5, 16)
    case "astc6x6": (srgb ? .astc_6x6_srgb : .astc_6x6_ldr, 6, 16)
    case "astc8x8": (srgb ? .astc_8x8_srgb : .astc_8x8_ldr, 8, 16)
    case "rgba8": (srgb ? .rgba8Unorm_srgb : .rgba8Unorm, 1, 4)
    default: nil
    }
  }

  private func readTexture(_ name: String, _ folder: URL?) -> (any MTLTexture)? {
    let file = name.hasSuffix(".hfa") ? name : name + ".hfa"
    let places = [AssetLocator.asset("textures").appending(path: file)] + (folder.map { [$0.appending(path: file), $0.appending(path: "textures/" + file)] } ?? [])
    guard let url = places.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
      Problems.shared.report("texture \(name) is missing")
      return nil
    }
    do {
      let f = try HFAFile(url: url)
      let meta = try f.meta(TextureMeta.self)
      guard let p = Self.pixelFormat(meta.format, srgb: meta.srgb) else { throw HFAFile.Failure.badFile("\(name): unknown format \(meta.format)") }
      let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: p.format, width: meta.width, height: meta.height, mipmapped: false)
      let mips = (0..<max(1, meta.mips)).prefix { f.has("mip\($0)") }.count
      guard mips > 0 else { throw HFAFile.Failure.missingArray("\(name): mip0") }
      d.mipmapLevelCount = mips
      d.usage = .shaderRead
      d.storageMode = .shared
      guard let t = gpu.device.makeTexture(descriptor: d) else { throw RenderError.resource("texture \(name)") }
      t.label = name
      for m in 0..<mips {
        let w = max(1, meta.width >> m), h = max(1, meta.height >> m), data = try f.bytes("mip\(m)")
        let row = (w + p.block - 1) / p.block * p.bytes, lines = (h + p.block - 1) / p.block
        guard data.count >= row * lines else { throw HFAFile.Failure.badFile("\(name): mip\(m) is too short") }
        t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: m, withBytes: data.baseAddress!, bytesPerRow: row)
      }
      gpu.scene.add(t)
      return t
    } catch {
      Problems.shared.report("texture \(name): \(error)")
      return nil
    }
  }
}

/// Stand-in materials for names that the library does not have yet.
enum MaterialGuess {
  private static let colors: [(String, SIMD3<Float>)] = [
    ("red", SIMD3(0.42, 0.055, 0.045)), ("navy", SIMD3(0.02, 0.035, 0.1)), ("blue", SIMD3(0.06, 0.14, 0.4)), ("yellow", SIMD3(0.72, 0.5, 0.06)), ("green", SIMD3(0.05, 0.2, 0.08)),
    ("orange", SIMD3(0.7, 0.22, 0.03)), ("purple", SIMD3(0.2, 0.05, 0.3)), ("white", SIMD3(0.78, 0.78, 0.76)), ("black", SIMD3(0.025, 0.025, 0.028)),
    ("grey", SIMD3(0.32, 0.32, 0.33)), ("silver", SIMD3(0.62, 0.63, 0.65)), ("cream", SIMD3(0.72, 0.66, 0.52)), ("tan", SIMD3(0.5, 0.36, 0.22)), ("buff", SIMD3(0.55, 0.42, 0.28)),
    ("brown", SIMD3(0.16, 0.09, 0.05)), ("bronze", SIMD3(0.2, 0.13, 0.075)), ("beige", SIMD3(0.6, 0.53, 0.42)), ("dark", SIMD3(0.07, 0.065, 0.065)), ("light", SIMD3(0.62, 0.6, 0.57)),
  ]
  private static let families: [(String, SIMD3<Float>, Float, Float, [String])] = [
    ("glass", SIMD3(0.9, 0.95, 0.95), 0.03, 0, ["glass"]), ("brick", SIMD3(0.36, 0.13, 0.09), 0.88, 0, []), ("paver", SIMD3(0.35, 0.33, 0.31), 0.85, 0, []),
    ("asphalt", SIMD3(0.055, 0.055, 0.058), 0.92, 0, []), ("concrete", SIMD3(0.42, 0.41, 0.39), 0.8, 0, []), ("limestone", SIMD3(0.55, 0.5, 0.42), 0.8, 0, []),
    ("granite", SIMD3(0.33, 0.32, 0.32), 0.5, 0, []), ("marble", SIMD3(0.72, 0.71, 0.69), 0.2, 0, []), ("terrazzo", SIMD3(0.58, 0.55, 0.5), 0.25, 0, []),
    ("terracotta", SIMD3(0.5, 0.2, 0.1), 0.75, 0, []), ("vct", SIMD3(0.5, 0.48, 0.44), 0.32, 0, []), ("carpet", SIMD3(0.16, 0.16, 0.17), 0.97, 0, ["cloth"]),
    ("fabric", SIMD3(0.2, 0.2, 0.22), 0.95, 0, ["cloth"]), ("leather", SIMD3(0.06, 0.05, 0.045), 0.5, 0, []), ("drywall", SIMD3(0.75, 0.74, 0.71), 0.92, 0, []),
    ("plaster", SIMD3(0.7, 0.66, 0.56), 0.92, 0, []), ("cmu", SIMD3(0.65, 0.64, 0.6), 0.75, 0, []), ("acoustic", SIMD3(0.75, 0.75, 0.73), 0.95, 0, []), ("ceiling", SIMD3(0.3, 0.3, 0.3), 0.9, 0, []),
    ("walnut", SIMD3(0.12, 0.065, 0.035), 0.5, 0, []), ("maple", SIMD3(0.52, 0.34, 0.18), 0.4, 0, []), ("oak", SIMD3(0.36, 0.22, 0.11), 0.5, 0, []), ("wood", SIMD3(0.32, 0.19, 0.1), 0.55, 0, []),
    ("bark", SIMD3(0.13, 0.1, 0.075), 0.95, 0, []), ("chrome", SIMD3(0.75, 0.75, 0.76), 0.08, 1, []), ("brass", SIMD3(0.8, 0.55, 0.22), 0.25, 1, []), ("copper", SIMD3(0.18, 0.42, 0.34), 0.7, 0, []),
    ("steel", SIMD3(0.5, 0.48, 0.46), 0.4, 1, []), ("metal", SIMD3(0.45, 0.45, 0.46), 0.42, 0.8, []), ("window_frame", SIMD3(0.12, 0.12, 0.12), 0.45, 0.3, []), ("car_", SIMD3(0.3, 0.3, 0.3), 0.18, 0, []),
    ("train", SIMD3(0.4, 0.4, 0.4), 0.3, 0, []), ("plastic", SIMD3(0.3, 0.3, 0.3), 0.45, 0, []), ("rubber", SIMD3(0.045, 0.045, 0.048), 0.85, 0, []), ("tile", SIMD3(0.72, 0.72, 0.7), 0.15, 0, []),
    ("grass", SIMD3(0.075, 0.13, 0.03), 0.95, 0, []), ("turf", SIMD3(0.05, 0.16, 0.05), 0.9, 0, []), ("mulch", SIMD3(0.09, 0.05, 0.03), 0.97, 0, []), ("dirt", SIMD3(0.14, 0.1, 0.065), 0.97, 0, []),
    ("gravel", SIMD3(0.3, 0.29, 0.27), 0.95, 0, []), ("roof", SIMD3(0.12, 0.12, 0.125), 0.9, 0, []), ("marking", SIMD3(0.7, 0.7, 0.68), 0.7, 0, []), ("snow", SIMD3(0.84, 0.87, 0.9), 0.75, 0, []),
    ("ice", SIMD3(0.45, 0.65, 0.78), 0.12, 0, []), ("water", SIMD3(0.03, 0.06, 0.07), 0.05, 0, ["water"]), ("mirror", SIMD3(0.92, 0.92, 0.92), 0.02, 1, []), ("paper", SIMD3(0.78, 0.77, 0.73), 0.9, 0, []),
    ("cardboard", SIMD3(0.4, 0.27, 0.15), 0.9, 0, []), ("whiteboard", SIMD3(0.82, 0.83, 0.84), 0.18, 0, []), ("skin", SIMD3(0.55, 0.32, 0.22), 0.5, 0, ["skin"]), ("fur", SIMD3(0.4, 0.38, 0.36), 0.95, 0, ["cloth"]),
    ("leaves", SIMD3(0.12, 0.2, 0.035), 0.7, 0, ["foliage"]), ("needles", SIMD3(0.035, 0.085, 0.03), 0.75, 0, ["foliage"]), ("ivy", SIMD3(0.06, 0.13, 0.03), 0.7, 0, ["foliage"]),
  ]

  /// MaterialDef has no public initialiser.
  static let blank = try! JSONDecoder().decode(MaterialDef.self, from: Data("{}".utf8))

  static func definition(_ name: String) -> MaterialDef {
    var d = blank
    func color(_ c: SIMD3<Float>) { d.baseColor = SIMD4(c, 1) }
    d.roughness = 0.7
    color(SIMD3(0.45, 0.45, 0.45))
    if let f = families.first(where: { name.contains($0.0) }) {
      color(f.1)
      d.roughness = f.2
      d.metallic = f.3
      d.flags = f.4
      let own: Set<String> = ["glass", "copper", "chrome", "brass", "mirror", "snow", "ice", "water"]
      if !own.contains(f.0), let c = colors.first(where: { name.contains($0.0) }) {
        let brickLike = f.0 == "brick" || f.0 == "paver" || f.0 == "tile"
        if !(brickLike && c.0 == "red") { color(f.0 == "brick" ? (c.1 + f.1) * 0.5 : c.1) }
      }
    } else if let c = colors.first(where: { name.contains($0.0) }) { color(c.1) }
    if name == "glass_opaque" || name == "car_glass" { d.flags = []; color(SIMD3(0.03, 0.04, 0.045)); d.roughness = 0.06 }
    if name == "glass_clear" { d.baseColor = SIMD4(0.92, 0.97, 0.95, 0.04) }
    if name == "glass_tinted" { d.baseColor = SIMD4(0.35, 0.45, 0.45, 0.1) }
    if name == "glass_frosted" { d.baseColor = SIMD4(0.85, 0.9, 0.9, 0.55); d.roughness = 0.5 }
    let lights: [String: SIMD3<Float>] = [
      "light_panel": SIMD3(12, 11.6, 10.8), "light_warm": SIMD3(9.4, 7.0, 4.4), "sign_exit": SIMD3(3, 0.12, 0.08), "led_blue": SIMD3(0.4, 1.6, 4), "led_red": SIMD3(4, 0.15, 0.1), "screen_on": SIMD3(0.7, 1.2, 1.5),
    ]
    if let e = lights[name] { d.emissive = e; d.baseColor = SIMD4(0.8, 0.8, 0.8, 1); d.flags = [] }
    return d
  }
}
