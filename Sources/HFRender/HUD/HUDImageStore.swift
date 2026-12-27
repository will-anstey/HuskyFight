import CoreGraphics
import Foundation
import HFCore
import ImageIO
import Metal
import Synchronization

/// Images named in a HUDDrawList: every PNG in Assets/ui, by path without extension ("icons/snowflake"), and "minimap"
/// for Assets/world/minimap.png. They load in the background and are drawn from the moment they are ready.
/// The shader reaches them through one table of resource ids, so the whole HUD stays a single draw call.
final class HUDImageStore: @unchecked Sendable {
  private struct Loaded: @unchecked Sendable { var name: String; var texture: any MTLTexture }

  static let capacity = 512
  let table: any MTLBuffer
  private let device: any MTLDevice
  private let inbox = Mutex<[Loaded]>([])
  private let group = DispatchGroup()
  private var indices: [String: UInt32] = [:]
  private var count = 0
  /// Longest side of a loaded image. The campus map is the only large one.
  private static let maxSide = 2048

  init(device: any MTLDevice) throws {
    self.device = device
    guard let t = device.makeBuffer(length: Self.capacity * MemoryLayout<MTLResourceID>.stride, options: .storageModeShared) else {
      throw HUDRenderer.Failure.resource("HUD image table")
    }
    t.label = "HUD image table"
    table = t
  }

  func loadAssets() {
    var files: [(String, URL)] = []
    let root = AssetLocator.asset("ui").standardizedFileURL
    if let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) {
      for case let u as URL in e where u.pathExtension.lowercased() == "png" {
        let path = u.standardizedFileURL.deletingPathExtension().path
        files.append((String(path.dropFirst(root.path.count + 1)), u))
      }
    }
    files.append(("minimap", AssetLocator.asset("world/minimap.png")))
    let list = files
    DispatchQueue.global(qos: .userInitiated).async(group: group) { [self] in
      DispatchQueue.concurrentPerform(iterations: list.count) { i in
        guard let src = CGImageSourceCreateWithURL(list[i].1 as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return }
        add(image, name: list[i].0)
      }
    }
  }

  /// Can be called from any thread. An image with the same name is replaced.
  func add(_ image: CGImage, name: String) {
    guard let t = Self.texture(device, image, name) else { return }
    inbox.withLock { $0.append(Loaded(name: name, texture: t)) }
  }

  func waitUntilLoaded() { group.wait() }

  /// Moves finished images into the table. Returns the new textures, which must become resident.
  func collect() -> [any MTLTexture] {
    let new = inbox.withLock { l in let r = l; l.removeAll(); return r }
    if new.isEmpty { return [] }
    let ids = table.contents().bindMemory(to: MTLResourceID.self, capacity: Self.capacity)
    var out: [any MTLTexture] = []
    for n in new where count < Self.capacity {
      // Slots are never reused: a frame in flight may still read an older image.
      ids[count] = n.texture.gpuResourceID
      indices[n.name] = UInt32(count)
      count += 1
      out.append(n.texture)
    }
    return out
  }

  func index(of name: String) -> UInt32? {
    if let i = indices[name] { return i }
    return name.hasPrefix("items/") ? indices["icons/item"] : nil
  }

  // MARK: Decoding

  private static let toLinear: [Float] = (0..<256).map { i in
    let c = Float(i) / 255
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
  }
  private static let toGamma: [UInt8] = (0...4095).map { i in
    let c = Float(i) / 4095
    return UInt8(((c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1 / 2.4) - 0.055) * 255).rounded())
  }

  /// sRGB texture with premultiplied linear colour and a full mip chain, filtered in linear light.
  private static func texture(_ device: any MTLDevice, _ image: CGImage, _ name: String) -> (any MTLTexture)? {
    let shrink = max(1, Double(max(image.width, image.height)) / Double(maxSide))
    var w = max(1, Int((Double(image.width) / shrink).rounded())), h = max(1, Int((Double(image.height) / shrink).rounded()))
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    ctx.interpolationQuality = .high
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    guard let raw = ctx.data else { return nil }
    let bytes = raw.bindMemory(to: UInt8.self, capacity: w * h * 4)
    var level = [SIMD4<Float>](repeating: SIMD4(0, 0, 0, 0), count: w * h)
    for i in 0..<w * h {
      let a = Int(bytes[i * 4 + 3])
      if a == 0 { continue }
      func straight(_ c: UInt8) -> Float { toLinear[min(255, (Int(c) * 255 + a / 2) / a)] }
      let f = Float(a) / 255
      level[i] = SIMD4(straight(bytes[i * 4]) * f, straight(bytes[i * 4 + 1]) * f, straight(bytes[i * 4 + 2]) * f, f)
    }

    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb, width: w, height: h, mipmapped: true)
    d.usage = .shaderRead
    d.storageMode = .shared
    guard let t = device.makeTexture(descriptor: d) else { return nil }
    t.label = "HUD \(name)"
    var out = [SIMD4<UInt8>](repeating: SIMD4(0, 0, 0, 0), count: w * h)
    for mip in 0..<t.mipmapLevelCount {
      for i in 0..<w * h {
        let c = level[i].clamped(lowerBound: SIMD4(repeating: 0), upperBound: SIMD4(repeating: 1))
        out[i] = SIMD4(toGamma[Int(c.x * 4095 + 0.5)], toGamma[Int(c.y * 4095 + 0.5)], toGamma[Int(c.z * 4095 + 0.5)], UInt8(c.w * 255 + 0.5))
      }
      out.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: mip, withBytes: $0.baseAddress!, bytesPerRow: w * 4) }
      if w == 1 && h == 1 { break }
      let nw = max(1, w / 2), nh = max(1, h / 2)
      var next = [SIMD4<Float>](repeating: SIMD4(0, 0, 0, 0), count: nw * nh)
      for y in 0..<nh {
        let y0 = min(y * 2, h - 1) * w, y1 = min(y * 2 + 1, h - 1) * w
        for x in 0..<nw {
          let x0 = min(x * 2, w - 1), x1 = min(x * 2 + 1, w - 1)
          next[y * nw + x] = (level[y0 + x0] + level[y0 + x1] + level[y1 + x0] + level[y1 + x1]) * 0.25
        }
      }
      level = next
      w = nw
      h = nh
    }
    return t
  }
}
