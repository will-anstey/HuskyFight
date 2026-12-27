import CoreGraphics
import Foundation
import HFCore
import HFRender
import ImageIO
import Metal
import UniformTypeIdentifiers

struct ToolError: Error, CustomStringConvertible { var description: String; init(_ s: String) { description = s } }

/// Renders draw lists into a texture with the game's HUD renderer.
final class Offscreen {
  let device: any MTLDevice
  let hud: HUDRenderer
  let format: MTLPixelFormat
  private let queue: any MTL4CommandQueue
  private let allocator: any MTL4CommandAllocator
  private let commands: any MTL4CommandBuffer
  private let resident: any MTLResidencySet

  init(format: MTLPixelFormat = .bgra8Unorm_srgb) throws {
    guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeMTL4CommandQueue(), let a = d.makeCommandAllocator(), let c = d.makeCommandBuffer()
    else { throw ToolError("no Metal 4 device") }
    device = d
    queue = q
    allocator = a
    commands = c
    self.format = format
    hud = try HUDRenderer(device: d, pixelFormat: format)
    resident = try d.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    q.addResidencySet(hud.residencySet)
    q.addResidencySet(resident)
  }

  func target(_ width: Int, _ height: Int, _ background: CGImage?) throws -> any MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    d.usage = [.renderTarget, .shaderRead]
    d.storageMode = .shared
    guard let t = device.makeTexture(descriptor: d) else { throw ToolError("no texture") }
    resident.addAllocation(t)
    resident.commit()
    if let background, format == .bgra8Unorm_srgb { Self.fill(t, with: background) }
    return t
  }

  func release(_ t: any MTLTexture) { resident.removeAllocation(t); resident.commit() }

  /// Scales the picture to cover the texture.
  static func fill(_ t: any MTLTexture, with image: CGImage) {
    let ctx = bitmap(t.width, t.height)
    ctx.interpolationQuality = .high
    let k = max(Double(t.width) / Double(image.width), Double(t.height) / Double(image.height))
    let w = Double(image.width) * k, h = Double(image.height) * k
    ctx.draw(image, in: CGRect(x: (Double(t.width) - w) / 2, y: (Double(t.height) - h) / 2, width: w, height: h))
    t.replace(region: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0, withBytes: ctx.data!, bytesPerRow: ctx.bytesPerRow)
  }

  static func bitmap(_ w: Int, _ h: Int) -> CGContext {
    CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
              bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
  }

  /// Draws over whatever the texture holds. Returns the GPU time in milliseconds. Tools that measure draw many times in one
  /// pass, so that loading and storing the target hardly count and the GPU runs at full speed.
  @discardableResult func draw(_ list: HUDDrawList, to t: any MTLTexture, times: Int = 1) throws -> Double {
    hud.prepare(list, width: t.width, height: t.height)
    allocator.reset()
    commands.beginCommandBuffer(allocator: allocator)
    let p = MTL4RenderPassDescriptor()
    p.colorAttachments[0].texture = t
    p.colorAttachments[0].loadAction = .load
    p.colorAttachments[0].storeAction = .store
    guard let e = commands.makeRenderCommandEncoder(descriptor: p) else { throw ToolError("no encoder") }
    for _ in 0..<times { hud.encode(into: e) }
    e.endEncoding()
    commands.endCommandBuffer()
    nonisolated(unsafe) var time = 0.0
    nonisolated(unsafe) var failure: (any Error)?
    let done = DispatchSemaphore(value: 0)
    let o = MTL4CommitOptions()
    o.addFeedbackHandler { f in
      time = (f.gpuEndTime - f.gpuStartTime) * 1000 / Double(times)
      failure = f.error
      done.signal()
    }
    queue.commit([commands], options: o)
    done.wait()
    if let failure { throw failure }
    return time
  }

  static func image(_ t: any MTLTexture) -> CGImage {
    let ctx = bitmap(t.width, t.height)
    t.getBytes(ctx.data!, bytesPerRow: ctx.bytesPerRow, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0)
    return ctx.makeImage()!
  }
}

func writePNG(_ image: CGImage, to path: String) throws {
  let url = URL(fileURLWithPath: path)
  try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
  guard let d = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { throw ToolError("cannot write \(path)") }
  CGImageDestinationAddImage(d, image, nil)
  guard CGImageDestinationFinalize(d) else { throw ToolError("cannot write \(path)") }
}

func loadImage(_ path: String) throws -> CGImage {
  guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil), let i = CGImageSourceCreateImageAtIndex(s, 0, nil)
  else { throw ToolError("cannot read \(path)") }
  return i
}
