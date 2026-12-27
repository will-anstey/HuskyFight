import CoreGraphics
import Foundation
import HFCore
import Metal
import simd

/// Draws a HUDDrawList over the finished frame, at native resolution, in a render pass that the caller owns.
///
///     let hud = try HUDRenderer(device: device, pixelFormat: texture.pixelFormat)
///     queue.addResidencySet(hud.residencySet)
///     // every picture
///     hud.prepare(list, width: texture.width, height: texture.height)
///     hud.encode(into: finalPassEncoder)      // colour attachment 0 holds the scene
///
/// That is for tools, which wait for the GPU after each picture. The renderer has several frames on their way. It gives each a slot, and says
/// with `begin` when the GPU is done with everything that was drawn from one.
///
/// The fragment shader reads the attachment from tile memory to blend, so HUD and scene composite can share one pass.
///
/// Conventions for the draw list:
/// - Colours are sRGB encoded with straight alpha, like SwiftUI's `Color(red:green:blue:)`. 1 is UI white, see `whiteLevel`.
/// - `text` is placed by the top of its line. The baseline is 0.967 em lower. `shadow` is the opacity of a soft dark halo.
/// - Rectangles and unrotated images snap to whole pixels. Lines and arcs do not.
/// - Images are PNG files in Assets/ui, named by path without extension, and "minimap". Names that start with "fx/" are
///   drawn by the shader, and take their parameters from uvMin and uvMax. `Effect` lists them.
public final class HUDRenderer: @unchecked Sendable {
  public enum Failure: Error, CustomStringConvertible {
    case resource(String), shader(String)
    public var description: String {
      switch self {
      case .resource(let s): "could not create \(s)"
      case .shader(let s): "HUD shader: \(s)"
      }
    }
  }

  /// Primaries of the target. HUD colours are given in sRGB.
  public enum Gamut: Sendable { case sRGB, displayP3 }

  /// Procedural images. Lengths are in points; positions are relative to the image's centre, in points.
  enum Effect: String {
    /// Soft shadow of a rounded rectangle. uvMin.x: blur radius.
    case shadow = "fx/shadow"
    /// Fades out towards the ends. uvMin: share of the width used by the left and right fade. 1 - uvMax: share of the
    /// height used by the top and bottom fade.
    case fade = "fx/fade"
    /// Everything outside a circle, as drifting snow with a bright front. uvMin: centre, uvMax.x: radius.
    case storm = "fx/storm"
    /// Outline of a circle, clipped to the image. uvMin: centre, uvMax.x: radius, uvMax.y: line width.
    case ring = "fx/ring"
    /// View cone that opens upwards from the centre. uvMin.x: half of the opening angle in radians.
    case cone = "fx/cone"
    /// Round glow.
    case glow = "fx/glow"
    /// Navigation arrow pointing up. `radius` grows the outline.
    case arrow = "fx/arrow"
    /// Triangle pointing up. `radius` rounds the corners outwards.
    case triangle = "fx/triangle"
    /// Parallelogram. uvMin.x: how far the top edge leans to the right. uvMax.y: brightness at the bottom, 1 at the top.
    case slant = "fx/slant"
    /// Snow crystal. uvMin.x: half thickness of the arms relative to the radius, 0.08 by default.
    case flake = "fx/flake"
  }

  private struct Instance {
    var center = SIMD2<Float>(0, 0)
    var extent = SIMD2<Float>(0, 0)
    var axis = SIMD2<Float>(1, 0)
    var shape = SIMD2<Float>(0, 0)
    var uv = SIMD4<Float>(0, 0, 1, 1)
    var clip = SIMD4<Float>(0, 0, 0, 0)
    var top = SIMD4<Float16>(0, 0, 0, 0)
    var bottom = SIMD4<Float16>(0, 0, 0, 0)
    var border = SIMD4<Float16>(0, 0, 0, 0)
    var kind: UInt32 = 0
    var texture: UInt32 = 0
  }

  private struct Uniforms {
    var toClip: SIMD2<Float>
    var white: Float
    var time: Float
    var gamut: simd_float3x3
  }

  private enum Kind {
    static let rect: UInt32 = 0, glyph: UInt32 = 1, emoji: UInt32 = 2, image: UInt32 = 3, line: UInt32 = 4, arc: UInt32 = 5
    static let effects: [String: (Effect, UInt32)] = [
      Effect.shadow.rawValue: (.shadow, 6), Effect.fade.rawValue: (.fade, 7), Effect.storm.rawValue: (.storm, 8), Effect.ring.rawValue: (.ring, 9),
      Effect.cone.rawValue: (.cone, 10), Effect.glow.rawValue: (.glow, 11), Effect.arrow.rawValue: (.arrow, 12), Effect.triangle.rawValue: (.triangle, 13),
      Effect.slant.rawValue: (.slant, 14), Effect.flake.rawValue: (.flake, 15),
    ]
  }

  /// Everything that the GPU reads. Add it to the command queue, or use it on each command buffer.
  public var residencySet: any MTLResidencySet { resident.set }
  /// Linear value of UI white. 1 for an SDR target. With extended range, 1 is the display's SDR white.
  public var whiteLevel: Float = 1
  public var gamut = Gamut.sRGB
  /// CPU time of the last `prepare`.
  public private(set) var prepareMilliseconds: Double = 0
  /// Quads in the last prepared frame.
  public private(set) var instanceCount = 0

  private let device: any MTLDevice
  private let pipeline: any MTLRenderPipelineState
  private let arguments: any MTL4ArgumentTable
  private let atlas: HUDGlyphAtlas
  private let images: HUDImageStore
  /// Also keeps what is replaced until the GPU is done with it.
  private let resident: Residency
  private var residencyChanged = false
  /// By slot, one page for each picture of a frame: Uniforms, then from `header` on Instances.
  private var pages: [[any MTLBuffer]]
  private static let header = 256
  /// How many pages of each slot are in use.
  private var taken: [Int]
  /// The one that was prepared last.
  private var page: any MTLBuffer
  private var clips: [SIMD4<Float>] = []
  private let start = DispatchTime.now().uptimeNanoseconds

  /// For tools that wait for the GPU after each picture.
  public convenience init(device: any MTLDevice, pixelFormat: MTLPixelFormat) throws {
    try self.init(device: device, pixelFormat: pixelFormat, slots: 1, resident: Residency(device, nil, "HUD"), compiler: device.makeCompiler(descriptor: MTL4CompilerDescriptor()))
  }

  /// - Parameter slots: how many frames can be on their way at the same time.
  /// - Parameter resident: gets everything that the GPU reads.
  init(device: any MTLDevice, pixelFormat: MTLPixelFormat, slots: Int, resident: Residency, compiler: any MTL4Compiler) throws {
    precondition(MemoryLayout<Instance>.stride == 96 && MemoryLayout<Uniforms>.stride == 64)
    self.device = device
    self.resident = resident

    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = MTL4LibraryDescriptor()
    library.name = "HUD"
    library.source = try String(contentsOf: AssetLocator.shader("HUD.metal"), encoding: .utf8)
    library.options = options
    let d = MTL4RenderPipelineDescriptor()
    d.label = "HUD"
    let code = try compiler.makeLibrary(descriptor: library)
    func function(_ name: String) -> MTL4LibraryFunctionDescriptor {
      let f = MTL4LibraryFunctionDescriptor()
      f.library = code
      f.name = name
      return f
    }
    d.vertexFunctionDescriptor = function("hud_vertex")
    d.fragmentFunctionDescriptor = function("hud_fragment")
    d.inputPrimitiveTopology = .triangle
    d.colorAttachments[0].pixelFormat = pixelFormat
    ShaderInputs.ask(d)
    pipeline = try compiler.makeRenderPipelineState(descriptor: d)
    ShaderInputs.shared.learn(pipeline)
    // What `encode` sets: instances, uniforms and the image table, and the two atlases.
    let sizes = [MemoryLayout<Instance>.stride, MemoryLayout<Uniforms>.stride]
    if let c = ShaderInputs.shared.complaint(pipeline, buffers: 0b111, textures: 0b11, size: { $0 < 2 ? sizes[$0] : nil }) { throw RenderError.shader(c) }

    let a = MTL4ArgumentTableDescriptor()
    a.label = "HUD"
    a.maxBufferBindCount = 3
    a.maxTextureBindCount = 2
    arguments = try device.makeArgumentTable(descriptor: a)

    pages = try (0..<slots).map { _ in [try Self.page(device)] }
    taken = [Int](repeating: 0, count: slots)
    page = pages[0][0]
    atlas = try HUDGlyphAtlas(device: device)
    images = try HUDImageStore(device: device)
    for b in pages.joined() { resident.add(b) }
    for a in [images.table, atlas.coverage, atlas.color] as [any MTLAllocation] { resident.add(a) }
    resident.commit()
    atlas.onReplace = { [unowned self] old, new in
      resident.remove(old)
      for t in new { resident.add(t) }
      residencyChanged = true
    }
    images.loadAssets()
  }

  private static func page(_ device: any MTLDevice, instances: Int = 4096) throws -> any MTLBuffer {
    guard let b = device.makeBuffer(length: header + instances * MemoryLayout<Instance>.stride, options: [.storageModeShared, .cpuCacheModeWriteCombined]) else { throw Failure.resource("HUD page") }
    b.label = "HUD page"
    return b
  }

  /// Adds or replaces an image. Can be called from any thread.
  public func setImage(_ image: CGImage, named name: String) { images.add(image, name: name) }

  /// Width in points, as drawn. For tools: the layout measures by itself, see HUDText in HFUI.
  public func textWidth(_ s: String, size: Float, font: HUDFont, scale: Float) -> Float {
    atlas.beginFrame(scale: scale)
    return atlas.shape(s, font: font, size: size).width
  }

  /// Blocks until the images in Assets/ui are loaded. Only offline tools need this.
  public func waitForImages() { images.waitUntilLoaded() }

  // MARK: CPU side

  @inline(__always) private static func linear(_ c: SIMD4<Float>) -> SIMD4<Float16> {
    // Cubic fit of the sRGB curve, within 0.2 % over 0...1.
    let l = c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878)
    return SIMD4<Float16>(SIMD4(l.x, l.y, l.z, min(max(c.w, 0), 1)))
  }

  /// Turns the list into quads and rasterises glyphs that are new. For tools: the GPU has to be done with everything that came before.
  public func prepare(_ list: HUDDrawList, width: Int, height: Int) {
    resident.nextFrame()
    begin(slot: 0)
    prepare(list, width: width, height: height, slot: 0)
  }

  /// Lets a frame use the pages of a slot from the start. Call when the GPU is done with the last frame that had it.
  func begin(slot: Int) { taken[slot] = 0 }

  /// The same as the other `prepare`, for one picture of a frame. Call on the thread that encodes.
  func prepare(_ list: HUDDrawList, width: Int, height: Int, slot: Int) {
    let t0 = DispatchTime.now().uptimeNanoseconds, place = taken[slot]
    instanceCount = 0
    if place == pages[slot].count {
      guard let b = try? Self.page(device) else { return }
      pages[slot].append(b)
      resident.add(b)
      residencyChanged = true
    }
    taken[slot] += 1
    page = pages[slot][place]
    let new = images.collect()
    for t in new { resident.add(t) }
    residencyChanged = residencyChanged || !new.isEmpty
    let scale = Float(width) / max(list.size.x, 1)
    atlas.beginFrame(scale: scale)

    let full = SIMD4<Float>(0, 0, Float(width), Float(height))
    var clip = full, count = 0
    func rows(_ b: any MTLBuffer) -> UnsafeMutableBufferPointer<Instance> {
      let n = (b.length - Self.header) / MemoryLayout<Instance>.stride
      return UnsafeMutableBufferPointer(start: (b.contents() + Self.header).bindMemory(to: Instance.self, capacity: n), count: n)
    }
    var out = rows(page)

    func reserve(_ n: Int) -> Bool {
      if count + n <= out.count { return true }
      guard let b = try? Self.page(device, instances: max(out.count * 2, count + n)) else { return false }
      b.contents().copyMemory(from: page.contents(), byteCount: Self.header + count * MemoryLayout<Instance>.stride)
      resident.remove([page])
      resident.add(b)
      residencyChanged = true
      pages[slot][place] = b
      page = b
      out = rows(b)
      return true
    }

    /// Whole pixels, keeping squares square.
    func snapped(_ lo: SIMD2<Float>, _ hi: SIMD2<Float>) -> (center: SIMD2<Float>, extent: SIMD2<Float>) {
      let a = (lo * scale).rounded(.toNearestOrAwayFromZero), size = (hi - lo) * scale
      var b = (hi * scale).rounded(.toNearestOrAwayFromZero)
      if abs(size.x - size.y) < 0.01 { b = a + size.rounded(.toNearestOrAwayFromZero) }
      b = simd_max(b, a + 1)
      return ((a + b) * 0.5, (b - a) * 0.5)
    }

    func add(_ command: HUDDrawList.Command) {
      switch command {
      case let .rect(lo, hi, radius, top, bottom, border, borderColor):
        if hi.x <= lo.x || hi.y <= lo.y { return }
        var i = Instance()
        (i.center, i.extent) = snapped(lo, hi)
        i.shape = SIMD2(radius * scale, border > 0 ? max(1, (border * scale).rounded()) : 0)
        i.top = Self.linear(top)
        i.bottom = Self.linear(bottom)
        i.border = Self.linear(borderColor)
        i.clip = clip
        guard reserve(1) else { return }
        out[count] = i
        count += 1

      case let .text(string, at, size, font, align, color, shadow):
        if color.w <= 0.004 || size <= 0 || string.isEmpty { return }
        let q = atlas.quantize(size), ratio = size / q
        let shaped = atlas.shape(string, font: font, size: q)
        var x = at.x * scale
        if align != .left { x -= shaped.width * ratio * scale * (align == .center ? 0.5 : 1) }
        let y = ((at.y + size * 0.96679) * scale).rounded()
        let exact = abs(ratio - 1) < 0.002
        var pen = SIMD2(x, y)
        var phase = 0
        if exact {
          let steps = (x * 4).rounded()
          phase = ((Int(steps) % 4) + 4) % 4
          pen.x = (steps - Float(phase)) * 0.25
        }
        func emit(_ quads: [HUDGlyphQuad], _ origin: SIMD2<Float>, _ c: SIMD4<Float16>) {
          guard reserve(quads.count) else { return }
          for g in quads {
            var i = Instance()
            i.center = origin + g.offset * (exact ? 1 : ratio)
            i.extent = g.extent * (exact ? 1 : ratio)
            i.uv = g.uv
            i.top = c
            i.clip = clip
            i.kind = g.emoji ? Kind.emoji : Kind.glyph
            out[count] = i
            count += 1
          }
        }
        if shadow > 0 {
          let dark = SIMD4<Float16>(0.002, 0.004, 0.009, Float16(min(1, shadow) * min(color.w, 1)))
          emit(atlas.softQuads(shaped), SIMD2(pen.x + (exact ? Float(phase) * 0.25 : 0), pen.y + max(1, (size * scale * 0.035).rounded())), dark)
        }
        emit(atlas.quads(shaped, phase: phase), pen, Self.linear(color))

      case let .image(name, lo, hi, uvMin, uvMax, rotation, radius, tint):
        if tint.w <= 0.002 || hi.x <= lo.x || hi.y <= lo.y { return }
        var i = Instance()
        i.top = Self.linear(tint)
        i.clip = clip
        i.center = (lo + hi) * 0.5 * scale
        i.extent = (hi - lo) * 0.5 * scale
        i.shape.x = radius * scale
        if rotation != 0 { i.axis = SIMD2(cos(rotation), sin(rotation)) }
        if let (effect, kind) = Kind.effects[name] {
          i.kind = kind
          switch effect {
          case .shadow: i.uv = SIMD4(max(0.5, uvMin.x * scale), 0, 0, 0)
          case .fade: (i.center, i.extent) = snapped(lo, hi); i.uv = SIMD4(uvMin.x, uvMin.y, 1 - uvMax.x, 1 - uvMax.y)
          case .storm: i.uv = SIMD4(uvMin.x * scale, uvMin.y * scale, uvMax.x * scale, scale)
          case .ring: i.uv = SIMD4(uvMin.x * scale, uvMin.y * scale, uvMax.x * scale, uvMax.y * scale * 0.5)
          case .cone: i.uv = SIMD4(cos(uvMin.x), sin(uvMin.x), 0, 0)
          case .slant: i.uv = SIMD4(uvMin.x * scale, uvMax.y, 0, 0)
          case .flake: i.uv = SIMD4(uvMin.x > 0 ? uvMin.x : 0.08, 0, 0, 0)
          case .glow, .arrow, .triangle: break
          }
        } else {
          guard let index = images.index(of: name) else { return }
          if rotation == 0 { (i.center, i.extent) = snapped(lo, hi) }
          i.kind = Kind.image
          i.texture = index
          i.uv = SIMD4(uvMin.x, uvMin.y, uvMax.x, uvMax.y)
        }
        guard reserve(1) else { return }
        out[count] = i
        count += 1

      case let .line(a, b, width, color):
        let d = (b - a) * scale, length = simd_length(d)
        if length < 0.01 { return }
        var i = Instance()
        i.center = (a + b) * 0.5 * scale
        i.extent = SIMD2(length * 0.5, width * scale * 0.5)
        i.axis = d / length
        i.top = Self.linear(color)
        i.clip = clip
        i.kind = Kind.line
        guard reserve(1) else { return }
        out[count] = i
        count += 1

      case let .arc(center, radius, width, start, end, color):
        let sweep = end - start
        if sweep <= 0.0001 { return }
        var i = Instance()
        i.center = center * scale
        i.shape = SIMD2(radius, width * 0.5) * scale
        i.extent = SIMD2(repeating: (radius + width * 0.5) * scale)
        i.top = Self.linear(color)
        i.clip = clip
        i.kind = Kind.arc
        if sweep >= 2 * .pi - 0.0005 { i.uv = SIMD4(0, 0, 0, 1) } else {
          let mid = (start + end) * 0.5
          i.axis = SIMD2(cos(mid), sin(mid))
          i.uv = SIMD4(cos(sweep * 0.5), sin(sweep * 0.5), 0, 0)
        }
        guard reserve(1) else { return }
        out[count] = i
        count += 1

      case let .pushClip(lo, hi):
        clips.append(clip)
        let a = (lo * scale).rounded(.toNearestOrAwayFromZero), b = (hi * scale).rounded(.toNearestOrAwayFromZero)
        clip = SIMD4(max(clip.x, a.x), max(clip.y, a.y), min(clip.z, b.x), min(clip.w, b.y))
        clip.z = max(clip.z, clip.x)
        clip.w = max(clip.w, clip.y)

      case .popClip:
        clip = clips.popLast() ?? full
      }
    }

    // A second pass is only needed when new glyphs overflow the atlas.
    repeat {
      clips.removeAll(keepingCapacity: true)
      clip = full
      count = 0
      for command in list.commands { add(command) }
    } while atlas.makeRoom()
    instanceCount = count

    let p3 = simd_float3x3(columns: (SIMD3(0.8224621, 0.0331942, 0.0170827), SIMD3(0.1775380, 0.9668058, 0.0723974), SIMD3(0, 0, 0.9105199)))
    let u = Uniforms(toClip: SIMD2(2 / Float(width), 2 / Float(height)), white: whiteLevel, time: Float(Double((t0 - start) % 3_600_000_000_000) * 1e-9),
                     gamut: gamut == .displayP3 ? p3 : matrix_identity_float3x3)
    page.contents().storeBytes(of: u, as: Uniforms.self)
    if residencyChanged { resident.commit(); residencyChanged = false }
    prepareMilliseconds = Double(DispatchTime.now().uptimeNanoseconds - t0) * 1e-6
  }

  // MARK: GPU side

  /// Draws the prepared list. Changes the encoder's pipeline, argument table, cull mode and viewport.
  public func encode(into e: any MTL4RenderCommandEncoder) {
    if instanceCount == 0 { return }
    e.pushDebugGroup("HUD")
    e.setRenderPipelineState(pipeline)
    e.setCullMode(.none)
    arguments.setAddress(page.gpuAddress + UInt64(Self.header), index: 0)
    arguments.setAddress(page.gpuAddress, index: 1)
    arguments.setAddress(images.table.gpuAddress, index: 2)
    arguments.setTexture(atlas.coverage.gpuResourceID, index: 0)
    arguments.setTexture(atlas.color.gpuResourceID, index: 1)
    e.setArgumentTable(arguments, stages: [.vertex, .fragment])
    e.drawPrimitives(primitiveType: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: instanceCount)
    e.popDebugGroup()
  }
}
