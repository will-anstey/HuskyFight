import Foundation
import HFCore
import Metal

/// Keeps a shader from running when something that it reads was not given to it.
///
/// Metal 4 does not check this. A slot that nobody filled holds an old or random address, the GPU reads from there, and such a fault can
/// take the whole Mac down. It happened on 2026-12-25, when an older hf-view ran with newer shaders. So every pipeline is asked once what
/// it reads, and every call is compared with that before the frame goes to the GPU.
final class ShaderInputs: @unchecked Sendable {
  static let shared = ShaderInputs()

  private struct Needs {
    let name: String
    /// Keeps the pipeline alive, so that nothing else can get its identifier.
    let owner: AnyObject
    var buffers: UInt64 = 0, textures: UInt64 = 0
    /// Bytes of the type that the shader declares, for each buffer slot.
    var sizes: [(slot: Int, bytes: Int)] = []
  }
  private let known = Locked<[ObjectIdentifier: Needs]>([:])

  /// Makes Metal keep the list of inputs. Call before a pipeline is compiled.
  static func ask(_ d: MTL4PipelineDescriptor) {
    let o = d.options ?? MTL4PipelineOptions()
    o.shaderReflection = [.bindingInfo, .bufferTypeInfo]
    d.options = o
  }

  func learn(_ p: any MTLComputePipelineState) { add(p, p.label, p.reflection?.bindings) }
  func learn(_ p: any MTLRenderPipelineState) {
    add(p, p.label, p.reflection.map { $0.vertexBindings + $0.fragmentBindings + $0.objectBindings + $0.meshBindings })
  }

  private func add(_ p: AnyObject, _ label: String?, _ bindings: [any MTLBinding]?) {
    let name = label ?? "a shader"
    guard let bindings else { Problems.shared.report("\(name): Metal does not say what it reads, so its calls are not checked"); return }
    var n = Needs(name: name, owner: p)
    for b in bindings where b.isUsed && b.index < 64 {
      switch b.type {
      case .texture: n.textures |= 1 << UInt64(b.index)
      case .buffer, .primitiveAccelerationStructure, .instanceAccelerationStructure, .visibleFunctionTable, .intersectionFunctionTable:
        n.buffers |= 1 << UInt64(b.index)
        if let q = b as? any MTLBufferBinding, q.bufferDataSize > 0 { n.sizes.append((b.index, q.bufferDataSize)) }
      default: break
      }
    }
    known.withLock { $0[ObjectIdentifier(p)] = n }
  }

  /// What is wrong with a call, or nil when the shader gets all that it reads.
  /// - Parameter size: how many bytes lie behind a buffer slot, if that is known.
  func complaint(_ p: AnyObject, buffers: UInt64, textures: UInt64, size: (Int) -> Int?) -> String? {
    guard let n = known.withLock({ $0[ObjectIdentifier(p)] }) else { return nil }
    if let i = Self.first(n.buffers & ~buffers) { return "\(n.name) reads buffer \(i), which nobody has set. The shaders and the program do not belong together." }
    if let i = Self.first(n.textures & ~textures) { return "\(n.name) reads texture \(i), which nobody has set. The shaders and the program do not belong together." }
    for s in n.sizes { if let k = size(s.slot), k < s.bytes { return "\(n.name) reads \(s.bytes) bytes from buffer \(s.slot), which has only \(k). The shaders and the program do not belong together." } }
    return nil
  }

  private static func first(_ mask: UInt64) -> Int? { mask == 0 ? nil : mask.trailingZeroBitCount }

  /// Refuses shaders that have changed since this program was built, because nobody can tell whether they still fit.
  /// Whoever works on shaders sets HF_LIVE_SHADERS=1. An app bundle is packed together with its shaders and needs no check.
  static func checkAge() throws {
    let e = ProcessInfo.processInfo.environment
    if e["HF_LIVE_SHADERS"] == "1" || AssetLocator.root.path.hasPrefix(Bundle.main.bundlePath + "/") && Bundle.main.bundlePath.hasSuffix(".app") { return }
    func changed(_ u: URL) -> Date { (try? u.resolvingSymlinksInPath().resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast }
    guard let program = Bundle.main.executableURL.map(changed) else { return }
    let files = (try? FileManager.default.contentsOfDirectory(at: AssetLocator.root.appending(path: "Shaders"), includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    if let f = files.filter({ $0.pathExtension == "metal" }).max(by: { changed($0) < changed($1) }), changed(f) > program.addingTimeInterval(1) {
      throw RenderError.shader("\(f.lastPathComponent) is newer than this program. Build again, use build/hf-view, or set HF_LIVE_SHADERS=1 if you are working on the shaders.")
    }
  }
}

/// An argument table that remembers what was put into it.
final class ArgumentTable: @unchecked Sendable {
  let raw: any MTL4ArgumentTable
  private(set) var buffers: UInt64 = 0, textures: UInt64 = 0
  private(set) var addresses: [UInt64]

  init(_ raw: any MTL4ArgumentTable, buffers: Int) { self.raw = raw; addresses = [UInt64](repeating: 0, count: buffers) }

  func setAddress(_ a: UInt64, index: Int) {
    raw.setAddress(a, index: index)
    addresses[index] = a
    if a != 0 { buffers |= 1 << UInt64(index) }
  }
  func setResource(_ r: MTLResourceID, bufferIndex i: Int) { raw.setResource(r, bufferIndex: i); addresses[i] = 0; buffers |= 1 << UInt64(i) }
  func setTexture(_ r: MTLResourceID, index: Int) { raw.setTexture(r, index: index); textures |= 1 << UInt64(index) }

  /// What an earlier call left behind does not count any more.
  func forget() { (buffers, textures) = (0, 0) }
}

extension MTL4ComputeCommandEncoder {
  /// Runs a shader with a table of its own, for work outside of frames.
  func dispatch(_ p: any MTLComputePipelineState, _ t: ArgumentTable, _ size: SIMD3<Int>, group: SIMD3<Int> = SIMD3(8, 8, 1)) throws {
    if let c = ShaderInputs.shared.complaint(p, buffers: t.buffers, textures: t.textures, size: { _ in nil }) { throw RenderError.shader(c) }
    if size.min() < 1 { return }
    setComputePipelineState(p)
    setArgumentTable(t.raw)
    dispatchThreads(threadsPerGrid: MTLSize(width: size.x, height: size.y, depth: size.z), threadsPerThreadgroup: MTLSize(width: group.x, height: group.y, depth: group.z))
  }
}
