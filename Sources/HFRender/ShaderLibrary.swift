import Foundation
import HFCore
import Metal

/// Compiles Shaders/*.metal when the renderer starts. Each module becomes its own library, so an error in one leaves the rest usable.
/// A module is a list of files that are joined in order. Common.metal always comes first.
final class ShaderLibrary: @unchecked Sendable {
  private let gpu: GPU
  private let libraries = Locked<[String: Result<any MTLLibrary, RenderError>]>([:])

  init(_ gpu: GPU) { self.gpu = gpu }

  /// Compiles several modules at the same time. Errors surface when a function is requested.
  func preload(_ modules: [[String]]) {
    DispatchQueue.concurrentPerform(iterations: modules.count) { _ = try? library(modules[$0]) }
  }

  func library(_ files: [String]) throws -> any MTLLibrary {
    let name = files.joined(separator: "+")
    if let r = libraries.withLock({ $0[name] }) { return try r.get() }
    let r: Result<any MTLLibrary, RenderError>
    do {
      var source = ""
      for f in ["Common"] + files {
        let text = try String(contentsOf: AssetLocator.shader(f + ".metal"), encoding: .utf8)
        source += "#line 1 \"\(f).metal\"\n" + text + "\n"
      }
      let options = MTLCompileOptions()
      options.languageVersion = .version4_0
      let d = MTL4LibraryDescriptor()
      d.name = name
      d.source = source
      d.options = options
      r = .success(try gpu.compiler.makeLibrary(descriptor: d))
    } catch { r = .failure(.shader("\(name): \(error.localizedDescription)")) }
    libraries.withLock { $0[name] = r }
    return try r.get()
  }

  func function(_ name: String, _ files: [String], constants: [Bool] = []) throws -> MTL4FunctionDescriptor {
    let f = MTL4LibraryFunctionDescriptor()
    f.library = try library(files)
    f.name = name
    if constants.isEmpty { return f }
    let v = MTLFunctionConstantValues()
    for (i, c) in constants.enumerated() { var c = c; v.setConstantValue(&c, type: .bool, index: i) }
    let s = MTL4SpecializedFunctionDescriptor()
    s.functionDescriptor = f
    s.constantValues = v
    return s
  }

  func compute(_ name: String, _ files: [String], constants: [Bool] = []) throws -> any MTLComputePipelineState {
    let d = MTL4ComputePipelineDescriptor()
    d.label = name
    d.computeFunctionDescriptor = try function(name, files, constants: constants)
    do { return try gpu.pipeline(d) } catch { throw RenderError.shader("\(name): \(error.localizedDescription)") }
  }

  func mesh(_ label: String, object: MTL4FunctionDescriptor, mesh: MTL4FunctionDescriptor, fragment: MTL4FunctionDescriptor, formats: [MTLPixelFormat]) throws -> any MTLRenderPipelineState {
    let d = MTL4MeshRenderPipelineDescriptor()
    d.label = label
    d.objectFunctionDescriptor = object
    d.meshFunctionDescriptor = mesh
    d.fragmentFunctionDescriptor = fragment
    d.maxTotalThreadsPerObjectThreadgroup = 32
    d.maxTotalThreadsPerMeshThreadgroup = 64
    d.maxTotalThreadgroupsPerMeshGrid = 32
    for (i, f) in formats.enumerated() { d.colorAttachments[i].pixelFormat = f }
    do { return try gpu.renderPipeline(d) } catch { throw RenderError.shader("\(label): \(error.localizedDescription)") }
  }

  func fullScreen(_ fragment: String, _ files: [String], format: MTLPixelFormat, vertex: String = "fullScreenVertex") throws -> any MTLRenderPipelineState {
    let d = MTL4RenderPipelineDescriptor()
    d.label = fragment
    d.vertexFunctionDescriptor = try function(vertex, files)
    d.fragmentFunctionDescriptor = try function(fragment, files)
    d.inputPrimitiveTopology = .triangle
    d.colorAttachments[0].pixelFormat = format
    do { return try gpu.renderPipeline(d) } catch { throw RenderError.shader("\(fragment): \(error.localizedDescription)") }
  }
}

/// Things that are compiled in parallel at start-up: one closure for each pipeline.
final class PipelineBatch: @unchecked Sendable {
  private var jobs: [@Sendable () throws -> Void] = []
  private let errors = Locked<[String]>([])

  func add(_ job: @escaping @Sendable () throws -> Void) { jobs.append(job) }

  /// Runs everything and reports all errors together.
  func run() throws {
    let jobs = jobs
    DispatchQueue.concurrentPerform(iterations: jobs.count) { i in
      do { try jobs[i]() } catch { errors.withLock { $0.append("\(error)") } }
    }
    let e = errors.withLock { $0 }
    if !e.isEmpty { throw RenderError.shader(Array(Set(e)).sorted().joined(separator: "\n")) }
  }
}
