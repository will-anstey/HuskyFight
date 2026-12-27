import Foundation
import HFCore
import Metal
import simd

/// A mesh as the CPU remembers it.
struct MeshInfo {
  var name: String
  var bounds: AABB
  var glow: [GlowingTriangle]
  var skin: SkinInfo?
  /// How many panes of glass it has. See GlassPane.
  var panes = 0
}

struct SkinInfo {
  struct Lod { var maxDistance: Float; var vertexStart: Int; var vertexCount: Int; var request: BLASRequest?; var template: (any MTLAccelerationStructure)? }
  var positions: UInt64
  var attributes: UInt64
  /// Eight bytes for each vertex: four joints, four weights.
  var influences: UInt64
  var lods: [Lod]
}

/// A part of the world that appears and disappears as a whole.
struct WorldSection { var bounds: AABB; var drawDistance: Float; var first: Int; var count: Int }

/// Everything about the world that lives on the GPU: meshes, static instances, acceleration structures and lights.
final class SceneStore: @unchecked Sendable {
  static let maxMeshes = 24576, maxGeometries = 1 << 19, maxDynamic = 8192, maxDynamicLights = 64

  let gpu: GPU
  let materials: MaterialLibrary
  let arena: BufferArena
  let builder: MeshBuilder
  let acceleration: AccelerationStore
  /// Ground that grows blades of grass near the camera. See Effects/Grass.swift.
  let grass = GrassField()
  let meshTable: any MTLBuffer
  let geometryTable: any MTLBuffer
  private(set) var instanceBuffer: any MTLBuffer
  private(set) var lightBuffer: any MTLBuffer
  /// Which level of detail each static instance shows. The GPU keeps it from frame to frame, see cullInstances.
  private(set) var levels: any MTLBuffer
  /// The number of panes in the world, then a bit for each that is gone.
  private(set) var brokenPanes: any MTLBuffer
  private var panes = 0, broken: [UInt32] = []
  private(set) var grid: LightGrid?
  private(set) var openSky: (map: any MTLTexture, area: SIMD4<Float>)?
  private(set) var sections: [WorldSection] = []
  /// The space that the rooms of each building take up.
  private var buildings: [AABB] = []
  private(set) var staticInstances = 0
  private(set) var staticLights = 0
  private(set) var triangles = 0

  private struct State {
    var infos: [MeshInfo] = []
    var names: [String: Int] = [:]
    var geometries = 0
    var pending: [BLASRequest] = []
    var unknown: Set<String> = []
  }
  private let state = Locked(State())
  private let shaders: ShaderLibrary
  private let modules = ["Loading"]

  init(_ gpu: GPU, shaders: ShaderLibrary) throws {
    self.gpu = gpu
    self.shaders = shaders
    materials = try MaterialLibrary(gpu)
    arena = BufferArena(gpu, "geometry")
    builder = MeshBuilder(arena: arena, materials: materials)
    acceleration = AccelerationStore(gpu)
    meshTable = try gpu.buffer(Self.maxMeshes * MemoryLayout<MeshGPU>.stride, "meshes", in: gpu.scene)
    geometryTable = try gpu.buffer(Self.maxGeometries * MemoryLayout<RTGeometry>.stride, "ray geometry", in: gpu.scene)
    instanceBuffer = try gpu.buffer(GPU.framesInFlight * Self.maxDynamic * MemoryLayout<InstanceGPU>.stride, "instances", in: gpu.scene)
    lightBuffer = try gpu.buffer(GPU.framesInFlight * Self.maxDynamicLights * MemoryLayout<LightGPU>.stride, "lights", in: gpu.scene)
    levels = try gpu.buffer(4, "levels of detail", in: gpu.scene)
    brokenPanes = try gpu.buffer(4, "broken panes", in: gpu.scene)
    memset(brokenPanes.contents(), 0, brokenPanes.length)
  }

  func info(_ mesh: Int) -> MeshInfo { state.withLock { $0.infos[mesh] } }
  /// How many rows of their tables meshes and their parts have.
  var used: (meshes: Int, geometries: Int) { state.withLock { ($0.infos.count, $0.geometries) } }
  func mesh(named name: String) -> Int? { state.withLock { $0.names[name] } }

  /// First dynamic instance of a frame slot. Static instances come before all of them.
  func dynamicBase(slot: Int) -> Int { staticInstances + slot * Self.maxDynamic }
  func dynamicLightBase(slot: Int) -> Int { staticLights + slot * Self.maxDynamicLights }

  // MARK: Meshes

  @discardableResult
  func add(_ r: MeshBuilder.Result, name: String, skin: SkinInfo? = nil, panes: Int = 0) throws -> Int {
    try state.withLock { s in
      let index = s.infos.count, base = s.geometries
      guard index < Self.maxMeshes, base + r.geometry.count <= Self.maxGeometries else { throw RenderError.resource("another mesh: the tables are full") }
      s.geometries += r.geometry.count
      let g = geometryTable.contents().bindMemory(to: RTGeometry.self, capacity: Self.maxGeometries)
      for (i, x) in r.geometry.enumerated() { g[base + i] = x }
      var m = r.gpu
      func shift(_ l: inout LodGPU) { l.rtGeometry.0 += UInt32(base); l.rtGeometry.1 += UInt32(base); l.rtGeometry.2 += UInt32(base) }
      shift(&m.lods.0); shift(&m.lods.1); shift(&m.lods.2); shift(&m.lods.3)
      meshTable.contents().bindMemory(to: MeshGPU.self, capacity: Self.maxMeshes)[index] = m
      let bounds = AABB(min: SIMD3(m.boundsMin), max: SIMD3(m.boundsMax))
      s.infos.append(MeshInfo(name: name, bounds: bounds, glow: r.glow, skin: skin, panes: panes))
      s.names[name] = index
      for var b in r.blas { b.mesh = index; s.pending.append(b) }
      triangles += r.triangles
      return index
    }
  }

  /// Builds the acceleration structures of all meshes added since the last call.
  func buildAccelerationStructures(progress: (Float) -> Void = { _ in }) throws {
    let pending = state.withLock { s in let p = s.pending; s.pending = []; return p }
    let isSkin = pending.map { info($0.mesh).skin != nil }
    let rigid = pending.indices.filter { !isSkin[$0] && pending[$0].geometry != .alpha }.map { pending[$0] }, soft = pending.indices.filter { isSkin[$0] }.map { pending[$0] }
    let rows = meshTable.contents().bindMemory(to: MeshGPU.self, capacity: Self.maxMeshes)
    for (r, a) in zip(rigid, try acceleration.build(rigid, progress: progress)) {
      withUnsafeMutablePointer(to: &rows[r.mesh].lods) {
        $0.withMemoryRebound(to: LodGPU.self, capacity: 4) { lods in
          withUnsafeMutablePointer(to: &lods[r.lod].blas) { $0.withMemoryRebound(to: MTLResourceID.self, capacity: 3) { $0[r.geometry.rawValue] = a.gpuResourceID } }
        }
      }
    }
    // Of all alpha tested things only leaves matter to rays. Lettering and wire mesh do not.
    let table = geometryTable.contents().bindMemory(to: RTGeometry.self, capacity: Self.maxGeometries)
    try buildLeaves(pending.indices.filter { !isSkin[$0] && pending[$0].geometry == .alpha }.map { pending[$0] }.filter { r in
      let first = firstGeometry(r)
      return r.parts.indices.contains { materials.flags(Int(table[first + $0].material)).contains(.foliage) }
    })
    // Characters keep theirs as templates that are refitted for each instance.
    let templates = try acceleration.build(soft, refit: true)
    state.withLock { s in
      for (r, a) in zip(soft, templates) { s.infos[r.mesh].skin!.lods[r.lod].request = r; s.infos[r.mesh].skin!.lods[r.lod].template = a }
    }
  }

  /// The first row of the alpha tested part of a mesh in the geometry table.
  private func firstGeometry(_ r: BLASRequest) -> Int {
    var l = meshTable.contents().bindMemory(to: MeshGPU.self, capacity: Self.maxMeshes)[r.mesh].lods
    return withUnsafeMutablePointer(to: &l) { $0.withMemoryRebound(to: LodGPU.self, capacity: 4) { Int($0[r.lod].rtGeometry.1) } }
  }

  /// Must match LEAF_PIECES.
  private static let leafPieces = 16
  private struct LeafJob { var first: UInt32, count: UInt32, mesh: UInt32, geometry: UInt32 }

  /// Cuts leaves out of solid triangles for rays. Textures have to be there already. See cutLeaves.
  private func buildLeaves(_ requests: [BLASRequest]) throws {
    if requests.isEmpty { return }
    let rows = meshTable.contents().bindMemory(to: MeshGPU.self, capacity: Self.maxMeshes)
    let p = try shaders.compute("cutLeaves", modules), t = try gpu.argumentTable("leaves", buffers: 6, textures: 1)
    var next = 0
    while next < requests.count {
      var jobs: [LeafJob] = [], batch: [BLASRequest] = [], starts: [Int] = [], total = 0
      while next < requests.count, total < 1 << 16 {
        var r = requests[next]
        let first = UInt32(firstGeometry(r))
        starts.append(total)
        for (i, part) in r.parts.enumerated() {
          jobs.append(LeafJob(first: UInt32(total), count: UInt32(part.indexCount / 3), mesh: UInt32(r.mesh), geometry: first + UInt32(i)))
          r.parts[i].indexStart = (total - starts.last!) * 3
          total += part.indexCount / 3
        }
        r.pieces = Self.leafPieces
        batch.append(r)
        next += 1
      }
      let vertices = try gpu.buffer(total * Self.leafPieces * 36, "leaves for rays", .storageModePrivate, in: gpu.scene), list = try gpu.buffer(jobs.count * 16 + 16, "leaf jobs", in: gpu.scene)
      defer { gpu.scene.remove([vertices, list], idle: true) }
      list.contents().storeBytes(of: UInt32(jobs.count), as: UInt32.self)
      jobs.withUnsafeBytes { (list.contents() + 16).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
      for (i, a) in [list.gpuAddress + 16, list.gpuAddress, meshTable.gpuAddress, geometryTable.gpuAddress, materials.table.gpuAddress, vertices.gpuAddress].enumerated() { t.setAddress(a, index: i) }
      try gpu.run("leaves for rays") { try $0.dispatch(p, t, SIMD3(total * Self.leafPieces, 1, 1), group: SIMD3(64, 1, 1)) }
      for i in batch.indices { batch[i].positions = MTL4BufferRange(vertices, offset: starts[i] * Self.leafPieces * 36) }
      for (r, a) in zip(batch, try acceleration.build(batch)) {
        withUnsafeMutablePointer(to: &rows[r.mesh].lods) { $0.withMemoryRebound(to: LodGPU.self, capacity: 4) { $0[r.lod].blas.1 = unsafeBitCast(a.gpuResourceID, to: UInt64.self) } }
      }
    }
  }

  /// Uploads a prop or character file. Call `finishLoading` afterwards.
  @discardableResult
  func load(meshFile url: URL, name: String) throws -> Int {
    let f = try HFAFile(url: url), meta = try f.meta(MeshMeta.self)
    let source = try VertexSource(f, name: name), v = try builder.upload(source)
    let lods = meta.lods.map { LodSource(maxDistance: $0.maxDistance, submeshes: $0.submeshes) }
    var bounds = AABB.empty
    for i in 0..<source.vertexCount { bounds.grow(source.position(i)) }
    if bounds.isEmpty { bounds = AABB(min: SIMD3(), max: SIMD3()) }
    guard let joints = source.joints, let weights = source.weights else {
      return try add(try builder.build(v, lods: lods, bounds: bounds), name: name, panes: try GlassPane.list(f).count)
    }
    let b = try arena.allocate(source.vertexCount * 8), out = b.pointer.bindMemory(to: SIMD8<UInt8>.self, capacity: source.vertexCount)
    for i in 0..<source.vertexCount {
      out[i] = SIMD8(joints[i * 4], joints[i * 4 + 1], joints[i * 4 + 2], joints[i * 4 + 3], weights[i * 4], weights[i * 4 + 1], weights[i * 4 + 2], weights[i * 4 + 3])
    }
    let r = try builder.build(v, lods: lods, bounds: bounds, skinned: true)
    let ranges = [r.gpu.lods.0, r.gpu.lods.1, r.gpu.lods.2, r.gpu.lods.3].prefix(Int(r.gpu.lodCount))
    let skin = SkinInfo(positions: v.positions.address, attributes: v.attributes.address, influences: b.address,
                        lods: ranges.map { SkinInfo.Lod(maxDistance: $0.maxDistance, vertexStart: Int($0.vertexStart), vertexCount: Int($0.vertexCount)) })
    return try add(r, name: name, skin: skin)
  }

  /// Textures and acceleration structures for everything that was added.
  func finishLoading(progress: @escaping @Sendable (Float) -> Void = { _ in }) throws {
    materials.loadTextures { progress($0 * 0.6) }
    if materials.count > 0 {
      let p = try shaders.compute("measureMaterials", modules), t = try gpu.argumentTable("measure", buffers: 4, textures: 1)
      t.setAddress(materials.table.gpuAddress, index: 0)
      try gpu.run("measure materials") { try $0.dispatch(p, t, SIMD3(materials.count, 1, 1), group: SIMD3(16, 1, 1)) }
    }
    try buildAccelerationStructures { progress(0.6 + 0.4 * $0) }
  }

  /// Finds a prop, loading it if the world did not need it so far. Unknown names are reported once.
  func prop(_ name: String) -> Int? {
    if let i = mesh(named: name) { return i }
    if state.withLock({ $0.unknown.contains(name) }) { return nil }
    let url = AssetLocator.asset("props/\(name).hfa")
    if FileManager.default.fileExists(atPath: url.path) {
      do { let i = try load(meshFile: url, name: name); try finishLoading(); return i } catch { Problems.shared.report("prop \(name): \(error)") }
    } else { Problems.shared.report("prop \(name) is missing") }
    state.withLock { _ = $0.unknown.insert(name) }
    return nil
  }

  static func skinName(_ id: String) -> String { "skin/" + id }

  func skin(_ id: String, mesh file: String) -> Int? {
    let key = Self.skinName(id)
    if let i = mesh(named: key) { return i }
    if state.withLock({ $0.unknown.contains(key) }) { return nil }
    do { let i = try load(meshFile: AssetLocator.asset("characters/\(file).hfa"), name: key); try finishLoading(); return i } catch {
      Problems.shared.report("character \(id): \(error)")
      state.withLock { _ = $0.unknown.insert(key) }
      return nil
    }
  }

  // MARK: World

  /// Replaces the static world.
  func place(instances: [InstanceGPU], sections: [WorldSection], buildings: [AABB], lights: [LightGPU], panes fixed: Int) throws {
    // Trains and lifts have numbers of their own after those of the world, and the network sends 20 bits.
    let panes = max(fixed, 1 << 20)
    let bytes = MemoryLayout<InstanceGPU>.stride, lightBytes = MemoryLayout<LightGPU>.stride
    gpu.scene.remove([instanceBuffer, lightBuffer, levels, brokenPanes])
    brokenPanes = try gpu.buffer(4 + (panes + 31) / 32 * 4, "broken panes", in: gpu.scene)
    memset(brokenPanes.contents(), 0, brokenPanes.length)
    brokenPanes.contents().storeBytes(of: UInt32(panes), as: UInt32.self)
    (self.panes, broken) = (panes, [])
    instanceBuffer = try gpu.buffer((instances.count + GPU.framesInFlight * Self.maxDynamic) * bytes, "instances", in: gpu.scene)
    lightBuffer = try gpu.buffer((lights.count + GPU.framesInFlight * Self.maxDynamicLights) * lightBytes, "lights", in: gpu.scene)
    levels = try gpu.buffer(instances.count * 4, "levels of detail", in: gpu.scene)
    memset(levels.contents(), 0, levels.length)
    instances.withUnsafeBytes { if let p = $0.baseAddress { instanceBuffer.contents().copyMemory(from: p, byteCount: $0.count) } }
    lights.withUnsafeBytes { if let p = $0.baseAddress { lightBuffer.contents().copyMemory(from: p, byteCount: $0.count) } }
    staticInstances = instances.count
    staticLights = lights.count
    (self.sections, self.buildings) = (sections, buildings)
    gpu.scene.commit()
  }

  /// The building that a point is in, or all of them where their boxes overlap. Empty if there is none.
  func building(around p: SIMD3<Float>) -> AABB { buildings.reduce(into: AABB.empty) { if $1.contains(p) { $0.grow($1) } } }

  /// The list only grows during a match, so most calls have nothing or little to do.
  func setBroken(_ list: [UInt32]) {
    if list == broken { return }
    let words = brokenPanes.contents().bindMemory(to: UInt32.self, capacity: brokenPanes.length / 4) + 1
    if !list.starts(with: broken) { memset(words, 0, (panes + 31) / 32 * 4); broken = [] }
    for p in list[broken.count...] where Int(p) < panes { words[Int(p >> 5)] |= 1 << (p & 31) }
    broken = list
  }

  /// Traces rays through the finished world to find what is open to the sky and which grid cells each light reaches.
  func bake(bounds: AABB, instances: [InstanceGPU], lights: [LightGPU]) throws {
    if let g = grid { gpu.scene.remove([g.cells, g.indices]); grid = nil }
    if let o = openSky { gpu.scene.remove([o.map]); openSky = nil }
    let rows = meshTable.contents().bindMemory(to: MeshGPU.self, capacity: Self.maxMeshes)
    var rays: [RayInstance] = []
    for (i, inst) in instances.enumerated() where inst.flags & InstanceGPU.world != 0 {
      let l = rows[Int(inst.mesh)].lods.0, t = rows[Int(inst.mesh)].rayTurn, turn = (t.x, 0, t.y, 0, 1, 0, -t.y, 0, t.x, 0, 0, 0) as (Float, Float, Float, Float, Float, Float, Float, Float, Float, Float, Float, Float)
      if l.blas.0 != 0 { rays.append(RayInstance(columns: turn, options: 6, mask: 1, userID: UInt32(i), blas: l.blas.0)) }
      if l.blas.2 != 0 { rays.append(RayInstance(columns: turn, options: 6, mask: 4, userID: UInt32(i), blas: l.blas.2)) }
    }
    if rays.isEmpty || bounds.isEmpty { return }
    let world = try TopLevelStructure(gpu, capacity: rays.count, counter: nil)
    defer { world.release(gpu); gpu.targets.commit() }
    for (i, r) in rays.enumerated() { withUnsafeBytes(of: r) { (world.instances.contents() + i * RayInstance.stride).copyMemory(from: $0.baseAddress!, byteCount: RayInstance.stride) } }
    try gpu.run("world for baking") { world.encode($0) }

    let size = bounds.max - bounds.min, texels = 4096.0 as Float
    let w = Int(min(texels, max(64, size.x / 0.25))), h = Int(min(texels, max(64, size.z / 0.25)))
    let map = try gpu.texture("open sky", .r16Float, w, h, in: gpu.scene)
    let area = SIMD4(bounds.min.x, bounds.min.z, size.x, size.z)
    let t = try gpu.argumentTable("bake", buffers: 8, textures: 2)
    let constants = try gpu.buffer(16, "bake constants")
    defer { gpu.targets.remove([constants], idle: true) }
    constants.contents().storeBytes(of: area, as: SIMD4<Float>.self)
    let p = try shaders.compute("bakeOpenSky", modules)
    t.setAddress(constants.gpuAddress, index: 0)
    t.setResource(world.structure.gpuResourceID, bufferIndex: 1)
    t.setTexture(map.gpuResourceID, index: 0)
    try gpu.run("open sky") { try $0.dispatch(p, t, SIMD3(w, h, 1)) }
    openSky = (map, area)
    if !lights.isEmpty { grid = try LightGrid(gpu, shaders: shaders, lights: lights, lightBuffer: lightBuffer, world: world.structure) }
    gpu.scene.commit()
  }
}
