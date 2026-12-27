import AppKit
import Foundation
import HFAnim
import HFCore
import HFRender
import Metal
import QuartzCore
import simd

// Shows an asset, the campus or a test scene with the game's renderer: in a window, or as a PNG with --out.

let help = """
  hf-view --mesh <prop name or .hfa path> | --skin <id> [--clip run_f] [--time 0.4] | --material <name,name,...> |
          --chunk <id or .hfa path, several with commas> | --world | --test-scene

    --camera x,y,z,yaw,pitch     degrees; yaw 0 looks north, 90 east; pitch up is positive
    --orbit yaw,pitch,distance   looks at the middle of the asset (default 35,-12,auto)
    --fov 60                     vertical field of view in degrees
    --time-of-day 15.2  --day 290  --clouds 0.35  --snow 0  --snowfall 0  --wet 0  --foliage 1  --indoors 0
    --size 1600x1000  --scale 2  output size, and output pixels per internal pixel (1...3)
    --upscaler temporal|native   --no-gi  --no-shadows  --no-reflections
    --hdr 4                      extended range up to this multiple of white. With --out, brighter parts are shown in magenta
    --frames 64                  frames to render before the picture is taken
    --out file.png               renders offscreen; without it a window opens
    --move x,y,z,yaw             camera speed per second while rendering offscreen, for tests in motion
    --sequence 4                 also writes the last frames as file_0.png, file_1.png ...
    --between                    draws pictures between the frames. With --out, file.png is the one before the last frame, and the
                                 last frame itself is written as file.last.png
    --phase -0.5                 shifts time and --move by a part of a frame, for the real picture at the same moment
    --dynamic 8.3                the internal size follows the GPU's time, for a display that wants a picture every so many milliseconds
    --seconds 10                 closes the window after a while and prints how evenly the pictures reached the display
    --flicker 60                 after --frames (240) more frames to settle, measures what changes from one frame to the next and writes
                                 file.flicker.png with a map of it. --pan 3 turns the camera meanwhile, in degrees per second
    --turn 180                   turns a single asset. Its front normally faces south, into the sun and the default camera
    --tint r,g,b  --glow r,g,b   for --mesh. --spin 90 turns it, in degrees per second
    --flash 1                    for --skin: how they look the moment they are hit
    --lamp x,y,z,r,g,b,intensity,range   adds a moving light such as a muzzle flash; range is in metres
    --hud                        draws a few HUD elements over the picture
    --stage none                 leaves out the ground below a single asset
    --broken 3                   every third pane of the world is broken; 1 breaks all of them
    --debug name                 \(DebugView.allCases.map(\.rawValue).joined(separator: " "))
    --stats                      prints the time of whole frames, and of each pass in frames that run them one after the other
    --in-turn                    runs passes one after the other that otherwise overlap, to look for mistakes in that
    --rehearse                   checks that shaders and program fit together: encodes frames without sending them to the GPU.
                                 Alone it checks everything, with a mesh or a world only what that needs
  Draws only when at most one other program does (a viewer or the game) and enough memory is free, and waits for that.
  In the window: drag to look, W A S D Q E to fly (shift is faster), T and G change the time, N toggles snow, R resets, Esc quits.
  """ + "\n" + EffectsDemo.help

struct Failure: Error, CustomStringConvertible { var description: String; init(_ s: String) { description = s } }

/// Lets at most two programs draw at the same time, however many viewers are started, and only while there is enough memory. The rest wait.
/// A crowded GPU slows everybody down, and the display with them. One that has to wait for memory can stop altogether.
/// - Returns: what to call when everything is loaded. The next viewer looks for free memory only after that.
func waitForTurn() throws -> () -> Void {
  func file(_ name: String) -> Int32 { open(FileManager.default.temporaryDirectory.appending(path: "hf-view-\(name).lock").path, O_CREAT | O_RDWR, 0o600) }
  func lock(_ f: Int32) -> Bool { flock(f, LOCK_EX | LOCK_NB) == 0 }
  // The locks are held until the program ends, except for the last one.
  let places = [file("0"), file("1")], door = file("door"), host = mach_host_self()
  /// The game has one of the two places, so a viewer beside it needs both locks to be the only one.
  func takePlace() -> Bool {
    if !gameRuns() { return places.contains(where: lock) }
    if places.allSatisfy(lock) { return true }
    for p in places { flock(p, LOCK_UN) }
    return false
  }
  var told = "", placed = false, end: Date?
  func tell(_ s: String) { if s != told { FileHandle.standardError.write(Data((s + "\n").utf8)); told = s } }
  while true {
    placed = placed || takePlace()
    if !placed { tell("waiting for other programs to finish drawing") } else if !lock(door) { tell("waiting for another viewer to load") } else {
      let m = memory(host)
      if m.calm && m.free >= 4 { return { flock(door, LOCK_UN) } }
      flock(door, LOCK_UN)
      let state = String(format: "%.1f of the 4 GB of memory that a viewer needs are free%@", m.free, m.calm ? "" : ", and the system is short of it")
      if Date() > end ?? .distantFuture { throw Failure("nothing was drawn, because after five minutes only \(state)") }
      end = end ?? Date(timeIntervalSinceNow: 300)
      tell("waiting for memory")
    }
    usleep(250_000)
  }
}

func gameRuns() -> Bool {
  var ids = [pid_t](repeating: 0, count: 8192), name = [CChar](repeating: 0, count: 64)
  let n = proc_listallpids(&ids, Int32(ids.count * MemoryLayout<pid_t>.stride))
  return ids.prefix(Int(max(n, 0))).contains { proc_name($0, &name, UInt32(name.count)) > 0 && strcmp(name, "HuskyFight") == 0 }
}

/// Gigabytes of memory that are free or can be taken back, and whether the system says that all is well.
func memory(_ host: mach_port_t) -> (free: Double, calm: Bool) {
  var level: Int32 = 1, size = MemoryLayout<Int32>.size
  sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0)
  var v = vm_statistics64(), n = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
  let r = withUnsafeMutablePointer(to: &v) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { host_statistics64(host, HOST_VM_INFO64, $0, &n) } }
  // The free pages include the speculative ones.
  return (r == KERN_SUCCESS ? Double(UInt64(v.free_count) + UInt64(v.inactive_count) + UInt64(v.purgeable_count)) * Double(getpagesize()) / 1_073_741_824 : 0, level == 1)
}

struct Options {
  /// Everything in the help text is an option. Anything else is a typing error.
  static let known = Set(help.components(separatedBy: CharacterSet(charactersIn: " |[]\n")).filter { $0.hasPrefix("--") }.map { String($0.dropFirst(2)) })
  private var values: [String: String] = [:]
  init(_ arguments: [String]) throws {
    var i = 0
    while i < arguments.count {
      guard arguments[i].hasPrefix("--") else { throw Failure("unexpected argument \(arguments[i])") }
      let parts = arguments[i].dropFirst(2).split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false).map(String.init), key = parts[0]
      guard Self.known.contains(key) else { throw Failure("unknown option --\(key)") }
      i += 1
      if parts.count > 1 { values[key] = parts[1] }
      // A value may start with a minus sign, but not with two.
      else if i < arguments.count, !arguments[i].hasPrefix("--") { values[key] = arguments[i]; i += 1 } else { values[key] = "" }
    }
  }
  func has(_ k: String) -> Bool { values[k] != nil }
  func text(_ k: String) -> String? { values[k].flatMap { $0.isEmpty ? nil : $0 } }
  func number(_ k: String, _ d: Float) throws -> Float {
    guard let t = text(k) else { return d }
    guard let v = Float(t) else { throw Failure("--\(k) needs a number, not \(t)") }
    return v
  }
  func numbers(_ k: String, _ count: ClosedRange<Int>) throws -> [Float]? {
    guard let t = text(k) else { return nil }
    let v = t.split(separator: ",").compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
    guard count.contains(v.count), v.count == t.split(separator: ",").count else { throw Failure("--\(k) needs \(count.lowerBound) to \(count.upperBound) numbers separated by commas") }
    return v
  }
}

func turned(_ b: AABB, _ yaw: Float) -> AABB {
  let q = yawRotation(yaw)
  var r = AABB.empty
  for i in 0..<8 { r.grow(q.act(SIMD3(i & 1 == 0 ? b.min.x : b.max.x, i & 2 == 0 ? b.min.y : b.max.y, i & 4 == 0 ? b.min.z : b.max.z))) }
  return r
}

/// What to show, and how it moves with time.
final class Viewer {
  let options: Options
  let renderer: Renderer
  var frame = RenderFrame()
  private var actor: Actor?
  private var spin: Float = 0
  private var demo: EffectsDemo

  init(_ o: Options, renderer r: Renderer) throws {
    options = o
    renderer = r
    demo = try EffectsDemo(o)
    var target = AABB(min: SIMD3(-1, 0, -1), max: SIMD3(1, 2, 1)), distance: Float?
    let stage = o.text("stage") != "none", turn = radians(try o.number("turn", 180))
    if let m = o.text("mesh") {
      let bounds = try r.loadMesh(m)
      if stage { try r.loadStage(radius: max(12, simd_length(bounds.extent) * 5), y: bounds.min.y) }
      var p = PropInstance(id: 1, mesh: m, transform: simd_float4x4(translation: SIMD3(), rotation: yawRotation(turn)))
      if let t = try o.numbers("tint", 3...3) { p.tint = SIMD4(t[0], t[1], t[2], 1) }
      if let g = try o.numbers("glow", 3...3) { p.glow = SIMD3(g[0], g[1], g[2]) }
      frame.props = [p]
      target = turned(bounds, turn)
    } else if let s = o.text("skin") {
      if stage { try r.loadStage(radius: 14, y: 0) }
      actor = try Actor(skin: s, clip: o.text("clip"), turn: turn, renderer: r)
      actor?.flash = try o.number("flash", 0)
      target = AABB(min: SIMD3(-0.5, 0, -0.5), max: SIMD3(0.5, 1.85, 0.5))
    } else if let c = o.text("chunk") {
      target = try r.loadChunks(c.split(separator: ",").map(String.init))
    } else if let m = o.text("material") {
      target = try r.loadMaterials(m.split(separator: ",").map(String.init), stage: stage)
    } else if o.has("world") {
      let manifest = try JSONDecoder().decode(CampusManifest.self, from: Data(contentsOf: AssetLocator.asset("world/campus.json")))
      try r.loadWorld(manifest) { p, s in FileHandle.standardError.write(Data("\r\(Int(p * 100)) % \(s)          ".utf8)) }
      FileHandle.standardError.write(Data("\n".utf8))
      target = manifest.playBounds
    } else if o.has("test-scene") {
      try r.loadTestScene()
      target = AABB(min: SIMD3(-14, 0, -14), max: SIMD3(6, 6, 6))
      distance = 22
    } else { throw Failure("say what to show") }

    var e = frame.environment
    e.timeOfDay = try o.number("time-of-day", e.timeOfDay)
    e.dayOfYear = try o.number("day", e.dayOfYear)
    e.cloudCover = try o.number("clouds", e.cloudCover)
    e.snowCover = try o.number("snow", 0)
    e.snowfall = try o.number("snowfall", 0)
    e.wetness = try o.number("wet", 0)
    e.foliage = try o.number("foliage", 1)
    e.indoors = try o.number("indoors", 0)
    frame.environment = e

    if let l = try o.numbers("lamp", 7...8) {
      frame.lights = [DynamicLight(position: SIMD3(l[0], l[1], l[2]), range: l.count > 7 ? l[7] : 10, color: SIMD3(l[3], l[4], l[5]), intensity: l[6])]
    }
    if o.has("hud") { frame.hud = try Self.sampleHUD(o) }
    spin = radians(try o.number("spin", 0))

    frame.camera.fovY = radians(try o.number("fov", 60))
    if let c = try o.numbers("camera", 3...5) {
      frame.camera.position = SIMD3(c[0], c[1], c[2])
      frame.camera.yaw = radians(c.count > 3 ? c[3] : 0)
      frame.camera.pitch = radians(c.count > 4 ? c[4] : 0)
    } else {
      let v = try o.numbers("orbit", 2...3) ?? [35, -12]
      (frame.camera.yaw, frame.camera.pitch) = (radians(v[0]), radians(v[1]))
      let ahead = direction(yaw: frame.camera.yaw, pitch: frame.camera.pitch), side = right(yaw: frame.camera.yaw), up = simd_cross(side, ahead)
      let (w, h) = try size(o), ty = tan(frame.camera.fovY / 2), tx = ty * Float(w) / Float(h)
      // Centre the picture on what is visible of the bounds, and back off until all of it fits.
      var d = v.count > 2 ? v[2] : distance ?? simd_length(target.extent) * 1.5, middle = target.center
      if distance == nil && v.count < 3 {
        for _ in 0..<12 {
          var lo = SIMD2<Float>(repeating: 1e9), hi = -lo
          for i in 0..<8 {
            let c = target.center - middle + target.extent * SIMD3(i & 1 == 0 ? -1 : 1, i & 2 == 0 ? -1 : 1, i & 4 == 0 ? -1 : 1)
            let q = SIMD2(simd_dot(c, side) / tx, simd_dot(c, up) / ty) / max(d + simd_dot(c, ahead), d * 0.1)
            (lo, hi) = (simd_min(lo, q), simd_max(hi, q))
          }
          let shift = (lo + hi) / 2 * d
          middle += side * (shift.x * tx) + up * (shift.y * ty)
          d = max(0.15, d * simd_reduce_max(hi - lo) / 2 / 0.84)
        }
      }
      frame.camera.position = middle - ahead * d
      frame.camera.near = min(0.08, d * 0.05)
    }
    frame.camera.cut = true
  }

  private static func sampleHUD(_ o: Options) throws -> HUDDrawList {
    let (w, h) = try size(o)
    var l = HUDDrawList()
    l.size = SIMD2(Float(w), Float(h)) / 2
    let c = l.size / 2
    for (a, b) in [(SIMD2<Float>(-14, 0), SIMD2<Float>(-5, 0)), (SIMD2(5, 0), SIMD2(14, 0)), (SIMD2(0, -14), SIMD2(0, -5)), (SIMD2(0, 5), SIMD2(0, 14))] { l.line(c + a, c + b, width: 2, color: SIMD4(1, 1, 1, 0.9)) }
    l.rect(SIMD2(24, l.size.y - 64), SIMD2(264, l.size.y - 24), radius: 8, color: SIMD4(0.05, 0.06, 0.09, 0.75), border: 1, borderColor: SIMD4(1, 1, 1, 0.25))
    l.rect(SIMD2(32, l.size.y - 44), SIMD2(200, l.size.y - 32), radius: 4, color: SIMD4(0.3, 0.85, 0.45, 1), bottom: SIMD4(0.15, 0.65, 0.3, 1))
    l.text("100", SIMD2(212, l.size.y - 48), size: 18, font: .bold)
    l.text("37 left", SIMD2(l.size.x - 24, 24), size: 20, font: .heavy, align: .right)
    l.arc(SIMD2(l.size.x - 60, 90), radius: 24, width: 5, start: 0, end: 4.2, color: SIMD4(0.4, 0.75, 1, 1))
    return l
  }

  func update(time: Double, dt: Float) {
    frame.time = time
    frame.deltaTime = dt
    if spin != 0, !frame.props.isEmpty { frame.props[0].transform = frame.props[0].transform * simd_float4x4(translation: SIMD3(), rotation: yawRotation(spin * dt)) }
    if let actor {
      let fixed = options.text("time").flatMap(Double.init)
      actor.pose(time: fixed ?? time, into: &frame)
    }
    demo.update(&frame, time: time, dt: dt)
  }
}

// MARK: Offscreen

func size(_ o: Options) throws -> (Int, Int) {
  let p = (o.text("size") ?? "1600x1000").split(separator: "x").compactMap { Int($0) }
  guard p.count == 2, p[0] >= 64, p[1] >= 64, p[0] <= 8192, p[1] <= 8192 else { throw Failure("--size needs something like 1600x1000") }
  return (p[0], p[1])
}

/// Copies a floating point picture into an 8 bit one and marks what is brighter than white.
func showRange(of hdr: any MTLTexture, in sdr: any MTLTexture) {
  let w = hdr.width, h = hdr.height, all = MTLRegionMake2D(0, 0, w, h)
  var from = [SIMD4<Float16>](repeating: SIMD4(), count: w * h), to = [SIMD4<UInt8>](repeating: SIMD4(), count: w * h)
  hdr.getBytes(&from, bytesPerRow: w * 8, from: all, mipmapLevel: 0)
  var peak: Float = 0, bright = 0
  for i in from.indices {
    let c = SIMD3(Float(from[i].x), Float(from[i].y), Float(from[i].z)), m = max(c.x, c.y, c.z)
    peak = max(peak, m)
    if m > 1 { bright += 1 }
    func code(_ x: Float) -> UInt8 { let v = min(max(x, 0), 1); return UInt8((v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055) * 255 + 0.5) }
    let k = min(max(log2(max(m, 1)) / 3, 0), 1)
    to[i] = m > 1 ? SIMD4(code(1), code(1 - k), code(1), 255) : SIMD4(code(c.z), code(c.y), code(c.x), 255)
  }
  sdr.replace(region: all, mipmapLevel: 0, withBytes: to, bytesPerRow: w * 4)
  print(String(format: "brightest value %.2f, %.1f %% of the picture is brighter than white", peak, Double(bright) * 100 / Double(w * h)))
}

func renderOffscreen(_ v: Viewer, to file: String) throws {
  let o = v.options, (w, h) = try size(o), frames = max(1, Int(try o.number("frames", 64))), tail = Int(try o.number("sequence", 0))
  let move = try o.numbers("move", 1...4) ?? [], r = v.renderer
  func speed(_ i: Int) -> Float { i < move.count ? move[i] : 0 }
  let peak = o.has("hdr") ? max(1, try o.number("hdr", 4)) : 1, target = try r.makeImage(width: w, height: h, hdr: peak > 1), dt: Float = 1 / 60, phase = try o.number("phase", 0)
  let after = o.has("between") ? try r.makeImage(width: w, height: h, hdr: peak > 1) : nil
  let url = URL(fileURLWithPath: file), image = peak > 1 ? try r.makeImage(width: w, height: h) : target, start = v.frame.camera
  var gpu: [Double] = [], cpu: [Double] = [], slow: [Double] = [], passes: [String: [Double]] = [:], sizes: [String] = []
  for i in 0..<frames {
    try autoreleasepool {
      v.update(time: 100 + (Double(i) + Double(phase)) * Double(dt), dt: dt)
      let t = (Float(i - frames + 1) + phase) * dt
      v.frame.camera = start
      v.frame.camera.position += SIMD3(speed(0), speed(1), speed(2)) * t
      v.frame.camera.yaw += radians(speed(3)) * t
      v.frame.camera.cut = i == 0
      r.render(v.frame, to: target, peak: peak)
      if let after { r.renderSecond(to: after, peak: peak) }
      if let f = r.failure { throw Failure(f) }
      if o.has("dynamic"), sizes.last?.hasSuffix(" \(r.stats.internalWidth)x\(r.stats.internalHeight)") != true { sizes.append("\(i): \(r.stats.internalWidth)x\(r.stats.internalHeight)") }
      if i >= frames - max(tail, 1) {
        r.waitUntilCompleted()
        if tail > 0 {
          let name = url.deletingPathExtension().lastPathComponent + "_\(i - frames + tail).png"
          guard Renderer.writePNG(image, to: url.deletingLastPathComponent().appending(path: name)) else { throw Failure("cannot write \(name)") }
        }
      }
      // Times arrive a few frames late. Passes are measured in the third quarter and whole frames in the last one.
      let half = frames / 2, part = frames / 4
      if o.has("stats") { r.detailedTimings = i >= half && i < half + part }
      if i >= half + 3, i < half + part {
        slow.append(r.stats.gpuMilliseconds)
        for (k, x) in r.stats.passMilliseconds { passes[k, default: []].append(x) }
      } else if i >= half + part + 3 {
        gpu.append(r.stats.gpuMilliseconds)
        cpu.append(r.stats.cpuEncodeMilliseconds)
      }
    }
  }
  r.waitUntilCompleted()
  if let f = r.failure { throw Failure(f) }
  if r.rehearsing { print("shaders and program fit together"); return }
  if !sizes.isEmpty { print("internal size from frame " + sizes.joined(separator: ", ")) }
  if let after {
    if peak > 1 { showRange(of: after, in: image) }
    guard Renderer.writePNG(peak > 1 ? image : after, to: url.deletingPathExtension().appendingPathExtension("last.png")) else { throw Failure("cannot write next to \(file)") }
  }
  if peak > 1 { showRange(of: target, in: image) }
  guard Renderer.writePNG(image, to: url) else { throw Failure("cannot write \(file)") }
  // Not the middle but the fastest tenth, because other programs use the GPU as well.
  func median(_ x: [Double]) -> Double { x.isEmpty ? 0 : x.sorted()[x.count / 10] }
  if o.has("stats") {
    let s = r.stats
    print(String(format: "gpu %.2f ms  cpu %.2f ms  internal %dx%d  output %dx%d  instances %d  triangles %d", median(gpu), median(cpu), s.internalWidth, s.internalHeight,
                 s.outputWidth, s.outputHeight, s.visibleInstances, s.visibleTriangles))
    print(String(format: "gpu %.2f ms with one pass after the other:", median(slow)))
    print(r.limits)
    print(r.contents)
    print(r.memory.map { String(format: "%@ %.0f MB", $0.use, $0.megabytes) }.joined(separator: ", "))
    for (k, x) in passes.sorted(by: { median($0.value) > median($1.value) }) { print(String(format: "  %6.2f ms  ", median(x)) + k) }
  }
  for p in r.problems { FileHandle.standardError.write(Data("note: \(p)\n".utf8)) }
  print("wrote \(url.path)")
}

// MARK: Main

setvbuf(stdout, nil, _IOLBF, 0)
do {
  let arguments = Array(CommandLine.arguments.dropFirst())
  if arguments.isEmpty || arguments.contains("--help") || arguments.contains("-h") { print(help); exit(arguments.isEmpty ? 1 : 0) }
  let o = try Options(arguments)
  if arguments == ["--rehearse"] { _ = try waitForTurn(); try Renderer.rehearse(); print("shaders and program fit together"); exit(0) }
  var s = GraphicsSettings()
  s.dynamicResolution = o.has("dynamic")
  s.targetFPS = Int((1000 / max(1, try o.number("dynamic", 8.333))).rounded())
  s.upscaleFactor = try o.number("scale", 2)
  s.hdr = o.has("hdr")
  if let u = o.text("upscaler") { guard let m = UpscalerMode(rawValue: u) else { throw Failure("unknown upscaler \(u)") }; s.upscaler = m }
  s.rtGlobalIllumination = !o.has("no-gi")
  s.rtShadows = !o.has("no-shadows")
  s.rtReflections = !o.has("no-reflections")
  let loaded = try waitForTurn()
  func prepare(_ r: Renderer) throws -> Viewer {
    r.rehearsing = o.has("rehearse")
    r.overlapping = !o.has("in-turn")
    r.interpolation = o.has("between")
    if let d = o.text("debug") { guard let v = DebugView(rawValue: d) else { throw Failure("unknown debug view \(d)") }; r.debugView = v }
    let v = try Viewer(o, renderer: r)
    if o.has("broken") { r.setBrokenPanes(Array(stride(from: 0, to: 1 << 20, by: max(1, Int(try o.number("broken", 1)))))) }
    loaded()
    return v
  }
  if let out = o.text("out") {
    let v = try prepare(try Renderer(settings: s))
    if o.has("flicker") { try measureFlicker(v, to: out) } else { try renderOffscreen(v, to: out) }
  } else {
    let (w, h) = try size(o)
    try Window.run(width: w, height: h) { layer in try prepare(try Renderer(layer: layer, settings: s)) }
  }
} catch {
  FileHandle.standardError.write(Data("hf-view: \(error)\n\nhf-view --help lists all options\n".utf8))
  exit(1)
}
