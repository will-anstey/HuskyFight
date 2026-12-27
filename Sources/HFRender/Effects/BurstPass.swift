import Foundation
import HFCore
import Metal
import simd

/// Puffs, bits, sparks, paper and beams for all effect kinds but broken glass. See EffectsBurst.metal.
final class BurstPass {
  /// Mirrored by Burst in the shader.
  private struct Burst {
    var origin = SIMD4<Float>(), axis = SIMD4<Float>(0, 1, 0, 1), speed = SIMD4<Float>(0, 1, 1, 0), size = SIMD4<Float>(0.1, 0.2, 0, 1)
    var color = SIMD4<Float>(1, 1, 1, 1), more = SIMD4<Float>(), turn = SIMD4<Float>(), info = SIMD4<UInt32>()
  }
  private enum Style: UInt32 { case puff, bit, chip, paper, beam }
  private struct Slot { var burst: Burst; var birth: Double; var end: Double }
  private struct Flash { var position: SIMD3<Float>, color: SIMD3<Float>, intensity: Float, range: Float, birth: Double, life: Double }
  private static let slots = 192

  private let floors: any MTLBuffer
  private let find: any MTLComputePipelineState
  private let draw: [UInt: any MTLRenderPipelineState]
  private var live = [Slot?](repeating: nil, count: slots)
  private var fresh: [Int] = [], flashes: [Flash] = []
  private var time = 0.0
  private var camera = SIMD3<Float>()

  init(_ gpu: GPU, _ shaders: ShaderLibrary) throws {
    let files = ["RayCommon", "LightCommon", "EffectsCommon", "EffectsTone", "EffectsFine", "EffectsBurst"]
    find = try shaders.compute("burstFloors", files)
    draw = try FinePipelines.make(gpu, shaders, "burst", files)
    floors = try gpu.buffer(Self.slots * 4, "burst floors", .storageModePrivate)
    fresh.reserveCapacity(Self.slots)
  }

  /// Lights of flashes at this moment.
  var lights: [DynamicLight] {
    flashes.map { let k = Float(1 - (time - $0.birth) / $0.life); return DynamicLight(position: $0.position, range: $0.range, color: $0.color, intensity: $0.intensity * k * k) }
  }

  /// Once for each frame, before its lights are asked for.
  func prepare(_ f: RenderFrame) {
    time = f.time
    camera = f.camera.position
    fresh.removeAll(keepingCapacity: true)
    for i in live.indices { if let s = live[i], time > s.end || time < s.birth { live[i] = nil } }
    flashes.removeAll { !(0..<$0.life).contains(time - $0.birth) }
    for e in f.effects { start(e, f.environment) }
  }

  // MARK: What each effect consists of

  private func add(_ style: Style, _ count: Float, at p: SIMD3<Float>, along axis: SIMD3<Float> = worldUp, spread: Float = 1, fan: Float = 0, speed: ClosedRange<Float>, drag: Float, fall: Float = 0,
                   size: (Float, Float), life: Float, color: SIMD3<Float>, alpha: Float = 1, glow: Float = 0, around: Float = 0, over: Float = 0, drift: Float = 0, turbulence: Float = 0,
                   swirl: Float = 0, rise: Float = 0, streak: Float = 0) {
    // Fewer pieces where nobody can tell them apart.
    let far = simd_distance(p, camera), n = Int((count * min(1, 45 / max(far, 1))).rounded(.up))
    // A beam of light has to be seen from anywhere on campus.
    if far > (style == .beam ? 1200 : 260) || n < 1 { return }
    // A free slot, or else the one that would end first. Clouds and beacons outlive any number of short puffs this way.
    let slot = live.firstIndex { $0 == nil } ?? live.indices.min { (live[$0]?.end ?? 0) < (live[$1]?.end ?? 0) } ?? 0
    var b = Burst()
    let l = simd_length(axis)
    b.origin = SIMD4(p, 0)
    b.axis = SIMD4(l > 1e-4 ? axis / l : worldUp, spread)
    b.speed = SIMD4(speed.lowerBound, speed.upperBound, drag, fall)
    b.size = SIMD4(size.0, size.1, streak, life)
    b.color = SIMD4(color, alpha)
    b.more = SIMD4(glow, around, over, turbulence)
    b.turn = SIMD4(swirl, rise, drift, fan)
    b.info = SIMD4(UInt32.random(in: 0...0xffff_ffff), UInt32(min(n, 512)), style.rawValue, UInt32(slot))
    live[slot] = Slot(burst: b, birth: time, end: time + Double(life + over))
    if !fresh.contains(slot) { fresh.append(slot) }
  }

  private func flash(_ p: SIMD3<Float>, _ color: SIMD3<Float>, _ intensity: Float, range: Float, life: Double) {
    if flashes.count < 12, simd_distance(p, camera) < 120 { flashes.append(Flash(position: p, color: color, intensity: intensity, range: range, birth: time, life: life)) }
  }

  /// What a surface throws up: colour of dust and bits, whether it sparks, how much dust there is.
  private func debris(_ s: SurfaceTag, _ e: EnvironmentState) -> (color: SIMD3<Float>, sparks: Bool, dust: Float) {
    switch s {
    case .concrete, .tile: (SIMD3(0.48, 0.46, 0.43), false, 0.8)
    case .asphalt: (SIMD3(0.20, 0.20, 0.20), false, 0.6)
    case .brick: (SIMD3(0.42, 0.17, 0.11), false, 0.9)
    case .metal: (SIMD3(1.0, 0.72, 0.38), true, 0.25)
    case .wood: (SIMD3(0.46, 0.30, 0.17), false, 0.6)
    case .glass, .ice: (SIMD3(0.80, 0.93, 1.0), false, 0.5)
    case .grass, .foliage: e.snowCover > 0.5 ? (SIMD3(0.9, 0.93, 0.97), false, 0.8) : (SIMD3(0.16, 0.22, 0.06), false, 0.25)
    case .dirt: (SIMD3(0.22, 0.15, 0.09), false, 0.8)
    case .carpet, .fabric, .flesh: (SIMD3(0.55, 0.52, 0.50), false, 0.35)
    case .snow: (SIMD3(0.92, 0.95, 1.0), false, 1)
    case .water: (SIMD3(0.70, 0.80, 0.85), false, 0.5)
    case .plastic: (SIMD3(0.60, 0.60, 0.62), false, 0.4)
    }
  }

  private func start(_ e: EffectEvent, _ env: EnvironmentState) {
    let p = e.position, v = e.vector, c = e.color, k = max(e.scale, 0.05), white = SIMD3<Float>(1.0, 0.99, 0.98), ice = SIMD3<Float>(0.62, 0.86, 1.0)
    switch e.kind {
    case .glassBreak: break   // ShardPass
    case .muzzleFlash:
      add(.puff, 7, at: p, along: v, spread: 0.30, speed: 0.6...5 * k, drag: 7, size: (0.03, 0.15 * k), life: 0.32, color: white, alpha: 0.42, drift: 0.3)
      add(.puff, 1, at: p, along: v, spread: 0, speed: 0.2...0.3, drag: 5, size: (0.05 * k, 0.11 * k), life: 0.07, color: c, alpha: 0.9, glow: 0.95)
      add(.bit, 14 * k, at: p, along: v, spread: 0.28, speed: 3...15, drag: 5, fall: 4, size: (0.006, 0.003), life: 0.26, color: c, glow: 0.8, streak: 0.012)
      flash(p, c, 5 * k, range: 7, life: 0.09)
    case .impact:
      let d = debris(e.surface, env)
      add(.puff, 6 * k, at: p + v * 0.03, along: v, spread: 0.75, speed: 0.4...2.6, drag: 5, fall: 0.5, size: (0.04, 0.20 * k), life: 0.55, color: d.sparks ? white : d.color * 0.5 + white * 0.5, alpha: 0.5 * d.dust + 0.1, drift: 0.3)
      // What was shot is made of ice and snow, whatever it hits.
      add(.bit, 10 * k, at: p + v * 0.03, along: v, spread: 0.8, speed: 1...5, drag: 1.2, fall: 9.8, size: (0.008, 0.005), life: 0.7, color: white, streak: 0.006)
      if d.sparks { add(.bit, 14 * k, at: p + v * 0.02, along: v, spread: 0.85, speed: 2...9, drag: 1.5, fall: 9.8, size: (0.005, 0.002), life: 0.45, color: d.color, glow: 1, streak: 0.016); flash(p + v * 0.1, d.color, 1.2, range: 3, life: 0.08) }
      else { add(.bit, 9 * k, at: p + v * 0.03, along: v, spread: 0.85, speed: 0.8...4, drag: 1, fall: 9.8, size: (0.009, 0.007), life: 0.8, color: d.color) }
    case .snowBurst:
      add(.puff, 9 * k + 3, at: p, spread: 2, speed: 0.4...3 * k + 0.5, drag: 5, fall: 0.8, size: (0.06, 0.26 * k), life: 0.55, color: c * white, alpha: 0.55, around: 0.06, drift: 0.4)
      add(.bit, 34 * k + 6, at: p, spread: 2, speed: 0.8...6, drag: 1.6, fall: 9.8, size: (0.013, 0.006), life: 0.85, color: c * white, around: 0.05, streak: 0.006)
    case .explosion:
      let s = k / 4
      add(.puff, 1, at: p + worldUp * 0.4, spread: 0, speed: 0...0.1, drag: 1, size: (0.8 * s, 2.0 * s), life: 0.13, color: c * 0.5 + 0.5, alpha: 0.9, glow: 0.9)
      add(.puff, 46, at: p + worldUp * 0.3, spread: 1, speed: 1...13 * s, drag: 3.6, fall: 0.6, size: (0.35 * s, 1.2 * s), life: 1.5, color: white, alpha: 0.85, around: 0.3 * s, drift: 0.7, turbulence: 0.3)
      add(.puff, 26, at: p + worldUp * 0.15, spread: 1, fan: 0.96, speed: 5 * s...16 * s, drag: 3.2, size: (0.25 * s, 0.95 * s), life: 1.2, color: white, alpha: 0.65, drift: 0.7)
      add(.bit, 240, at: p + worldUp * 0.2, spread: 0.95, speed: 3...15 * s + 3, drag: 0.7, fall: 9.8, size: (0.013, 0.008), life: 1.7, color: white, streak: 0.006)
      add(.chip, 46, at: p + worldUp * 0.2, spread: 0.9, speed: 3...13 * s + 2, drag: 0.6, fall: 9.8, size: (0.06, 0.05), life: 1.8, color: ice, alpha: 0.9)
      flash(p + worldUp * 0.8, c, 60 * s, range: 16, life: 0.22)
    case .smoke:
      // It has to hide what the simulation treats as hidden.
      let s = k / 4
      add(.puff, 60, at: p + worldUp * (0.9 * s), spread: 2, speed: 1.5 * s...7 * s, drag: 1.9, size: (0.5 * s, 2.1 * s), life: Self.cloud, color: SIMD3(0.88, 0.90, 0.93), alpha: 0.85, around: 0.5 * s, over: 0.7, drift: 0.02, turbulence: 0.5, swirl: 0.12)
      add(.puff, 16, at: p, spread: 0.5, speed: 1...5, drag: 2.5, size: (0.10, 0.6), life: 1.3, color: white, alpha: 0.6, over: 1.2, drift: 0.2)
    case .tracer:
      let way = v - p, length = simd_length(way)
      if length < 1.5 { return }
      let speed: Float = 260, shown = min(length * 0.4, 7)
      add(.bit, 1, at: p + way / length * shown, along: way, spread: 0, speed: speed...speed + 1, drag: 0.02, size: (0.012, 0.009), life: max(length - shown, 1) / speed / 0.55, color: c * 0.6 + 0.4, alpha: 0.8, glow: 0.85, streak: shown / speed)
    case .puckTrail:
      // A thin line of frost back to where the last of these began, scale metres ago.
      add(.bit, 1, at: p, along: v, spread: 0, speed: 1...1, drag: 0.02, size: (0.028, 0.010), life: 0.6, color: c * 0.35 + white * 0.65, alpha: 0.6, glow: 0.3, streak: e.scale)
      add(.puff, 2, at: p, along: -v, spread: 0.5, speed: 0.1...0.6, drag: 3, size: (0.03, 0.10), life: 0.35, color: c * 0.4 + white * 0.6, alpha: 0.28)
    case .iceShards:
      add(.chip, 20 * k, at: p + v * 0.03, along: v, spread: 0.8, speed: 1.2...6.5, drag: 0.8, fall: 9.8, size: (0.034, 0.028), life: 1.4, color: ice, alpha: 0.92)
      add(.bit, 22 * k, at: p + v * 0.03, along: v, spread: 0.85, speed: 1...7, drag: 1.4, fall: 9.8, size: (0.007, 0.004), life: 0.8, color: ice, streak: 0.006)
      add(.puff, 6 * k, at: p + v * 0.05, along: v, spread: 0.8, speed: 0.4...2, drag: 5, size: (0.05, 0.24 * k), life: 0.5, color: white, alpha: 0.45, drift: 0.3)
    case .footstepPuff:
      let d = debris(e.surface, env), soft: Float = e.surface == .snow ? 0.42 : 0.16
      add(.puff, 4, at: p + worldUp * 0.03, spread: 0.9, fan: 0.6, speed: 0.2...0.9, drag: 4, size: (0.04, 0.15 * k), life: 0.5, color: d.color, alpha: soft, around: 0.06, drift: 0.5)
      add(.bit, 7, at: p + worldUp * 0.03, spread: 0.8, speed: 0.5...1.9, drag: 0.8, fall: 9.8, size: (0.009, 0.006), life: 0.5, color: d.color, around: 0.05)
    case .landingPuff:
      let d = debris(e.surface, env), soft: Float = e.surface == .snow ? 0.5 : 0.24
      add(.puff, 14 * k, at: p + worldUp * 0.06, spread: 1, fan: 0.93, speed: 1.2...3.6 * k, drag: 4, size: (0.09, 0.36 * k), life: 0.8, color: d.color, alpha: soft, around: 0.15, drift: 0.5)
      add(.bit, 22 * k, at: p + worldUp * 0.04, spread: 0.9, fan: 0.3, speed: 1...4.2, drag: 0.8, fall: 9.8, size: (0.012, 0.008), life: 0.7, color: d.color, around: 0.12)
    case .skateSpray:
      // Skates that are set across the way throw up a fan of ice.
      let flat = SIMD3(v.x, 0, v.z), l = simd_length(flat), n = l > 1e-3 ? flat / l : SIMD3(0, 0, 1), up = simd_normalize(n + worldUp * 0.62)
      add(.bit, 190 * k, at: p + worldUp * 0.02, along: up, spread: 0.42, speed: 1.5...3.5 + 4.5 * k, drag: 1.1, fall: 9.8, size: (0.0085, 0.0055), life: 0.8, color: white, around: 0.10, over: 0.10, drift: 0.2, streak: 0.010)
      add(.puff, 24 * k + 2, at: p + worldUp * 0.05, along: up, spread: 0.45, speed: 0.8...2 + 5 * k, drag: 3.0, fall: 1.2, size: (0.06, 0.18 + 0.30 * k), life: 0.8, color: white, alpha: 0.6, around: 0.08, over: 0.08, drift: 0.5)
      add(.chip, 14 * k, at: p + worldUp * 0.02, along: up, spread: 0.36, speed: 1.5...3 + 3 * k, drag: 0.9, fall: 9.8, size: (0.012, 0.009), life: 0.8, color: ice, over: 0.08)
    case .elimination:
      // Whoever is out leaves in a whirl of snow.
      add(.puff, 26, at: p - worldUp * 0.3, spread: 1, fan: 0.9, speed: 0.4...1.5, drag: 1.6, size: (0.16, 0.42), life: 1.25, color: white, alpha: 0.5, around: 0.35, over: 0.15, swirl: 5, rise: 1.3)
      add(.bit, 130, at: p - worldUp * 0.5, spread: 1, fan: 0.85, speed: 0.5...2.4, drag: 1.5, size: (0.012, 0.009), life: 1.7, color: white, around: 0.45, over: 0.3, swirl: 7.5, rise: 1.9)
      add(.bit, 24, at: p - worldUp * 0.4, spread: 1, fan: 0.9, speed: 0.5...1.8, drag: 1.4, size: (0.010, 0.004), life: 1.6, color: ice, glow: 0.8, around: 0.4, over: 0.3, swirl: 8.5, rise: 2.1)
      flash(p, ice, 3, range: 5, life: 0.35)
    case .heal:
      add(.bit, 26, at: p - worldUp * 0.7, spread: 1, fan: 0.95, speed: 0.3...0.8, drag: 1.2, size: (0.017, 0.006), life: 1.2, color: c, glow: 0.85, around: 0.30, over: 0.3, swirl: 3, rise: 1.5)
      add(.puff, 5, at: p - worldUp * 0.5, spread: 1, fan: 0.9, speed: 0.1...0.4, drag: 1, size: (0.12, 0.30), life: 0.9, color: c, alpha: 0.16, glow: 0.7, around: 0.2, over: 0.2, swirl: 2, rise: 0.9)
      flash(p, c, 1.2, range: 4, life: 0.7)
    case .armorBreak:
      add(.chip, 30, at: p, spread: 2, speed: 1.5...5, drag: 1.2, fall: 7, size: (0.042, 0.036), life: 1.2, color: c * 0.7 + 0.3, glow: 0.35, around: 0.22)
      add(.bit, 26, at: p, spread: 2, speed: 2...8, drag: 3, fall: 3, size: (0.008, 0.003), life: 0.5, color: c, glow: 0.9, around: 0.2, streak: 0.010)
      add(.puff, 1, at: p, spread: 0, speed: 0...0.1, drag: 1, size: (0.25, 0.75), life: 0.16, color: c, alpha: 0.5, glow: 0.95)
      flash(p, c, 4, range: 6, life: 0.2)
    case .pickup:
      add(.bit, 16, at: p, spread: 1, fan: 0.6, speed: 0.4...1.8, drag: 2.6, size: (0.014, 0.004), life: 0.6, color: c, glow: 0.9, around: 0.12, swirl: 3, rise: 1)
      add(.puff, 1, at: p, spread: 0, speed: 0...0.1, drag: 1, size: (0.10, 0.34), life: 0.22, color: c, alpha: 0.35, glow: 0.95)
    case .containerOpen:
      add(.bit, 44, at: p, spread: 0.55, speed: 1.2...4, drag: 1.6, fall: 3.2, size: (0.016, 0.006), life: 1.3, color: c, glow: 0.9, around: 0.2, over: 0.25)
      add(.puff, 7, at: p, spread: 0.7, speed: 0.4...1.4, drag: 2.2, size: (0.14, 0.42), life: 0.7, color: c, alpha: 0.30, glow: 0.75, around: 0.2)
      flash(p + worldUp * 0.3, c, 5, range: 6, life: 0.8)
    case .gliderDeploy:
      add(.puff, 12, at: p, spread: 1.0, fan: 0.8, speed: 1...4, drag: 3.5, size: (0.14, 0.55), life: 0.7, color: white, alpha: 0.34, around: 0.5, drift: 0.6)
      add(.bit, 26, at: p, spread: 2, speed: 0.6...3, drag: 1.6, fall: 2.5, size: (0.012, 0.009), life: 1.3, color: white, around: 0.7, drift: 0.6)
    case .airshipExhaust:
      add(.puff, 5, at: p, along: v, spread: 0.2, speed: 0.8...2.4, drag: 0.8, size: (0.35, 1.7 * k), life: 2.6, color: white, alpha: 0.28, around: 0.2, over: 0.4, drift: 0.8, turbulence: 0.6)
    case .supplyBeacon:
      add(.beam, 1, at: p, spread: 0, speed: 0...0, drag: 1, size: (1.1 * k, 130), life: 14, color: c, alpha: 1, glow: 0.62)
      add(.bit, 60, at: p, spread: 1, fan: 0.9, speed: 0.1...0.6, drag: 0.6, size: (0.030, 0.012), life: 5, color: c, glow: 0.9, around: 0.5, over: 9, swirl: 0.8, rise: 3)
      flash(p + worldUp * 1.5, c, 4, range: 9, life: 14)
    case .confetti:
      add(.paper, 210, at: p, spread: 0.85, speed: 1...8 * max(k * 0.6, 1), drag: 1.9, fall: 1.9, size: (0.024, 0.024), life: 6.5, color: SIMD3(1, 1, 1), around: 0.4, over: 0.8, drift: 0.5, turbulence: 0.45)
      add(.bit, 60, at: p, spread: 1, speed: 2...8, drag: 2.4, fall: 1.2, size: (0.012, 0.006), life: 2.2, color: SIMD3(1, 0.8, 0.4), glow: 0.8, around: 0.3, over: 0.4)
    }
  }

  /// Seconds that a cloud of steam stays.
  private static let cloud: Float = 11

  // MARK: Passes

  private func upload(_ e: FrameEncoder, _ which: [Int]) -> UInt64? {
    guard let list = e.allocate(which.count, of: Burst.self) else { return nil }
    for (n, i) in which.enumerated() { list.pointer[n] = live[i]?.burst ?? Burst(); list.pointer[n].origin.w = Float(time - (live[i]?.birth ?? time)) }
    return list.address
  }

  /// Needs the ray tracing structure of the frame.
  func encodeFloors(_ e: FrameEncoder) {
    guard !fresh.isEmpty, let list = upload(e, fresh) else { return }
    e.dispatch(find, SIMD2(fresh.count, 1), group: SIMD2(64, 1), buffers: [list, floors.gpuAddress], constants: e.constants(SIMD4<UInt32>(UInt32(fresh.count), 0, 0, 0)))
    e.barrier()
  }

  /// In the last render pass, over the picture. Far bursts come first.
  func encode(_ c: EffectsContext, _ s: EffectsShared, sun: any MTLTexture, air: any MTLTexture, into r: any MTL4RenderCommandEncoder, target: DisplayTarget, constants k: UInt64) {
    let ahead = direction(yaw: c.frame.camera.yaw, pitch: c.frame.camera.pitch)
    var order: [(slot: Int, distance: Float)] = []
    for i in live.indices {
      guard let b = live[i]?.burst else { continue }
      let d = SIMD3(b.origin.x, b.origin.y, b.origin.z) - camera
      if simd_dot(d, ahead) > -9 || b.info.z == Style.beam.rawValue { order.append((i, simd_length_squared(d))) }
    }
    if order.isEmpty { return }
    order.sort { $0.distance > $1.distance }
    let groups = order.reduce(0) { $0 + (Int(live[$1.slot]!.burst.info.y) + 63) / 64 }
    guard let pipeline = draw[target.format.rawValue], let list = upload(c.encoder, order.map(\.slot)), let tasks = c.encoder.allocate(groups, of: UInt32.self) else { return }
    var n = 0
    for (i, o) in order.enumerated() { for g in 0..<(Int(live[o.slot]!.burst.info.y) + 63) / 64 { tasks.pointer[n] = UInt32(i | g << 8); n += 1 } }
    guard c.encoder.use(pipeline, in: r, textures: [c.targets.depth, c.targets.exposure, sun, air, s.noise], buffers: [s.address, list, floors.gpuAddress, tasks.address], constants: k) else { return }
    r.setCullMode(.none)
    r.drawMeshThreadgroups(threadgroupsPerGrid: MTLSize(width: n, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  }
}
