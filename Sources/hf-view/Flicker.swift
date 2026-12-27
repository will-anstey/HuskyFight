import Foundation
import HFCore
import HFRender
import Metal
import simd

/// Measures what changes from frame to frame while the camera stands still or turns slowly, after tone mapping, in steps of an 8 bit display.
struct Flicker {
  private let width: Int, height: Int
  private var last: [SIMD4<UInt8>] = []
  private var lastCamera = CameraState()
  private var sum: [Float], worst: [Float]
  private var frames = 0

  init(width: Int, height: Int) {
    (self.width, self.height) = (width, height)
    sum = [Float](repeating: 0, count: width * height)
    worst = sum
  }

  /// Compares a picture with the one before. If the camera turned, each pixel is compared with the place where it was, and may take
  /// any value that its neighbours had there, so that sharp detail does not count as flicker.
  mutating func add(_ t: any MTLTexture, camera: CameraState) {
    let w = width, h = height
    var now = [SIMD4<UInt8>](repeating: SIMD4(), count: w * h)
    t.getBytes(&now, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    defer { last = now; lastCamera = camera }
    if last.isEmpty { return }
    let turned = camera.yaw != lastCamera.yaw || camera.pitch != lastCamera.pitch
    struct Basis { var x: SIMD3<Float>, y: SIMD3<Float>, z: SIMD3<Float> }
    func basis(_ c: CameraState) -> Basis {
      let z = direction(yaw: c.yaw, pitch: c.pitch), x = right(yaw: c.yaw), ty = tan(c.fovY / 2)
      return Basis(x: x * (ty * Float(w) / Float(h)), y: simd_cross(x, z) * ty, z: z)
    }
    let a = basis(camera), b = basis(lastCamera)
    let old = last
    sum.withUnsafeMutableBufferPointer { sum in
      worst.withUnsafeMutableBufferPointer { worst in
        nonisolated(unsafe) let s = sum, m = worst
        now.withUnsafeBufferPointer { now in
          old.withUnsafeBufferPointer { old in
            nonisolated(unsafe) let n = now, o = old
            DispatchQueue.concurrentPerform(iterations: h) { y in
              for x in 0..<w {
                let c = SIMD4<Int32>(truncatingIfNeeded: n[y * w + x])
                var d: Float
                if turned {
                  let u = (Float(x) + 0.5) / Float(w) * 2 - 1, v = 1 - (Float(y) + 0.5) / Float(h) * 2, r = a.z + a.x * u + a.y * v
                  let k = simd_dot(r, b.z), px = simd_dot(r, b.x) / simd_length_squared(b.x) / k, py = simd_dot(r, b.y) / simd_length_squared(b.y) / k
                  let qx = Int(((px + 1) * 0.5 * Float(w)).rounded(.down)), qy = Int(((1 - py) * 0.5 * Float(h)).rounded(.down))
                  if qx < 1 || qy < 1 || qx >= w - 1 || qy >= h - 1 { continue }
                  var lo = SIMD4<Int32>(repeating: 255), hi = SIMD4<Int32>(repeating: 0)
                  for j in -1...1 { for i in -1...1 { let q = SIMD4<Int32>(truncatingIfNeeded: o[(qy + j) * w + qx + i]); lo = simd_min(lo, q); hi = simd_max(hi, q) } }
                  let e = simd_max(simd_max(lo &- c, c &- hi), SIMD4(repeating: 0))
                  d = Float(max(e.x, e.y, e.z))
                } else {
                  let e = simd_abs(c &- SIMD4<Int32>(truncatingIfNeeded: o[y * w + x]))
                  d = Float(max(e.x, e.y, e.z))
                }
                // One step up or down is the dither of the final image.
                d = max(0, d - 1)
                s[y * w + x] += d
                m[y * w + x] = max(m[y * w + x], d)
              }
            }
          }
        }
      }
    }
    frames += 1
  }

  /// Writes the map: how much each pixel changes per frame on average (blue 1, green 3, yellow 8, red 20 steps and more).
  func finish(_ t: any MTLTexture, to url: URL) -> String {
    let n = Float(max(frames, 1))
    var map = [SIMD4<UInt8>](repeating: SIMD4(0, 0, 0, 255), count: width * height), total: Double = 0, over: [Int] = [0, 0, 0]
    let stops: [(Float, SIMD3<Float>)] = [(0, SIMD3(0.05, 0.05, 0.05)), (0.3, SIMD3(0.08, 0.08, 0.3)), (1, SIMD3(0.1, 0.3, 1)), (3, SIMD3(0.1, 0.9, 0.3)), (8, SIMD3(1, 0.9, 0.1)), (20, SIMD3(1, 0.1, 0.05))]
    for i in map.indices {
      let v = sum[i] / n
      total += Double(v)
      for (k, limit) in [Float(4), 12, 32].enumerated() where worst[i] >= limit { over[k] += 1 }
      let k = stops.lastIndex { $0.0 <= v } ?? 0, a = stops[k], b = stops[min(k + 1, stops.count - 1)], f = b.0 > a.0 ? min((v - a.0) / (b.0 - a.0), 1) : 0, c = lerp(a.1, b.1, f) * 255
      map[i] = SIMD4(UInt8(c.z), UInt8(c.y), UInt8(c.x), 255)
    }
    t.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: map, bytesPerRow: width * 4)
    _ = Renderer.writePNG(t, to: url)
    let p = 100 / Double(map.count)
    return String(format: "flicker %.3f steps per pixel and frame; pixels that ever jump by 4 steps %.2f %%, by 12 %.2f %%, by 32 %.3f %%", total / Double(map.count),
                  Double(over[0]) * p, Double(over[1]) * p, Double(over[2]) * p)
  }
}

/// Lets the picture settle, then compares each frame with the one before. Time runs as in the game, at 120 frames per second.
func measureFlicker(_ v: Viewer, to file: String) throws {
  let o = v.options, (w, h) = try size(o), count = max(2, Int(try o.number("flicker", 60))), settle = Int(try o.number("frames", 240))
  let pan = radians(try o.number("pan", 0)), dt: Float = 1 / 120, r = v.renderer, image = try r.makeImage(width: w, height: h), start = v.frame.camera, url = URL(fileURLWithPath: file)
  var f = Flicker(width: w, height: h)
  for i in 0..<settle + count {
    try autoreleasepool {
      v.update(time: 100 + Double(i) * Double(dt), dt: dt)
      v.frame.camera = start
      v.frame.camera.yaw = start.yaw + pan * dt * Float(i - settle)
      v.frame.camera.cut = i == 0
      r.render(v.frame, to: image)
      if let f = r.failure { throw Failure(f) }
      if i >= settle { r.waitUntilCompleted(); f.add(image, camera: v.frame.camera) }
    }
  }
  _ = Renderer.writePNG(image, to: url)
  print(f.finish(image, to: url.deletingPathExtension().appendingPathExtension("flicker.png")))
  print("wrote \(url.path)")
}
