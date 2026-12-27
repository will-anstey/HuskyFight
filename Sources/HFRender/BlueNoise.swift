import Foundation
import HFCore
import Metal

/// 64x64 blue noise by void and cluster (Ulichney 1993), one independent pattern for each channel.
enum BlueNoise {
  static let size = 64

  static func texture(_ gpu: GPU) throws -> any MTLTexture {
    let n = size * size
    let pixels = UnsafeMutablePointer<UInt8>.allocate(capacity: n * 4)
    defer { pixels.deallocate() }
    nonisolated(unsafe) let out = pixels
    DispatchQueue.concurrentPerform(iterations: 4) { c in
      let ranks = pattern(seed: UInt64(c + 1))
      for i in 0..<n { out[i * 4 + c] = UInt8(ranks[i] * 256 / n) }
    }
    let t = try gpu.texture("blue noise", .rgba8Unorm, size, size, usage: .shaderRead, storage: .shared, in: gpu.scene)
    t.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, withBytes: pixels, bytesPerRow: size * 4)
    return t
  }

  private static func pattern(seed: UInt64) -> [Int] {
    let n = size * size
    var energy = [Float](repeating: 0, count: n), on = [Bool](repeating: false, count: n), rank = [Int](repeating: 0, count: n)
    var kernel = [Float](repeating: 0, count: n)
    for y in 0..<size { for x in 0..<size {
      let dx = Float(min(x, size - x)), dy = Float(min(y, size - y))
      kernel[y * size + x] = exp(-(dx * dx + dy * dy) / (2 * 1.9 * 1.9))
    } }
    func toggle(_ i: Int, _ sign: Float) {
      on[i] = sign > 0
      let px = i % size, py = i / size
      energy.withUnsafeMutableBufferPointer { e in
        kernel.withUnsafeBufferPointer { k in
          for y in 0..<size {
            let row = ((y - py) & (size - 1)) * size, base = y * size
            for x in 0..<size { e[base + x] += sign * k[row + ((x - px) & (size - 1))] }
          }
        }
      }
    }
    func extreme(among wanted: Bool) -> Int {
      var best = -1, value: Float = 0
      for i in 0..<n where on[i] == wanted { if best < 0 || (wanted ? energy[i] > value : energy[i] < value) { best = i; value = energy[i] } }
      return best
    }
    var random = SeededRandom(seed: seed)
    let first = n / 10
    var count = 0
    while count < first { let i = random.int(n); if !on[i] { toggle(i, 1); count += 1 } }
    while true {
      let cluster = extreme(among: true)
      toggle(cluster, -1)
      let hole = extreme(among: false)
      toggle(hole, 1)
      if hole == cluster { break }
    }
    let start = on, startEnergy = energy
    for r in (0..<first).reversed() { let i = extreme(among: true); toggle(i, -1); rank[i] = r }
    on = start
    energy = startEnergy
    for r in first..<n { let i = extreme(among: false); toggle(i, 1); rank[i] = r }
    return rank
  }
}
