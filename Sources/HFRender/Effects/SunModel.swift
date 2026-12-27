import Foundation
import HFCore
import simd

/// Where the sun, the moon and the stars stand over Boston, and how the air colours sunlight.
enum SunModel {
  static let latitude = radians(42.34), longitude: Float = 71.0885

  // MARK: Time

  /// Angle of the sun past south, in radians, for a clock on the wall. `day` counts from 1 January.
  static func hourAngle(clock: Float, day: Float) -> Float {
    // Eastern time, with daylight saving from the second Sunday of March to the first Sunday of November.
    let summer: Float = day > 66.5 && day < 305 ? 1 : 0, b = 2 * .pi * (day - 81) / 365
    let equation = 9.87 * sin(2 * b) - 7.53 * cos(b) - 1.5 * sin(b)
    return radians(15) * (clock - summer + (4 * (75 - longitude) + equation) / 60 - 12)
  }

  /// Unit vector to something at an hour angle and a declination.
  private static func direction(hour a: Float, declination d: Float) -> SIMD3<Float> {
    let up = sin(latitude) * sin(d) + cos(latitude) * cos(d) * cos(a), north = cos(latitude) * sin(d) - sin(latitude) * cos(d) * cos(a)
    return simd_normalize(SIMD3(-cos(d) * sin(a), up, -north))
  }

  static func direction(hour clock: Float, day: Float) -> SIMD3<Float> { place(clock: clock, day: day).sun }

  struct Heavens {
    var sun: SIMD3<Float>, moon: SIMD3<Float>
    /// Illuminated share of the moon.
    var phase: Float
    /// Rows of the rotation from the world to the fixed stars: x to the spring equinox, z to the north pole.
    var stars: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
  }

  /// Days before August belong to 2027, the others to 2026, so that the moon has its real phase: full on 24 December 2026.
  static func place(clock: Float, day: Float) -> Heavens {
    let tilt = radians(23.44), h = hourAngle(clock: clock, day: day), date = day + clock / 24
    let anomaly = 2 * .pi * (date - 3.5) / 365.25, sunLongitude = 2 * .pi * (date - 79.7) / 365.25 + radians(1.91) * (sin(anomaly) + sin(2 * .pi * 76.2 / 365.25))
    func equatorial(_ l: Float, _ b: Float) -> (ra: Float, declination: Float) {
      (atan2(sin(l) * cos(tilt) - tan(b) * sin(tilt), cos(l)), asin(simd_clamp(sin(b) * cos(tilt) + cos(b) * sin(tilt) * sin(l), -1, 1)))
    }
    let s = equatorial(sunLongitude, 0), sidereal = s.ra + h
    let sinceFull = date - 358.85 + (day < 213 ? 365 : 0), elongation = .pi + 2 * .pi * sinceFull / 29.530589
    let node = radians(322 - 0.05295 * sinceFull), moonLongitude = sunLongitude + elongation
    let m = equatorial(moonLongitude, radians(5.145) * sin(moonLongitude - node))
    // World axes seen from the equator: x east, y up, z south.
    let (sl, cl) = (sin(latitude), cos(latitude)), (ss, cs) = (sin(sidereal), cos(sidereal))
    let south = SIMD3<Float>(0, cl, sl), east = SIMD3<Float>(1, 0, 0)
    return Heavens(sun: direction(hour: h, declination: s.declination), moon: direction(hour: sidereal - m.ra, declination: m.declination), phase: (1 - cos(elongation)) / 2,
                   stars: (cs * south - ss * east, ss * south + cs * east, SIMD3(0, sl, -cl)))
  }

  // MARK: Air. The same as in EffectsAtmosphere.metal. Lengths in kilometres.

  private static let earth: Float = 6371, air: Float = 6471

  private static func extinction(_ h: Float) -> SIMD3<Float> {
    SIMD3(5.802e-3, 13.558e-3, 33.1e-3) * exp(-h / 8) + 4.44e-3 * exp(-h / 1.2) + SIMD3(0.65e-3, 1.881e-3, 0.085e-3) * max(0, 1 - abs(h - 25) / 15)
  }

  private static func shell(_ p: SIMD3<Float>, _ d: SIMD3<Float>) -> Float {
    let b = simd_dot(p, d), c = simd_length_squared(p) - air * air
    return -b + max(0, b * b - c).squareRoot()
  }

  /// Share of sunlight that reaches a point `height` km above the ground.
  static func transmittance(_ sun: SIMD3<Float>, height: Float = 0.05) -> SIMD3<Float> {
    let p = SIMD3(0, earth + height, 0), b = simd_dot(p, sun)
    if b < 0 && b * b - simd_length_squared(p) + earth * earth > 0 { return SIMD3() }
    let step = shell(p, sun) / 24
    var t = SIMD3<Float>()
    for i in 0..<24 { t += extinction(simd_length(p + sun * ((Float(i) + 0.5) * step)) - earth) * step }
    return SIMD3(exp(-t.x), exp(-t.y), exp(-t.z))
  }

  static func clearSky(_ direction: SIMD3<Float>, sun: SIMD3<Float>, light: SIMD3<Float>) -> SIMD3<Float> {
    let p = SIMD3<Float>(0, earth + 0.05, 0), d = simd_normalize(SIMD3(direction.x, max(direction.y, 0.002), direction.z))
    let length = shell(p, d), mu = simd_dot(d, sun), g: Float = 0.78
    let rayleigh = 3 / (16 * Float.pi) * (1 + mu * mu), mie = (1 - g * g) / (4 * .pi * pow(1 + g * g - 2 * g * mu, 1.5))
    // Stands in for light that is scattered more than once. It outlasts the sunset by a few degrees.
    let again = 0.15 * exp(min(0, sun.y - 0.05) * 45)
    var sum = SIMD3<Float>(), through = SIMD3<Float>(1, 1, 1), last: Float = 0
    for i in 0..<10 {
      let t = length * pow(Float(i + 1) / 10, 2), step = t - last
      last = t
      let q = p + d * (t - step * 0.5), h = simd_length(q) - earth, e = extinction(h) * step
      let lit = transmittance(sun, height: max(0.01, h))
      let r = SIMD3<Float>(5.802e-3, 13.558e-3, 33.1e-3) * exp(-h / 8), m = 4e-3 * exp(-h / 1.2)
      sum += through * (r * (lit * rayleigh + (lit + again) * 0.045) + m * lit * (mie + 0.03)) * step
      through *= SIMD3(exp(-e.x), exp(-e.y), exp(-e.z))
    }
    return sum * light * .pi
  }

  /// Projects a radiance function onto the harmonics that skyIrradiance in Common.metal evaluates.
  static func harmonics(_ radiance: (SIMD3<Float>) -> SIMD3<Float>) -> SkyHarmonics {
    let n = 96
    var h = SkyHarmonics()
    for i in 0..<n {
      let y = 1 - 2 * (Float(i) + 0.5) / Float(n), r = (1 - y * y).squareRoot(), a = Float(i) * 2.3999632
      let d = SIMD3(cos(a) * r, y, sin(a) * r), l = SIMD4(radiance(d) * (4 * .pi / Float(n)), 0)
      h.c.0 += l * (0.282095 * 0.282095)
      let first: Float = 2 / 3 * 0.488603 * 0.488603, second: Float = 0.25 * 1.092548 * 1.092548
      h.c.1 += l * (first * d.y)
      h.c.2 += l * (first * d.z)
      h.c.3 += l * (first * d.x)
      h.c.4 += l * (second * d.x * d.y)
      h.c.5 += l * (second * d.y * d.z)
      h.c.6 += l * (0.25 * 0.315392 * 0.315392 * (3 * d.z * d.z - 1))
      h.c.7 += l * (second * d.x * d.z)
      h.c.8 += l * (0.25 * 0.546274 * 0.546274 * (d.x * d.x - d.y * d.y))
    }
    return h
  }
}
