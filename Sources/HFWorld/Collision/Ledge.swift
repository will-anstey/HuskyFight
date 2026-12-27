import HFCore
import simd

extension CollisionWorld {
  public struct Ledge: Sendable {
    /// Where the feet end up.
    public var feet: SIMD3<Float>
    /// There is only room to crouch up there.
    public var low: Bool
  }

  /// Finds the top of a crate or a low wall in front of somebody, with free space to climb up and stand on it.
  /// direction is horizontal and of unit length. Rises are measured from the feet.
  public func ledge(feet: SIMD3<Float>, direction d: SIMD3<Float>, height: Float, radius: Float, minRise: Float, maxRise: Float) -> Ledge? {
    for ahead in [radius + 0.1, radius + 0.28] as InlineArray<2, Float> {
      let above = feet + d * ahead + SIMD3(0, maxRise + 0.1, 0)
      if overlapsSphere(center: above, radius: 0.08) { continue }
      guard let top = raycast(from: above, direction: SIMD3(0, -1, 0), maxDistance: maxRise + 0.1 - minRise), top.normal.y >= Self.walkableCosine else { continue }
      let rise = top.position.y - feet.y
      let target = SIMD3(top.position.x, top.position.y, top.position.z) + d * 0.14
      // The far side may drop away or go up at once, so stand where the ground is known.
      let ground = groundHeight(at: target).map { abs($0 - target.y) < 0.12 ? $0 : target.y } ?? target.y
      let stand = SIMD3(target.x, ground, target.z)
      let tall = !overlapsCapsule(feet: stand, height: height, radius: radius - 0.02, ignoringBelow: 0.15)
      if !tall, overlapsCapsule(feet: stand, height: 1.25, radius: radius - 0.02, ignoringBelow: 0.15) { continue }
      let slim = radius - 0.05, body = tall ? height : 1.25
      if sweepCapsule(feet: feet + SIMD3(0, 0.05, 0), height: body - 0.05, radius: slim, by: SIMD3(0, rise + 0.05, 0)) != nil { continue }
      if sweepCapsule(feet: SIMD3(feet.x, ground + 0.1, feet.z), height: body - 0.1, radius: slim, by: SIMD3(stand.x - feet.x, 0, stand.z - feet.z)) != nil { continue }
      return Ledge(feet: stand, low: !tall)
    }
    return nil
  }
}
