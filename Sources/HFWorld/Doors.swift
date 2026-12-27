import HFCore
import simd

/// One moving panel of a door: a thin upright box.
public struct DoorLeaf: Sendable {
  public var center: SIMD3<Float>
  public var half: SIMD3<Float>
  /// Its width runs along right(yaw).
  public var yaw: Float
}

// Same conventions as SceneBuilder in the app, which draws them: the opening is centred on `position`, local -Z is `yaw` (inwards).
// A single leaf hinges at local x = -width/2, the second leaf of a double door at +width/2.
extension DoorDef {
  public static let openAngle: Float = radians(98)
  public static let thickness: Float = 0.045
  static let slide: Float = 0.94

  /// angle is -1 fully open outwards, 0 closed, 1 fully open inwards.
  public func leaves(angle: Float) -> InlineLeaves {
    let r = right(yaw: yaw), f = forward(yaw: yaw), half = width / 2
    // Slightly smaller than the opening, so that a closed leaf does not scrape its frame.
    let up = SIMD3<Float>(0, height / 2, 0)
    if kind == .sliding {
      let c = position + r * (abs(angle) * width * Self.slide) - f * 0.06 + up
      return InlineLeaves(DoorLeaf(center: c, half: SIMD3(half, height / 2 - 0.01, Self.thickness / 2), yaw: yaw), nil)
    }
    let leaf = kind == .double ? half : width, swing = angle * Self.openAngle
    func panel(_ hinge: SIMD3<Float>, _ along: SIMD3<Float>, _ yaw: Float) -> DoorLeaf {
      DoorLeaf(center: hinge + along * (leaf / 2) + up, half: SIMD3(leaf / 2 - 0.01, height / 2 - 0.01, Self.thickness / 2), yaw: yaw)
    }
    // right(yaw - swing) is the closed direction turned towards the inside.
    let first = panel(position - r * half, right(yaw: yaw - swing), yaw - swing)
    guard kind == .double else { return InlineLeaves(first, nil) }
    return InlineLeaves(first, panel(position + r * half, -right(yaw: yaw + swing), yaw + swing))
  }

  /// Everything that a leaf can reach.
  func swingBounds(leaf k: Int) -> AABB {
    var b = AABB.empty
    let r = right(yaw: yaw), f = forward(yaw: yaw), half = width / 2
    let reach: Float = kind == .sliding ? 0.1 : kind == .double ? half : width
    let side: Float = kind == .sliding ? half + width * Self.slide : half + 0.2
    let ends = kind == .double ? (k == 0 ? [-side, 0.03] : [-0.03, side]) : [-side, side]
    for x in ends { for z in [-reach, reach] { b.grow(position + r * x + f * z); b.grow(position + r * x + f * z + SIMD3(0, height, 0)) } }
    return b.expanded(0.05)
  }

  /// Sound and impacts, by prefab.
  public var surface: SurfaceTag { prefab.contains("glass") && !prefab.contains("wood") ? .glass : prefab.contains("metal") ? .metal : .wood }
}

/// One or two leaves without an allocation.
public struct InlineLeaves: Sequence, Sendable {
  public let first: DoorLeaf
  public let second: DoorLeaf?
  init(_ a: DoorLeaf, _ b: DoorLeaf?) { first = a; second = b }

  public struct Iterator: IteratorProtocol {
    var leaves: InlineLeaves
    var next_ = 0
    public mutating func next() -> DoorLeaf? {
      next_ += 1
      return next_ == 1 ? leaves.first : next_ == 2 ? leaves.second : nil
    }
  }
  public func makeIterator() -> Iterator { Iterator(leaves: self) }
}
