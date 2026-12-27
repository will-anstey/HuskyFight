import Foundation
import HFCore
import simd

/// What a lift has decided: its last or present trip, when its doors open and close, and where it still has to go.
///
/// Where the cab is and how far its doors are open follows from this and the clock, for every tick and every part of a tick.
/// It changes only on the host, and only when the lift decides something: somebody calls it, the doors have to open again,
/// it departs. At rest and during a trip it stays the same.
///
/// FOR THE NETWORK: send an ElevatorState whenever it differs from the one that a client knows. The client puts all of them into
/// `world.collision.movers.elevatorStates` and calls `pose(tick:)` before every tick that it predicts or replays. The cab is then
/// where it is on the host and carries the client's own player in the same way. No heights have to be sent. Other people in a
/// cab are drawn with `movers.carried`, because their positions are older than the cab that is drawn around them.
public struct ElevatorState: Codable, Sendable, Equatable {
  /// The trip from one of ElevatorDef.stops to another that began on tick `start`. Both are the same before the first trip.
  public var from: UInt8 = 0
  public var to: UInt8 = 0
  public var start: UInt32 = 0
  /// The tick on which the doors begin to open, and the one on which they are closed again. In the future during a trip.
  public var opens: UInt32 = 0
  public var shut: UInt32 = 0
  /// One bit for every stop where somebody waits or wants to go, and `hurry`.
  public var calls: UInt32 = 0

  /// Somebody inside has picked a floor, so there is nobody to wait for.
  public static let hurry: UInt32 = 1 << 31
  /// Ticks that the doors take to open or to close, and that they stay open.
  static let doorTicks = 60, stay = 240
  static let mostStops = 31

  public init() {}
  public init(at stop: Int) { from = UInt8(clamping: stop); to = from }

  /// 0 closed to 60 open.
  func doorTicks(at t: Double) -> Double { max(0, min(Double(Self.doorTicks), min(t - Double(opens), Double(shut) - t))) }
}

public enum ElevatorEvent: UInt8, Codable, Sendable { case called, departed, arrived, opening, closing }

/// A lift at some moment, for drawing and sound.
public struct ElevatorPose: Sendable, Equatable {
  /// World height of the cab's floor, and how fast it goes up.
  public var y: Float
  public var speed: Float = 0
  /// How far the doors of the cab and of the landing `stop` are open, 0 to 1. All other landings are closed.
  public var doors: Float = 0
  /// Where it stands, nil on the way.
  public var stop: Int?
  /// The stop next to it, for the display.
  public var floor: Int
  /// 1 on the way up, -1 on the way down, 0 when it stands.
  public var heading = 0
}

extension ElevatorDef {
  static let speed: Float = 2.5
  /// Seconds that it takes to get up to speed, and as many to stop again.
  static let ramp: Float = 1.4

  /// Seconds for a distance.
  static func duration(_ d: Float) -> Float { d < speed * ramp ? 2 * ramp : d / speed + ramp }

  /// Metres after some seconds of a trip over d metres, and the speed there. Speed follows a smooth curve at both ends.
  static func travelled(_ d: Float, _ t: Float) -> (Float, speed: Float) {
    let v = min(speed, d / ramp), whole = duration(d)
    func start(_ t: Float) -> (Float, Float) { let x = t / ramp; return (v * ramp * x * x * x * (1 - x / 2), v * x * x * (3 - 2 * x)) }
    if t <= 0 { return (0, 0) }
    if t >= whole { return (d, 0) }
    if t < ramp { return start(t) }
    if t > whole - ramp { let e = start(whole - t); return (d - e.0, e.1) }
    return (v * (t - ramp / 2), v)
  }

  func tripTicks(_ a: Int, _ b: Int) -> Int { a == b ? 0 : Int((Self.duration(abs(stops[b].y - stops[a].y)) * Float(TrainSchedule.ticksPerSecond)).rounded(.up)) }

  /// Where the lift is on a tick. fraction is the part of the next tick that has passed, for drawing.
  public func pose(_ s: ElevatorState, tick: UInt32, fraction: Float = 0) -> ElevatorPose { pose(s, at: Double(tick) + Double(fraction)) }

  func pose(_ s: ElevatorState, at t: Double) -> ElevatorPose {
    let a = min(Int(s.from), stops.count - 1), b = min(Int(s.to), stops.count - 1), y0 = stops[a].y, y1 = stops[b].y, since = t - Double(s.start)
    if a != b, since < Double(tripTicks(a, b)) {
      guard since > 0 else { return ElevatorPose(y: y0, stop: a, floor: a) }
      let (d, v) = Self.travelled(abs(y1 - y0), Float(since / TrainSchedule.ticksPerSecond)), up: Float = y1 > y0 ? 1 : -1, y = y0 + up * d
      let near = stops.indices.min { abs(stops[$0].y - y) < abs(stops[$1].y - y) }!
      return ElevatorPose(y: y, speed: up * v, floor: near, heading: Int(up))
    }
    let d = Float(s.doorTicks(at: t)) / Float(ElevatorState.doorTicks)
    return ElevatorPose(y: y1, doors: d * d * (3 - 2 * d), stop: b, floor: b)
  }

  /// The floor that a tap inside picks: one up, and from the top to the bottom.
  public func next(_ s: ElevatorState) -> Int { Int(s.to) + 1 < stops.count ? Int(s.to) + 1 : 0 }

  var isUsable: Bool {
    let n = stops.count, size = [width, depth, height, doorWidth, yaw] + stops.map(\.y)
    return n >= 2 && n <= ElevatorState.mostStops && position.isFinite && size.allSatisfy(\.isFinite) && width > 0.6 && depth > 0.6 && height > 1.8
      && doorWidth > 0.6 && doorWidth <= width && zip(stops, stops.dropFirst()).allSatisfy { $0.y + 0.5 < $1.y }
  }

  // MARK: Shape, in the cab's own frame: x to its right, y up from its floor, z to its back. Measures of Tools/blender/items_elevators.py

  static let wall: Float = 0.05
  public var doorHeight: Float { 2.1 * height / 2.4 }
  /// The planes of the cab's doors and of the landing's, in front of the cab's middle.
  public var cabDoorPlane: Float { depth / 2 + 0.075 }
  public var landingDoorPlane: Float { depth / 2 + 0.13 }
  /// Half the thickness of a leaf. Closed leaves overlap by a hair, so that nothing gets through between them.
  static let leafHalf: Float = 0.015

  /// The cab's walls and doors. front and rear say how far those doors are open; rear is nil for a cab with a solid back.
  func cabBoxes(front: Float, rear: Float?, _ body: (_ center: SIMD3<Float>, _ half: SIMD3<Float>, SurfaceTag) -> Void) {
    let x = width / 2, z = depth / 2, w = Self.wall, h = height, e = doorWidth / 2, dh = doorHeight
    body(SIMD3(0, -0.04, 0), SIMD3(x + w, 0.04, z + 0.075), .plastic)
    body(SIMD3(0, h + w, 0), SIMD3(x + w, w, z + w), .metal)
    for s in [Float(-1), 1] as InlineArray<2, Float> { body(SIMD3(s * (x + w / 2), h / 2, 0), SIMD3(w / 2, h / 2, z + w), .metal) }
    func side(_ s: Float, _ open: Float) {
      for k in [Float(-1), 1] as InlineArray<2, Float> {
        body(SIMD3(k * (e + x + w) / 2, h / 2, s * (z + w / 2)), SIMD3((x + w - e) / 2, h / 2, w / 2), .metal)
        body(SIMD3(k * e * (0.5 + open), dh / 2, s * cabDoorPlane), SIMD3(e / 2 + 0.002, dh / 2, Self.leafHalf), .metal)
      }
      body(SIMD3(0, (dh + h) / 2, s * (z + w / 2)), SIMD3(e, (h - dh) / 2, w / 2), .metal)
    }
    side(-1, front)
    if let rear { side(1, rear) } else { body(SIMD3(0, h / 2, z + w / 2), SIMD3(x, h / 2, w / 2), .metal) }
  }

  func landingBoxes(rear: Bool, open: Float, _ body: (_ center: SIMD3<Float>, _ half: SIMD3<Float>, SurfaceTag) -> Void) {
    let e = doorWidth / 2, dh = doorHeight
    for k in [Float(-1), 1] as InlineArray<2, Float> { body(SIMD3(k * e * (0.5 + open), dh / 2, (rear ? 1 : -1) * landingDoorPlane), SIMD3(e / 2 + 0.002, dh / 2, Self.leafHalf), .metal) }
  }

  // MARK: Drawing

  /// Size of this lift against that of the models.
  private var scale: SIMD3<Float> { SIMD3(width / 1.9, height / 2.4, depth / 1.6) }
  private func placed(_ x: Float, _ y: Float, _ z: Float, turned: Bool, scale s: SIMD3<Float>) -> simd_float4x4 {
    let p = SIMD3(position.x, y, position.z) + right(yaw: yaw) * x - HFCore.forward(yaw: yaw) * z
    return simd_float4x4(translation: p, rotation: yawRotation(turned ? yaw + .pi : yaw), scale: s)
  }

  /// For `elevator_cab`, with the cab's floor at world height y.
  public func cabTransform(y: Float) -> simd_float4x4 { placed(0, y, 0, turned: false, scale: scale) }

  /// For the two leaves `elevator_door_cab` at world height y. rear: the pair at the back of the cab, only for lifts with such a stop.
  public func cabDoorTransforms(y: Float, open: Float, rear: Bool = false) -> (simd_float4x4, simd_float4x4) { leaves(y, open, (rear ? 1 : -1) * cabDoorPlane) }

  /// For the two leaves `elevator_door_landing` of a stop. open is ElevatorPose.doors where the cab stands, and 0 everywhere else.
  public func landingDoorTransforms(stop: Int, open: Float) -> (simd_float4x4, simd_float4x4) { leaves(stops[stop].y, open, (stops[stop].rear == true ? 1 : -1) * landingDoorPlane) }

  private func leaves(_ y: Float, _ open: Float, _ z: Float) -> (simd_float4x4, simd_float4x4) {
    let e = doorWidth / 2, x = e * (1 + open), s = SIMD3(doorWidth / 1.1, height / 2.4, 1)
    return (placed(-x, y, z, turned: false, scale: s), placed(x, y, z, turned: true, scale: s))
  }
  public var hasRearDoors: Bool { stops.contains { $0.rear == true } }
}

extension ElevatorState {
  /// One tick of the host, before `pose`. blocked: a leaf would touch somebody.
  public mutating func advance(to tick: UInt32, _ e: ElevatorDef, blocked: Bool) -> ElevatorEvent? {
    let t = Int(tick), arrive = Int(start) + e.tripTicks(Int(from), Int(to)), whole = Self.doorTicks
    if t < arrive { return nil }
    let here: UInt32 = 1 << UInt32(to)
    if from != to, t == arrive { calls &= ~(here | Self.hurry); return .arrived }
    if t < Int(opens) { return nil }
    let open = Int(doorTicks(at: Double(t))), closing = t > Int(shut) - whole

    /// Opens the doors from wherever they are now.
    func reopen(for stay: Int) { opens = UInt32(max(0, t - open)); shut = UInt32(t + whole - open + stay + whole) }
    if calls & here != 0 {
      calls &= ~here
      if closing { reopen(for: Self.stay); return .opening }
      shut = UInt32(max(Int(shut), t + whole + Self.stay / 2))
    }
    if blocked, closing, open > 0 { reopen(for: 60); return .opening }
    let wanted = calls & ((1 << UInt32(e.stops.count)) - 1)
    if t >= Int(shut) {
      guard wanted != 0 else { calls = 0; return nil }
      // On in the same direction as long as somebody wants to go there.
      let above = wanted & ~((here << 1) &- 1), below = wanted & (here - 1)
      let up = above == 0 ? nil : above.trailingZeroBitCount, down = below == 0 ? nil : 31 - below.leadingZeroBitCount
      guard let next = to >= from ? up ?? down : down ?? up else { calls = 0; return nil }
      (from, to, start) = (to, UInt8(next), tick)
      opens = UInt32(t + e.tripTicks(Int(from), next) + 12)
      shut = opens + UInt32(2 * whole + Self.stay)
      calls = wanted
      return .departed
    }
    if !closing, open == whole, wanted != 0 {
      // Whoever called it gets time to step in. Somebody inside who has picked a floor does not have to wait.
      let last = calls & Self.hurry != 0 ? t + 8 : max(t, Int(opens) + whole + 120)
      shut = UInt32(min(Int(shut), last + whole))
    }
    return t == Int(opens) ? .opening : t == Int(shut) - whole ? .closing : nil
  }
}
