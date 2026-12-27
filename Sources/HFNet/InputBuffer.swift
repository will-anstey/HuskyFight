import Foundation
import HFSim

/// Inputs of one client on the host, waiting for their tick. The host takes exactly one per tick, whatever arrives,
/// so nobody can move faster by sending more.
struct InputBuffer {
  private static let size: UInt32 = 128
  /// Inputs further ahead than this are nonsense.
  private static let maxLead: UInt32 = 60
  /// For how many ticks the last known input is repeated before the player lets go of everything.
  private static let maxRepeats = 15

  private var ring = [PlayerInput?](repeating: nil, count: Int(size))
  /// Ticks that had to be made up because their input was missing.
  private var missed = [UInt32](repeating: 0, count: Int(size))
  private var last = PlayerInput()
  private var repeats = 0
  /// Buttons of inputs that came too late. A short press must not get lost.
  private var late: Buttons = []
  /// With these, `slot` means something else than the inventory: a floor, an emote. It has to stay with them.
  private static let choices: Buttons = [.floor, .emote]
  private var lateChoice: UInt8?

  /// Newest tick for which there is an input, 0 if none has arrived.
  private(set) var newest: UInt32 = 0
  private(set) var substituted = 0

  /// `done` is the last tick that the simulation has finished.
  mutating func insert(_ i: PlayerInput, done: UInt32) {
    let slot = Int(i.tick % InputBuffer.size)
    if i.tick <= done {
      if missed[slot] == i.tick, i.tick != 0 {
        missed[slot] = 0
        late.formUnion(i.buttons)
        if !i.buttons.isDisjoint(with: InputBuffer.choices) { lateChoice = i.slot }
      }
      return
    }
    guard i.tick - done <= InputBuffer.maxLead else { return }
    if ring[slot]?.tick != i.tick { ring[slot] = i }
    newest = max(newest, i.tick)
  }

  mutating func take(_ tick: UInt32) -> PlayerInput {
    let slot = Int(tick % InputBuffer.size)
    if let i = ring[slot], i.tick == tick {
      last = i
      repeats = 0
    } else {
      repeats += 1
      substituted += 1
      missed[slot] = tick
      if repeats > InputBuffer.maxRepeats { last.move = .zero; last.buttons.formIntersection([.crouch, .leftShoulder]) }
    }
    ring[slot] = nil
    var i = last
    i.tick = tick
    i.buttons.formUnion(late)
    if let lateChoice { i.slot = lateChoice }
    late = []
    lateChoice = nil
    return i
  }

  mutating func reset() { self = InputBuffer() }
}
