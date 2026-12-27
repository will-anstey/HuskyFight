// When memory may be used again. Nothing in here knows of Metal, so that Tests/HFRenderTests can check it without a GPU. See GPUWork.

/// Numbers everything that is handed to the GPU, and knows how much of it is done.
struct WorkCount {
  private(set) var given: UInt64 = 0
  /// What has not been reported yet, oldest first.
  private var open: [UInt64] = []

  mutating func give() -> UInt64 { given += 1; open.append(given); return given }
  /// Reports may arrive in any order.
  mutating func finish(_ number: UInt64) { open.removeAll { $0 == number } }
  /// Everything up to this number is done.
  var done: UInt64 { (open.first ?? given + 1) - 1 }
}

/// Keeps things until the work that uses them is done.
struct Releases<Item> {
  private var fresh: [Item] = []
  private var waiting: [(after: UInt64, item: Item)] = []
  private var stopped = false

  /// - Parameter number: the last work that uses it. Nil when that may be the frame that is being encoded, which has no number yet.
  mutating func keep(_ item: Item, after number: UInt64?) {
    if let number { waiting.append((number, item)) } else { fresh.append(item) }
  }

  /// Call when a new frame begins. By then everything that was encoded before has been handed over, the last of it with this number.
  mutating func seal(_ number: UInt64) {
    waiting += fresh.map { (after: number, item: $0) }
    fresh.removeAll()
  }

  /// Hands out what belongs to work up to `done`. Everything else stays.
  mutating func take(done: UInt64) -> [Item] {
    if stopped { return [] }
    let free = waiting.filter { $0.after <= done }.map(\.item)
    if !free.isEmpty { waiting.removeAll { $0.after <= done } }
    return free
  }

  /// After an error nobody knows what the GPU still does, so nothing is handed out any more.
  mutating func stop() { stopped = true }
}

/// Places in memory that frames use in turns.
struct FrameRing {
  private var last: [UInt64]
  /// Whose turn it is.
  private(set) var next = 0

  init(count: Int) { last = [UInt64](repeating: 0, count: count) }

  /// The work that has to be done before the next frame may begin.
  var blocker: UInt64 { last[next] }
  mutating func use(_ place: Int, by number: UInt64) { last[place] = max(last[place], number) }
  /// Only for a frame that has been handed over. One that is left out changes nothing.
  mutating func advance() { next = (next + 1) % last.count }
}
