import Foundation
import HFCore
import HFSim
import HFWorld
import simd

/// The replicated part of a match at one tick, in integers: what the host has, or what one client has been told.
struct ReplicatedWorld: Sendable {
  enum Kind: Int, CaseIterable { case items, containers, projectiles, doors, elevators }

  var tick: UInt32 = 0
  var globals = [Int32](repeating: 0, count: Rows.globals.stride)
  var players = EntityTable(Rows.players)
  /// Only rows of players that the receiver controls or watches.
  var details = EntityTable(Rows.details)
  var things = [EntityTable(Rows.items), EntityTable(Rows.containers), EntityTable(Rows.projectiles), EntityTable(Rows.doors), EntityTable(Rows.elevators)]
  /// Panes of glass that are gone, in the order in which they broke, so that a client always knows a first part of the list.
  var panes: [UInt32] = []
  var hasAllPanes = true

  subscript(kind: Kind) -> EntityTable {
    get { things[kind.rawValue] }
    _modify { yield &things[kind.rawValue] }
  }

  init() {}

  /// Items, containers and lifts at the beginning of a match. Every Mac can work them out by itself, see NetSession.layOut.
  init(layout s: MatchState) {
    var m = MatchState(), last = Shadows()
    (m.items, m.containers, m.elevators) = (s.items, s.containers, s.elevators)
    update(from: m, &last)
    globals = ReplicatedWorld().globals
    tick = 0
  }

  /// The same number for the same things on every Mac.
  var checksum: UInt64 {
    var h: UInt64 = 0xCBF2_9CE4_8422_2325
    for t in things {
      t.forEach { id, row in
        h = (h ^ UInt64(id)) &* 0x100_0000_01B3
        for i in 1..<t.schema.stride { h = (h ^ UInt64(UInt32(bitPattern: row[i]))) &* 0x100_0000_01B3; h ^= h >> 31 }
      }
    }
    return h
  }

  /// Takes over a new state. Rows that did not change keep their pages, which makes later comparisons cheap.
  /// `last` belongs to this world and remembers the state of the last call.
  mutating func update(from s: MatchState, _ last: inout Shadows) {
    tick = s.tick
    withUnsafeTemporaryAllocation(of: Int32.self, capacity: 256) { b in
      let row = b.baseAddress!
      globals.withUnsafeMutableBufferPointer { Rows.write(s, to: $0.baseAddress!) }
      for p in s.players {
        let id = UInt32(p.id.rawValue)
        // The old row is an input, see Rows.write.
        players.with(orZeros: id) { row.update(from: $0, count: Rows.players.stride) }
        Rows.write(p, tick: s.tick, to: row)
        players.set(id, row)
        Rows.writeDetail(p, tick: s.tick, to: row)
        details.set(id, row)
      }
      follow(s.items, &last.items, .items) { Rows.write($0, to: row); return row }
      follow(s.containers, &last.containers, .containers) { Rows.write($0, to: row); return row }
      for p in s.projectiles { Rows.write(p, tick: s.tick, to: row); self[.projectiles].set(p.id, row) }
      follow(s.doors, &last.doors, .doors) { d in
        Rows.write(d, to: row)
        return row[DoorWord.angle] == 0 && row[DoorWord.target] == 0 && !d.broken ? nil : row
      }
      for (i, e) in s.elevators.enumerated() {
        Rows.write(e, to: row)
        if e == ElevatorState() { self[.elevators].remove(UInt32(i)) } else { self[.elevators].set(UInt32(i), row) }
      }
    }
    if panes.count != s.brokenPanes.count { panes = s.brokenPanes }
    prune(&players, s.players.count) { Set(s.players.map { UInt32($0.id.rawValue) }) }
    prune(&details, s.players.count) { Set(s.players.map { UInt32($0.id.rawValue) }) }
    prune(&self[.items], s.items.count) { Set(s.items.map(\.id)) }
    prune(&self[.containers], s.containers.count) { Set(s.containers.map(\.id)) }
    prune(&self[.projectiles], s.projectiles.count) { Set(s.projectiles.map(\.id)) }
  }

  /// Writes the rows of what has changed in a list. `write` returns nil for something that needs no row.
  private mutating func follow<T>(_ list: [T], _ last: inout Shadow<T>, _ kind: Kind, _ write: (T) -> UnsafeMutablePointer<Int32>?) {
    func put(_ e: T) { if let row = write(e) { self[kind].set(e.id, row) } else { self[kind].remove(e.id) } }
    if !last.update(list, changed: put, gone: { self[kind].remove($0) }) { for e in list { put(e) } }
  }

  /// Removes rows without an entity. The set is only needed on the few ticks when something disappeared.
  private func prune(_ t: inout EntityTable, _ expected: Int, _ ids: () -> Set<UInt32>) {
    guard t.count != expected else { return }
    let keep = ids()
    var gone: [UInt32] = []
    t.forEach { id, _ in if !keep.contains(id) { gone.append(id) } }
    for id in gone { t.remove(id) }
  }
}

/// How often something at a distance is worth sending, counted in snapshots.
enum Relevance {
  static func playerInterval(_ metres: Float) -> UInt32 { metres < 90 ? 1 : metres < 180 ? 2 : metres < 320 ? 3 : 5 }
  /// For things that change all the time, such as a falling item. What lies still is sent once, whatever the distance.
  static func thingInterval(_ metres: Float) -> UInt32 { metres < 100 ? 1 : metres < 200 ? 3 : 10 }
}

struct Viewer {
  /// The receiver's own player, or none for a spectator.
  var player: PlayerID
  /// Whom the camera follows.
  var watching: PlayerID
  /// Where the camera is if it follows nobody.
  var fallback = SIMD3<Float>(0, 0, 0)
}

struct SnapshotHeader: Equatable {
  /// Counts matches, so that a late snapshot of the previous one is recognised.
  var match: UInt8
  var tick: UInt32
  /// Tick of the state that the differences refer to.
  var base: UInt32?
  /// Without a base, they refer to the layout at the beginning of the match instead of to nothing.
  var isFromLayout = false
  /// How many ticks of input beyond `tick` the host already had. The client steers its clock by this.
  var inputMargin: Int8
}

/// Snapshots: differences to a state that the client has confirmed, most relevant first, up to a size limit.
/// What does not fit is simply still different next time, so nothing has to be tracked or repeated.
enum Snapshot {
  private struct Candidate {
    var order: Float
    var id: UInt32
    var kind: UInt8
    var removed: Bool
  }

  /// In place of the age of the base, which the host keeps below this.
  private static let fromLayout: UInt8 = 255

  /// Returns the state that the client has after applying the snapshot.
  static func encode(_ world: ReplicatedWorld, header: SnapshotHeader, base: ReplicatedWorld?, viewer: Viewer, count: UInt32,
                     doorPositions: [SIMD3<Float>], maxBytes: Int, to w: inout BitWriter) -> ReplicatedWorld {
    let limit = maxBytes * 8 - 4   // room for the end marks
    w.byte(header.match)
    w.u32(header.tick)
    w.byte(header.isFromLayout ? fromLayout : header.base.map { UInt8(clamping: header.tick &- $0) } ?? 0)
    w.byte(UInt8(bitPattern: header.inputMargin))

    var view = base ?? ReplicatedWorld()
    view.tick = world.tick
    world.globals.withUnsafeBufferPointer { now in view.globals.withUnsafeBufferPointer { Rows.globals.encode(now.baseAddress!, from: $0.baseAddress!, tick: world.tick, to: &w) } }
    view.globals = world.globals

    // Players.
    let own = UInt32(viewer.player.rawValue), watched = UInt32(viewer.watching.rawValue)
    let eye = world.players.with(watched) { $0?.centimetres(PlayerWord.x) } ?? world.players.with(own) { $0?.centimetres(PlayerWord.x) } ?? viewer.fallback
    var order: [Candidate] = []
    order.reserveCapacity(64)
    world.players.forEach { id, row in
      let close = id == own || id == watched, d = simd_distance(row.centimetres(PlayerWord.x), eye)
      let known = view.players.with(id) { old in old.map { Rows.players.isExpected(row, from: $0, tick: world.tick) } }
      if known == true, row[PlayerWord.mode] == Int32(MoveMode.eliminated.rawValue), !close { return }
      if known != nil, !close, (count &+ id) % Relevance.playerInterval(d) != 0 { return }
      order.append(Candidate(order: close ? -1 : d, id: id, kind: 0, removed: false))
    }
    order.sort { $0.order < $1.order }
    for c in order {
      let mark = w.mark
      w.flag(true)
      w.compact(c.id)
      let detailed = c.order < 0
      world.players.with(orZeros: c.id) { row in
        view.players.with(orZeros: c.id) { old in
          let same = Rows.players.isExpected(row, from: old, tick: world.tick)
          w.flag(!same)
          if !same { Rows.players.encode(row, from: old, tick: world.tick, to: &w) }
        }
      }
      if detailed {
        world.details.with(orZeros: c.id) { row in
          view.details.with(orZeros: c.id) { old in
            let same = Rows.details.isExpected(row, from: old, tick: world.tick)
            w.flag(!same)
            if !same { Rows.details.encode(row, from: old, tick: world.tick, to: &w) }
          }
        }
      } else { w.flag(false) }
      if w.bitCount > limit { w.rewind(to: mark); break }
      world.players.with(orZeros: c.id) { view.players.set(c.id, $0) }
      if detailed { world.details.with(orZeros: c.id) { view.details.set(c.id, $0) } }
    }
    w.flag(false)

    // Glass. People walk through where it was, so it comes before things that lie around.
    var known = min(view.panes.count, world.panes.count)
    while known < world.panes.count, w.bitCount + 1 + Rows.paneBits <= limit {
      w.flag(true)
      w.bits(world.panes[known], Rows.paneBits)
      known += 1
    }
    w.flag(false)
    w.flag(known == world.panes.count)
    view.panes = known == world.panes.count ? world.panes : Array(world.panes.prefix(known))

    // Everything else.
    order.removeAll(keepingCapacity: true)
    for kind in ReplicatedWorld.Kind.allCases {
      let schema = world[kind].schema
      EntityTable.differences(from: view[kind], to: world[kind]) { id, row in
        guard let row else { order.append(Candidate(order: 0, id: id, kind: UInt8(kind.rawValue), removed: true)); return }
        var d: Float = 0, restless = false
        if let p = schema.position { d = simd_distance(SIMD3(Float(row[p]), Float(row[p + 1]), Float(row[p + 2])) / Quantized.perMetre, eye) }
        switch kind {
        case .items:
          // What lies in a moving lift changes its height without having a speed.
          restless = row[ItemWord.vx] | row[ItemWord.vy] | row[ItemWord.vz] != 0
            || view[kind].with(id) { old in old.map { $0[ItemWord.x] == row[ItemWord.x] && $0[ItemWord.z] == row[ItemWord.z] && $0[ItemWord.y] != row[ItemWord.y] } ?? false }
        case .containers: restless = row[ContainerWord.fallSpeed] != 0
        case .projectiles:
          if view[kind].with(id, { $0.map { schema.isExpected(row, from: $0, tick: world.tick) } ?? false }) { return }
          restless = true
        case .doors:
          if Int(id) < doorPositions.count { d = simd_distance(doorPositions[Int(id)], eye) }
          restless = row[DoorWord.angle] != row[DoorWord.target]
        case .elevators: break
        }
        if restless, (count &+ id) % Relevance.thingInterval(d) != 0, view[kind].contains(id) { return }
        // Things in motion matter more than things that lie around.
        order.append(Candidate(order: restless ? d * 0.25 : d + 5, id: id, kind: UInt8(kind.rawValue), removed: false))
      }
    }
    order.sort { $0.order < $1.order }
    for c in order {
      let mark = w.mark, kind = ReplicatedWorld.Kind(rawValue: Int(c.kind))!
      w.flag(true)
      w.bits(UInt32(c.kind), 3)
      w.flag(c.removed)
      w.compact(c.id)
      if !c.removed {
        world[kind].with(orZeros: c.id) { row in
          view[kind].with(orZeros: c.id) { Rows.schema(kind).encode(row, from: $0, tick: world.tick, to: &w) }
        }
      }
      if w.bitCount > limit { w.rewind(to: mark); break }
      if c.removed { view[kind].remove(c.id) } else { world[kind].with(orZeros: c.id) { view[kind].set(c.id, $0) } }
    }
    w.flag(false)
    for kind in ReplicatedWorld.Kind.allCases { view[kind].share(with: world[kind]) }
    return view
  }

  static func header(_ r: inout BitReader) throws(DecodeError) -> SnapshotHeader {
    let match = try r.byte(), tick = try r.u32(), back = try r.byte()
    return SnapshotHeader(match: match, tick: tick, base: back == 0 || back == fromLayout ? nil : tick &- UInt32(back), isFromLayout: back == fromLayout, inputMargin: Int8(bitPattern: try r.byte()))
  }

  /// Applies what follows the header. `updated` lists the players that were mentioned, whether they changed or not:
  /// those have a sample at this tick, the others are only guessed.
  static func decode(_ r: inout BitReader, header h: SnapshotHeader, base: ReplicatedWorld?) throws(DecodeError) -> (world: ReplicatedWorld, updated: [PlayerID]) {
    var world = base ?? ReplicatedWorld(), updated: [PlayerID] = []
    world.tick = h.tick
    var row = [Int32](repeating: 0, count: 256)
    try row.withUnsafeMutableBufferPointer { b throws(DecodeError) in
      let out = b.baseAddress!
      try world.globals.withUnsafeMutableBufferPointer { g throws(DecodeError) in
        try Rows.globals.decode(&r, from: g.baseAddress!, tick: h.tick, into: g.baseAddress!)
      }
      while try r.flag() {
        let id = try r.compact()
        guard id < UInt32(PlayerID.none.rawValue) else { throw .invalid }
        let isNew = !world.players.contains(id)
        if isNew, world.players.count >= Rows.players.maxRows { throw .invalid }
        // An unchanged row still moves on at its last velocity.
        let changed = try r.flag()
        try world.players.with(orZeros: id) { old throws(DecodeError) in try decode(&r, Rows.players, changed, from: old, tick: h.tick, into: out) }
        world.players.set(id, out)
        if try r.flag() {
          if !world.details.contains(id), world.details.count >= Rows.details.maxRows { throw .invalid }
          try world.details.with(orZeros: id) { old throws(DecodeError) in try decode(&r, Rows.details, true, from: old, tick: h.tick, into: out) }
          world.details.set(id, out)
        }
        updated.append(PlayerID(rawValue: UInt16(id)))
      }
      while try r.flag() {
        guard world.panes.count < Rows.maxPanes else { throw .invalid }
        world.panes.append(try r.bits(Rows.paneBits))
      }
      world.hasAllPanes = try r.flag()
      while try r.flag() {
        guard let kind = ReplicatedWorld.Kind(rawValue: Int(try r.bits(3))) else { throw .invalid }
        let removed = try r.flag(), id = try r.compact(), schema = Rows.schema(kind)
        if removed { world[kind].remove(id); continue }
        // Sparse ids would make every row occupy a page of its own.
        if !world[kind].contains(id), world[kind].count >= schema.maxRows || world[kind].pages.count >= 1024 { throw .invalid }
        try world[kind].with(orZeros: id) { old throws(DecodeError) in try schema.decode(&r, from: old, tick: h.tick, into: out) }
        if schema !== Rows.projectiles { out[0] = 0 }
        world[kind].set(id, out)
      }
    }
    return (world, updated)
  }

  private static func decode(_ r: inout BitReader, _ schema: Schema, _ changed: Bool, from old: UnsafePointer<Int32>, tick: UInt32, into out: UnsafeMutablePointer<Int32>) throws(DecodeError) {
    if changed { try schema.decode(&r, from: old, tick: tick, into: out) } else { try schema.advance(old, to: tick, into: out) }
  }
}

extension Rows {
  static func schema(_ kind: ReplicatedWorld.Kind) -> Schema {
    switch kind {
    case .items: items
    case .containers: containers
    case .projectiles: projectiles
    case .doors: doors
    case .elevators: elevators
    }
  }
}
