import Foundation
import HFCore
import HFSim
import simd

/// Reliable messages from the host.
enum HostMessage {
  case lobby(SessionLobby)
  case start(MatchStart)
  case events([TimedEvent])
  case backToLobby

  func encoded() -> [UInt8] {
    var w = BitWriter()
    switch self {
    case .lobby(let l):
      w.byte(1)
      w.byte(UInt8(clamping: l.settings.totalPlayers))
      w.scaled(l.settings.botSkill, 255, 8)
      w.scaled(l.settings.stormPace, 32, 8)
      w.text(l.settings.season, maxBytes: 32)
      w.text(l.settings.dayTime, maxBytes: 32)
      w.byte(UInt8(clamping: l.members.count))
      for m in l.members {
        w.byte(UInt8(clamping: m.id.rawValue))
        w.flag(m.isHost)
        w.flag(m.connected)
        w.text(m.name, maxBytes: PlayerName.maxBytes)
        w.text(m.skin, maxBytes: 32)
      }
    case .start(let s):
      w.byte(2)
      w.byte(s.match)
      w.u64(s.seed)
      w.u16(s.localID.rawValue)
      w.u16(UInt16(clamping: s.doors))
      w.byte(UInt8(clamping: s.roster.count))
      for p in s.roster {
        w.u16(p.id.rawValue)
        w.flag(p.isBot)
        w.text(p.name, maxBytes: PlayerName.maxBytes)
        w.text(p.skin, maxBytes: 32)
      }
      w.bits(UInt32(min(s.botSkins.count, 63)), 6)
      for n in s.botSkins.prefix(63) { w.text(n, maxBytes: 32) }
      w.u64(s.layout)
    case .events(let list):
      w.byte(3)
      w.u32(list.last?.tick ?? 0)
      for e in list {
        w.flag(true)
        w.bits(min(15, (list.last?.tick ?? 0) &- e.tick), 4)
        w.event(e.event)
      }
      w.flag(false)
    case .backToLobby: w.byte(4)
    }
    return w.finish()
  }

  init(_ bytes: [UInt8]) throws(DecodeError) {
    var r = BitReader(bytes)
    switch try r.byte() {
    case 1:
      var l = SessionLobby()
      l.settings.totalPlayers = Int(try r.byte())
      l.settings.botSkill = try r.scaled(255, 8)
      l.settings.stormPace = try r.scaled(32, 8)
      l.settings.season = PlayerName.identifier(try r.text(maxBytes: 32), fallback: l.settings.season)
      l.settings.dayTime = PlayerName.identifier(try r.text(maxBytes: 32), fallback: l.settings.dayTime)
      let n = Int(try r.byte())
      guard n <= NetProtocol.maxPeople else { throw .invalid }
      for _ in 0..<n {
        let id = PlayerID(rawValue: UInt16(try r.byte())), isHost = try r.flag(), connected = try r.flag()
        let p = PlayerProfile(name: try r.text(maxBytes: PlayerName.maxBytes), skin: try r.text(maxBytes: 32)).cleaned
        l.members.append(.init(id: id, name: p.name, skin: p.skin, isHost: isHost, isLocal: false, connected: connected))
      }
      l.hostName = l.members.first { $0.isHost }?.name ?? ""
      self = .lobby(l)
    case 2:
      let match = try r.byte(), seed = try r.u64(), localID = try r.player(), doors = Int(try r.u16()), n = Int(try r.byte())
      var s = MatchStart(match: match, seed: seed, localID: localID, doors: doors, roster: [])
      guard n <= Rows.players.maxRows else { throw .invalid }
      for _ in 0..<n {
        let id = try r.player(), isBot = try r.flag()
        let p = PlayerProfile(name: try r.text(maxBytes: PlayerName.maxBytes), skin: try r.text(maxBytes: 32)).cleaned
        guard id != .none, !s.roster.contains(where: { $0.id == id }) else { throw .invalid }
        s.roster.append(.init(id: id, name: p.name, skin: p.skin, isBot: isBot))
      }
      for _ in 0..<(try r.bits(6)) { s.botSkins.append(PlayerProfile(name: "", skin: try r.text(maxBytes: 32)).cleaned.skin) }
      s.layout = try r.u64()
      self = .start(s)
    case 3:
      var list: [TimedEvent] = []
      let last = try r.u32()
      while try r.flag() {
        guard list.count < 1024 else { throw .invalid }
        let back = try r.bits(4)
        list.append(TimedEvent(tick: last &- back, event: try r.event()))
      }
      self = .events(list)
    case 4: self = .backToLobby
    default: throw .invalid
    }
  }
}

/// Reliable messages from a client.
enum ClientMessage {
  case profile(PlayerProfile)

  func encoded() -> [UInt8] {
    var w = BitWriter()
    switch self {
    case .profile(let p):
      w.byte(1)
      w.text(p.name, maxBytes: PlayerName.maxBytes)
      w.text(p.skin, maxBytes: 32)
    }
    return w.finish()
  }

  init(_ bytes: [UInt8]) throws(DecodeError) {
    var r = BitReader(bytes)
    guard try r.byte() == 1 else { throw .invalid }
    self = .profile(PlayerProfile(name: try r.text(maxBytes: PlayerName.maxBytes), skin: try r.text(maxBytes: 32)).cleaned)
  }
}

struct MatchStart {
  struct Entry { var id: PlayerID, name: String, skin: String, isBot: Bool }
  /// Counts matches of this session.
  var match: UInt8
  var seed: UInt64
  /// None for a spectator.
  var localID: PlayerID
  var doors: Int
  var roster: [Entry]
  /// What the simulation needs to lay out the same loot again, and the checksum that tells whether it has. 0 if it cannot.
  var botSkins: [String] = []
  var layout: UInt64 = 0
}

struct TimedEvent { var tick: UInt32; var event: GameEvent }

// MARK: Input

/// What a client sends on every tick: its latest inputs, repeated until they must have arrived, and what it has received.
struct InputFrame {
  static let maxInputs = 12

  var match: UInt8 = 0
  /// Newest snapshot that was understood, 0 for none.
  var snapshot: UInt32 = 0
  var watching = PlayerID.none
  /// Has worked out what lies around at the beginning, so that only the differences have to be sent.
  var hasLayout = false
  /// Newest first, consecutive ticks.
  var inputs: [PlayerInput] = []

  func encoded() -> [UInt8] {
    var w = BitWriter(capacity: 128)
    w.byte(match)
    w.u32(snapshot)
    w.u16(watching.rawValue)
    w.flag(hasLayout)
    w.bits(UInt32(inputs.count), 4)
    guard let first = inputs.first else { return w.finish() }
    w.u32(first.tick)
    var last = PackedInput()
    for i in inputs {
      let p = PackedInput(i)
      w.flag(p != last)
      guard p != last else { continue }
      w.flag(p.move != last.move)
      if p.move != last.move { w.signed(p.move.x, 8); w.signed(p.move.y, 8) }
      for (a, b) in [(p.yaw, last.yaw), (p.pitch, last.pitch)] {
        let d = Int32(Int16(truncatingIfNeeded: a &- b)), near = d >= -256 && d < 256
        w.flag(near)
        if near { w.signed(d, 9) } else { w.bits(UInt32(a), 16) }
      }
      w.flag(p.buttons != last.buttons || p.slot != last.slot)
      if p.buttons != last.buttons || p.slot != last.slot { w.bits(p.buttons, PackedInput.buttonBits); w.bits(p.slot, PackedInput.slotBits) }
      w.flag(p.viewDelay != last.viewDelay)
      if p.viewDelay != last.viewDelay { w.bits(p.viewDelay, 8) }
      last = p
    }
    return w.finish()
  }

  init() {}

  init(_ bytes: [UInt8]) throws(DecodeError) {
    var r = BitReader(bytes)
    match = try r.byte()
    snapshot = try r.u32()
    watching = try r.player()
    hasLayout = try r.flag()
    let n = Int(try r.bits(4))
    guard n <= InputFrame.maxInputs else { throw .invalid }
    guard n > 0 else { return }
    let tick = try r.u32()
    var last = PackedInput()
    for i in 0..<n {
      if try r.flag() {
        if try r.flag() { last.move = SIMD2(try r.signed(8), try r.signed(8)) }
        last.yaw = try angle(&r, last.yaw)
        last.pitch = try angle(&r, last.pitch)
        if try r.flag() { last.buttons = try r.bits(PackedInput.buttonBits); last.slot = try r.bits(PackedInput.slotBits) }
        if try r.flag() { last.viewDelay = try r.bits(8) }
      }
      inputs.append(last.input(tick: tick &- UInt32(i)))
    }

    func angle(_ r: inout BitReader, _ old: Int32) throws(DecodeError) -> Int32 {
      if try r.flag() { return (old &+ (try r.signed(9))) & 0xFFFF }
      return Int32(try r.bits(16))
    }
  }
}

/// An input with the precision that it has on the wire. Every combination of bits is a legal input.
struct PackedInput: Equatable {
  static let buttonBits = 12, slotBits = 5
  /// Longest time in ticks for which the host rewinds others for a shot.
  static let maxViewDelay: Float = 30

  var move = SIMD2<Int32>(0, 0)
  var yaw: Int32 = 0
  var pitch: Int32 = 0
  var buttons: UInt32 = 0
  var slot: UInt32 = 0
  var viewDelay: UInt32 = 0

  init() {}

  init(_ i: PlayerInput) {
    let length = simd_length(i.move), m = length > 1 ? i.move / length : i.move
    move = SIMD2(quantized(m.x, 127, -127...127), quantized(m.y, 127, -127...127))
    // Rounding must not make it longer than 1, because the host would shorten it and predict something else than we do.
    while move.x * move.x + move.y * move.y > 127 * 127 { if abs(move.x) > abs(move.y) { move.x -= move.x.signum() } else { move.y -= move.y.signum() } }
    yaw = Quantized.angle(i.yaw)
    pitch = Quantized.angle(min(max(i.pitch.isFinite ? i.pitch : 0, -.pi / 2), .pi / 2))
    buttons = i.buttons.rawValue & (1 << UInt32(PackedInput.buttonBits) - 1)
    // Also the number of a floor, see Buttons.floor.
    slot = UInt32(min(i.slot, 1 << UInt8(PackedInput.slotBits) - 1))
    viewDelay = UInt32(quantized(i.viewDelay, 8, 0...PackedInput.maxViewDelay * 8))
  }

  func input(tick: UInt32) -> PlayerInput {
    var i = PlayerInput()
    i.tick = tick
    let m = SIMD2(Float(move.x), Float(move.y)) / 127, length = simd_length(m)
    i.move = length > 1.0001 ? m / length : m
    i.yaw = Quantized.angle(yaw)
    i.pitch = min(max(Quantized.angle(pitch), -.pi / 2), .pi / 2)
    i.buttons = Buttons(rawValue: buttons)
    i.slot = UInt8(slot)
    i.viewDelay = min(Float(viewDelay) / 8, PackedInput.maxViewDelay)
    return i
  }
}
