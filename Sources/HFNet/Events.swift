import Foundation
import HFCore
import HFSim
import HFWorld
import simd

// Game events on the wire, and who gets to hear of them.

extension BitWriter {
  private mutating func id(_ p: PlayerID) { compact(UInt32(p.rawValue)) }
  private mutating func item(_ k: ItemKind) { bits(UInt32(k.rawValue), 6) }
  private mutating func stack(_ s: ItemStack) {
    bits(UInt32(Rows.stack(s.kind, s.rarity)), 9)
    bits(UInt32(min(max(s.count, 0), 16383)), 14)
    bits(UInt32(min(max(s.loaded, 0), 4095)), 12)
  }
  private mutating func small(_ v: Int) { byte(UInt8(clamping: v)) }
  private mutating func kind(_ k: UInt32) { bits(k, 6) }

  mutating func event(_ e: GameEvent) {
    switch e {
    case .shot(let p, let k, let origin, let d): kind(1); id(p); item(k); position(origin); direction(d)
    case .tracer(let p, let k, let from, let end): kind(2); id(p); item(k); position(from); position(end)
    case .impact(let at, let normal, let surface, let k): kind(3); position(at); direction(normal); bits(UInt32(surface.rawValue), 5); item(k)
    case .damage(let target, let source, let amount, let armor, let head, let at):
      kind(4); id(target); id(source); scaled(amount, 10, 12); flag(armor); flag(head); position(at)
    case .eliminated(let p, let by, let k, let place): kind(5); id(p); id(by); item(k); small(place)
    case .explosion(let at, let k, let radius): kind(6); position(at); item(k); scaled(radius, 10, 10)
    case .pickup(let p, let s): kind(7); id(p); stack(s)
    case .containerOpened(let i, let at): kind(8); compact(i); position(at)
    case .door(let i, let at, let opening): kind(9); compact(i); position(at); flag(opening)
    case .jumped(let p): kind(10); id(p)
    case .landed(let p, let speed, let surface): kind(11); id(p); scaled(speed, 10, 10); bits(UInt32(surface.rawValue), 5)
    case .footstep(let p, let at, let surface, let loud): kind(12); id(p); position(at); bits(UInt32(surface.rawValue), 5); flag(loud)
    case .reload(let p, let k): kind(13); id(p); item(k)
    case .dryFire(let p): kind(14); id(p)
    case .melee(let p, let hit): kind(15); id(p); flag(hit)
    case .used(let p, let k): kind(16); id(p); item(k)
    case .armorBroken(let p): kind(17); id(p)
    case .gliderOpened(let p): kind(18); id(p)
    case .noise(let at, let k): kind(19); position(at); item(k)
    case .stormWarning(let stage, let seconds): kind(20); small(stage); scaled(seconds, 10, 14)
    case .stormClosing(let stage): kind(21); small(stage)
    case .phaseChanged(let p): kind(22); bits(UInt32(p.rawValue), 3)
    case .victory(let p): kind(23); id(p)
    case .thrown(let p, let k, let at): kind(24); id(p); item(k); position(at)
    case .equipped(let p, let k): kind(25); id(p); item(k)
    case .dropped(let p, let s, let at): kind(26); id(p); stack(s); position(at)
    case .useStarted(let p, let k): kind(27); id(p); item(k)
    case .useCancelled(let p, let k): kind(28); id(p); item(k)
    case .reloadStep(let p, let k): kind(29); id(p); item(k)
    case .leftAirship(let p): kind(30); id(p)
    case .gliderClosed(let p): kind(31); id(p)
    case .mantled(let p): kind(32); id(p)
    case .emote(let p, let e): kind(33); id(p); byte(e)
    case .supplyIncoming(let i, let at): kind(34); compact(i); position(at)
    case .supplyLanded(let i, let at): kind(35); compact(i); position(at)
    case .elevator(let i, let e, let at): kind(36); compact(i); bits(UInt32(e.rawValue), 3); position(at)
    case .trainHorn(let line, let at, let p, let seconds): kind(37); small(line); position(at); id(p); scaled(seconds, 10, 10)
    case .glassBroken(let pane, let at, let normal, let size):
      kind(38); flag(pane != CollisionWorld.noPane)
      if pane != CollisionWorld.noPane { bits(min(pane, 1 << UInt32(Rows.paneBits) - 1), Rows.paneBits) }
      position(at); direction(normal); scaled(size, 20, 10)
    // A new case compiles with a warning here and is not sent until it is added on both sides.
    @unknown default: kind(0)
    }
  }
}

extension BitReader {
  private mutating func id() throws(DecodeError) -> PlayerID {
    guard let v = UInt16(exactly: try compact()) else { throw .invalid }
    return PlayerID(rawValue: v)
  }
  private mutating func item() throws(DecodeError) -> ItemKind { try value(ItemKind.self, 6) }
  private mutating func stack() throws(DecodeError) -> ItemStack {
    let kind = try item(), rarity = try value(Rarity.self, 3)
    return ItemStack(kind, rarity: rarity, count: Int(try bits(14)), loaded: Int(try bits(12)))
  }
  private mutating func surface() throws(DecodeError) -> SurfaceTag { try value(SurfaceTag.self, 5) }

  mutating func event() throws(DecodeError) -> GameEvent {
    switch try bits(6) {
    case 1: return .shot(player: try id(), kind: try item(), origin: try position(), direction: try direction())
    case 2: return .tracer(player: try id(), kind: try item(), from: try position(), end: try position())
    case 3: return .impact(position: try position(), normal: try direction(), surface: try surface(), kind: try item())
    case 4: return .damage(target: try id(), source: try id(), amount: try scaled(10, 12), armorHit: try flag(), headshot: try flag(), position: try position())
    case 5: return .eliminated(player: try id(), by: try id(), kind: try item(), placement: Int(try byte()))
    case 6: return .explosion(position: try position(), kind: try item(), radius: try scaled(10, 10))
    case 7: return .pickup(player: try id(), stack: try stack())
    case 8: return .containerOpened(id: try compact(), position: try position())
    case 9: return .door(id: try compact(), position: try position(), opening: try flag())
    case 10: return .jumped(player: try id())
    case 11: return .landed(player: try id(), speed: try scaled(10, 10), surface: try surface())
    case 12: return .footstep(player: try id(), position: try position(), surface: try surface(), loud: try flag())
    case 13: return .reload(player: try id(), kind: try item())
    case 14: return .dryFire(player: try id())
    case 15: return .melee(player: try id(), hit: try flag())
    case 16: return .used(player: try id(), kind: try item())
    case 17: return .armorBroken(player: try id())
    case 18: return .gliderOpened(player: try id())
    case 19: return .noise(position: try position(), kind: try item())
    case 20: return .stormWarning(stage: Int(try byte()), seconds: try scaled(10, 14))
    case 21: return .stormClosing(stage: Int(try byte()))
    case 22: return .phaseChanged(try value(MatchPhase.self, 3))
    case 23: return .victory(player: try id())
    case 24: return .thrown(player: try id(), kind: try item(), position: try position())
    case 25: return .equipped(player: try id(), kind: try item())
    case 26: return .dropped(player: try id(), stack: try stack(), position: try position())
    case 27: return .useStarted(player: try id(), kind: try item())
    case 28: return .useCancelled(player: try id(), kind: try item())
    case 29: return .reloadStep(player: try id(), kind: try item())
    case 30: return .leftAirship(player: try id())
    case 31: return .gliderClosed(player: try id())
    case 32: return .mantled(player: try id())
    case 33: return .emote(player: try id(), emote: try byte())
    case 34: return .supplyIncoming(id: try compact(), position: try position())
    case 35: return .supplyLanded(id: try compact(), position: try position())
    case 36: return .elevator(id: try compact(), event: try value(ElevatorEvent.self, 3), position: try position())
    case 37: return .trainHorn(line: Int(try byte()), position: try position(), player: try id(), seconds: try scaled(10, 10))
    case 38: return .glassBroken(pane: try flag() ? try bits(Rows.paneBits) : CollisionWorld.noPane, position: try position(), normal: try direction(), size: try scaled(20, 10))
    default: throw .invalid
    }
  }
}

/// Whom an event concerns.
struct Audience {
  /// Hears of it at any distance: a player involved in it.
  var players: [PlayerID] = []
  /// Everybody within `radius` of here, or everybody at all if there is no place.
  var place: SIMD3<Float>?
  var radius: Float = 0
  /// Where a tracer ends matters as much as where it starts.
  var secondPlace: SIMD3<Float>?

  /// How far away it is for a listener, or nil if it is out of reach. 0 is never dropped to save bandwidth.
  func distance(to eye: SIMD3<Float>, listeners: [PlayerID]) -> Float? {
    guard let place else { return 0 }
    if players.contains(where: listeners.contains) { return 0 }
    var d = simd_distance(place, eye)
    if let secondPlace { d = min(d, simd_distance(secondPlace, eye)) }
    return d <= radius ? max(d, 0.01) : nil
  }

  init(_ e: GameEvent, _ find: (PlayerID) -> SIMD3<Float>?) {
    func near(_ p: PlayerID, _ metres: Float) { players = [p]; place = find(p) ?? SIMD3(repeating: 1e6); radius = metres }
    switch e {
    case .shot(let p, _, let at, _): players = [p]; place = at; radius = 300
    case .tracer(let p, _, let from, let end): players = [p]; place = from; secondPlace = end; radius = 200
    case .impact(let at, _, _, _): place = at; radius = 90
    case .damage(let target, let source, _, _, _, let at): players = [target, source]; place = at; radius = 120
    case .explosion(let at, _, _): place = at; radius = 350
    case .containerOpened(_, let at), .door(_, let at, _), .elevator(_, _, let at): place = at; radius = 60
    case .trainHorn(_, let at, let p, _): players = [p]; place = at; radius = 350
    case .glassBroken(_, let at, _, _): place = at; radius = 150
    case .footstep(let p, let at, _, let loud): players = [p]; place = at; radius = loud ? 60 : 35
    case .noise(let at, _): place = at; radius = 120
    case .thrown(let p, _, let at), .dropped(let p, _, let at): players = [p]; place = at; radius = 80
    case .jumped(let p), .mantled(let p), .dryFire(let p), .equipped(let p, _), .useCancelled(let p, _), .reloadStep(let p, _): near(p, 40)
    case .landed(let p, _, _), .pickup(let p, _), .reload(let p, _), .melee(let p, _), .used(let p, _), .useStarted(let p, _), .emote(let p, _): near(p, 60)
    case .armorBroken(let p): near(p, 120)
    case .gliderOpened(let p), .gliderClosed(let p), .leftAirship(let p): near(p, 250)
    case .eliminated, .stormWarning, .stormClosing, .phaseChanged, .victory, .supplyIncoming, .supplyLanded: break
    @unknown default: break
    }
  }
}

extension GameEvent {
  var isShards: Bool { if case .glassBroken = self { true } else { false } }

  /// What a player's own Mac shows at once, without waiting for the host. The number tells the kinds apart.
  var ownAction: (actor: PlayerID, kind: Int)? {
    switch self {
    case .shot(let p, _, _, _): (p, 1)
    case .tracer(let p, _, _, _): (p, 2)
    case .jumped(let p): (p, 3)
    case .landed(let p, _, _): (p, 4)
    case .footstep(let p, _, _, _): (p, 5)
    case .reload(let p, _): (p, 6)
    case .dryFire(let p): (p, 7)
    case .melee(let p, _): (p, 8)
    case .used(let p, _): (p, 9)
    case .gliderOpened(let p): (p, 10)
    case .thrown(let p, _, _): (p, 11)
    case .equipped(let p, _): (p, 12)
    case .useStarted(let p, _): (p, 13)
    case .useCancelled(let p, _): (p, 14)
    case .reloadStep(let p, _): (p, 15)
    case .leftAirship(let p): (p, 16)
    case .gliderClosed(let p): (p, 17)
    case .mantled(let p): (p, 18)
    case .emote(let p, _): (p, 19)
    default: nil
    }
  }
}
