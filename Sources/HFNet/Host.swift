import CryptoKit
import Foundation
import HFCore
import HFSim
import simd

/// The match that a host runs. In the game this is `Simulation`; tests use something smaller.
public protocol AuthoritativeMatch: AnyObject {
  var state: MatchState { get }
  func addPlayer(name: String, skin: String, isBot: Bool) -> PlayerID
  func start()
  func step(inputs: [PlayerID: PlayerInput]) -> [GameEvent]
  /// A player who has dropped out stands still until the connection returns or the player is removed.
  func setConnected(_ id: PlayerID, _ connected: Bool)
  func removePlayer(_ id: PlayerID)
  /// The characters that bots were chosen from. Empty if clients cannot lay out the same loot.
  var botSkins: [String] { get }
}

/// Why a peer says goodbye.
enum Goodbye: UInt8 { case left = 1, hostLeft, removed, tooSlow }

/// Why a host turns somebody away.
enum Refusal: UInt8 { case version = 1, campus, full }

/// Runs the match, takes inputs from clients and tells each of them what it needs to know.
final class HostSession: SessionRole {
  enum Limits {
    /// Silence in seconds after which somebody counts as gone, and how long the place is kept, in the lobby and in a match.
    static let silence = 3.0, lobbyGrace = 12.0, matchGrace = 60.0
    /// Bytes per second to one client.
    static let bandwidth = 60_000.0
    /// Packets per second from one address that are worth checking, valid or not. A client sends 60.
    static let packets = 600.0
    /// Reliable bytes per packet while there are snapshots to send as well.
    static let reliableShare = 640
    /// Events that are only seen or heard, per client and packet. The nearest ones win.
    static let cosmeticEvents = 30
    static let unconfirmed = 64
  }

  /// Somebody who has not joined yet.
  private final class Visitor {
    let link: any Link
    let since: Double
    var budget = TokenBucket(rate: 10, burst: 20)
    init(_ l: any Link, _ now: Double) { link = l; since = now }
  }

  private final class Peer {
    let slot: UInt8
    var profile: PlayerProfile
    var link: any Link
    var keys: Channel.Keys
    var channel: Channel
    /// Answer to the join request, in case it has to be repeated.
    var salt: UInt64
    var accept: [UInt8]
    var connected = true

    /// In the running match, none for a spectator.
    var player = PlayerID.none
    var watching = PlayerID.none
    var inputs = InputBuffer()
    /// The state that the client has confirmed, and those that it may confirm next.
    var base: ReplicatedWorld?
    var hasLayout = false
    var unconfirmed: [ReplicatedWorld] = []
    var snapshots: UInt32 = 0
    var events: [TimedEvent] = []

    var incoming = TokenBucket(rate: Limits.packets, burst: Limits.packets)
    /// Every change of a name is passed on to everybody.
    var changes = TokenBucket(rate: 1, burst: 5)
    var outgoing = TokenBucket(rate: Limits.bandwidth, burst: 6000)
    var meter = Meter()
    var nextHeartbeat = 0.0

    init(slot: UInt8, profile: PlayerProfile, link: any Link, keys: Channel.Keys, salt: UInt64, accept: [UInt8], now: Double) {
      self.slot = slot; self.profile = profile; self.link = link; self.keys = keys; self.salt = salt; self.accept = accept
      channel = Channel(keys: keys, limits: .init(messageBytes: 4096), now: now)
    }

    func forgetMatch() {
      inputs.reset()
      base = nil
      hasLayout = false
      unconfirmed = []
      events = []
      watching = .none
    }
  }

  private let listener: (any LinkListener)?
  private let makeMatch: (MatchConfig) -> any AuthoritativeMatch
  private let content: UInt64
  private let doorPositions: [SIMD3<Float>]
  private let session = String(UInt64.random(in: 0...UInt64.max), radix: 36)
  private let secret = SymmetricKey(size: .bits256)

  private var host: PlayerProfile
  private var settings: MatchSettings
  private var visitors: [Visitor] = []
  private var peers: [Peer] = []
  private(set) var match: (any AuthoritativeMatch)?
  private var matchNumber: UInt8 = 0
  private var world = ReplicatedWorld(), shadows = Shadows()
  /// What lay around at the beginning.
  private var layout = ReplicatedWorld()
  private var ticks: UInt32 = 0
  private var notices: [SessionNotice] = []
  private var advertised: Advertisement?
  private var nextAdvertisement = 0.0
  private var reported: SessionProblem?
  private let idle = MatchState()

  private(set) var stage = SessionStage.lobby
  private(set) var lobby = SessionLobby()
  private(set) var localID = PlayerID.none
  var watching: PlayerID?
  var isInterrupted: Bool { false }
  /// Not a copy, so that the simulation can go on changing its arrays in place.
  var state: MatchState { match?.state ?? idle }
  var port: UInt16? { listener?.port }

  init(listener: (any LinkListener)?, profile: PlayerProfile, settings: MatchSettings, content: UInt64, doorPositions: [SIMD3<Float>], makeMatch: @escaping (MatchConfig) -> any AuthoritativeMatch) {
    self.listener = listener
    host = profile.cleaned
    self.settings = settings
    self.content = content
    self.doorPositions = doorPositions
    self.makeMatch = makeMatch
    lobbyChanged(notify: false)
  }

  // MARK: Lobby

  private func lobbyChanged(notify: Bool = true) {
    var l = SessionLobby()
    l.hostName = host.name
    l.settings = settings
    l.members = [.init(id: PlayerID(rawValue: 0), name: host.name, skin: host.skin, isHost: true, isLocal: true, connected: true)]
      + peers.map { .init(id: PlayerID(rawValue: UInt16($0.slot)), name: $0.profile.name, skin: $0.profile.skin, isHost: false, isLocal: false, connected: $0.connected) }
    guard l != lobby else { return }
    lobby = l
    if notify { notices.append(.lobbyChanged) }
    let m = HostMessage.lobby(l).encoded()
    for p in peers where p.connected { p.channel.enqueue(m) }
  }

  func setProfile(_ p: PlayerProfile) {
    host = p.cleaned
    host.name = PlayerName.unique(host.name, among: peers.map(\.profile.name))
    lobbyChanged()
  }

  func setSettings(_ s: MatchSettings) { settings = s; lobbyChanged() }

  func startMatch(seed: UInt64) {
    guard stage != .ended else { return }
    for p in peers where !p.connected { remove(p, notice: .left(p.profile.name)) }
    var c = MatchConfig()
    c.seed = seed
    c.totalPlayers = min(max(settings.totalPlayers, peers.count + 1), Rows.players.maxRows)
    c.botSkill = settings.botSkill
    c.stormPace = settings.stormPace
    let m = makeMatch(c)
    localID = m.addPlayer(name: host.name, skin: host.skin, isBot: false)
    for p in peers { p.player = m.addPlayer(name: p.profile.name, skin: p.profile.skin, isBot: false) }
    m.start()
    match = m
    matchNumber &+= 1
    world = ReplicatedWorld()
    shadows = Shadows()
    layout = ReplicatedWorld(layout: m.state)
    stage = .match
    for p in peers { p.forgetMatch(); introduce(p) }
    notices.append(.matchStarted)
  }

  /// Tells a client which match is running.
  private func introduce(_ p: Peer) {
    guard let match else { return }
    let s = match.state
    p.channel.enqueue(HostMessage.start(MatchStart(match: matchNumber, seed: s.seed, localID: p.player, doors: s.doors.count,
                                                   roster: s.players.map { .init(id: $0.id, name: $0.name, skin: $0.skin, isBot: $0.isBot) },
                                                   botSkins: match.botSkins, layout: match.botSkins.isEmpty ? 0 : layout.checksum)).encoded())
  }

  func returnToLobby() {
    guard match != nil else { return }
    match = nil
    localID = .none
    stage = .lobby
    for p in peers where !p.connected { remove(p, notice: .left(p.profile.name)) }
    for p in peers { p.player = .none; p.forgetMatch(); p.channel.enqueue(HostMessage.backToLobby.encoded()) }
    notices.append(.backInLobby)
  }

  func remove(member id: PlayerID) {
    guard let p = peers.first(where: { UInt16($0.slot) == id.rawValue }) else { return }
    dismiss(p, .removed)
  }

  /// Says goodbye to a peer and forgets it.
  private func dismiss(_ p: Peer, _ why: Goodbye) {
    for _ in 0..<3 { p.link.send(p.channel.packet(now: NetClock.now(), goodbye: why.rawValue)) }
    remove(p, notice: .left(p.profile.name))
  }

  private func remove(_ p: Peer, notice: SessionNotice) {
    p.link.close()
    peers.removeAll { $0 === p }
    if p.player != .none { match?.removePlayer(p.player) }
    notices.append(notice)
    lobbyChanged()
  }

  func leave() {
    guard stage != .ended else { return }
    for p in peers { for _ in 0..<3 { p.link.send(p.channel.packet(now: NetClock.now(), goodbye: Goodbye.hostLeft.rawValue)) } }
    for p in peers { p.link.flush(); p.link.close() }
    for v in visitors { v.link.close() }
    listener?.close()
    peers = []
    visitors = []
    match = nil
    localID = .none
    stage = .ended
  }

  // MARK: Receiving

  func poll(_ now: Double) -> [SessionNotice] {
    guard stage != .ended else { return take() }
    for l in listener?.accept() ?? [] { visitors.append(Visitor(l, now)) }
    visitors.removeAll { v in
      for d in v.link.receive() where v.budget.take(1, now) { if greet(v, d.bytes, now) { return true } }
      if now - v.since > 5 { v.link.close(); return true }
      return false
    }
    for p in peers { receive(p, now) }
    for p in peers {
      let silence = now - p.channel.lastArrival
      if p.channel.overflowed { dismiss(p, .tooSlow); continue }
      if p.connected, silence > Limits.silence {
        p.connected = false
        log.info("\(p.profile.name) (\(p.link.remote)) went silent")
        if p.player != .none { match?.setConnected(p.player, false) }
        notices.append(.dropped(p.profile.name))
        lobbyChanged()
      } else if !p.connected, silence > (match != nil && p.player != .none ? Limits.matchGrace : Limits.lobbyGrace) {
        remove(p, notice: .left(p.profile.name))
      }
    }
    advertise(now)
    if listener?.problem != reported { reported = listener?.problem; notices.append(.trouble(reported)) }
    return take()
  }

  private func take() -> [SessionNotice] {
    let n = notices
    notices = []
    return n
  }

  /// Handles a packet from somebody without a session. Returns true when the link has found its place or is not wanted.
  private func greet(_ v: Visitor, _ bytes: [UInt8], _ now: Double) -> Bool {
    guard let h = Handshake(bytes), h.kind == .hello || h.kind == .join else { return false }
    func refuse(_ why: Refusal) -> Bool {
      v.link.send(Handshake(.deny, salt: h.salt, body: [why.rawValue]).bytes)
      return false
    }
    guard h.version == NetProtocol.version else { return refuse(.version) }
    let cookie = Handshake.cookie(secret: secret, remote: v.link.remote, salt: h.salt)
    if h.kind == .hello {
      guard h.body.count >= 8, h.body.little(at: 0) == content else { return refuse(.campus) }
      v.link.send(Handshake(.challenge, salt: h.salt, body: cookie).bytes)
      return false
    }
    guard let j = try? Handshake.Join(h.body), Handshake.equal(j.cookie, cookie) else { return false }
    let own = Curve25519.KeyAgreement.PrivateKey()
    guard let keys = Handshake.keys(own: own, other: j.publicKey, salt: h.salt, isHost: true) else { return false }
    func accept(_ slot: UInt8) -> [UInt8] { Handshake(.accept, salt: h.salt, body: Array(own.publicKey.rawRepresentation) + [slot]).bytes }

    if let r = j.resume, let p = peers.first(where: { $0.slot == r.slot }), Handshake.equal(r.proof, Handshake.proof(key: p.keys.receive, salt: h.salt, cookie: cookie)) {
      // The same player on a new path.
      let old = p.link
      p.link = v.link
      p.keys = keys
      p.channel = Channel(keys: keys, limits: .init(messageBytes: 4096), now: now)
      p.salt = h.salt
      p.accept = accept(p.slot)
      old.close()
      p.forgetMatch()
      p.link.send(p.accept)
      welcomeBack(p)
      p.channel.enqueue(HostMessage.lobby(lobby).encoded())
      introduce(p)
      return true
    }

    guard peers.count + 1 < NetProtocol.maxPeople, let slot = (1..<UInt8(NetProtocol.maxPeople)).first(where: { s in !peers.contains { $0.slot == s } }) else { return refuse(.full) }
    var profile = j.profile
    profile.name = PlayerName.unique(profile.name, among: [host.name] + peers.map(\.profile.name))
    let p = Peer(slot: slot, profile: profile, link: v.link, keys: keys, salt: h.salt, accept: accept(slot), now: now)
    p.link.send(p.accept)
    peers.append(p)
    log.info("\(profile.name) joined from \(p.link.remote)")
    notices.append(.joined(profile.name))
    lobbyChanged()
    introduce(p)
    return true
  }

  private func welcomeBack(_ p: Peer) {
    guard !p.connected else { return }
    p.connected = true
    if p.player != .none { match?.setConnected(p.player, true) }
    notices.append(.returned(p.profile.name))
    lobbyChanged()
  }

  private func receive(_ p: Peer, _ now: Double) {
    for d in p.link.receive() {
      guard p.incoming.take(1, now) else { continue }
      if d.bytes.first == Handshake.magic[0] {
        // The answer to the join request got lost.
        if let h = Handshake(d.bytes), h.kind == .join, h.salt == p.salt { p.link.send(p.accept) }
        continue
      }
      guard let r = p.channel.receive(d.bytes, arrival: d.arrival) else { continue }
      p.meter.received(d.bytes.count, now)
      if r.goodbye != nil { remove(p, notice: .left(p.profile.name)); return }
      welcomeBack(p)
      for m in r.messages {
        guard case .profile(let profile)? = try? ClientMessage(m), p.changes.take(1, now) else { continue }
        p.profile = profile
        p.profile.name = PlayerName.unique(profile.name, among: [host.name] + peers.filter { $0 !== p }.map(\.profile.name))
        lobbyChanged()
      }
      if let b = r.payload, let f = try? InputFrame(b) { apply(f, from: p, isNewest: r.isNewest) }
    }
  }

  private func apply(_ f: InputFrame, from p: Peer, isNewest: Bool) {
    guard let match, f.match == matchNumber else { return }
    let done = match.state.tick
    for i in f.inputs { p.inputs.insert(i, done: done) }
    guard isNewest else { return }
    p.watching = f.watching
    p.hasLayout = f.hasLayout
    if f.snapshot == 0 { p.base = nil } else if let i = p.unconfirmed.firstIndex(where: { $0.tick == f.snapshot }) {
      p.base = p.unconfirmed[i]
      p.unconfirmed.removeFirst(i + 1)
    }
  }

  // MARK: Sending

  func send(_ input: PlayerInput, _ now: Double) -> [GameEvent] {
    guard stage != .ended else { return [] }
    ticks &+= 1
    guard let match else { heartbeats(now); return [] }
    let tick = match.state.tick &+ 1
    var inputs: [PlayerID: PlayerInput] = [:], own = input
    own.tick = tick
    own.viewDelay = 0
    inputs[localID] = own
    // Whoever is missing here stands still.
    for p in peers where p.connected && match.state.player(p.player)?.isAlive == true { inputs[p.player] = p.inputs.take(tick) }
    let begin = NetClock.now()
    let events = match.step(inputs: inputs)
    simulationTime += NetClock.now() - begin
    // Every client gets 30 snapshots per second. Half of them on even ticks and half on odd ones spreads the work.
    let due = peers.filter { $0.connected && (ticks &+ UInt32($0.slot)) % 2 == 0 }
    for p in peers where p.connected { p.events += events.map { TimedEvent(tick: tick, event: $0) } }
    if !due.isEmpty {
      world.update(from: match.state, &shadows)
      for p in due { sendSnapshot(p, now) }
    }
    return events
  }

  private func heartbeats(_ now: Double) {
    for p in peers where p.connected && (now >= p.nextHeartbeat || p.channel.hasUnsent) {
      p.nextHeartbeat = now + 0.1
      transmit(p, now)
    }
  }

  private func transmit(_ p: Peer, _ now: Double, payload: (Int) -> [UInt8]? = { _ in nil }) {
    var next: [UInt8]? = p.channel.packet(now: now, reliableShare: Limits.reliableShare, payload: payload)
    while let d = next {
      p.outgoing.spend(Double(d.count))
      p.meter.sent(d.count, now)
      p.link.send(d)
      // A large message, such as the list of players at the start, goes out at once as far as the bandwidth allows.
      next = p.channel.hasUnsent && p.outgoing.available(now) > Double(Channel.maxDatagram) ? p.channel.packet(now: now) : nil
    }
  }

  private func sendSnapshot(_ p: Peer, _ now: Double) {
    let own = p.player, positions = Dictionary(uniqueKeysWithValues: state.players.map { ($0.id, $0.position) })
    let isAlive = own != .none && state.players.contains { $0.id == own && $0.isAlive }
    // Only those who are out may look over the shoulders of others.
    let watched = isAlive || positions[p.watching] == nil ? own : p.watching
    let viewer = Viewer(player: own, watching: watched, fallback: state.airship.active ? state.airship.position : .zero)
    let events = select(p.events, for: viewer, eye: positions[watched] ?? viewer.fallback) { positions[$0] }
    p.events = []
    if !events.isEmpty { p.channel.enqueue(HostMessage.events(events).encoded()) }

    // The oldest base that a snapshot can name is 255 ticks old.
    if let b = p.base, world.tick &- b.tick > 250 { p.base = nil }
    let margin = p.inputs.newest == 0 ? -128 : max(-127, min(127, Int(p.inputs.newest) - Int(world.tick)))
    let header = SnapshotHeader(match: matchNumber, tick: world.tick, base: p.base?.tick, isFromLayout: p.base == nil && p.hasLayout, inputMargin: Int8(margin))
    let base = p.base ?? (p.hasLayout ? layout : nil)
    let allowance = p.outgoing.available(now)
    transmit(p, now) { room in
      guard room > 200, allowance > 0 else { return nil }
      var w = BitWriter(capacity: room)
      let view = Snapshot.encode(self.world, header: header, base: base, viewer: viewer, count: p.snapshots, doorPositions: self.doorPositions, maxBytes: room, to: &w)
      p.unconfirmed.append(view)
      if p.unconfirmed.count > Limits.unconfirmed { p.unconfirmed.removeFirst() }
      return w.finish()
    }
    p.snapshots &+= 1
  }

  /// Everything that matters to the client, and of the rest what is close.
  private func select(_ all: [TimedEvent], for v: Viewer, eye: SIMD3<Float>, _ find: (PlayerID) -> SIMD3<Float>?) -> [TimedEvent] {
    let listeners = v.player == .none ? [v.watching] : [v.player, v.watching]
    let heard = all.enumerated().compactMap { i, e in Audience(e.event, find).distance(to: eye, listeners: listeners).map { (i, $0) } }
    guard heard.count > Limits.cosmeticEvents else { return heard.map { all[$0.0] } }
    let near = heard.filter { $0.1 > 0 }.sorted { $0.1 < $1.1 }.prefix(Limits.cosmeticEvents).map(\.0)
    return (heard.filter { $0.1 == 0 }.map(\.0) + near).sorted().map { all[$0] }
  }

  private func advertise(_ now: Double) {
    guard let listener, now >= nextAdvertisement else { return }
    let a = Advertisement(session: session, hostName: host.name, players: peers.count + 1, capacity: NetProtocol.maxPeople, inProgress: match != nil, content: content)
    guard a != advertised else { return }
    advertised = a
    // Changes in quick succession travel together.
    nextAdvertisement = now + 0.5
    listener.advertise(a)
  }

  // MARK: Diagnostics

  /// Seconds spent in the match itself. Everything else that `poll` and `send` take is the network.
  private(set) var simulationTime = 0.0

  func statistics(_ now: Double) -> [PlayerID: LinkStatistics] {
    Dictionary(uniqueKeysWithValues: peers.map { (PlayerID(rawValue: UInt16($0.slot)), $0.meter.statistics($0.channel, now)) })
  }
  /// Ticks on which a client's input was missing and had to be guessed, by lobby place.
  var substitutedInputs: [PlayerID: Int] { Dictionary(uniqueKeysWithValues: peers.map { (PlayerID(rawValue: UInt16($0.slot)), $0.inputs.substituted) }) }
}

/// Counts traffic. The rates are those since the last time somebody asked, but over at least a second.
struct Meter {
  private var bytesIn = 0, bytesOut = 0, packetsIn = 0, packetsOut = 0
  private var since = 0.0
  private var last = LinkStatistics()
  private(set) var totalIn = 0, totalOut = 0

  mutating func received(_ n: Int, _ now: Double) { if since == 0 { since = now }; bytesIn += n; packetsIn += 1; totalIn += n }
  mutating func sent(_ n: Int, _ now: Double) { if since == 0 { since = now }; bytesOut += n; packetsOut += 1; totalOut += n }

  mutating func statistics(_ c: Channel, _ now: Double) -> LinkStatistics {
    let t = now - since
    if t >= 1, since > 0 {
      last.bytesIn = Double(bytesIn) / t; last.bytesOut = Double(bytesOut) / t
      last.packetsIn = Double(packetsIn) / t; last.packetsOut = Double(packetsOut) / t
      (bytesIn, bytesOut, packetsIn, packetsOut, since) = (0, 0, 0, 0, now)
    }
    last.roundTrip = c.roundTrip
    last.loss = c.packetsSettled == 0 ? 0 : Double(c.packetsLost) / Double(c.packetsSettled)
    return last
  }
}
