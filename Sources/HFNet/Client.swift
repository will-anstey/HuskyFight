import CryptoKit
import Foundation
import HFCore
import HFSim
import HFWorld

/// Joins the session of another Mac and follows it.
final class ClientSession: SessionRole {
  enum Limits {
    static let retry = 0.25
    /// Seconds until a host that does not answer is given up. Longer while macOS asks the player for permission.
    static let answer = 8.0, permission = 90.0
    /// Seconds without news until the local player stops, until a new connection is tried, and until the session is over.
    static let silence = 0.7, interruption = 2.0, loss = 20.0
    /// A new connection that gets no answer for this long is replaced by yet another one, maybe over another network.
    static let attempt = 2.0
  }

  /// One try to get into the session, or back into it.
  private final class Attempt {
    let link: any Link
    let since: Double
    /// Place in the lobby and key of the connection that broke.
    let resume: (slot: UInt8, key: SymmetricKey)?
    let salt = UInt64.random(in: 0...UInt64.max)
    let key = Curve25519.KeyAgreement.PrivateKey()
    var cookie: [UInt8]?
    var nextSend = 0.0
    init(_ l: any Link, _ now: Double, resume r: (slot: UInt8, key: SymmetricKey)? = nil) { link = l; since = now; resume = r }
  }

  private struct Connection {
    let link: any Link
    let slot: UInt8
    let key: SymmetricKey
    var channel: Channel
  }

  private let connect: () -> any Link
  private let content: UInt64
  private let world: CollisionWorld
  private let layOut: (MatchStart) -> MatchState?
  private var profile: PlayerProfile
  private var began: Double?
  private var attempt: Attempt?
  private var connection: Connection?
  private(set) var view: MatchView?
  private var meter = Meter()
  private var nextHeartbeat = 0.0
  private var notices: [SessionNotice] = []
  private var trouble: SessionProblem?
  private let idle = MatchState()

  private(set) var stage = SessionStage.joining
  private(set) var lobby = SessionLobby()
  private(set) var isInterrupted = false
  var watching: PlayerID?
  var localID: PlayerID { stage == .match ? view?.start.localID ?? .none : .none }
  var state: MatchState { view?.state ?? idle }
  var prediction: PredictionStatistics { view?.statistics ?? PredictionStatistics() }

  /// `layOut` works out what lies around at the beginning of a match, or returns nil if it has to be sent.
  init(connect: @escaping () -> any Link, profile: PlayerProfile, content: UInt64, world: CollisionWorld, layOut: @escaping (MatchStart) -> MatchState? = { _ in nil }) {
    self.layOut = layOut
    self.connect = connect
    self.profile = profile.cleaned
    self.content = content
    self.world = world
  }

  func setProfile(_ p: PlayerProfile) {
    profile = p.cleaned
    connection?.channel.enqueue(ClientMessage.profile(profile).encoded())
  }

  /// Says goodbye. More than one copy, because nobody will ask for it again.
  func leave() {
    guard stage != .ended else { return }
    if connection != nil { for _ in 0..<3 { connection!.link.send(connection!.channel.packet(now: NetClock.now(), goodbye: Goodbye.left.rawValue)) } }
    connection?.link.flush()
    finish()
  }

  private func finish() {
    connection?.link.close()
    attempt?.link.close()
    connection = nil
    attempt = nil
    view?.close()
    isInterrupted = false
    stage = .ended
  }

  private func end(_ why: SessionProblem) {
    finish()
    notices.append(.ended(why))
  }

  // MARK: Joining

  func poll(_ now: Double) -> [SessionNotice] {
    defer { notices = [] }
    guard stage != .ended else { return notices }
    if began == nil { began = now; attempt = Attempt(connect(), now) }
    receive(now)
    if let a = attempt { negotiate(a, now) }
    if stage != .ended { watch(now) }
    return notices
  }

  private func negotiate(_ a: Attempt, _ now: Double) {
    for d in a.link.receive() {
      guard let h = Handshake(d.bytes), h.salt == a.salt else { continue }
      switch h.kind {
      case .challenge where a.cookie == nil && h.body.count >= 16:
        a.cookie = Array(h.body.prefix(16))
        a.nextSend = 0
      case .accept where a.cookie != nil && h.body.count >= 33:
        guard let keys = Handshake.keys(own: a.key, other: Array(h.body.prefix(32)), salt: a.salt, isHost: false) else { continue }
        connection?.link.close()
        connection = Connection(link: a.link, slot: h.body[32], key: keys.send, channel: Channel(keys: keys, now: now))
        attempt = nil
        if stage == .joining { stage = .lobby }
        if isInterrupted { isInterrupted = false; notices.append(.restored) }
        view?.resynchronise()
        receive(now)
        return
      case .deny:
        let why: SessionProblem = switch h.body.first.flatMap(Refusal.init) {
        case .version: .differentVersion(hostIsNewer: h.version > NetProtocol.version)
        case .campus: .differentCampus
        case .full: .full
        case nil: .noAnswer
        }
        end(why)
        return
      default: continue
      }
    }
    guard now >= a.nextSend else { return }
    a.nextSend = now + Limits.retry
    if let c = a.cookie {
      let proof = a.resume.map { (slot: $0.slot, proof: Handshake.proof(key: $0.key, salt: a.salt, cookie: c)) }
      a.link.send(Handshake(.join, salt: a.salt, body: Handshake.Join(cookie: c, publicKey: Array(a.key.publicKey.rawRepresentation), profile: profile, resume: proof).encoded()).bytes)
    } else {
      var body = [UInt8]()
      body.little(content)
      a.link.send(Handshake(.hello, salt: a.salt, body: body).bytes)
    }
  }

  /// Notices when the host falls silent. UDP does not say so by itself.
  private func watch(_ now: Double) {
    let problem = (attempt?.link ?? connection?.link)?.problem
    let visible = problem == .notPermitted || problem == .noNetwork ? problem : nil
    if visible != trouble { trouble = visible; notices.append(.trouble(trouble)) }
    guard let c = connection else {
      if now - (began ?? now) > (problem == .notPermitted ? Limits.permission : Limits.answer) { end(problem ?? .noAnswer) }
      return
    }
    let silence = now - c.channel.lastArrival
    guard silence > Limits.interruption else { return }
    if silence > Limits.loss { end(problem == .noNetwork ? .noNetwork : .hostLost); return }
    if !isInterrupted { isInterrupted = true; notices.append(.interrupted) }
    if let a = attempt, now - a.since > Limits.attempt { a.link.close(); attempt = nil }
    if attempt == nil { attempt = Attempt(connect(), now, resume: (c.slot, c.key)) }
  }

  // MARK: Receiving

  private func receive(_ now: Double) {
    guard let link = connection?.link else { return }
    for d in link.receive() {
      guard let r = connection?.channel.receive(d.bytes, arrival: d.arrival) else { continue }
      meter.received(d.bytes.count, now)
      if let g = r.goodbye {
        let why: SessionProblem = switch Goodbye(rawValue: g) {
        case .removed: .removed
        case .tooSlow: .tooSlow
        default: .hostLeft
        }
        end(why)
        return
      }
      // The old connection works again before the host has heard of the new one.
      if isInterrupted, attempt?.cookie == nil {
        attempt?.link.close()
        attempt = nil
        isInterrupted = false
        notices.append(.restored)
      }
      for m in r.messages { if let m = try? HostMessage(m) { handle(m) } }
      if let p = r.payload, let view {
        view.receive(p, arrival: d.arrival, roundTrip: connection!.channel.roundTrip)
        if stage == .lobby, view.isReady { stage = .match; notices.append(.matchStarted) }
      }
    }
    if connection?.channel.overflowed == true { end(.tooSlow) }
  }

  private func handle(_ m: HostMessage) {
    switch m {
    case .lobby(var l):
      for i in l.members.indices { l.members[i].isLocal = l.members[i].id.rawValue == UInt16(connection!.slot) }
      announce(from: lobby.members, to: l.members)
      if l != lobby { lobby = l; notices.append(.lobbyChanged) }
    case .start(let s):
      // Sent again after a new connection to the same match.
      if let v = view, v.start.match == s.match, v.start.localID == s.localID, v.start.seed == s.seed { return }
      view?.close()
      var layout: ReplicatedWorld?
      if s.layout != 0, let m = layOut(s) {
        layout = ReplicatedWorld(layout: m)
        if layout?.checksum != s.layout { log.info("the loot has to be sent"); layout = nil }
      }
      view = MatchView(s, world: world, layout: layout)
      watching = nil
      if stage == .match { stage = .lobby }
    case .events(let list): view?.receive(list)
    case .backToLobby:
      view?.close()
      view = nil
      if stage == .match { stage = .lobby; notices.append(.backInLobby) }
    }
  }

  private func announce(from old: [SessionLobby.Member], to new: [SessionLobby.Member]) {
    guard !old.isEmpty else { return }
    for m in new where !m.isLocal {
      guard let before = old.first(where: { $0.id == m.id }) else { notices.append(.joined(m.name)); continue }
      if before.connected != m.connected { notices.append(m.connected ? .returned(m.name) : .dropped(m.name)) }
    }
    for m in old where !new.contains(where: { $0.id == m.id }) { notices.append(.left(m.name)) }
  }

  // MARK: Sending

  func send(_ input: PlayerInput, _ now: Double) -> [GameEvent] {
    guard stage != .ended, connection != nil else { return [] }
    guard let view, stage == .match || view.start.match != 0 else {
      if now >= nextHeartbeat || connection!.channel.hasUnsent { nextHeartbeat = now + 0.1; transmit(now) }
      return []
    }
    let events = view.advance(input, now: now, isSilent: now - connection!.channel.lastArrival > Limits.silence)
    transmit(now, payload: view.frame(watching: watching).encoded())
    return events
  }

  private func transmit(_ now: Double, payload: [UInt8]? = nil) {
    let d = connection!.channel.packet(now: now) { room in payload.flatMap { $0.count <= room ? $0 : nil } }
    meter.sent(d.count, now)
    connection!.link.send(d)
  }

  // MARK: Diagnostics

  func statistics(_ now: Double) -> [PlayerID: LinkStatistics] {
    connection.map { [PlayerID(rawValue: 0): meter.statistics($0.channel, now)] } ?? [:]
  }
}
