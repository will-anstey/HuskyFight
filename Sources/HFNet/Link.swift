import dnssd
import Foundation
import HFCore
import Network
import Synchronization

struct Datagram: Sendable { var bytes: [UInt8]; var arrival: Double }

/// The datagrams of one peer. Filled on a network queue, drained on the game thread, never blocks.
protocol Link: AnyObject, Sendable {
  /// Address, for rate limits, the join cookie and logs.
  var remote: String { get }
  /// Why nothing gets through right now, as far as the system knows. Most failures are silent.
  var problem: SessionProblem? { get }
  func send(_ datagram: [UInt8])
  /// Everything that arrived since the last call, oldest first.
  func receive() -> [Datagram]
  /// Waits until everything has been handed to the network, for at most a few hundredths of a second.
  func flush()
  func close()
}

/// Where new peers come from.
protocol LinkListener: AnyObject, Sendable {
  var problem: SessionProblem? { get }
  var port: UInt16? { get }
  func accept() -> [any Link]
  func advertise(_ a: Advertisement)
  func close()
}

/// Makes a good network behave like a bad one, for tests.
public struct LinkConditions: Sendable, Equatable {
  /// Seconds in one direction. `jitter` is added at random, which also reorders packets.
  public var latency = 0.0
  public var jitter = 0.0
  /// Shares from 0 to 1.
  public var loss = 0.0
  public var duplication = 0.0
  public init(latency: Double = 0, jitter: Double = 0, loss: Double = 0, duplication: Double = 0) {
    self.latency = latency; self.jitter = jitter; self.loss = loss; self.duplication = duplication
  }

  /// Delays of the copies that arrive: none if the packet is lost.
  func deliveries(_ r: inout SeededRandom) -> [Double] {
    if Double(r.float()) < loss { return [] }
    let n = Double(r.float()) < duplication ? 2 : 1
    return (0..<n).map { _ in latency + jitter * Double(r.float()) }
  }
}

enum LinkSetup {
  static let queue = DispatchQueue(label: "edu.huskyfight.net", qos: .userInteractive)

  static var parameters: NWParameters {
    let p = NWParameters.udp
    // Goes out ahead of bulk traffic on Wi-Fi.
    p.serviceClass = .interactiveVideo
    p.includePeerToPeer = false
    return p
  }

  /// See Apple's technical note TN3179 for how a missing permission shows.
  static func problem(_ e: NWError, _ path: NWPath?) -> SessionProblem {
    if case .localNetworkDenied? = path?.unsatisfiedReason { return .notPermitted }
    if case .dns(let code) = e, code == DNSServiceErrorType(kDNSServiceErr_PolicyDenied) { return .notPermitted }
    if case .posix(let code) = e, [.ENETDOWN, .ENETUNREACH, .EADDRNOTAVAIL].contains(code) { return .noNetwork }
    if let path, path.status == .unsatisfied { return .noNetwork }
    return .noAnswer
  }
}

final class UDPLink: Link {
  private struct State {
    var inbox: [Datagram] = []
    var problem: SessionProblem?
    var sending = 0
    var closed = false
    var random: SeededRandom
  }

  /// More than this in one tick is not a game client.
  private static let maxInbox = 512

  let remote: String
  private let connection: NWConnection
  private let conditions: LinkConditions?
  private let state: Mutex<State>

  convenience init(to endpoint: NWEndpoint, conditions: LinkConditions?) {
    self.init(NWConnection(to: endpoint, using: LinkSetup.parameters), conditions: conditions)
  }

  init(_ connection: NWConnection, conditions: LinkConditions?) {
    self.connection = connection
    self.conditions = conditions
    remote = "\(connection.endpoint)"
    state = Mutex(State(random: SeededRandom(seed: .random(in: 0...UInt64.max))))
    connection.stateUpdateHandler = { [weak self] s in
      guard let self else { return }
      switch s {
      case .ready: state.withLock { $0.problem = nil }
      case .waiting(let e): state.withLock { $0.problem = LinkSetup.problem(e, self.connection.currentPath) }
      case .failed(let e):
        log.info("network link to \(self.remote) failed: \(e)")
        state.withLock { $0.problem = LinkSetup.problem(e, self.connection.currentPath) }
      default: break
      }
    }
    receiveNext()
    connection.start(queue: LinkSetup.queue)
  }

  deinit { connection.cancel() }

  var problem: SessionProblem? { state.withLock { $0.problem } }

  private func receiveNext() {
    connection.receiveMessage { [weak self] data, _, _, error in
      guard let self else { return }
      if let data, !data.isEmpty, data.count <= Channel.maxDatagram { arrived([UInt8](data)) }
      // An error ends a flow for good. Silence does the rest, see the timeouts of the sessions.
      if error == nil { receiveNext() }
    }
  }

  private func arrived(_ bytes: [UInt8]) {
    guard let conditions else { store(bytes); return }
    for delay in state.withLock({ conditions.deliveries(&$0.random) }) {
      LinkSetup.queue.asyncAfter(deadline: .now() + delay) { [weak self] in self?.store(bytes) }
    }
  }

  private func store(_ bytes: [UInt8]) {
    let now = NetClock.now()
    state.withLock { s in
      if !s.closed, s.inbox.count < UDPLink.maxInbox { s.inbox.append(Datagram(bytes: bytes, arrival: now)) }
    }
  }

  func receive() -> [Datagram] {
    state.withLock { s in
      let r = s.inbox
      s.inbox.removeAll()
      return r
    }
  }

  func send(_ datagram: [UInt8]) {
    guard let conditions else { transmit(datagram); return }
    for delay in state.withLock({ conditions.deliveries(&$0.random) }) {
      LinkSetup.queue.asyncAfter(deadline: .now() + delay) { [weak self] in self?.transmit(datagram) }
    }
  }

  private func transmit(_ datagram: [UInt8]) {
    // A flow that is stuck (waiting for a network) must not pile up old packets.
    let ok = state.withLock { s in
      guard !s.closed, s.sending < 64 else { return false }
      s.sending += 1
      return true
    }
    guard ok else { return }
    connection.send(content: Data(datagram), completion: .contentProcessed { [weak self] _ in self?.state.withLock { $0.sending -= 1 } })
  }

  func flush() {
    for _ in 0..<50 {
      if state.withLock({ $0.sending == 0 }) { return }
      usleep(1000)
    }
  }

  func close() {
    state.withLock { $0.closed = true; $0.inbox = [] }
    LinkSetup.queue.asyncAfter(deadline: .now() + 0.1) { [connection] in connection.cancel() }
  }
}

/// Accepts datagrams from anybody on the network and announces the session with Bonjour.
final class UDPListener: LinkListener {
  private struct State {
    var listener: NWListener?
    var fresh: [any Link] = []
    /// New flows from all addresses together. Each costs a socket, and anybody can send from any number of ports.
    var newcomers = TokenBucket(rate: 20, burst: 40)
    var advertisement: Advertisement?
    var problem: SessionProblem?
    var hidden: SessionProblem?
    var port: UInt16?
    var closed = false
  }

  private let state = Mutex(State())
  private let conditions: LinkConditions?
  /// Registering a service without permission fails silently. Browsing for the same service does say so.
  private let watch = NWBrowser(for: .bonjour(type: NetProtocol.service, domain: nil), using: LinkSetup.parameters)

  init(port: UInt16, conditions: LinkConditions?) {
    self.conditions = conditions
    open(port)
    watch.stateUpdateHandler = { [weak self] s in
      switch s {
      case .waiting(let e), .failed(let e): self?.state.withLock { $0.hidden = LinkSetup.problem(e, nil) == .notPermitted ? .notPermitted : nil }
      case .ready: self?.state.withLock { $0.hidden = nil }
      default: break
      }
    }
    watch.start(queue: LinkSetup.queue)
  }

  var problem: SessionProblem? { state.withLock { $0.problem ?? $0.hidden } }
  var port: UInt16? { state.withLock { $0.port } }

  private func open(_ port: UInt16) {
    do {
      let l = try NWListener(using: LinkSetup.parameters, on: NWEndpoint.Port(rawValue: port) ?? .any)
      l.stateUpdateHandler = { [weak self, weak l] s in
        guard let self else { return }
        switch s {
        case .ready: state.withLock { $0.problem = nil; $0.port = l?.port?.rawValue }
        case .waiting(let e): state.withLock { $0.problem = LinkSetup.problem(e, nil) }
        case .failed(let e):
          l?.cancel()
          if port != 0 { open(0); return }   // somebody else has the usual port
          log.error("network listener failed: \(e)")
          state.withLock { $0.problem = .cannotHost("\(e)") }
          LinkSetup.queue.asyncAfter(deadline: .now() + 2) { [weak self] in
            if let self, !state.withLock({ $0.closed }) { open(0) }
          }
        default: break
        }
      }
      l.newConnectionHandler = { [weak self] c in
        guard let self else { c.cancel(); return }
        let now = NetClock.now()
        let welcome = state.withLock { !$0.closed && $0.fresh.count < 32 && $0.newcomers.take(1, now) }
        guard welcome else { c.cancel(); return }
        let link = UDPLink(c, conditions: conditions)
        state.withLock { $0.fresh.append(link) }
      }
      let a = state.withLock { s in s.listener = l; return s.advertisement }
      if let a { l.service = a.service }
      l.start(queue: LinkSetup.queue)
    } catch {
      state.withLock { $0.problem = .cannotHost("\(error)") }
    }
  }

  func accept() -> [any Link] {
    state.withLock { s in
      let r = s.fresh
      s.fresh = []
      return r
    }
  }

  func advertise(_ a: Advertisement) {
    let l = state.withLock { s in s.advertisement = a; return s.listener }
    l?.service = a.service
  }

  func close() {
    let l = state.withLock { s in s.closed = true; s.fresh = []; return s.listener }
    l?.service = nil
    l?.cancel()
    watch.cancel()
  }
}
