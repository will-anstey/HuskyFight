import CryptoKit
import Foundation

/// Sequence numbers, acknowledgements and reliable ordered messages for one peer.
/// It knows nothing about sockets or about the game, and time is always passed in.
///
/// Packet, little-endian:
///
///     0   u8   0x46
///     1   u64  start of the HMAC-SHA256 of everything after it
///     9   u32  sequence number, from 1
///     13  u16  low half of the newest sequence number received
///     15  u32  the 32 before it, bit 0 the most recent
///     19  u8   milliseconds between receiving that one and sending this, 255 = longer
///     20  frames: 1 = reliable fragment (u16 message, u8 index, u8 count, u16 length, bytes)
///                 2 = payload (u16 length, bytes), unreliable, at most one per packet
///                 3 = goodbye (u8 reason)
struct Channel {
  /// Stays below the smallest MTU of any network, so IP never has to fragment.
  static let maxDatagram = 1200
  static let headerSize = 20
  static let magic: UInt8 = 0x46
  static let fragmentSize = 1000

  struct Keys: Sendable { let send: SymmetricKey, receive: SymmetricKey }
  /// What a peer may make us store: the largest message it can send, and unacknowledged data on its way to it.
  struct Limits: Sendable { var messageBytes = maxMessage; var queuedBytes = 1 << 18 }
  static let maxMessage = 1 << 16

  struct Received {
    var messages: [[UInt8]] = []
    var payload: [UInt8]?
    var goodbye: UInt8?
    /// False if a later packet has overtaken this one.
    var isNewest = true
  }

  private struct Outgoing {
    let id: UInt16
    let bytes: [UInt8]
    var acked: [Bool]
    /// When each fragment was last sent and how often. Never sent and presumed lost are both -infinity.
    var sentAt: [Double]
    var attempts: [Int]
    var missing: Int
  }

  private struct Sent {
    var sequence: UInt32 = 0
    var time = 0.0
    var bytes = 0
    var settled = true
    var fragments: [(message: UInt16, index: Int)] = []
  }

  private struct Incoming { var parts: [[UInt8]?]; var missing: Int; var bytes: Int }

  /// Messages in flight at the same time.
  private static let window: UInt16 = 128

  private let keys: Keys
  private let limits: Limits

  private var nextSequence: UInt32 = 1
  private var sent = [Sent](repeating: Sent(), count: 256)
  private var queue: [Outgoing] = []
  private var queuedBytes = 0
  private var nextMessage: UInt16 = 0

  private var newest: UInt32 = 0
  private var received: UInt32 = 0
  private var newestArrival = 0.0
  private var incoming: [UInt16: Incoming] = [:]
  private var nextDelivery: UInt16 = 0

  /// Smoothed round trip and its variation in seconds, without the time that the peer took to answer.
  private(set) var roundTrip = 0.05
  private(set) var roundTripVariation = 0.025
  private var hasRoundTrip = false
  private(set) var lastArrival: Double
  private(set) var packetsLost = 0
  private(set) var packetsSettled = 0
  /// Set when the peer does not acknowledge fast enough. The connection is useless then.
  private(set) var overflowed = false

  init(keys: Keys, limits: Limits = Limits(), now: Double) {
    self.keys = keys
    self.limits = limits
    lastArrival = now
  }

  var hasUnsent: Bool { queue.contains { m in m.missing > 0 && zip(m.acked, m.sentAt).contains { !$0 && $1 == -.infinity } } }
  var isIdle: Bool { queue.isEmpty }
  var backlog: Int { queuedBytes }

  // MARK: Sending

  mutating func enqueue(_ message: [UInt8]) {
    precondition(message.count <= Channel.maxMessage, "message too long")
    guard queuedBytes + message.count <= limits.queuedBytes, queue.count < 4096 else { overflowed = true; return }
    let n = max(1, (message.count + Channel.fragmentSize - 1) / Channel.fragmentSize)
    queue.append(Outgoing(id: nextMessage, bytes: message, acked: Array(repeating: false, count: n), sentAt: Array(repeating: -.infinity, count: n),
                          attempts: Array(repeating: 0, count: n), missing: n))
    queuedBytes += message.count
    nextMessage &+= 1
  }

  /// How long to wait for an acknowledgement. Peers answer with their next packet, up to 33 ms later.
  private var timeout: Double { min(max(roundTrip + 4 * roundTripVariation + 0.045, 0.07), 0.8) }

  /// Builds the next datagram: acknowledgements, reliable data that is due, then the payload.
  /// `reliableShare` limits the reliable part, `payload` is told how many bytes are left for it.
  mutating func packet(now: Double, reliableShare: Int = maxDatagram, goodbye: UInt8? = nil, payload: (Int) -> [UInt8]? = { _ in nil }) -> [UInt8] {
    let sequence = nextSequence
    nextSequence += 1
    var p = [UInt8]()
    p.reserveCapacity(Channel.maxDatagram)
    p.append(Channel.magic)
    p.append(contentsOf: repeatElement(0, count: 8))
    p.little(sequence)
    p.little(UInt16(truncatingIfNeeded: newest))
    p.little(received)
    p.append(UInt8(min(255, max(0, (now - newestArrival) * 1000))))   // 255 as long as nothing has arrived

    var record = Sent(sequence: sequence, time: now, settled: false)
    if let goodbye { p.append(3); p.append(goodbye) }
    let limit = min(Channel.maxDatagram, Channel.headerSize + reliableShare)
    for i in queue.indices {
      if queue[i].id &- queue[0].id >= Channel.window || p.count + 7 >= limit { break }
      guard queue[i].missing > 0 else { continue }
      for f in queue[i].acked.indices where !queue[i].acked[f] {
        guard now - queue[i].sentAt[f] > timeout * pow(1.5, Double(min(queue[i].attempts[f], 5) - 1)) else { continue }
        let from = f * Channel.fragmentSize, size = min(Channel.fragmentSize, queue[i].bytes.count - from)
        // A fragment that is larger than the share still goes out when nothing else would.
        guard p.count + 7 + size <= limit || (record.fragments.isEmpty && p.count + 7 + size <= Channel.maxDatagram) else { break }
        p.append(1)
        p.little(queue[i].id)
        p.append(UInt8(f))
        p.append(UInt8(queue[i].acked.count))
        p.little(UInt16(size))
        p.append(contentsOf: queue[i].bytes[from..<from + size])
        queue[i].sentAt[f] = now
        queue[i].attempts[f] += 1
        record.fragments.append((queue[i].id, f))
      }
    }
    let room = Channel.maxDatagram - p.count - 3
    if room > 0, let data = payload(room) {
      precondition(data.count <= room, "payload too long")
      p.append(2)
      p.little(UInt16(data.count))
      p.append(contentsOf: data)
    }
    record.bytes = p.count
    let slot = Int(sequence & 255)
    // Overwritten before it was ever acknowledged: it is not coming back.
    if !sent[slot].settled { settleLost(slot) }
    sent[slot] = record
    p.replaceSubrange(1..<9, with: Channel.tag(p[9...], keys.send))
    return p
  }

  private static func tag(_ body: ArraySlice<UInt8>, _ key: SymmetricKey) -> [UInt8] {
    var h = HMAC<SHA256>(key: key)
    h.update(data: body)
    return Array(h.finalize().prefix(8))
  }

  // MARK: Receiving

  /// Returns nil for anything that is not a new, intact packet from the peer.
  mutating func receive(_ p: [UInt8], arrival: Double) -> Received? {
    guard p.count >= Channel.headerSize, p.count <= Channel.maxDatagram, p[0] == Channel.magic else { return nil }
    var difference: UInt8 = 0
    for (a, b) in zip(p[1..<9], Channel.tag(p[9...], keys.receive)) { difference |= a ^ b }
    guard difference == 0 else { return nil }

    let sequence: UInt32 = p.little(at: 9)
    guard sequence > 0, !isOld(sequence) else { return nil }
    var out = Received()
    guard parse(p, into: &out) else { return nil }

    if sequence > newest {
      let shift = sequence - newest
      received = shift > 32 ? 0 : (shift == 32 ? 0 : received << shift) | (newest == 0 ? 0 : 1 << (shift - 1))
      newest = sequence
      newestArrival = arrival
    } else {
      received |= 1 << (newest - sequence - 1)
      out.isNewest = false
    }
    lastArrival = max(lastArrival, arrival)
    acknowledge(low: p.little(at: 13), bits: p.little(at: 15), delay: p[19], arrival: arrival)

    while let m = incoming[nextDelivery], m.missing == 0 {
      out.messages.append(m.parts.flatMap { $0! })
      incoming[nextDelivery] = nil
      nextDelivery &+= 1
    }
    return out
  }

  /// Seen before, or too old to tell.
  private func isOld(_ s: UInt32) -> Bool {
    guard s <= newest else { return false }
    let back = newest - s
    return back == 0 || back > 32 || received >> (back - 1) & 1 == 1
  }

  /// Checks and stores the frames. The packet is authentic, but its sender may still be broken or hostile.
  private mutating func parse(_ p: [UInt8], into out: inout Received) -> Bool {
    var i = Channel.headerSize
    while i < p.count {
      switch p[i] {
      case 1:
        guard i + 7 <= p.count else { return false }
        let id: UInt16 = p.little(at: i + 1), index = Int(p[i + 3]), count = Int(p[i + 4]), size = Int(p.little(at: i + 5) as UInt16)
        i += 7
        guard count > 0, index < count, size <= Channel.fragmentSize, i + size <= p.count, count * Channel.fragmentSize < limits.messageBytes + Channel.fragmentSize else { return false }
        let ahead = id &- nextDelivery
        if ahead < Channel.window {
          var m = incoming[id] ?? Incoming(parts: Array(repeating: nil, count: count), missing: count, bytes: 0)
          guard m.parts.count == count else { return false }
          if m.parts[index] == nil {
            m.parts[index] = Array(p[i..<i + size])
            m.missing -= 1
            m.bytes += size
            guard m.bytes <= limits.messageBytes else { return false }
            incoming[id] = m
          }
        } else if ahead < 0x8000 { return false }   // the peer never sends more than a window ahead
        i += size
      case 2:
        guard i + 3 <= p.count, out.payload == nil else { return false }
        let size = Int(p.little(at: i + 1) as UInt16)
        i += 3
        guard i + size <= p.count else { return false }
        out.payload = Array(p[i..<i + size])
        i += size
      case 3:
        guard i + 2 <= p.count else { return false }
        out.goodbye = p[i + 1]
        i += 2
      default: return false
      }
    }
    return true
  }

  private mutating func acknowledge(low: UInt16, bits: UInt32, delay: UInt8, arrival: Double) {
    let last = nextSequence - 1
    // The full number is the largest one with this low half that was already sent.
    let back = UInt32(UInt16(truncatingIfNeeded: last) &- low)
    guard back < last, back < 256 else { return }
    let top = last - back
    settle(top, delay: delay, arrival: arrival)
    for i in 0..<UInt32(32) where bits >> i & 1 == 1 && top > i + 1 { settle(top - 1 - i, delay: nil, arrival: arrival) }
    // Three later packets made it, so this one is lost, not late. Send its contents again at once.
    for i in 3..<UInt32(40) where top > i {
      let slot = Int((top - i) & 255)
      if !sent[slot].settled, sent[slot].sequence == top - i { settleLost(slot) }
    }
    while let m = queue.first, m.missing == 0 { queuedBytes -= m.bytes.count; queue.removeFirst() }
  }

  private mutating func settle(_ sequence: UInt32, delay: UInt8?, arrival: Double) {
    let slot = Int(sequence & 255)
    guard sent[slot].sequence == sequence, !sent[slot].settled else { return }
    sent[slot].settled = true
    packetsSettled += 1
    if let delay, delay < 255 {
      let sample = max(0, arrival - sent[slot].time - Double(delay) / 1000)
      if hasRoundTrip {
        roundTripVariation += (abs(sample - roundTrip) - roundTripVariation) * 0.1
        roundTrip += (sample - roundTrip) * 0.1
      } else { roundTrip = sample; roundTripVariation = sample / 2; hasRoundTrip = true }
    }
    guard let head = queue.first?.id else { return }
    for f in sent[slot].fragments {
      let i = Int(f.message &- head)
      guard i < queue.count, !queue[i].acked[f.index] else { continue }
      queue[i].acked[f.index] = true
      queue[i].missing -= 1
    }
  }

  private mutating func settleLost(_ slot: Int) {
    sent[slot].settled = true
    packetsSettled += 1
    packetsLost += 1
    guard let head = queue.first?.id else { return }
    for f in sent[slot].fragments {
      let i = Int(f.message &- head)
      // Unless it was sent again in the meantime.
      if i < queue.count, !queue[i].acked[f.index], queue[i].sentAt[f.index] <= sent[slot].time { queue[i].sentAt[f.index] = -.infinity }
    }
  }
}

extension [UInt8] {
  mutating func little<T: FixedWidthInteger>(_ v: T) { for i in 0..<T.bitWidth / 8 { append(UInt8(truncatingIfNeeded: v >> T(i * 8))) } }
  /// The caller has checked the length.
  func little<T: FixedWidthInteger>(at i: Int) -> T { (0..<T.bitWidth / 8).reduce(0) { $0 | T(truncatingIfNeeded: self[i + $1]) << T($1 * 8) } }
}
