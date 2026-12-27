import CryptoKit
import Foundation
import HFCore
import Testing
@testable import HFNet

@Suite struct ChannelTests {
  let up = SymmetricKey(data: [UInt8](repeating: 1, count: 32)), down = SymmetricKey(data: [UInt8](repeating: 2, count: 32))

  func pair(now: Double = 0, limits: Channel.Limits = .init()) -> (Channel, Channel) {
    (Channel(keys: .init(send: up, receive: down), limits: limits, now: now), Channel(keys: .init(send: down, receive: up), limits: limits, now: now))
  }

  /// Both sides send messages of all sizes over a bad network. Everything arrives once and in order.
  @Test(arguments: [LinkConditions(), LinkConditions(latency: 0.08, jitter: 0.03, loss: 0.05, duplication: 0.02), LinkConditions(latency: 0.08, jitter: 0.06, loss: 0.3, duplication: 0.1)])
  func reliableUnder(_ c: LinkConditions) {
    let net = TestNetwork(c, seed: 11), (la, lb) = net.pair()
    var (a, b) = pair(now: net.now), g = SeededRandom(seed: 12)
    var expectA: [[UInt8]] = [], expectB: [[UInt8]] = [], gotA: [[UInt8]] = [], gotB: [[UInt8]] = [], payloads = 0
    let start = net.now
    var finished = 0.0
    var tick = 0
    while tick < 60 * 200 {
      if tick < 60 * 60 {
        // About as much as a busy match: events from the host, now and then something large.
        if tick % 2 == 0 { let m = g.bytes(g.chance(0.01) ? 3000 + g.int(6000) : g.int(300)); a.enqueue(m); expectB.append(m) }
        if tick % 40 == 0 { let m = g.bytes(g.int(100)); b.enqueue(m); expectA.append(m) }
      }
      for d in la.receive() { if let r = a.receive(d.bytes, arrival: d.arrival) { gotA += r.messages } }
      for d in lb.receive() { if let r = b.receive(d.bytes, arrival: d.arrival) { gotB += r.messages; if r.payload != nil { payloads += 1 } } }
      if tick % 2 == 0 {
        repeat {
          let p = a.packet(now: net.now, reliableShare: 700) { room in [UInt8](repeating: 7, count: min(room, 300)) }
          #expect(p.count <= Channel.maxDatagram)
          la.send(p)
        } while a.hasUnsent
      }
      lb.send(b.packet(now: net.now))
      tick += 1
      net.now += 1.0 / 60
      if tick >= 60 * 60, a.isIdle, b.isIdle { finished = net.now - start; break }
    }
    #expect(gotB == expectB && gotA == expectA)
    #expect(finished > 0 && finished < 62.5, "the last message needs a few round trips at most")
    #expect(!a.overflowed && !b.overflowed)
    // The estimate leaves out the time until the next packet, which the peer reports.
    #expect(abs(a.roundTrip - (2 * c.latency + c.jitter)) < 0.02, "round trip \(a.roundTrip)")
    print("channel: \(gotB.count) messages down, \(gotA.count) up in \(String(format: "%.1f", finished)) s, round trip \(Int(a.roundTrip * 1000)) ms, lost \(a.packetsLost) of \(a.packetsSettled)")
  }

  @Test func numbersWrapAround() {
    var (a, b) = pair()
    var next = 0, now = 0.0
    // Enough for the 16-bit parts of packet and message numbers to overflow.
    for i in 0..<70_000 {
      a.enqueue([UInt8(truncatingIfNeeded: i), UInt8(truncatingIfNeeded: i >> 8), UInt8(truncatingIfNeeded: i >> 16)])
      let p = a.packet(now: now)
      if i % 7 != 0, let r = b.receive(p, arrival: now) {
        for m in r.messages { if m != [UInt8(truncatingIfNeeded: next), UInt8(truncatingIfNeeded: next >> 8), UInt8(truncatingIfNeeded: next >> 16)] { Issue.record("message \(next)"); return }; next += 1 }
      }
      _ = a.receive(b.packet(now: now), arrival: now)
      now += 0.016
    }
    #expect(next > 69_900 && !a.overflowed)
  }

  @Test func forgeriesAreRejected() {
    var (a, b) = pair(), g = SeededRandom(seed: 13)
    a.enqueue([1, 2, 3])
    let p = a.packet(now: 0)
    for i in p.indices { for bit in 0..<8 { var q = p; q[i] ^= 1 << UInt8(bit); #expect(b.receive(q, arrival: 0) == nil) } }
    for n in p.indices { #expect(b.receive(Array(p[..<n]), arrival: 0) == nil) }
    for _ in 0..<10_000 { var q = g.bytes(g.int(1300)); if !q.isEmpty { q[0] = Channel.magic }; #expect(b.receive(q, arrival: 0) == nil) }
    // Sent back to its author, and signed by somebody else.
    #expect(a.receive(p, arrival: 0) == nil)
    var stranger = Channel(keys: .init(send: SymmetricKey(size: .bits256), receive: down), now: 0)
    #expect(b.receive(stranger.packet(now: 0), arrival: 0) == nil)
    // The real one arrives once, a copy of it does not.
    #expect(b.receive(p, arrival: 0)?.messages == [[1, 2, 3]])
    #expect(b.receive(p, arrival: 0) == nil)
    for i in 0..<100 { _ = b.receive(a.packet(now: Double(i)), arrival: Double(i)) }
    #expect(b.receive(p, arrival: 200) == nil, "too old")
  }

  /// A peer that has the keys but sends nonsense.
  @Test func hostileFramesAreHarmless() {
    var (_, b) = pair(limits: .init(messageBytes: 4096)), g = SeededRandom(seed: 14), accepted = 0, bytes = 0
    for i in 1...60_000 {
      var p: [UInt8] = [Channel.magic] + [UInt8](repeating: 0, count: 8)
      p.little(UInt32(i + g.int(3)))
      p += g.bytes(7)
      for _ in 0..<g.int(6) {
        switch g.int(4) {
        case 0: p.append(1); p.little(UInt16(truncatingIfNeeded: g.int(200))); p += g.bytes(2); let n = g.int(1100); p.little(UInt16(n)); p += [UInt8](repeating: 1, count: min(n, 300))
        case 1: p.append(1); p.little(UInt16(truncatingIfNeeded: g.int(200))); p += [UInt8(g.int(5)), UInt8(g.int(6))]; let n = g.int(200); p.little(UInt16(n)); p += [UInt8](repeating: 2, count: n)
        case 2: p.append(2); p.little(UInt16(g.int(300))); p += g.bytes(g.int(300))
        default: p += g.bytes(g.int(20))
        }
      }
      if p.count > Channel.maxDatagram { p.removeLast(p.count - Channel.maxDatagram) }
      let tag = Array(HMAC<SHA256>.authenticationCode(for: p[9...], using: up).prefix(8))
      p.replaceSubrange(1..<9, with: tag)
      if let r = b.receive(p, arrival: Double(i) * 0.01) { accepted += 1; for m in r.messages { #expect(m.count <= 4096); bytes += m.count } }
      _ = b.packet(now: Double(i) * 0.01)
    }
    print("hostile packets parsed: \(accepted) of 60000, \(bytes) bytes delivered")
  }

  @Test func silenceOverflows() {
    var (a, _) = pair(limits: .init(queuedBytes: 10_000))
    for i in 0..<200 { a.enqueue([UInt8](repeating: 0, count: 100)); _ = a.packet(now: Double(i)) }
    #expect(a.overflowed && a.backlog <= 10_000)
  }
}
