import Foundation
import Metal

/// All work for the GPU goes through here, so that everybody can ask whether it is done.
///
/// Metal 4 does not keep what a command buffer uses, and a program can end while the GPU still works for it. In both cases the GPU runs into
/// memory that is gone and has to be restarted, which stalls every program on this Mac for seconds. So memory is never written over, freed or
/// left behind because enough time or enough frames have passed, but only after the GPU has said that it is done.
final class GPUWork: @unchecked Sendable {
  let queue: any MTL4CommandQueue
  private let event: any MTLSharedEvent
  /// Held while work is handed over, so that it has the same order as its numbers.
  private let order = NSLock()
  private var closed = false
  /// Guards `count`. Reports need only this one, so they can come at any moment.
  private let lock = NSCondition()
  private var count = WorkCount()

  init(_ device: any MTLDevice) throws {
    guard let q = device.makeMTL4CommandQueue(), let e = device.makeSharedEvent() else { throw RenderError.resource("command queue") }
    (queue, event) = (q, e)
    _ = Self.atEnd
    Self.all.withLock { $0.removeAll { $0.work == nil }; $0.append(Weak(work: self)) }
  }

  /// Number of what was handed over last.
  var latest: UInt64 { lock.withLock { count.given } }

  /// Everything up to this number is done. After an error the event may never come, but the report does.
  var done: UInt64 { max(event.signaledValue, lock.withLock { count.done }) }

  /// Hands work over.
  /// - Parameter failed: gets the error if there is one, on a thread of Metal's and before `waitForReports` returns
  /// - Returns: its number, for `wait`. Nil when the program is about to end: then nothing was handed over.
  func commit(_ list: [any MTL4CommandBuffer], failed: @escaping @Sendable (String) -> Void) -> UInt64? {
    order.withLock {
      if closed { return nil }
      let number = lock.withLock { count.give() }, options = MTL4CommitOptions()
      options.addFeedbackHandler { [self] r in
        if let e = r.error { failed("\(e)") }
        lock.withLock { count.finish(number); lock.broadcast() }
      }
      queue.commit(list, options: options)
      queue.signalEvent(event, value: number)
      return number
    }
  }

  /// False when the GPU was not done in time. Then it may still use everything that belongs to this number.
  func wait(for number: UInt64, seconds: Double) -> Bool {
    let end = DispatchTime.now().uptimeNanoseconds + UInt64(seconds * 1e9)
    while done < number {
      let now = DispatchTime.now().uptimeNanoseconds
      if now >= end { return false }
      // In short steps, because of the reports.
      _ = event.wait(untilSignaledValue: number, timeoutMS: min(50, (end - now) / 1_000_000 + 1))
    }
    return true
  }

  /// Waits until everything that was handed over so far is done and Metal has said how it went. False when that was not in time.
  func waitForReports(seconds: Double) -> Bool {
    let end = Date(timeIntervalSinceNow: seconds)
    return lock.withLock {
      let all = count.given
      while count.done < all { if !lock.wait(until: end) { break } }
      return count.done >= all
    }
  }

  // MARK: The end of the program

  private struct Weak { weak var work: GPUWork? }
  private static let all = Locked<[Weak]>([])

  /// Accepts nothing more and waits for the rest.
  private static func closeAll() {
    for w in all.withLock({ $0 }).compactMap(\.work) {
      w.order.withLock { w.closed = true }
      _ = w.waitForReports(seconds: 5)
    }
  }

  /// Lets the program end only when the GPU is through, also when somebody stops it from outside. Nothing helps against `kill -9`.
  private static let atEnd: [any DispatchSourceSignal] = {
    atexit { GPUWork.closeAll() }
    return [SIGTERM, SIGINT, SIGHUP].map { s in
      signal(s, SIG_IGN)
      let d = DispatchSource.makeSignalSource(signal: s, queue: .global(qos: .userInitiated))
      d.setEventHandler { closeAll(); fflush(nil); _exit(128 + s) }
      d.resume()
      return d
    }
  }()
}
