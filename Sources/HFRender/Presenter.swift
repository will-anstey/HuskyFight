import Darwin
import Foundation
import HFCore
import QuartzCore

/// Hands finished pictures to the display at a set time, from a thread of its own.
///
/// macOS takes over what is ready once in every refresh. If two pictures have become ready since the last time, it shows the newer one, and the
/// older one never appears. Both pictures of a frame are ready within a millisecond, so without this all those in between would be lost.
final class Presenter: @unchecked Sendable {
  private struct Job: @unchecked Sendable { let drawable: any CAMetalDrawable; let time: CFTimeInterval }

  private let lock = NSCondition()
  private var jobs: [Job] = []

  init() {
    let t = Thread { [weak self] in Self.keepTime(); while let job = self?.next() { Self.hand(over: job) } }
    t.name = "HuskyFight.presenter"
    t.qualityOfService = .userInteractive
    t.start()
  }

  /// - Parameter time: in the time of `CACurrentMediaTime`. If it has passed, or if the GPU is not done by then, macOS gets the picture as soon
  ///   as possible.
  func present(_ drawable: any CAMetalDrawable, at time: CFTimeInterval) {
    let job = Job(drawable: drawable, time: time)
    lock.withLock { jobs.append(job); lock.signal() }
  }

  private func next() -> Job? {
    lock.withLock {
      while jobs.isEmpty { lock.wait() }
      return jobs.removeFirst()
    }
  }

  private static let ticks: Double = {
    var base = mach_timebase_info_data_t()
    mach_timebase_info(&base)
    return 1e9 * Double(base.denom) / Double(base.numer)
  }()

  private static func hand(over job: Job) {
    autoreleasepool {
      if job.time > CACurrentMediaTime() { mach_wait_until(UInt64(job.time * ticks)) }
      job.drawable.present()
    }
  }

  /// Without this the scheduler wakes the thread one to two milliseconds late, as it does with all threads that only wait for a time.
  private static func keepTime() {
    var policy = thread_time_constraint_policy_data_t(period: UInt32(ticks / 120), computation: UInt32(ticks * 0.0003), constraint: UInt32(ticks * 0.001), preemptible: 1)
    let size = MemoryLayout<thread_time_constraint_policy_data_t>.size / MemoryLayout<integer_t>.size
    let result = withUnsafeMutablePointer(to: &policy) {
      $0.withMemoryRebound(to: integer_t.self, capacity: size) { thread_policy_set(pthread_mach_thread_np(pthread_self()), thread_policy_flavor_t(THREAD_TIME_CONSTRAINT_POLICY), $0, mach_msg_type_number_t(size)) }
    }
    if result != KERN_SUCCESS { log.error("pictures may be handed over late: \(result)") }
  }
}
