import QuartzCore
import Synchronization

/// Watches when pictures really appear on the display. It says when macOS should get each of them, and when macOS should put the screen together
/// itself.
///
/// There are three drawables, and macOS 27.2 goes about them in two ways, see "How macOS takes the pictures" in docs/ARCHITECTURE.md:
/// - It shows the drawables themselves, all of them in turn. That is quickest, but once pictures wait behind each other this can stay so.
/// - It puts the screen together itself, in a window always, and in full screen when something like a notification lies on top. Then it takes the
///   newest picture that is ready once in every refresh, and the others never appear.
struct PictureQueue {
  /// What became of the latest pictures. Core Animation tells it on a thread of its own.
  private final class Fate: Sendable {
    /// When they were asked for, when they were due, and when they appeared.
    let shown = Mutex<[(called: Double, due: Double, shown: Double)]>([])
    /// When those were asked for that never appeared, and how many there have been since the start.
    let lost = Mutex<(called: [Double], all: Int)>(([], 0))
  }

  private let fate = Fate()
  private var steps: [Double] = [], leads: [Double] = []
  /// The shortest step of this second and of the one before, and when this one began.
  private var quickest = (now: 1.0 / 120, before: 1.0 / 120, since: 0.0)
  private var last = 0.0, size = SIMD2(0, 0)
  /// How many refreshes ahead macOS asks for a picture. A call can come late, so the longest of the last few counts.
  private(set) var ahead = 0.0
  /// Whether macOS should put the screen together itself for the moment.
  private(set) var composed = false
  /// How often pictures queued up, and how often the display slipped. See `isStuck` and `hasSlipped`.
  private(set) var jams = 0, slips = 0
  /// Calls since `composed` changed, after how many of them it changes back, and when the change was.
  private var calls = 0, rest = 0, changed = 0.0
  /// How long the last jam lasted. If the next one comes soon, it lasts twice as long.
  private var jam = PictureQueue.shortest
  /// From when on it can be told how the present way does. If macOS puts the screen together itself and that goes badly, it must not do so
  /// again until `banned`. The next ban lasts for `ban` seconds. See `isPoor`.
  private var judged = 0.0, banned = 0.0, ban = PictureQueue.briefest
  /// How many changes the present slip has taken so far.
  private var tries = 0
  /// For how many more calls pictures are handed over a refresh later, see `handOver`.
  private var cautious = 0

  private static let window = 30, kept = 120, shortest = 240, longest = 120 * 300, calm = 120 * 20, briefest = 20.0

  /// Seconds between two refreshes of the display.
  var period: Double { min(max(steps.min() ?? 1.0 / 120, 1.0 / 240), 1.0 / 30) }

  /// Seconds between two refreshes that the display can do. When macOS slows down for less than a second, this stays as it is.
  var pace: Double { min(max(min(quickest.now, quickest.before), 1.0 / 240), 1.0 / 30) }

  /// Says how fast macOS will ask from now on, so that nothing has to wait until it shows.
  mutating func expect(_ pace: Double) { quickest = (pace, pace, CACurrentMediaTime()) }

  /// How many pictures appear in a second. It can be less than the number of calls.
  var rate: Double {
    fate.shown.withLock { p in
      guard let a = p.first, let b = p.last, b.shown > a.shown else { return 0 }
      return Double(p.count - 1) / (b.shown - a.shown)
    }
  }

  /// Pictures that never appeared, since the start.
  var lost: Int { fate.lost.withLock { $0.all } }

  /// How many refreshes a picture takes from the call to the display at the moment, for the quickest and the slowest one.
  var waits: ClosedRange<Double> {
    let w = fate.shown.withLock { $0.suffix(Self.window).map { $0.shown - $0.called } }, p = period
    return (w.min() ?? 0) / p...(w.max() ?? 0) / p
  }

  /// When macOS should get the picture that is due at this time. Both pictures of a frame are ready at nearly the same moment, and macOS would
  /// take only one of them if it puts the screen together itself. So each has a refresh of its own: 1.5 refreshes after its call lies in the
  /// middle between two moments at which macOS takes one. If it asks only two refreshes ahead, 0.5 after the call is quicker and nearly always
  /// good enough. Where it is not, pictures get lost, and 1.5 it is for the next ten seconds. Never while macOS shows the drawables themselves:
  /// it could not show such a picture in time, and all others would wait behind it.
  func handOver(for target: Double) -> Double { target - (composed && cautious > 0 ? ahead - 1.5 : max(1.5, ahead - 1.5)) * period }

  /// Call this for every refresh, before anything is drawn for it.
  /// - Parameter target: when the picture is meant to be shown
  mutating func follow(_ drawable: any CAMetalDrawable, target: Double) {
    let called = CACurrentMediaTime(), now = SIMD2(drawable.texture.width, drawable.texture.height)
    if now != size {
      (size, jam, tries, cautious, banned, ban) = (now, Self.shortest, 0, 0, 0, Self.briefest)
      // The first seconds in full screen nearly always need it: macOS announces its game mode, and other programs take pictures of the window.
      // For more than a second few pictures appear anyway, because macOS moves the window.
      (composed, calls, rest, changed, judged) = (true, 0, Self.calm, called, called + 1.5)
    }
    if last > 0, target > last {
      steps.append(target - last)
      if steps.count > Self.window { steps.removeFirst() }
      if called - quickest.since > 1 { quickest = (target - last, quickest.now, called) } else { quickest.now = min(quickest.now, target - last) }
    }
    last = target
    leads.append((target - called) / period)
    if leads.count > 8 { leads.removeFirst() }
    ahead = leads.max()!.rounded()
    calls += 1
    if tries > 0, calls > (tries < Self.enough ? 2 * Self.window : Self.calm) { tries = 0 }
    if tries < Self.enough, hasSlipped {
      if tries == 0 { slips += 1 }
      tries += 1
      change(at: called, for: Self.calm)
    } else if composed {
      if calls >= rest {
        ban = Self.briefest
        change(at: called)
      } else if isPoor(at: called) {
        (banned, ban) = (called + ban, min(ban * 2, 80))
        change(at: called)
      }
    } else if called > banned, calls > 2 * Self.window, isStuck {
      jam = calls < Self.calm ? min(jam * 2, Self.longest) : Self.shortest
      jams += 1
      change(at: called, for: jam)
    }
    cautious = max(cautious - 1, 0)
    if cautious == 0, composed, ahead == 2, fate.lost.withLock({ $0.called.count { $0 > called - 0.5 } }) > 3 { cautious = 1200 }
    drawable.addPresentedHandler { [fate] d in
      let shown = d.presentedTime
      // Zero stands for a picture that never appeared.
      if shown > 0 { fate.shown.withLock { $0.append((called, target, shown)); if $0.count > PictureQueue.kept { $0.removeFirst() } } } else {
        fate.lost.withLock { $0.called.append(called); $0.all += 1; if $0.called.count > PictureQueue.window { $0.called.removeFirst() } }
      }
    }
  }

  private mutating func change(at time: Double, for n: Int = 0) {
    composed.toggle()
    (calls, rest, changed, judged) = (0, n, time, time + 0.5)
  }

  /// Whether pictures wait behind each other so long that macOS leaves out refreshes.
  ///
  /// Where macOS shows the drawables themselves, a picture appears two refreshes after its call. One that comes too late makes all others wait
  /// behind it. With three refreshes for each, the three drawables just suffice. But often a drawable is given out before it is free, the GPU has
  /// to wait for it, and the next picture is late as well. So it goes on for as long as it likes.
  ///
  /// Leaving out refreshes does not end it. But when macOS puts the screen together itself, it needs a drawable for only a moment, and nothing
  /// waits. A layer that is not quite opaque is enough for that, see `GameLoop.compose`.
  private var isStuck: Bool {
    guard ahead == 2, steps.count == Self.window, steps.reduce(0, +) > 1.1 * period * Double(steps.count) else { return false }
    let waits = fate.shown.withLock { $0.suffix(Self.window).map { $0.shown - $0.called } }.sorted()
    return waits.count == Self.window && waits[Self.window / 5] > 2.6 * period
  }

  /// Whether far too few pictures appear although macOS puts the screen together itself.
  ///
  /// In a dark room the light of the game makes macOS adapt the brightness of the display nearly all the time, in every refresh. Meanwhile it
  /// puts together only 40 screens a second. If it shows the drawables themselves, 90 pictures appear, even when they queue up.
  private func isPoor(at time: Double) -> Bool {
    let span = 0.4
    if time < judged { return false }
    return Double(fate.shown.withLock { $0.count { $0.shown > time - span } }) < 0.65 * span / period
  }

  /// After how many changes a slip has to be left alone for a while.
  private static let enough = 40

  /// Whether the display shows its pictures in the middle between the refreshes for which macOS asks for them.
  ///
  /// In full screen the built-in display slips by half a refresh about every 100 seconds, and nothing in this program or in the system's log
  /// explains it. macOS goes on calling as before, so every picture comes half a refresh late and only 88 to 107 of them appear in a second, for
  /// a minute or two. Pauses, a new display link or another rate do not help. But with every change between the two ways of showing pictures there
  /// is a good chance that macOS finds its way back. So they take turns until it has.
  private var hasSlipped: Bool {
    if ahead != 2 { return false }
    let p = period, since = changed
    return fate.shown.withLock { list in
      let latest = list.suffix(8)
      return latest.count == 8 && latest.allSatisfy { $0.called > since && abs((($0.shown - $0.due) / p).truncatingRemainder(dividingBy: 1) - 0.5) < 0.2 }
    }
  }
}
