import Testing
@testable import HFRender

/// When memory may be used again. See rule 8 of "GPU safety" in docs/ARCHITECTURE.md.
@Suite struct WorkCountTests {
  /// Five jobs are handed over, and each has something that nobody needs after it.
  private func five() -> (work: WorkCount, kept: Releases<UInt64>) {
    var work = WorkCount(), kept = Releases<UInt64>()
    for _ in 0..<5 { let n = work.give(); kept.keep(n, after: n) }
    return (work, kept)
  }

  @Test func onlyWhatIsDoneIsReleased() {
    var (work, kept) = five()
    for n in [1, 2, 3] as [UInt64] { work.finish(n) }
    let first = kept.take(done: work.done), again = kept.take(done: work.done)
    #expect(first == [1, 2, 3])
    #expect(again.isEmpty)
    for n in [4, 5] as [UInt64] { work.finish(n) }
    let rest = kept.take(done: work.done)
    #expect(rest == [4, 5])
  }

  /// A wait that runs out changes nothing, however often it does.
  @Test func aTimeOutReleasesNothing() {
    var (work, kept) = five()
    for _ in 0..<1000 { let early = kept.take(done: work.done); #expect(early.isEmpty) }
    work.finish(1)
    let first = kept.take(done: work.done)
    #expect(first == [1])
  }

  @Test func reportsMayComeInAnyOrder() {
    var (work, kept) = five()
    for n in [5, 2, 3] as [UInt64] { work.finish(n) }
    #expect(work.done == 0)
    let early = kept.take(done: work.done)
    #expect(early.isEmpty)
    work.finish(1)
    #expect(work.done == 3)
    work.finish(4)
    #expect(work.done == 5)
  }

  /// What is replaced while a frame is encoded still belongs to all three parts of it, and those have no numbers yet.
  @Test func aFrameThatIsBeingEncodedKeepsWhatItUses() {
    var work = WorkCount(), kept = Releases<String>()
    work.finish(work.give())
    kept.keep("old texture", after: nil)
    // Something else is handed over in between, as when a prop is loaded.
    work.finish(work.give())
    let during = kept.take(done: work.done)
    #expect(during.isEmpty)
    let parts = [work.give(), work.give(), work.give()]
    kept.seal(work.given)
    for n in parts.dropLast() { work.finish(n) }
    let early = kept.take(done: work.done)
    #expect(early.isEmpty)
    work.finish(parts[2])
    let late = kept.take(done: work.done)
    #expect(late == ["old texture"])
  }

  /// Things that are done early do not wait for older ones that are not.
  @Test func theOrderOfReleasesDoesNotMatter() {
    var kept = Releases<String>()
    kept.keep("late", after: 9)
    kept.keep("early", after: 2)
    let first = kept.take(done: 4), rest = kept.take(done: 9)
    #expect(first == ["early"])
    #expect(rest == ["late"])
  }

  @Test func afterAnErrorNothingIsReleased() {
    var (work, kept) = five()
    kept.stop()
    for n in 1...5 as ClosedRange<UInt64> { work.finish(n) }
    let all = kept.take(done: work.done)
    #expect(all.isEmpty)
  }

  /// A frame that is left out moves nothing on, so the next attempt waits for the same place.
  @Test func aFrameThatIsLeftOutChangesNothing() {
    var work = WorkCount(), ring = FrameRing(count: 2)
    #expect(ring.blocker == 0)
    for place in [0, 1] {
      #expect(ring.next == place)
      ring.use(place, by: work.give())
      ring.use(place, by: work.give())
      ring.advance()
    }
    // The picture that follows the one in between comes later, and belongs to the same place.
    ring.use(0, by: work.give())
    for _ in 0..<40 { #expect(ring.next == 0 && ring.blocker == 5 && work.done < ring.blocker) }
    for n in 1...4 as ClosedRange<UInt64> { work.finish(n) }
    #expect(work.done < ring.blocker)
    work.finish(5)
    #expect(work.done >= ring.blocker)
    ring.use(0, by: work.give())
    ring.advance()
    #expect(ring.next == 1 && ring.blocker == 4)
  }
}
