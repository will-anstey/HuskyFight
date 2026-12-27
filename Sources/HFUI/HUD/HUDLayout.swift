import Foundation
import HFCore
import HFSim
import simd

typealias Point = SIMD2<Float>
typealias RGBA = SIMD4<Float>

/// Turns a HUDContext into a draw list. It only keeps short-lived animation state (fades, the elimination feed, hit
/// markers), so it can be reset at any time. Use one instance per game, on the thread that builds frames:
///
///     hud.draw(context, into: &frame.hud)
///
/// Coordinates are points of `HUDDrawList.size`. That is the window size divided by the interface scale, which grows
/// with the window and with the player's HUD size setting.
public final class HUDLayout {
  let text = HUDText()
  var l = HUDDrawList()
  var c: HUDContext!
  /// Logical size of the canvas, and window points per canvas point.
  var W: Float = 1512, H: Float = 982, scale: Float = 1
  var dt: Float = 0
  var viewed: PlayerState?

  // Animation state
  struct Hit { var age: Float = 0; var kind: Kind; enum Kind { case body, head, armor, knockout } }
  struct Number { var target: PlayerID; var position: SIMD3<Float>; var amount: Float; var age: Float; var head: Bool; var armor: Bool; var drift: Float; var broke = false }
  struct Threat { var source: PlayerID; var from: SIMD3<Float>; var age: Float; var strength: Float }
  struct FeedLine { var killer: String?; var middle: String; var victim: String; var end: String; var icon: ItemKind; var mine: Bool; var lost: Bool; var age: Float = 0 }
  struct Toast { var stack: ItemStack; var age: Float = 0 }
  var hits: [Hit] = []
  var numbers: [Number] = []
  var threats: [Threat] = []
  var feed: [FeedLine] = []
  var toasts: [Toast] = []
  var notice: (text: String, name: String, age: Float)?
  var place: (name: String, age: Float)?
  /// Seconds since the viewed player left that place for somewhere without a name.
  var away: Float = 0
  /// Match news that has no place of its own, for now supply crates.
  var news: (text: String, icon: String, age: Float)?
  var health: Float = 100, healthTrail: Float = 100, armor: Float = 0, trailHold: Float = 0
  var hurt: Float = 0
  var lift = [Float](repeating: 0, count: PlayerState.slotCount)
  var gap: Float = 4
  var mapOpen: Float = 0, boardOpen: Float = 0, ending: Float = 0, stormAlert: Float = 0, itemName: (kind: ItemKind, age: Float) = (.none, 10)
  var promptAge: Float = 0, emotes: Float = 0
  var minimapRange: Float = 110
  private var lastViewed = PlayerID.none
  private var knockoutPulse: Float = 1
  private var lastKnockouts = 0
  var pulseKnockouts: Float { knockoutPulse }

  public init() {}

  /// Drops all animation state, for a new match.
  public func reset() {
    hits = []; numbers = []; threats = []; feed = []; toasts = []; notice = nil; place = nil; news = nil
    mapOpen = 0; boardOpen = 0; ending = 0; stormAlert = 0; hurt = 0; lastViewed = .none
  }

  public func draw(_ context: HUDContext) -> HUDDrawList {
    var out = HUDDrawList()
    draw(context, into: &out)
    return out
  }

  public func draw(_ context: HUDContext, into out: inout HUDDrawList) {
    // The list swaps places with the caller's, so that its storage is reused from frame to frame.
    swap(&l, &out)
    l.commands.removeAll(keepingCapacity: true)
    c = context
    dt = min(max(context.deltaTime, 0), 0.1)
    setCanvas(context.size, context.settings)
    viewed = context.state.player(context.viewedID)
    advance()
    compose()
    viewed = nil
    c = nil
    swap(&l, &out)
  }

  private func setCanvas(_ size: Point, _ settings: GameSettings) {
    let fit = min(size.x / 1512, size.y / 945)
    let wanted = (fit < 1 ? max(0.74, fit) : pow(fit, 0.7)) * min(max(settings.hudScale, 0.7), 1.4)
    // Nothing overlaps on a canvas of at least this size, however large the player sets the HUD.
    scale = max(0.4, min(wanted, size.x / 1180, size.y / 690))
    l.size = size / scale
    W = l.size.x
    H = l.size.y
  }

  /// A list with the usual letters in the usual sizes. Preparing it once while the game loads, and after the window
  /// changed its size, spares the first frames of a match the rasterising. It is never drawn:
  ///
  ///     renderer.hud.prepare(hud.warmUp(size: size, settings: settings), width: w, height: h)
  public func warmUp(size: SIMD2<Float>, settings: GameSettings) -> HUDDrawList {
    setCanvas(size, settings)
    let digits = "0123456789:/+−.", letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz’-…"
    var out = HUDDrawList()
    out.size = l.size
    var y: Float = 0
    func add(_ s: String, _ font: HUDFont, _ sizes: [Float], shadow: Float) {
      for z in sizes {
        for shift in [Float(0), 0.25, 0.5, 0.75] { out.text(s, Point(shift / scale, y), size: z, font: font, shadow: shadow) }
        _ = text.width(s, z, font)
        y += 1
      }
    }
    add(digits, .heavy, [15, 16, 17, 18, 19, 21, 26, 34, 36], shadow: 1)
    add(letters, .heavy, [18, 19, 34], shadow: 1)
    add(digits + letters, .bold, [13, 14], shadow: 1)
    add(digits + "NESW", .bold, [12], shadow: 1)
    add(letters, .medium, [13, 14], shadow: 0)
    add(digits, .medium, [12, 13, 14], shadow: 1)
    add("ABCDEFGHIJKLMNOPQRSTUVWXYZ’", .bold, [11, 11.5], shadow: 1)
    return out
  }

  private func compose() {
    mapOpen = approach(mapOpen, c.showMap ? 1 : 0, 9)
    boardOpen = approach(boardOpen, c.showScoreboard && !c.showMap ? 1 : 0, 11)
    let over = c.state.phase == .finished && c.state.winner == c.localID
    let out = c.state.player(c.localID).map { !$0.isAlive } ?? false
    ending = approach(ending, over || out ? 1 : 0, 3)
    let clear = 1 - max(mapOpen, boardOpen)
    // The overlays of the endings need the middle of the screen for themselves.
    let covered = ending > 0.15 && (over || c.viewedID == c.localID || defeatAge < 4.6)
    emotes = approach(emotes, c.showEmotes && !covered ? 1 : 0, 16)

    if let p = viewed, clear > 0.01 {
      let onFoot = p.mode == .grounded || p.mode == .airborne
      if p.isAlive, !covered {
        flags(p)
        damageNumbers()
        threatArcs()
        if onFoot { crosshair(p) }
      }
      if !over { compass(p) }
      status(p)
      if p.isAlive, onFoot, !over { console(p); pickupToasts() }
      if !covered {
        if c.viewedID == c.localID, c.state.phase != .countdown { placeTitle() }
        flight(p)
        banners(p)
        prompt(p)
        emotePicker()
        countdown()
      }
    } else if viewed == nil {
      countdown()
    }
    eliminationFeed()
    if c.settings.showStats { performance() }
    if let p = viewed, !over, c.viewedID != c.localID, clear > 0.01 { spectating(p) }
    if !covered { knockoutNotice() }
    if boardOpen > 0.01 { scoreboard(boardOpen) }
    if mapOpen > 0.01 { campusMap(mapOpen) }
    if ending > 0.01, clear > 0.5 { if over { victory(ending) } else if c.viewedID == c.localID || defeatAge < 5 { defeat(ending) } }
  }

  /// Seconds since the local player was knocked out.
  var defeatAge: Float = 0

  // MARK: Time

  private func advance() {
    let s = c.state
    if lastViewed != c.viewedID {
      lastViewed = c.viewedID
      if let p = viewed { health = p.health; healthTrail = p.health; armor = p.armor; lastKnockouts = p.eliminations }
      threats = []
      hits = []
    }
    for e in c.events { handle(e) }
    if let me = s.player(c.localID), !me.isAlive { defeatAge += dt } else { defeatAge = 0 }

    for i in hits.indices { hits[i].age += dt }
    hits.removeAll { $0.age > ($0.kind == .knockout ? 0.55 : 0.28) }
    for i in numbers.indices { numbers[i].age += dt }
    numbers.removeAll { $0.age > 1.1 }
    for i in threats.indices { threats[i].age += dt }
    threats.removeAll { $0.age > 1.4 }
    for i in feed.indices { feed[i].age += dt }
    feed.removeAll { $0.age > 7 }
    for i in toasts.indices { toasts[i].age += dt }
    toasts.removeAll { $0.age > 3 }
    if notice != nil { notice!.age += dt; if notice!.age > 2.6 { notice = nil } }
    if news != nil { news!.age += dt; if news!.age > 5.5 { news = nil } }
    itemName.age += dt
    hurt = max(0, hurt - dt * 2.2)
    knockoutPulse = min(1, knockoutPulse + dt * 2)

    if let name = c.placeName, !name.isEmpty {
      away = 0
      if place?.name != name { place = (name, 0) } else { place!.age += dt }
    } else if place != nil { place!.age += dt; away += dt }

    guard let p = viewed else { return }
    if p.health < health - 0.5 { trailHold = 0.45 }
    health = approach(health, p.health, p.health < health ? 26 : 9)
    trailHold -= dt
    if healthTrail < health { healthTrail = health } else if trailHold <= 0 { healthTrail = approach(healthTrail, health, 7) }
    armor = approach(armor, p.armor, 16)
    for i in lift.indices { lift[i] = approach(lift[i], Int(p.activeSlot) == i ? 1 : 0, 20) }
    let kind = p.activeItem.kind
    if kind != itemName.kind { itemName = (kind, 0) }
    if p.eliminations > lastKnockouts { knockoutPulse = 0 }
    lastKnockouts = p.eliminations
    promptAge = c.interaction == nil ? 0 : promptAge + dt
    stormAlert = approach(stormAlert, p.isAlive && p.mode == .grounded && outside(p) ? 1 : 0, 6)
    // Metres from the player to the rim of the minimap. Indoors shows more detail, a fast descent less.
    let wanted: Float = p.mode == .skydiving || p.mode == .gliding || p.mode == .aboard ? 230 : 110
    minimapRange = approach(minimapRange, wanted, 3)
  }

  func outside(_ p: PlayerState) -> Bool {
    p.inStorm || (c.state.storm.stage > 0 && simd_distance(Point(p.position.x, p.position.z), c.state.storm.center) > c.state.storm.radius)
  }

  /// Where to go: back into the safe area from outside, otherwise to the next one. nil once there.
  func refuge(_ p: PlayerState) -> (direction: Point, metres: Float, outside: Bool)? {
    let storm = c.state.storm, here = Point(p.position.x, p.position.z)
    guard storm.stage > 0 else { return nil }
    if outside(p) { let d = storm.center - here; return (d, max(0, simd_length(d) - storm.radius), true) }
    let d = storm.nextCenter - here, away = simd_length(d) - storm.nextRadius
    return away > 0 ? (d, away, false) : nil
  }

  private func handle(_ e: GameEvent) {
    let s = c.state
    switch e {
    case let .damage(target, source, amount, armorHit, headshot, position):
      if source == c.viewedID, target != source {
        hits.removeAll { $0.kind != .knockout }
        hits.append(Hit(kind: headshot ? .head : armorHit ? .armor : .body))
        if let i = numbers.lastIndex(where: { $0.target == target && $0.age < 0.5 }) {
          numbers[i].amount += amount
          numbers[i].age = 0
          numbers[i].position = position
          numbers[i].head = numbers[i].head || headshot
        } else {
          numbers.append(Number(target: target, position: position, amount: amount, age: 0, head: headshot, armor: armorHit, drift: Float(numbers.count % 3) - 1))
        }
      }
      if target == c.viewedID {
        hurt = 1
        if source != .none, source != target, let from = s.player(source)?.position {
          if let i = threats.firstIndex(where: { $0.source == source }) {
            threats[i] = Threat(source: source, from: from, age: 0, strength: min(1, threats[i].strength * 0.5 + amount / 40 + 0.35))
          } else { threats.append(Threat(source: source, from: from, age: 0, strength: min(1, amount / 40 + 0.35))) }
        }
      }
    case let .eliminated(player, by, kind, _):
      guard let victim = s.player(player) else { return }
      let seed = Int(player.rawValue) &* 31 &+ Int(by.rawValue)
      let killer = by == .none || by == player ? nil : s.player(by)
      let mine = by == c.localID && killer != nil, lost = player == c.localID
      if let killer {
        let p = EliminationPhrase.make(kind: kind, cause: victim.cause, seed: seed)
        feed.insert(FeedLine(killer: killer.name, middle: p.middle, victim: victim.name, end: p.end, icon: kind, mine: mine, lost: lost), at: 0)
      } else {
        feed.insert(FeedLine(killer: nil, middle: "", victim: victim.name, end: EliminationPhrase.alone(victim.cause, seed: seed), icon: .none, mine: false, lost: lost), at: 0)
      }
      if feed.count > 6 { feed.removeLast(feed.count - 6) }
      if by == c.viewedID, killer != nil, !lost {
        hits.append(Hit(kind: .knockout))
        notice = ("sent on co-op", victim.name, 0)
      }
    case let .pickup(player, stack):
      guard player == c.viewedID else { return }
      if let i = toasts.firstIndex(where: { $0.stack.kind == stack.kind && $0.stack.rarity == stack.rarity && stack.kind.isAmmo }) {
        toasts[i].stack.count += stack.count
        toasts[i].age = min(toasts[i].age, 0.2)
      } else { toasts.insert(Toast(stack: stack), at: 0) }
      if toasts.count > 4 { toasts.removeLast() }
    case let .armorBroken(player):
      if let i = numbers.lastIndex(where: { $0.target == player && $0.age < 0.5 }) { numbers[i].broke = true }
    case let .supplyIncoming(_, position):
      let at = Point(position.x, position.z)
      let near = c.manifest.pois.filter { simd_distance(Point($0.center.x, $0.center.z), at) < max($0.radius, 40) * 1.6 }
        .min { simd_distance(Point($0.center.x, $0.center.z), at) < simd_distance(Point($1.center.x, $1.center.z), at) }
      news = (near.map { "Supply crate coming down near \($0.name)" } ?? "Supply crate coming down", "icons/crate", 0)
    default: break
    }
  }

  func approach(_ a: Float, _ b: Float, _ rate: Float) -> Float {
    let r = a + (b - a) * damp(rate, dt)
    return abs(r - b) < 0.0008 ? b : r
  }

  /// 0 to 1 and back, `rate` times per second.
  func pulse(_ rate: Float) -> Float { 0.5 + 0.5 * sin(Float(c.time.truncatingRemainder(dividingBy: 1000)) * rate * 2 * .pi) }

  // MARK: Painting

  /// Navy glass with a frost hairline.
  func panel(_ a: Point, _ b: Point, radius: Float = 10, alpha: Float = 1, density: Float = 0.80, line: RGBA? = nil) {
    if alpha <= 0.01 { return }
    l.image("fx/shadow", a + Point(0, 2), b + Point(0, 4), uvMin: Point(7, 0), radius: radius, tint: Theme.night(0.32 * alpha))
    l.rect(a, b, radius: radius, color: Theme.glassTop(density * alpha), bottom: Theme.glass(min(1, density + 0.07) * alpha), border: 1, borderColor: line ?? Theme.frost(0.17 * alpha))
    l.image("fx/fade", Point(a.x + radius, a.y), Point(b.x - radius, a.y + 1), uvMin: Point(0.4, 0.4), tint: Theme.frost(0.34 * alpha))
  }

  /// Dark strip that fades out towards both ends, with etched edges. For text that stands on the scene.
  func band(_ x0: Float, _ x1: Float, _ mid: Float, _ half: Float, _ alpha: Float = 1, density: Float = 0.72, fade: Point = Point(0.34, 0.34)) {
    let a = Point(x0, mid - half), b = Point(x1, mid + half)
    l.image("fx/fade", a, b, uvMin: fade, tint: Theme.glass(density * alpha))
    l.image("fx/fade", a, Point(b.x, a.y + 1), uvMin: fade, tint: Theme.frost(0.34 * alpha))
    l.image("fx/fade", Point(a.x, b.y - 1), b, uvMin: fade, tint: Theme.frost(0.15 * alpha))
  }

  /// Text centred vertically on its capitals.
  func put(_ s: String, _ x: Float, _ mid: Float, _ size: Float, _ font: HUDFont = .medium, _ align: HUDAlign = .left, _ color: RGBA, shadow: Float = 0) {
    l.text(s, at(x, mid, size), size: size, font: font, align: align, color: color, shadow: shadow)
  }

  func at(_ x: Float, _ mid: Float, _ size: Float) -> Point { Point(x, mid - size * 0.61449) }

  func icon(_ name: String, _ center: Point, _ size: Float, _ tint: RGBA, rotation: Float = 0) {
    l.image(name, center - size / 2, center + size / 2, rotation: rotation, tint: tint)
  }

  func flake(_ center: Point, _ size: Float, _ tint: RGBA, rotation: Float = 0, weight: Float = 0.11) {
    l.image("fx/flake", center - size / 2, center + size / 2, uvMin: Point(weight, 0), rotation: rotation, tint: tint)
  }

  /// Bar with slanted ends. The slant runs through the whole bar, so that parts of it line up. `shade` darkens the lower edge.
  func slant(_ a: Point, _ b: Point, _ color: RGBA, shade: Float = 1) {
    if b.x - a.x < 0.5 { return }
    let lean = (b.y - a.y) * Theme.lean
    l.image("fx/slant", a, Point(max(b.x, a.x + lean + 1), b.y), uvMin: Point(lean, 0), uvMax: Point(1, shade), tint: color)
  }

  /// Key cap or mouse button. Returns its width.
  @discardableResult func key(_ label: String, _ x: Float, _ mid: Float, height h: Float = 26, alpha: Float = 1) -> Float {
    if label == "mouse_left" || label == "mouse_right" {
      icon("icons/" + label, Point(x + h * 0.4, mid), h * 1.02, Theme.snow(alpha))
      return h * 0.8
    }
    let size = h * 0.54, w = max(h, text.width(label, size, .bold) + h * 0.62)
    l.rect(Point(x, mid - h / 2 + 2), Point(x + w, mid + h / 2 + 1), radius: h * 0.24, color: Theme.night(0.75 * alpha))
    l.rect(Point(x, mid - h / 2), Point(x + w, mid + h / 2 - 1.5), radius: h * 0.24, color: Theme.snow(0.97 * alpha), bottom: Ink(0xD5E0EE)(0.97 * alpha))
    put(label, x + w / 2, mid - 0.5, size, .bold, .center, Theme.night(alpha))
    return w
  }

  func keyWidth(_ label: String, height h: Float = 26) -> Float {
    label.hasPrefix("mouse_") ? h * 0.8 : max(h, text.width(label, h * 0.54, .bold) + h * 0.62)
  }

  func binding(_ a: GameAction) -> String { KeyNames.label(c.settings.bindings[a] ?? GameAction.defaults[a] ?? 0) }

  static func clock(_ seconds: Float) -> String {
    let s = max(0, Int(seconds.rounded(.up)))
    return "\(s / 60):\(s % 60 < 10 ? "0" : "")\(s % 60)"
  }
}
