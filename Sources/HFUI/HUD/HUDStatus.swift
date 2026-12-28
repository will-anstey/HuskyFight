import Foundation
import HFCore
import HFSim
import simd

// The fixed parts: compass, map cluster, health, inventory, ammunition, prompts.

extension HUDLayout {
  var margin: Float { W < 1240 ? 16 : 24 }
  var floor: Float { H - (H < 800 ? 14 : 22) }
  static let slotSize: Float = 60, slotGap: Float = 7
  var slotsLeft: Float { W / 2 - (Self.slotSize * 5 + Self.slotGap * 4) / 2 }

  // MARK: Compass

  func compass(_ p: PlayerState) {
    let half: Float = W < 1240 ? 190 : 236, span: Float = 62, k = half / span, mid: Float = 27
    let heading = degrees(c.camera.yaw)
    band(W / 2 - half - 40, W / 2 + half + 40, 28, 18, density: 0.76, fade: Point(0.30, 0.30))
    var mark = Int((heading - span) / 5) * 5
    let names = [0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"]
    while Float(mark) < heading + span {
      let d = Float(mark) - heading, x = W / 2 + d * k, fade = smoothstep01((1 - abs(d) / span) * 2.4)
      let deg = ((mark % 360) + 360) % 360
      if let n = names[deg] {
        let main = n.count == 1
        put(n, x, mid, main ? 21 : 14, main ? .heavy : .bold, .center, (deg == 0 ? Theme.redBright : main ? Theme.snow : Theme.mist)(fade), shadow: 0.7)
      } else if deg % 15 == 0 {
        put("\(deg)", x, mid, 12, .medium, .center, Theme.mist(0.85 * fade), shadow: 0.7)
      } else {
        l.line(Point(x, mid - 3), Point(x, mid + 3), width: 1.25, color: Theme.frost(0.5 * fade))
      }
      mark += 5
    }
    l.image("fx/triangle", Point(W / 2 - 6, 8), Point(W / 2 + 6, 15), rotation: .pi, tint: Theme.redBright())
    func bearing(_ w: SIMD3<Float>) -> Float { degrees(wrapAngle(atan2(w.x - p.position.x, p.position.z - w.z) - c.camera.yaw)) }
    for box in c.state.containers where box.kind == ContainerState.supplyCrate && !box.opened {
      let d = bearing(box.position)
      if abs(d) < span { icon("icons/crate", Point(W / 2 + d * k, 11), 15, Theme.amber(smoothstep01((1 - abs(d) / span) * 3))) }
    }
    for m in c.marks {
      let d = bearing(m.position)
      if abs(d) < span { flag(Point(W / 2 + d * k, 18), 14, m.ink(smoothstep01((1 - abs(d) / span) * 3))) }
    }

    // The way to safety.
    guard let to = refuge(p), to.metres > 0.5 else { return }
    let d = max(-span, min(span, degrees(wrapAngle(atan2(to.direction.x, -to.direction.y) - c.camera.yaw))))
    let x = W / 2 + d * k, ink = to.outside || c.state.storm.closing ? Theme.amber : Theme.ice, y: Float = 46
    l.image("fx/triangle", Point(x - 6, y - 4.5), Point(x + 6, y + 2.5), tint: ink())
    let label = "\(Int(to.metres.rounded(.up))) m", w = text.width(label, 13, .bold)
    band(x - w / 2 - 40, x + w / 2 + 34, y + 13, 10, density: 0.6)
    flake(Point(x - w / 2 - 4, y + 13), 14, ink(), weight: 0.12)
    put(label, x + 7, y + 13, 13, .bold, .center, ink(), shadow: 0.7)
  }

  func placeTitle() {
    guard let p = place, p.age < 3.6 else { return }
    let a = smoothstep01(p.age / 0.35) * (1 - smoothstep01((p.age - 2.9) / 0.7)), y = H * 0.17
    // Long names get smaller before they get shorter.
    let full = text.width(p.name, 34, .heavy), limit = min(W * 0.5, 760), size: Float = full > limit ? max(23, 34 * limit / full) : 34
    let name = text.fitted(p.name, size, .heavy, limit), w = text.width(name, size, .heavy), slide = 14 * (1 - smoothstep01(p.age / 0.45))
    band(W / 2 - w / 2 - 150, W / 2 + w / 2 + 150, y, 28, a)
    put(name, W / 2, y + slide * 0.4, size, .heavy, .center, Theme.snow(a), shadow: 0.5)
    let line = (w / 2 + 50) * smoothstep01(p.age / 0.6)
    l.image("fx/fade", Point(W / 2 - line, y + 26.5), Point(W / 2 + line, y + 28.5), uvMin: Point(0.45, 0.45), tint: Theme.redBright(a))
  }

  // MARK: Map cluster

  func status(_ p: PlayerState) {
    let R: Float = W < 1240 ? 74 : 86, rim = R + 9
    let o = Point(margin + rim, floor - rim)
    minimap(p, o, R)

    // Storm clock, players left, knockouts.
    let s = c.state, h: Float = 36, bottom = o.y - rim - 12, mid = bottom - h / 2, x0 = o.x - rim, x1 = o.x + rim
    panel(Point(x0, bottom - h), Point(x1, bottom), radius: 9)
    let storm = s.storm, late = storm.closing || (storm.stage > 0 && storm.timer < 10)
    let ink = storm.stage == 0 ? Theme.mist : late ? Theme.amber : Theme.ice, hot = 1 - pulseKnockouts
    let size: Float = R < 80 ? 16 : 18, box = size + 2, spin = Float(c.time.truncatingRemainder(dividingBy: 60)) * 0.8
    let clock = storm.stage == 0 && storm.timer <= 0 ? "–:––" : Self.clock(storm.timer)
    let cells: [(String, Ink, (Point) -> Void)] = [
      (clock, ink, { [self] in flake($0, box, ink(late ? 0.65 + 0.35 * pulse(1.2) : 1), rotation: late ? spin : 0) }),
      ("\(s.aliveCount)", Theme.snow, { [self] in icon("icons/beanie", $0, box + 1, Theme.mist()) }),
      ("\(p.eliminations)", Theme.snow.mixed(Theme.redBright, hot), { [self] in icon("icons/whirl", $0, box + 7 * hot, Theme.redBright(), rotation: hot * 5) }),
    ]
    // The space that the contents leave is shared out evenly around them.
    let widths = cells.map { box + 5 + text.width($0.0, size, .heavy) }, pad = (x1 - x0 - widths.reduce(0, +)) / 6
    var x = x0
    for (i, cell) in cells.enumerated() {
      if i > 0 { l.line(Point(x, mid - 9), Point(x, mid + 9), width: 1, color: Theme.frost(0.18)) }
      cell.2(Point(x + pad + box / 2, mid))
      put(cell.0, x + pad + widths[i], mid, size, .heavy, .right, cell.1())
      x += widths[i] + 2 * pad
    }

    if let place, away < 2, p.mode == .grounded || p.mode == .airborne {
      // "Building · Room" takes two lines, so that neither is cut off.
      let parts = place.name.split(separator: " · ", maxSplits: 1).map(String.init), y = bottom - h - 18, a = 1 - smoothstep01((away - 1.4) / 0.6)
      let name = text.fitted(parts.last ?? place.name, 14, .bold, 220), house = parts.count > 1 ? text.fitted(parts[0], 12, .medium, 240) : nil
      let wide = max(text.width(name, 14, .bold), house.map { text.width($0, 12, .medium) } ?? 0), mid = house == nil ? y : y - 8
      let plate = max(120, wide + 78)
      band(x0, x0 + plate, mid, house == nil ? 12 : 20, a, density: 0.66, fade: Point(0.01, min(0.45, 50 / plate)))
      icon("icons/pin", Point(x0 + 13, mid), 15, Theme.redBright(a))
      if let house { put(house, x0 + 25, y - 16, 12, .medium, .left, Theme.mist(a), shadow: 0.6) }
      put(name, x0 + 25, y, 14, .bold, .left, Theme.snow(a), shadow: 0.6)
    }
  }

  // MARK: Health, inventory, ammunition

  func console(_ p: PlayerState) {
    vitals(p)
    inventory(p)
    ammunition(p)
  }

  private func vitals(_ p: PlayerState) {
    let h = Self.slotSize, w: Float = W < 1240 ? 206 : 240
    let b = Point(slotsLeft - 10, floor), a = b - Point(w, h)
    let low = p.health <= 30, beat = low ? pulse(1.5) : 0
    let ink = low ? Theme.redBright : Theme.snow
    panel(a, b, line: low || hurt > 0 ? Theme.frost.mixed(Theme.redBright, max(hurt, 0.4 + 0.6 * beat))(0.17 + 0.6 * max(hurt, beat)) : nil)
    let number = "\(Int(max(p.health > 0 ? 1 : 0, health).rounded()))"
    let pop = 1 + 0.10 * hurt
    put(number, a.x + 39, a.y + h / 2, 34 * pop, .heavy, .center, ink.mixed(Theme.redBright, hurt)())

    let x0 = a.x + 74, x1 = b.x - 14
    // Armour: four plates of 25.
    let plates = 4, gap: Float = 3, top = a.y + 14, ph: Float = 9, value = Int(armor.rounded())
    let room = x1 - x0 - (value > 0 ? 30 : 0), pw = (room - gap * Float(plates - 1)) / Float(plates)
    for i in 0..<plates {
      let x = x0 + Float(i) * (pw + gap), fill = saturate((armor - Float(i) * 25) / 25)
      slant(Point(x, top), Point(x + pw, top + ph), Theme.frost(0.15))
      if fill > 0 { slant(Point(x, top), Point(x + pw * fill, top + ph), Theme.ice()) }
    }
    if value > 0 { put("\(value)", x1, top + ph / 2, 16, .heavy, .right, Theme.ice()) }
    // Health, with the part that was just lost.
    let y = a.y + 30, hh: Float = 17, full = x1 - x0
    slant(Point(x0, y), Point(x1, y + hh), Theme.frost(0.13))
    if healthTrail > health + 0.3 { slant(Point(x0, y), Point(x0 + full * healthTrail / 100, y + hh), Theme.redBright(0.9)) }
    if health > 0.2 { slant(Point(x0, y), Point(x0 + full * health / 100, y + hh), low ? Theme.redBright.mixed(Theme.snow, 0.25 * beat)() : Theme.snow()) }
  }

  private func inventory(_ p: PlayerState) {
    for i in 0..<PlayerState.slotCount {
      let item = p.slots[i], up = lift[i], size = Self.slotSize + 8 * up
      let mid = slotsLeft + Self.slotSize / 2 + Float(i) * (Self.slotSize + Self.slotGap)
      let b = Point(mid + size / 2, floor), a = b - Point(size, size)
      if item.isEmpty {
        l.rect(a, b, radius: 10, color: Theme.glass(0.46), bottom: Theme.glass(0.56), border: 1, borderColor: Theme.frost.mixed(Theme.snow, up)(0.16 + 0.64 * up))
      } else {
        let ink = item.rarity.ink
        l.image("fx/shadow", a + Point(0, 2), b + Point(0, 4), uvMin: Point(7, 0), radius: 10, tint: Theme.night(0.32))
        l.rect(a, b, radius: 10, color: Theme.glassTop(0.82), bottom: Theme.glass.mixed(ink, 0.46)(0.9), border: up > 0.5 ? 2 : 1, borderColor: ink.mixed(Theme.snow, 0.75 * up)(0.42 + 0.58 * up))
        icon(item.kind.icon, Point(mid, a.y + size * 0.47), size * 0.80, Theme.snow(1))
        years(item.rarity, Point(a.x + 8, b.y - 7.5), Point(b.x - 8, b.y - 4.5))
        let count = item.kind.isWeapon ? (WeaponFacts(item).map { $0.ammo == .none ? nil : item.loaded } ?? nil) : item.count > 1 ? item.count : nil
        if let count { put("\(count)", b.x - 6, b.y - 18, 17, .heavy, .right, item.kind.isWeapon && count == 0 ? Theme.redBright() : Theme.snow(), shadow: 1) }
      }
      put("\(binding([.slot1, .slot2, .slot3, .slot4, .slot5][i]))", a.x + 7, a.y + 11, 12, .bold, .left, (up > 0.5 ? Theme.snow : Theme.mist)(item.isEmpty ? 0.65 : 0.95), shadow: item.isEmpty ? 0 : 0.6)
    }
    // Name of what was just drawn.
    let t = itemName
    if t.kind != .none, t.age < 2.2 {
      let a = smoothstep01(t.age / 0.12) * (1 - smoothstep01((t.age - 1.7) / 0.5)), item = p.activeItem
      let name = t.kind.title, size: Float = 18, y = floor - Self.slotSize - 8 - 21
      let year = item.rarity.title.uppercased(), w = text.width(name, size, .heavy) + 9 + text.width(year, 11, .bold), x = W / 2 - w / 2
      band(x - 60, x + w + 60, y, 14, a, density: 0.66)
      put(name, x, y, size, .heavy, .left, Theme.snow(a), shadow: 0.5)
      put(year, x + w, y + 0.5, 11, .bold, .right, item.rarity.ink(a), shadow: 0.5)
    }
  }

  /// Class year as one to five lit stripes, so that it does not depend on colour alone.
  func years(_ r: Rarity, _ a: Point, _ b: Point, alpha: Float = 1) {
    let gap: Float = 2.5, w = (b.x - a.x - gap * 4) / 5
    for i in 0..<5 {
      let x = a.x + Float(i) * (w + gap)
      l.rect(Point(x, a.y), Point(x + w, b.y), radius: 1.5, color: i <= Int(r.rawValue) ? r.ink(alpha) : Theme.frost(0.16 * alpha))
    }
  }

  private func ammunition(_ p: PlayerState) {
    let item = p.activeItem, h = Self.slotSize, w: Float = W < 1240 ? 168 : 190
    let a = Point(W - slotsLeft + 10, floor - h), b = a + Point(w, h)
    guard let f = WeaponFacts(item), f.ammo != .none else {
      guard !item.isEmpty else { return }
      panel(a, b)
      put(text.fitted(item.kind.title, 17, .heavy, w - 28), a.x + 14, a.y + 21, 17, .heavy, .left, Theme.snow())
      if item.kind.isHealing || item.kind.isArmor || item.kind.isThrowable {
        icon("icons/mouse_left", Point(a.x + 22, a.y + 43), 20, Theme.mist())
        put(item.kind.isThrowable ? "Throw" : "Hold to use", a.x + 36, a.y + 43, 13, .medium, .left, Theme.mist())
      } else { put(text.fitted(item.kind.hint, 13, .medium, w - 28), a.x + 14, a.y + 43, 13, .medium, .left, Theme.mist()) }
      return
    }
    let reserve = p.reserve[Int(f.ammo.rawValue) - 50], low = item.loaded * 4 <= f.magazine, out = item.loaded == 0
    let ink = out ? Theme.redBright : low ? Theme.amber : Theme.snow
    panel(a, b, line: out ? Theme.redBright(0.4 + 0.4 * pulse(1.5)) : nil)
    let big = "\(item.loaded)", bw = text.width(big, 36, .heavy)
    put(big, a.x + 14, a.y + 30, 36, .heavy, .left, ink())
    put("/ \(reserve)", a.x + 14 + bw + 7, a.y + 35, 19, .heavy, .left, (reserve == 0 ? Theme.redBright : Theme.mist)())
    icon(f.ammo.icon, Point(b.x - 28, a.y + 28), 36, Theme.snow())
    // One notch per round, or a bar for large magazines.
    let x0 = a.x + 14, x1 = b.x - 14, y = b.y - 9
    if f.magazine <= 12 {
      let g: Float = 3, nw = (x1 - x0 - g * Float(f.magazine - 1)) / Float(f.magazine)
      for i in 0..<f.magazine { let x = x0 + Float(i) * (nw + g); l.rect(Point(x, y), Point(x + nw, y + 3), radius: 1.5, color: i < item.loaded ? ink() : Theme.frost(0.16)) }
    } else {
      l.rect(Point(x0, y), Point(x1, y + 3), radius: 1.5, color: Theme.frost(0.16))
      let part = saturate(Float(item.loaded) / Float(max(1, f.magazine)))
      if part > 0 { l.rect(Point(x0, y), Point(x0 + (x1 - x0) * part, y + 3), radius: 1.5, color: ink()) }
    }
  }

  func pickupToasts() {
    let right = min(W - margin, W - slotsLeft + 10 + (W < 1240 ? 168 : 190))
    var y = floor - Self.slotSize - 30
    for t in toasts {
      let a = smoothstep01(t.age / 0.14) * (1 - smoothstep01((t.age - 2.4) / 0.6)), s = t.stack
      let label = s.kind.isAmmo || s.count > 1 ? "+\(s.count) \(s.kind.title)" : s.kind.title
      let w = text.width(label, 14, .bold) + 44, x = right + 16 * (1 - smoothstep01(t.age / 0.18))
      band(x - w - 44, x, y, 14, a, fade: Point(0.4, 0.01))
      l.rect(Point(x - 3, y - 14), Point(x, y + 14), color: (s.kind.isAmmo ? Theme.frost : s.rarity.ink)(a))
      icon(s.kind.icon, Point(x - 22, y), 25, Theme.snow(a))
      put(label, x - 40, y, 14, .bold, .right, Theme.snow(a))
      y -= 32
    }
  }

  // MARK: Prompts

  func prompt(_ p: PlayerState) {
    guard let what = c.interaction, p.id == c.localID || c.localID == c.viewedID else { return }
    let a = smoothstep01(promptAge / 0.12)
    switch what {
    case let .item(stack, replacing): itemCard(stack, replacing, a)
    case let .container(kind):
      let label = switch kind { case .bin: "Search the bin"; case .locker: "Open the locker"; case .vending: "Shake the vending machine"; case .bed: "Search under bed"; case .floor: "Search" }
      action(binding(.interact), label, a)
    case .supplyCrate: action(binding(.interact), "Open the supply crate", a, Theme.amber)
    case let .door(open): action(binding(.interact), open ? "Close the door" : "Open the door", a)
    case .leaveAirship:
      big(binding(.jump), "Jump", a)
      hint("Scroll to zoom", W / 2, H * 0.74 + 48, a)
    case .openGlider: big(binding(.jump), "Open the glider", a)
    case let .callElevator(called): action(binding(.interact), called ? "The elevator is coming" : "Call the elevator", a, called ? Theme.mist : Theme.snow)
    case let .rideElevator(stops, current, next, marked):
      if let marked { floors(stops, current, marked, a) } else {
        action(binding(.interact), "Ride to floor \(stops[next])", a)
        if stops.count > 2 { hint("Hold for other floors", W / 2 + 78 + text.width("Hold for other floors", 13, .medium) / 2 + 11, H / 2 + 102, a) }
      }
    }
  }

  /// The buttons of a cab, from the bottom to the top as in a real one.
  private func floors(_ stops: [String], _ current: Int, _ marked: Int, _ a: Float) {
    let columns = stops.count > 8 ? 2 : 1, rows = (stops.count + columns - 1) / columns, cell: Float = min(40, (H * 0.6) / Float(rows)), pad: Float = 14
    let w = Float(columns) * 58 + 2 * pad, h = Float(rows) * cell + 2 * pad + 26, x = W / 2 + 78, y = H / 2 - h / 2
    panel(Point(x, y), Point(x + w, y + h), radius: 12, alpha: a)
    put("FLOOR", x + w / 2, y + pad + 5, 11, .bold, .center, Theme.mist(a))
    for (i, name) in stops.enumerated() {
      let m = Point(x + pad + Float(i % columns) * 58 + 29, y + h - pad - (Float(i / columns) + 0.5) * cell), half = Point(24, cell / 2 - 3)
      if i == marked { slant(m - half, m + half, Theme.red(a)) } else { slant(m - half, m + half, Theme.frost((i == current ? 0.3 : 0.12) * a)) }
      put(name, m.x, m.y, 17, .heavy, .center, (i == marked || i == current ? Theme.snow : Theme.mist)(a))
    }
    put("Number or wheel, then let go", x, y + h + 16, 13, .medium, .left, Theme.mist(a))
  }

  private func action(_ k: String, _ label: String, _ a: Float, _ ink: Ink = Theme.snow) {
    let kw = keyWidth(k), w = kw + 34 + text.width(label, 16, .bold), x = W / 2 + 78, y = H / 2 + 62
    panel(Point(x, y - 21), Point(x + w, y + 21), alpha: a)
    key(k, x + 9, y, alpha: a)
    put(label, x + 9 + kw + 11, y, 16, .bold, .left, ink(a))
  }

  /// A small line below a prompt, readable over a bright campus too.
  private func hint(_ label: String, _ middle: Float, _ y: Float, _ a: Float) {
    let w = text.width(label, 13, .medium) / 2 + 11
    panel(Point(middle - w, y - 12), Point(middle + w, y + 12), radius: 12, alpha: a, density: 0.62)
    put(label, middle, y, 13, .medium, .center, Theme.snow(0.92 * a))
  }

  /// Which number plays which emote, while the emote key is held.
  func emotePicker() {
    guard emotes > 0.02 else { return }
    let list = [("Wave", GameAction.slot1), ("Dance", .slot2), ("Howl", .slot3)], size: Float = 16
    let parts = list.map { (title: $0.0, key: binding($0.1), width: keyWidth(binding($0.1)) + 9 + text.width($0.0, size, .bold)) }
    let w = parts.reduce(Float(0)) { $0 + $1.width } + 26 * Float(parts.count - 1) + 36, y = floor - Self.slotSize - 72 + 8 * (1 - emotes)
    panel(Point(W / 2 - w / 2, y - 22), Point(W / 2 + w / 2, y + 22), radius: 12, alpha: emotes)
    var x = W / 2 - w / 2 + 18
    for p in parts {
      let kw = key(p.key, x, y, alpha: emotes)
      put(p.title, x + kw + 9, y, size, .bold, .left, Theme.snow(emotes))
      x += p.width + 26
    }
  }

  /// For the moments that need one key, in the middle of the screen.
  func big(_ k: String, _ label: String, _ a: Float) {
    let h: Float = 34, kw = keyWidth(k, height: h), tw = text.width(label, 24, .heavy), w = kw + tw + 44, y = H * 0.74
    let bob = 2 * pulse(0.9)
    panel(Point(W / 2 - w / 2, y - 28), Point(W / 2 + w / 2, y + 28), radius: 14, alpha: a, line: Theme.redBright(0.5 * a))
    key(k, W / 2 - w / 2 + 14, y - bob + 1, height: h, alpha: a)
    put(label, W / 2 - w / 2 + 14 + kw + 14, y, 24, .heavy, .left, Theme.snow(a))
  }

  private func itemCard(_ s: ItemStack, _ old: ItemStack?, _ a: Float) {
    let k = binding(.interact), facts = WeaponFacts(s), replacing = old
    let w: Float = 272, x = W / 2 + 78, pad: Float = 14
    // Compared with what would be dropped, otherwise with what is in the hands.
    let before = facts == nil ? nil : (old ?? viewed?.activeItem).flatMap { WeaponFacts($0) }
    let effect: String? = s.kind.isAmmo ? viewed.map { "You carry \($0.reserve[Int(s.kind.rawValue) - 50]) of \(s.kind.limit)" } : s.kind.effect
    let h: Float = 78 + (facts != nil ? 74 : 0) + (effect != nil ? 28 : 0) + (replacing != nil ? 36 : 0)
    let y = min(H / 2 + 30, floor - 96 - h)
    let ink = s.kind.isAmmo ? Theme.frost : s.rarity.ink
    l.image("fx/shadow", Point(x, y + 2), Point(x + w, y + h + 4), uvMin: Point(7, 0), radius: 12, tint: Theme.night(0.34 * a))
    l.rect(Point(x, y), Point(x + w, y + h), radius: 12, color: Theme.glassTop.mixed(ink, 0.13)(0.88 * a), bottom: Theme.glass(0.92 * a), border: 1, borderColor: ink(0.5 * a))
    icon(s.kind.icon, Point(x + w - 42, y + 40), 62, Theme.snow(a))
    let year = s.kind.isAmmo ? "AMMO" : s.rarity.title.uppercased()
    put(year, x + pad, y + 18, 11, .bold, .left, ink(a))
    let title = s.count > 1 ? "\(s.count) × \(s.kind.title)" : s.kind.title
    put(text.fitted(title, 21, .heavy, w - 92), x + pad, y + 36, 21, .heavy, .left, Theme.snow(a))
    key(k, x + pad, y + 60, height: 22, alpha: a)
    put(replacing != nil ? "Swap" : "Pick up", x + pad + keyWidth(k, height: 22) + 8, y + 60, 14, .bold, .left, Theme.snow(a))
    var ty = y + 78
    if let f = facts {
      l.image("fx/fade", Point(x + pad, ty), Point(x + w - pad, ty + 1), uvMin: Point(0.02, 0.5), tint: Theme.frost(0.3 * a))
      ty += 15
      func bar(_ label: String, _ v: Float, _ o: Float?, _ most: Float) {
        put(label, x + pad, ty, 13, .medium, .left, Theme.mist(a))
        let x0 = x + 84, x1 = x + w - pad - 26, n = saturate(v / most), m = o.map { saturate($0 / most) }, full = x1 - x0
        slant(Point(x0, ty - 3.5), Point(x1, ty + 3.5), Theme.frost(0.14 * a))
        slant(Point(x0, ty - 3.5), Point(x0 + full * n, ty + 3.5), Theme.snow(a))
        if let m, abs(m - n) > 0.015 {
          let better = n > m, lo = min(m, n), hi = max(m, n)
          slant(Point(x0 + full * lo, ty - 3.5), Point(x0 + full * hi, ty + 3.5), (better ? Rarity.sophomore.ink : Theme.redBright)(a))
          l.image("fx/triangle", Point(x + w - pad - 13, ty - 4.5), Point(x + w - pad, ty + 4.5), rotation: better ? 0 : .pi, tint: (better ? Rarity.sophomore.ink : Theme.redBright)(a))
        }
        ty += 19
      }
      let top = WeaponFacts.best
      bar("Damage", f.damage, before?.damage, top.damage)
      bar("Speed", f.perSecond, before?.perSecond, top.perSecond)
      bar("Range", sqrt(f.range), before.map { sqrt($0.range) }, sqrt(top.range))
      ty = y + 78 + 74
    }
    if let effect {
      l.image("fx/fade", Point(x + pad, ty), Point(x + w - pad, ty + 1), uvMin: Point(0.02, 0.5), tint: Theme.frost(0.3 * a))
      put(text.fitted(effect, 13, .medium, w - 2 * pad), x + pad, ty + 14, 13, .medium, .left, Theme.mist(a))
      ty += 28
    }
    if let replacing {
      l.image("fx/fade", Point(x + pad, ty), Point(x + w - pad, ty + 1), uvMin: Point(0.02, 0.5), tint: Theme.frost(0.3 * a))
      let label = "Drops ", lw = text.width(label, 13, .medium)
      put(label, x + pad, ty + 18, 13, .medium, .left, Theme.mist(a))
      put(text.fitted("\(replacing.rarity.title) \(replacing.kind.title)", 13, .bold, w - 2 * pad - lw), x + pad + lw + 3, ty + 18, 13, .bold, .left, replacing.rarity.ink(a))
    }
  }
}
