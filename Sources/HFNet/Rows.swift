import Foundation
import HFCore
import HFSim
import HFWorld
import simd

// The game's state as rows of integers: what is sent, how precisely, and which words change together.
// A new field of PlayerState and friends gets a word here, or an entry in `Rows.hostOnly` if clients have no use for it.
// `everyFieldIsReplicated` in the tests fails until one of the two has happened.

enum PlayerWord: Int, CaseIterable {
  case tick
  case x, y, z, vx, vy, vz, yaw, pitch, step
  case mode, flags, crouch, ground, mantle, mantleLength, emote
  case health, armor, armorKind
  case slot, action, actionEnd, actionLength
  case stack0, count0, loaded0, stack1, count1, loaded1, stack2, count2, loaded2, stack3, count3, loaded3, stack4, count4, loaded4
  case reserve0, reserve1, reserve2, reserve3, reserve4
  case eliminations, damage, placement, eliminatedBy, cause, spectating
}

/// The exact state that prediction starts from. Only sent about the receiver's own player and the one it watches.
enum DetailWord: Int, CaseIterable {
  case tick
  case x, y, z, vx, vy, vz, crouch, stride, step, groundHeight, peakHeight
  case airTime, jumpBuffer, landing, landingSpeed, normalX, normalY, normalZ
  case mantle, mantleLength, fromX, fromY, fromZ, toX, toY, toZ, boost, slow, tumble
  case shoulder, boom, spread, recoilX, recoilY, bloom, viewX, viewY, burstX, burstY
  case motorHeld, weaponHeld, cooldown, burst, sinceShot, triggerBuffer, strike, strikeKind, actionRemaining, actionLength
  case inputTick
}

enum ItemWord: Int, CaseIterable { case tick, stack, count, loaded, x, y, z, yaw, vx, vy, vz }
enum ContainerWord: Int, CaseIterable { case tick, kind, x, y, z, yaw, opened, fallSpeed }
enum ProjectileWord: Int, CaseIterable { case tick, x, y, z, vx, vy, vz, stack, owner, born, burst, bounces, resting }
enum DoorWord: Int, CaseIterable { case tick, angle, target, broken }
enum ElevatorWord: Int, CaseIterable { case tick, from, to, start, opens, shut, calls }
enum GlobalWord: Int, CaseIterable {
  case tick
  case phaseTime, stormTimer
  case phase, phaseDuration, winner
  case centerX, centerZ, radius
  case stage, closing, nextX, nextZ, nextRadius, fromX, fromZ, fromRadius, stormDuration, stormDamage
  case airship, progress, startX, startY, startZ, endX, endY, endZ
}

extension UnsafePointer<Int32> {
  subscript<W: RawRepresentable<Int>>(_ w: W) -> Int32 { self[w.rawValue] }
  subscript<W: RawRepresentable<Int>>(float w: W) -> Float { Float(bitPattern: UInt32(bitPattern: self[w.rawValue])) }
  func centimetres<W: RawRepresentable<Int>>(_ first: W) -> SIMD3<Float> {
    SIMD3(Float(self[first.rawValue]), Float(self[first.rawValue + 1]), Float(self[first.rawValue + 2])) / Quantized.perMetre
  }
  func vector<W: RawRepresentable<Int>>(_ first: W) -> SIMD3<Float> {
    let i = first.rawValue
    return SIMD3(Float(bitPattern: UInt32(bitPattern: self[i])), Float(bitPattern: UInt32(bitPattern: self[i + 1])), Float(bitPattern: UInt32(bitPattern: self[i + 2])))
  }
}

extension UnsafeMutablePointer<Int32> {
  subscript<W: RawRepresentable<Int>>(_ w: W) -> Int32 {
    get { self[w.rawValue] }
    nonmutating set { self[w.rawValue] = newValue }
  }
  func setFloat<W: RawRepresentable<Int>>(_ w: W, _ v: Float) { self[w.rawValue] = Int32(bitPattern: (v.isFinite ? v : 0).bitPattern) }
  func setVector<W: RawRepresentable<Int>>(_ first: W, _ v: SIMD3<Float>) {
    for i in 0..<3 { self[first.rawValue + i] = Int32(bitPattern: (v[i].isFinite ? v[i] : 0).bitPattern) }
  }
  func setPosition<W: RawRepresentable<Int>>(_ first: W, _ p: SIMD3<Float>) {
    self[first.rawValue] = Quantized.position(p.x)
    self[first.rawValue + 1] = Quantized.height(p.y)
    self[first.rawValue + 2] = Quantized.position(p.z)
  }
  func setVelocity<W: RawRepresentable<Int>>(_ first: W, _ v: SIMD3<Float>) { for i in 0..<3 { self[first.rawValue + i] = Quantized.velocity(v[i]) } }
}

enum Rows {
  private static func place(_ bits: Int, rate: PlayerWord) -> Field { Field(bits: bits, near: 4, wide: 9, signed: true, rate: rate.rawValue) }
  private static let speed = Field(bits: Quantized.velocityBits, near: 7, wide: 11, signed: true)
  private static let angle = Field(bits: 16, near: 7, wide: 11, wraps: true)
  private static let number = Field(bits: 32, near: 20, check: .number)
  private static let hundredths = Field(bits: 16, near: 10)
  private static let player = Field(bits: 16)
  /// Tick numbers in quarters, and plain ticks.
  private static let moment = Field(bits: 32, near: 12)

  static let players = Schema(groups: [
    [place(Quantized.horizontalBits, rate: .vx), place(Quantized.verticalBits, rate: .vy), place(Quantized.horizontalBits, rate: .vz),
     speed, speed, speed, angle, angle, Field(bits: 8, near: 4, signed: true)],
    [.choice(3, max: MoveMode.eliminated.rawValue), .flags(8), .amount(8, near: 5), .choice(5, max: UInt8(SurfaceTag.allCases.count - 1)), .amount(8, near: 3), .amount(8, near: 3), .flags(8)],
    [hundredths, hundredths, Field(bits: 6, check: .item)],
    [.amount(8, near: 4), .choice(3, max: WeaponAction.melee.rawValue), moment, .amount(12, near: 6)],
    (0..<5).flatMap { _ in [Field(bits: 9, check: .stack), .amount(14, near: 5), .amount(12, near: 3)] } + (0..<5).map { _ in .amount(14, near: 7) },
    [.amount(8, near: 2), .amount(24, near: 12), .amount(8, near: 4), player, .choice(3, max: EliminationCause.train.rawValue), player],
  ], position: PlayerWord.x.rawValue, rowsPerPage: 8, maxRows: 64)

  static let details = Schema(groups: [
    (DetailWord.x.rawValue...DetailWord.peakHeight.rawValue).map { _ in number },
    (DetailWord.airTime.rawValue...DetailWord.normalZ.rawValue).map { _ in number },
    (DetailWord.mantle.rawValue...DetailWord.tumble.rawValue).map { _ in number },
    (DetailWord.shoulder.rawValue...DetailWord.burstY.rawValue).map { _ in number },
    [Field(bits: 32), Field(bits: 32), number, .amount(16, near: 3), number, number, number, Field(bits: 6, check: .item), number, number],
    [Field(bits: 32, near: 6)],
  ], position: nil, rowsPerPage: 8, maxRows: 64)

  static let items = Schema(groups: [
    [Field(bits: 9, check: .stack), .amount(14, near: 6), .amount(12, near: 6),
     Field(bits: Quantized.horizontalBits, near: 6, wide: 10, signed: true), Field(bits: Quantized.verticalBits, near: 6, wide: 10, signed: true),
     Field(bits: Quantized.horizontalBits, near: 6, wide: 10, signed: true), angle],
    [speed, speed, speed],
  ], position: ItemWord.x.rawValue, rowsPerPage: 64, maxRows: 32768)

  static let containers = Schema(groups: [
    [.flags(8), Field(bits: Quantized.horizontalBits, near: 6, wide: 10, signed: true), Field(bits: Quantized.verticalBits, near: 6, wide: 10, signed: true),
     Field(bits: Quantized.horizontalBits, near: 6, wide: 10, signed: true), angle],
    [.flags(1), speed],
  ], position: ContainerWord.x.rawValue, rowsPerPage: 64, maxRows: 8192)

  static let projectiles = Schema(groups: [
    [Field(bits: Quantized.horizontalBits, near: 5, wide: 10, signed: true, rate: ProjectileWord.vx.rawValue),
     Field(bits: Quantized.verticalBits, near: 5, wide: 10, signed: true, rate: ProjectileWord.vy.rawValue),
     Field(bits: Quantized.horizontalBits, near: 5, wide: 10, signed: true, rate: ProjectileWord.vz.rawValue),
     speed, speed, speed],
    [Field(bits: 9, check: .stack), player, Field(bits: 32), Field(bits: 32), .amount(8, near: 2), .flags(1)],
  ], position: ProjectileWord.x.rawValue, rowsPerPage: 16, maxRows: 2048)

  /// Doors that are closed and whole have no row.
  static let doors = Schema(groups: [[Field(bits: 10, near: 7, signed: true), Field(bits: 10, signed: true)], [.flags(1)]], position: nil, rowsPerPage: 64, maxRows: 16384)
  static let doorScale: Float = 500

  /// Heights and doors of a lift follow from these few numbers. One that has never moved from its lowest stop has no row.
  static let elevators = Schema(groups: [[.flags(5), .flags(5), .amount(32, near: 14), .amount(32, near: 14), .amount(32, near: 14)], [.flags(32)]],
                                position: nil, rowsPerPage: 32, maxRows: 256)

  /// Bits of the number of a pane of glass, and how many may break.
  static let paneBits = 20, maxPanes = 65536

  static let globals = Schema(groups: [
    [number, number],
    [.choice(3, max: MatchPhase.finished.rawValue), number, player],
    [number, number, number],
    [.amount(8, near: 2), .flags(1)] + (GlobalWord.nextX.rawValue...GlobalWord.stormDamage.rawValue).map { _ in number },
    [.flags(1)] + (GlobalWord.progress.rawValue...GlobalWord.endZ.rawValue).map { _ in number },
  ], position: nil, rowsPerPage: 1, maxRows: 1)

  /// Fields that stay on the host, because no client reads them or because they follow from something that it knows.
  static let hostOnly: Set<String> = [
    "PlayerState.skates", "PlayerState.hornPause", "PlayerState.liftTap",
    "PlayerState.lastAttacker", "PlayerState.lastAttackAge", "PlayerState.stormClock", "MotorState.events",
    "Projectile.lastHit", "Projectile.rewind", "DoorState.closeIn",
    "MatchState.nextID", "MatchState.random", "MatchState.supplyTimer",
  ]

  // MARK: Players

  private static func small(_ v: Int, bits: Int) -> Int32 { Int32(min(max(v, 0), 1 << bits - 1)) }

  /// `row` has to hold the previous state of this player, or zeros.
  static func write(_ p: PlayerState, tick: UInt32, to row: UnsafeMutablePointer<Int32>) {
    typealias W = PlayerWord
    row[W.tick] = Int32(bitPattern: tick)
    row.setPosition(W.x, p.position)
    // Whoever is out lies still, whatever they were doing. Otherwise clients would move them on.
    row.setVelocity(W.vx, p.isAlive ? p.velocity : .zero)
    row[W.yaw] = Quantized.angle(p.yaw)
    row[W.pitch] = Quantized.angle(p.pitch)
    row[W.step] = quantized(p.motor.stepOffset, 100, -128...127)
    row[W.mode] = Int32(p.mode.rawValue)
    row[W.flags] = (p.sprinting ? 1 : 0) | (p.aiming ? 2 : 0) | (p.connected ? 4 : 0) | (p.inStorm ? 8 : 0) | (p.motor.jumping ? 16 : 0)
    row[W.crouch] = quantized(p.crouch, 255, 0...255)
    row[W.ground] = Int32(p.ground.rawValue)
    row[W.mantle] = quantized(p.motor.mantle, 60, 0...255)
    row[W.mantleLength] = quantized(p.motor.mantleDuration, 60, 0...255)
    row[W.emote] = Int32(p.emote)
    row[W.health] = quantized(p.health, 100, 0...65535)
    row[W.armor] = quantized(p.armor, 100, 0...65535)
    row[W.armorKind] = Int32(p.armorKind.rawValue)
    row[W.slot] = Int32(p.activeSlot)
    row[W.action] = Int32(p.action.rawValue)
    // As a moment, so that a running action costs nothing. An old moment is as good as none.
    let now = Int32(truncatingIfNeeded: tick) &* 4
    if p.actionRemaining > 0 { row[W.actionEnd] = now &+ quantized(p.actionRemaining, 240, 0...65535) } else if row[W.actionEnd] &- now > 0 { row[W.actionEnd] = now }
    row[W.actionLength] = quantized(p.actionDuration, 240, 0...4095)
    for i in 0..<PlayerState.slotCount {
      let s = i < p.slots.count ? p.slots[i] : .empty, w = W.stack0.rawValue + i * 3
      row[w] = stack(s.kind, s.rarity)
      row[w + 1] = small(s.count, bits: 14)
      row[w + 2] = small(s.loaded, bits: 12)
    }
    for i in 0..<5 { row[W.reserve0.rawValue + i] = i < p.reserve.count ? small(p.reserve[i], bits: 14) : 0 }
    row[W.eliminations] = small(p.eliminations, bits: 8)
    row[W.damage] = quantized(p.damageDealt, 100, 0...16_777_215)
    row[W.placement] = small(p.placement, bits: 8)
    row[W.eliminatedBy] = Int32(p.eliminatedBy.rawValue)
    row[W.cause] = Int32(p.cause.rawValue)
    row[W.spectating] = Int32(p.spectating.rawValue)
  }

  /// Everything but identity and pose, which the caller interpolates. `time` is a moment in ticks.
  static func read(_ row: UnsafePointer<Int32>, time: Double, into p: inout PlayerState) {
    typealias W = PlayerWord
    p.mode = MoveMode(rawValue: UInt8(row[W.mode])) ?? .grounded
    let flags = row[W.flags]
    p.sprinting = flags & 1 != 0
    p.aiming = flags & 2 != 0
    p.connected = flags & 4 != 0
    p.inStorm = flags & 8 != 0
    p.motor.jumping = flags & 16 != 0
    p.ground = SurfaceTag(rawValue: UInt8(row[W.ground])) ?? .concrete
    p.motor.mantleDuration = Float(row[W.mantleLength]) / 60
    p.motor.mantle = max(0, Float(row[W.mantle]) / 60 - Float(max(0, time - Double(UInt32(bitPattern: row[W.tick])))) / 60)
    p.emote = UInt8(row[W.emote])
    p.health = Float(row[W.health]) / 100
    p.armor = Float(row[W.armor]) / 100
    p.armorKind = ItemKind(rawValue: UInt8(row[W.armorKind])) ?? .none
    p.activeSlot = UInt8(row[W.slot])
    p.action = WeaponAction(rawValue: UInt8(row[W.action])) ?? .ready
    p.actionRemaining = max(0, Float(Double(row[W.actionEnd]) / 4 - time) / 60)
    p.actionDuration = Float(row[W.actionLength]) / 240
    for i in 0..<PlayerState.slotCount {
      let w = W.stack0.rawValue + i * 3, s = stack(row[w], count: Int(row[w + 1]), loaded: Int(row[w + 2]))
      if p.slots[i] != s { p.slots[i] = s }
    }
    for i in 0..<5 where p.reserve[i] != Int(row[W.reserve0.rawValue + i]) { p.reserve[i] = Int(row[W.reserve0.rawValue + i]) }
    p.eliminations = Int(row[W.eliminations])
    p.damageDealt = Float(row[W.damage]) / 100
    p.placement = Int(row[W.placement])
    p.eliminatedBy = PlayerID(rawValue: UInt16(row[W.eliminatedBy]))
    p.cause = EliminationCause(rawValue: UInt8(row[W.cause])) ?? .none
    p.spectating = PlayerID(rawValue: UInt16(row[W.spectating]))
  }

  static func readPose(_ row: UnsafePointer<Int32>, into p: inout PlayerState) {
    typealias W = PlayerWord
    p.position = row.centimetres(W.x)
    p.velocity = row.centimetres(W.vx)
    p.yaw = Quantized.angle(row[W.yaw])
    p.pitch = Quantized.angle(row[W.pitch])
    p.crouch = Float(row[W.crouch]) / 255
    p.motor.stepOffset = Float(row[W.step]) / 100
  }

  static func writeDetail(_ p: PlayerState, tick: UInt32, to row: UnsafeMutablePointer<Int32>) {
    typealias W = DetailWord
    row[W.tick] = Int32(bitPattern: tick)
    row.setVector(W.x, p.position)
    row.setVector(W.vx, p.velocity)
    row.setFloat(W.crouch, p.crouch)
    row.setFloat(W.stride, p.motor.stride)
    row.setFloat(W.step, p.motor.stepOffset)
    row.setFloat(W.groundHeight, p.motor.groundHeight)
    row.setFloat(W.peakHeight, p.motor.peakHeight)
    row.setFloat(W.airTime, p.motor.airTime)
    row.setFloat(W.jumpBuffer, p.motor.jumpBuffer)
    row.setFloat(W.landing, p.motor.landing)
    row.setFloat(W.landingSpeed, p.motor.landingSpeed)
    row.setVector(W.normalX, p.motor.groundNormal)
    row.setFloat(W.mantle, p.motor.mantle)
    row.setFloat(W.mantleLength, p.motor.mantleDuration)
    row.setVector(W.fromX, p.motor.mantleFrom)
    row.setVector(W.toX, p.motor.mantleTo)
    row.setFloat(W.boost, p.motor.boost)
    row.setFloat(W.slow, p.motor.slow)
    row.setFloat(W.tumble, p.motor.tumble)
    row.setFloat(W.shoulder, p.motor.shoulder)
    row.setFloat(W.boom, p.motor.boom)
    row.setFloat(W.spread, p.spread)
    row.setFloat(W.recoilX, p.recoil.x)
    row.setFloat(W.recoilY, p.recoil.y)
    row.setFloat(W.bloom, p.weapon.bloom)
    row.setFloat(W.viewX, p.weapon.view.x)
    row.setFloat(W.viewY, p.weapon.view.y)
    row.setFloat(W.burstX, p.weapon.burstAim.x)
    row.setFloat(W.burstY, p.weapon.burstAim.y)
    row[W.motorHeld] = Int32(bitPattern: p.motor.held.rawValue)
    row[W.weaponHeld] = Int32(bitPattern: p.weapon.held.rawValue)
    row.setFloat(W.cooldown, p.weapon.cooldown)
    row[W.burst] = Int32(p.weapon.burst)
    row.setFloat(W.sinceShot, p.weapon.sinceShot)
    row.setFloat(W.triggerBuffer, p.weapon.triggerBuffer)
    row.setFloat(W.strike, p.weapon.strike)
    row[W.strikeKind] = Int32(p.weapon.strikeKind.rawValue)
    row.setFloat(W.actionRemaining, p.actionRemaining)
    row.setFloat(W.actionLength, p.actionDuration)
    row[W.inputTick] = Int32(bitPattern: p.lastInputTick)
  }

  static func readDetail(_ row: UnsafePointer<Int32>, into p: inout PlayerState) {
    typealias W = DetailWord
    p.position = row.vector(W.x)
    p.velocity = row.vector(W.vx)
    p.crouch = row[float: W.crouch]
    p.motor.stride = row[float: W.stride]
    p.motor.stepOffset = row[float: W.step]
    p.motor.groundHeight = row[float: W.groundHeight]
    p.motor.peakHeight = row[float: W.peakHeight]
    p.motor.airTime = row[float: W.airTime]
    p.motor.jumpBuffer = row[float: W.jumpBuffer]
    p.motor.landing = row[float: W.landing]
    p.motor.landingSpeed = row[float: W.landingSpeed]
    p.motor.groundNormal = row.vector(W.normalX)
    p.motor.mantle = row[float: W.mantle]
    p.motor.mantleDuration = row[float: W.mantleLength]
    p.motor.mantleFrom = row.vector(W.fromX)
    p.motor.mantleTo = row.vector(W.toX)
    p.motor.boost = row[float: W.boost]
    p.motor.slow = row[float: W.slow]
    p.motor.tumble = row[float: W.tumble]
    p.motor.shoulder = row[float: W.shoulder]
    p.motor.boom = row[float: W.boom]
    p.spread = row[float: W.spread]
    p.recoil = SIMD2(row[float: W.recoilX], row[float: W.recoilY])
    p.weapon.bloom = row[float: W.bloom]
    p.weapon.view = SIMD2(row[float: W.viewX], row[float: W.viewY])
    p.weapon.burstAim = SIMD2(row[float: W.burstX], row[float: W.burstY])
    p.motor.held = Buttons(rawValue: UInt32(bitPattern: row[W.motorHeld]))
    p.weapon.held = Buttons(rawValue: UInt32(bitPattern: row[W.weaponHeld]))
    p.weapon.cooldown = row[float: W.cooldown]
    p.weapon.burst = UInt16(truncatingIfNeeded: row[W.burst])
    p.weapon.sinceShot = row[float: W.sinceShot]
    p.weapon.triggerBuffer = row[float: W.triggerBuffer]
    p.weapon.strike = row[float: W.strike]
    p.weapon.strikeKind = ItemKind(rawValue: UInt8(row[W.strikeKind])) ?? .none
    p.actionRemaining = row[float: W.actionRemaining]
    p.actionDuration = row[float: W.actionLength]
    p.lastInputTick = UInt32(bitPattern: row[W.inputTick])
  }

  // MARK: Things

  static func stack(_ kind: ItemKind, _ rarity: Rarity) -> Int32 { Int32(kind.rawValue) | Int32(rarity.rawValue) << 6 }
  static func stack(_ word: Int32, count: Int, loaded: Int) -> ItemStack {
    ItemStack(ItemKind(rawValue: UInt8(word & 63)) ?? .none, rarity: Rarity(rawValue: UInt8(word >> 6 & 7)) ?? .freshman, count: count, loaded: loaded)
  }

  static func write(_ i: WorldItem, to row: UnsafeMutablePointer<Int32>) {
    typealias W = ItemWord
    row[W.tick] = 0
    row[W.stack] = stack(i.stack.kind, i.stack.rarity)
    row[W.count] = small(i.stack.count, bits: 14)
    row[W.loaded] = small(i.stack.loaded, bits: 12)
    row.setPosition(W.x, i.position)
    row[W.yaw] = Quantized.angle(i.yaw)
    row.setVelocity(W.vx, i.velocity)
  }

  static func item(_ id: UInt32, _ row: UnsafePointer<Int32>) -> WorldItem {
    typealias W = ItemWord
    var i = WorldItem(id: id, stack: stack(row[W.stack], count: Int(row[W.count]), loaded: Int(row[W.loaded])), position: row.centimetres(W.x))
    i.yaw = Quantized.angle(row[W.yaw])
    i.velocity = row.centimetres(W.vx)
    return i
  }

  static func write(_ c: ContainerState, to row: UnsafeMutablePointer<Int32>) {
    typealias W = ContainerWord
    row[W.tick] = 0
    row[W.kind] = Int32(c.kind)
    row.setPosition(W.x, c.position)
    row[W.yaw] = Quantized.angle(c.yaw)
    row[W.opened] = c.opened ? 1 : 0
    row[W.fallSpeed] = Quantized.velocity(c.fallSpeed)
  }

  static func container(_ id: UInt32, _ row: UnsafePointer<Int32>) -> ContainerState {
    typealias W = ContainerWord
    var c = ContainerState(id: id, kind: UInt8(row[W.kind]), position: row.centimetres(W.x), yaw: Quantized.angle(row[W.yaw]))
    c.opened = row[W.opened] != 0
    c.fallSpeed = Float(row[W.fallSpeed]) / Quantized.perMetre
    return c
  }

  static func write(_ p: Projectile, tick: UInt32, to row: UnsafeMutablePointer<Int32>) {
    typealias W = ProjectileWord
    let now = Int32(bitPattern: tick)
    row[W.tick] = now
    row.setPosition(W.x, p.position)
    row.setVelocity(W.vx, p.velocity)
    row[W.stack] = stack(p.kind, p.rarity)
    row[W.owner] = Int32(p.owner.rawValue)
    row[W.born] = now &- quantized(p.age, 60, 0...1_000_000)
    row[W.burst] = p.fuse > 0 ? now &+ quantized(p.fuse, 60, 0...1_000_000) : 0
    row[W.bounces] = Int32(p.bounces)
    row[W.resting] = p.resting ? 1 : 0
  }

  static func projectile(_ id: UInt32, _ row: UnsafePointer<Int32>, time: Double) -> Projectile {
    typealias W = ProjectileWord
    let velocity = row.centimetres(W.vx), s = stack(row[W.stack], count: 1, loaded: 0)
    let since = Float(time - Double(UInt32(bitPattern: row[W.tick]))) / 60
    var p = Projectile(id: id, kind: s.kind, owner: PlayerID(rawValue: UInt16(row[W.owner])), position: row.centimetres(W.x) + velocity * since, velocity: velocity)
    p.rarity = s.rarity
    p.age = Float(max(0, time - Double(UInt32(bitPattern: row[W.born])))) / 60
    p.fuse = Float(max(0, Double(UInt32(bitPattern: row[W.burst])) - time)) / 60
    p.bounces = UInt8(row[W.bounces])
    p.resting = row[W.resting] != 0
    return p
  }

  static func write(_ d: DoorState, to row: UnsafeMutablePointer<Int32>) {
    row[DoorWord.tick] = 0
    row[DoorWord.angle] = quantized(d.angle, doorScale, -doorScale...doorScale)
    row[DoorWord.target] = quantized(d.target, doorScale, -doorScale...doorScale)
    row[DoorWord.broken] = d.broken ? 1 : 0
  }

  static func read(_ row: UnsafePointer<Int32>, into d: inout DoorState) {
    d.angle = Float(row[DoorWord.angle]) / doorScale
    d.target = Float(row[DoorWord.target]) / doorScale
    d.broken = row[DoorWord.broken] != 0
  }

  static func write(_ e: ElevatorState, to row: UnsafeMutablePointer<Int32>) {
    typealias W = ElevatorWord
    row[W.tick] = 0
    row[W.from] = Int32(min(e.from, 31))
    row[W.to] = Int32(min(e.to, 31))
    row[W.start] = Int32(bitPattern: e.start)
    row[W.opens] = Int32(bitPattern: e.opens)
    row[W.shut] = Int32(bitPattern: e.shut)
    row[W.calls] = Int32(bitPattern: e.calls)
  }

  static func elevator(_ row: UnsafePointer<Int32>) -> ElevatorState {
    typealias W = ElevatorWord
    var e = ElevatorState()
    e.from = UInt8(row[W.from])
    e.to = UInt8(row[W.to])
    e.start = UInt32(bitPattern: row[W.start])
    e.opens = UInt32(bitPattern: row[W.opens])
    e.shut = UInt32(bitPattern: row[W.shut])
    e.calls = UInt32(bitPattern: row[W.calls])
    return e
  }

  // MARK: Everything else

  static func write(_ s: MatchState, to row: UnsafeMutablePointer<Int32>) {
    typealias W = GlobalWord
    row[W.tick] = Int32(bitPattern: s.tick)
    row.setFloat(W.phaseTime, s.phaseTime)
    row.setFloat(W.stormTimer, s.storm.timer)
    row[W.phase] = Int32(s.phase.rawValue)
    row.setFloat(W.phaseDuration, s.phaseDuration)
    row[W.winner] = Int32(s.winner.rawValue)
    row.setFloat(W.centerX, s.storm.center.x)
    row.setFloat(W.centerZ, s.storm.center.y)
    row.setFloat(W.radius, s.storm.radius)
    row[W.stage] = small(s.storm.stage, bits: 8)
    row[W.closing] = s.storm.closing ? 1 : 0
    row.setFloat(W.nextX, s.storm.nextCenter.x)
    row.setFloat(W.nextZ, s.storm.nextCenter.y)
    row.setFloat(W.nextRadius, s.storm.nextRadius)
    row.setFloat(W.fromX, s.storm.fromCenter.x)
    row.setFloat(W.fromZ, s.storm.fromCenter.y)
    row.setFloat(W.fromRadius, s.storm.fromRadius)
    row.setFloat(W.stormDuration, s.storm.duration)
    row.setFloat(W.stormDamage, s.storm.damagePerSecond)
    row[W.airship] = s.airship.active ? 1 : 0
    row.setFloat(W.progress, s.airship.progress)
    row.setVector(W.startX, s.airship.start)
    row.setVector(W.endX, s.airship.end)
  }

  static func readGlobals(_ row: UnsafePointer<Int32>, into s: inout MatchState) {
    typealias W = GlobalWord
    s.phaseTime = row[float: W.phaseTime]
    s.phase = MatchPhase(rawValue: UInt8(row[W.phase])) ?? .playing
    s.phaseDuration = row[float: W.phaseDuration]
    s.winner = PlayerID(rawValue: UInt16(row[W.winner]))
    s.storm.timer = row[float: W.stormTimer]
    s.storm.center = SIMD2(row[float: W.centerX], row[float: W.centerZ])
    s.storm.radius = row[float: W.radius]
    s.storm.stage = Int(row[W.stage])
    s.storm.closing = row[W.closing] != 0
    s.storm.nextCenter = SIMD2(row[float: W.nextX], row[float: W.nextZ])
    s.storm.nextRadius = row[float: W.nextRadius]
    s.storm.fromCenter = SIMD2(row[float: W.fromX], row[float: W.fromZ])
    s.storm.fromRadius = row[float: W.fromRadius]
    s.storm.duration = row[float: W.stormDuration]
    s.storm.damagePerSecond = row[float: W.stormDamage]
    s.airship.active = row[W.airship] != 0
    s.airship.progress = row[float: W.progress]
    s.airship.start = row.vector(W.startX)
    s.airship.end = row.vector(W.endX)
  }
}
