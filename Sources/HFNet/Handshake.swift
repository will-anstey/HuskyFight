import CryptoKit
import Foundation

/// Packets that are exchanged before there is a session.
///
///     client                              host
///     hello (salt, campus)       ->
///                                <-       challenge (cookie), or deny
///     join (cookie, key, name)   ->
///                                <-       accept (key, place in the lobby), or deny
///
/// The cookie proves that the client can receive at the address it claims, before the host stores anything about it.
/// Both sides derive the packet keys from a Curve25519 exchange, so a machine that only listens learns nothing useful.
/// The first 13 bytes and the reason byte of `deny` must never change: they let any two versions tell each other why they do not fit.
struct Handshake {
  enum Kind: UInt8 { case hello = 1, challenge, join, accept, deny }

  static let magic: [UInt8] = [0x48, 0x46]
  private static let headerSize = 13

  var kind: Kind
  var version = NetProtocol.version
  var salt: UInt64
  var body: [UInt8] = []

  var bytes: [UInt8] {
    var p = Handshake.magic
    p.append(kind.rawValue)
    p.little(version)
    p.little(salt)
    p += body
    // A question is never shorter than its answer, so a forged sender address gains nothing.
    if kind == .hello { p += repeatElement(0, count: max(0, 128 - p.count)) }
    return p
  }

  init(_ kind: Kind, salt: UInt64, body: [UInt8] = []) { self.kind = kind; self.salt = salt; self.body = body }

  init?(_ p: [UInt8]) {
    guard p.count >= Handshake.headerSize, p.count <= 512, p[0] == Handshake.magic[0], p[1] == Handshake.magic[1], let k = Kind(rawValue: p[2]) else { return nil }
    kind = k
    version = p.little(at: 3)
    salt = p.little(at: 5)
    body = Array(p[Handshake.headerSize...])
  }

  struct Join {
    var cookie: [UInt8]
    var publicKey: [UInt8]
    var profile: PlayerProfile
    /// Place in the lobby and proof of the old key, to take over a connection that broke.
    var resume: (slot: UInt8, proof: [UInt8])?

    func encoded() -> [UInt8] {
      var w = BitWriter()
      w.raw(cookie)
      w.raw(publicKey)
      w.byte(resume == nil ? 0 : 1)
      w.byte(resume?.slot ?? 0)
      w.raw(resume?.proof ?? [UInt8](repeating: 0, count: 16))
      w.text(profile.name, maxBytes: PlayerName.maxBytes)
      w.text(profile.skin, maxBytes: 32)
      return w.finish()
    }

    init(cookie: [UInt8], publicKey: [UInt8], profile: PlayerProfile, resume: (slot: UInt8, proof: [UInt8])?) {
      self.cookie = cookie; self.publicKey = publicKey; self.profile = profile; self.resume = resume
    }

    init(_ body: [UInt8]) throws(DecodeError) {
      var r = BitReader(body)
      cookie = try r.raw(16)
      publicKey = try r.raw(32)
      let resumes = try r.byte() == 1, slot = try r.byte(), proof = try r.raw(16)
      resume = resumes ? (slot, proof) : nil
      profile = PlayerProfile(name: try r.text(maxBytes: PlayerName.maxBytes), skin: try r.text(maxBytes: 32)).cleaned
    }
  }

  // MARK: Keys

  static func cookie(secret: SymmetricKey, remote: String, salt: UInt64) -> [UInt8] {
    var data = Array(remote.utf8)
    data.little(salt)
    return Array(HMAC<SHA256>.authenticationCode(for: data, using: secret).prefix(16))
  }

  static func proof(key: SymmetricKey, salt: UInt64, cookie: [UInt8]) -> [UInt8] {
    var data = Array("resume".utf8)
    data.little(salt)
    return Array(HMAC<SHA256>.authenticationCode(for: data + cookie, using: key).prefix(16))
  }

  static func equal(_ a: [UInt8], _ b: [UInt8]) -> Bool { a.count == b.count && zip(a, b).reduce(0) { $0 | ($1.0 ^ $1.1) } == 0 }

  /// One key per direction, so that a packet cannot be sent back to its author. Nil if the other key is not a valid point.
  static func keys(own: Curve25519.KeyAgreement.PrivateKey, other: [UInt8], salt: UInt64, isHost: Bool) -> Channel.Keys? {
    guard let pub = try? Curve25519.KeyAgreement.PublicKey(rawRepresentation: other), let shared = try? own.sharedSecretFromKeyAgreement(with: pub) else { return nil }
    var s = [UInt8]()
    s.little(salt)
    let up = shared.hkdfDerivedSymmetricKey(using: SHA256.self, salt: s, sharedInfo: Array("huskyfight up".utf8), outputByteCount: 32)
    let down = shared.hkdfDerivedSymmetricKey(using: SHA256.self, salt: s, sharedInfo: Array("huskyfight down".utf8), outputByteCount: 32)
    return isHost ? Channel.Keys(send: down, receive: up) : Channel.Keys(send: up, receive: down)
  }
}

public enum NetProtocol {
  /// Raise it with every change to what is sent, including PlayerInput, GameEvent and the rows in Rows.swift.
  public static let version: UInt16 = 5
  public static let service = "_huskyfight._udp"
  /// Tried first, so that a host can also be reached by address. Any other free port works as well.
  public static let port: UInt16 = 47626
  /// People in one match, the host included. Bots fill the rest.
  public static let maxPeople = 16
}
