import HFCore
import HFSim
import HFWorld

// The only place that knows the simulation by name.

extension Simulation: AuthoritativeMatch {}

extension NetSession {
  /// The match that runs on this Mac, or nil on a client. For tests and tools.
  public var simulation: Simulation? { hosted as? Simulation }

  /// The state of a match after its start, worked out from the seed. Loot is most of what there is to know about a match, and it lies
  /// where the seed says. The checksum in `s` tells whether this Mac comes to the same result as the host.
  static func layOut(_ s: MatchStart, _ world: CampusWorld) -> MatchState? {
    final class Nobody: BotDriver { func think(_: Simulation, inputs: inout [PlayerInput]) {} }
    var c = MatchConfig()
    c.seed = s.seed
    c.totalPlayers = s.roster.count
    let m = Simulation(world: world, nav: nil, config: c, bots: Nobody())
    m.botSkins = s.botSkins
    for p in s.roster where !p.isBot { m.addPlayer(name: p.name, skin: p.skin, isBot: false) }
    m.start()
    return m.state
  }

  /// Opens a session. The host is its first player.
  ///
  /// `port` is only a wish: if it is taken, the system picks another one, and players find it with Bonjour either way.
  /// `botSkins` are the characters that bots choose from, ids from roster.json.
  public static func host(world: CampusWorld, nav: NavWorld?, profile: PlayerProfile, settings: MatchSettings = MatchSettings(), botSkins: [String] = [],
                          port: UInt16 = NetProtocol.port, conditions: LinkConditions? = nil) -> NetSession {
    NetSession(HostSession(listener: UDPListener(port: port, conditions: conditions), profile: profile, settings: settings, content: fingerprint(world),
                           doorPositions: world.doors.map(\.position)) { config in
      let s = Simulation(world: world, nav: nav, config: config)
      if !botSkins.isEmpty { s.botSkins = botSkins }
      return s
    })
  }
}
