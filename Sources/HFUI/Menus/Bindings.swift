import HFCore

extension GameSettings {
  /// Escape belongs to the menus and Command to macOS. Caps Lock and Fn send no usable key up.
  static let unusableKeys: Set<UInt16> = [53, 54, 55, 57, 63]

  /// Gives a key to an action. An action that had this key gets the old one in return, so none is left without a key.
  /// Returns the actions that had to change.
  @discardableResult
  public mutating func bind(_ a: GameAction, to key: UInt16) -> [GameAction] {
    guard let old = bindings[a], old != key, !Self.unusableKeys.contains(key) else { return [] }
    let others = GameAction.allCases.filter { $0 != a && bindings[$0] == key }
    for o in others { bindings[o] = old }
    bindings[a] = key
    return others
  }

  /// Actions that share a key with another one. Only old or edited settings files can contain any.
  public var conflicts: Set<GameAction> {
    let all = Dictionary(grouping: GameAction.allCases, by: { bindings[$0] ?? .max })
    return Set(all.values.filter { $0.count > 1 }.joined())
  }
}

/// The actions as the settings list them.
struct ActionGroup {
  var title: String
  var actions: [GameAction]

  static let all = [
    ActionGroup(title: "Moving", actions: [.forward, .back, .left, .right, .jump, .crouch, .sprint]),
    ActionGroup(title: "Fighting", actions: [.reload, .melee, .swapShoulder]),
    ActionGroup(title: "Items", actions: [.interact, .drop, .slot1, .slot2, .slot3, .slot4, .slot5]),
    ActionGroup(title: "On screen", actions: [.map, .mark, .scoreboard, .emote]),
  ]
}
