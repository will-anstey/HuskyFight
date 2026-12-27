import CoreGraphics
import Foundation
import HFCore

let args = Array(CommandLine.arguments.dropFirst())
switch args.first {
case "window-id":
  // Prints the window number of a running game, for screencapture -l.
  let pid = args.count > 1 ? Int(args[1]) : nil
  let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
  let match = list.first { w in
    guard w[kCGWindowLayer as String] as? Int == 0 else { return false }
    if let pid { return w[kCGWindowOwnerPID as String] as? Int == pid }
    return w[kCGWindowOwnerName as String] as? String == "HuskyFight"
  }
  guard let id = match?[kCGWindowNumber as String] as? Int else { FileHandle.standardError.write(Data("no HuskyFight window\n".utf8)); exit(1) }
  print(id)
case "info":
  for p in args.dropFirst() {
    let f = try HFAFile(url: URL(fileURLWithPath: p))
    print("\(p): \(f.kind)")
    for (n, a) in f.arrays.sorted(by: { $0.key < $1.key }) { print("  \(n) \(a.type) \(a.shape) \(a.length) bytes") }
  }
case "match": try MatchCommand.run(Options(args.dropFirst()))
case "check-world": try CheckCommand.run(Options(args.dropFirst()))
case "nav": try NavCommands.run(args)
case "botmatch": try BotMatchCommand.run(Options(args.dropFirst()))
case "bake-nav": try NavCommands.run(["nav", "bake"] + args.dropFirst())
case let c? where c.hasPrefix("net-"): try NetCommands.run(args)
default:
  print("usage: hf-tool window-id [pid] | info <file.hfa>... | \(MatchCommand.help) | \(CheckCommand.help) | bake-nav | \(BotMatchCommand.help) | \(NavCommands.help)")
}
