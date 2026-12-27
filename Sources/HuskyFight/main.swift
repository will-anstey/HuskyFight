import AppKit
import HFCore
import HFRender
import HFWorld

// The packaging script checks every build with this before it replaces the last one: shaders and program have to fit together,
// and every file of the campus and of the characters has to be readable.
if CommandLine.arguments.contains("--rehearse") {
  func complain(_ s: String) -> Never { FileHandle.standardError.write(Data("HuskyFight: \(s)\n".utf8)); exit(1) }
  do {
    try Renderer.rehearse()
    let world = try CampusWorld(root: AssetLocator.root)
    if !world.problems.isEmpty { complain("the campus has holes: " + world.problems.prefix(5).joined(separator: " | ")) }
    _ = try CharacterCast()
    print("shaders, program and \(world.chunks.count) pieces of campus fit together")
    exit(0)
  } catch { complain("\(error)") }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
