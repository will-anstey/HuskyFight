// swift-tools-version: 6.4
import PackageDescription

let common: [SwiftSetting] = [.swiftLanguageMode(.v6)]
let engine: [SwiftSetting] = common + [.unsafeFlags(["-enforce-exclusivity=unchecked"])]

/// The Command Line Tools ship the macros of Swift Testing in a folder that the compiler does not search by itself. See docs/TESTING.md.
let tests: [SwiftSetting] = engine + [.unsafeFlags(["-plugin-path", "/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"])]

let package = Package(
  name: "HuskyFight",
  platforms: [.macOS("27.0")],
  products: [
    .executable(name: "HuskyFight", targets: ["HuskyFight"]),
    .executable(name: "hf-tool", targets: ["hf-tool"]),
    .executable(name: "hf-view", targets: ["hf-view"]),
  ],
  targets: [
    .target(name: "HFCore", swiftSettings: engine),
    .target(name: "HFAnim", dependencies: ["HFCore"], swiftSettings: engine),
    .target(name: "HFWorld", dependencies: ["HFCore"], swiftSettings: engine),
    .target(name: "HFSim", dependencies: ["HFCore", "HFWorld"], swiftSettings: engine),
    .target(name: "HFNet", dependencies: ["HFCore", "HFWorld", "HFSim"], swiftSettings: engine),
    .target(name: "HFRender", dependencies: ["HFCore"], swiftSettings: engine),
    .target(name: "HFAudio", dependencies: ["HFCore"], swiftSettings: engine),
    .target(name: "HFUI", dependencies: ["HFCore", "HFSim"], swiftSettings: common),
    .executableTarget(name: "hf-hud", dependencies: ["HFCore", "HFSim", "HFUI", "HFRender"], swiftSettings: common),
    .executableTarget(
      name: "HuskyFight",
      dependencies: ["HFCore", "HFAnim", "HFWorld", "HFSim", "HFNet", "HFRender", "HFAudio", "HFUI"],
      swiftSettings: common),
    .executableTarget(name: "hf-view", dependencies: ["HFCore", "HFAnim", "HFRender"], swiftSettings: engine),
    .executableTarget(
      name: "hf-tool",
      dependencies: ["HFCore", "HFAnim", "HFWorld", "HFSim", "HFNet"],
      swiftSettings: engine),
    .testTarget(name: "HFWorldTests", dependencies: ["HFCore", "HFWorld"], swiftSettings: tests),
    .testTarget(name: "HFSimTests", dependencies: ["HFCore", "HFWorld", "HFSim"], swiftSettings: tests),
    .testTarget(name: "HFRenderTests", dependencies: ["HFRender"], exclude: ["run.sh"], swiftSettings: tests),
    .testTarget(name: "HFNetTests", dependencies: ["HFCore", "HFWorld", "HFSim", "HFNet"], exclude: ["run.sh"], swiftSettings: tests),
  ]
)
