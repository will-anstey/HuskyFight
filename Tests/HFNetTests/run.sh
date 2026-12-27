#!/bin/zsh
# Builds and tests the network module with what it depends on, and nothing else, so that work in progress in the renderer
# or the app cannot get in the way. Needs only the Command Line Tools.
#
#   Tests/HFNetTests/run.sh                        all tests
#   Tests/HFNetTests/run.sh --filter ChannelTests  some tests, any `swift test` argument works
#   Tests/HFNetTests/run.sh tool net-host --help   build hf-tool and run it
#   Tests/HFNetTests/run.sh build                  build hf-tool only, it ends up in .build-net/release
set -euo pipefail
root="${0:A:h:h:h}"
pkg="$root/.build-net/package"
mkdir -p "$pkg"
ln -sfn "$root/Sources" "$pkg/Sources"
ln -sfn "$root/Tests" "$pkg/Tests"
cat > "$pkg/Package.swift.new" <<'P'
// swift-tools-version: 6.4
// Written by Tests/HFNetTests/run.sh. The real manifest is the one in the project folder.
import PackageDescription
let engine: [SwiftSetting] = [.swiftLanguageMode(.v6), .unsafeFlags(["-enforce-exclusivity=unchecked"])]
let tests: [SwiftSetting] = engine + [.unsafeFlags(["-plugin-path", "/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"])]
let package = Package(name: "HuskyFightNet", platforms: [.macOS("27.0")], targets: [
  .target(name: "HFCore", swiftSettings: engine),
  .target(name: "HFWorld", dependencies: ["HFCore"], swiftSettings: engine),
  .target(name: "HFSim", dependencies: ["HFCore", "HFWorld"], swiftSettings: engine),
  .target(name: "HFNet", dependencies: ["HFCore", "HFWorld", "HFSim"], swiftSettings: engine),
  .executableTarget(name: "hf-tool", dependencies: ["HFCore", "HFWorld", "HFSim", "HFNet"], swiftSettings: engine),
  .testTarget(name: "HFNetTests", dependencies: ["HFCore", "HFWorld", "HFSim", "HFNet"], exclude: ["run.sh"], swiftSettings: tests),
])
P
cmp -s "$pkg/Package.swift.new" "$pkg/Package.swift" 2>/dev/null && rm "$pkg/Package.swift.new" || mv "$pkg/Package.swift.new" "$pkg/Package.swift"
flags=(-c release -j 4 --disable-index-store -debug-info-format none --package-path "$pkg" --scratch-path "$root/.build-net" -Xswiftc -enable-testing)
export HF_ROOT="$root"
case "${1:-}" in
  build) exec swift build "${flags[@]}" --product hf-tool ;;
  tool)
    shift
    swift build "${flags[@]}" --product hf-tool 2>&1 | grep -E "error:|warning: [^s]" >&2 || true
    exec "$root/.build-net/release/hf-tool" "$@" ;;
  *) exec swift test "${flags[@]}" "$@" ;;
esac
