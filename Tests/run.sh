#!/bin/zsh
# Builds and tests the gameplay modules (HFCore, HFWorld, HFSim, hf-tool) on their own, so that work in progress in the
# renderer, the app or the network code cannot get in the way. Needs only the Command Line Tools. See docs/TESTING.md.
#
#   Tests/run.sh                        all tests
#   Tests/run.sh --filter MotorTests    some tests, any `swift test` argument works
#   Tests/run.sh tool match --seed 3    build hf-tool and run it
set -euo pipefail
root="${0:A:h:h}"
pkg="$root/.build-sim/package"
mkdir -p "$pkg"
ln -sfn "$root/Sources" "$pkg/Sources"
ln -sfn "$root/Tests" "$pkg/Tests"
cat > "$pkg/Package.swift.new" <<'P'
// swift-tools-version: 6.4
// Written by Tests/run.sh. The real manifest is the one in the project folder.
import PackageDescription
let engine: [SwiftSetting] = [.swiftLanguageMode(.v6), .unsafeFlags(["-enforce-exclusivity=unchecked"])]
let tests: [SwiftSetting] = engine + [.unsafeFlags(["-plugin-path", "/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"])]
let package = Package(name: "HuskyFightGameplay", platforms: [.macOS("27.0")], targets: [
  .target(name: "HFCore", swiftSettings: engine),
  .target(name: "HFWorld", dependencies: ["HFCore"], swiftSettings: engine),
  .target(name: "HFSim", dependencies: ["HFCore", "HFWorld"], swiftSettings: engine),
  .executableTarget(name: "hf-tool", dependencies: ["HFCore", "HFWorld", "HFSim"], swiftSettings: engine),
  .testTarget(name: "HFWorldTests", dependencies: ["HFCore", "HFWorld"], swiftSettings: tests),
  .testTarget(name: "HFSimTests", dependencies: ["HFCore", "HFWorld", "HFSim"], swiftSettings: tests),
])
P
cmp -s "$pkg/Package.swift.new" "$pkg/Package.swift" 2>/dev/null && rm "$pkg/Package.swift.new" || mv "$pkg/Package.swift.new" "$pkg/Package.swift"
flags=(-c release -j 6 --disable-index-store -debug-info-format none --package-path "$pkg" --scratch-path "$root/.build-sim")
export HF_ROOT="$root"
if [[ "${1:-}" == tool ]]; then
  shift
  swift build "${flags[@]}" --product hf-tool 2>&1 | grep -E "error:|warning: [^s]" >&2 || true
  exec "$root/.build-sim/release/hf-tool" "$@"
fi
swift test "${flags[@]}" -Xswiftc -enable-testing "$@"
