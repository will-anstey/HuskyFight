#!/bin/zsh
# Tests when the renderer may use memory again. Builds only that one file of it, so it needs neither a GPU nor much time.
# Any argument of `swift test` works.
set -euo pipefail
root="${0:A:h:h:h}"
pkg="${TMPDIR:-/tmp}/hf-render-tests"
rm -rf "$pkg/Sources" "$pkg/Tests"
mkdir -p "$pkg/Sources/HFRender" "$pkg/Tests/HFRenderTests"
ln -s "$root/Sources/HFRender/WorkCount.swift" "$pkg/Sources/HFRender/"
ln -s "$root/Tests/HFRenderTests/WorkCountTests.swift" "$pkg/Tests/HFRenderTests/"
cat > "$pkg/Package.swift" <<'P'
// swift-tools-version: 6.4
// Written by Tests/HFRenderTests/run.sh. The real manifest is the one in the project folder.
import PackageDescription
let tests: [SwiftSetting] = [.swiftLanguageMode(.v6), .unsafeFlags(["-plugin-path", "/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"])]
let package = Package(name: "HuskyFightRenderTests", platforms: [.macOS("27.0")], targets: [
  .target(name: "HFRender", swiftSettings: [.swiftLanguageMode(.v6)]),
  .testTarget(name: "HFRenderTests", dependencies: ["HFRender"], swiftSettings: tests),
])
P
exec swift test -c release -j 4 --disable-index-store -debug-info-format none --package-path "$pkg" --scratch-path "$pkg/build" -Xswiftc -enable-testing "$@"
