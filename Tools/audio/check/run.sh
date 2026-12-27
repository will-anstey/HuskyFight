#!/bin/zsh
# Headless tests of the audio, without a sound and with the Command Line Tools alone:
#   Tools/audio/check/run.sh engine [--device]    levels, panning, walls, delays, voices, loops, music (--device also opens the real output, at volume 0)
#   Tools/audio/check/run.sh match [seconds]      a match of bots on the real campus, heard through Sources/HuskyFight/MatchSound.swift
#   Tools/audio/check/run.sh match --platforms    beside and on the tracks of every train line
#   Tools/audio/check/run.sh match --lifts        in a lift, and waiting for it
#   Tools/audio/check/run.sh match --skates       running and braking on every ground, with skates and with shoes, against the picture
#   Tools/audio/check/run.sh match --glass        panes and doors that break, near and far
#   Tools/audio/check/run.sh match --rooms        what every room of the campus sounds like
set -euo pipefail
root="${0:A:h:h:h:h}"
what="${1:-engine}"
(( $# )) && shift
pkg="$root/.build-audio/package"
mkdir -p "$pkg/Sources"
for m in HFCore HFAnim HFWorld HFSim HFAudio; do ln -sfn "$root/Sources/$m" "$pkg/Sources/$m"; done
ln -sfn "$root/Tools/audio/check/engine" "$pkg/Sources/audioengine"
[[ -L "$pkg/Sources/audiomatch" ]] && rm "$pkg/Sources/audiomatch"
mkdir -p "$pkg/Sources/audiomatch"
ln -sfn "$root/Tools/audio/check/match/main.swift" "$pkg/Sources/audiomatch/main.swift"
ln -sfn "$root/Sources/HuskyFight/MatchSound.swift" "$pkg/Sources/audiomatch/MatchSound.swift"
cat > "$pkg/Package.swift.new" <<'P'
// swift-tools-version: 6.4
// Written by Tools/audio/check/run.sh. The real manifest is the one in the project folder.
import PackageDescription
let fast: [SwiftSetting] = [.swiftLanguageMode(.v6), .unsafeFlags(["-enforce-exclusivity=unchecked"])]
let package = Package(name: "AudioCheck", platforms: [.macOS("27.0")], targets: [
  .target(name: "HFCore", swiftSettings: fast),
  .target(name: "HFAnim", dependencies: ["HFCore"], swiftSettings: fast),
  .target(name: "HFWorld", dependencies: ["HFCore"], swiftSettings: fast),
  .target(name: "HFSim", dependencies: ["HFCore", "HFWorld"], swiftSettings: fast),
  .target(name: "HFAudio", dependencies: ["HFCore"], swiftSettings: fast),
  .executableTarget(name: "audioengine", dependencies: ["HFCore", "HFAudio"], swiftSettings: fast),
  .executableTarget(name: "audiomatch", dependencies: ["HFCore", "HFAnim", "HFWorld", "HFSim", "HFAudio"], swiftSettings: fast),
])
P
cmp -s "$pkg/Package.swift.new" "$pkg/Package.swift" 2>/dev/null && rm "$pkg/Package.swift.new" || mv "$pkg/Package.swift.new" "$pkg/Package.swift"
log="$root/.build-audio/build.log"
if ! swift build -c release -j 6 --disable-index-store -debug-info-format none --package-path "$pkg" --scratch-path "$root/.build-audio" --product "audio$what" -Xswiftc -enable-testing > "$log" 2>&1; then
  grep -E "error:" "$log" | sort -u | head -20 >&2
  exit 1
fi
grep -E "warning: [^s]" "$log" | grep -v "search path" >&2 || true
exec "$root/.build-audio/release/audio$what" "$root" "$@"
