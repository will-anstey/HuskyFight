#!/bin/zsh
# Builds HuskyFight.app in build/. Needs only the Command Line Tools.
# The last build stays in place until the new one has passed its checks.
set -euo pipefail
cd "${0:A:h}/.."
app=build/HuskyFight.app
new=build/HuskyFight.new.app
shaders=build/shaders.packed
if pgrep -f "$PWD/$app/Contents/MacOS/HuskyFight" >/dev/null; then echo "HuskyFight is running. Quit it first."; exit 1; fi
flags=(-c release -j 8 --disable-index-store -debug-info-format none)

# The program and its shaders have to come from the same moment. If a shader changes during the build, build again.
for try in 1 2 3 4; do
  rm -rf $shaders; cp -R Shaders $shaders
  swift build $flags --product HuskyFight
  diff -rq Shaders $shaders >/dev/null && break
  [[ $try == 4 ]] && { echo "The shaders keep changing. Try again when nobody edits them."; exit 1; }
done
swift build $flags --product hf-tool
bin=$(swift build $flags --show-bin-path)
# Bots plan their ways on this file. Seconds, and only what has changed.
"$bin/hf-tool" bake-nav

rm -rf "$new"
mkdir -p "$new/Contents/MacOS" "$new/Contents/Resources"
cp "$bin/HuskyFight" "$new/Contents/MacOS/"
cp "$bin/hf-tool" build/
cp scripts/Info.plist "$new/Contents/"
[[ -f Assets/icon/AppIcon.icns ]] && cp Assets/icon/AppIcon.icns "$new/Contents/Resources/"
cp docs/CREDITS.md "$new/Contents/Resources/"
# APFS clones, so the bundle does not use the disk space twice.
cp -cR Assets "$new/Contents/Resources/"
mv $shaders "$new/Contents/Resources/Shaders"
codesign --force --sign - "$new"

"$new/Contents/MacOS/HuskyFight" --rehearse || { echo "The new build does not pass its check. $app is still the last one."; exit 1; }
rm -rf "$app"
mv "$new" "$app"
echo "built $app"
