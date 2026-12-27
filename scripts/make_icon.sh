#!/bin/zsh
# Renders the icon art and packs every size into AppIcon.icns. macOS cuts the square into its rounded shape.
set -euo pipefail
cd "${0:A:h}/.."
work=$(mktemp -d)
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python Tools/blender/make_icon.py -- "$work/art.png" 1024 > "$work/log.txt" 2>&1 || { tail -20 "$work/log.txt"; exit 1; }
swift Tools/icon_pack.swift "$work/art.png" "$work/AppIcon.iconset" Assets/icon
iconutil -c icns "$work/AppIcon.iconset" -o Assets/icon/AppIcon.icns
rm -rf "$work"
ls -la Assets/icon
