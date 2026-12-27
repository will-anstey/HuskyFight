#!/bin/zsh
# Builds skins from skins/<name>.py into Assets/characters: ./build.sh cos [coe ...]
# With an empty cache it prepares the two base bodies first (cache/body.npz).
cd "${0:A:h}"
export PATH=/usr/local/bin:$PATH
run() { /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python "$@" 2>&1 | grep -v "^Blender\|^$\|quit$" | tail -${LINES_SHOWN:-45} }
[[ -f "$(python3 -c 'import paths; print(paths.CACHE)')/body.npz" ]] || run base_body.py
run make.py -- "$@"
