#!/bin/zsh
# Rebuilds everything that the items_*.py scripts make: textures and materials, all meshes (items, projectiles, containers,
# doors, elevators, glider, airship) and, with --icons, the pictures for the HUD. Then it validates these files.
#
#   Tools/blender/items_all.sh [--icons] [work folder]
set -e -o pipefail
cd ${0:A:h}/../..
icons=
if [[ $1 == --icons ]]; then icons=1; shift; fi
work=${1:-${TMPDIR:-/tmp}/hf_items}
work=${work%/}
mkdir -p $work/tex
python=Tools/.venv/bin/python                                  # needs numpy and pillow
[[ -x $python ]] || python=python3
blender=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
in_blender() { $blender --background --factory-startup --python-exit-code 1 --python Tools/blender/$1 -- ${@:2} | sed '/^Blender/d;/^$/d' }

HF_TEXTURE_WORK=$work/encoder $python Tools/blender/items_textures.py $work/tex     # compiles its own ASTC encoder there
in_blender items_build.py --report $work/report.json
if [[ -n $icons ]]; then in_blender items_render.py icons $work/tex Assets/ui/items; fi
files=($($python -c 'import json, sys; print(*(f"Assets/props/{m["name"]}.hfa" for m in json.load(open(sys.argv[1]))))' $work/report.json))
$python Tools/validate.py $files Assets/textures/prop_*.hfa
