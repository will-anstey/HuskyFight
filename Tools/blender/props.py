"""Builds the environment props and trees into Assets/props.

Blender --background --factory-startup --python Tools/blender/props.py -- [options] [names or globs]

  --out DIR     output folder (default Assets/props)
  --list        print the known names and stop
  --quick       fewer occlusion rays, for drafts
With no names it builds everything, which takes a few minutes. It also writes materials_env/materials.json.
"""
import fnmatch
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy  # noqa: E402

import props_lib as L  # noqa: E402
import props_materials  # noqa: E402

for m in ("props_furniture", "props_fixtures", "props_outdoor", "props_vehicles", "props_transit", "props_statue", "props_arena", "props_gym", "props_dining", "trees"):
    if os.path.exists(os.path.join(HERE, m + ".py")):
        importlib.import_module(m)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.join(L.ROOT, "Assets/props")
if "--out" in argv:
    i = argv.index("--out")
    out = argv[i + 1]
    del argv[i:i + 2]
quick = "--quick" in argv
pats = [a for a in argv if not a.startswith("--")]
if "--list" in argv:
    print("\n".join(L.PROPS))
    sys.exit(0)
names = [n for n in L.PROPS if not pats or any(fnmatch.fnmatch(n, p) for p in pats)]
missing = [p for p in pats if not fnmatch.filter(L.PROPS, p)]
if missing:
    sys.exit(f"unknown prop: {' '.join(missing)}")

bpy.ops.wm.read_factory_settings(use_empty=True)
os.makedirs(out, exist_ok=True)
rows, failed, t0 = [], [], time.time()
for n in names:
    if quick:
        L.PROPS[n]["rays"] = 12
    t = time.time()
    try:
        r = L.build(n, out)
    except Exception as e:
        import traceback
        traceback.print_exc()
        failed.append(f"{n}: {e}")
        continue
    r["seconds"] = round(time.time() - t, 2)
    rows.append(r)
    print(f"PROP {n:26s} tris {'/'.join(map(str, r['tris'])):18s} verts {r['verts']:6d} size {r['size'][0]:6.2f} x {r['size'][1]:5.2f} x {r['size'][2]:6.2f}"
          f"  col {r['boxes']:2d}  mats {len(r['materials'])}  {r['bytes'] / 1024:6.0f} KB  {r['seconds']:.1f}s", flush=True)
props_materials.write(os.path.join(L.ROOT, "Assets/props/materials_env/materials.json"))
tmp = os.environ.get("PROPS_STATS")
if tmp:
    old = {r["name"]: r for r in json.load(open(tmp))} if os.path.exists(tmp) else {}
    old.update({r["name"]: r for r in rows})
    json.dump(list(old.values()), open(tmp, "w"))
print(f"PROP total {len(rows)} props, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB, {time.time() - t0:.0f}s, {len(failed)} failed")
for f in failed:
    print("PROP FAILED", f)
sys.exit(1 if failed else 0)
