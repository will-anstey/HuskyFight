"""Builds the item, container, door, glider and airship meshes.

Blender --background --factory-startup --python Tools/blender/items_build.py -- [name ...]
Without names it builds everything. A summary goes to stdout and, with --report FILE, to a JSON file.
"""
import importlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items_kit as kit

MODULES = ("items_weapons", "items_pickups", "items_containers", "items_doors", "items_elevators", "items_vehicles")

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
report = None
if "--report" in argv:
    i = argv.index("--report")
    report = argv[i + 1]
    del argv[i:i + 2]
start, done = time.time(), []
models = {}
for name in MODULES:
    if os.path.exists(os.path.join(kit.HERE, name + ".py")):
        models.update(importlib.import_module(name).MODELS)
unknown = [n for n in argv if n not in models]
if unknown:
    sys.exit(f"unknown models: {unknown}")
for name in argv or models:
    fn, options = models[name]
    done.append(kit.build(name, fn, **options))
if report:
    with open(report, "w") as f:
        json.dump(done, f, indent=1)
print(f"{len(done)} models in {time.time() - start:.1f} s")
