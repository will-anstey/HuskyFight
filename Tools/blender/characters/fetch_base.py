#!/usr/bin/env python3
"""Fetches Blender's CC0 Human Base Meshes bundle and keeps only the parts the characters need.

    python3 Tools/blender/characters/fetch_base.py [scratch folder]

Writes Tools/blender/characters/base/human_base.blend (two realistic bodies with their
multires detail, eyes and teeth). The 51 MB download and the unpacked bundle are deleted.
Run by Blender with --extract, it does the extraction itself.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

URL = "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip"
SHA256 = "811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "base", "human_base.blend")
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
OBJECTS = ["GEO-body_male_realistic", "GEO-body_female_realistic",
           "GEO-body_male_realistic.eye.L", "GEO-body_female_realistic.eye.L", "Jaw - Realistic"]
LEVELS = 2     # multires levels to keep: 42k then 169k faces for a body


def extract(bundle):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(bundle, link=False) as (src, dst):
        missing = [n for n in OBJECTS if n not in src.objects]
        if missing:
            raise SystemExit(f"not in the bundle: {missing}")
        dst.objects = list(OBJECTS)
    keep = {o.name for o in dst.objects}
    for o in list(bpy.data.objects):
        if o.name not in keep:
            bpy.data.objects.remove(o)
    for o in list(bpy.data.objects):
        world = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = world
        o.asset_clear()
        bpy.context.scene.collection.objects.link(o)
        for m in o.modifiers:
            if m.type == "MULTIRES" and m.total_levels > LEVELS:
                bpy.context.view_layer.objects.active = o
                m.levels = m.sculpt_levels = m.render_levels = LEVELS
                bpy.ops.object.multires_higher_levels_delete(modifier=m.name)
    for t in list(bpy.data.texts):
        bpy.data.texts.remove(t)
    bpy.data.orphans_purge(do_recursive=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


def main():
    scratch = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="hbm")
    zipped, folder = os.path.join(scratch, "hbm_zip", "bundle.zip"), os.path.join(scratch, "hbm")
    os.makedirs(os.path.dirname(zipped), exist_ok=True)
    try:
        if not os.path.exists(zipped):
            subprocess.run(["curl", "-sSfL", "-o", zipped, URL], check=True)
        if hashlib.sha256(open(zipped, "rb").read()).hexdigest() != SHA256:
            raise SystemExit("checksum mismatch: the bundle changed, look at it before trusting it")
        subprocess.run(["unzip", "-q", "-o", zipped, "*.blend", "-d", folder], check=True)
        blend = next(os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs if f.endswith(".blend"))
        subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
                        "--python", os.path.abspath(__file__), "--", "--extract", blend], check=True, cwd=HERE)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(os.path.dirname(zipped), ignore_errors=True)


if "--extract" in sys.argv:
    extract(sys.argv[sys.argv.index("--extract") + 1])
elif __name__ == "__main__":
    main()
