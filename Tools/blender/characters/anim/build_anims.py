#!/usr/bin/env python3
"""Writes Assets/characters/skeleton.hfa and anims.hfa.

    python3 Tools/blender/characters/anim/build_anims.py            all clips
    python3 Tools/blender/characters/anim/build_anims.py --cache    only cache/clips.npz, for previews
    python3 Tools/blender/characters/anim/build_anims.py --only personal     authors one module again and takes the other clips from the cache
Needs cache/body.npz from base_body.py. Loops do not repeat their first frame: the last frame is followed by the first.
"""
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np

import paths
import rig
from author import FPS, ref

ORDER = ("idle idle_armed walk_f walk_b walk_l walk_r run_f run_b run_l run_r sprint crouch_idle crouch_f crouch_b crouch_l crouch_r jump fall land "
         "skydive glide aim_rifle aim_pistol aim_launcher aim_melee reload_rifle reload_pistol reload_shell throw melee drink eat apply open hit "
         "knocked_out victory emote_wave emote_dance emote_howl menu_idle "
         "skate_f skate_b skate_l skate_r skate_sprint skate_crouch skate_idle skate_stop_l skate_stop_r").split()


MODULES = ("locomotion", "skating", "personal", "fists", "actions", "emotes")


def collect(only=None):
    """All clips. only: module that is authored again, the rest comes from the cache."""
    clips, store, notes = {}, os.path.join(paths.CACHE, "clips.npz"), os.path.join(paths.CACHE, "clips.json")
    if only and os.path.exists(notes):
        z, m = np.load(store), json.load(open(notes))
        clips = {k: (z[k], m[k]) for k in z.files if k in m}
    for n in [only] if clips else MODULES:
        clips.update(importlib.import_module(n).build())
    np.savez(store, **{k: v[0] for k, v in clips.items()})
    json.dump({k: v[1] for k, v in clips.items()}, open(notes, "w"), default=float)
    return clips


def check(name, a, meta):
    """Loops must close as smoothly as they run."""
    q = a[:, :-3].reshape(len(a), -1, 4)
    if meta["loop"]:
        step = lambda i, k: np.degrees(2 * np.arccos(np.clip(np.abs((q[i] * q[k]).sum(-1)), 0, 1))).max()
        inner = max(step(i, i + 1) for i in range(len(a) - 1))
        seam = step(len(a) - 1, 0)
        if seam > inner * 1.25 + 0.5:
            print(f"  WARNING {name}: seam {seam:.1f} deg against {inner:.1f} inside the clip")


def main():
    clips = collect(sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None)
    for n, (a, m) in clips.items():
        check(n, a, m)
    print(len(clips), "clips,", sum(len(v[0]) for v in clips.values()), "frames; missing:", [n for n in ORDER if n not in clips])
    if "--cache" in sys.argv:
        return
    import hfa
    b = ref().bind
    joints = [{"name": n, "parent": int(rig.PARENT[i]), "translation": [round(float(x), 6) for x in b.translations[i]],
               "rotation": [round(float(x), 7) for x in b.local[i]]} for i, n in enumerate(rig.JOINTS)]
    inv = np.swapaxes(b.inverse_bind(), 1, 2).reshape(rig.NJ, 16).astype(np.float32)
    hfa.write(os.path.join(paths.ASSETS, "skeleton.hfa"), "skeleton", {"joints": joints}, {"inverse_bind": inv})
    names = [n for n in ORDER if n in clips] + [n for n in clips if n not in ORDER]
    meta = []
    for n in names:
        a, m = clips[n]
        c = {"name": n, "fps": FPS, "frames": len(a), "loop": bool(m["loop"])}
        if m.get("speed"):
            c["speed"] = m["speed"]
        if m.get("events"):
            c["events"] = m["events"]
        meta.append(c)
    # The file has the way of the hips in heights of the hips, and every skin multiplies it by its own height.
    scale = np.ones(rig.NJ * 4 + 3, np.float32)
    scale[-3:] = 1 / b.hips_height
    hfa.write(os.path.join(paths.ASSETS, "anims.hfa"), "animset", {"clips": meta}, {n: (clips[n][0] * scale).astype(np.float32) for n in names})
    print("wrote", paths.ASSETS, round(os.path.getsize(os.path.join(paths.ASSETS, "anims.hfa")) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
