"""Voids: finds the spots where one looks through the campus into nothing. Writes no asset.

    Tools/.venv/bin/python Tools/campus/voids.py [--rooms] [--places 6000] [--seed 1] [--report file.json] [--top 40]

backs.py closes surfaces that players see from behind. Where a surface is missing altogether there is nothing to close: one looks past the
end of a floor into the sky below the world. This looks around from everywhere a player can be and lists the directions in which there is
neither the front nor the back of anything.

* Without --rooms: glass is clear and doors are open. Only rays count that go down so steeply that they have to meet the ground.
* With --rooms: only from places indoors, with all doors and lifts shut and glass that one cannot see through. Then every ray has to meet
  something. Halls that are open to the street (garage decks, platforms) come up as well, those are no faults.

A spot is given where the ray passes the height of the floor on which one stands, together with a camera for hf-view.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backs  # noqa: E402
import hfa  # noqa: E402

LOWEST = -14.0                                      # nothing of the campus lies deeper


def modes(mats, rooms):
    "Water is something, and for --rooms so is glass."
    flags = {}
    for p in backs.glob.glob(os.path.join(backs.ROOT, "Assets", "**", "materials*.json"), recursive=True):
        for k, v in json.load(open(p)).items():
            flags[k] = set(v.get("flags") or [])
    return {k: (1 if "water" in flags[k] or rooms and flags[k] & {"glass", "alphaTest"} else v[0], *v[1:]) for k, v in mats.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rooms", action="store_true", help="from indoors, with doors shut and opaque glass, in all directions")
    ap.add_argument("--cell", type=float, default=2.8, help="metres between two places")
    ap.add_argument("--places", type=int, default=0, help="no more places than this")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--report", help="JSON file with all spots")
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    t0, mats = time.time(), modes(backs.materials(), a.rooms)
    files, names, W, P, inst, group, boxes = backs.load(mats, a.rooms)
    E, reach, limit = at = backs.places(a.cell, a.seed, a.places, a.rooms)
    metas = [hfa.read(f)[1] for f in files]
    if a.rooms:                                     # only where the first thing overhead is the ceiling of a room
        inner = np.array([s is not None and metas[f]["sections"][s]["role"] == "interior" for f, s, l in W.source])
        k = backs.indoors(W, backs.Planes(W.tri), E.astype(np.float64), inner)
        E, reach, limit = at = E[k].copy(), reach[k].copy(), limit[k].copy()
    backs.tell(f"{len(W.tri)} triangles, {len(inst)} props; looking around from {len(E)} places", t0)
    down = np.full(len(E), 2.0) if a.rooms else -(E[:, 1] - LOWEST) / (0.95 * np.minimum(reach, 420))          # steeper than this they end within reach
    R = backs.look(W, P, inst, group, boxes, at, down=down)
    H = R["holes"]
    k = H["place"]
    seen = np.unique(k)
    backs.tell(f"{len(H)} views into nothing from {len(seen)} places, {100 * H['view'].sum() / (4 * np.pi) / len(E):.5f} % of all that is seen", t0)
    way, eye = H["way"].astype(np.float64), E[k].astype(np.float64)
    floor = np.where(k < len(E), eye[:, 1] - backs.EYE, 0)
    floor[eye[:, 1] > 60] = 0
    s = np.where(np.abs(way[:, 1]) > 0.02, (floor - eye[:, 1]) / np.where(np.abs(way[:, 1]) > 0.02, way[:, 1], 1), 6.0)
    s = np.where((s > 0) & (s < 60), s, 6.0)
    spot = eye + way * s[:, None]
    boxes_ = [(np.array(m["bounds"]["min"]), np.array(m["bounds"]["max"]), os.path.basename(f)[:-4]) for m, f in zip(metas, files) if "bounds" in m and not os.path.basename(f).startswith(("tile", "far", "back"))]
    owner = np.full(len(H), "", object)
    for lo, hi, n in sorted(boxes_, key=lambda b: -np.prod(b[1] - b[0])):
        owner[((spot > lo - 0.5) & (spot < hi + 0.5)).all(1)] = n
    cells = defaultdict(list)
    for i, key in enumerate(zip(owner, *np.floor(spot / (3.0, 2.5, 3.0)).astype(int).T)):
        cells[key].append(i)
    out = []
    for key, i in cells.items():
        i = np.array(i)
        b = i[H["view"][i].argmax()]
        yaw, pitch = np.degrees(np.arctan2(way[b, 0], -way[b, 2])) % 360, np.degrees(np.arcsin(way[b, 1]))
        out.append(dict(chunk=key[0], at=np.average(spot[i], 0, H["view"][i]).round(2).tolist(), view=float(H["view"][i].sum() / (4 * np.pi) * 100), best=float(H["view"][k == k[b]].sum() / (4 * np.pi) * 100),
                        places=len(np.unique(k[i])), camera=[round(float(q), 2) for q in (*eye[b], yaw, pitch)]))
    out.sort(key=lambda q: -q["view"])
    per = defaultdict(lambda: [0, 0.0])
    for q in out:
        per[q["chunk"]][0] += 1
        per[q["chunk"]][1] += q["view"]
    print(f"{len(out)} spots in {len(per)} chunks: " + ", ".join(f"{n or '(outdoors)'} {c} ({v:.1f})" for n, (c, v) in sorted(per.items(), key=lambda q: -q[1][1])[:60]))
    for q in out[:a.top]:
        print(f"{q['view']:8.2f} % from {q['places']:3} places, {q['best']:6.2f} % at most  {q['chunk']:24} at {q['at']}  --camera={','.join(str(v) for v in q['camera'])}")
    if a.report:
        json.dump(out, open(a.report, "w"))


if __name__ == "__main__":
    main()
