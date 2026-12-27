"""Everything outdoors: terrain, streets, railway, station, bridges, planting, furniture and the far view.

    Tools/.venv/bin/python Tools/campus/outdoor.py [--out Assets/world]      writes only the outdoor chunks
    Tools/.venv/bin/python Tools/campus/build.py --only outdoor              the same through the campus build

build_tiles(plans) returns {chunk id: part}; a part has the fields of interior.Interior plus pois, cameras and name.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import shapely
import shapely.ops
from shapely import STRtree

import outdoor_materials
import outdoor_mesh as M
from outdoor_layout import Layout
from outdoor_osm import Osm

ROOT = M.ROOT
WORLD = os.path.join(ROOT, "Assets/world")

# World rectangle of the play area, the storm and the minimap (x0, z0, x1, z1)
PLAY = (-536.0, -444.0, 536.0, 500.0)
STORM_RADIUS = 720.0
MINIMAP = (-540.0, -512.0, 540.0, 568.0)


def shade(layout):
    """Vertex colours of the ground: contact darkening at walls, dirt, and slow variation."""
    tree = STRtree(list(shapely.get_parts(layout.solid)))

    def color(x, z, r):
        n = len(x)
        occ = np.full(n, 255.0)
        q, d = tree.query_nearest(shapely.points(x, z), max_distance=3.0, return_distance=True, all_matches=False)
        occ[q[0]] = 255 * (0.60 + 0.40 * np.clip(d / 3.0, 0, 1) ** 0.6)
        v = 128 + 46 * np.sin(x * 0.11 + 1.7 * np.sin(z * 0.053)) * np.sin(z * 0.093 + 1.3 * np.sin(x * 0.041)) + 26 * np.sin(x * 0.37 + z * 0.29)
        dirt = np.clip(r.dirt + 26 + 22 * np.sin(x * 0.19 - z * 0.23) + (255 - occ) * 0.45, 0, 255)
        return np.c_[occ, dirt, np.zeros(n), np.clip(v, 0, 255)].astype(np.uint8)
    return color


def have(m):
    return importlib.util.find_spec(m) is not None


def make(plans, log=print):
    """Builds the whole scene. Returns (scene, layout, ground)."""
    t = [time.time()]

    def step(what):
        log(f"  outdoor: {what:12s} {time.time() - t[0]:5.1f} s", flush=True)
        t[0] = time.time()
    layout = Layout(Osm(), plans)
    ground = layout.build()
    step("layout")
    ground.solve()
    step("partition")
    S = M.Scene()
    layer = S.section(("tile", "ground"), "terrain")
    ground.mesh(S, layer, shade(layout))
    step("surfaces")
    import outdoor_rail
    rail = outdoor_rail.Rail(S, layout)
    rail.build()
    S.rail = rail
    layout.trains = rail.trains.lines()
    step("railway")
    import outdoor_furniture
    f = S.furniture = outdoor_furniture.Furniture(S, layout, ground)
    for name in ("outdoor_matthews", "outdoor_ruggles", "outdoor_bridge", "outdoor_court", "outdoor_places", "outdoor_columbus", "outdoor_play", "outdoor_wells", "outdoor_murals", "outdoor_far"):
        if have(name):
            __import__(name).build(S, layout, ground)
            step(name[8:])
    f.build()
    step("furniture")
    return S, layout, ground


def build_tiles(plans):
    outdoor_materials.write()
    S, layout, ground = make(plans)
    print("  outdoor: taken out because something is above:", S.pierced())
    print("  outdoor: trees that reached into a building: %d turned, %d made smaller, %d left out" % S.trimmed(plans))
    bad = S.unlit()
    if bad:
        print("  outdoor: lamps without light:", bad[:5])
    if S.missing:
        print("  outdoor: props that do not exist yet:", dict(S.missing))
    print("  outdoor: placed", dict(sorted(S.furniture.p.count.items())))
    print("  outdoor: not put on a carriageway", S.furniture.p.off_road[:40])
    chunks = M.finish(S)
    parts = {c.id: M.Part(c) for c in chunks}
    if have("outdoor_map"):
        import outdoor_map
        first = next(iter(parts.values()))
        first.pois, first.cameras = outdoor_map.pois(layout), outdoor_map.cameras()
        outdoor_map.minimap(S, layout, ground, plans, MINIMAP, os.path.join(WORLD, "minimap.png"))
    manifest_fields(os.path.join(WORLD, "campus.json"), layout.trains)
    return parts


def manifest_fields(path, trains):
    """Play area, storm, minimap rectangle and trains belong to the outdoor generator; build.py keeps what it finds here."""
    m = json.load(open(path)) if os.path.exists(path) else {}
    m["playBounds"] = dict(min=[PLAY[0], -20.0, PLAY[1]], max=[PLAY[2], 140.0, PLAY[3]])
    m["stormStartRadius"] = STORM_RADIUS
    m["minimapRect"] = list(MINIMAP)
    m["trains"] = trains
    with open(path + ".tmp", "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def main():
    import build
    import plan
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=WORLD)
    a = ap.parse_args()
    folder = os.path.join(a.out, "chunks")
    os.makedirs(folder, exist_ok=True)
    rows, extra = build.outdoors(folder)
    for r in sorted(rows, key=lambda r: r["id"]):
        print(f"{r['id']:24s} {r['bytes'] / 1e6:6.2f} MB {r['triangles']:7d} tris  near {r['near']:7d}  boxes {r['boxes']:5d}  lights {r['lights']:4d}")
    print(f"{len(rows)} chunks, {sum(r['bytes'] for r in rows) / 1e6:.0f} MB, {sum(r['triangles'] for r in rows) / 1e6:.2f} M triangles")
    build.manifest(a.out, plan.plan_all(), extra)


if __name__ == "__main__":
    main()
