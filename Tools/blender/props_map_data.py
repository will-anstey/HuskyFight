"""Outlines for the printed campus maps on the pylons: campus buildings, streets and lawns, simplified, in campus metres.

Run with the project's Python when the campus has changed: Tools/.venv/bin/python Tools/blender/props_map_data.py
Writes props_map.json next to this file, which props_outdoor.py reads.
"""
import json
import os
import sys

import shapely
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campus"))
RECT = (-500.0, -400.0, 440.0, 460.0)       # what the map shows: x0, z0, x1, z1


def ring(g, tol):
    g = g.simplify(tol)
    return [[round(x, 1), round(z, 1)] for x, z in list(g.exterior.coords)[:-1]]


def main():
    import outdoor_osm
    import outdoor_roads
    import outdoor_sites
    import plan
    win = box(*RECT)
    out, big = dict(rect=RECT, buildings={}, streets=[], lawns=[], blocks=[]), []
    for k, p in plan.plan_all().items():
        for i, g in enumerate(shapely.get_parts(p.footprint.buffer(1.2, join_style="mitre").buffer(-1.2, join_style="mitre").intersection(win))):
            if g.geom_type == "Polygon" and g.area > 60:
                out["buildings"][k + ("" if i == 0 else f"_{i}")] = ring(g, 3.0)
                big.append(g)
    osm = outdoor_osm.Osm()
    for r in outdoor_roads.load_roads(osm):
        for g in shapely.get_parts(r.line.intersection(win)):
            if g.geom_type == "LineString" and g.length > 25:
                out["streets"].append([round(float(r.spec["l"] + r.spec["r"]), 1), [[round(x, 1), round(z, 1)] for x, z in g.simplify(3.0).coords]])
    for _, g in outdoor_sites.LAWNS:
        g = (g if hasattr(g, "geom_type") else Polygon(g)).intersection(win)
        out["lawns"] += [ring(q, 1.5) for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 150]
    # Plain rectangles of the largest ones, for looking at from afar.
    for g in sorted(big, key=lambda g: -g.area)[:34]:
        out["blocks"].append(ring(g.minimum_rotated_rectangle, 0.1))
    with open(os.path.join(HERE, "props_map.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(len(out["buildings"]), "buildings", sum(map(len, out["buildings"].values())), "corners;", len(out["streets"]), "streets", sum(len(s[1]) for s in out["streets"]), "points")


if __name__ == "__main__":
    main()
