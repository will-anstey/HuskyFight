"""Stearns Center: brick block with a broad concrete band over its ground floor, which carries the name above a dark recess with
the main doors."""
from shapely.geometry import box
from shapely.ops import unary_union


def build(b):
    b.generic()
    p, y2 = b.p, b.floor[2].y
    for i, q in enumerate(p.edge_info):
        if q.band == 0:
            b.course(i, 0.0, q.length, y2 - 0.58, y2 + 0.36, 0.06, "concrete_smooth", ("full", "mid"))
    e = p.entrances[1]                                                       # dark metal round the doors, as wide as the steps
    i = e["edge"]
    free = [h for h in b.holes[i] if h[3] < y2 - 0.3 and h[2] > p.ground + 1.0]
    left = max((h[1] for h in free if h[1] < e["x0"] - 0.05), default=0.0) + 0.10
    right = min((h[0] for h in free if h[0] > e["x1"] + 0.05), default=p.edge_info[i].length) - 0.10
    doors = unary_union([box(h[0], h[2], h[1], h[3]) for h in free if left < h[0] and h[1] < right])
    wall = box(left, e["y"], right, y2 - 0.58)
    b.plate(i, wall.difference(doors), "metal_panel_dark", d=-0.03, thick=0.03)
    b.plate(i, wall, "metal_panel_dark", d=-0.03, group="mid")
