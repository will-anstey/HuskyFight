"""Speare Hall: two pale brick wings with dark strips of windows, and between them an arcade of slender round arches in front of bronze glass.
Towards the field seven of them reach over two storeys, towards Speare Place eight over one. After photographs of the side towards the field."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, box

import plan as P
from overcoat import Coat
from styles import ARCH, SPEARE_PLACE, SPEARE_YARD

WALL, STONE, DARK, FRAME = "brick_grey_glazed", "limestone", "bld_glass_umber", "window_frame_bronze"
OUT, R = 0.30, 1.03                     # the stone stands this far in front of the glass wall; half the width of an arch


def build(b):
    b.generic()
    p = b.p
    for o in p.openings:
        if o.kind == "door" and o.floor == 3:                       # onto the roof of the link: the wing below it is wider
            b.sill(o.floor, o.edge)
    wall = lambda x, z, band=0: min((k for k, e in enumerate(p.edge_info) if e.band == band), key=lambda k: np.hypot(*(np.array(P._mid(p.edges[k])) - (x, z))))
    yard, place = wall(-92.5, -180.8), wall(-102.5, -199.2)
    b.section(("arcade",)).lods = [(190.0, ["full"], {}), (1e9, ["far"], {})]
    foot, floor = p.ground + 0.42, b.floor[1].y
    arcade(b, yard, SPEARE_YARD, [foot] * 7, 7.74, max(d.y + d.parapet for d in p.decks if d.level == 3))
    arcade(b, place, SPEARE_PLACE, [floor if k in (3, 4) else foot for k in range(8)], 4.98, max(d.y + d.parapet for d in p.decks if d.level == 2))
    # the blue wall beside the entrance from the field
    i = wall(-76.7, -177.3)
    for g in ("full", "mid"):
        b.faces.box((b.cell[i][:2], g), "bld_panel_blue", i, 0.02, 1.30, p.ground + 0.1, floor + 2.75, -0.03, 0.0, sides="flru")


def arcade(b, i, start, feet, crown, top):
    """Wall with arches in front of wall i. feet: height at which each arch begins, from left to right for somebody outside."""
    p, key = b.p, ("arcade",)
    a, d, n, ln = p.edge_frame(i)
    line = LineString([(a[0] + d[0] * x + n[0] * OUT, a[1] + d[1] * x + n[1] * OUT) for x in (0.0, ln)])
    coat, y0 = Coat(line), p.ground - 0.3
    x0, x1 = max(start - 0.32, 0.03), min(start + len(feet) * ARCH + 0.32, ln - 0.03)
    mid = [start + ARCH * (k + 0.5) for k in range(len(feet))]
    spring = crown - R

    def holes(r=R, quad=10):
        return [shapely.union_all([box(c - r, f - (r - R), c + r, spring), Point(c, spring).buffer(r, quad_segs=quad)]) for c, f in zip(mid, feet)]
    plate = {g: box(x0, y0, x1, top).difference(shapely.union_all(holes(quad=q))) for g, q in (("full", 10), ("far", 3))}
    full, far = b.mesh(key), b.mesh(key, "far")
    coat.face(full, WALL, plate["full"])
    coat.face(far, WALL, plate["far"])
    coat.rims(full, plate["full"], holes(), STONE, 0.17, 0.055, OUT, STONE, 0.10)
    for m in (full, far):
        for x, s in ((x0, 1), (x1, -1)):
            coat.edge(m, WALL, [(x, y0), (x, top)], 0.0, -OUT, -s)
        coat.edge(m, "roof_membrane", [(x0, top), (x1, top)], 0.0, -OUT, -1)
    # What the arches show besides the panes: the foot below the floor and the crown above the ceiling.
    glass = [box(h[0] - 0.01, h[2] - 0.01, h[1] + 0.01, h[3] + 0.01) for j in range(len(p.edges)) if P._collinear(p.edges[j], p.edges[i]) is not None for h in b.holes[j]]
    rest = shapely.union_all(holes(R + 0.05)).difference(shapely.union_all(glass))
    for m in (full, far):
        coat.face(m, DARK, rest, -OUT + 0.012)
    for g in ("full", "mid"):
        c = np.array(mid)
        o = np.ones(len(c))
        b.faces.box((b.cell[i][:2], g), FRAME, np.full(len(c), i), c - 1.08, c + 1.08, o * (spring - 0.05), o * (spring + 0.03), o * 0.03, o * 0.11, sides="fud")
        b.faces.box((b.cell[i][:2], g), "metal_panel_dark", i, x0 - 0.05, x1 + 0.05, top - 0.02, top + 0.09, -OUT - 0.06, 0.05, sides="flrud")
    coat.solid(b.col, plate["far"], tag="brick")
    edges = [x0, *[v for c in mid for v in (c - R, c + R)], x1]
    for u, v in zip(edges[::2], edges[1::2]):
        b.col.frame_box(b.fr, i, u, v, y0, spring, -OUT, 0.0, "brick")
    b.col.frame_box(b.fr, i, x0, x1, crown + 0.1, top, -OUT, 0.0, "brick")
    for c, f in zip(mid, feet):
        if f > y0:
            b.col.frame_box(b.fr, i, c - R, c + R, y0, f, -OUT, 0.0, "brick")
