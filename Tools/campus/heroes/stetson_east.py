"""Stetson East: two white-brick wings, and between them a hall with a front of clear glass in dark steel, two storeys high, under
a thin roof whose edge bends outwards."""
import numpy as np
from shapely.geometry import Polygon

import glasswall
import plan as P

STEEL = "window_frame_dark"
HALL = (-134.5, -255.3)


def build(b):
    b.generic()
    p = b.p
    i = min((k for k, e in enumerate(p.edge_info) if e.band == 0), key=lambda k: np.hypot(*(np.array(P._mid(p.edges[k])) - HALL)))
    ln, key = p.edge_info[i].length, b.cell[i][:2]
    deck = next(k for _, _, k in b.tops[i] if k)
    y1, y2 = p.ground + 1.1, b.floor[2].y
    roof = deck.y + deck.parapet
    doors = max(d.x + d.width / 2 for d in p.doors if d.edge == i) + 0.1
    xs = np.array([x for x in glasswall.joints(b, i) if x < ln - 0.1])
    for lo, hi, x in ((y1, y2 - 0.3, xs[xs > doors]), (y2, roof - 0.25, xs)):
        n = len(x)
        b.faces.box((key, "full"), STEEL, np.full(n, i), x - 0.03, x + 0.03, np.full(n, lo), np.full(n, hi), np.full(n, -0.07), np.zeros(n), sides="flr")
    for g in ("full", "mid"):
        for lo, hi, d, a in ((y2 - 0.30, y2, 0.14, 0.0), (roof - 0.25, roof, 0.14, 0.0), (y1 + 1.55, y1 + 1.61, 0.05, doors)):
            b.faces.box((key, g), STEEL, i, a, ln, lo, hi, -d, 0.0, sides="fud")
        for x in (0.16, *np.linspace(doors + 0.2, ln - 0.16, 4)):                                       # steel posts that carry the roof edge
            b.faces.box((key, g), STEEL, i, x - 0.10, x + 0.10, p.ground - 0.3, roof, -0.52, -0.32, sides="flrb")
            b.faces.box((key, g), STEEL, i, x - 0.05, x + 0.05, y2 - 0.22, y2 - 0.08, -0.32, 0.0, sides="lrud")
            q = b.fr.point(i, x, -0.42)
            b.pillars.append((q[0], q[1], 0.12))
            b.col.frame_box(b.fr, i, x - 0.10, x + 0.10, p.ground, roof, -0.52, -0.32, "metal")
    t = np.linspace(0.0, 1.0, 13)
    edge = [b.fr.point(i, -0.1 + (ln + 0.2) * u, -(0.55 + 0.75 * np.sin(np.pi * u))) for u in t]
    b.slab(Polygon([*edge, b.fr.point(i, ln + 0.1, 0.25), b.fr.point(i, -0.1, 0.25)]), roof + 0.01, roof + 0.17, "metal_panel_dark", b.st["roof"], key=key)
    for g in ("full", "mid"):                                                                             # its underside
        b.mesh(key, g).flat("metal_panel_dark", Polygon([*edge, b.fr.point(i, ln + 0.1, 0.0), b.fr.point(i, -0.1, 0.0)]), roof + 0.01, up=False)
