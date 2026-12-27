"""West Village H: a thin blue glass blade along Huntington Avenue in front of a block of flush silver panels.

The blade is glass on all sides that are free, with a silver line at every floor, two thin rails above it and mullions that run
through to a crown of clear glass one storey above the roof.
"""
import math

import glasswall
import plan
from styles import BLADE_WALLS

CROWN = 56.0


def build(b):
    p = b.p
    mid = [plan._mid(e) for e in p.edges]
    edges = [i for i, m in enumerate(mid) if any(math.hypot(m[0] - x, m[1] - z) < r for x, z, r in BLADE_WALLS)]
    b.generic()
    top = p.decks[-1].y if len(p.decks) == 1 else max(d.y for d in p.decks)
    para = max(d.parapet for d in p.decks if d.y == top)
    for band in range(len(p.bands)):
        es = [i for i in edges if p.edge_info[i].band == band]
        k = p.bands[band]
        y0 = p.ground + 0.42 if band == 0 else k.y0
        y1 = k.y1 if band + 1 < len(p.bands) else top + para
        glasswall.mullions(b, es, y0, y1, "bld_frame_silver")
        glasswall.rails(b, es, [b.floor[l].y + h for l in range(k.l0, k.l1 + 1) for h in (0.36, 0.70)], "bld_frame_silver", over=True)
        rest = [i for i, e in enumerate(p.edge_info) if e.band == band and i not in edges]
        glasswall.seams(b, rest, [b.floor[l].y - 0.15 for l in range(max(2, k.l0), k.l1 + 1)])
    es = [i for i in edges if p.edge_info[i].band == len(p.bands) - 1]
    glasswall.crown(b, es, top + para, CROWN, "bld_frame_silver")

