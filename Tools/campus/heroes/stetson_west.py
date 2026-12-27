"""Stetson West: two white-brick wings, and between them a glass hall with white-brick piers under a deep copper-coloured roof edge."""
import numpy as np

import glasswall
import plan as P

COPPER, HALL = "bld_copper", (-160.6, -210.3)
PIERS = ((0.0, 0.5), (3.7, 4.45), (13.9, 14.65), (18.5, 19.0))


def build(b):
    b.generic()
    p = b.p
    i = min((k for k, e in enumerate(p.edge_info) if e.band == 0), key=lambda k: np.hypot(*(np.array(P._mid(p.edges[k])) - HALL)))
    ln, key = p.edge_info[i].length, b.cell[i][:2]
    deck = next(k for _, _, k in b.tops[i] if k)
    y2, top = b.floor[2].y, deck.y + deck.parapet - b.styled(i)["coping"][1]
    xs = np.array([x for x in glasswall.joints(b, i) if not any(a - 0.05 < x < c + 0.05 for a, c in PIERS)])
    n = len(xs)
    b.faces.box((key, "full"), COPPER, np.full(n, i), xs - 0.035, xs + 0.035, np.full(n, y2 - 0.3), np.full(n, top), np.full(n, -0.07), np.zeros(n), sides="flr")
    for g in ("full", "mid"):
        for y in (y2 - 0.30, (y2 + top) / 2 - 0.1):
            b.faces.box((key, g), COPPER, i, 0.0, ln, y, y + 0.075, -0.05, 0.0, sides="fud")
        for a, c in PIERS:
            b.faces.box((key, g), "brick_grey_glazed", i, a, min(c, ln), p.ground - 0.3, top, -0.16, 0.0, sides="flr")
