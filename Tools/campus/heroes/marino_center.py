"""Marino Center: the curved front of teal glass at Huntington Avenue and Forsyth Street with its lettering, the glass wall above
the entrance, and the columns, sunshade and red awnings along the avenue."""
from meshkit import FRONT

import signs

GLASS, BLACK, STONE = "bld_front_teal", "window_frame_dark", "bld_curb_cream"


def build(b):
    p = b.p
    b.facades()
    b.bands()
    b.roofs()
    b.overhangs()
    b.penthouse()
    b.kit()
    b.stoop(p.entrances[0])
    b.entrances(skip=(0,))
    b.doors()
    b.names()
    curve = [i for i, e in enumerate(p.edge_info) if e.curved]
    f2, f3 = b.height(("level", 2, 0.0)), b.height(("level", 3, 0.0))
    wall = max(k.y + k.parapet for i in curve for _, _, k in b.tops[i] if k)
    crown = max(wall + 0.7, f3 + 6.4)
    rows = [f2 - 0.62, f2 + 0.08, f2 + 1.45, f3 - 0.45, f3 + 0.08, f3 + 1.45, f3 + 2.8, f3 + 4.12]
    for i in curve:
        ln = p.edge_info[i].length
        skin(b, i, 0.0, ln, rows, [0.0, ln / 2, ln], [(rows[0], rows[1]), (rows[3], rows[4])])
        for g in ("full", "mid"):                            # crown with the lettering, in front of the coping
            b.faces.box((b.cell[i][:2], g), GLASS, i, -0.02, ln + 0.02, rows[7], wall + 0.05, -0.17, 0.0, sides="fd")
            b.faces.box((b.cell[i][:2], g), GLASS, i, -0.02, ln + 0.02, wall + 0.05, crown, -0.17, 0.12, sides="fbu")
        for y in (rows[7], (rows[7] + crown) / 2, crown):
            b.faces.box((b.cell[i][:2], "full"), BLACK, i, -0.02, ln + 0.02, y - 0.04, y + 0.04, -0.20, 0.0, sides="fud")
        for x in (0.0, ln / 2):
            b.faces.box((b.cell[i][:2], "full"), BLACK, i, x - 0.025, x + 0.025, rows[7], crown, -0.19, 0.0, sides="flr")
        b.col.frame_box(b.fr, i, 0.0, ln, wall - 0.05, crown, -0.17, 0.12, "metal")
    follow(b, curve, "NORTHEASTERN  UNIVERSITY", crown - 1.13, 0.80, 0.24)
    follow(b, curve, "MARINO  CENTER", crown - 2.02, 0.52, 0.40)
    avenue(b, p.entrances[0], f2, f3)


def skin(b, i, x0, x1, rows, cols, closed):
    """Black bars in front of the glass and dark glass over the wall behind; closed: heights of the opaque bands."""
    key = (b.cell[i][:2], "full")
    for y0, y1 in closed:
        for g in ("full", "mid"):
            b.faces.box((key[0], g), GLASS, i, x0, x1, y0, y1, -0.05, 0.0, sides="fud")
    for x in cols:
        b.faces.box(key, BLACK, i, max(x - 0.07, x0 - 0.03), min(x + 0.07, x1 + 0.03), rows[0], rows[-1], -0.13, 0.0, sides="flru")
    for y in rows:
        b.faces.box(key, BLACK, i, x0 - 0.01, x1 + 0.01, y - 0.035, y + 0.035, -0.12, 0.0, sides="fud")


def follow(b, edges, s, y, h, space):
    """Lettering along a row of short walls: every letter stands on the wall that it falls on."""
    ln = [b.p.edge_info[i].length for i in edges]
    w = [b.text_width(c, h) + space * h for c in s]
    u = (sum(ln) - sum(w) + space * h) / 2
    for c, k in zip(s, w):
        x, n = u + (k - space * h) / 2, 0
        while n < len(ln) - 1 and x > ln[n]:
            x -= ln[n]
            n += 1
        if c != " ":
            b.letters(c, edges[n], x, y, h, signs.WHITE, depth=0.06, out=0.21)
        u += k


def avenue(b, e, f2, f3):
    """Huntington Avenue: entrance with a black canopy below a wall of glass, then bays of glass between stone columns."""
    p, i = b.p, e["edge"]
    ln = p.edge_info[i].length
    bays = sorted({(round(o.x0, 3), round(o.x1, 3)) for o in p.openings if o.edge == i and o.floor == 3 and o.kind == "window"})
    first = bays[0]
    x1 = (first[1] + bays[1][0]) / 2 - 0.5
    top = max(k.y + k.parapet for _, _, k in b.tops[i] if k)
    rows = [f2 - 0.75, f2 + 0.08, f2 + 1.6, f3 - 0.45, f3 + 0.08, f3 + 1.6, f3 + 3.1, f3 + 4.25, top - 0.02]
    skin(b, i, 0.05, x1, rows, [0.05 + (x1 - 0.05) * k / 4 for k in range(5)], [(rows[0], rows[1]), (rows[3], rows[4]), (rows[7], rows[8])])
    for a, c in ((0.05, first[0]), (first[1], x1)):
        for g in ("full", "mid"):
            b.faces.add((b.cell[i][:2], g), GLASS, i, FRONT, a, c, rows[1], rows[7], -0.05)
    b.canopy(i, 0.15, x1 + 0.1, e["y"] + 2.75, 3.0, "metal_black", t=0.42, lights=True, soffit="bld_panel_charcoal")
    b.letters("MARINO RECREATION CENTER", i, (x1 + 0.25) / 2, e["y"] + 2.86, 0.22, signs.WHITE, depth=0.02, space=0.18, out=3.01)
    key = b.cell[i][:2]
    piers = [(a[1] + c[0]) / 2 for a, c in zip(bays, bays[1:])]
    for x in piers + [ln - 0.5]:
        for g in ("full", "mid"):
            b.faces.box((key, g), STONE, i, x - 0.46, x + 0.46, -0.5, f3 + 4.3, -0.42, 0.0, sides="flru")
        b.col.frame_box(b.fr, i, x - 0.46, x + 0.46, -0.5, f3 + 4.3, -0.42, 0.0, "concrete")
        b.faces.box((key, "full"), "bld_panel_white", i, x - 0.05, x + 0.05, f3 + 4.32, f3 + 4.5, -1.75, 0.0, sides="flrud")
    for k in range(9):                                       # white sunshade
        d = 0.28 + 0.18 * k
        b.faces.box((key, "full"), "bld_panel_white", i, piers[0] - 0.46, ln, f3 + 4.36, f3 + 4.42, -d - 0.09, -d, sides="fbud")
    b.faces.box((key, "mid"), "bld_panel_white", i, piers[0] - 0.46, ln, f3 + 4.32, f3 + 4.5, -1.75, 0.0, sides="fud")
    taken = [(q["x0"] - 0.4, q["x1"] + 0.4) for q in p.entrances[1:] if q["edge"] == i]
    for a, c in zip(piers, piers[1:] + [ln - 0.5]):
        if not any(q[0] < c - 0.5 and q[1] > a + 0.5 for q in taken):
            b.awning(i, a + 0.5, c - 0.5, e["y"] + 2.55, 1.15, "bld_awning_red", 0.85)
