"""Snell Engineering Center: concrete slab on piers towards Snell Library, with a wide outdoor stair in the third bay; on the
Egan plaza a dark glass shaft between two shoulders whose top storey stands forward."""
import numpy as np

import screens
from campus_table import SNELL_ENG

MAT = "concrete_smooth"
PIERS = ((0.0, 1.1), (6.9, 8.0), (13.5, 14.6), (21.1, 22.2), (31.2, 32.3))


def build(b):
    b.generic()
    p = b.p
    lib = next(i for i, e in enumerate(p.edge_info) if e.band == 1 and 50 < e.azimuth < 70 and e.length > 20)
    y0, y1, top = p.ground - 0.3, b.floor[3].y, b.floor[4].y + 4.2
    key = b.cell[lib][:2]
    for a, c in PIERS:
        for g in ("full", "mid"):
            b.faces.box((key, g), MAT, lib, a, c, y0, y1 - 0.02, 0.0, 0.95, sides="fblr")
        b.col.frame_box(b.fr, lib, a, c, y0, y1, 0.0, 0.95, "concrete")
    ln = p.edge_info[lib].length
    for g in ("full", "mid"):                                                   # edge beam over the bays
        b.faces.box((key, g), MAT, lib, 0.0, ln, y1 - 0.75, y1 + 0.05, -0.02, 0.55, sides="fbd")
    b.col.frame_box(b.fr, lib, 0.0, ln, y1 - 0.75, y1, 0.0, 0.55, "concrete")
    shoulders(b)


def shoulders(b):
    """Two deep bands round the windows of the top storey on both sides of the shaft; the lower one has a slanted underside."""
    p = b.p
    f4, roof = b.floor[4].y, b.p.decks[0].y + b.p.decks[0].parapet
    for i, e in enumerate(p.edge_info):
        if e.band != 1 or not 140 < e.azimuth < 160 or e.length < 9.5:                    # not on the shaft
            continue
        key = b.cell[i][:2]
        ln = e.length
        for g in ("full", "mid"):
            for lo, hi, slope in ((f4 - 1.25, f4 + 1.02, 0.55), (f4 + 2.62, roof + 0.02, 0.0)):
                b.faces.box((key, g), "concrete_aggregate", i, 0.0, ln, lo + slope, hi, -0.62, 0.0, sides="flru")
                a, c = [np.array(b.fr.point(i, x, 0.0)) for x in (0.0, ln)]
                n = -np.array(b.fr.normal(i)) * 1.0
                out = np.array(b.fr.point(i, 0.0, -1.0)) - a
                P = np.stack([a, c])
                N = np.stack([out, out])
                screens.strip(b.mesh(key, g), "concrete_smooth", P, N, 0.0, lo, 0.62, lo + slope, "down")          # low sun along it would show every grain
                assert np.isfinite(n).all()
        b.faces.box((key, "full"), MAT, i, 0.0, ln, f4 + 0.98, f4 + 1.05, -0.66, 0.0, sides="flru")
        for lo, hi in ((f4 - 0.7, f4 + 1.03), (f4 + 2.62, roof)):
            b.col.frame_box(b.fr, i, 0.0, ln, lo, hi, -0.62, 0.0, "concrete")
    # dark fascia with the name above the south-east doors
    i = min(range(len(p.edges)), key=lambda k: abs(p.edge_info[k].length - 9.2) + (0 if p.edge_info[k].band == 0 and 140 < p.edge_info[k].azimuth < 160 else 50))
    y = b.floor[1].y + 2.42
    for g in ("full", "mid"):
        b.faces.box((b.cell[i][:2], g), "metal_panel_dark", i, 0.0, p.edge_info[i].length, y, y + 0.62, -0.10, 0.0, sides="fud")
    assert SNELL_ENG is not None
