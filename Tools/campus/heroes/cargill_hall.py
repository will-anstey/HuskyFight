"""Cargill Hall: the low front building of the School of Law. Its door stands in a plum-coloured granite gate with cut-off corners,
two pale bands with names and a strip of dark glass between them."""
import numpy as np
from shapely.geometry import Polygon

PLUM, BAND, DARK, GLASS = "bld_slate_purple", "limestone", "metal_panel_dark", "bld_front_dark"
HALF, OUT, CUT = 2.72, 1.15, 0.62                                              # half width, depth, cut-off corners


def outline(b, i, x, grow=0.0, back=0.0, left=None):
    """Plan of the gate; left: only the pier on that side of the door, up to `left` metres from the middle."""
    h, o = HALF + grow, OUT + grow
    q = [(-h, -back), (-h, o - CUT), (-h + CUT, o), (h - CUT, o), (h, o - CUT), (h, -back)]
    if left:
        q = [(-h, 0.0), (-h, o - CUT), (-h + CUT, o), (-abs(left), o), (-abs(left), 0.0)]
        q = [(-u if left < 0 else u, d) for u, d in q]
    return Polygon([b.fr.point(i, x + u, -d) for u, d in q])


def build(b):
    b.generic()
    e = b.p.entrances[0]
    i, x, g = e["edge"], (e["x0"] + e["x1"]) / 2, b.p.ground
    cell = b.cell[i][:2]
    door = (e["x1"] - e["x0"]) / 2 + 0.22
    low, top = g + 2.72, g + 5.85
    for side in (door, -door):
        b.volume(outline(b, i, x, left=side), g - 0.3, low + 0.05, PLUM, key=cell, coping=PLUM)
    b.volume(outline(b, i, x, back=0.4), low, top, PLUM, key=cell, coping=BAND)
    for y0, y1 in ((low, low + 0.52), (top - 0.95, top - 0.12)):
        b.volume(outline(b, i, x, 0.035, back=0.435 if y1 > low + 1 else 0.0), y0, y1, BAND, top=BAND, key=cell, coping=BAND)
    for k in ("full", "mid"):
        b.mesh(cell, k).flat(DARK, outline(b, i, x, 0.035), low, up=False)
    F = b.faces
    a, c, lo, hi = x - HALF + CUT + 0.25, x + HALF - CUT - 0.25, low + 0.78, top - 1.2
    F.box((cell, "full"), GLASS, i, a, c, lo, hi, -OUT - 0.02, -OUT, sides="flrud")
    F.box((cell, "mid"), GLASS, i, a, c, lo, hi, -OUT - 0.02, -OUT, sides="f")
    xs = np.linspace(a, c, 6)
    n = len(xs)
    F.box((cell, "full"), DARK, np.full(n, i), xs - 0.025, xs + 0.025, np.full(n, lo), np.full(n, hi), np.full(n, -OUT - 0.05), np.full(n, -OUT), sides="flr")
    for y in (lo - 0.03, hi - 0.03):
        F.box((cell, "full"), DARK, i, a - 0.03, c + 0.03, y, y + 0.06, -OUT - 0.055, -OUT, sides="flrud")
    b.letters("SCHOOL OF LAW", i, x, top - 0.67, 0.28, "bld_sign_dark", 0.02, 0.10, out=OUT + 0.04)
    b.letters("CARGILL HALL", i, x, low + 0.16, 0.19, "bld_sign_dark", 0.02, 0.08, out=OUT + 0.04)
