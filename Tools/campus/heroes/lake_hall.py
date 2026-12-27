"""Lake Hall: factory block of 1910. Its door is a round stone arch in the cut-off corner, with the name on a plaque over it and a
narrow window in a stone frame above. The first bays along Leon Street have a stone band, keystones and two more stone strips."""
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

STONE = "limestone"


def relief(b, i, shape, d, joints=(), back=0.0):
    """Stonework in front of wall i: d deep, with joints cut 12 mm into it."""
    cut = unary_union([LineString(q).buffer(0.005, cap_style="flat") for q in joints]) if joints else None
    if cut is not None:
        b.plate(i, shape.difference(cut), STONE, d=-d, thick=0.012)
        d -= 0.012
    b.plate(i, shape, STONE, d=-d, thick=d - back)
    b.plate(i, shape, STONE, d=-d, group="mid")


def keystone(b, i, x, y0, y1, d, w0=0.13, w1=0.20):
    b.plate(i, Polygon([(x - w0, y0), (x + w0, y0), (x + w1, y1), (x - w1, y1)]), STONE, d=-d, thick=d)


def portal(b, e):
    i, x, y, w = e["edge"], (e["x0"] + e["x1"]) / 2, e["y"], (e["x1"] - e["x0"]) / 2
    top = max(h[3] for h in b.holes[i] if h[0] < x < h[1] and h[2] < y + 2.6)
    spring = top - w
    g = b.p.ground
    outer = [box(x - w - 0.36, g, x + w + 0.36, spring), Point(x, spring).buffer(w + 0.42, 24)]
    rows = np.linspace(y - 0.02, spring, 6)
    outer += [box(x - w - 0.52, rows[k], x + w + 0.52, rows[k + 1]) for k in (0, 2, 4)]
    hole = box(x - w + 0.01, g - 1, x + w - 0.01, spring).union(Point(x, spring).buffer(w - 0.01, 24))
    shape = unary_union(outer).difference(hole)
    joints = [((x - 2, v), (x + 2, v)) for v in rows]
    joints += [((x + math.cos(a) * w * 0.9, spring + math.sin(a) * w * 0.9), (x + math.cos(a) * (w + 0.6), spring + math.sin(a) * (w + 0.6))) for a in np.radians(np.arange(16, 170, 18.5))]
    relief(b, i, shape, 0.10, joints)
    crown = spring + w + 0.42
    keystone(b, i, x, spring + w - 0.03, crown + 0.10, 0.17, 0.15, 0.22)
    b.plate(i, Polygon([(x + 0.15 * math.cos(t), crown - 0.18 + 0.24 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 21)[:-1]]), STONE, d=-0.21, thick=0.05)
    # plaque with the name between the arch and the window
    F, k = b.faces, (b.cell[i][:2], "full")
    lo, hi, half = crown + 0.10, crown + 0.60, w + 0.52
    F.box(k, STONE, i, x - half, x + half, lo, hi, -0.10, 0.0, sides="flrud")
    F.box(k, STONE, i, x - half - 0.07, x + half + 0.07, hi, hi + 0.09, -0.19, 0.0, sides="flrud")
    F.box(k, STONE, i, x - half - 0.03, x + half + 0.03, lo - 0.06, lo, -0.14, 0.0, sides="flrud")
    F.box((b.cell[i][:2], "mid"), STONE, i, x - half, x + half, lo - 0.06, hi + 0.09, -0.12, 0.0, sides="flrud")
    b.sign(i, x, lo + 0.05, 2 * half - 0.12, hi - lo - 0.10, "metal_panel_dark", 0.115)
    b.letters("LAKE HALL", i, x, lo + 0.14, 0.23, "bld_sign_white", 0.03, 0.10, out=0.119)
    return i, x, hi + 0.09


def upper_window(b, i, x, y):
    """Stone frame of the narrow window over the plaque, with a keystone and scrolls at its foot."""
    h = next(q for q in b.holes[i] if q[0] < x < q[1] and y - 0.1 < q[2] < y + 1.2)
    a, c, s, t = h[:4]
    hole = box(a + 0.005, s - 0.02, c - 0.005, t - 0.005)
    m = (a + c) / 2
    shape = [box(a - 0.30, y, c + 0.30, t + 0.34), box(a - 0.42, t - 0.06, c + 0.42, t + 0.34)]
    for sg in (-1, 1):
        e = a - 0.30 if sg < 0 else c + 0.30
        shape += [Point(e + sg * 0.10, y + 0.17).buffer(0.17, 10), Point(e + sg * 0.05, y + 0.52).buffer(0.11, 8), box(min(e, e + sg * 0.10), y + 0.1, max(e, e + sg * 0.10), y + 0.9)]
    v = [s + (t - s) * k / 4 for k in range(5)]
    relief(b, i, unary_union(shape).difference(hole), 0.09, [((m - 2, q), (m + 2, q)) for q in v])
    b.course(i, a - 0.50, c + 0.50, t + 0.34, t + 0.42, 0.15, STONE)
    keystone(b, i, m, t - 0.02, t + 0.52, 0.18)


def street(b, i, to):
    """Stone band under the ground-floor windows, keystones over them and stone strips up to `to` metres from the corner."""
    y1 = b.p.floors[0].y
    ln = b.p.edge_info[i].length
    to = min(to, ln)
    ws = sorted((q for q in b.holes[i] if q[2] > y1 + 0.5 and q[3] < y1 + 3.4 and q[1] < to), key=lambda q: q[0])
    lo, hi = y1 + 0.28, y1 + 0.78 - 0.19
    for u, v in b.free(i, 0.0, to, lo, hi):
        b.course(i, u, v, lo, hi, 0.05, STONE, ("full", "mid"))
    for q in ws:
        keystone(b, i, (q[0] + q[1]) / 2, q[3] - 0.03, q[3] + 0.50, 0.07)
    return ws


def strip(b, i, x):
    """A run of stones up the wall, like those at the corners."""
    p = b.p
    y0, y1 = p.ground + 0.4, p.bands[0].y1 - 1.5
    n = int((y1 - y0) / 0.5)
    h = (y1 - y0) / n
    for g in ("full", "mid"):
        for k in range(n):
            w = 0.34 if k % 2 else 0.22
            b.faces.box((b.cell[i], g), STONE, i, x - w, x + w, y0 + k * h + 0.006, y0 + (k + 1) * h - 0.006, -0.056, 0.0, sides="flrud" if g == "full" else "f")


def build(b):
    b.generic()
    i, x, y = portal(b, b.p.entrances[0])
    upper_window(b, i, x, y)
    for k in range(3, 6):                                                                   # keystones over the windows above it
        for q in b.holes[i]:
            if abs(q[2] - b.floor[k].y - 0.78) < 0.2:
                keystone(b, i, (q[0] + q[1]) / 2, q[3] - 0.03, q[3] + 0.46, 0.07)
    n = len(b.p.edges)
    west, north, east = (i + 1) % n, (i - 1) % n, (i - 2) % n
    ws = street(b, west, 9.9)
    street(b, north, 9.0)
    street(b, east, 60.0)
    if len(ws) > 3:
        strip(b, west, (ws[2][1] + ws[3][0]) / 2)
        strip(b, west, ws[3][1] + 0.42)
