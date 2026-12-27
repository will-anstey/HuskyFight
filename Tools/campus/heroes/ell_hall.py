"""Ell Hall, the front of Krentzman Quad: a second, set-back brick parapet round the machinery on the roof, and a flagpole."""
import numpy as np
from shapely.geometry import LineString

import plan as P


def build(b):
    p = b.p
    b.facades()
    b.bands()
    b.roofs()
    b.entrances()
    b.doors()
    b.names()
    d = p.decks[0]
    front = p.entrances[0]["edge"]
    # The inner parapet stands about four metres back from the front and three from the sides.
    f = b.fr
    ln = f.len[front]
    depth = p.edge_info[b.next[front]].length
    q = [f.point(front, x, y) for x, y in ((3.6, 4.0), (ln - 3.6, 4.0), (ln - 3.6, depth - 1.2), (3.6, depth - 1.2))]
    walls(b, q, d.y, 1.65, 0.32, "brick_grey_glazed", "metal_panel_dark")
    head = next((c for c in p.cores if c.roof), None)
    # machinery inside, as on the aerial photographs: one long air handler, ducts and fans
    keep = [head.polygon(1.0), head.front(3.0, 0.5)] if head else []
    yaw = np.arctan2(f.d[front][1], f.d[front][0])

    def put(kind, x, y, w, dp, h=None, turn=0.0):
        c = f.point(front, x, y)
        r = b.rect(c[0], c[1], w, dp, yaw + turn)
        if not any(r.intersects(k) for k in keep):
            b.unit(kind, c[0], c[1], d.y, w, dp, yaw + turn, h)
    put("rtu", ln * 0.56, 9.2, 7.6, 2.3, 2.2)
    put("chiller", ln * 0.45, 9.0, 3.0, 2.3, 2.1)
    put("duct", ln * 0.46, 6.6, 8.5, 0.8)
    put("duct", ln * 0.36, 8.8, 3.6, 0.8, turn=np.pi / 2)
    put("duct", ln * 0.62, 6.4, 5.5, 0.8)
    for x, y, k in ((0.72, 6.5, "fan"), (0.76, 8.4, "fan"), (0.68, 11.5, "vent"), (0.83, 9.4, "vent"), (0.86, 12.5, "fan"), (0.24, 7.0, "vent"), (0.30, 13.0, "vent")):
        put(k, ln * x, y, 0.9, 0.9)
    pole(b, *f.point(front, ln / 2, 6.4), d.y, 11.0, yaw)


def walls(b, ring, y, h, t, mat, cap, key=("roof",)):
    """Free-standing wall round a closed line on a roof, with a coping."""
    n = len(ring)
    from meshkit import BACK, FRONT
    from shapely.geometry import Polygon
    pts = list(P.orient(Polygon(ring), -1.0).exterior.coords)[:-1]
    fs = [b.fr.add(pts[k], pts[(k + 1) % n]) for k in range(n)]
    for k, f in enumerate(fs):
        ln = b.fr.len[f]
        for g in ("full", "far"):
            b.faces.add((key, g), mat, f, FRONT, 0, ln, y, y + h, 0.0)
            b.faces.add((key, g), mat, f, BACK, t, ln - t, y, y + h, t)
            b.faces.course((key, g), cap, f, -0.06, ln + 0.06, t + 0.06, ln - t - 0.06, y + h, y + h + 0.1, -0.06, t + 0.06, "fub" if g == "full" else "u")
        b.col.frame_box(b.fr, f, 0, ln, y, y + h + 0.1, 0, t, "brick")


def pole(b, x, z, y, h, yaw, key=("roof",), flag=True):
    """Flagpole with the flag of the United States."""
    m = b.mesh(key)
    m.cylinder("metal_white", (x, z), 0.09, y, y + h, 8, r1=0.05)
    m.cylinder("brass", (x, z), 0.1, y + h, y + h + 0.16, 8, r1=0.03)
    b.mesh(key, "far").beam("metal_white", (x, y, z), (x, y + h, z), 0.12)
    b.col.box((x, y + h / 2, z), (0.08, h / 2, 0.08), 0, "metal")
    if not flag:
        return
    r = np.array([np.cos(yaw + 0.35), 0, np.sin(yaw + 0.35)])
    side = np.array([-r[2], 0, r[0]])
    w, fh, n = 2.6, 1.55, 7
    top = y + h - 0.3
    u = np.linspace(0, 1, n + 1)
    # hangs with two soft folds
    P0 = np.array([x, 0, z]) + r * 0.07 + np.outer(u * w * 0.86, r) + np.outer(np.sin(u * 7.0) * 0.16 * u, side)
    drop = 0.55 * u ** 1.3
    for s in range(13):
        a, c = top - fh * s / 13, top - fh * (s + 1) / 13
        lo, hi = P0.copy(), P0.copy()
        lo[:, 1], hi[:, 1] = c - drop, a - drop
        for k in range(n):
            blue = u[k + 1] <= 0.44 and s < 7
            col = "bld_panel_blue" if blue else "bld_sign_red" if s % 2 == 0 else "bld_sign_white"
            quad = np.array([lo[k], lo[k + 1], hi[k + 1], hi[k]])
            m.quads(col, [quad, quad[::-1]])
