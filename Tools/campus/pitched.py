"""Pitched roofs for the few campus buildings that have one."""
import math

import numpy as np
import shapely

ROOF = ("roof",)


def gable(b, L, s, t, eave, ridge, along="t", mat="roof_slate", wall=None, ends=(True, True), over=0.35, key=ROOF, trim="limestone"):
    """Gabled roof over a rectangle in the axes of `L` (plan.Local). s, t: (from, to); along: the axis of the ridge;
    ends: which gable walls to build. The eaves hang over the walls by `over`."""
    (a0, a1), (c0, c1) = (s, t) if along == "t" else (t, s)
    mid, half = (a0 + a1) / 2, (a1 - a0) / 2
    k = (ridge - eave) / half
    P3 = lambda a, c, y: (lambda q: (q[0], y, q[1]))(L(a, c) if along == "t" else L(c, a))
    out = max(over * 0.6, 0.02)                                                             # the bargeboard never lies in the plane of the wall
    g0, g1 = c0 - (out if ends[0] else 0), c1 + (out if ends[1] else 0)
    th = 0.16
    for g in ("full", "far"):
        m = b.mesh(key, g)
        for sg in (-1, 1):
            e, low = mid + sg * (half + over), eave - over * k
            top = [P3(mid, g0, ridge + th), P3(mid, g1, ridge + th), P3(e, g1, low + th), P3(e, g0, low + th)]
            tri(m, mat, top, (0, 1, 0))
            if g == "far":
                continue
            tri(m, "wood_dark", [P3(mid + sg * half, g0, eave), P3(mid + sg * half, g1, eave), P3(e, g1, low), P3(e, g0, low)], (0, -1, 0))
            o = np.array(P3(mid + sg, 0, 0)) - np.array(P3(mid, 0, 0))
            tri(m, "metal_panel_dark", [P3(e, g0, low), P3(e, g1, low), P3(e, g1, low + th), P3(e, g0, low + th)], o)
            for c, sc, on in ((g0, -1, ends[0]), (g1, 1, ends[1])):
                if on:                                                                      # bargeboard
                    o2 = np.array(P3(0, sc, 0)) - np.array(P3(0, 0, 0))
                    tri(m, trim, [P3(mid, c, ridge - 0.12), P3(e, c, low - 0.12), P3(e, c, low + th), P3(mid, c, ridge + th)], o2)
                    tri(m, trim, [P3(mid, c - sc * 0.2, ridge - 0.12), P3(e, c - sc * 0.2, low - 0.12), P3(e, c, low - 0.12), P3(mid, c, ridge - 0.12)], (0, -1, 0))
            b.col.quad(*top, tag="concrete")
        for c, sc, on in ((c0, -1, ends[0]), (c1, 1, ends[1])):
            if on and wall:
                o2 = np.array(P3(0, sc, 0)) - np.array(P3(0, 0, 0))
                q = np.array([P3(a0, c, eave - 0.3), P3(a1, c, eave - 0.3), P3(a1, c, eave), P3(mid, c, ridge), P3(a0, c, eave)])
                m.tris(wall, np.array([q[[0, 1, 2]], q[[0, 2, 4]], q[[4, 2, 3]]]), up=o2)
                if g == "full":
                    b.col.tris(np.array([q[[0, 1, 2]], q[[0, 2, 4]], q[[4, 2, 3]]]), tag="brick")


def tri(m, mat, q, up):
    q = np.array(q, float)
    m.tris(mat, np.array([q[[0, 1, 2]], q[[0, 2, 3]]]), up=np.array(up, float))


def arch(x, y0, w, spring, rise, n=7):
    """Pointed window: polygon in wall axes."""
    h = w / 2
    r = (h * h + rise * rise) / (2 * h)                                                     # both arcs have their centres on the springing line
    a = math.asin(min(1.0, rise / r))
    left = [(x + h - r + r * math.cos(v), spring + r * math.sin(v)) for v in np.linspace(0, a, n)]
    right = [(2 * x - u, v) for u, v in left[::-1]]
    return shapely.Polygon([(x - h, y0), (x + h, y0), *left, *right[1:]])


def lancet(b, i, x, y0, w, spring, rise, lights=2, stone="limestone", glass="bld_leaded", out=0.0):
    """A pointed church window with stone tracery on a wall that has no opening there."""
    W = arch(x, y0, w, spring, rise)
    frame = W.buffer(0.22, join_style="mitre").difference(W)
    n = lights
    bars = [shapely.box(x - w / 2 + w * k / n - 0.05, y0, x - w / 2 + w * k / n + 0.05, spring + rise) for k in range(1, n)]
    lw = w / n
    small = [arch(x - w / 2 + lw * (k + 0.5), y0, lw, spring - 0.1, lw * 0.8).exterior.buffer(0.05) for k in range(n)]
    ring = [shapely.Point(x, spring + rise * 0.48).buffer(w * f).exterior.buffer(0.05) for f in ((0.20, 0.11) if n > 2 else ())]
    head = W.difference(shapely.box(x - w, y0 - 1, x + w, spring + lw * 0.45))
    low = W.difference(head)
    tr = shapely.union_all([frame, W.exterior.buffer(0.07).intersection(W), *[q.intersection(low) for q in bars], *[q.intersection(W) for q in small], *[q.intersection(W) for q in ring]])
    b.plate(i, W.difference(tr), glass, d=-0.02 - out)
    b.plate(i, tr, stone, d=-0.09 - out, thick=0.09)
    b.plate(i, W, glass, d=-0.02 - out, group="mid")


def upper_lights(b, near, mat="bld_copper"):
    """Mullions on the glazed upper part of a one-storey hall, in line with those of the windows below."""
    p = b.p
    for i, e in enumerate(p.edges):
        if p.edge_info[i].band or math.hypot((e[0] + e[2]) / 2 - near[0], (e[1] + e[3]) / 2 - near[1]) > near[2]:
            continue
        tops = [k for _, _, k in b.tops[i] if k]
        if not tops:
            continue
        y0, y1 = tops[0].y - 0.30, tops[0].y + tops[0].parapet - b.styled(i)["coping"][1]
        xs = sorted({round(v, 2) for o in p.openings if o.edge == i for v in (o.x0 - 0.035, o.x1 + 0.035)})
        for x in xs:
            b.faces.box((b.cell[i], "full"), mat, i, x - 0.035, x + 0.035, y0, y1, -0.07, 0.0, sides="flr")
        for y in (y0, (y0 + y1) / 2):
            b.faces.box((b.cell[i], "full"), mat, i, 0.02, p.edge_info[i].length - 0.02, y, y + 0.07, -0.05, 0.0, sides="fud")
