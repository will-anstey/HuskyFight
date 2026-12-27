"""ISEC: an office pod behind two tiers of bronze fins, a glass slot, and a laboratory wing in a coat of ribbed grey metal."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

import screens
from overcoat import Coat, outline, polygons, ring_wall, rounded

TOP, LOW = 28.9, 4.5
FIN, DARK, SKIN = "bld_bronze", "bld_panel_charcoal", "bld_panel_ash"
RIBS, RIBS_OPEN, RAIL = "metal_ribbed", "metal_ribbed_dark", "bld_panel_silver"
OUT, ROUND, ROOF, CROWN = 0.50, 1.6, 37.2, 37.6    # of the lab wing's coat: distance from the walls, radius of the corners; roof and upper edge
PITCH, THICK = 0.40, 0.055                     # of the fins
AS_FINS = (64, 128, 0, 128)                    # makes the smooth skin about as bright as fins, which shade each other and reflect mostly each other
JOG = ((102.2, 156.7), (103.9, 158.4), (105.6, 160.3))                     # the pod stands back here: no lower fins
# Corners of the lab wing, from the glass slot at the plaza round the outside to the one at the railway, and those of its machine floors on the terrace.
CORNERS = ((146.4, 163.3), (159.4, 177.9), (176.4, 163.4), (157.6, 141.8), (143.6, 129.1), (131.5, 120.0), (134.4, 116.0), (117.5, 105.2), (103.0, 126.5), (106.2, 128.9))
UPPER = ((172.96, 166.34), (112.2, 113.0))


def build(b):
    b.facades()
    b.bands()
    b.roofs()
    b.overhangs()
    b.entrances()
    b.doors()
    b.names()
    pod(b)
    bar(b)


def smooth(t, a, c):
    t = np.clip((t - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def pod(b):
    ring = np.array(b.p.bands[0].polygon.exterior.coords)[:-1]
    order = [tuple(b.p.edges[i][:2]) for i in b.p.bands[0].edges]
    near = lambda q: min(range(len(order)), key=lambda k: math.hypot(order[k][0] - q[0], order[k][1] - q[1]))
    i0, i1 = near((103.9, 132.4)), near((144.8, 168.1))
    pts = [order[k % len(order)] for k in range(i0, i1 + 1 if i1 > i0 else i1 + 1 + len(order))]
    pts = [q for q in pts if all(math.hypot(q[0] - j[0], q[1] - j[1]) > 0.5 for j in JOG)]
    assert len(ring) and len(pts) > 12
    key = ("screen",)
    # From 45 m on a fin is narrower than a pixel.
    b.section(key).lods = [(45.0, ["full"], {}), (320.0, ["mid"], {}), (1e9, ["far"], {})]
    line = None
    for grp, step, su, sl in (("full", PITCH, 9, 4), ("mid", PITCH, 5, 2)):
        P, N, T, a = screens.curve(pts, step)
        line = LineString(P)
        at = lambda q: line.project(Point(q))
        s0, s1, end = at((97.7, 150.9)), at((104.8, 161.4)), a[-1]
        edge = 13.7 - 0.8 * smooth(a, 25, s1) - (13.7 - 0.8 - LOW) * smooth(a, s1 + 2, s1 + 27)                # foot of the upper tier
        gap = 0.35 + 1.25 * smooth(a, 8, s0) - 1.0 * smooth(a, s1, s1 + 12)
        s = np.linspace(0, 1, su)
        Y = edge[:, None] + (TOP - edge)[:, None] * s
        O = np.broadcast_to(1.15 + 1.97 * s - 2.77 * s * s, Y.shape)
        w = np.minimum(1, np.minimum(a, end - a) / 5.0 + 0.35)[:, None]                                       # flatter towards the ends
        m = b.mesh(key, grp)
        kind = dict(depth=0.30, thick=THICK) if grp == "full" else dict(depth=0.30, thick=THICK, sides="lr", lean=THICK / PITCH)
        screens.fins(m, FIN, P, N, T, O * w, Y, **kind)
        low = np.flatnonzero(((a < s0) | (a > s1)) & (edge - gap - LOW > 0.7))
        z = np.linspace(0, 1, sl)
        y1 = (edge - gap)[low]
        screens.fins(m, FIN, P[low], N[low], T[low], (0.62 + 0.35 * z - 0.45 * z * z) * w[low], LOW + (y1 - LOW)[:, None] * z, **kind)
        # dark closing pieces under and between the tiers, and gratings at the floors
        P, N, T, a = P[::4], N[::4], T[::4], a[::4]
        edge, gap, w = edge[::4], gap[::4], w[::4, 0]
        screens.strip(m, DARK, P, N, -0.05, edge + 0.02, 1.30 * w, edge + 0.02, "down")
        screens.strip(m, DARK, P, N, 1.30 * w, edge + 0.02, 1.30 * w, edge + 0.20, "out")
        for lo, hi in ((0, s0), (s1, end)):
            k = np.flatnonzero((a >= lo - 0.01) & (a <= hi + 0.01) & (edge - gap - LOW > 0.7))
            if len(k) > 1:
                top = (edge - gap)[k]
                screens.strip(m, DARK, P[k], N[k], -0.05, top, 0.75 * w[k], top, "up")
                screens.strip(m, DARK, P[k], N[k], -0.05, LOW, 0.72 * w[k], LOW, "down")
                screens.strip(m, DARK, P[k], N[k], 0.72 * w[k], LOW, 0.72 * w[k], LOW + 0.16, "out")
        for l in range(3, 8):
            y = b.floor[l].y - 0.20
            s = np.clip((y - edge) / (TOP - edge), 0, 1)
            o = (1.15 + 1.97 * s - 2.77 * s * s) * w - 0.16
            k = np.flatnonzero(y > edge + 0.6)
            for r in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
                if len(r) > 1:
                    for d, f in ((0.0, "down"), (0.08, "up")):
                        screens.strip(m, DARK, P[r], N[r], -0.02, y + d, o[r], y + d, f)
                    screens.strip(m, DARK, P[r], N[r], o[r], y, o[r], y + 0.08, "out")
    # from very far away the fins are one bronze skin
    P, N, T, a = screens.curve(pts, 3.0)
    for y0, y1, o0, o1 in ((LOW, 13.0, 0.7, 1.3), (13.0, 21.0, 1.3, 1.35), (21.0, TOP, 1.35, 0.35)):
        screens.strip(b.mesh(key, "far"), "bld_bronze_skin", P, N, o0, y0, o1, y1, "out", col=AS_FINS)
    roof_of_pod(b)
    # flat white canopy in the slot between pod and bar
    e = next(e for e in b.p.entrances if math.hypot(*(np.array(b.fr.point(e["edge"], 2, 0)) - (144.6, 164.4))) < 3)
    i, ln = e["edge"], b.p.edge_info[e["edge"]].length
    y = b.floor[2].y - 0.55
    for g in ("full", "mid"):
        b.faces.box((b.cell[i][:2], g), "bld_panel_white", i, -0.6, ln + 1.0, y, y + 0.30, -5.4, 0.0, sides="flrud")
    b.col.frame_box(b.fr, i, -0.6, ln + 1.0, y, y + 0.30, -5.4, 0.0, "metal")


def roof_of_pod(b):
    """A raised white field shaped like an eye with three oval skylights."""
    d = min(b.p.decks, key=lambda d: d.y)
    g = d.polygon.buffer(-10.5).buffer(6.0, quad_segs=8)
    for c in b.p.cores:
        if c.roof and c.floors[-1] == d.level:
            g = g.difference(c.polygon(1.6)).difference(c.front(4.0, 1.4))
    g = max(getattr(g, "geoms", [g]), key=lambda q: q.area).buffer(-1.2).buffer(1.2)
    b.volume(g.simplify(0.08), d.y - 0.02, d.y + 0.75, "bld_panel_white", coping="bld_panel_white")
    for x, z, rx, rz, yaw, h in ((119.5, 145.0, 4.6, 3.1, 40, 2.5), (126.6, 151.4, 3.9, 2.7, 44, 2.9), (133.4, 158.4, 3.4, 2.4, 47, 2.4)):
        oval(b, x, z, rx, rz, math.radians(yaw), d.y + 0.7, h)


def oval(b, x, z, rx, rz, yaw, y, h, n=28):
    """Drum with a slanted glass top."""
    a = np.linspace(0, 2 * math.pi, n + 1)
    c, s = math.cos(yaw), math.sin(yaw)
    f = lambda k: np.column_stack([x + c * rx * k * np.cos(a) - s * rz * k * np.sin(a), z + s * rx * k * np.cos(a) + c * rz * k * np.sin(a)])
    top = y + h + 0.45 * np.cos(a)
    out, inn = f(1.0), f(0.90)
    for g in ("full", "far"):
        m = b.mesh(("roof",), g)
        lo, hi, li = screens.lift(out, y), screens.lift(out, top), screens.lift(inn, top)
        q = np.stack([lo[:-1], lo[1:], hi[1:], hi[:-1]], 1)
        o = np.column_stack([np.cos(a[:-1]) * c - np.sin(a[:-1]) * s, np.zeros(n), np.cos(a[:-1]) * s + np.sin(a[:-1]) * c])
        m.quads("bld_panel_white", screens.towards(q, o))
        up = np.array([0.0, 1, 0])
        m.quads("bld_panel_white", screens.towards(np.stack([hi[:-1], hi[1:], li[1:], li[:-1]], 1), up))
        mid = np.array([x, y + h - 0.06, z])
        lens = np.stack([np.broadcast_to(mid, (n, 3)), li[:-1] - (0, 0.06, 0), li[1:] - (0, 0.06, 0)], 1)
        m.tris("bld_pale_front", lens, up=up)
    r = min(rx, rz) * 0.82
    b.col.box((x, y + h / 2, z), (rx * 0.82, h / 2, r), yaw, "metal")


def bar(b):
    """The laboratory wing: a coat of ribbed metal with rounded corners half a metre in front of the walls. Its lower edge sweeps up over the glass
    beside the slot and round the south corner, ribbon windows are cut into the north-east side, a pale rail marks every floor. The machine floors
    on top stand back from the north-east front. Measured on photographs from Columbus Avenue and from the plaza."""
    p, y7 = b.p, b.floor[7].y
    upper = p.bands[-1].polygon
    terrace = max((d for d in p.decks if d.level == 7), key=lambda d: d.polygon.centroid.x).polygon
    whole = shapely.union_all([g.buffer(0.04, join_style="mitre") for g in (upper, terrace)]).buffer(-0.04, join_style="mitre")
    low, high = (Coat(outline(g, OUT, ROUND, (127.8, 143.8))) for g in (whole, upper))
    A, B, C, D, E, F, G, H, I, K = CORNERS

    def on(u, v, t, coat=low):
        """Way along the coat at t metres from corner u towards v."""
        k = t / math.hypot(v[0] - u[0], v[1] - u[1])
        return coat.at(u[0] + (v[0] - u[0]) * k, u[1] + (v[1] - u[1]) * k)
    fl = {l: b.floor[l].y for l in range(1, 9)}
    first, last, foot, cap = low.at(*A) - 0.1, low.at(*I) + 0.7, fl[2] - 0.03, y7 + 1.02
    sweep = rounded(Polygon([(first - 9, -9), (first - 9, y7 + 0.15), (on(A, B, 2.0), y7 + 0.15), (on(A, B, 7.5), fl[4] - 0.05), (on(B, C, 5.7), fl[4] - 0.05), (on(B, C, 9.6), foot),
                             (last + 9, foot), (last + 9, -9)]), 0.9)
    bay = box(on(E, F, 0.25), foot - 1, on(E, F, 14.9), y7 - 0.3)                                      # the stair behind glass on the north-east side
    ribbons = []
    for l in range(2, 7):
        y0, y1 = fl[l] + 0.78, fl[l] + 2.93
        ribbons.append(rounded(Polygon([(on(C, D, 4.6), y0), (on(D, E, 17.7), y0), (on(D, E, 17.7), y1), (on(C, D, 1.7), y1)]), 0.35))
        ribbons += [rounded(box(on(u, v, c), y0, on(u, v, e), y1), 0.35) for u, v, c, e in ((F, G, 1.3, 3.6), (G, H, 1.25, 18.85), (H, I, 1.25, 24.45))]
    g = box(first, 0, last, cap).difference(shapely.union_all([sweep, bay, *ribbons]))
    # Where rooms lie behind it the ribs stand apart.
    open_ = g.intersection(box(first, 0, on(B, C, 13.9), y7))
    glass = []
    for o in p.openings:
        q = p.edges[o.edge]
        if o.kind == "window" and p.edge_info[o.edge].band == 0 and whole.exterior.distance(Point((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)) < 0.05:
            s0, s1 = sorted(on(q[:2], q[2:4], v) for v in (o.x0, o.x1))
            glass.append(box(s0 - 0.02, fl[o.floor] + o.sill - 0.02, s1 + 0.02, fl[o.floor] + o.head + 0.02))
    glass = shapely.union_all(glass)
    key = ("coat",)
    b.section(key).lods = [(220.0, ["full"], {}), (1e9, ["far"], {})]
    full, far = b.mesh(key), b.mesh(key, "far")
    for m in (full, far):
        low.face(m, RIBS_OPEN, open_)
        low.face(m, RIBS, g.difference(open_))
        for y in (fl[l] for l in range(3, 8)):
            low.face(m, RAIL, g.intersection(box(first, y - 0.16, last, y + 0.10)), 0.02)
        low.face(m, RAIL, box(on(B, C, 16.4), cap - 0.18, on(H, I, 10.4), cap + 0.02), 0.03)              # along the terrace
    low.face(full, DARK, g, -0.01, back=True)
    low.rims(full, g, [sweep, bay], RAIL, 0.30, 0.05, OUT - 0.02, DARK)
    low.rims(full, g, ribbons, RAIL, 0.07, 0.03, OUT - 0.02, DARK)
    # The glass goes on behind the edges of the coat.
    behind = shapely.union_all([*ribbons, sweep.buffer(2.2).intersection(box(first, foot, on(B, C, 14.0), y7 - 0.4))]).difference(glass)
    low.face(full, "bld_glass_dark", behind.intersection(shapely.union_all([g, *ribbons])), -OUT + 0.015)
    low.solid(b.col, g.simplify(0.05))

    # The machine floors
    inner = upper.buffer(-0.36, join_style="mitre")
    cut = LineString([(100.0, 142.2), (142.0, 115.2)])                                                 # north of it lies an open yard with the head of the stair
    halves = sorted(shapely.get_parts(shapely.difference(inner, cut.buffer(0.15, cap_style="flat"))), key=lambda q: q.area)
    yard, roof = halves[-2], halves[-1]
    deck = max(d.y for d in p.decks)
    n = high.k[-1]
    apart = shapely.union_all([box(0, y7 + 0.03, high.at(*A), 99), box(high.at(*UPPER[0]) - 0.9, y7 + 0.03, high.at(*UPPER[1]) + 0.9, 99), box(high.at(*K), y7 + 0.03, n, 99)])
    h = shapely.union_all([box(0, cap, n, CROWN), apart.intersection(box(0, 0, n, CROWN))])
    for m in (full, far):
        high.face(m, RIBS, h)
        high.face(m, RAIL, box(0, 31.4 - 0.16, n, 31.4 + 0.10), 0.02)
        high.face(m, RAIL, box(0, CROWN - 0.20, n, CROWN + 0.02), 0.03)
    s0 = high.at(119.0, 137.0)
    louvre = box(s0, 33.0, s0 + 9.6, CROWN - 0.75)
    for y in np.arange(33.12, CROWN - 0.8, 0.24):
        high.face(full, "bld_louver", box(s0, y, s0 + 9.6, y + 0.10), 0.06)
    high.face(full, DARK, louvre, 0.02)
    high.solid(b.col, h)
    skin = lambda q, r: q.buffer(OUT - ROUND, join_style="mitre").buffer(ROUND, quad_segs=4).buffer(0.03).difference(r)
    lid = skin(whole, whole.buffer(-0.36, join_style="mitre")).difference(skin(upper, Polygon())).intersection(terrace.buffer(2.0))
    crown = skin(upper, yard).difference(roof)
    for q in polygons(lid):
        for grp in ("full", "far"):
            b.mesh(key, grp).flat(RAIL, q, cap + 0.02)
        ring_wall(b, key, q, cap - 0.14, cap + 0.02, RAIL, groups=("full",))
        b.col.flat(q, cap + 0.02, "metal")
    for grp in ("full", "far"):
        b.mesh(key, grp).flat(RAIL, crown, CROWN + 0.02)
        b.mesh(key, grp).flat("roof_membrane", roof, ROOF)
    b.col.flat(crown, CROWN + 0.02, "metal")
    b.col.flat(roof, ROOF, "concrete")
    ring_wall(b, key, roof, ROOF, CROWN + 0.02, SKIN, inwards=True)
    ring_wall(b, key, yard, deck, CROWN + 0.02, SKIN, inwards=True)
    equipment(b, ROOF, deck)


def equipment(b, y, yard):
    """White exhaust drums on the roof of the lab wing and a few boxes, one of them in the yard."""
    e, r = np.array([13.0, 15.5]) / math.hypot(13.0, 15.5), None
    r = np.array([-e[1], e[0]])
    for k in range(8):
        q = np.array([151.5, 157.5]) + e * (2.9 * (k // 2)) + r * (1.5 if k % 2 else -1.5)
        for g, n in (("full", 16), ("far", 6)):
            m = b.mesh(("roof",), g)
            m.cylinder("bld_panel_white", (q[0], q[1]), 1.05, y, y + 2.5, n, top=False)
            m.cylinder("bld_panel_white", (q[0], q[1]), 1.05, y + 2.5, y + 3.1, n, r1=0.62, top=False)
            m.cylinder("bld_panel_white", (q[0], q[1]), 0.62, y + 3.1, y + 4.0, n, top=True)
        # Eight sides, not a box: between two drums there is 0.8 m, and whoever lands in the middle has to get out again.
        a = np.radians(np.arange(9) * 45 + 22.5)
        lo, hi = (np.column_stack([q[0] + s * np.cos(a), np.full(9, y + h), q[1] + s * np.sin(a)]) for s, h in ((1.02, 0.0), (1.02, 2.5)))
        up, top = (np.column_stack([q[0] + 0.6 * np.cos(a), np.full(9, y + h), q[1] + 0.6 * np.sin(a)]) for h in (3.1, 4.0))
        for i in range(8):
            for u, v in ((lo, hi), (hi, up), (up, top)):
                b.col.quad(u[i], v[i], v[i + 1], u[i + 1], "metal")
            b.col.tris([[q[0], y + 4.0, q[1], *top[i + 1], *top[i]]], "metal")
    for kind, x, z, w, d, h in (("rtu", 160.8, 168.3, 4.2, 2.0, y), ("chiller", 163.8, 164.5, 3.6, 2.2, y), ("rtu", 118.2, 121.2, 3.6, 1.9, yard)):
        b.unit(kind, x, z, h, w, d, math.atan2(e[1], e[0]))
