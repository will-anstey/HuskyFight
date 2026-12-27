"""EXP: dark glass and charcoal panels behind polished steel tubes. The tubes run level over the front and fan out towards the
north corner, where they reach the roof; a second, denser set wraps the stair tower beside the entrance slot."""
import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point

import glasswall
import screens

STEEL, FOOT = "bld_steel", 4.45
HEIGHT = [((80.3, 241.8), 37.0), ((110.0, 218.5), 37.0), ((107.0, 204.8), 38.0), ((101.5, 196.4), 39.5), ((71.7, 170.5), 55.6), ((65.9, 171.9), 55.8), ((54.5, 185.6), 54.5), ((49.9, 191.8), 53.3),
          ((35.4, 218.9), 47.2), ((36.0, 225.0), 46.4), ((48.2, 242.2), 46.0)]          # upper edge of the tubes along the outline


def build(b):
    p = b.p
    b.facades()
    b.bands()
    b.roofs()
    b.overhangs()
    b.kit()
    b.entrances()
    b.doors()
    b.sill(2, 23)
    b.names()
    key = ("screen",)
    b.section(key).lods = "hi"
    outline = p.bands[0].polygon
    line = screens.ring(outline, 0.24, 1.2, HEIGHT[0][0])
    at = [line.project(Point(q)) for q, _ in HEIGHT]
    at[0] = 0.0
    assert all(c > a for a, c in zip(at, at[1:])), at
    stop = at[-1] - 0.5
    doors = [line.project(Point(e["x"], e["z"])) if "x" in e else line.project(Point(b.fr.point(e["edge"], (e["x0"] + e["x1"]) / 2, 0.0))) for e in p.entrances if b.floor[e.get("level", 1)].y > 2]
    for grp, step, facets, every in (("full", 3.2, 3, 1), ("mid", 6.0, 2, 1), ("far", 12.0, 1, 3)):
        P, M, N, s = screens.corners(line if grp == "full" else line.simplify(0.25), 0.55, stop, step)
        fine = np.linspace(0, stop, 400)
        soft = np.convolve(np.pad(np.interp(fine, at, [h for _, h in HEIGHT]), 14, mode="edge"), np.ones(29) / 29, "valid")
        top = np.interp(s, fine, soft)
        K = round((37.0 - FOOT) / 0.80)
        k = np.arange(0, K + 1, every)
        Y = FOOT + (top - FOOT)[None] * (k[:, None] / K)
        Y = waves(Y, k, s, at)
        gone = np.zeros(Y.shape, bool)
        for q in doors:
            gone |= (np.abs(s - q)[None] < 3.4) & (Y < 7.7)
        m = b.mesh(key, grp)
        full = ~gone.any(1)
        kw = dict(height=0.42 if every == 1 else 1.0, depth=0.30, facets=facets, back=grp == "full")
        screens.tubes(m, STEEL, P, M, N, Y[full], **kw)
        for r in np.flatnonzero(~full):
            run = np.flatnonzero(~gone[r])
            for part in np.split(run, np.flatnonzero(np.diff(run) > 1) + 1):
                if len(part) > 1:
                    screens.tubes(m, STEEL, P[part], M[part], N[part], Y[r][part][None], **kw)
        tower(b, m, grp, every, facets)
    walls(b)
    terrace(b)


def waves(Y, k, s, at):
    """Neighbouring tubes part here and there and leave long lens-shaped openings, most of them on the north side."""
    rnd = np.random.default_rng(11)
    K, end = k.max(), at[-1]
    for n in range(26):
        lo, hi = (0.42, 1.0) if n % 3 else (0.0, 0.42)
        a, r, len_, amp = end * rnd.uniform(lo, hi), rnd.uniform(3, K - 3), rnd.uniform(4, 8), rnd.uniform(0.22, 0.40)
        g = np.exp(-((s - a) / len_) ** 2)[None]
        d = (k - r)[:, None]
        Y = Y + amp * g * np.sign(d) * np.exp(-(d / 2.2) ** 2)
    return np.sort(Y, axis=0)


def tower(b, m, grp, every, facets):
    line = screens.ring(b.p.bands[0].polygon, 0.24, 1.6, (46.9, 243.2))
    end = line.project(Point(75.5, 244.9))
    P, M, N, s = screens.corners(line if grp == "full" else line.simplify(0.25), 0.3, end, 4.0 if grp == "full" else 8.0)
    y = np.arange(FOOT, 57.3, 0.64 * every)
    screens.tubes(m, STEEL, P, M, N, np.repeat(y[:, None], len(P), 1), height=0.36 if every == 1 else 0.9, depth=0.28, facets=facets, back=grp == "full")


def walls(b):
    """Joints of the charcoal panels, the louvre field beside the west corner and the glass rail of the terrace."""
    p = b.p
    last = len(p.bands) - 1
    es = [i for i, e in enumerate(p.edge_info) if e.band == last]
    glasswall.seams(b, es, list(np.arange(42.6, 56.4, 1.25)), pitch=2.4, mat="bld_seam_dark", t=0.02)
    i = next((i for i in es if 295 < p.edge_info[i].azimuth < 301 and p.edge_info[i].length > 20), None)
    if i is not None:
        ln = p.edge_info[i].length
        x0, x1, y0, y1 = ln - 14.5, ln - 3.0, 49.6, 55.2
        key = b.cell[i][:2]
        for g in ("full", "mid", "far"):
            b.faces.box((key, g), "metal_black", i, x0, x1, y0, y1, -0.03, 0.0, sides="flrud")
        x = np.arange(x0 + 0.2, x1, 0.45)
        b.faces.box((key, "full"), "bld_panel_charcoal", np.full(len(x), i), x, x + 0.14, np.full(len(x), y0), np.full(len(x), y1), np.full(len(x), -0.16), np.full(len(x), -0.03), sides="flr")
    d = min(p.decks, key=lambda d: d.y)
    rim = [i for i, e in enumerate(p.edge_info) if e.band == 0 and any(k is d for _, _, k in b.tops[i])]
    for i in rim:
        for x0, x1, k in b.tops[i]:
            u = np.arange(x0, x1 + 0.09, 0.1)                    # not along the closed strip beside the upper floor
            u = u[[k is d and d.polygon.contains(Point(b.fr.point(i, v, 1.08))) for v in u]]
            x0, x1 = (max(x0, u[0]), min(x1, u[-1])) if len(u) else (x0, x0)
            if k is d and x1 - x0 > 0.3:
                n = max(1, round((x1 - x0) / 1.8))
                x = np.linspace(x0, x1, n + 1)
                y = d.y + d.parapet
                b.faces.add((("roof",), "full"), "glass_clear", np.full(n, i), 0, x[:-1], x[1:], np.full(n, y), np.full(n, y + 0.75), np.full(n, 0.12))
                b.faces.add((("roof",), "full"), "glass_clear", np.full(n, i), 1, x[:-1], x[1:], np.full(n, y), np.full(n, y + 0.75), np.full(n, 0.132))
                b.faces.box((("roof",), "full"), "bld_frame_silver", np.full(n + 1, i), x - 0.025, x + 0.025, np.full(n + 1, y), np.full(n + 1, y + 0.80), np.full(n + 1, 0.10), np.full(n + 1, 0.17), sides="fblru")
                b.col.frame_box(b.fr, i, x0, x1, y, y + 0.8, 0.09, 0.16, "glass")


def terrace(b):
    """Roof garden of level 8: grey pavers, two raised beds with pines, seats and tables. The way to the door stays free."""
    p = b.p
    d = min(p.decks, key=lambda d: d.y)
    door = next(q for q in p.doors if q.floor == d.level)
    x0, z0 = door.position[0], door.position[2]
    out = np.array([-math.sin(door.yaw), math.cos(door.yaw)])
    way = LineString([(x0, z0), tuple(np.array([x0, z0]) + out * 5.0)]).buffer(1.6)
    top = d.y + 0.015
    b.mesh(("roof",)).flat("paver_grey", d.polygon.buffer(-0.32), top)
    inner = d.polygon.buffer(-1.3)
    beds = [Point(0, 0).buffer(1, 6), Point(0, 0).buffer(1, 6), Point(0, 0).buffer(1, 6)]
    for k, (q, (x, z, rx, rz, yaw)) in enumerate(zip(beds, ((104.6, 214.6, 4.6, 1.7, -38), (90.6, 230.0, 5.4, 1.6, -38), (88.8, 220.4, 3.2, 1.3, 62)))):
        q = affinity.translate(affinity.rotate(affinity.scale(q, rx, rz), yaw, origin=(0, 0)), x, z).intersection(inner).difference(way)
        if q.is_empty or q.geom_type != "Polygon" or q.area < 3:
            continue
        beds[k] = q
        b.slab(q, top - 0.02, top + 0.45, "world_weathering_steel", "mulch", key=("roof",))
        a = np.radians(yaw)
        for j, u in enumerate(np.linspace(-0.62, 0.62, 3 if rx > 4 else 2)):
            v = (x + math.cos(a) * rx * u, z + math.sin(a) * rx * u)
            if q.buffer(-0.5).contains(Point(v)):
                put(b, "tree_pine" if (j + k) % 2 else "tree_small", v[0], v[1], top + 0.42, 1.3 * j + k, 0.42 if (j + k) % 2 else 0.7)
            w = (x + math.cos(a) * rx * (u + 0.28), z + math.sin(a) * rx * (u + 0.28))
            if q.buffer(-0.45).contains(Point(w)):
                put(b, "shrub", w[0], w[1], top + 0.45, 2.0 * j, 0.8)
    taken = shapely.union_all([way, *[q for q in beds if q.area > 3.3]]).buffer(0.6)
    rnd = np.random.default_rng(5)
    done, kinds = [], ["table_round", "chair_adirondack_cream", "table_round", "bench_stone", "chair_adirondack", "table_round", "chair_adirondack_cream", "bench_stone", "chair_adirondack", "table_round"]
    lo, hi = np.array(inner.bounds[:2]), np.array(inner.bounds[2:])
    for kind in kinds:
        r = 1.5 if kind == "table_round" else 0.95
        for _ in range(200):
            c = lo + (hi - lo) * rnd.random(2)
            q = Point(c).buffer(r)
            if inner.contains(q) and not taken.intersects(q) and all(q.distance(o) > 0.3 for o in done):
                done.append(q)
                yaw = rnd.uniform(0, 6.28)
                put(b, kind, c[0], c[1], top, yaw)
                if kind == "table_round":
                    for j in range(3):
                        g = yaw + j * 2.094
                        put(b, "chair_cafe_black", c[0] + 0.86 * math.sin(g), c[1] - 0.86 * math.cos(g), top, g + math.pi + rnd.uniform(-0.2, 0.2))
                break


def put(b, name, x, z, y, yaw, k=1.0):
    """A prop on the roof; yaw 0 faces north."""
    c, s = math.cos(yaw) * k, math.sin(yaw) * k
    order = list(b.secs)
    b.part.instances.append((name, (c, 0.0, -s, x, 0.0, k, 0.0, y, s, 0.0, c, z), order.index(("roof",))))
