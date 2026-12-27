"""Closed buildings around the campus, grouped into tiles: row houses, apartment blocks, institutions, towers.

    import plan, neighbours
    parts = neighbours.build_tiles(plan.plan_all())          # {"nb_2_3": shell.Part, ...}, used by build.py

Every OpenStreetMap building that is not a campus building of its own becomes one or more masses with the measured
heights of Data/gis/heights.json. Walls that touch a neighbour are left out. The facades have two levels of detail: recessed
windows, doors, stoops and cornices up to about 90 m, flat walls with window panes in front of them beyond that.
"""
import json
import math
import os
import random
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

import plan as P
from meshkit import DOWN, FRONT, BACK, LEFT, RIGHT, UP, Faces, Frames, wall_grid

TILE, CELL = 200.0, 50.0
PLAY = box(-536, -444, 536, 500)                 # playBounds in campus.json. Whoever is inside can touch a house and land on it
NEAR_REACH = 12.0                                # buildings farther outside the play area get the far version only, without a roof to stand on
CORE = box(-505, -405, 505, 500)                 # the houses in the strip around it have simpler windows
NEAR = 90.0
PITS = {"r63938.12.0"}                           # roofs whose only free side leads into a light well (Museum of Fine Arts)
CLIMB = 1.25                                     # players climb ledges up to 1.32 m
SKIP = {"r9668821", "r20296998", "w181006717", "w1468550718", "w1486700520", "w1486700521"}      # Ruggles and its platform roofs (outdoor.py), the two building sites
SKIP_KINDS = {"roof", "service", "toilets", "outbuilding", "train_station"}
DRIVE = {"primary", "secondary", "tertiary", "residential", "unclassified", "trunk", "pedestrian", "busway"}
SHOPS = {"Massachusetts Avenue", "Westland Avenue", "Huntington Avenue"}

BRICKS = (("brick_red", 10), ("brick_dark", 1.2), ("brick_tan", 1.6), ("brick_buff", 1.4))
DOORS = ("wood_dark", "metal_black", "wood_oak", "bld_panel_red", "bld_panel_slate", "bld_panel_blue")
CORNICES = ("stucco_cream", "bld_panel_charcoal", "roof_copper", "limestone", "bld_frame_bronze", "brick")

# pitch and size of the windows, height of the ground floor above the street, storey height, free height below the roof edge
KINDS = {
    "row": dict(pitch=2.0, w=0.95, h=1.85, sill=0.75, base=1.25, ftf=3.35, top=0.75, corner=0.5),
    "apart": dict(pitch=2.5, w=1.05, h=1.65, sill=0.80, base=0.75, ftf=3.15, top=0.8, corner=0.7),
    "modern": dict(pitch=2.9, w=1.5, h=1.45, sill=0.85, base=0.3, ftf=2.95, top=0.6, corner=0.9),
    "block": dict(pitch=3.3, w=1.9, h=2.0, sill=0.95, base=0.4, ftf=3.9, top=0.9, corner=1.0),
    "hall": dict(pitch=4.6, w=1.9, h=4.2, sill=1.8, base=0.9, ftf=7.0, top=2.4, corner=1.8),
    "museum": dict(pitch=7.5, w=1.7, h=3.4, sill=2.2, base=0.8, ftf=8.0, top=2.6, corner=2.5),
    "tower": dict(pitch=3.1, w=2.1, h=1.7, sill=0.75, base=0.4, ftf=3.15, top=1.2, corner=0.8),
    "glass": dict(pitch=1.6, w=1.5, h=2.5, sill=0.35, base=0.3, ftf=3.3, top=1.4, corner=0.05),
    "shed": dict(pitch=6.0, w=2.2, h=1.2, sill=2.2, base=0.15, ftf=5.5, top=0.7, corner=1.6),
    "small": dict(pitch=3.2, w=1.0, h=1.2, sill=1.0, base=0.15, ftf=3.0, top=0.5, corner=0.8),
    "church": dict(pitch=3.6, w=1.3, h=4.0, sill=1.8, base=0.6, ftf=9.0, top=1.6, corner=1.2),
}


class Mass:
    """One volume: outline, height and how it looks."""

    def __init__(self, id, poly, h, tags, y=0.0):
        self.id, self.poly, self.h, self.tags, self.y = id, P.orient(poly, -1.0), h, tags, y
        self.seed = zlib.crc32(id.encode())
        self.rnd = random.Random(self.seed)
        self.street = tags.get("addr:street") or ""
        self.near = self.poly.distance(PLAY) < NEAR_REACH
        self.plain = not self.poly.intersects(CORE)


def pick(rnd, table):
    return rnd.choices([k for k, _ in table], [w for _, w in table])[0]


# ---------------------------------------------------------------- what stands there

def masses(plans):
    import campus_table
    src = P.osm_buildings()
    gis = json.load(open(os.path.join(P.ROOT, "Data/gis/heights.json")))["buildings"]
    used = {i for s in campus_table.table() for i in (s["osm"] if isinstance(s["osm"], (list, tuple)) else [s["osm"]])}
    campus = [p.footprint for p in plans.values()]
    tree = STRtree(campus)
    out = []
    for k, (t, g) in src.items():
        if k in used or k in SKIP or "building" not in t or t["building"] in SKIP_KINDS:
            continue
        hit = [campus[i] for i in tree.query(g)]
        if hit:
            u = unary_union(hit)
            if g.intersection(u).area > 0.4 * g.area:
                continue
            g = g.difference(u.buffer(0.02))
        rows = gis.get(k, [])
        for n, (q, h) in enumerate(split_heights(g, rows, t)):
            for m, s in enumerate(P.polygons(q)):
                s = shapely.remove_repeated_points(s.simplify(0.12), 0.08)
                s = Polygon(s.exterior, [r for r in s.interiors if Polygon(r).area > 14])
                if s.is_valid and s.area > 14 and not s.buffer(-0.7).is_empty:
                    out.append(Mass(f"{k}.{n}.{m}", s, h, t))
    return out


def split_heights(g, rows, tags):
    """[(polygon, height)] of a building from the measured parts of the two city layers."""
    default = float(tags.get("building:levels") or 3) * 3.4 + 0.8 if tags["building"] != "yes" or "building:levels" in tags else (4.0 if g.area < 90 else 9.5)
    if not rows:
        return [(g, default)]
    by = {}
    for r in rows:
        by.setdefault(r["src"], []).append(r)
    best = max(by.values(), key=lambda v: (min(1.0, sum(r["area"] for r in v) / g.area) > 0.55, len(v) if g.area > 900 else -len(v), v[0]["src"] == "R"))
    best = [r for r in best if r["h"] > 2.2] or best
    hs = [r["h"] for r in best]
    if g.area < 900 or len(best) == 1 or max(hs) - min(hs) < 2.6:
        big = max(best, key=lambda r: r["area"])
        return [(g, max(3.0, big["h"]))]
    out, rest = [], g
    areal = lambda q: unary_union(P.polygons(q)) if not q.is_empty else Polygon()
    opened = lambda q, d: areal(areal(q.buffer(-d, join_style="mitre").buffer(d, join_style="mitre")).intersection(areal(q)))
    for r in sorted(best, key=lambda r: -r["h"]):
        q = Polygon(r["ring"]).buffer(0)
        a = opened(areal(rest.intersection(q.buffer(0.25, join_style="mitre"))), 0.6)
        if a.area > 45:
            out.append((a, max(3.0, r["h"])))
            rest = areal(rest.difference(a))
    low = min(hs)
    for q in P.polygons(opened(rest, 0.5)):
        if q.area > 30:
            out.append((q, max(3.0, low)))
    return out or [(g, max(hs))]


def region(m):
    c = m.poly.centroid
    if c.y > 230 and c.x > -120:
        return "lower"                                  # Lower Roxbury: post-war housing
    if c.x < -190 and c.y > 230:
        return "hill"                                   # Mission Hill and Whittier Street
    return "old"                                        # Fenway, Saint Botolph and the South End


def dress(m, party):
    """Chooses the kind and the materials of a mass."""
    t, r, A = m.tags, m.rnd, m.poly.area
    c = shapely.minimum_rotated_rectangle(m.poly).exterior.coords
    s = sorted(math.hypot(c[i][0] - c[i + 1][0], c[i][1] - c[i + 1][1]) for i in (0, 1))
    b, name, where = t["building"], (t.get("name") or ""), region(m)
    if name in NAMED or m.id.split(".")[0] in NAMED:
        d = dict(NAMED.get(name) or NAMED[m.id.split(".")[0]])
        m.kind = d.pop("kind")
    else:
        d = {}
        if b == "church" or "Church" in name or "Cathedral" in name:
            m.kind = "church"
        elif m.h > 29:
            m.kind = "tower"
        elif A < 150 and m.h < 6.5:
            m.kind = "small"
        elif where == "old" and A < 330 and m.h > 6.5 and (party > 0.16 or s[0] < 8.5):
            m.kind = "row"
        elif A > 1100 and m.h < 8.5:
            m.kind = "shed"
        elif where != "old" and (b in ("apartments", "residential", "yes")) and A < 2600:
            m.kind = "modern"
        elif A < 1700 or b in ("apartments", "residential", "dormitory"):
            m.kind = "apart"
        else:
            m.kind = "block"
    k = m.kind
    wall = {"row": pick(r, BRICKS), "apart": pick(r, (("brick_red", 5), ("brick_tan", 2.5), ("brick_buff", 2.5), ("brick_dark", 0.8), ("limestone", 0.5))),
            "modern": pick(r, (("brick_red", 5), ("brick_tan", 2), ("stucco_cream", 1), ("brick_dark", 1))), "block": pick(r, (("brick_red", 3), ("brick_tan", 2), ("limestone", 2), ("concrete_panel", 2))),
            "tower": pick(r, (("concrete_panel", 3), ("brick_tan", 2), ("concrete_smooth", 2))), "glass": "bld_glass_blue", "shed": pick(r, (("brick_red", 3), ("concrete_panel", 2), ("brick_tan", 2))),
            "small": pick(r, (("brick_red", 3), ("stucco_cream", 1), ("brick_tan", 1))), "church": "brick_red", "hall": "limestone", "museum": "limestone"}[k]
    m.look = dict(wall=wall, trim="limestone" if wall in ("brick_red", "brick_dark") and r.random() < 0.6 else "stucco_cream" if k == "row" else "concrete_smooth" if where != "old" else "limestone",
                  frame=r.choice(("window_frame_dark", "window_frame_dark", "window_frame_white", "window_frame_bronze")) if k in ("row", "apart", "small", "modern") else "window_frame_dark",
                  cornice=r.choice(CORNICES) if k in ("row", "apart") and where == "old" else None, coping="limestone" if where == "old" else "metal_panel_dark",
                  door=r.choice(DOORS), roof=r.choice(("roof_membrane", "roof_gravel", "roof_membrane")), lintel=where == "old" and k in ("row", "apart"),
                  ground=None, mansard=k == "row" and m.h > 10.5 and r.random() < 0.34, chimney=k == "row" or (k == "apart" and where == "old"), bays=False, stone=0.0)
    m.look.update(d)
    if m.look["cornice"] == "brick":
        m.look["cornice"] = wall
    p = dict(KINDS[k])
    p.update({a: m.look.pop(a) for a in list(m.look) if a in p and a != "h"})
    m.p = p
    if k == "glass":
        m.look.update(frame="bld_frame_silver", lintel=False)


# Buildings that people know. Heights and outlines come from the city data.
NAMED = {
    "Museum of Fine Arts": dict(kind="museum", wall="granite_grey", trim="granite_grey", cornice="granite_grey", coping="granite_grey", roof="roof_membrane", chimney=False),
    "Jordan Hall Building": dict(kind="block", wall="brick_tan", trim="limestone", cornice="limestone", stone=4.6, pitch=3.4, w=1.7, ftf=4.4, sill=1.0),
    "Symphony Hall": dict(kind="hall", wall="brick_red", trim="limestone", cornice="limestone", chimney=False),
    "Horticultural Hall": dict(kind="hall", wall="brick_red", trim="limestone", cornice="limestone"),
    "The Lyra": dict(kind="glass", wall="bld_glass_blue"),
    "St. Botolph Building": dict(kind="tower", wall="concrete_panel"),
    "271 Huntington": dict(kind="shed", wall="limestone", pitch=4.0, w=2.6, sill=0.6, ftf=4.2, ground="shop"),
    "Huntington Avenue Theatre": dict(kind="hall", wall="brick_red", trim="limestone", cornice="limestone", pitch=3.4),
    "Boston Police Department Headquarters": dict(kind="block", wall="granite_grey", trim="limestone", cornice=None),
    "Annunciation Greek Orthodox Cathedral of New England": dict(kind="church", wall="limestone", trim="limestone"),
    "New England Conservatory of Music Residence Hall": dict(kind="block", wall="brick_tan", trim="metal_panel_dark", cornice=None, ftf=3.2, h=1.8, w=1.6),
    "Empire Insurance": dict(kind="modern", wall="brick_red"),
}


# ---------------------------------------------------------------- building the tiles

class Tiles:
    def __init__(self):
        from shell import Meshes
        self.secs, self.fr = {}, Frames()
        self.faces = Faces(self.fr, 0.0)
        self.meshes = Meshes(self)
        self.parts = {}

    def section(self, key):
        """key = (tile i, tile j, cell a, cell b)"""
        if key not in self.secs:
            from shell import Section
            self.secs[key] = Section(f"block {key[2]} {key[3]}", "exterior")
        return self.secs[key]

    def part(self, key):
        from shell import Part
        return self.parts.setdefault(key[:2], Part())

    def finish(self):
        self.faces.flush(self.meshes)
        out = {}
        index = {}
        for key, s in sorted(self.secs.items()):
            p = self.part(key)
            index[key] = len(p.sections)
            near = s.groups.get("near")
            s.lods = [(NEAR, ["near"], {}), (1e9, ["far"], {})] if near is not None and near.triangles() else [(1e9, ["far"], {})]
            p.sections.append(s)
        for (i, j), p in self.parts.items():
            if p.sections:
                p.lights = [q[:14] + (float(index[q[14]]), q[15]) for q in p.lights]
                p.name = "Boston"
                out[f"nb_{i}_{j}"] = p
        return out


def key_of(m):
    c = m.poly.centroid
    i, j = int((c.x + 800) // TILE), int((c.y + 800) // TILE)
    return i, j, int((c.x + 800 - i * TILE) // CELL), int((c.y + 800 - j * TILE) // CELL)


def streets():
    """(tree, lines, names, half widths) of the roads that have house fronts."""
    from outdoor_osm import Osm
    from outdoor_roads import spec
    ls, names, half = [], [], []
    for w in Osm().ways:
        if w["highway"] in DRIVE and len(w.pts) > 1:
            s = spec(w)
            ls.append(w.line)
            names.append(w["name"] or "")
            half.append(max(s["l"], s["r"]))
    return STRtree(ls), ls, names, half


def build_tiles(plans):
    ms = masses(plans)
    T = Tiles()
    solids = [(m.poly, m.h) for m in ms] + [(p.footprint, p.height) for p in plans.values()]
    tree = STRtree([s[0] for s in solids])
    fat = {}
    road = streets()
    for n, m in enumerate(ms):
        edges = outline(m, n, tree, solids, fat)
        total = sum(e["len"] for e in edges)
        party = sum(b - a for e in edges for a, b, h, _ in e["cover"] if h > 3) / max(total, 1)
        dress(m, party)
        front(m, edges, road)
        emit(T, m, edges)
    return T.finish()


def outline(m, n, tree, solids, fat):
    """Edges of a mass with the parts of them that neighbours cover."""
    out = []
    for r, ring in enumerate([m.poly.exterior, *m.poly.interiors]):
        c = np.array(ring.coords)[:-1]
        k = len(c)
        e = np.roll(c, -1, 0) - c
        ln = np.hypot(*e.T)
        u = 0.0
        ids = []
        for i in range(k):
            if ln[i] < 0.04:
                continue
            d = e[i] / ln[i]
            nr = np.array([-d[1], d[0]])
            a, b = c[i], c[(i + 1) % k]
            cover = []
            if ln[i] > 0.3:
                q = LineString([a + nr * 0.35 + d * 0.06, b + nr * 0.35 - d * 0.06])
                for j in tree.query(q):
                    if j == n:
                        continue
                    if j not in fat:
                        fat[j] = solids[j][0].buffer(0.25, join_style="mitre")
                    g = q.intersection(fat[j])
                    for s in getattr(g, "geoms", [g]):
                        if s.geom_type == "LineString" and s.length > 0.25:
                            t = sorted((np.array(p) - a) @ d for p in (s.coords[0], s.coords[-1]))
                            t = [0.0 if t[0] < 0.4 else t[0], ln[i] if t[1] > ln[i] - 0.4 else t[1]]
                            w = max(solids[j][0].distance(Point(a + d * v)) for v in (t[0] + 0.05, (t[0] + t[1]) / 2, t[1] - 0.05))
                            cover.append((float(t[0]), float(t[1]), solids[j][1], float(w)))
            ids.append(len(out))
            out.append(dict(a=a, b=b, len=float(ln[i]), d=d, n=nr, u=u, cover=cover, ring=r))
            u += ln[i]
        for x, y in zip(ids, ids[1:] + ids[:1]):                         # tan(half angle) at the start of an edge, positive when convex
            p, q = out[x], out[y]
            s, co = -float(q["d"] @ p["n"]), float(p["d"] @ q["d"])
            q["turn"], q["prev"], p["next"] = float(np.clip(s / max(1 + co, 0.05), -4, 4)), x, y
    return out


def spans(e, h):
    """[(x0, x1, height of whatever covers it, width of the slit in between)] along an edge; free parts have height 0."""
    cut = sorted({0.0, e["len"], *[v for c in e["cover"] for v in c[:2]]})
    out = []
    for a, b in zip(cut, cut[1:]):
        if b - a < 0.05:
            continue
        m = (a + b) / 2
        c, gap = max([q[2:] for q in e["cover"] if q[0] - 0.02 <= m <= q[1] + 0.02], default=(0.0, 0.0))
        if out and abs(out[-1][2] - c) < 0.2:
            out[-1][1], out[-1][3] = b, max(gap, out[-1][3])
        else:
            out.append([a, b, c, gap])
    return out


def front(m, edges, road):
    """Marks the edges that face a street, and how far the pavement reaches in front of them."""
    tree, ls, names, half = road
    best = []
    for e in edges:
        e["front"], e["room"], e["road"] = False, 0.0, ""
        free = sum(b - a for a, b, h, _ in spans(e, m.h) if h == 0)
        if free < 1.0 or e["ring"]:
            continue
        mid = (e["a"] + e["b"]) / 2
        q = Point(mid + e["n"] * 0.5)
        near = None
        for j in tree.query(q.buffer(26)):
            g = ls[j]
            p = g.interpolate(g.project(q))
            v = np.array([p.x, p.y]) - mid
            dist = float(np.hypot(*v))
            if dist > 26 or v @ e["n"] < 0.72 * dist:
                continue
            s = dist - half[j] * (1.0 if names[j] else 0.6) + (4 if not names[j] else 0) - (2.5 if names[j] == m.street else 0)
            if near is None or s < near[0]:
                near = (s, dist - half[j], names[j])
        if near:
            best.append((near[0], -free, e, near))
    if not best:
        if edges:
            e = max(edges, key=lambda e: sum(b - a for a, b, h, _ in spans(e, m.h) if h == 0))
            e["main"] = True
        return
    lead = min(best, key=lambda b: b[0] + b[1] * 0.35)
    for _, _, e, nr in best:
        e["front"], e["room"], e["road"] = True, nr[1], nr[2]
    # The main front is the widest free wall that looks the same way as the leading edge.
    same = [b for b in best if b[2]["n"] @ lead[2]["n"] > 0.8]
    min(same, key=lambda b: b[1])[2]["main"] = True


# ---------------------------------------------------------------- one mass

PANES = ("bld_glass_dark", "glass_opaque", "bld_glass_dark", "bld_blind", "bld_glass_lit", "bld_glass_dark", "bld_glass_room", "glass_opaque", "bld_glass_dark", "bld_blind", "glass_opaque", "bld_glass_room", "bld_glass_lit")


def emit(T, m, edges):
    L, p = m.look, m.p
    key = key_of(m)
    near, far = (key, "near"), (key, "far")
    part = T.part(key)
    col = part.col
    F = T.faces
    H, y0 = m.y + m.h, m.y - 1.0
    var = int(70 + m.rnd.random() * 116)
    para = min(0.9, 0.35 + 0.25 * m.rnd.random()) if m.kind != "small" else 0.2
    man = 3.0 if L["mansard"] else 0.0
    eave = H - man
    # storeys
    base, ftf = p["base"], p["ftf"]
    if m.kind == "row" and max((e["room"] for e in edges if e.get("main")), default=0) < 2.7:
        base = 0.55
    n = max(1, int((eave - m.y - base - p["top"] - p["sill"] - p["h"] * 0.9) / ftf) + 1)
    if n > 1:
        ftf = min(ftf * 1.18, (eave - m.y - base - p["top"] - p["sill"] - p["h"]) / (n - 1))
    hh = p["h"] if n > 1 else min(p["h"], eave - m.y - base - p["sill"] - 0.35)
    if hh < 0.5:
        n = 0
    sill = m.y + base + p["sill"] + np.arange(n) * ftf
    base_frame = len(T.fr.o)
    for e in edges:
        e["f"] = T.fr.add(e["a"], e["b"], e["u"])
    mesh_near, mesh_far = T.section(key).group("near"), T.section(key).group("far")
    windows, seen = [], 0
    glass = m.kind == "glass"
    stuff = "brick" if "brick" in L["wall"] else "concrete"
    for e in edges:
        f, ln = e["f"], e["len"]
        ends = (0.3 * e["turn"], 0.3 * edges[e["next"]]["turn"])
        for x0, x1, cov, gap in spans(e, m.h):
            if cov >= H - 0.35:
                F.add(far, L["wall"], f, FRONT, x0, x1, H - 1.0, H, 0.0) if cov < H + 0.2 else None
                if m.near:
                    slit = gap > 0.03                                           # not quite a common wall: closed at the top, with a wall on each side
                    if slit or (not man and cov < H + 0.6):
                        F.add(near, L["wall"], f, FRONT, x0, x1, y0 if slit else H - 0.7, H, 0.0, occ=130 if slit else 255)
                    if slit:
                        col.tris(quad(T.fr, f, x0, x1, y0, H), stuff)
                    if not man and cov < H + 0.6:                               # low fire wall on the party line, half of it on each side
                        F.course(near, L["coping"], f, x0, x1, x0, x1, H, H, -gap / 2, 0.15, "u")
                        F.add(near, L["wall"], f, BACK, x0, x1, H - para, H, 0.15, occ=220)
                        col.frame_box(T.fr, f, x0, x1, H - para - 0.15, H, -gap / 2, 0.15, stuff)
                    elif slit:
                        yr = H - (0 if man else para)
                        F.course(near, "metal_galvanized", f, x0, x1, x0, x1, yr + 0.015, yr + 0.015, -gap, 0.12, "u")
                        col.frame_box(T.fr, f, x0, x1, yr - 0.15, yr + 0.01, -gap, 0.12, "metal")
                continue
            lo = y0 if cov == 0 or gap > 0.03 else max(y0, m.y + cov - 0.8)
            top = eave if (e["front"] or e.get("main")) and cov == 0 else H      # slate only towards the street
            w = []
            shop = L["ground"] == "shop" or (e["road"] in SHOPS and e["front"] and m.kind in ("row", "apart", "block") and m.rnd.random() < 0.8)
            if cov == 0 and n and x1 - x0 > p["w"] + 0.55:
                w = holes(m, e, x0, x1, sill, hh, ftf, base, shop, glass)
            elif 0 < cov < H - 5.5 and n and x1 - x0 > p["w"] + 0.55 and m.kind not in ("row", "small", "church"):      # storeys above a lower neighbour
                w = [q for q in holes(m, dict(e, main=False), x0, x1, sill, hh, ftf, base, False, glass) if q[2] > m.y + cov + 0.5]
            wall_faces(T, m, mesh_near if m.near else None, f, x0, x1, lo, top, w, L, var)
            F.add(far, L["wall"], f, FRONT, x0, x1, lo, top, 0.0, occ=250)
            if L["stone"] and cov == 0:
                F.add(far, L["trim"], f, FRONT, x0, x1, m.y - 1, m.y + L["stone"], -0.03)
                if m.near:
                    pass
            for q in w:
                windows.append((f, *q[:4], q[4], q[5]))
            seen += 1
            col.tris(quad(T.fr, f, x0, x1, lo, top), stuff)
            a0, a1 = (x0 - (0 if x0 > 0.01 else 0), x1)
            # parapet
            c0 = x0 + ends[0] if x0 < 0.01 else x0
            c1 = x1 - ends[1] if x1 > ln - 0.01 else x1
            if not man:
                if m.near:
                    F.course(near, L["coping"], f, x0, x1, c0, c1, H, H, -0.0, 0.3, "u")
                    F.add(near, L["wall"], f, BACK, c0, c1, H - para, H, 0.3, occ=220)
                    col.frame_box(T.fr, f, min(x0, c0), max(x1, c1), H - para - 0.15, H, 0.0, 0.3, stuff)       # wide enough to climb onto and to jump from
            if L["cornice"] and (e["front"] or e.get("main")) and cov == 0:
                cornice(T, e, edges, x0, x1, eave, L, near if m.near else None, far, m)
            if man and (e["front"] or e.get("main")) and cov == 0:
                mansard(T, m, e, edges, x0, x1, eave, H, near if m.near else None, far, w, col)
    put_windows(T, m, windows, near, far, L)
    # roof
    roof = m.poly
    if man:
        roof = roof_behind(m, edges)
    if m.near:
        mesh_near.flat(L["roof"], roof.buffer(-0.01, join_style="mitre") if not man else roof, H - (0 if man else para))       # up to the walls, also of higher neighbours
        col.flat(roof, H - (0 if man else para))
        if m.kind in ("block", "tower", "apart", "shed", "hall", "museum", "modern", "glass"):
            boxes(T, m, H - para, mesh_near)
        way_up(T, m, edges, H - (0 if man else para), near, far, col)
    mesh_far.flat(L["roof"], roof, H - 0.02)
    if m.kind in ("tower", "block", "glass", "museum") and m.poly.area > 350:
        crown(T, m, H, mesh_near if m.near else None, mesh_far)
    if L["chimney"]:
        chimneys(T, m, edges, H, mesh_near if m.near else None, mesh_far)
    door = next((e for e in edges if e.get("main")), None)
    if door is not None and m.near and n and m.kind not in ("glass",):
        entrance(T, m, door, near, base, col, key, part)
    if var != 128:                                                            # brightness of the whole house
        m.var = var


def quad(fr, f, x0, x1, y0, y1, d=0.0):
    a, b = fr.point(f, x0, d), fr.point(f, x1, d)
    p = [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])]
    return [[*p[0], *p[1], *p[2]], [*p[0], *p[2], *p[3]]]


def holes(m, e, x0, x1, sill, hh, ftf, base, shop, glass):
    """Windows on a free stretch of wall: [(xa, xb, ya, yb, kind, storey)]; kind 0 window, 1 door, 2 shop front, 3 basement."""
    p = m.p
    L = x1 - x0
    k = max(1, int((L - 2 * p["corner"] + (p["pitch"] - p["w"])) / p["pitch"]))
    if L < p["w"] + 2 * p["corner"]:
        k = 1
    step = min(p["pitch"] * 1.2, (L - 2 * p["corner"]) / k) if k > 1 else 0.0
    w = min(p["w"], L - 0.5)
    c = x0 + L / 2 + (np.arange(k) - (k - 1) / 2) * step
    out = []
    first = 0
    main = e.get("main") and L > 2.2
    if shop and L > 3.2 and len(sill) > 1:
        first = 1
        a = np.linspace(x0 + 0.45, x1 - 0.45, max(1, round((L - 0.9) / 3.0)) + 1)
        top = min(m.y + 3.3, sill[1] - 0.75)
        for i, (u, v) in enumerate(zip(a, a[1:])):
            out.append((u + 0.12, v - 0.12, m.y + 0.45, top, 2, 0))
        e["shop"] = (x0, x1, top)
    d = -1
    if main and not shop:
        d = (0 if m.seed & 1 else k - 1) if m.kind == "row" else k // 2
        e["door"] = float(c[d])
    for s in range(first, len(sill)):
        for i in range(k):
            if s == 0 and i == d:
                y = m.y + base
                if m.kind in ("row", "apart", "modern", "small"):
                    out.append((c[i] - 0.62, c[i] + 0.62, y, y + 2.75 if m.kind != "small" else y + 2.1, 1, 0))
                else:
                    out.append((c[i] - 1.0, c[i] + 1.0, y, y + 3.0, 1, 0))
                continue
            out.append((c[i] - w / 2, c[i] + w / 2, sill[s], sill[s] + hh, 0, s))
    if base > 1.1 and m.kind == "row" and not shop:
        for i in range(k):
            if i != d:
                out.append((c[i] - w / 2, c[i] + w / 2, m.y + 0.18, m.y + base - 0.22, 3, 0))
    return out


def wall_faces(T, m, mesh, f, x0, x1, y0, y1, w, L, var):
    if mesh is None:
        return
    xs = np.unique(np.round([x0, x1, *[v for q in w for v in q[:2]]], 3))
    ys = np.unique(np.round([y0, y1, *[v for q in w for v in q[2:4]], *([m.y + L["stone"]] if L["stone"] and y0 < m.y + L["stone"] < y1 else [])], 3))
    xs, ys = xs[(xs >= x0 - 1e-3) & (xs <= x1 + 1e-3)], ys[(ys >= y0 - 1e-3) & (ys <= y1 + 1e-3)]
    mats = np.full((len(ys) - 1, len(xs) - 1), None, object)
    for r in range(len(ys) - 1):
        mats[r, :] = L["trim"] if L["stone"] and ys[r + 1] <= m.y + L["stone"] + 0.01 else L["wall"]
    for q in w:
        a, b = np.searchsorted(xs, [round(q[0], 3) - 1e-3, round(q[1], 3) - 1e-3])
        c, d = np.searchsorted(ys, [round(q[2], 3) - 1e-3, round(q[3], 3) - 1e-3])
        mats[c:d, a:b] = None
    wall_grid(mesh, T.fr, f, xs, ys, mats, m.y)


def put_windows(T, m, W, near, far, L):
    if not W:
        return
    F, A = T.faces, np.array(W, float)
    f, x0, x1, y0, y1, kind, lv = A.T
    rnd = np.random.default_rng(m.seed)
    pick_ = rnd.integers(0, len(PANES), len(A))
    win = (kind == 0) | (kind == 3)
    glass = m.kind == "glass"
    panes = ("bld_glass_blue", "bld_glass_blue", "bld_glass_room", "bld_glass_blue", "bld_glass_dark") if glass else PANES
    pick_ %= len(panes)
    for k, mat in enumerate(panes):
        q = win & (pick_ == k)
        if q.any():
            F.add(far, mat, f[q], FRONT, x0[q], x1[q], y0[q], y1[q], -0.04)
    q = kind == 2
    if q.any():
        F.add(far, "bld_glass_room", f[q], FRONT, x0[q], x1[q], y0[q], y1[q], -0.04)
    q = kind == 1
    if q.any():
        F.add(far, L["door"], f[q], FRONT, x0[q], x1[q], y0[q], y1[q], -0.04)
    if glass:                                                                 # slab edges
        for i in np.unique(f):
            s = f == i
            for y in np.unique(np.round(y0[s], 2)):
                t = s & (np.abs(y0 - y) < 0.02)
                F.add(far, L["trim"], i, FRONT, x0[t].min(), x1[t].max(), y - 0.45, y, -0.05)
    if not m.near:
        return
    g = 0.13 if m.kind not in ("block", "hall", "museum", "church") else 0.22
    wall, fr = L["frame"] if glass else L["wall"], L["frame"]                 # reveals of glass would count as panes that stick out of the wall
    for q, d, fill in ((win, g, fr), (kind == 1, 0.32, L["trim"]), (kind == 2, 0.25, "metal_panel_dark")):
        if not q.any():
            continue
        a = (f[q], x0[q], x1[q], y0[q], y1[q])
        F.add(near, wall, a[0], RIGHT, a[1], a[1], a[3], a[4], 0.0, d, occ=190)
        F.add(near, wall, a[0], LEFT, a[2], a[2], a[3], a[4], 0.0, d, occ=190)
        F.add(near, wall, a[0], DOWN, a[1], a[2], a[4], a[4], 0.0, d, occ=150)
        F.add(near, fill, a[0], FRONT, a[1], a[2], a[3], a[4], d, occ=205)
    # panes
    fw = 0.055
    wide = np.maximum(1, np.round((x1 - x0) / 1.05)).astype(int)
    rows = np.where((y1 - y0) > 1.1, 2, 1)
    if m.plain:
        wide, rows = np.ones_like(wide), np.ones_like(rows)
    elif m.kind in ("hall", "church", "museum"):
        rows = np.where((y1 - y0) > 1.1, 4, 1)
    for k, mat in enumerate(panes):
        s = win & (pick_ == k)
        for c in range(int(wide[s].max()) if s.any() else 0):
            for r in range(int(rows[s].max())):
                t = s & (wide > c) & (rows > r)
                if t.any():
                    a = x0[t] + (x1 - x0)[t] * c / wide[t]
                    b = x0[t] + (x1 - x0)[t] * (c + 1) / wide[t]
                    u = y0[t] + (y1 - y0)[t] * r / rows[t]
                    v = y0[t] + (y1 - y0)[t] * (r + 1) / rows[t]
                    F.add(near, mat, f[t], FRONT, a + fw, b - fw * 0.55, u + fw * 0.8, v - fw * 0.55, g - 0.014 - 0.02 * r / rows[t], occ=235)
    s = win & (kind == 0)
    if s.any():
        F.add(near, L["trim"], f[s], FRONT, x0[s] - 0.06, x1[s] + 0.06, y0[s] - 0.13, y0[s], -0.05)
        F.add(near, L["trim"], f[s], UP, x0[s] - 0.06, x1[s] + 0.06, y0[s], y0[s], -0.05, g - 0.01)
        if not m.plain:
            F.add(near, L["trim"], f[s], DOWN, x0[s] - 0.06, x1[s] + 0.06, y0[s] - 0.13, y0[s] - 0.13, -0.05, 0.0, occ=140)
        if L["lintel"] and not m.plain:
            F.add(near, L["trim"], f[s], FRONT, x0[s] - 0.1, x1[s] + 0.1, y1[s], y1[s] + 0.22, -0.02)
            F.add(near, L["trim"], f[s], UP, x0[s] - 0.1, x1[s] + 0.1, y1[s] + 0.22, y1[s] + 0.22, -0.02, 0.0)
    s = kind == 2
    if s.any():
        for c in range(2):
            a, b = x0[s] + (x1 - x0)[s] * c / 2, x0[s] + (x1 - x0)[s] * (c + 1) / 2
            F.add(near, "bld_glass_room", f[s], FRONT, a + 0.05, b - 0.05, y0[s] + 0.08, y1[s] - 0.75, 0.225, occ=235)
            F.add(near, "bld_glass_dark", f[s], FRONT, a + 0.05, b - 0.05, y1[s] - 0.68, y1[s] - 0.07, 0.225, occ=235)
    s = kind == 1
    if s.any():                                                               # a pair of leaves with a light above them
        for a, b in ((x0[s] + 0.09, (x0 + x1)[s] / 2 - 0.015), ((x0 + x1)[s] / 2 + 0.015, x1[s] - 0.09)):
            F.add(near, L["door"], f[s], FRONT, a, b, y0[s] + 0.03, y0[s] + 2.12, 0.29, occ=215)
            F.add(near, "bld_glass_room", f[s], FRONT, a + 0.13, b - 0.13, y0[s] + 0.95, y0[s] + 1.95, 0.278)
        F.add(near, "bld_glass_lit", f[s], FRONT, x0[s] + 0.09, x1[s] - 0.09, y0[s] + 2.22, np.maximum(y1[s] - 0.08, y0[s] + 2.24), 0.29)


def mitred(e, edges, x0, x1, d):
    a = x0 + d * e["turn"] if x0 < 0.01 else x0
    b = x1 - d * edges[e["next"]]["turn"] if x1 > e["len"] - 0.01 else x1
    return a, b


def cornice(T, e, edges, x0, x1, y, L, near, far, m):
    """Projecting cornice in three steps along a street front."""
    big = 0.42 if m.h > 9 else 0.25
    y -= 0.007 * (1 + sorted(CORNICES).index(L["cornice"])) if L["cornice"] in CORNICES else 0.0      # cornices of neighbours cross at corners: never at one height
    F, f = T.faces, e["f"]
    a, b = mitred(e, edges, x0, x1, -big)
    F.course(far, L["cornice"], f, a, b, x0, x1, y - 0.42, y + 0.06, -big, 0.0, "fud")
    if near is None:
        return
    for y0, y1, d, s in ((y - 0.95, y - 0.80, 0.06, "fud"), (y - 0.60, y - 0.30, 0.20, "fd"), (y - 0.30, y - 0.12, big - 0.08, "fd"), (y - 0.12, y + 0.06, big, "fud")):
        a, b = mitred(e, edges, x0, x1, -d)
        ends = ("l" if x0 > 0.01 else "") + ("r" if x1 < e["len"] - 0.01 else "")
        F.course(near, L["cornice"], f, a, b, x0, x1, y0, y1, -d, 0.0, s + ends, occ=235)
    k = np.arange(x0 + 0.3, x1 - 0.2, 0.62)                                   # brackets
    if len(k):
        F.box(near, L["cornice"], f, k - 0.07, k + 0.07, y - 0.80, y - 0.30, -0.27, -0.02, sides="flr", occ=225)


def mansard(T, m, e, edges, x0, x1, y0, y1, near, far, w, col):
    """Slate storey that leans back, with dormers above the windows, between brick fire walls."""
    F, f, d = T.faces, e["f"], 0.95
    slates = lambda q: (q["front"] or q.get("main")) and any(h == 0 for _, _, h, _ in spans(q, m.h))
    a, b = mitred(e, edges, x0, x1, d)                                        # round the corner only where the slates go on there
    a, b = a if slates(edges[e["prev"]]) else x0, b if slates(edges[e["next"]]) else x1
    pt = lambda x, dd, y: (T.fr.point(f, x, dd)[0], y, T.fr.point(f, x, dd)[1])
    q = [pt(x0, 0.05, y0), pt(x1, 0.05, y0), pt(b, d, y1), pt(a, d, y1)]
    s = math.hypot(d, y1 - y0)
    uv = [(x0, 0), (x1, 0), (b, -s), (a, -s)]
    for g in (near, far):
        if g:
            T.meshes[g].quads("roof_slate", [q], [uv])
    col.quad(*q)
    F.add(far, "bld_panel_charcoal", f, FRONT, a, b, y1 - 0.02, y1 + 0.12, d - 0.05)
    up = [v for v in w if v[4] == 0 and v[5] == 1] or [v for v in w if v[4] == 0 and v[5] == 0]
    yb, yt = y0 + 0.55, min(y1 - 0.35, y0 + 2.35)
    for v in up:
        u0, u1 = v[0] - 0.05, v[1] + 0.05
        F.add(far, "bld_glass_dark", f, FRONT, u0 + 0.05, u1 - 0.05, yb + 0.1, yt - 0.15, 0.06)
        if near:
            F.box(near, L_trim(m), f, u0 - 0.12, u1 + 0.12, yb, yt, 0.10, d, sides="flr", occ=235)
            F.box(near, "roof_slate", f, u0 - 0.22, u1 + 0.22, yt, yt + 0.12, -0.02, d + 0.1, sides="fulrd")
            for r in range(2):
                h = (yt - yb - 0.35) / 2
                F.add(near, "bld_glass_dark" if m.seed >> (r + 3) & 3 else "bld_glass_lit", f, FRONT, u0 + 0.06, u1 - 0.06, yb + 0.15 + r * h + 0.03, yb + 0.15 + (r + 1) * h - 0.03, 0.085)
    for x, side in ((x0, 1), (x1, -1)):                                       # fire walls between the houses
        if e["cover"] or x in (0.0, e["len"]):
            u0, u1 = (x, x + 0.28) if side > 0 else (x - 0.28, x)
            if abs(e["turn"] if side > 0 else edges[e["next"]]["turn"]) < 0.2 or edges[e["prev" if side > 0 else "next"]]["cover"]:
                for g in (near, far):
                    if g:
                        F.box(g, m.look["wall"], f, u0, u1, y0 - 0.05, y1 + 0.3, 0.02, 1.3, sides="flru")
                if near:
                    col.frame_box(T.fr, f, u0, u1, y0 - 0.05, y1 + 0.3, 0.02, 1.3, "brick")


def L_trim(m):
    return "bld_panel_charcoal" if m.seed & 8 else "stucco_cream"


def roof_behind(m, edges):
    """The flat part of a roof behind the slates."""
    g = m.poly
    for e in edges:
        for x0, x1, h, _ in spans(e, m.h) if e["front"] or e.get("main") else ():
            if h == 0:
                a, b, n = e["a"] + e["d"] * x0, e["a"] + e["d"] * x1, e["n"]
                g = g.difference(Polygon([a + n, b + n, b - n * 0.93, a - n * 0.93]))
    g = unary_union([q for q in P.polygons(g) if q.area > 0.05]) if not g.is_empty else m.poly
    return g if g.area > 4 else m.poly


def boxes(T, m, y, mesh):
    """Stair heads, lift rooms and air handlers on flat roofs."""
    g = m.poly.buffer(-1.6, join_style="mitre")
    if g.is_empty:
        return
    r, x0 = m.rnd, g.bounds
    n = min(7, 1 + int(m.poly.area / 260))
    th = P._main_angle(m.poly)
    for k in range(n):
        for _ in range(12):
            x, z = r.uniform(x0[0], x0[2]), r.uniform(x0[1], x0[3])
            w, d, h = (r.uniform(2.6, 4.2), r.uniform(2.4, 3.2), 2.5) if k == 0 else (r.uniform(1.2, 3.0), r.uniform(1.0, 1.8), r.uniform(0.8, 1.5))
            if g.contains(Point(x, z).buffer(max(w, d) * 0.6, 4)):
                mesh.box(m.look["wall"] if k == 0 else r.choice(("metal_galvanized", "bld_panel_grey")), (x, y + h / 2, z), (w / 2, h / 2, d / 2), th)
                T.part(key_of(m)).col.box((x, y + h / 2, z), (w / 2, h / 2, d / 2), th, "metal")
                break


def way_up(T, m, edges, y, near, far, col):
    """A roof between higher houses is a pit for whoever lands there. Boxes of machinery lead up to the lowest neighbour like stairs."""
    free = [(cov, x0, x1, e) for e in edges for x0, x1, cov, _ in spans(e, m.h) if x1 - x0 > 0.7]
    if m.id in PITS:
        free = [q for q in free if q[0] > y + CLIMB]
    if not free or min(q[0] for q in free) < y + CLIMB:                       # one can climb out, or jump down
        return
    for cov, x0, x1, e in sorted(free, key=lambda q: q[0]):
        n = math.ceil((cov - y) / 1.18)                                       # climbs, the last one onto the parapet
        if x1 - x0 > n + 0.4:
            for k in range(1, n):
                a, h = x0 + 0.3 + (k - 1), (cov - y) * k / n
                T.faces.box(near, "metal_galvanized", e["f"], a, a + 0.96, y, y + h, 0.02, 1.0, sides="blru", occ=225)
                col.frame_box(T.fr, e["f"], a, a + 1.0, y - 0.1, y + h, 0.0, 1.0, "metal")
            return
    print("no way up from the roof of", m.id, round(m.poly.area), "m2 at", round(y, 1), "m; the lowest neighbour ends at", round(min(q[0] for q in free), 1))


def crown(T, m, y, near, far):
    """Mechanical penthouse of a large building."""
    g = m.poly.buffer(-3.5, join_style="mitre")
    if g.is_empty:
        return
    r = P._max_rect(P.largest(shapely.affinity.rotate(g, -math.degrees(P._main_angle(m.poly)), origin=(0, 0))), 2.0)
    if r is None or (r[2] - r[0]) < 5 or (r[3] - r[1]) < 5:
        return
    th = P._main_angle(m.poly)
    cx, cz = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    c, s = math.cos(th), math.sin(th)
    w, d, h = (r[2] - r[0]) * 0.6, (r[3] - r[1]) * 0.6, 3.6
    for mesh in (near, far):
        if mesh is not None:
            mesh.box("bld_panel_grey", (cx * c - cz * s, y + h / 2 - 0.6, cx * s + cz * c), (w / 2, h / 2, d / 2), th)
    if near is not None:
        T.part(key_of(m)).col.box((cx * c - cz * s, y + h / 2 - 0.6, cx * s + cz * c), (w / 2, h / 2, d / 2), th, "metal")


def chimneys(T, m, edges, y, near, far):
    """Brick stacks on the party walls."""
    es = [e for e in edges if e["cover"] and e["len"] > 6]
    m.rnd.shuffle(es)
    for e in es[:2 if m.kind == "row" else 3]:
        t = m.rnd.uniform(0.25, 0.75) * e["len"]
        c = e["a"] + e["d"] * t - e["n"] * 0.5
        h = m.rnd.uniform(1.2, 2.0)
        yaw = math.atan2(e["d"][1], e["d"][0])
        for mesh in (near, far):
            if mesh is not None:
                mesh.box(m.look["wall"], (c[0], y - 0.5 + h / 2, c[1]), (0.62, h / 2 + 0.5, 0.36), yaw, "nsewt")
        if near is not None:
            near.box("bld_curb_cream", (c[0], y + h + 0.04, c[1]), (0.68, 0.06, 0.42), yaw, "tbnsew")
            for k in (-0.3, 0.0, 0.3):
                near.cylinder("terracotta_panel", (c[0] + e["d"][0] * k, c[1] + e["d"][1] * k), 0.1, y + h + 0.1, y + h + 0.42, 6, top=False)
            T.part(key_of(m)).col.box((c[0], y + h / 2, c[1]), (0.62, h / 2 + 0.3, 0.36), yaw, "brick")


def entrance(T, m, e, near, base, col, key, part):
    """Stoop with railings, door surround and a lamp."""
    if "door" not in e:
        if "shop" in e:
            shopfront(T, m, e, near, key, part)
        return
    F, f, x, L = T.faces, e["f"], e["door"], m.look
    y, wide = m.y + base, 0.95 if m.kind in ("row", "apart", "modern", "small") else 1.5
    stone = "granite_grey" if m.seed & 2 else "bld_curb_cream"
    n = max(1, round(base / 0.18))
    r = base / n
    D = 0.29
    land = 0.9
    if land + n * D > max(1.6, e["room"] - 1.2) and n > 3:
        land = 0.5
    k = np.arange(n)
    F.add(near, stone, f, UP, x - wide, x + wide, y, y, -land, 0.30)
    F.add(near, stone, f, FRONT, x - wide, x + wide, y - (k + 1) * r, y - k * r, -(land + k * D), occ=225)
    if n > 1:
        k = np.arange(n - 1)
        F.add(near, stone, f, UP, x - wide, x + wide, y - (k + 1) * r, y - (k + 1) * r, -(land + (k + 1) * D), -(land + k * D))
    run = land + (n - 1) * D
    if base > 0.6:
        for s in (-1, 1):                                                     # cheek walls that step down
            u0, u1 = (x - wide - 0.28, x - wide) if s < 0 else (x + wide, x + wide + 0.28)
            F.box(near, stone, f, u0, u1, m.y - 0.3, y + 0.02, -land - 0.1, 0.0, sides="flru")
            F.box(near, stone, f, u0, u1, m.y - 0.3, m.y + 0.45, -run - 0.25, -land - 0.1, sides="flru")
            xm = (u0 + u1) / 2
            p = lambda dd, yy: (T.fr.point(f, xm, dd)[0], yy, T.fr.point(f, xm, dd)[1])
            mesh = T.meshes[near]
            for dy in (0.9, 0.12):
                mesh.beam("metal_black", p(0.0, y + dy), p(-land, y + dy), 0.045)
                mesh.beam("metal_black", p(-land, y + dy), p(-run - 0.15, m.y + 0.45 + dy * 0.95), 0.045)
            for dd, y0, y1 in ((-land, y, y + 0.9), (-run - 0.15, m.y + 0.4, m.y + 1.45)):
                mesh.beam("metal_black", p(dd, y0), p(dd, y1 + 0.05), 0.06)
            col.frame_box(T.fr, f, u0, u1, m.y, y + 0.6, -land - 0.1, 0.0, "concrete")
    else:
        F.box(near, stone, f, x - wide - 0.01, x + wide + 0.01, m.y - 0.3, y - 0.004, -land, 0.0, sides="lr")
    p, q = np.array(T.fr.point(f, x, -run)), np.array(T.fr.point(f, x, -run + 1.0))
    col.steps((p[0], m.y, p[1]), q - p, wide, r, D, n, sunk=0.04)
    col.frame_box(T.fr, f, x - wide, x + wide, m.y - 0.3, y, -land, 0.02, "concrete")
    if m.kind in ("row", "apart"):                                            # surround with a flat hood
        t, hw = y + 2.75, 0.62
        for s in (-1, 1):
            u0, u1 = (x - hw - 0.2, x - hw) if s < 0 else (x + hw, x + hw + 0.2)
            F.box(near, L["trim"], f, u0, u1, y, t, -0.09, 0.0, sides="flr")
        F.box(near, L["trim"], f, x - hw - 0.32, x + hw + 0.32, t, t + 0.24, -0.26, 0.0, sides="flrud")
    o = T.fr.point(f, x, -0.18)
    if m.poly.distance(PLAY) < 1:
        F.add(near, "light_warm", f, FRONT, x - 0.09, x + 0.09, y + 2.45, y + 2.63, 0.2)
        part.lights.append((float(o[0]), y + 2.4, float(o[1]), 0.0, 0.0, -1.0, 0.0, 6.0, 1.0, 0.8, 0.55, 1.5, 0.0, 0.0, key, 0.0))


def shopfront(T, m, e, near, key, part):
    """Sign band and awnings over shop windows, without names."""
    x0, x1, top = e["shop"]
    F, f, r = T.faces, e["f"], m.rnd
    mat = r.choice(("bld_panel_charcoal", "bld_panel_slate", "wood_dark", "bld_sign_dark"))
    F.box(near, mat, f, x0 + 0.2, x1 - 0.2, top + 0.05, top + 0.65, -0.10, 0.0, sides="fudlr")
    F.box(near, "bld_curb_cream", f, x0 + 0.1, x1 - 0.1, top + 0.65, top + 0.78, -0.18, 0.0, sides="fudlr")
    if r.random() < 0.55:
        c = r.choice(("bld_awning_red", "bld_panel_blue", "bld_panel_slate", "fabric_tan"))
        n = max(1, round((x1 - x0) / 3.2))
        for i in range(n):
            u0, u1 = x0 + 0.4 + (x1 - x0 - 0.8) * i / n + 0.1, x0 + 0.4 + (x1 - x0 - 0.8) * (i + 1) / n - 0.1
            p = lambda x, d, y: (T.fr.point(f, x, d)[0], y, T.fr.point(f, x, d)[1])
            q = [p(u0, -1.1, top - 0.62), p(u1, -1.1, top - 0.62), p(u1, -0.1, top + 0.02), p(u0, -0.1, top + 0.02)]
            v = [p(u0, -1.1, top - 0.84), p(u1, -1.1, top - 0.84), p(u1, -1.1, top - 0.62), p(u0, -1.1, top - 0.62)]
            T.meshes[near].quads(c, [q, q[::-1], v, v[::-1]])
    o = T.fr.point(f, (x0 + x1) / 2, -0.6)
    if m.poly.distance(PLAY) < 1:
        part.lights.append((float(o[0]), top - 0.1, float(o[1]), 0.0, 0.0, -1.0, 0.0, 8.0, 1.0, 0.86, 0.66, 2.2, 0.0, 0.0, key, 0.0))


if __name__ == "__main__":
    import time
    t = time.time()
    r = build_tiles(P.plan_all())
    print(len(r), "tiles", sum(p.triangles("near") for p in r.values()), "near", sum(p.triangles("far") for p in r.values()), "far triangles", f"{time.time() - t:.1f} s")
