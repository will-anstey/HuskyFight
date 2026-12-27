"""Minimap, places of interest outdoors and named cameras."""
import json
import math
import os

import numpy as np
import shapely
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from shapely.geometry import LineString, Polygon

import outdoor_frame as F
import outdoor_sites as sites

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZE, OVER = 2048, 2                              # pixels of the finished map, supersampling

# colours of the surfaces, from the ground up
LAND = (171, 166, 152)
STYLE = [
    ((150, 146, 136), {"yard", "drive", "forecourt"}),
    ((190, 184, 171), {"sidewalk", "walk_band", "island", "median_walk", "platform", "platform_edge", "apron", "under_wall", "kerb"}),
    ((104, 109, 117), {"road", "crosswalk", "ramp", "ramp_flare", "tactile", "line_white", "line_yellow", "bus_lane", "stop_line", "manhole", "island_cut", "brick_crossing", "track_panel", "tram_bed"}),
    ((128, 130, 134), {"parking", "stall_line", "cabot_lane"}),
    ((117, 158, 84), {"lawn", "lawn_edge", "campus_lawn", "park", "housing_green", "field", "median_green", "island_green", "circle_green", "arena_lawn"}),
    ((91, 134, 74), {"bed", "bed_edge", "wall_bed", "wall_bed_edge", "front_garden", "tree_pit"}),
    ((196, 176, 150), {"walk", "walk_core", "walk_edge", "door_walk", "median_walk_cross", "isec_bands", "wiffle"}),
    ((143, 118, 92), {"construction", "station_yard", "shore"}),
    ((79, 141, 178), {"water"}),
]
PLAZA, FIELD, COURT = (203, 152, 122), (84, 150, 92), (74, 116, 152)
PLAY = {"world_play_blue": (104, 140, 164), "world_play_green": (128, 166, 98), "world_play_sand": (222, 200, 152), "track_rubber": (178, 96, 74)}
CUT, HOUSE, CAMPUS, STATION = (84, 79, 76), (134, 133, 135), (178, 62, 54), (214, 196, 160)
TREES = {"tree_maple": (214, 122, 48), "tree_locust": (214, 176, 62), "tree_elm": (196, 168, 70), "tree_oak": (160, 96, 52), "tree_pine": (48, 92, 62), "tree_small": (176, 142, 84)}
TREES.update({k + v: c for k, c in list(TREES.items()) for v in ("_b", "_c")})


def data(S, layout, ground, plans):
    """What the map shows, without any other part of the scene."""
    trees = [(m[3], m[11], p) for items in S.inst.values() for p, m, _ in items if p in TREES]
    d = dict(regions=[(r.name, r.mat, r.vis) for r in ground.regions if r.vis is not None and r.mat is not None], trees=trees, plazas=set(layout.plazas),
             campus=[(k, p.footprint, max(f.y + 4 for f in p.floors)) for k, p in plans.items() if k != "ruggles_station"], houses=[(m.poly, m.h) for m in layout.masses],
             cut=layout.cut, tracks=[t[:, :2] for t in layout.tracks.values()], tram=[t[:, :2] for t in layout.tram_tracks.values()], busway=layout.busway.poly(),
             station=shapely.union_all([F.srect(24.1, 92.9, -1.3, 60.6), F.srect(8.4, 122.6, -10.9, -1.3), F.srect(76, 106, -19.7, -10.9), F.srect(66, 92.5, 60.6, 75.4)]),
             platforms=[F.srect(-32, 93, 1.5, 11.3), F.srect(-32, 93, 19.8, 26.7)], bridges=[])
    try:
        import outdoor_bridge
        d["bridges"] = outdoor_bridge.outlines(plans)
    except ImportError:
        d["bridges"] = [LineString(p).buffer(1.5, cap_style="flat") for p in sites.BRIDGES]
    return d


def draw(d, rect, path):
    x0, z0, x1, z1 = rect
    n = SIZE * OVER
    k = n / (x1 - x0)
    px = lambda c: [((x - x0) * k, (z - z0) * k) for x, z in np.asarray(c)[:, :2]]

    def mask(gs, grow=0.0):
        m = Image.new("L", (n, n), 0)
        p = ImageDraw.Draw(m)
        ps = [q for g in gs for q in shapely.get_parts(g.buffer(grow, join_style="mitre") if grow else g) if q.geom_type == "Polygon" and not q.is_empty]
        for q in sorted(ps, key=lambda q: -shapely.area(Polygon(q.exterior))):
            p.polygon(px(q.exterior.coords), fill=255)
            for h in q.interiors:
                p.polygon(px(h.coords), fill=0)
        return m

    def paint(m, color):
        img.paste(color, (0, 0), m)

    def lines(gs, color, width):
        p = ImageDraw.Draw(img)
        for g in gs:
            p.line(px(g), fill=color, width=max(1, int(round(width * k))), joint="curve")

    def shift(m, dx, dz):
        return ImageChops.offset(m, int(round(dx * k)), int(round(dz * k)))
    img = Image.new("RGB", (n, n), LAND)
    by = {}
    for name, mat, g in d["regions"]:
        key = next((c for c, names in STYLE if name in names), None)
        if name == "play":
            key = PLAY.get(mat)
        elif name in d["plazas"] or (key is None and mat and "paver" in mat):
            key = PLAZA
        elif key is None and mat:
            key = FIELD if "turf" in mat or "grass" in mat else COURT if "court" in mat or "rubber" in mat else (190, 184, 171)
        by.setdefault(key or LAND, []).append(g)
    order = [c for c, _ in STYLE] + [PLAZA, FIELD, COURT, (190, 184, 171), *PLAY.values()]
    for c in sorted(by, key=lambda c: order.index(c) if c in order else -1):
        paint(mask(by[c]), c)
    # railway
    paint(mask([d["cut"]]), CUT)
    lines(d["tracks"], (150, 144, 138), 1.5)
    lines(d["tracks"], (108, 102, 98), 0.8)
    lines(d["tram"], (70, 150, 96), 0.9)
    paint(mask(d["platforms"]), (190, 184, 171))
    # buildings with a shadow towards the north-east, a lighter roof edge and darker outlines
    houses, campus = mask([g for g, _ in d["houses"]]), mask([g for _, g, _ in d["campus"]])
    station, deck = mask([d["station"]]), mask(d["bridges"] + [d["busway"]])
    everything = ImageChops.lighter(ImageChops.lighter(houses, campus), station)
    shadow = Image.new("L", (n, n), 0)
    for q in range(1, 6):
        shadow = ImageChops.lighter(shadow, shift(everything, q * 1.1, -q * 1.1))
    shadow = shadow.filter(ImageFilter.GaussianBlur(1.2 * k)).point(lambda v: int(v * 0.42))
    paint(shadow, (38, 40, 52))
    paint(shift(deck, 1.6, -1.6).filter(ImageFilter.GaussianBlur(0.8 * k)).point(lambda v: int(v * 0.4)), (38, 40, 52))
    paint(deck, (206, 158, 118))
    # trees below the roofs, so that crowns do not hide them
    tree = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    p = ImageDraw.Draw(tree)
    for x, z, kind in d["trees"]:
        c, r = TREES[kind], (2.0 if kind == "tree_small" else 3.1)
        a, b = (x - x0) * k, (z - z0) * k
        for q, w, t in ((0.5, 1.0, 0.62), (0.0, 0.92, 1.0), (-0.45, 0.45, 1.18)):
            p.ellipse([a + (q - r * w) * k, b - (q + r * w) * k, a + (q + r * w) * k, b - (q - r * w) * k], fill=(*[min(255, int(v * t)) for v in c], 205))
    img.paste(tree.convert("RGB"), (0, 0), tree.getchannel("A"))
    for m, c in ((houses, HOUSE), (campus, CAMPUS), (station, STATION)):
        paint(m, tuple(int(v * 0.62) for v in c))
        inner = m.filter(ImageFilter.MinFilter(2 * int(round(0.45 * k)) + 1))
        paint(inner, tuple(min(255, int(v * 1.16)) for v in c))
        paint(ImageChops.multiply(inner, shift(inner, 0.9, -0.9)), c)
    # higher roofs of the campus a little lighter
    for name, g, h in d["campus"]:
        t = min(max((h - 12) / 45, 0), 1)
        if t > 0.05:
            paint(mask([g.buffer(-2.2, join_style="mitre")]).point(lambda v, t=t: int(v * 0.26 * t)), (255, 214, 190))
    img = img.resize((SIZE, SIZE), Image.LANCZOS)
    # soft light, so that large areas are not dead flat
    g = np.random.default_rng(4)
    a = np.asarray(img, np.float32)
    low = np.asarray(Image.fromarray((g.random((64, 64)) * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.BICUBIC), np.float32) / 255 - 0.5
    a = a * (1 + 0.05 * low[..., None])
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    img.save(path + ".tmp", "PNG", optimize=True)
    os.replace(path + ".tmp", path)
    return img


def minimap(S, layout, ground, plans, rect, path):
    draw(data(S, layout, ground, plans), rect, path)


# ---------------------------------------------------------------- places
POIS = [  # name, x, z, radius, loot tier
    ("Krentzman Quad", 14, -122, 36, 1.1), ("Library Quad", 24, 7, 24, 1.1), ("Centennial Common", -168, 206, 52, 1.2), ("West Village Quad", -345, 179, 40, 1.2), ("Science Quad", 129, -53, 26, 1.1),
    ("Shillman Steps", -119, 150, 22, 1.0), ("Egan Plaza", -6, 100, 26, 1.0), ("ISEC Plaza", 128, 189, 34, 1.3), ("The Arc Bridge", 45, 148, 44, 1.4), ("Ruggles Station", -66, 262, 62, 1.6),
    ("Ruggles Busway", -44, 290, 34, 1.2), ("Northeastern Stop", -98, -117, 34, 1.0), ("Cabot Court", -65, -81, 20, 1.0), ("Kariotis Garden", -205, 30, 26, 1.0), ("Carter Playground", 330, 20, 92, 1.2),
    ("Matthews Lawn", 318, -300, 30, 1.0), ("Back Bay Fens", -400, -330, 110, 1.0), ("Speare Star", -78, -160, 20, 1.0), ("International Village Plaza", -10, 390, 32, 1.1), ("White Hall Lot", -216, -112, 30, 1.2),
    ("840 Columbus Site", 60, 335, 40, 1.4)]


def pois(layout):
    return [dict(name=n, center=[float(x), round(float(layout.terrain.at(np.array([x]), np.array([z]))[0]), 1), float(z)], radius=float(r), lootTier=t) for n, x, z, r, t in POIS]


def look(name, a, b):
    """Camera at a that looks at b, both (x, y, z)."""
    d = np.subtract(b, a)
    return dict(name=name, position=[round(float(v), 2) for v in a], yaw=round(math.atan2(d[0], -d[2]), 3), pitch=round(math.atan2(d[1], math.hypot(d[0], d[2])), 3))


CAMERAS = [look("krentzman", (-6, 1.75, -158), (22, 5.0, -100)), look("huntington", (-60, 2.0, -150), (-160, 3.0, -86)), look("library", (30, 1.7, 44), (36, 6.5, -40)), look("centennial", (-128, 1.8, 236), (-190, 7.0, 176)),
           look("ruggles", (*F.st(50, 52)[:1], F.CONCOURSE + 1.8, *F.st(50, 52)[1:]), (*F.st(84, -8)[:1], 8.5, *F.st(84, -8)[1:])), look("westvillage", (-318, 1.8, 214), (-358, 10.0, 150)),
           look("bridge", (14, 9.5, 92), (60, 5.0, 160)), look("skyline", (-250, 74, 330), (180, 18, -170))]


def cameras():
    """Our cameras and those that others have put into campus.json."""
    p = os.path.join(ROOT, "Assets", "world", "campus.json")
    old = json.load(open(p)).get("cameras", []) if os.path.exists(p) else []
    mine = {c["name"] for c in CAMERAS}
    return [c for c in old if c["name"] not in mine] + CAMERAS
