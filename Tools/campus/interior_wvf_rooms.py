"""What stands in the flats of West Village F (interior_wvf.py): every bed, desk, tub and table at the place where the floor plan shows it.

Data/plans/west_village_f.json lists the symbols of the plan under "furniture": kind, centre, heading of the front, size. Each becomes a prop; the
kitchens are built to measure. A piece keeps its place on the plan, only its back is pushed against the wall behind it, and where a prop is larger
than the symbol it gives way by some centimetres. Afterwards every room gets what a plan does not show: curtains, rugs, pictures, lamps, loot.
"""
import functools
import math
import random
import zlib
from types import SimpleNamespace as Bag

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_props as props
from interior_geom import TAG, Mesh, fwd, multi, orect, polygons, right, yaw_of
from interior_propset import KITCHENS, bevel, hollow, leaves, lathe, level, loft, mixer, pipe, plate, pot, rrect, turn
from interior_room import Edge, obb

G1 = dict(grid_size=1e-3)
SCRAP = 1.2          # m2 of floor beside a kitchen that get its tiles too
TILES = {            # flats where the plan draws the edge of the kitchen's floor away from the counters; the other corners lie below them (campus metres)
    "10": [(-237.99, 154.39), (-235.23, 153.02), (-234.72, 154.02), (-234.3, 154.75), (-234.1, 155.4), (-237.4, 157.1), (-238.5, 154.7)],
    "12": [(-219.36, 143.24), (-218.5, 142.7), (-217.17, 141.87), (-216.72, 141.59), (-216.93, 140.33), (-217.57, 140.4), (-220.25, 141.6), (-220.9, 142.4), (-220.1, 143.6)],
    "324": [(-250.1, 180.25), (-250.24, 182.11), (-249.16, 182.15), (-249.1, 182.9), (-246.6, 182.9), (-246.35, 180.4)],
    "628": [(-276.555, 181.914), (-277.99, 181.72), (-278.28, 183.83), (-278.47, 185.59), (-278.6, 186.4), (-276.4, 186.7), (-275.9, 183.0), (-275.8, 182.0)],
    "710": [(-231.885, 149.338), (-232.761, 149.756), (-231.582, 152.21), (-228.35, 150.6), (-228.65, 149.75), (-228.9, 148.75), (-229.25, 148.05)]}
STEP = 0.45                                                                    # what one walks over without a jump
CELL, BODY = 0.16, 0.345                                                       # the bots' map has a point every 16 cm where a body fits (HFWorld, NavigationSampling.swift)
STEEL, BLACK = "metal_brushed", "plastic_black"
WARM, WHITE, COOL = F.WARM, F.WHITE, F.COOL

# how the flats differ: sofa, armchairs, rug, curtains, kitchen, wood, chairs, bedding, colour of one wall
LOOKS = [Bag(sofa=a, arm=b, rug=c, curtain=d, kitchen=e, wood=f, chair=g, bed=h, wall=i) for a, b, c, d, e, f, g, h, i in (
    ("navy", "orange", "a", "a", "a", "a", "chair_cafe_wood", ("bed_loft", "bed_loft_navy"), "int_wall_petrol"),
    ("grey", "teal", "c", "c", "b", "b", "chair_cafe_white", ("bed_loft_navy", "bed_loft_grey"), "int_wall_mint"),
    ("teal", "yellow", "b", "b", "c", "a", "chair_cafe_wood", ("bed_loft_grey", "bed_loft"), "int_wall_mustard"),
    ("orange", "grey", "a", "d", "a", "b", "chair_cafe_black", ("bed_loft_navy", "bed_loft"), "int_wall_slate"),
    ("grey", "yellow", "b", "a", "b", "b", "chair_shell_yellow", ("bed_loft", "bed_loft_grey"), "int_wall_sky"),
    ("navy", "teal", "c", "d", "c", "a", "chair_shell_orange", ("bed_loft_grey", "bed_loft_navy"), "int_wall_coral"))]
KITCHEN_FLOOR = dict(a="int_tile_slate", b="int_slate_tile", c="int_tile_cream")


def fam(key):
    """Rooms that one walks through without a door: the hall and the stair of a flat belong to its living room."""
    if not key or not key[:3].isdigit():
        return key
    rest = key[3:]
    return key[:4] if rest[:1].isupper() else key if rest[:1] == "b" else key[:3]


def flat_key(k):
    return k[:3].isdigit()


def look(unit):
    n = int(unit[1:3])
    return LOOKS[(n // 2 + 2 * int(unit[0])) % len(LOOKS)]


def lay(M, m, p, yaw, y):
    """Adds the mesh m to M: its origin at the plan point p and the height y, its front (-z) along yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])                             # rows of vectors times T
    o = np.array([p[0], y, p[1]])
    for mat, rows in m.q.items():
        a = np.array(rows, float)
        a[:, :12] = ((a[:, :12].reshape(-1, 3) @ T) + o).reshape(-1, 12)
        a[:, 12:15] = a[:, 12:15] @ T
        M.q[mat].extend(map(tuple, a))
    for mat, parts in m.t.items():
        for P, N, U, I in parts:
            M.tris(mat, P @ T + o, N @ T, U, I)


@functools.lru_cache(None)
def offsets(r, step=0.01):
    a = np.arange(-round(r / step), round(r / step) + 1) * step
    X, Y = np.meshgrid(a, a)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    return P[np.argsort(np.hypot(*P.T), kind="stable")]


class Piece:
    """One prop: name, centre of its footprint, heading, scale."""

    def __init__(self, name, c, yaw, sx=1.0, sy=1.0, sz=1.0, y=0.0, item=None, pad=0.0):
        self.name, self.c, self.yaw, self.sx, self.sy, self.sz, self.y, self.item, self.pad = name, np.asarray(c, float), yaw, sx, sy, sz, y, item, pad
        w, d, self.ox, self.oz = props.footprint(name)
        self.w, self.d = w * sx, d * sz
        b = props.meta(name)["bounds"]
        self.h0, self.h1 = y + b["min"][1] * sy, y + b["max"][1] * sy
        self.owner = None

    @property
    def pivot(self):
        return self.c - right(self.yaw) * self.ox * self.sx + fwd(self.yaw) * self.oz * self.sz

    @property
    def rect(self):
        return orect(*self.c, self.w, self.d, self.yaw)

    @property
    def tall(self):
        """What of it one cannot step over: a chair is only its back."""
        r, f, o = right(self.yaw), fwd(self.yaw), self.pivot
        return shapely.union_all([orect(*(o + r * x * self.sx - f * z * self.sz), 2 * hx * self.sx, 2 * hz * self.sz, self.yaw + a) for x, y, z, hx, hy, hz, a in props.boxes(self.name)
                                  if self.y + (y + hy) * self.sy > STEP + 0.05 and self.y + (y - hy) * self.sy < 1.8])

    @property
    def box(self):
        return obb(*self.c, self.w / 2 - self.pad, self.d / 2 - self.pad, self.yaw, self.h0, self.h1)


# ---------------------------------------------------------------- kitchens, drawn like props: x along the wall, front at -z

def fronts(m, x0, x1, z, y0, y1, mat, rows, side=1, bars="metal_black"):
    """Doors or drawers over the face of a cabinet. rows: heights at which it is divided; one row is a door, more are drawers."""
    H = [y0, *rows, y1]
    for a, b in zip(H, H[1:]):
        bevel(m, mat, (x0 + x1) / 2, z - 0.009, a + 0.003, b - 0.003, x1 - x0 - 0.006, 0.018, 0.002, "k")
        if len(H) > 2 and b - a < 0.45:
            w = min(0.2, (x1 - x0) * 0.5)
            m.box(bars, (x0 + x1) / 2, z - 0.029, b - 0.05, b - 0.038, w, 0.022, 0, "k")
        else:
            x, top = (x1 - 0.035 if side > 0 else x0 + 0.035), y0 < 1.0
            ya = b - 0.19 if top else a + 0.04
            m.box(bars, x, z - 0.029, ya, ya + 0.15, 0.012, 0.022, 0, "k")


def modules(x0, x1, fixed, seed):
    """Divides a row of cabinets: fixed parts (from, to, kind) stay, the rest is split into doors and drawers of about half a metre."""
    out, x = [], x0
    for a, b, kind in sorted(fixed) + [(x1, x1, None)]:
        a, b = max(a, x0), min(b, x1)
        L = a - x
        if L > 0.012:
            n = max(1, math.ceil(L / 0.62 - 0.02))
            for i in range(n):
                u, v = x + L * i / n, x + L * (i + 1) / n
                out.append((u, v, "filler" if v - u < 0.16 else "drawers" if (i + seed) % 3 == 0 and v - u > 0.3 else "door"))
        if kind and b - a > 0.1:
            out.append((a, b, kind))
        x = max(x, b)
    return out


def cabinets(m, x0, x1, D, deep, mods, front, top, back=None, H=0.91):
    """Base cabinets with their worktop, from the front edge at -D/2. deep: of the cabinets; behind them the worktop goes on without anything below."""
    z0 = -D / 2 + 0.03 + 0.018                                                  # face of the boxes, the doors lie in front of it
    zb, c, w = -D / 2 + 0.03 + deep, (x0 + x1) / 2, x1 - x0
    m.box(BLACK, c, (z0 + 0.05 + zb) / 2, 0, 0.1, w - 0.004, zb - z0 - 0.05, 0, "tbk")
    m.box(front, c, (z0 + zb) / 2, 0.1, H - 0.04, w - 0.002, zb - z0, 0, "tbfk" if back is None else "tbf")
    m.vrect(BLACK, (x1 - 0.001, z0), (x0 + 0.001, z0), 0.1, H - 0.04)             # dark, behind the gaps
    if back:                                                                   # the side towards the room
        m.vrect(back, (x0, zb + 0.004), (x1, zb + 0.004), 0.0, H - 0.04)
        for a in np.linspace(x0, x1, max(2, round(w / 0.75) + 1)):
            m.box(back, min(max(a, x0 + 0.02), x1 - 0.02), zb + 0.01, 0.0, H - 0.04, 0.04, 0.012, 0, "tbf")
    holes, side = [], 1
    for a, b, kind in mods:
        side = -side
        if kind == "filler":
            bevel(m, front, (a + b) / 2, z0 - 0.009, 0.102, H - 0.046, b - a - 0.003, 0.018, 0.003, "k")
        elif kind == "dish":                                                   # dishwasher
            bevel(m, STEEL, (a + b) / 2, z0 - 0.012, 0.105, H - 0.15, b - a - 0.006, 0.026, 0.004, "k", "x")
            bevel(m, "prop_piano_black", (a + b) / 2, z0 - 0.010, H - 0.145, H - 0.048, b - a - 0.006, 0.022, 0.003, "k")
            m.tube("chrome", (a + 0.07, H - 0.2, z0 - 0.056), (b - 0.07, H - 0.2, z0 - 0.056), 0.009, 7, True)
            for x in (a + 0.09, b - 0.09):
                m.tube("chrome", (x, H - 0.2, z0 - 0.056), (x, H - 0.2, z0 - 0.02), 0.007, 5)
            m.box("int_glow_green", b - 0.13, z0 - 0.0215, H - 0.105, H - 0.09, 0.06, 0.002, 0, "tbklr")
        elif kind == "sink":
            n, y = (2 if b - a > 0.6 else 1), H - 0.045
            for i in range(n):
                fronts(m, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, z0, 0.1, y, front, (), 1 if i == 0 and n == 2 else -1)
            x, cz, sw = (a + b) / 2, -D / 2 + 0.03 + 0.275, min(0.56, b - a - 0.08)
            r = rrect(sw, 0.38, 0.05, 3, x, cz)
            holes.append(r[::-1])
            loft(m, STEEL, [level(rrect(sw + 2 * i, 0.38 + 2 * i, 0.05 + i, 3, x, cz), y) for i, y in ((0.012, H + 0.0015), (0, H + 0.0015), (0, H - 0.01))], side=-1)
            hollow(m, STEEL, sw, 0.38, 0.05, ((H - 0.01, 0), (H - 0.15, 0.008), (H - 0.175, 0.03), (H - 0.18, 0.09)), 3, x, cz)
            m.disc("metal_grey", x, H - 0.1785, cz, 0.032, 10, True)
            mixer(m, x, H, cz + 0.235, 0.27, 0.2, 0.012)
            pot(m, "int_wall_green", x + sw / 2 - 0.03, cz + 0.235, H, 0.027, 0.15, "plastic_white", 8)
            m.box("int_fabric_mustard", x - sw / 2 + 0.05, cz + 0.232, H, H + 0.03, 0.1, 0.06, 0.1, "b")
        elif kind in ("drawers", "cook"):
            h = H - 0.045 - 0.1
            fronts(m, a, b, z0, 0.1, H - 0.045, front, (0.1 + h * 0.36, 0.1 + h * 0.72))
        else:
            fronts(m, a, b, z0, 0.1, H - 0.045, front, (), side)
    plate(m, top, c, 0, H - 0.04, H, w, D, holes)
    m.box(top, c, -D / 2 + 0.026, H - 0.04, H, w, 0.052, 0, "tfklr")
    if D / 2 - zb > 0.03:
        m.box(top, c, (zb + D / 2) / 2, H - 0.04, H, w, D / 2 - zb, 0, "tfklr")


def uppers(m, parts, D, deep, front, y0=1.42, y1=2.12):
    """Wall cabinets. parts: (from, to, lower edge)."""
    for i, (a, b, lo) in enumerate(parts):
        z = D / 2 - deep + 0.018
        lo = lo or y0
        m.box(front, (a + b) / 2, (z + D / 2) / 2, lo, y1, b - a - 0.001, D / 2 - z, 0, "fk")
        m.vrect(BLACK, (b - 0.001, z), (a + 0.001, z), lo, y1)
        n = 2 if b - a > 0.62 else 1
        for k in range(n):
            fronts(m, a + (b - a) * k / n, a + (b - a) * (k + 1) / n, z, lo + 0.002, y1 - 0.002, front, (), 1 if (k == 0 if n == 2 else i % 2) else -1)
        if lo == y0 and b - a > 0.25:
            m.box("int_glow_white", (a + b) / 2, D / 2 - 0.11, lo - 0.012, lo - 0.002, (b - a) * 0.8, 0.03, 0, "t")


def clutter(m, spots, z, H, seed):
    """Small things on a worktop, one at each spot."""
    rnd = random.Random(seed)
    kinds = ["toaster", "coffee", "board", "jars", "kettle", "bowl", "herbs"]
    rnd.shuffle(kinds)
    for x, k in zip(spots, kinds):
        if k == "toaster":
            bevel(m, STEEL, x, z + 0.02, H, H + 0.18, 0.27, 0.17, 0.02, "b")
            m.box(BLACK, x, z + 0.02, H + 0.18, H + 0.183, 0.2, 0.03, 0, "b")
            m.box(BLACK, x + 0.139, z + 0.02, H + 0.1, H + 0.12, 0.012, 0.03, 0, "")
        elif k == "coffee":
            m.box(BLACK, x, z + 0.03, H, H + 0.34, 0.19, 0.24, 0, "bf")
            m.box(BLACK, x, z - 0.1, H, H + 0.03, 0.19, 0.1, 0, "b")
            m.box(BLACK, x, z - 0.1, H + 0.25, H + 0.34, 0.19, 0.1, 0, "")
            m.vrect(BLACK, (x + 0.095, z - 0.09), (x - 0.095, z - 0.09), H, H + 0.34)
            pot(m, "prop_glass_dark", x, z - 0.1, H + 0.03, 0.055, 0.13, BLACK, 10)
        elif k == "board":
            m.box("wood_oak", x, z + 0.1, H, H + 0.33, 0.22, 0.02, 0.06, "b")
            pot(m, "plastic_white", x - 0.17, z + 0.04, H, 0.05, 0.22, None, 11)
        elif k == "jars":
            for i, (c, h) in enumerate((("plastic_red", 0.2), ("int_wall_mustard", 0.16), ("int_wall_teal", 0.13))):
                pot(m, c, x - 0.12 + 0.12 * i, z + 0.05, H, 0.048, h, STEEL, 10)
        elif k == "kettle":
            lathe(m, "chrome", x, z, H, [(0.085, 0), (0.09, 0.03), (0.075, 0.13), (0.045, 0.19), (0, 0.2)], 14)
            m.beam(BLACK, (x - 0.06, H + 0.235, z), (x + 0.06, H + 0.235, z), 0.02, 0.016)
            for s in (-1, 1):
                m.beam(BLACK, (x + s * 0.055, H + 0.17, z), (x + s * 0.055, H + 0.235, z), 0.012, 0.012)
        elif k == "bowl":
            turn(m, "int_wall_petrol", (x, H, z), (0, 1, 0), [(0.05, 0), (0.12, 0.05), (0.14, 0.09), (0.13, 0.088), (0.1, 0.05), (0, 0.035)], 16)
            for i, c in enumerate(("prop_paint_red", "int_wall_orange", "int_wall_green")):
                a = i * 2.1
                turn(m, c if i else "plastic_red", (x + 0.05 * math.cos(a), H + 0.045, z + 0.05 * math.sin(a)), (0, 1, 0), [(0.0, 0), (0.036, 0.012), (0.042, 0.035), (0.03, 0.065), (0, 0.072)], 8)
        else:
            for i in range(2):
                pot(m, "int_wall_coral" if i else "plastic_white", x - 0.08 + 0.17 * i, z + 0.02, H, 0.055, 0.1, "prop_soil", 10)
                leaves(m, x - 0.08 + 0.17 * i, H + 0.095, z + 0.02, 9, 0.17, 0.03, np.random.default_rng(seed + i), 0.7)


# ---------------------------------------------------------------- one storey

class Furniture:
    def __init__(self, S):
        self.S, self.B, self.fl, self.lv = S, S.B, S.fl, S.lv
        self.pieces, self.notes, self.kitchens, self.narrow = None, [], [], {}
        self.deck, self.hung = [], []                                           # posters
        self.beside = {}                                                       # what was put up in the rooms of a flat: a hall and its living room have no wall between them
        th = S.B.frame.theta
        self.I = [Bag(**{**dict(on=None, pieces=None, upper_d=None, tap=None, basins=1, kind=None, corner=None), **f}, p=S.pt(f["at"]), a=math.radians(f["yaw"]) - th) for f in S.L["furniture"]
                  if f["t"] not in ("column", "basin")]

    # -- before the walls stand -----------------------------------------------------------------------------------------
    def floors(self):
        """Tiles of the kitchens: between the two rows, their edge straight from the end of one row to the other as on the plan."""
        units = {}
        for i in self.I:
            if i.t in ("counter", "stove", "fridge", "other") and i.room.isdigit():
                (w, d), c, f = i.size, i.p, fwd(i.a)
                if i.t == "counter" and i.kind == "peninsula":                   # not under the bar
                    e = min(0.63, d)
                    c, d = c + f * (d - e) / 2, e
                foot = units.setdefault(i.room, [])
                foot.append(orect(*c, w, d, i.a))
                if i.t == "counter" and i.kind == "run":
                    foot.append(orect(*(c + f * 0.75), w, 0.9, i.a))
        for u, foot in units.items():
            R, edge = self.S.R.get(u), TILES.get(u, TILES.get(u[1:]) if u != "710" else None)
            if R is not None and len(foot) > 1:
                g = shapely.union_all(foot + ([Polygon(self.S.pt(edge))] if edge else []))
                g = shapely.intersection(g if edge else shapely.convex_hull(g), R[2], **G1)
                self.fl.inlays.append((functools.cache(functools.partial(self.up_to_walls, u, g)), KITCHEN_FLOOR[look(u).kitchen]))

    def up_to_walls(self, u, g):
        """The tiles go on where only a small piece of floor would be left between them and the walls, and they end at the back of a bar."""
        self.prepare()
        for q in self.kitchens:
            if q.kind == "peninsula" and q.key == fam(u) and u != "710":           # in flat 710 the edge that the plan draws runs along the bar
                a, b, e = q.spans[0][0], q.spans[-1][1], q.d / 2 - 0.03 - min(0.6, q.d - 0.05)
                g = shapely.difference(g, orect(*(q.c + right(q.a) * (a + b) / 2 + fwd(q.a) * (e - 0.3)), b - a + 0.04, 0.6, q.a), **G1)
        net = shapely.union_all([p for s in self.fl.spaces if not s.solid and not s.void and s.opts.get("plan") == u for p in s.parts], **G1)
        rest = shapely.difference(net, shapely.buffer(g, 0.002, join_style="mitre"), **G1)
        rest = polygons(shapely.buffer(shapely.buffer(rest, -0.015, join_style="mitre"), 0.02, join_style="mitre"))
        near = shapely.buffer(g, 0.01)
        only = lambda g: multi(polygons(g))
        g = only(shapely.union_all([g] + [p for p in rest if p.area < SCRAP and shapely.length(shapely.intersection(p.boundary, near)) > 0.2], **G1))
        bare = only(shapely.difference(only(net), g, **G1))                    # no slivers of the other floor between tiles, and none along a wall
        thin = shapely.difference(bare, shapely.buffer(shapely.buffer(bare, -0.02, join_style="mitre"), 0.0201, join_style="mitre"), **G1)
        return shapely.union_all([g] + [p for p in polygons(thin) if shapely.length(shapely.intersection(p.boundary, near)) > 0.03], **G1)

    # -- when they stand --------------------------------------------------------------------------------------------------
    def prepare(self):
        """Works out once where every piece stands."""
        if self.pieces is not None:
            return
        self.pieces, self.nets, self.sp = [], {}, {}
        for s in self.fl.spaces:
            if not s.solid and not s.void and s.net is not None and s.opts.get("plan"):
                k = fam(s.opts["plan"])
                self.sp.setdefault(k, []).append(s)
        for k, S in self.sp.items():
            g = shapely.union_all([p for s in S for p in s.parts], **G1)
            self.nets[k] = shapely.buffer(shapely.buffer(g, 0.012, join_style="mitre"), -0.012, join_style="mitre")      # joints between open neighbours
        for i in self.I:
            i.key = self.home(i)
        group = {}
        for i in self.I:
            group.setdefault(i.key, []).append(i)
        for k, I in group.items():
            if k is not None:
                self.arrange(k, I)
                self.make_way(k)
        for p in self.pieces:
            p.owner = max(self.sp[p.key], key=lambda s: shapely.intersection(s.net, p.rect).area)

    def home(self, i):
        k = {"corridor": "niche"}.get(i.room, fam(i.room))
        if k in self.nets and shapely.distance(self.nets[k], Point(i.p)) < 0.4:
            return k
        near = min(self.nets, key=lambda n: shapely.distance(self.nets[n], Point(i.p)))
        if shapely.distance(self.nets[near], Point(i.p)) < 0.4:
            return near
        self.notes.append(f"{self.lv}: {i.t} in {i.room} at {i.at} lies in no room")

    def fits(self, k, c, w, d, yaw, tol=0.006):
        return shapely.covers(shapely.buffer(self.nets[k], tol, join_style="mitre"), orect(*c, w, d, yaw))

    def snug(self, k, c, w, d, yaw, back=True, reach=0.3, pull=0.16, avoid=()):
        """The nearest place to c where the footprint lies in the room, then back until it touches the wall."""
        G, r, f = shapely.buffer(self.nets[k], 0.006, join_style="mitre"), right(yaw), fwd(yaw)
        shapely.prepare(G)
        rect = lambda c: orect(*c, w, d, yaw)
        ok = lambda c: G.covers(rect(c)) and not any(shapely.intersection(rect(c), a).area > 4e-4 for a in avoid)
        if not ok(c):
            for a, b in offsets(reach):
                if ok(c + r * a + f * b):
                    c = c + r * a + f * b
                    break
            else:
                return c, False
        if back:
            t = 0.0
            while t < pull and ok(c - f * (t + 0.005)):
                t += 0.005
            if t < pull - 1e-6:
                c = c - f * t
        return c, True

    def width(self, k, c, w, d, yaw, slack=0.14):
        """(middle, width) between the walls on both sides when they leave little more or less than w, else c and w."""
        G, r, f, ends = self.nets[k], right(yaw), fwd(yaw), []
        for sg in (-1, 1):
            L = []
            for t in (-0.35, 0.0, 0.25):
                q = c + f * d * t
                g = shapely.intersection(G, LineString([q, q + r * sg * (w / 2 + 0.6)]))
                L.append(max((s.length for s in getattr(g, "geoms", [g]) if s.distance(Point(q)) < 0.02), default=9.0))
            ends.append(min(L))
        a, b = ends
        if abs(a + b - w) < slack:
            return c + r * (b - a) / 2, a + b - 0.004
        return c, w

    def along(self, k, c, w, d, yaw, most=0.07):
        """The heading of a piece that stands flat against the wall behind it: a wall of the plan does not always run quite along its symbol."""
        r, best, back = right(yaw), None, Point(c - fwd(yaw) * d / 2)
        for p in polygons(self.nets[k]):
            for ring in (p.exterior, *p.interiors):
                C = shapely.get_coordinates(ring)
                for a, b in zip(C, C[1:]):
                    L = float(np.hypot(*(b - a)))
                    if L < 0.6 * w or abs((b - a) @ r) < L * math.cos(most):
                        continue
                    o = shapely.distance(LineString([a, b]), back)
                    if o < 0.15 and (best is None or o < best[0]):
                        best = o, (b - a) * math.copysign(1 / L, (b - a) @ r)
        return math.atan2(best[1][1], best[1][0]) if best else yaw

    def add(self, k, name, c, yaw, **kw):
        p = Piece(name, c, yaw, **kw)
        p.key = k
        self.pieces.append(p)
        return p

    def arrange(self, k, I):
        """All pieces of a room or a flat."""
        T = {}
        for i in I:
            T.setdefault(i.t, []).append(i)
        L = look(k) if k[:1].isdigit() else LOOKS[self.lv % len(LOOKS)]
        rnd = random.Random(zlib.crc32(f"{self.lv}/{k}".encode()))
        for n, i in enumerate(sorted(T.get("loft_bed", ()), key=lambda i: i.p[0])):
            self.loft(k, i, L, n, rnd)
        for i in T.get("bed", ()):
            c, _ = self.snug(k, i.p, 0.955, 2.10, i.a, False)
            self.add(k, "bed_low" + L.bed[0][8:], c, i.a, item=i)
        for i in T.get("desk", ()):
            c, _ = self.snug(k, i.p, 1.076, 0.60, i.a)
            self.add(k, "desk_dorm", c, i.a, sx=0.978, item=i)
        for i in T.get("dresser", ()):
            c, _ = self.snug(k, i.p, 0.762, 0.508, i.a)
            self.add(k, "dresser_dorm", c, i.a, item=i)
        last = -1
        for n, i in enumerate(T.get("wardrobe_rod", ())):
            c, w = self.width(k, i.p, 0.914, 0.362, i.a)
            c, _ = self.snug(k, c, w, 0.362, i.a, pull=0.3)
            kind = (n + int(rnd.random() * 3)) % 3
            last = kind if kind != last else (kind + 1) % 3                        # two people do not own the same clothes
            self.add(k, "closet_rod_" + "abc"[last], c, i.a, sx=w / 0.914, item=i)
        for i in T.get("tub", ()):
            c, w = self.width(k, i.p, 1.53, 0.82, i.a, 0.2)
            c, _ = self.snug(k, c, w, 0.82, i.a)
            self.add(k, "bathtub_r" if i.tap == "left" else "bathtub_l", c, i.a, sx=w / 1.53, item=i)
        for i in T.get("shower", ()):
            a = self.along(k, i.p, 1.525, 0.814, i.a)
            c, w = self.width(k, i.p, 1.525, 0.814, a)
            c, _ = self.snug(k, c, w, 0.814, a)
            self.add(k, "shower_rollin", c, a, sx=w / 1.525, item=i)
        for i in T.get("vanity", ()):
            name, w0 = ("vanity_double", 1.665) if i.basins == 2 else ("vanity_single", 0.80)
            a = self.along(k, i.p, i.size[0], 0.556, i.a)
            c, w = self.width(k, i.p, i.size[0], 0.556, a, 0.2)
            c, _ = self.snug(k, c, w, 0.556, a, pull=0.3)
            self.add(k, name, c, a, sx=w / w0, item=i)
        for i in T.get("toilet", ()):
            c, _ = self.snug(k, i.p, 0.38, 0.72, i.a, pull=0.3)
            self.add(k, "toilet", c, i.a, item=i)
        self.kitchen(k, T, L)
        self.sitting(k, T, L, rnd)
        for i in T.get("washer", ()):
            c, _ = self.snug(k, i.p, 0.69, 0.79, i.a)
            self.add(k, "washer", c, i.a, item=i)
        for i in T.get("other", ()):
            self.other(k, i, L)
        for i in T.get("round_table", ()):
            self.add(k, "table_round", i.p, 0.0, item=i)
        for i in T.get("chair", ()):
            self.chair(k, i, T, L, rnd)

    def loft(self, k, i, L, n, rnd):
        """Loft bed with a desk, a chair and a chest of drawers below. Some are drawn with the chair towards the wall: those are turned round."""
        G, a, c = self.nets[k], i.a, i.p
        r, f = right(a), fwd(a)
        th = self.B.frame.theta
        under = [[self.S.pt(q[:2]), math.radians(q[2]) - th] for q in (i.desk, i.dresser, i.chair)]
        sg = 1.0 if (under[2][0] - c) @ r > 0 else -1.0
        open_ = lambda s: shapely.intersection(G, orect(*(c + r * s * 0.85), 0.6, 1.5, a)).area
        if open_(sg) < 0.45 and open_(-sg) > open_(sg) + 0.2:
            sg = -sg
            for q in under:
                q[0] = q[0] - 2 * ((q[0] - c) @ r) * r
                g = fwd(q[1])
                q[1] = yaw_of(g - 2 * (g @ r) * r)
        yaw = a if sg < 0 else a + math.pi                                       # the way up is on the left side of the prop
        G6, best = shapely.buffer(G, 0.006, join_style="mitre"), None
        shapely.prepare(G6)
        for o in offsets(0.3):
            if G6.covers(orect(*(c + r * o[0] + f * o[1]), 0.95, 2.1, a)):
                best = o
                break
        if best is None:
            self.notes.append(f"{self.lv}: no room for the bed at {i.at} in {k}")
            best = (0.0, 0.0)
        s = r * best[0] + f * best[1]
        for v in (-r * sg, f * (1 if i.desk_end == "foot" else -1)):                # against the walls beside it
            t = 0.0
            while t < 0.12 and G6.covers(orect(*(c + s + v * (t + 0.005)), 0.95, 2.1, a)):
                t += 0.005
            s = s + v * (t if t < 0.115 else 0.0)
        c2 = c + s
        self.add(k, L.bed[(n + (zlib.crc32(k.encode()) & 1)) % 2], c2, yaw, item=i)
        for j, (name, w, d) in enumerate((("desk_dorm", 1.076, 0.60), ("dresser_dorm", 0.762, 0.508))):
            q, g = under[j][0] + s - c2, under[j][1]
            u, v = float(q @ r) * -sg, float(q @ f)                               # u: towards the wall
            along = abs(fwd(g) @ r) > 0.7
            hw, hd = (w / 2, d / 2) if along else (d / 2, w / 2)
            u, v = min(max(u, -0.60 + hd), 0.418 - hd), min(max(v, -0.993 + hw), 0.993 - hw)
            under[j][0] = c2 + r * u * -sg + f * v
        d0, d1 = (under[j][0] - c2) @ f, (under[1][0] - c2) @ f                    # desk and chest side by side between the posts
        d0 = (under[0][0] - c2) @ f
        gap = abs(d1 - d0) - (1.076 + 0.762) / 2
        if gap < 0:
            under[1][0] = under[1][0] + f * math.copysign(-gap, d1 - d0)
        self.add(k, "desk_dorm", under[0][0], under[0][1], sx=0.978, item=i, pad=0.01)
        self.add(k, "dresser_dorm", under[1][0], under[1][1], item=i, pad=0.01)
        chair = Bag(t="chair", at=i.chair[:2], p=under[2][0] + s, a=under[2][1], size=[0.5, 0.5], desk=True)
        self.chair(k, chair, {}, L, rnd)

    def chair(self, k, i, T, L, rnd):
        """At a desk or a table; some are pushed back a little or left at an angle."""
        desk = getattr(i, "desk", False) or i.size[0] > 0.48
        study = k == "study"
        name = ("chair_shell_orange", "chair_shell_white", "chair_shell_yellow", "chair_shell_green")[int(rnd.random() * 4)] if study else \
            ("chair_task" if (zlib.crc32(k.encode()) >> 3) % 4 == 0 else "chair_cafe_wood") if desk else L.chair
        s = 0.86 if name == "chair_task" else 1.0
        f, c, a = fwd(i.a), np.array(i.p, float), i.a
        G = shapely.buffer(self.nets[k], 0.004, join_style="mitre")
        for back, turn_ in ((rnd.uniform(0.06, 0.24), rnd.uniform(-0.3, 0.3)) if rnd.random() < 0.55 else (rnd.uniform(0.0, 0.05), rnd.uniform(-0.05, 0.05)), (0.0, 0.0)):
            w, d = (props.footprint(name)[j] * s for j in (0, 1))
            q = c - f * back
            seat = orect(*q, w - 0.04, d - 0.06, a + turn_)
            if G.covers(orect(*q, w, d, a + turn_)) and not any(p.h0 < 0.7 and shapely.intersection(p.rect, seat).area > 0.004 and
                                                               p.name.split("_")[0] in ("chair", "dresser", "closet", "sofa", "armchair", "fridge", "vanity") for p in self.pieces if p.key == k):
                break
        self.add(k, name, q, a + turn_, sx=s, sy=1.0, sz=s, item=i, pad=0.06)

    def sitting(self, k, T, L, rnd):
        """Sofa, armchairs and their tables. A sofa is deeper than its symbol: the low table makes way."""
        for i in T.get("dining_table", ()):
            c, _ = self.snug(k, i.p, 1.224, 0.914, i.a, False)
            self.add(k, "table_dining_" + L.wood, c, i.a, item=i)
        sofas, shift = [], None
        for i in T.get("sofa", ()):
            f = fwd(i.a)
            c, _ = self.snug(k, i.p + f * (0.75 - i.size[1]) / 2, 1.93, 0.75, i.a)
            sofas.append(self.add(k, "sofa_" + L.sofa, c, i.a, sx=1.015, sz=0.925, item=i))
            shift = (c + f * 0.375, f)
        for i in T.get("armchair", ()):
            f = fwd(i.a)
            c, _ = self.snug(k, i.p + f * (0.77 - i.size[1]) / 2, 0.81, 0.77, i.a, avoid=[p.rect for p in sofas])
            self.add(k, "armchair_" + L.arm, c, i.a, sx=1.0, sz=0.95, item=i)
        for i in T.get("coffee_table", ()):
            c = i.p
            if shift is not None:
                gap = float((c - shift[0]) @ shift[1]) - 0.27
                if gap < 0.3:
                    c = c + shift[1] * min(0.3 - gap, 0.12)
            c, _ = self.snug(k, c, 1.15, 0.54, i.a, False, avoid=[p.rect for p in self.pieces if p.key == k and p.name.startswith(("sofa", "armchair"))])
            self.add(k, "table_low_" + L.wood, c, i.a, sx=1.045, sz=0.96, item=i)
        for n, i in enumerate(T.get("side_table", ())):
            c, _ = self.snug(k, i.p, 0.508, 0.508, i.a, avoid=[p.rect for p in self.pieces if p.key == k and p.name.startswith(("sofa", "armchair"))])
            self.add(k, "table_side_" + ("b" if n == 0 else "a"), c, i.a, item=i)

    def other(self, k, i, L):
        w, d = i.size
        if k == "laundry":
            name = "dryer_big" if w > 1 else "sink_laundry"
            c, _ = self.snug(k, i.p, *props.footprint(name)[:2], i.a)
            self.add(k, name, c, i.a, item=i)
        elif d < 0.1:
            c, _ = self.snug(k, i.p, w, 0.05, i.a)
            seat = any(p.name == "toilet" and p.key == k and p.rect.distance(Point(c)) < 0.2 and fwd(p.yaw) @ fwd(i.a) > 0.9 for p in self.pieces)
            self.add(k, "grab_bar", c, i.a, sx=w / 0.96, y=0.09 if seat else 0.0, item=i)          # behind a toilet: over its valve
        elif k[:1].isdigit():
            c, _ = self.snug(k, i.p, 0.61, 0.69, i.a)
            self.add(k, "oven_tower_" + L.kitchen, c, i.a, item=i)
        elif k == "niche":
            pass                                                              # the vending machine is a container, see niche()
        elif k.startswith("closet"):                                          # basin for the mops: drawn by janitor(), in the corner of the two walls
            i.p, _ = self.snug(k, i.p, w, d, i.a)
            for t in (math.pi / 2, -math.pi / 2):
                c, ok = self.snug(k, i.p, d, w, i.a + t, reach=0.02, pull=0.12)
                if ok:
                    i.p = c
            i.basin = True

    # -- room to walk -----------------------------------------------------------------------------------------------------
    def floor_of(self, k):
        """(floor of a room or a flat without the lanes of its stair, small discs that one has to reach: before every door and the stair)."""
        flat = k[:1].isdigit() and len(k) == 3
        S = [s for s in self.sp[k] if not (flat and s.opts["plan"][3:] in ("s", "n"))]
        g = shapely.union_all([p for s in S for p in s.parts], **G1)
        net = shapely.buffer(shapely.buffer(g, 0.045, join_style="mitre"), -0.045, join_style="mitre")
        P = [e["p"] + e["d"] * (h[0] + h[1]) / 2 + e["n"] * 0.5 for s in S for ring in self.fl.edges.get(id(s), ()) for e in ring for h in e["holes"] if h[4] == "door" and h[2] < 0.3]
        f = self.S.steps.get(k[1:]) if flat else None
        if f is not None and k[0] == "46"[self.lv in (6, 7)]:
            P.append(f.at(-0.45) if self.lv in (4, 6) else (f.R[-1][0] + f.R[-1][1]) / 2 + f.dir(f.n - 1)[1] * 0.45)
        return net, [Point(p).buffer(0.12) for p in P]

    def raster(self, net):
        """The points of the bots' map over a room, in local axes, and their number in both directions."""
        f = self.B.frame
        c = f.world(shapely.get_coordinates(net)) / CELL
        X, Z = np.meshgrid(*(np.arange(a, b) + 0.5 for a, b in zip(np.floor(c.min(0)) - 1, np.ceil(c.max(0)) + 1)), indexing="ij")
        return f.local(np.stack([X.ravel(), Z.ravel()], 1) * CELL), X.shape

    def make_way(self, k):
        """The plan shows some furniture closer together than anybody can walk. Chairs are pushed in, tables and armchairs give way by some
        centimetres until one gets through every door and to every place of the room. Bots need more room where a way runs aslant, because on
        their map each point is joined to its four neighbours only: where they do not reach a door, a second round goes on until they do."""
        net, goals = self.floor_of(k)
        P = [p for p in self.pieces if p.key == k and not p.tall.is_empty]
        chairs = [p for p in P if p.name.startswith("chair")]
        tables = [p for p in P if p.name.startswith(("table_dining", "table_round"))]
        off = lambda t, c: float(np.hypot(*(c.c - t.c))) - t.w / 2 if "round" in t.name else shapely.distance(t.rect, Point(c.c))      # from the edge of a table to the middle of a chair
        near = {id(t): [c for c in chairs if off(t, c) < 0.55] for t in tables}
        units = [[t, *near[id(t)]] for t in tables] + [[c] for c in chairs] + [[p] for p in P if p.name.startswith(("armchair", "sofa", "table_side"))]
        if not units:
            return
        still = [orect(*(q.c + right(q.a) * (a + b) / 2), b - a, q.d, q.a) for q in self.kitchens if q.key == k for a, b in q.spans]
        block = still + [p.tall for p in P if not any(p in u for u in units)]
        still += [p.rect for p in P if not any(p in u for u in units)]
        loose = list({id(p): p for u in units for p in u}.values())
        start, seat = {id(p): p.c for p in loose}, {id(c): t for t in tables for c in near[id(t)]}
        free = {id(p): net.contains(Point(p.c - fwd(p.yaw) * (p.d / 2 + 0.25))) for p in loose}
        limit = {id(p): 0.34 if p in chairs else 0.42 if p.name.startswith(("table_round", "armchair")) else 0.3 if free[id(p)] or not p.name.startswith("sofa") else 0.16 for p in loose}
        RADII = [(0.26 + 0.02 * i, 1.0 if i < 9 else 0.4) for i in range(10)]                     # half the width of a way, what it is worth
        WAYS = list(RADII)
        grow = lambda g, r: shapely.buffer(g, r, quad_segs=3)
        wide = [(0.46, 1.0), (BODY, 3.0)]                                        # for bots: enough in every direction, and their map itself
        floor = {r: shapely.difference(shapely.buffer(net, -r), shapely.union_all([grow(g, r) for g in block])) for r, _ in RADII + wide[:1]}
        G6, grown = shapely.buffer(net, 0.006, join_style="mitre"), {}
        shapely.prepare(G6)
        grid, shape = self.raster(net)
        spots = shapely.points(grid)
        stand = shapely.contains_xy(shapely.buffer(net, -BODY), *grid.T) & ~np.any([shapely.dwithin(g, spots, BODY) for g in block] or [np.zeros(len(grid), bool)], 0)

        def field():
            """What `parts` gives, for bots."""
            ok = stand.copy()
            for p in loose:
                t = (id(p), "bots", round(p.c[0], 4), round(p.c[1], 4), p.yaw)
                if t not in grown:
                    grown[t] = shapely.dwithin(p.tall, spots, BODY)
                ok &= ~grown[t]
            todo, G = set(np.flatnonzero(ok).tolist()), []
            while todo:
                g, edge = [], [todo.pop()]
                while edge:
                    i = edge.pop()
                    g.append(i)
                    for j in (i - 1, i + 1, i - shape[1], i + shape[1]):                      # the outermost rows are never free
                        if j in todo:
                            todo.remove(j)
                            edge.append(j)
                if len(g) > 3:
                    G.append(shapely.buffer(shapely.multipoints(grid[g]), 0.72 * CELL, quad_segs=1))
            main = max(G, key=lambda g: (sum(g.intersects(d) for d in goals), g.area), default=None)
            return main, [g for g in G if g is not main]

        def parts(r):
            """(the place where one comes in, all other places) for a walker of this radius."""
            if r == BODY:
                return field()
            U = []
            for p in loose:
                t = (id(p), r, round(p.c[0], 4), round(p.c[1], 4), p.yaw)
                if t not in grown:
                    grown[t] = grow(p.tall, r)
                U.append(grown[t])
            G = [g for g in polygons(shapely.difference(floor[r], shapely.union_all(U))) if g.area > 0.03]
            main = max(G, key=lambda g: (sum(g.intersects(d) for d in goals), g.area), default=None)
            return main, [g for g in G if g is not main]

        def loss(r):
            m, rest = parts(r)
            much, small = (4.0, 0.0) if r == BODY else (0.2, 0.15)
            return sum((1.0 if g.area > much else small) * min(g.area, 2.0) for g in rest) + (4.0 if m is None else 2.0 * sum(not m.intersects(d) for d in goals))

        shut = lambda: sum(w * loss(r) for r, w in WAYS)
        cost = lambda: sum((0.2 if p in chairs else 0.6) * float(np.hypot(*(p.c - start[id(p)]))) for p in loose)

        def between(m, g):
            """Middles of all places where g comes near to m."""
            c = shapely.intersection(g.boundary, shapely.buffer(m, m.distance(g) + 0.3, quad_segs=3))
            c = shapely.line_merge(c) if c.geom_type == "MultiLineString" else c
            return [shapely.shortest_line(m, q).centroid for q in getattr(c, "geoms", [c])]

        def gaps():
            """Where ways are cut off, the worst first: (middle of the gap, reach)."""
            out = []
            for r, w in WAYS:
                m, rest = parts(r)
                if m is not None:
                    out += [(-w * min(g.area, 2.0), a, r) for g in rest if g.area > 0.2 for a in between(m, g)]
                    out += [(-2.0 * w, shapely.shortest_line(m, d).centroid, r) for d in goals if not m.intersects(d)]
            return [t[1:] for t in sorted(out, key=lambda t: t[0])]

        def alone(p):
            """Does p stand where it may, not farther from its place than allowed?"""
            g, d = p.rect, p.c - start[id(p)]
            if id(p) in seat:                                                  # a chair stays at its table, not farther away than it was
                t = seat[id(p)]
                d = d - (t.c - start[id(t)])
                if d @ fwd(p.yaw) < -0.05 or off(t, p) < 0.03:
                    return False
            return np.hypot(*d) <= limit[id(p)] and G6.covers(g) and not any(shapely.intersection(g, s).area > 0.004 for s in still)

        clash = lambda p, q: not (id(p) in seat and q is seat[id(p)] or id(q) in seat and p is seat[id(q)]) and shapely.intersection(p.rect, q.rect).area > 0.008

        def shift(u, d):
            """Moves a unit; chairs in its way are pushed in. False when that does not work."""
            was = {id(p): any(clash(p, q) for q in P if q is not p) for p in u}
            for p in u:
                p.c = p.c + d
            if not all(alone(p) for p in u):
                return False
            for p in u:
                for q in P:
                    if q in u or not clash(p, q):
                        continue
                    if q not in chairs or p in chairs:
                        if not was[id(p)]:
                            return False
                        continue
                    for _ in range(7):
                        q.c = q.c + fwd(q.yaw) * 0.04
                        if not alone(q):
                            return False
                        if not clash(p, q):
                            break
                    else:
                        return False
            return True

        def step(aim, r, base):
            """The best single move near one gap."""
            best, was, old = None, loss(r), [p.c for p in loose]
            for u in units:
                if min(shapely.distance(p.rect, aim) for p in u) > r + 0.3:
                    continue
                f = fwd(u[0].yaw)
                for d in [f * s for s in (0.05, 0.1, 0.16)] + [np.array([math.sin(a), math.cos(a)]) * s for a in np.arange(8) * math.pi / 4 + u[0].yaw for s in (0.05, 0.12)]:
                    if shift(u, d) and loss(r) < was - 0.01:
                        n = shut()
                        v = n + cost()
                        if v < base - 0.02 and (best is None or v < best[0]):
                            best = (v, [p.c for p in loose], n)
                    for p, c in zip(loose, old):
                        p.c = c
            return best

        def run():
            now = shut()
            for _ in range(20):
                seen = []
                for aim, r in gaps():
                    if any(aim.distance(q) < 0.15 for q in seen):
                        continue
                    seen.append(aim)
                    best = step(aim, r, now + cost())
                    if best is not None:
                        _, C, now = best
                        for p, c in zip(loose, C):
                            p.c = c
                        break
                else:
                    break
            return now + cost(), [(p.c, p.yaw) for p in loose]

        def set_(state):
            for p, (c, yaw) in zip(loose, state):
                p.c, p.yaw = c, yaw

        def legs():
            """Where the legs of the dining tables stand, by table."""
            return {id(t): [orect(*(t.pivot + right(t.yaw) * x * t.sx - fwd(t.yaw) * z * t.sz), 2 * hx + 0.012, 2 * hz + 0.012, t.yaw) for x, _, z, hx, _, hz, _ in props.boxes(t.name) if hx < 0.05] for t in tables}

        def touching(p, q, feet):
            """How far two pieces stand in each other or closer together than a gap that one sees. A chair at its own table only keeps clear of the legs."""
            t = q if seat.get(id(p)) is q else p if seat.get(id(q)) is p else None
            if t is not None:
                return 40 * sum(shapely.intersection((q if t is p else p).rect, g).area for g in feet[id(t)])
            return max(shapely.intersection(shapely.buffer(p.rect, 0.012, join_style="mitre"), q.rect).area - 1e-5, 0.0)

        def apart(least=2e-4):
            """Up to here pieces may stand in each other by a centimetre. Now they move apart, no farther than it takes and only where no way gets worse."""
            given_up, seats = set(), [p for p in P if p.name.startswith(("chair", "armchair", "sofa", "table"))]
            for _ in range(24):
                feet = legs()
                now, i, j = max(((touching(p, q, feet), i, j) for i, p in enumerate(seats) for j, q in enumerate(seats[:i]) if (i, j) not in given_up and p.rect.distance(q.rect) < 0.02), default=(0.0, 0, 0))
                if now < least:
                    return
                a, b, was, old = seats[i], seats[j], shut(), [p.c for p in loose]
                U = [u for u in units if (a in u) != (b in u)] + [[p] for p in (a, b) if p in chairs]
                before = {(id(p), id(q)): touching(p, q, feet) for u in U for p in u for q in P if q is not p and p.rect.distance(q.rect) < 0.02}

                def fits(u):
                    F = legs()
                    return touching(a, b, F) < least and all(alone(p) for p in u) and shut() < was + 0.03 and all(
                        touching(p, q, F) <= max(before.get((id(p), id(q)), 0.0), least) for p in u for q in P if q not in u and p.rect.distance(q.rect) < 0.02)

                def moved():
                    for s in np.arange(1, 13) * 0.0125:
                        for u in U:
                            for w in np.arange(8) * math.pi / 4 + u[0].yaw:
                                for p in u:
                                    p.c = p.c + fwd(w) * s
                                if fits(u):
                                    return True
                                for p, c in zip(loose, old):
                                    p.c = c
                if not moved():
                    given_up.add((i, j))
                    self.notes.append(f"{self.lv}: {a.name} and {b.name} in {k} stay in each other near {np.round(self.B.frame.world(a.c[None])[0], 2)}")

        good = lambda: sum(loss(r) for r, _ in RADII[:8]) < 0.4
        known, name = self.B.__dict__.setdefault("solved", {}), (k[1:] if flat_key(k) else k)     # the same room some storeys below
        place = lambda p: (p.name.split("_")[0], round(p.item.at[0], 1), round(p.item.at[1], 1))

        def below():
            for p in loose:
                if place(p) in known[name]:
                    d, yaw = known[name][place(p)]
                    p.c, p.yaw = p.item.p + d, yaw
            return good()

        best = (shut() + cost(), [(p.c, p.yaw) for p in loose])
        for way in ("as it is", "as below", "search", 0.0, 0.14):               # the last two: with all chairs straight at their tables
            if good():
                break
            if way == "as below":
                if name not in known:
                    continue
                if below():
                    best = (0.0, [(p.c, p.yaw) for p in loose])
                    break
            elif way in (0.0, 0.14):
                for p in loose:
                    p.c = start[id(p)]
                    if id(p) in seat:
                        p.c, p.yaw = p.item.p + fwd(p.item.a) * way, p.item.a
                        if not alone(p):
                            p.c = p.item.p
            best = min(best, run(), key=lambda t: t[0])
            set_(best[1])
        set_(best[1])
        for c in chairs if k == "study" else ():                               # two tables between slanting walls: chairs pushed in as on the plan
            was, d = c.c, off(seat[id(c)], c) - 0.09 if id(c) in seat else 0.0
            c.c = c.c + fwd(c.yaw) * max(d, 0.0)
            if not alone(c) or any(clash(c, q) for q in P if q is not c):
                c.c = was
        if loss(BODY) > 1.0:
            now = [(p.c, p.yaw) for p in loose]
            if name not in known or not below() or loss(BODY) > 1.0:
                set_(now)
                WAYS.extend(wide)
                set_(run()[1])
        apart()
        known[name] = {place(p): (p.c - p.item.p, p.yaw) for p in loose if p.item is not None}
        self.ways = getattr(self, "ways", {})
        self.ways[k] = [round(loss(r), 2) for r, _ in RADII + [(BODY, 1.0)]]

    # -- kitchens ---------------------------------------------------------------------------------------------------------
    def kitchen(self, k, T, L):
        C = T.get("counter", ())
        for i in T.get("fridge", ()):
            c, _ = self.snug(k, i.p, 0.76, 0.756, i.a)
            self.add(k, "fridge", c, i.a, item=i)
        if not C:
            return
        done = []
        for i in sorted(C, key=lambda i: (i.kind != "run", -i.size[0])):
            r, f, (w, d) = right(i.a), fwd(i.a), i.size
            c, _ = self.snug(k, i.p, w - 0.02, d, i.a, i.kind == "run")
            back = c - f * d / 2
            spans = [((self.S.pt(q[:2]) - c) @ r - q[2] / 2, (self.S.pt(q[:2]) - c) @ r + q[2] / 2) for q in i.pieces] if i.pieces else [(-w / 2, w / 2)]
            spans = [[float(a), float(b)] for a, b in sorted(spans)]
            for e in done:                                                      # round a corner: this row begins at the front of the other one
                g = shapely.intersection(orect(*c, w, d - 0.02, i.a), e)
                if g.area > 0.01:
                    s = (shapely.get_coordinates(g) - c) @ r
                    if s.min() < -w / 2 + 0.05:
                        spans[0][0] = float(s.max())
                    else:
                        spans[-1][1] = float(s.min())
            for q in (0, -1):                                                  # up to the wall beside it
                sg = 1 if q else -1
                end = spans[q][1 if q else 0]
                p = c + r * end
                g = shapely.intersection(self.nets[k], LineString([p - r * sg * 0.05, p + r * sg * 0.3]))
                gap = max((s.length for s in getattr(g, "geoms", [g]) if s.distance(Point(p - r * sg * 0.05)) < 0.02), default=0.35) - 0.05
                if -0.04 < gap < (0.26 if i.kind == "peninsula" else 0.09):
                    spans[q][1 if q else 0] = end + sg * gap
            on = lambda t: [j for j in T.get(t, ()) if abs((j.p - c) @ r) < w / 2 + 0.1 and abs((j.p - c) @ f) < d / 2]
            fixed = [((j.p - c) @ r - 0.3, (j.p - c) @ r + 0.3, "dish") for j in on("dishwasher")]
            stoves, tops = [], []
            for j in on("stove"):
                s = float((j.p - c) @ r)
                if j.size[1] > 0.6:
                    q = self.add(k, "stove_range", back + r * s + f * 0.365, i.a, item=j)
                    stoves.append((s - 0.385, s + 0.385))
                    for e in spans:                                            # the cabinets beside it reach up to it
                        e[0] = s + 0.387 if 0 < e[0] - s - 0.385 < 0.07 else e[0]
                        e[1] = s - 0.387 if 0 < s - 0.385 - e[1] < 0.07 else e[1]
                else:
                    tops.append((s - 0.453, s + 0.453))
                    fixed.append((s - 0.45, s + 0.45, "cook"))
                    self.add(k, "cooktop", c + r * s, i.a, y=0.91, item=j)
                    stoves.append((s - 0.38, s + 0.38))
                self.add(k, "hood_microwave", back + r * s + f * 0.2, i.a)
            for j in on("kitchen_sink"):
                s, h = float((j.p - c) @ r), 0.4 if j.size[0] > 0.55 else 0.33
                fixed.append((s - h, s + h, "sink"))
            bare = i.corner and [(self.S.pt(i.corner[:2]) - c) @ r + s * i.corner[2] / 2 for s in (-1, 1)]
            self.kitchens.append(Bag(key=k, c=c, a=i.a, w=w, d=d, kind=i.kind, spans=spans, fixed=fixed, stoves=stoves, ranges=not tops, upper=i.upper_d, bare=bare, look=L, item=i, owner=None))
            done.append(orect(*c, w, d, i.a))
        # round a corner: no doors where the other row stands in front, and a strip beside it, so that the handles pass each other
        rows = [q for q in self.kitchens if q.key == k]
        for q in rows:
            r, f = right(q.a), fwd(q.a)
            for o in rows:
                g = shapely.intersection(orect(*(q.c + f * (q.d / 2 + 0.2)), q.w, 0.3, q.a), orect(*o.c, o.w, o.d, o.a)) if o is not q and q.kind == o.kind == "run" else None
                if g is not None and g.area > 0.02:
                    s = (shapely.get_coordinates(g) - q.c) @ r
                    a, b, m = float(s.min()) - 0.05, float(s.max()) + 0.05, float(s.mean())
                    a, b = max([a] + [x[1] for x in q.fixed if (x[0] + x[1]) / 2 < m]), min([b] + [x[0] for x in q.fixed if (x[0] + x[1]) / 2 >= m])
                    if b - a > 0.1:
                        q.fixed.append((a, b, "filler"))
        # doors of sinks and dishwashers that would overlap share the space between them
        for q in self.kitchens:
            q.fixed.sort()
            for n, (u, v) in enumerate(zip(q.fixed, q.fixed[1:])):
                if v[0] < u[1]:
                    if u[2] == "sink":
                        q.fixed[n] = (u[0], v[0], u[2])
                    elif v[2] == "sink":
                        q.fixed[n + 1] = (u[1], v[1], v[2])

    def behind(self, q):
        """Windows and other holes in the wall behind a row of cabinets: (from, to, y0, y1) along the row."""
        r, f, back, out, solid = right(q.a), fwd(q.a), q.c - fwd(q.a) * q.d / 2, [], []
        for s in self.sp[q.key]:
            for ring in self.fl.edges.get(id(s), ()):
                for e in ring:
                    if e["n"] @ f < 0.98 or min(abs((e[i] - back) @ f) for i in "pq") > 0.12 or e["kind"] not in ("wall", "outer"):
                        continue
                    s0, s1 = (e["p"] - back) @ r, (e["q"] - back) @ r
                    solid.append(tuple(sorted((s0, s1))))
                    for h in e["holes"]:
                        a, b = s0 + (s1 - s0) * h[0] / e["L"], s0 + (s1 - s0) * h[1] / e["L"]
                        out.append((min(a, b), max(a, b), h[2], h[3]))
        return out, solid

    def wall_line(self, q, reach=0.3):
        """The wall behind a row of cabinets, which does not always run quite along it: the strips between row and wall, and the faces of the wall as
        (from, to, normal). All of it in the axes of the row: x along it, z towards the wall."""
        r, f, lo, hi, z = right(q.a), fwd(q.a), q.spans[0][0], q.spans[-1][1], q.d / 2
        net = shapely.transform(self.nets[q.key], lambda p: np.stack([(p - q.c) @ r, -((p - q.c) @ f)], 1))
        g = shapely.intersection(net, shapely.box(lo, z, hi, z + reach), **G1)
        strips = [p for p in polygons(g) if p.bounds[1] < z + 0.003 and p.bounds[3] < z + reach - 0.003 and p.area > 5e-5]
        faces = []
        for p in polygons(shapely.orient_polygons(net)):
            for ring in (p.exterior, *p.interiors):
                C = shapely.get_coordinates(ring)
                for a, b in zip(C, C[1:]):
                    L = float(np.hypot(*(b - a)))
                    if L < 1e-3:
                        continue
                    d, s0, s1 = (b - a) / L, 0.0, L
                    if d[0] < -0.7:
                        s0, s1 = max(0.0, (hi + 0.012 - a[0]) / d[0]), min(L, (lo - 0.012 - a[0]) / d[0])
                    elif d[0] > 0.3 or L > reach or min(a[0], b[0]) < lo - 0.01 or max(a[0], b[0]) > hi + 0.01 or min(a[1], b[1]) < z - 0.05:      # not even the side of a step
                        continue
                    if s1 - s0 > 1e-3 and all(z - 0.06 < v < z + reach for v in (a[1] + d[1] * s0, a[1] + d[1] * s1)):
                        faces.append((a + d * s0, a + d * s1, np.array([-d[1], d[0]])))
        return strips, faces, net

    def up_to_wall(self, m, q, parts, holes, front, top, tile):
        """Closes what stands open between a row of cabinets and its wall: tiles on the wall itself, the worktop goes on to it, and so do the free ends."""
        strips, faces, net = self.wall_line(q)
        z, lo, hi = q.d / 2, q.spans[0][0], q.spans[-1][1]
        ends = [[a + n * 0.006, b + n * 0.006] for a, b, n in faces]
        for i in range(len(faces) - 1):                                         # the tiles of two faces meet in front of the corner between them
            (a, b, n), (u, v, o) = faces[i], faces[i + 1]
            if np.hypot(*(b - u)) < 2e-3:
                ends[i][1] = ends[i + 1][0] = b + (n + o) * 0.006 / (1 + n @ o)
        for (a, b, n), (p, q_) in zip(faces, ends):
            L = float(np.hypot(*(b - a)))
            d = (b - a) / L
            for u, v in cut([(0.0, L)], sorted(tuple(sorted(((h[0] - 0.05 - a[0]) / d[0], (h[1] + 0.05 - a[0]) / d[0]))) for h in holes if h[2] < 1.42 and h[3] > 0.95) if d[0] < -0.7 else ()):
                m.vrect(tile, p if u < 1e-6 else a + d * u + n * 0.006, q_ if v > L - 1e-6 else a + d * v + n * 0.006, 0.91, 1.42)
        if not strips:
            return
        gap = shapely.union_all(strips)
        m.flat(top, gap, 0.91)

        def end(x, s, y0, y1, mat):
            g = shapely.intersection(gap, LineString([(x - s * 0.003, z - 0.01), (x - s * 0.003, z + 0.35)]))
            w = max((k.bounds[3] - z for k in getattr(g, "geoms", [g]) if not k.is_empty and k.bounds[1] < z + 0.004), default=0.0)
            if w > 0.006 and net.contains(Point(x + s * 0.02, z + w / 2)):
                a, b = (x, z + w), (x, z)
                m.vrect(mat, *((a, b) if s > 0 else (b, a)), y0, y1)
        for x, s in ((lo, -1), (hi, 1)):
            end(x - s * 0.001, s, 0.0, 0.87, front)
            end(x, s, 0.87, 0.91, top)
        for a, b, low in parts:
            low = low or 1.42
            for x, s in ((a, -1), (b, 1)):
                if not any(abs(k[1 if s < 0 else 0] - x) < 0.02 for k in parts):
                    end(x - s * 0.0005, s, low, 2.12, front)
            g = shapely.intersection(gap, shapely.box(a, z - 0.01, b, z + 0.35), **G1)
            m.flat(front, g, low, False)
            m.flat(front, g, 2.12)

    def build_kitchen(self, q, key, y):
        L = q.look
        front, top, tile = KITCHENS[L.kitchen]
        seed = zlib.crc32(f"{q.key}{q.kind}".encode())
        m, D, r, f = Mesh(), q.d, right(q.a), fwd(q.a)
        C = self.B.col
        at = lambda x, z: q.c + r * x - f * z
        if q.kind == "peninsula":
            deep = min(0.60, D - 0.05)
            for a, b in q.spans:
                cabinets(m, a, b, D, deep, modules(a, b, q.fixed, seed % 3), front, top, "wood_panel_walnut" if L.wood == "b" else "wood_panel_oak")
                p = at((a + b) / 2, -D / 2 + 0.03 + deep / 2)
                C.box(*p, y, y + 0.87, b - a, deep, q.a, TAG["wood"])
                C.box(*q.c + r * (a + b) / 2, y + 0.87, y + 0.91, b - a, D, q.a, TAG["wood"])
        else:
            holes, wall = self.behind(q)
            for a, b in q.spans:
                fx = [x for x in q.fixed if x[1] > a + 0.05 and x[0] < b - 0.05]
                cabinets(m, a, b, D, D - 0.03, modules(a, b, fx, seed % 3), front, top)
                C.box(*at((a + b) / 2, 0), y, y + 0.91, b - a, D, q.a, TAG["wood"])
            lo, hi = q.spans[0][0], q.spans[-1][1]
            free = lambda y0, y1: cut([(lo, hi)], [(h[0] - 0.05, h[1] + 0.05) for h in holes if h[2] < y1 and h[3] > y0])
            if q.bare:                                                           # the wall at the end of the row too
                x, s = (hi, 1) if q.bare[1] > (lo + hi) / 2 else (lo, -1)
                m.vrect(tile, (x - s * 0.01, -s * D / 2), (x - s * 0.01, s * D / 2), 0.91, 1.42)
            deep, parts = min(max(q.upper or 0.32, 0.31), 0.34), []
            for a, b in cut(free(1.42, 2.12), q.stoves + ([tuple(q.bare)] if q.bare else [])):
                n = max(1, math.ceil((b - a) / 0.75 - 0.05))
                parts += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n, None) for i in range(n)] if b - a > 0.14 else []
            for a, b in q.stoves:
                parts += [(a, b, 1.85)] if any(u <= a + 0.02 and v >= b - 0.02 for u, v in free(1.85, 2.12)) else []
            uppers(m, sorted(parts), D, deep, front)
            self.up_to_wall(m, q, parts, holes, front, top, tile)
            for a, b, l in parts:
                C.box(*at((a + b) / 2, D / 2 - deep / 2), y + (l or 1.42), y + 2.12, b - a, deep, q.a, TAG["wood"])
            busy = [(x[0], x[1]) for x in q.fixed if x[2] in ("sink", "cook")]
            spots = [(a + b) / 2 for a, b in cut([tuple(s) for s in q.spans], busy) if b - a > 0.32]
            wide = [(a, b) for a, b in cut([tuple(s) for s in q.spans], busy) if b - a > 0.95]
            spots = [x for x in spots if not any(a < x < b for a, b in wide)] + [a + (b - a) * t for a, b in wide for t in (0.25, 0.75)]
            clutter(m, spots[:3], D / 2 - 0.2, 0.91, seed & 255)
        lay(self.B.mesh(key), m, q.c, q.a, y)

    def ledge(self, p, key, y, w, d, h, mat):
        """Ledge between a tub or a washstand and the walls round it: those of the plan do not always run along it. w, d, h: size of the thing itself.
        A narrow one is of the same stuff as the thing. A wide one beside a tub has a front of tiles under a plate of stone: joints on top would meet none on the wall."""
        G, r, f, side = self.nets[p.key], right(p.yaw), fwd(p.yaw), []
        c = p.pivot
        for s in (-1, 1):                                                       # a wall at this end, or does the tub stand free there?
            L = [shapely.intersection(G, LineString([c + r * s * (w / 2 - 0.02) + f * t * d, c + r * s * (w / 2 + 0.2) + f * t * d])) for t in (-0.42, 0.0, 0.42)]
            far = [max((k.length for k in getattr(g, "geoms", [g]) if k.distance(Point(c + r * s * (w / 2 - 0.02) + f * t * d)) < 0.02), default=0.02) - 0.02 for g, t in zip(L, (-0.42, 0.0, 0.42))]
            side.append(max(far) + 0.01 if max(far) < 0.09 else 0.0)
        a, b, back = -w / 2 - side[0], w / 2 + side[1], 0.32
        zone = orect(*(c + r * (a + b) / 2 - f * back / 2), b - a, d + back, p.yaw)
        g = shapely.difference(shapely.intersection(G, zone), orect(*(c + f * 0.1), w - 0.002, d + 0.198, p.yaw), **G1)
        for q in polygons(g):
            if q.area > 4e-4 and q.distance(p.rect) < 0.004 and q.area / q.length > 0.0015:      # wider than 3 mm
                wide = mat == "tile_white" and shapely.buffer(q, -0.035).area > 0
                side, top = ("tile_white", "marble_light") if wide else ("prop_porcelain",) * 2 if mat == "tile_white" else (mat, mat)
                K.prism(self.B, key, q, y, y + h, side, top, collide=q.area > 0.05)

    def over_fridge(self, p, key, y):
        """Cabinet above a fridge that stands at a wall."""
        front = KITCHENS[look(p.key).kitchen][0]
        r, f = right(p.yaw), fwd(p.yaw)
        back = p.c - f * p.d / 2
        g = shapely.intersection(self.nets[p.key], LineString([back - f * 0.06, back + f * 0.02]))
        c, w = self.width(p.key, p.c, 0.86, p.d, p.yaw, 0.2)
        if g.length > 0.05 or abs((c - p.c) @ r) > 0.12:
            return
        m, D = Mesh(), 0.60
        uppers(m, [(-w / 2, w / 2, 1.80)], D, D, front)
        c = c - f * ((c - back) @ f) + f * D / 2
        lay(self.B.mesh(key), m, c, p.yaw, y)
        self.B.col.box(*c, y + 1.8, y + 2.12, w, D, p.yaw, TAG["wood"])

    # -- into the rooms -----------------------------------------------------------------------------------------------------
    def fill(self, R):
        """Registers what stands in this room and puts up what belongs to it."""
        self.prepare()
        k = fam(R.s.opts.get("plan", ""))
        near = shapely.buffer(R.net, 0.02)
        shapely.prepare(near)
        for p in self.pieces:
            if p.key == k and near.intersects(p.rect):
                R.take(p.box)
                if p.owner is R.s:
                    self.B.prop(p.name, *p.pivot, p.yaw, R.y + p.y, R.key, p.sx, p.sy, p.sz)
                    self.B.fixed.add(self.B.inst[-1][:4])
                    if p.name == "fridge":
                        self.over_fridge(p, R.key, R.y)
                    elif p.name.startswith("bathtub"):
                        self.ledge(p, R.key, R.y, 1.528 * p.sx, 0.817, 0.50, "tile_white")
                    elif p.name.startswith("vanity"):
                        self.ledge(p, R.key, R.y, p.w, p.d, 0.86, "marble_light")
        for q in self.kitchens:
            if q.key != k:
                continue
            if q.owner is None:
                q.owner = max(self.sp[k], key=lambda s: shapely.intersection(s.net, orect(*q.c, q.w, q.d, q.a)).area)
            r = right(q.a)
            for a, b in q.spans:
                g = orect(*(q.c + r * (a + b) / 2), b - a, q.d, q.a)
                if near.intersects(g):
                    R.take(obb(*(q.c + r * (a + b) / 2), (b - a) / 2, q.d / 2, q.a, 0, 0.93))
                    if q.kind == "run":
                        R.take(obb(*(q.c + r * (a + b) / 2 - fwd(q.a) * (q.d / 2 - 0.17)), (b - a) / 2, 0.17, q.a, 1.4, 2.12))
            if q.owner is R.s:
                self.build_kitchen(q, R.key, R.y)
        for b in self.beside.get(k, ()):
            R.take(b)
        for p in self.of(k, "bed"):                                            # nothing hangs on a wall that a loft bed hides, nor half behind its posts
            for e in R.walls(0.4) if p.name.startswith("bed_loft") else ():
                s, o = ((shapely.get_coordinates(p.rect) - e.p) @ v for v in (e.d, e.n))
                a, b = max(s.min() - 0.04, 0.0), min(s.max() + 0.04, e.L)
                if b - a > 0.1 and -0.05 < o.min() < 0.9:
                    q = max(o.min(), 0.06)
                    R.take(obb(*e.at((a + b) / 2, q / 2), (b - a) / 2, q / 2, e.yaw, 0.95, 2.05))
        self.guard(R, k)
        take = R.take

        def keep(b, i=None):
            self.beside.setdefault(k, []).append(b)
            take(b, i)
        R.take = keep
        return k

    def guard(self, R, k):
        """What is put up beside the pieces of the plan stays out of narrow ways and from before wash basins, closets and worktops,
        and never closes off a corner: Room.free also asks for that from now on."""
        if k not in self.narrow:
            net = self.floor_of(k)[0]
            mine = [p for p in self.pieces if p.key == k]
            rows = [(q.c + right(q.a) * (a + b) / 2, b - a, q) for q in self.kitchens if q.key == k for a, b in q.spans]
            O = [p.tall for p in mine] + [orect(*c, w, q.d, q.a) for c, w, q in rows]
            way = shapely.difference(shapely.buffer(net, -0.36), shapely.buffer(shapely.union_all(O), 0.36, quad_segs=3))
            g = shapely.difference(way, shapely.buffer(shapely.buffer(way, -0.3), 0.31))
            front = [orect(*(p.c + fwd(p.yaw) * (p.d / 2 + 0.33)), p.w, 0.66, p.yaw) for p in mine if p.name.startswith(("vanity", "toilet", "closet", "fridge", "washer"))]
            front += [orect(*(c + fwd(q.a) * (q.d / 2 + 0.33)), w, 0.66, q.a) for c, w, q in rows]
            front += [orect(*(p.pivot - right(p.yaw) * 0.80 + fwd(p.yaw) * 0.75), 0.66, 0.62, p.yaw) for p in mine if p.name.startswith("bed_loft")]      # the way up
            self.narrow[k] = way, shapely.buffer(shapely.union_all([p for p in polygons(g) if p.area > 0.03]), 0.34, quad_segs=3), shapely.union_all(front)
        (way, slim, front), free, n = self.narrow[k], R.free, len(R.occ)
        corners = lambda b: Polygon([(b[0] + b[4] * i * b[2] - b[5] * j * b[3], b[1] + b[5] * i * b[2] + b[4] * j * b[3]) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        stops = lambda b: b[6] < 1.8 and b[7] > STEP + 0.05
        pockets = lambda p: sum(q.area > 0.06 for q in polygons(p))

        def ask(b, doors=True, inside=True):
            if not free(b, doors, inside):
                return False
            if not doors or b[6] > 1.8 or b[7] < 0.1:
                return True
            c = corners(b)
            if slim.intersects(c) or b[6] < 0.5 and front.intersects(c):
                return False
            if not stops(b):
                return True
            now = shapely.difference(way, shapely.union_all([shapely.buffer(corners(o), 0.36, quad_segs=3) for o in R.occ[n:] if stops(o)]))
            return pockets(shapely.difference(now, shapely.buffer(c, 0.36, quad_segs=3))) <= max(1, pockets(now))
        R.free = ask

    def of(self, k, *names):
        return [p for p in self.pieces if p.key == k and p.name.startswith(names)]

    # -- windows --------------------------------------------------------------------------------------------------------------
    def openings(self, R):
        """The windows of a room, each of them once: a window often lies on several pieces of wall that run on in one line. (at, a, b, y0, y1, left, right):
        at(s, off) gives points along that line, left and right say what is at its ends: 0 the window ends there, 1 so does the wall, in a corner with
        glass on the other side too, 2 the glass goes on behind a wall or a column."""
        join = lambda a, b: a["kind"] == b["kind"] == "outer" and a["d"] @ b["d"] > 0.9945 and np.hypot(*(b["p"] - a["q"])) < 0.06
        glass = lambda e: any(h[4] == "window" for h in e["holes"])
        for ring in self.fl.edges.get(id(R.s), ()):
            E = [e for e in ring if e["L"] > 0.02]
            i = next((i for i in range(len(E)) if not join(E[i - 1], E[i])), 0)
            runs = []
            for e in E[i:] + E[:i]:
                if runs and join(runs[-1][-1], e):
                    runs[-1].append(e)
                else:
                    runs.append([e])
            for j, run in enumerate(runs):
                off = np.concatenate([[0.0], np.cumsum([e["L"] for e in run])])
                L, W = float(off[-1]), []
                for a, b, y0, y1 in sorted((o + h[0], o + h[1], h[2], h[3]) for o, e in zip(off, run) for h in e["holes"] if h[4] == "window" and h[2] < 1.8 and run[0]["kind"] == "outer"):
                    if W and a < W[-1][1] - 0.1:
                        W[-1][1] = max(b, W[-1][1])
                    else:
                        W.append([a, b, y0, y1])

                def at(s, o=0.0, run=run, off=off):
                    i = min(max(int(np.searchsorted(off, s, "right")) - 1, 0), len(run) - 1)
                    return run[i]["p"] + run[i]["d"] * (s - off[i]) + run[i]["n"] * o
                for a, b, y0, y1 in W:
                    ends = [2 if o > 0.25 else 1 if o > -0.2 and glass(e) else 0 for o, e in ((-a, runs[j - 1][-1]), (b - L, runs[(j + 1) % len(runs)][0]))]
                    yield at, L, max(a, 0.0), min(b, L), y0, y1, *ends

    def drapes(self, R, kind):
        """A rod over each window, a curtain at both ends of it. Where a bed or a desk stands in the way of both, a blind in the opening."""
        cloth = dict(a="drywall_white", b="int_wall_mustard", c="int_wall_teal", d="int_wall_slate")[kind]
        m, y = R.mesh, R.y
        for at, L, a, b, y0, y1, left, right_ in self.openings(R):
            if b - a < 0.3:
                continue
            u, v = max(a - 0.14, 0.13 if left == 1 else 0.02), min(b + 0.14, L - (0.13 if right_ == 1 else 0.02))
            p, q = at(u, 0.07), at(v, 0.07)
            n = float(np.hypot(*(q - p)))
            d = (q - p) / n
            yaw, top = math.atan2(-d[1], -d[0]), min(y1 + 0.1, R.h - 0.05)      # facing the room
            share = min(max(0.16 * (b - a), 0.28), 0.9)
            hung = []
            for s, go in ((0.03 + share / 2, left < 2), (n - 0.03 - share / 2, right_ < 2)):
                for s, low in ((s + o * (1 if s < n / 2 else -1), l) for o in (0.0, 0.05, 0.1) for l in ((0.02,) if y0 < 0.3 else (y0 - 0.12, y0 - 0.01, y0 + 0.07))):
                    box = obb(*(p + d * s), share / 2 + 0.02, 0.055, yaw, low, top)
                    if go and R.free(box, False) and not (hung and b - a < 1.1):
                        hung.append((s, low, box))                             # beside a post or a shelf it hangs a little farther in
                        break
            if not hung:
                if min(left, right_) < 2:
                    self.blind(R, at, a, b, y0, y1, cloth, R.rnd.uniform(0.3, 0.6))
                continue
            for s in (0.0, n):                                                 # rod with its ends and brackets
                turn(m, "metal_black", (p[0] + d[0] * s, y + top, p[1] + d[1] * s), (d[0] * (1 if s else -1), 0, d[1] * (1 if s else -1)), [(0.011, 0), (0.021, 0.004), (0.021, 0.016), (0, 0.018)], 8)
            m.tube("metal_black", (p[0], y + top, p[1]), (q[0], y + top, q[1]), 0.011, 8)
            for s in np.linspace(0.05, n - 0.05, max(2, math.ceil(n / 1.9) + 1)):
                c, w = p + d * s, at(u + s, 0.0)
                m.beam("metal_black", (w[0], y + top - 0.012, w[1]), (c[0], y + top - 0.012, c[1]), 0.012, 0.014, "e")
                m.box("metal_black", *at(u + s, 0.004), y + top - 0.045, y + top + 0.02, 0.026, 0.008, yaw, "k")
            for s, low, box in hung:
                k = max(1, round(share / 0.42))
                for i in range(k):
                    self.B.prop(f"drape_{kind}", *(p + d * (s + share * ((i + 0.5) / k - 0.5))), yaw, y + low, R.key, share / k / 0.385, (top - low) / 1.96, 1.0)
                R.take(box)

    def blind(self, R, at, a, b, y0, y1, cloth, down):
        """Roller blind in the opening of a window, let down by so much of its height; a glass wall gets several side by side."""
        m, y, k = R.mesh, R.y, max(1, round((b - a) / 1.7))
        for i in range(k):
            p, q = at(a + (b - a) * i / k + 0.004, -0.045), at(a + (b - a) * (i + 1) / k - 0.004, -0.045)
            w, c = float(np.hypot(*(q - p))), (p + q) / 2
            yaw, low = math.atan2(p[1] - q[1], p[0] - q[0]), y1 - 0.004 - (y1 - y0 - 0.012) * down
            q = Mesh()
            bevel(q, "metal_white", 0, 0, y1 - 0.074, y1 + 0.001, w, 0.066, 0.012, "t", "x")
            q.box(cloth, 0, 0.012, low + 0.02, y1 - 0.07, w - 0.012, 0.004, 0, "tb")
            bevel(q, "metal_white", 0, 0.012, low, low + 0.026, w - 0.012, 0.018, 0.003, "", "x")
            lay(m, q, c, yaw, y)

    # -- rooms ----------------------------------------------------------------------------------------------------------------
    def living(self, R):
        k = self.fill(R)
        L = look(k)
        main = R.s is max(self.sp[k], key=lambda s: s.net.area) or R.area > 14
        if main:
            self.sit_and_look(R, k, L)
        self.drapes(R, L.curtain)
        if not main:
            return
        outer = [e for e in R.walls(0.8) if e.windows > 0.5]
        near = outer[0].at(outer[0].L / 2) if outer else None
        R.on_wall(R.rnd.choice(("planter_tall_a", "planter_tall_b", "plant_pot")), near=near, low=True)
        if R.area > 24:
            R.on_wall(R.rnd.choice(("shelf_books", "shelf_low")), [e for e in R.walls(1.0) if e.kind == "wall"], far=R.door_point())
        inner = [e for e in R.walls(1.0) if e.kind == "wall"]
        self.posters(R, 2 + (R.area > 26), inner)
        if R.rnd.random() < 0.35:
            self.cartons(R)

    def sit_and_look(self, R, k, L):
        """Rug below the low table, television opposite the sofa, a floor lamp, bar stools at the free side of the kitchen block."""
        G, lanes = self.nets[k], [s.net for s in self.sp[k] if s.opts["plan"][3:] in ("s", "n", "f")]
        for t in self.of(k, "table_low")[:1]:
            if t.owner is not R.s:
                continue
            for sx, sz in ((1.0, 1.0), (0.85, 0.9), (0.72, 0.75)):
                g = orect(*t.c, 2.3 * sx, 1.6 * sz, t.yaw)
                if G.covers(g) and not any(g.intersects(l) for l in lanes):
                    self.B.prop("rug_" + L.rug, *t.c, t.yaw, R.y + 0.002, R.key, sx, 1.0, sz)
                    break
        for s in self.of(k, "sofa")[:1]:
            f, best = fwd(s.yaw), None
            for q in self.sp[k]:
                for ring in self.fl.edges.get(id(q), ()):
                    for e in map(Edge, ring):
                        if e.kind != "wall" or e.L < 1.55 or e.n @ f > -0.8:
                            continue
                        for a, b in e.free(0.0, 1.95, 0.05):
                            if b - a < 1.5:
                                continue
                            t = float(np.clip((s.c - e.p) @ e.d, a + 0.76, b - 0.76))
                            p = e.at(t, 0.035)
                            v = p - s.c
                            dist = float(np.hypot(*v))
                            if 1.5 < dist < 5.5 and v @ f > 0.82 * dist and (best is None or dist < best[0]):
                                best = (dist, e, t, q)
            if best is not None and best[3] is R.s:
                _, e, t, _ = best
                w = f"console_tv_{L.wood}"
                if not R.stand(e, w, t):
                    R.stand(e, "screen_tv_off", t, doors=False)
            elif best is None and s.owner is R.s:                              # no wall across from the sofa: one at the side that is seen from it, or books instead
                E, C = [e for e in R.walls(1.0) if e.kind == "wall"], []
                for e in E:
                    for t in np.arange(0.85, e.L - 0.84, 0.2):
                        v = e.at(t, 0.2) - s.c
                        far = float(np.hypot(*v))
                        if 1.4 < far < 4.5 and v @ f > 0.5 * far and e.n @ v < -0.45 * far and e.n @ f < 0.4:
                            C.append((-(v @ f) / far + 0.1 * far, len(C), e, t))
                if not any(R.stand(e, f"console_tv_{L.wood}", t) for _, _, e, t in sorted(C, key=lambda c: c[:2])):
                    R.on_wall("shelf_low", E, near=s.c + right(s.yaw) * 1.6)
        for q in self.kitchens:                                                # stools where the worktop reaches out over nothing
            if q.key != k or q.kind != "peninsula" or q.owner is not R.s:
                continue
            a, b = q.spans[0]
            n = 2 if b - a > 1.6 else 1
            for i in range(n):
                p = q.c + right(q.a) * (a + (b - a) * (i + 0.5) / n) - fwd(q.a) * (q.d / 2 + 0.12)
                g = orect(*(p - fwd(q.a) * 0.55), 0.6, 1.1, q.a)
                if G.covers(g) and not any(x.key == k and x.rect.intersects(g) for x in self.pieces):
                    R.put("stool_bar", p, q.a + R.rnd.uniform(-0.25, 0.25), pad=-0.05)
            if R.rnd.random() < 0.6:
                p = q.c + right(q.a) * (b - 0.3 if not any(x[1] > b - 0.55 for x in q.fixed) else a + 0.3)
                self.B.prop("fruit_bowl_stand", *p, 0.6, R.y + 0.91, R.key, 0.8, 0.8, 0.8)

    def bedroom(self, R):
        k = self.fill(R)
        L = look(k)
        if R.area < 3:
            return
        self.drapes(R, L.curtain)
        beds = [p.rect for p in self.of(k, "bed")]
        rest = shapely.difference(shapely.buffer(R.net, -0.1), shapely.union_all([shapely.buffer(b, 0.05) for b in beds] + [p.rect for p in self.of(k, "desk", "dresser", "closet")]))
        g = max(polygons(rest), key=lambda p: p.area, default=None)
        if g is not None:
            c = np.array(shapely.maximum_inscribed_circle(g, tolerance=0.05).coords[0])
            a = self.of(k, "bed")[0].yaw if beds else yaw_of(R.n)
            for sx, sz, t in ((0.62, 0.66, math.pi / 2), (0.52, 0.56, math.pi / 2), (0.52, 0.56, 0.0)):
                if g.covers(orect(*c, 2.3 * sx, 1.6 * sz, a + t)):
                    self.B.prop("rug_" + "abc"["abc".index(L.rug) - (zlib.crc32(k.encode()) & 1)], *c, a + t, R.y + 0.002, R.key, sx, 1.0, sz)
                    break
        for p in self.of(k, "desk"):                                           # a shelf over every desk that stands free
            if p.owner is R.s and not any(shapely.intersection(b, p.rect).area > 0.1 for b in beds):
                e = min((e for e in R.walls(0.95) if e.n @ fwd(p.yaw) > 0.98), key=lambda e: abs((p.c - e.p) @ e.n), default=None)
                if e is not None:
                    R.stand(e, "shelf_wall_books", float((p.c - e.p) @ e.d))
        self.posters(R, R.rnd.randint(1, 3), [e for e in R.walls(0.7) if e.kind == "wall"])
        desk = self.of(k, "desk")
        self.basket(R, ("metal_black", "int_metal_teal", "int_metal_orange", "plastic_white")[zlib.crc32(k.encode()) >> 3 & 3], desk[0].c if desk else R.door_point())
        if R.rnd.random() < 0.4:
            R.on_wall("planter_tall_" + R.rnd.choice("ab"), low=True, far=R.door_point())
        if R.rnd.random() < 0.18:
            self.cartons(R)

    def cartons(self, R):
        """Boxes from the last move, in a corner where nobody walks or sits."""
        C, seats = [], [p.c for p in self.of(fam(R.s.opts["plan"]), "chair", "sofa", "armchair")]
        for e in R.walls(0.55):
            for s in (0.26, e.L - 0.26):
                p = e.at(s, 0.24)
                near = min([float(np.hypot(*(p - q[0]))) - 0.3 for q in R.doors] + [float(np.hypot(*(p - q))) for q in seats] + [9.0])
                if near > 0.9:
                    C.append((-near, len(C), e, s))
        name = "carton_stack_" + R.rnd.choice("ab")
        return any(R.stand(e, name, s) for _, _, e, s in sorted(C, key=lambda c: c[:2]))

    def bath(self, R):
        """Mat, towels on a rail, paper beside the toilet, a small bin."""
        k = self.fill(R)
        m, y, L = R.mesh, R.y, look(k)
        for at, _, a, b, y0, y1, *_ in self.openings(R):
            self.blind(R, at, a, b, y0, y1, "paper_white", 0.8)
        cloth = {"navy": "fabric_navy", "teal": "int_fabric_teal", "orange": "int_fabric_orange", "grey": "int_fabric_white"}[L.sofa]
        for t in self.of(k, "bathtub", "shower"):
            p = t.c + fwd(t.yaw) * (t.d / 2 + 0.33)
            g = orect(*p, 0.75, 0.48, t.yaw)
            if R.net.covers(g):
                bevel_ = Mesh()
                bevel(bevel_, cloth, 0, 0, 0, 0.018, 0.75, 0.48, 0.006, "b")
                lay(m, bevel_, p, t.yaw, y + 0.001)
        for t in self.of(k, "toilet"):
            r, f = right(t.yaw), fwd(t.yaw)
            best = None
            for e in R.walls(0.3):
                o = (t.c - e.p) @ e.n
                s = (t.c + f * 0.18 - e.p) @ e.d
                if abs(e.n @ r) > 0.95 and 0.2 < o < 0.75 and 0.1 < s < e.L - 0.1 and (best is None or o < best[0]):
                    best = (o, e, s)
            if best:
                _, e, s = best                                                 # roll on a rod that an arm holds
                p, ax = e.at(s, 0.066), np.array([e.d[0], 0.0, e.d[1]])
                o = np.array([p[0], y + 0.68, p[1]])
                turn(m, "paper_white", o - ax * 0.05, ax, [(0.02, 0.0), (0.05, 0.0), (0.05, 0.1), (0.02, 0.1)], 14)
                for s_ in (-1, 1):
                    turn(m, "cardboard", o + ax * s_ * 0.0495, ax * s_, [(0.021, 0.0), (0.0, 0.0002)], 10)
                m.tube("metal_black", tuple(o - ax * 0.064), tuple(o + ax * 0.074), 0.006, 6, True)
                w = e.at(s, 0.0) + e.d * 0.07
                m.beam("metal_black", (w[0], y + 0.68, w[1]), (*(o + ax * 0.07)[:2], (o + ax * 0.07)[2]), 0.012, 0.014)
                m.box("metal_black", *(w + e.n * 0.004), y + 0.655, y + 0.705, 0.04, 0.008, e.yaw, "k")
        for e, s in [(e, s) for e, a, b in R.spots(0.7, 0.9, 1.5, 0.08, low=False) if not e.door for s in ([(a + b) / 2] if b - a < 1.4 else [a + 0.45, b - 0.45, (a + b) / 2])]:      # towel rail
            o = obb(*e.at(s, 0.06), 0.3, 0.06, e.yaw, 0.85, 1.4)
            if not R.free(obb(*e.at(s, 0.08), 0.36, 0.08, e.yaw, 0.3, 1.5)) or any(t.rect.distance(Point(e.at(s + u, 0.08))) < 0.35 for t in self.of(k, "bathtub", "shower") for u in (-0.3, 0.0, 0.3)):
                continue                                                       # not over a toilet or a tub, nor half behind a mirror
            p, q = e.at(s - 0.29, 0.065), e.at(s + 0.29, 0.065)
            m.tube("metal_black", (p[0], y + 1.36, p[1]), (q[0], y + 1.36, q[1]), 0.009, 7, True)
            for t in (s - 0.27, s + 0.27):
                u, v = e.at(t, 0.0), e.at(t, 0.065)
                m.beam("metal_black", (u[0], y + 1.36, u[1]), (v[0], y + 1.36, v[1]), 0.014, 0.014, "e")
                m.box("metal_black", *e.at(t, 0.004), y + 1.335, y + 1.385, 0.032, 0.008, e.yaw, "k")
            for t, w, h, c in ((s - 0.11, 0.24, 0.5, cloth), (s + 0.15, 0.18, 0.34, "int_fabric_white")):
                towel = Mesh()                                                 # over the rail, longer in front
                for z, low in ((-0.0145, h), (0.0145, h * 0.8)):
                    bevel(towel, c, 0, z, 1.366 - low, 1.366, w, 0.011, 0.004, "t")
                bevel(towel, c, 0, 0, 1.364, 1.38, w, 0.04, 0.006, "b")
                lay(m, towel, e.at(t, 0.065), e.yaw, y)
            R.take(o)
            break
        seat = self.of(k, "toilet")
        self.basket(R, "metal_brushed", seat[0].c if seat else R.door_point(), 0.1, 0.26)

    def basket(self, R, mat, near, r=0.125, h=0.29):
        """Small round waste basket at the wall nearest to a point."""
        best = None
        for e, a, b in R.spots(2 * r + 0.06, 0, h, 0.02, low=True):
            for s in (a + r + 0.03, b - r - 0.03, float(np.clip((near - e.p) @ e.d, a + r + 0.03, b - r - 0.03))):
                p = e.at(s, r + 0.03)
                d = float(np.hypot(*(p - near)))
                if (best is None or d < best[0]) and R.free(obb(*p, r, r, e.yaw, 0, h)) and R.free(obb(*e.at(s, 2 * r + 0.23), r * 0.8, 0.2, e.yaw, 0, 1.0), False):
                    best = d, p
        if best is None:
            return
        p = best[1]
        lathe(R.mesh, mat, *p, R.y, ((0, 0.004), (r * 0.78, 0.004), (r, h), (r * 0.93, h), (r * 0.72, 0.014), (0, 0.014)), 11)
        R.take(obb(*p, r, r, 0, 0, h))

    def laundry(self, R):
        self.fill(R)
        if R.s.opts.get("under"):
            return
        m, y = R.mesh, R.y
        for i in self.I:
            if i.t == "laundry_table" and i.key == "laundry":                    # board to fold on, beside the washers
                w, d = i.size
                m.box("int_wood_birch", *i.p, y + 0.93, y + 0.97, w, d, i.a, "")
                for s in (-1, 1):
                    p = i.p + right(i.a) * s * (w / 2 - 0.05)
                    m.box("metal_white", *p, y, y + 0.93, 0.04, d - 0.06, i.a, "tb")
                R.take(obb(*i.p, w / 2, d / 2, i.a, 0, 1.2))
                self.B.col.box(*i.p, y, y + 0.97, w, d, i.a, TAG["wood"])
                for s, (c, h) in zip((-0.22, 0.0, 0.2), (("int_wall_orange", 0.24), ("int_wall_sky", 0.28), ("plastic_white", 0.2))):
                    p = i.p + right(i.a) * s
                    m.box(c, *p, y + 0.97, y + 0.97 + h, 0.12, 0.09, i.a + 0.15, "b")
                    m.cylinder("plastic_white", *p, y + 0.97 + h, y + 1.0 + h, 0.022, 8)
        R.on_wall("notice_board", [e for e in R.walls(1.9) if e.kind == "wall"])
        R.on_wall("chair_shell_white", n=2, low=True)
        R.on_wall("trash_bin", near=R.door_point(), low=True)
        self.posters(R, 1)
        R.containers(1, 1)

    def study(self, R):
        self.fill(R)
        R.on_wall("whiteboard_wall_notes", [e for e in R.walls(2.5) if e.kind == "wall"], jitter=False)
        R.on_wall("shelf_books", [e for e in R.walls(1.0) if e.kind == "wall"], n=2)
        R.on_wall("planter_tall_a", low=True)
        R.on_wall("trash_bin", near=R.door_point(), low=True)
        self.posters(R, 1, [e for e in R.walls(0.9) if e.kind == "wall"])

    def niche(self, R):
        """Beside the show case. Floor 3: the vending machine of the plan at the back, seen through the opening; floor 5: a plant and a picture."""
        self.fill(R)
        way = next((o.n for o in R.E if o.kind == "open"), None)
        back = min((e for e in R.walls(0.97) if e.kind == "wall"), key=lambda e: e.n @ way, default=None) if way is not None else None
        if back is None or back.n @ way > -0.5:
            return
        ask = R.free
        R.free = lambda b, doors=True, inside=True: ask(b, False, inside)      # nobody walks through here: what stands at the back is in no one's way
        if any(i.key == "niche" for i in self.I):
            if any(R.container(3, back, t) for t in sorted(np.arange(0.5, back.L - 0.45, 0.05), key=lambda t: abs(t - back.L / 2))):
                self.B.fixed.add(("loot", *self.B.loot[-1][:3]))
        else:
            any(R.stand(back, "planter_tall_a", t) for t in (0.25, back.L - 0.25))
            self.posters(R, 1, [back])
        R.free = ask

    def storage(self, R):
        self.fill(R)
        name = R.s.name
        if "Electric" in name or "Mechanical" in name:
            self.panels(R, 1 + (R.area > 4) + (R.area > 8))
            R.containers(2, 1)
        elif "Recycling" in name:
            self.recycling(R)
        else:
            self.janitor(R)

    def back(self, R, least=0.9):
        """The wall at the far end of a small store room, seen from its door, and how far the opening of the door is from it."""
        far = lambda e: min((abs(float((d[0] - e.p) @ e.n)) - d[2] / 2 for d in R.doors), default=0.0)
        e = max((e for e in R.walls(least) if not e.holes and all(abs(e.n @ d[1]) < 0.3 for d in R.doors)), key=far, default=None)
        return e, far(e) if e is not None else 0.0

    def facing(self, R):
        """The wall opposite the door of a small store room."""
        return max((e for e in R.walls(0.7) if not e.holes and R.doors and e.n @ R.doors[0][1] < -0.9), key=lambda e: e.L, default=None)

    def fixed(self, R, name, p, yaw, sx=1.0):
        self.B.prop(name, *p, yaw, R.y, R.key, sx, 1.0, 1.0)
        self.B.fixed.add(self.B.inst[-1][:4])
        R.take(R.box(name, p, yaw))

    def recycling(self, R):
        """Bins side by side at the far end with a sign over each, flattened and full boxes beside them."""
        e, free = self.back(R)
        if e is None:
            return
        n = min(3, int((e.L - 0.02) / 0.444))
        for i, (name, text, mat) in enumerate((("recycling_bin", "PAPER", "int_wall_petrol"), ("recycling_bin", "BOTTLES + CANS", "int_wall_teal"), ("trash_bin", "TRASH", "int_wall_charcoal"))[:n]):
            s = e.L / 2 + (i - (n - 1) / 2) * 0.444
            self.fixed(R, name, e.at(s, 0.236), e.yaw)
            R.mesh.box(mat, *e.at(s, 0.006), R.y + 1.22, R.y + 1.4, 0.41, 0.012, e.yaw, "k")
            h = min(0.06, 0.06 * 0.35 / self.B.wide(text, 0.06))
            self.B.sign(R.mesh, text, e.at(s, 0.0145), np.array((e.n[1], -e.n[0])), R.y + 1.31, h, "int_text_white")
        o = self.facing(R)
        if o is not None and free > 0.98:
            s = float((e.at(0.0, 0.73) - o.p) @ o.d)
            if 0.24 < s < o.L - 0.24:
                self.fixed(R, "carton_stack_a", o.at(s, 0.236), o.yaw)

    def panels(self, R, n):
        """Grey distribution boards with conduits up to the ceiling."""
        m, y = R.mesh, R.y
        cand = sorted(((-(b - a), k, e, a, b) for k, (e, a, b) in enumerate(R.spots(0.7, 0.0, 2.0, 0.08))), key=lambda c: c[:2])
        flat = min(R.W, R.D) < 1.6                                             # all of a narrow room lies before its doors: a flat board is not in their way there
        for _, _, e, a, b, doors in [(*c, True) for c in cand] + [(*c, False) for c in cand if flat]:
            if n < 1:
                break
            s = (a + b) / 2
            o = obb(*e.at(s, 0.12), 0.31, 0.12, e.yaw, 0.6, 1.95)
            if not R.free(o, doors):
                continue
            c = e.at(s, 0.11)
            m.box("metal_grey", *c, y + 0.75, y + 1.9, 0.6, 0.2, e.yaw, "k")
            m.box("metal_white", *e.at(s, 0.215), y + 0.79, y + 1.86, 0.54, 0.012, e.yaw, "k")
            m.box("metal_black", *e.at(s + 0.22, 0.228), y + 1.28, y + 1.4, 0.03, 0.018, e.yaw, "k")
            m.box("int_wall_mustard", *e.at(s - 0.08, 0.2225), y + 1.62, y + 1.76, 0.16, 0.003, e.yaw, "k")
            for t in (-0.18, 0.0, 0.18):
                p = e.at(s + t, 0.07)
                m.tube("metal_galvanized", (p[0], y + 1.9, p[1]), (p[0], R.s.top, p[1]), 0.02, 7)
            self.B.col.box(*c, y + 0.75, y + 1.9, 0.6, 0.2, e.yaw, TAG["metal"])
            R.take(o)
            n -= 1

    def janitor(self, R):
        """Shelf with supplies, mops and brooms on a rail, a yellow bucket or the basin of the plan."""
        m, y = R.mesh, R.y
        basin = [i for i in self.I if getattr(i, "basin", False) and i.key == fam(R.s.opts.get("plan", ""))]
        for i in basin:
            self.mop_basin(R, i)
        (e, free), o = self.back(R, 0.84), self.facing(R)
        small = min(R.W, R.D) < 1.6
        if small and e is not None:
            self.fixed(R, "shelf_lab", e.at(e.L / 2, 0.2425), e.yaw, min(1.0, (e.L - 0.03) / 0.995))
        elif not small:
            R.on_wall("shelf_lab", jitter=False) or R.on_wall("locker_closed", jitter=False)
        if o is not None:
            self.mops(R, o, float(np.clip((R.doors[0][0] - o.p) @ o.d, 0.42, max(o.L - 0.42, 0.42))))
        spots = []
        if small and e is not None and o is not None and not basin:
            u = min(R.walls(0.84), key=lambda w: w.n @ e.n)                      # beside the shelf, else in the corner at the other end
            spots = [(o, float((e.at(0.0, 0.74) - o.p) @ o.d), 0.17, math.pi / 2) if free > 0.97 else
                     (o, float((u.at(0.0, 0.27) - o.p) @ o.d), 0.17, math.copysign(math.pi / 2, fwd(o.yaw + math.pi / 2) @ u.n))]
        for e, s, off, turned in spots or [(e, (a + b) / 2, 0.3, 0.0) for e, a, b in R.spots(0.5, 0, 1.6, 0.06) if not small]:
            p, yaw = e.at(s, off), e.yaw + turned
            if spots or R.free(obb(*p, 0.2, 0.25, yaw, 0, 1.6)):
                q = Mesh()
                bevel(q, "int_wall_mustard", 0, 0, 0.07, 0.42, 0.3, 0.42, 0.02, "")
                q.box("int_water_pool", 0, 0, 0.421, 0.424, 0.25, 0.36, 0, "bfklr")
                for x in (-0.12, 0.12):
                    for z in (-0.17, 0.17):
                        q.cylinder("rubber_black", x, z, 0, 0.07, 0.025, 7)
                q.beam("wood_oak", (0.0, 0.3, 0.05), (0.06, 1.55, 0.24), 0.026, 0.026)
                q.box("int_fabric_white", 0, 0.05, 0.3, 0.43, 0.2, 0.1, 0.3, "")
                lay(m, q, p, yaw, y)
                self.B.col.box(*p, y, y + 0.45, 0.3, 0.42, yaw, TAG["plastic"] if "plastic" in TAG else 0)
                R.take(obb(*p, 0.17, 0.24, yaw, 0, 1.6))
                break
        R.containers(2, 1)

    def mop_basin(self, R, i):
        """Low basin on the floor, a steel edge along its front, a tap with a hose on the wall behind it."""
        q, (w, d), h, tub = Mesh(), i.size, 0.26, "terrazzo_light"
        a, b, z = w - 0.11, d - 0.11, d / 2
        plate(q, tub, 0, 0, 0, h, w, d, [rrect(a, b, 0.05, 3)[::-1]], 0.01)
        hollow(q, tub, a, b, 0.05, ((h, 0), (h - 0.012, 0.006), (0.09, 0.02), (0.062, 0.045), (0.054, 0.12)), 3)
        q.disc("metal_brushed", 0, 0.0565, 0.05, 0.042, 12, True)
        bevel(q, "metal_brushed", 0, 0.0265 - z, h - 0.035, h + 0.003, w - 0.006, 0.057, 0.003, "b")
        for s in (-1, 1):
            pipe(q, "chrome", [(s * 0.1, 0.95, z), (s * 0.1, 0.95, z - 0.06)], 0.013, 7)
            turn(q, "chrome", (s * 0.1, 0.965, z - 0.06), (0, 1, 0), [(0.02, 0), (0.017, 0.03), (0.026, 0.035), (0.023, 0.052), (0, 0.055)], 7)
            q.box(("prop_paint_blue", "plastic_red")[(s + 1) // 2], s * 0.1, z - 0.06, 1.019, 1.0225, 0.013, 0.013, 0.8, "b")
        bevel(q, "chrome", 0, z - 0.06, 0.932, 0.968, 0.25, 0.036, 0.006)
        pipe(q, "chrome", [(0, 0.95, z - 0.06), (0, 0.95, z - 0.19), (0, 0.89, z - 0.19)], 0.012, 7, 0.035, 2, "b")
        pipe(q, "rubber_black", [(0, 0.9, z - 0.19), (0.0, 0.5, z - 0.19), (0.05, 0.3, z - 0.21), (0.11, 0.1, z - 0.3)], 0.0095, 7, 0.09, 3, "b")
        lay(R.mesh, q, i.p, i.a, R.y)
        self.B.col.box(*i.p, R.y, R.y + h, w, d, i.a, TAG["tile"])
        R.take(obb(*i.p, w / 2, d / 2, i.a, 0, 1.1))

    def mops(self, R, e, s):
        """A mop, a broom and a squeegee hang flat on a rail."""
        q = Mesh()
        q.box("metal_brushed", 0, -0.008, 1.5, 1.545, 0.72, 0.016, 0, "k")
        for x, wood in ((-0.24, "wood_oak"), (0.02, "metal_white"), (0.26, "wood_oak")):
            q.box("plastic_black", x, -0.035, 1.505, 1.54, 0.05, 0.05, 0, "k")
            q.beam(wood, (x, 0.3, -0.042), (x, 1.62, -0.042), 0.024, 0.024)
        for k in range(5):                                                     # strands of the mop
            q.beam("int_fabric_white", (-0.24 + (k - 2) * 0.012, 0.36, -0.045), (-0.24 + (k - 2) * 0.034, 0.1 + 0.012 * (k % 2), -0.05), 0.034, 0.03)
        q.box("plastic_black", 0.02, -0.045, 0.27, 0.31, 0.26, 0.05, 0, "")
        q.box("int_fabric_teal", 0.02, -0.045, 0.17, 0.27, 0.28, 0.06, 0, "")
        q.box("metal_brushed", 0.26, -0.042, 0.28, 0.315, 0.3, 0.02, 0, "")
        q.box("rubber_black", 0.26, -0.042, 0.255, 0.28, 0.3, 0.008, 0, "")
        lay(R.mesh, q, e.at(s, 0.0), e.yaw, R.y)
        R.take(obb(*e.at(s, 0.05), 0.4, 0.05, e.yaw, 0.0, 1.7))

    # -- light --------------------------------------------------------------------------------------------------------------
    def posters(self, R, n, walls=None):
        """Dealt like cards, so that nobody meets the same one twice in a row."""
        for _ in range(n):
            if len(self.deck) < 8:
                more = [i for i in range(2, 33) if i not in self.deck and i not in self.hung[-12:]]
                R.rnd.shuffle(more)
                self.deck += more
            k = self.deck.pop(0)
            if R.on_wall(f"poster_{k:02d}", walls or R.walls(1.0)):
                self.hung.append(k)
                _, x, _, z, yaw = self.B.inst[-1][:5]                          # some wall stays free round it
                R.take(obb(x, z, props.size(f"poster_{k:02d}")[0] / 2 + 0.09, 0.05, yaw, 1.0, 1.9))
            else:
                self.deck.insert(0, k)

    def seen(self, R, p, reach):
        """The part of a room that light from p reaches."""
        a = np.linspace(0, 2 * math.pi, 145)[:-1]
        E, q = shapely.boundary(R.net), []
        for d in np.stack([np.cos(a), np.sin(a)], 1):
            g = shapely.intersection(E, LineString([p, p + d * reach]))
            q.append(p + d * min([reach] + [float(np.hypot(*(c - p))) for c in shapely.get_coordinates(g)]))
        return shapely.buffer(Polygon(q), 0)

    def spread(self, R, pts, kind, reach, k=None, color=None, off=Polygon()):
        """Lamps at pts, then more of `kind` until no part of the room is farther than `reach` from one or lies in the shade of a wall. off: where none hangs."""
        inner = shapely.difference(shapely.buffer(R.net, -0.3), off)
        lit = shapely.union_all([self.seen(R, np.asarray(p, float), reach) for p in pts]) if len(pts) else Polygon()
        for _ in range(12):
            g = [p for p in polygons(shapely.difference(inner, lit)) if p.area > 0.8]
            if not g:
                break
            g = max(g, key=lambda p: p.area)
            c = np.array(shapely.maximum_inscribed_circle(g, tolerance=0.1).coords[0])
            R.fixture(c, kind, yaw_of(R.d), k, color)
            lit = shapely.union_all([lit, self.seen(R, c, reach)])
        return lit

    def living_lamps(self, R):
        """Over the table a pendant, over the kitchen a panel, elsewhere globes. The high part of a flat gets lamps on long cords."""
        k = fam(R.s.opts["plan"])
        inner = shapely.buffer(R.net, -0.25)
        if R.s.shaft:                                                           # when the storey above is finished: its windows may have raised the ceiling there
            return self.B.later.append(lambda: self.high(R, k))
        pts = []
        for t in self.of(k, "table_dining"):
            if R.net.contains(Point(t.c)):
                R.fixture(t.c, "pendant", 0.0, 2.6, WARM)
                pts.append(t.c)
        for q in self.kitchens:
            if q.key == k and q.kind == "run":
                p = q.c + fwd(q.a) * (q.d / 2 + 0.55)
                if inner.contains(Point(p)):
                    R.fixture(p, "panel", q.a + math.pi / 2, 3.4, WHITE)
                    pts.append(p)
        self.spread(R, pts, "globe", 2.3, 2.6, WARM)

    def high(self, R, k):
        key, fl = R.s.opts["plan"][3:], self.B.floors[self.lv + 1]
        up = lambda p: next((s.top for s in fl.spaces if s.parts and not s.solid and shapely.union_all(s.parts).contains(Point(p))), fl.y + 2.6)
        if key in ("s", "n"):                                                   # the stair: a globe below the ceiling upstairs
            if R.area > 1.6 and key == "s":
                c = np.array(shapely.maximum_inscribed_circle(R.net, tolerance=0.1).coords[0])
                self.B.prop("light_globe", *c, 0.0, up(c), R.key)
                self.B.light(c[0], up(c) - 0.45, c[1], R.key, 2.8, 7.5, WARM, (0.25, 0.25), kind=0)
            return
        if R.area < 3:
            return
        d, n = (R.d, R.n) if R.W > R.D else (R.n, R.d)
        L, num = max(R.W, R.D), 2 if R.area < 11 else 3
        c = np.array(R.net.centroid.coords[0])
        for i in range(num):
            p = c + d * L * ((i + 0.5) / num - 0.5) * 0.8 + n * 0.22 * (-1) ** i
            if shapely.buffer(R.net, -0.35).contains(Point(p)):
                K.hang(self.B, R.key, p[0], p[1], up(p), R.y + 2.55 + 0.34 * ((i * 2) % 3), 0.2, 0.26, 4.2, 8.0, ("int_metal_orange", "metal_black", "int_metal_teal", "metal_white")[int(k[1:3]) // 2 % 4], WARM)

    def bedroom_lamps(self, R):
        """A bright globe over the free floor: the desks stand in the shade of the beds."""
        beds = shapely.union_all([shapely.buffer(p.rect, 0.15) for p in self.of(fam(R.s.opts["plan"]), "bed")])
        rest = shapely.difference(shapely.buffer(R.net, -0.3), beds)
        g = max(polygons(rest), key=lambda p: p.area, default=None)
        c = np.array(shapely.maximum_inscribed_circle(g, tolerance=0.05).coords[0]) if g is not None else np.array(R.net.representative_point().coords[0])
        R.fixture(c, "globe", yaw_of(R.d), 3.5, WARM)
        lit, inner = self.spread(R, [c], "globe", 3.0, 2.8, WARM, beds), rest
        dark = [p.c + fwd(p.yaw) * (p.d / 2 + 0.45) for p in self.of(fam(R.s.opts["plan"]), "closet") if p.owner is R.s and not lit.contains(Point(p.c + fwd(p.yaw) * (p.d / 2 + 0.12)))]
        while dark:                                                            # wardrobes in the entry, round the corner from the lamp
            near = [q for q in dark if np.hypot(*(q - dark[0])) < 1.7]
            c = np.array(shapely.shortest_line(inner, Point(np.mean(near, axis=0))).coords[0])
            R.fixture(c, "globe", yaw_of(R.d), 2.2, WARM)
            dark = [q for q in dark if not any(q is n for n in near)]

    def bath_lamps(self, R):
        k = fam(R.s.opts["plan"])
        rest = shapely.difference(shapely.buffer(R.net, -0.2), shapely.union_all([p.rect for p in self.of(k, "bathtub", "shower")]))
        g = max(polygons(rest), key=lambda p: p.area, default=None)
        if g is None:
            return R.grid("panel", 2.4, 2.4, 3.4)
        R.fixture(np.array(shapely.maximum_inscribed_circle(g, tolerance=0.05).coords[0]), "panel", yaw_of(R.d), 3.4, WHITE)


def cut(spans, holes):
    """Intervals without the holes."""
    for a, b in holes:
        spans = [q for u, v in spans for q in ((u, min(v, a)), (max(u, b), v)) if q[1] - q[0] > 1e-3]
    return spans
