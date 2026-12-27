"""Short hand for drawing storeys by hand. Coordinates are the building's plan axes in metres (see interior_builder), or those of a
published plan when `to` converts them.

Start with `open_floor`, stamp rooms on it, put furniture into the open parts with `set`. The sides of a rectangle are named after the
plan axes: n low z, s high z, w low x, e high x. door="s.2 w" puts one door at 20 % of the south side and one in the middle of the west side.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from interior_geom import fwd, multi, orect, polygons, rect, right
from interior_kit import disc


class Draw:
    def __init__(self, B, lv, to=None):
        self.B, self.lv, self.fl = B, lv, B.floors[lv]
        self.fl.drawn = True
        self.to = to or (lambda x, z: (x, z))
        self.glass = [(LineString([a, b]), k) for a, b, _, _, k in self.fl.windows if k == "window"]
        self.panes = shapely.union_all([g for g, _ in self.glass]) if self.glass else None
        P = np.array([p for a, b, _, _, k in self.fl.windows for p in (a, b)]) if self.fl.windows else np.zeros((0, 2))
        idx = np.arange(len(P)) // 2
        d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) if len(P) else np.zeros((0, 0))
        i, j = np.nonzero((d > 0.03) & (d < 0.17) & (idx[:, None] < idx[None])) if len(P) else ([], [])
        self.mullions = (P[i] + P[j]) / 2 if len(P) else P

    # -- shapes -------------------------------------------------------------------------------------------------------
    def pt(self, p):
        return np.array(self.to(*p), float)

    def bad(self, p):
        """Does a partition that meets the facade at p cut a window?"""
        if self.panes is None or shapely.distance(self.panes, Point(p)) > 0.085:
            return False
        return not len(self.mullions) or np.hypot(*(self.mullions - p).T).min() > 0.02

    def _shift(self, a, b, ax):
        """Moves the line a-b across (axis ax) so that it meets the facade beside the windows."""
        d = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        ln = lambda s: LineString([a - d * 0.3 + ax * s, b + d * 0.3 + ax * s])
        for k in range(0, 34):
            for s in ((k * 0.05, -k * 0.05) if k else (0.0,)):
                x = shapely.intersection(ln(s), self.fl.outline.boundary)
                if not any(self.bad(p) for p in shapely.get_coordinates(x)):
                    return s
        return 0.0

    def shape(self, s, snap=True):
        if hasattr(s, "geom_type"):
            return s
        if len(s) == 4 and not hasattr(s[0], "__len__"):
            (x0, z0), (x1, z1) = self.to(s[0], s[1]), self.to(s[2], s[3])
            x0, x1, z0, z1 = min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1)
            if snap:
                X, Z = np.array([1.0, 0.0]), np.array([0.0, 1.0])
                x0 += self._shift(np.array([x0, z0]), np.array([x0, z1]), X)
                x1 += self._shift(np.array([x1, z0]), np.array([x1, z1]), X)
                z0 += self._shift(np.array([x0, z0]), np.array([x1, z0]), Z)
                z1 += self._shift(np.array([x0, z1]), np.array([x1, z1]), Z)
            return rect(x0, z0, x1, z1)
        return Polygon([self.to(*p) for p in s])

    # -- spaces -------------------------------------------------------------------------------------------------------
    def open_floor(self, type="commons", name="Commons", **kw):
        """The whole storey as one open space."""
        kw.setdefault("group", "circ")
        for p in polygons(self.fl.outline):
            s = self.fl.add(p, type, name, **kw)
        return s

    def room(self, shape, type, name="", num="", door=None, w=1.0, glass=False, leaf=None, **kw):
        g = self.shape(shape)
        if glass:
            kw["style"] = "glass"
        kw.setdefault("opts", {}).setdefault("axis", ((1, 0), (0, 1)))
        s = self.fl.add(g, type, name, num, **kw)
        if s is None:
            self.fl.problems.append(f"{type} {name} {num} lies outside")
            return None
        for d in ([door] if isinstance(door, (str, tuple)) else door or []):
            for q in (self._side(g, x) for x in d.split()) if isinstance(d, str) else (self.pt(d),):
                self.fl.door(s, None, q, w=w, leaf=leaf)
        return s

    @staticmethod
    def _side(g, d):
        x0, z0, x1, z1 = g.bounds
        f = float("0" + d[1:]) if len(d) > 1 else 0.5
        return np.array(dict(n=(x0 + (x1 - x0) * f, z0), s=(x0 + (x1 - x0) * f, z1), w=(x0, z0 + (z1 - z0) * f), e=(x1, z0 + (z1 - z0) * f))[d[0]])

    def area(self, shape, type="commons", name="", **kw):
        """Part of the open circulation with a name, a finish or a ceiling of its own."""
        kw.setdefault("group", "circ")
        return self.room(shape, type, name, **kw)

    def void(self, shape, gates=(), shaft=True, **kw):
        """Opening in the floor. gates: lines where a stair arrives and no railing is wanted. shaft: open to the storey above as well."""
        opts = dict(kw.pop("opts", {}), gates=[g if hasattr(g, "geom_type") else LineString([self.pt(p) for p in g]) for g in gates])
        if not shaft:
            kw.setdefault("ceil", self.B.palette["ceil_lobby"])
        kw.setdefault("group", "circ")
        return self.room(shape, "void", void=True, shaft=shaft, opts=opts, **kw)

    def shaft(self, shape, name="Shaft"):
        """Closed block: ducts, structure."""
        return self.room(shape, "solid", name, solid=True)

    def rooms(self, x0, x1, z0, z1, n, type, name="", nums=None, door="n", along="x", **kw):
        """Row of n equal rooms between x0 and x1 (or, along z, between z0 and z1)."""
        out = []
        cut = np.linspace(x0, x1, n + 1) if along == "x" else np.linspace(z0, z1, n + 1)
        for i in range(n):
            r = (cut[i], z0, cut[i + 1], z1) if along == "x" else (x0, cut[i], x1, cut[i + 1])
            d = door
            if isinstance(door, str) and len(door) == 1:
                d = door + (".22" if i % 2 else ".78")
            out.append(self.room(r, type, name, nums[i] if nums else "", door=d, **{**kw, "opts": dict(kw.get("opts", {}))}))
        return out

    # -- details ------------------------------------------------------------------------------------------------------
    def set(self, shape, fn, axis=None, **kw):
        """Furniture for a part of an open space."""
        self.fl.sets.append((self.shape(shape, False), fn, axis, kw))

    def inlay(self, shape, mat):
        self.fl.inlays.append((self.shape(shape, False), mat))

    def columns(self, pts, size=0.5, mat="drywall_white", round_=False, yaw=0.0):
        for p in pts:
            x, z = self.pt(p)
            self.fl.columns.append((disc(x, z, size / 2, 18) if round_ else orect(x, z, size, size, yaw), mat))

    def wall(self, *pts, h=None, t=0.12, mat=None):
        """Free-standing wall along the points; h above the floor, None = up to the ceiling."""
        P = [self.pt(p) for p in pts]
        for a, b in zip(P, P[1:]):
            self.fl.extra.append((a, b, t, h, mat))

    def door(self, a, near, b=None, **kw):
        self.fl.door(a, b, self.pt(near), **kw)

    def way(self, a, b, near, w=2.0, h=2.4):
        """Cased opening without a door."""
        self.fl.door(a, b, self.pt(near), w=w, h=h, style="open")

    def entries(self, depth=2.6, grow=0.8, type="lobby", name="Entrance", mat="rubber_black", **kw):
        """Keeps the floor behind every outside door open and lays a mat."""
        fl, groups = self.fl, {}
        for e in self.B.entries:
            if e["level"] == fl.level:
                groups.setdefault((e["group"], round(e["yaw"], 1)), []).append(e)
        out = []
        for (g, _), es in groups.items():
            d, r = fwd(es[0]["yaw"]), right(es[0]["yaw"])
            P = np.array([e["p"] for e in es])
            s = (P - P[0]) @ r
            hw = max(e["width"] for e in es) / 2
            c, w = P[0] + r * (s.min() + s.max()) / 2, (s.max() - s.min()) / 2 + hw
            q = lambda a, b, k: Polygon([c - r * k + d * a, c + r * k + d * a, c + r * k + d * b, c - r * k + d * b])
            if depth:
                out.append(self.area(q(-0.1, depth, w + grow), type, name, opts=dict(entry=True), **kw))
            if mat:
                self.fl.inlays.append((q(0.1, 1.7, w - 0.05), mat))
        return out
