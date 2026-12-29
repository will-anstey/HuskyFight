"""Exterior shells: turns a BuildingPlan into walls, windows, roofs, entrances and their collision.

    import plan, shell
    part = shell.build(plan.plan_all()["ell_hall"])

The result (class Part) holds sections with levels of detail, collision, lights and exterior doors; build.py merges it with
the interior and writes the chunk. Generic facades come from `styles`; buildings with a module in heroes/ are shaped there
with the same Builder methods.

Groups of an exterior section: "full" detail, "glass" (clear panes, swapped for opaque ones farther away), "back" (dark
panels behind doors, only with opaque glass), "mid" and "far". The inside of the outer walls between the glass and the plane
of the interior face lives in sections with role interior, one per storey.
"""
from __future__ import annotations

import functools
import importlib
import json
import math
import os
import random
import sys
import zlib

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garages  # noqa: E402
import plan as P  # noqa: E402
import styles  # noqa: E402
from meshkit import BACK, DOWN, FRONT, LEFT, RIGHT, TAGS, UP, Collision, Faces, Frames, Mesh, wall_grid  # noqa: E402

CLEAR, NEAR, MID, FAR = 55.0, 115.0, 400.0, 1e9          # ends of the levels of detail
DEEP = 150.0                                             # so far one looks into the open decks of a garage
BELOW = 1.0                                              # walls reach this far under the ground
PANE_W, PANE_H = 2.6, 3.2                                # one piece of glass that breaks as a whole
WALL, GLASS, DOOR, LINK, SPAN, MULL, PANEL, SKIN = range(8)         # SKIN: only in the distant versions, a material by its name


def tag_of(mat):
    for k, t in (("brick", "brick"), ("glass", "glass"), ("concrete", "concrete"), ("stone", "concrete"), ("granite", "concrete"), ("stucco", "concrete"), ("slate", "concrete"),
                 ("terracotta", "concrete"), ("roof", "concrete"), ("mural", "brick"), ("metal", "metal"), ("bld_", "metal"), ("window_frame", "metal"), ("wood", "wood"), ("asphalt", "asphalt")):
        if k in mat:
            return t
    return "concrete"


LIP = 0.12                                                  # how far the wall of an upper storey hangs below its underside


class Section:
    def __init__(self, name, role="exterior", floor=None, draw=None, lods=None):
        self.name, self.role, self.floor, self.draw, self.lods = name, role, floor, draw, lods
        self.groups = {}

    def group(self, g):
        return self.groups.setdefault(g, Mesh())


class Meshes:
    """Lets Faces write to (section key, group)."""

    def __init__(self, owner):
        self.o = owner

    def __getitem__(self, k):
        return self.o.section(k[0]).group(k[1])


class Part:
    """What a building contributes to its chunk."""

    def __init__(self):
        self.sections, self.instances, self.lights, self.doors, self.rooms, self.floors, self.loot = [], [], [], [], [], [], []
        self.col = Collision()
        self.pois, self.cameras, self.name = [], [], None

    def triangles(self, group):
        return sum(s.groups[group].triangles() for s in self.sections if group in s.groups)


# ---------------------------------------------------------------- small helpers

def clean_breaks(v, lo, hi):
    v = np.unique(np.round(np.clip(np.asarray(v, float), lo, hi), 3))
    v = v[(v > lo + 0.004) & (v < hi - 0.004)]
    return np.concatenate([[lo], v, [hi]])


def runs_of(items, gap=0.2):
    """Merges sorted intervals [x0, x1, ...] whose gap is small. Returns lists of member indices."""
    out = []
    for i, a in enumerate(items):
        if out and a[0] - end < gap:
            out[-1].append(i)
            end = max(end, a[1])
        else:
            out.append([i])
            end = a[1]
    return out


def cover(solid):
    """Rectangles (c0, c1, r0, r1) that cover the true cells of a grid; they may overlap."""
    ny, nx = solid.shape
    out, left = [], solid.copy()

    def spans(m):
        d = np.flatnonzero(np.diff(np.concatenate(([0], m.astype(np.int8), [0]))))
        return list(zip(d[0::2], d[1::2]))
    for c0, c1 in spans(solid.all(0)):
        out.append((c0, c1, 0, ny))
        left[:, c0:c1] = False
    for r0, r1 in spans(solid.all(1)):
        if left[r0:r1].any():
            out.append((0, nx, r0, r1))
            left[r0:r1] = False
    while left.any():
        r, c = np.argwhere(left)[0]
        c1 = c
        while c1 < nx and solid[r, c1]:
            c1 += 1
        c0 = c
        while c0 > 0 and solid[r, c0 - 1]:
            c0 -= 1
        r1 = r + 1
        while r1 < ny and solid[r1, c0:c1].all() and left[r1, c0:c1].any():
            r1 += 1
        out.append((c0, c1, r, r1))
        left[r:r1, c0:c1] = False
    return out


@functools.lru_cache(1)
def glyphs():
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "glyphs.json")))
    return {k: dict(w=g["w"], v=np.array(g["v"], float).reshape(-1, 2), t=np.array(g["t"], int).reshape(-1, 3), o=np.array(g["o"], int).reshape(-1, 2)) for k, g in d.items()}


# ---------------------------------------------------------------- the builder

class Builder:
    def __init__(self, plan):
        self.p = p = plan
        self.st = styles.style_of(plan)
        self._styled, self._grouped = {}, {}
        self.part = Part()
        self.col = self.part.col
        self.rnd = random.Random(zlib.crc32(plan.id.encode()))
        self.secs = {}
        self.fr = Frames()
        self.meshes = Meshes(self)
        self.faces = Faces(self.fr, plan.ground)
        self.floor = {f.level: f for f in p.floors}
        self.by_edge = {}
        for o in p.openings:
            self.by_edge.setdefault((o.edge, o.floor), []).append(o)
        self._topology()
        self._cells()
        for i, e in enumerate(p.edges):
            self.fr.add(e[:2], e[2:], self.u0[i], *self.smooth[i])
        self._rooflines()
        self.windows, self.wstyles, self.joined = [], [], {}
        self.holes = {i: [] for i in range(len(p.edges))}
        self.skip = set()                       # edges that a hero module builds by itself
        self.pillars = []                       # round columns in front of the walls: (x, z, radius)

    # ------------------------------------------------ bookkeeping

    def section(self, key):
        if key not in self.secs:
            if key[0] == "in":
                self.secs[key] = Section(f"floor {key[1]} windows", "interior", key[1], 60.0, "in")
            else:
                hi = key[-1] == "hi"
                self.secs[key] = Section("shell " + " ".join(str(k) for k in key), "exterior", lods="deck" if self.st.get("open") else "hi" if hi else "open" if self.p.enterable else "shut")
        return self.secs[key]

    def mesh(self, key, group="full"):
        return self.section(key).group(group)

    def _topology(self):
        """Neighbours along the rings, corner angles, running length, smoothed normals."""
        p, n = self.p, len(self.p.edges)
        self.prev, self.next, self.rings = [0] * n, [0] * n, []
        for b in p.bands:
            r = list(b.edges)
            start = 0
            for k in range(len(r)):
                if k + 1 == len(r) or np.hypot(p.edges[r[k]][2] - p.edges[r[k + 1]][0], p.edges[r[k]][3] - p.edges[r[k + 1]][1]) > 1e-6:
                    ring = r[start:k + 1]
                    self.rings.append(ring)
                    for a, c in zip(ring, ring[1:] + ring[:1]):
                        self.next[a], self.prev[c] = c, a
                    start = k + 1
        self.u0, self.turn = [0.0] * n, [0.0] * n                 # turn[i]: tan(half angle) at the start of edge i, positive when convex
        nn = [np.array(p.edge_info[i].normal) for i in range(n)]
        for ring in self.rings:
            u = 0.0
            for i in ring:
                self.u0[i] = u
                u += p.edge_info[i].length
        for i in range(n):
            j = self.prev[i]
            dj, di = np.array([nn[j][1], -nn[j][0]]), np.array([nn[i][1], -nn[i][0]])
            s, c = -float(di @ nn[j]), float(dj @ di)
            self.turn[i] = float(np.clip(s / max(1 + c, 0.05), -4, 4))
        self.smooth = []
        for i in range(n):
            a = b = nn[i]
            if p.edge_info[i].curved:
                if p.edge_info[self.prev[i]].curved or abs(self.turn[i]) < 0.12:
                    a = (nn[i] + nn[self.prev[i]]) / np.linalg.norm(nn[i] + nn[self.prev[i]])
                if p.edge_info[self.next[i]].curved or abs(self.turn[self.next[i]]) < 0.12:
                    b = (nn[i] + nn[self.next[i]]) / np.linalg.norm(nn[i] + nn[self.next[i]])
            self.smooth.append((a, b))

    def _cells(self):
        """Splits large buildings into sections along their long axis, and towers into a lower and an upper one."""
        p = self.p
        th = P._main_angle(p.footprint)
        g = affinity.rotate(p.footprint, -math.degrees(th), origin=(0, 0))
        x0, z0, x1, z1 = g.bounds
        c, s = math.cos(th), math.sin(th)
        ax = (c, s) if x1 - x0 >= z1 - z0 else (-s, c)
        lo, hi = (x0, x1) if x1 - x0 >= z1 - z0 else (z0, z1)
        n = max(1, round((hi - lo) / 48))
        self.cell_of = lambda x, z: ("c", int(min(n - 1, max(0, (x * ax[0] + z * ax[1] - lo) / (hi - lo) * n))))
        self.cell = []
        for i, e in enumerate(p.edges):
            k = self.cell_of((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)
            self.cell.append(k + ("hi",) if p.bands[p.edge_info[i].band].l0 > 7 else k)
        self.angle = th

    def _rooflines(self):
        """For every edge: where the wall stops at a roof (with its deck) and where it carries on into the next band."""
        p = self.p
        self.tops, self.base = {}, {}
        for i in range(len(p.edges)):
            info = p.edge_info[i]
            b, ln = p.bands[info.band], info.length
            q = LineString([self.fr_point(i, min(0.05, ln / 4), 0.22), self.fr_point(i, ln - min(0.05, ln / 4), 0.22)])
            a, d, _, _ = p.edge_frame(i)
            iv = []
            for k in p.decks:
                if k.level != b.l1 + 1:
                    continue
                g = q.intersection(k.polygon.buffer(0.02))
                for s in getattr(g, "geoms", [g]):
                    if s.is_empty or s.geom_type != "LineString" or s.length < 0.3:
                        continue
                    t = sorted((c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1] for c in (s.coords[0], s.coords[-1]))
                    t = [0.0 if t[0] < 0.45 else t[0], ln if t[1] > ln - 0.45 else t[1]]
                    iv.append((t[0], t[1], k))
            iv.sort(key=lambda t: t[0])
            out, x = [], 0.0
            for x0, x1, k in iv:
                if x0 > x + 0.3:
                    out.append((x, x0, None))
                out.append((max(x, x0) if x0 > x + 0.3 or out else 0.0, x1, k))
                x = x1
            if x < ln - 0.3:
                out.append((x, ln, None))
            elif out:
                out[-1] = (out[-1][0], ln, out[-1][2])
            self.tops[i] = out or [(0.0, ln, None)]
            y = p.ground - BELOW if info.band == 0 else b.y0
            if info.band:
                m = Point(self.fr_point(i, ln / 2, -0.35))
                for k in p.decks:
                    if k.level == b.l0 and k.polygon.contains(m):      # it stands on a roof, else there is a wall below
                        y = min(y, k.y) - 0.04
                        break
            self.base[i] = y

    def fr_point(self, i, x, d):
        a, e, n, _ = self.p.edge_frame(i)
        return (a[0] + e[0] * x - n[0] * d, a[1] + e[1] * x - n[1] * d)

    def ext(self, i, x0, x1, d):
        """The x range of a member on edge i at depth d, mitred at the corners it reaches."""
        ln = self.p.edge_info[i].length
        a = x0 + d * self.turn[i] if x0 < 0.01 else x0
        b = x1 - d * self.turn[self.next[i]] if x1 > ln - 0.01 else x1
        return a, b

    def height(self, spec, i=None):
        """World height of ("grade", m), ("level", n, m) or a number."""
        if not isinstance(spec, tuple):
            return spec
        if spec[0] == "grade":
            return self.p.ground + spec[1]
        n = spec[1]
        top = self.p.floors[-1].level
        y = self.floor[n].y if n <= top else self.p.height
        return y + spec[2]

    def skin(self, y, st=None):
        """Wall material at a height."""
        st = st or self.st
        for h, m in st["zones"]:
            if y < self.height(h):
                return m
        t = st.get("top")
        if t and y > self.floor[max(1, self.p.floors[-1].level - t[1] + 1)].y:
            return t[0]
        return st["wall"]

    # ------------------------------------------------ facades

    def styled(self, i):
        """Style of one wall: the style of the building with the changes of its key "edges" [(conditions as in plan.select, changes)]."""
        rules = self.st.get("edges")
        if not rules:
            return self.st
        info = self.p.edge_info[i]
        mid, lv = P._mid(self.p.edges[i]), self.p.bands[info.band].l0
        hit = tuple(n for n, (c, _) in enumerate(rules) if P.select([(c, True)], info, mid, lv, self.p.floors[-1].level) is True)
        if hit not in self._styled:
            st = self.st
            for n in hit:
                st = {**st, **rules[n][1]}
            self._styled[hit] = st
        return self._styled[hit]

    def grouped(self, st, o):
        """Style of one opening: that of its wall with the changes of the key "groups" {group of openings: changes}."""
        new = (st.get("groups") or {}).get(o.group) if o is not None else None
        if not new:
            return st
        k = (id(st), o.group)
        if k not in self._grouped:
            self._grouped[k] = (st, {**st, **new})                                  # the first one only so that its id stays taken
        return self._grouped[k][1]

    def facades(self, edges=None, st=None):
        for i in range(len(self.p.edges)) if edges is None else edges:
            if i not in self.skip:
                self.facade(i, st)

    def _fills(self, i, levels):
        """Everything on a wall that is not masonry, per storey: (x0, x1, y0, y1, code, opening)."""
        out, runs = {}, {}
        for l in levels:
            fl = self.floor[l]
            row = sorted(self.by_edge.get((i, l), []), key=lambda o: (o.x0, o.sill))
            code = {"window": GLASS, "door": DOOR, "link": LINK}
            r = [(o.x0, o.x1, fl.y + o.sill, fl.y + o.head, code[o.kind], o) for o in row]
            cols = []
            for q in list(r):
                if q[4] == LINK:
                    continue
                if cols and abs(cols[-1][0] - q[0]) < 0.01:                       # a transom above its door
                    r.append((q[0], q[1], cols[-1][3], q[2], MULL, None))
                    cols[-1][3] = max(cols[-1][3], q[3])
                else:
                    cols.append([q[0], q[1], q[2], q[3], q[5].group])
            for a, b in zip(cols, cols[1:]):
                if 0.005 < b[0] - a[1] < 0.2:
                    r.append((a[1], b[0], max(a[2], b[2]), min(a[3], b[3]), MULL, None))
            rn = []
            for m in runs_of(cols):
                rn.append([cols[m[0]][0], cols[m[-1]][1], min(cols[k][2] for k in m), max(cols[k][3] for k in m), cols[m[0]][4], l])
            runs[l] = rn
            if l - 1 in runs:
                sp = []
                for o in row:
                    if o.kind != "window" or o.group not in ("strip", "curtain"):
                        continue
                    for q in runs[l - 1]:
                        if o.group == "strip":
                            ok = abs(q[0] - o.x0) < 0.05 and abs(q[1] - o.x1) < 0.05
                        else:
                            ok = q[0] - 0.08 <= o.x0 and o.x1 <= q[1] + 0.08 and any(w.group == "curtain" for w in self.by_edge.get((i, l - 1), []))
                        if ok and 0.02 < fl.y + o.sill - q[3] < 3.0:
                            sp.append((o.x0, o.x1, q[3], fl.y + o.sill, SPAN, o))
                            break
                for a, b in zip(sp, sp[1:]):
                    if 0.005 < b[0] - a[1] < 0.2:
                        r.append((a[1], b[0], a[2], a[3], MULL, None))
                r += sp
            out[l] = r
        if self.st.get("infill"):
            self._bay_doors(i, levels, out)
        if self.styled(i).get("through"):
            self._through(i, levels, out)
        return out, runs

    def _through(self, i, levels, fills):
        """Window strips that go on over the joint between two bands of storeys, where the outline of the building changes: the panel between
        the windows, half of it on each side of the joint."""
        p, n, st = self.p, self.p.edge_info[i].band, self.styled(i)
        for l, k, b in ((levels[-1], levels[-1] + 1, n + 1), (levels[0], levels[0] - 1, n - 1)):
            if not 0 <= b < len(p.bands):
                continue
            own = []                                                                 # panels of glass with a style of its own
            for j in p.bands[b].edges:
                q = P._collinear(p.edges[j], p.edges[i]) if k > l else P._collinear(p.edges[i], p.edges[j])
                if q is None or not self.styled(j).get("through"):
                    continue
                there = [(o.x0 + (q if k > l else -q), o.x1 + (q if k > l else -q), o.group) for o in self.by_edge.get((j, k), []) if o.kind == "window" and o.group in ("strip", "curtain")]
                for o in self.by_edge.get((i, l), []):
                    y = self.floor[l].y
                    ys = (y + o.head, p.bands[n].y1) if k > l else (p.bands[n].y0, y + o.sill)
                    if self.grouped(st, o) is not st:                                # just as wide as the glass on both sides of the joint
                        own += [(o.x0 if x0 < o.x0 + 0.08 else x0, o.x1 if x1 > o.x1 - 0.08 else x1, *ys, SPAN, o) for x0, x1, m in there if m == o.group and min(x1, o.x1) - max(x0, o.x0) > 0.3]
                    elif o.kind == "window" and o.group in ("strip", "curtain", "transom") and any(abs(x[0] - o.x0) < 0.06 for x in there):
                        fills[l].append((o.x0, o.x1, *ys, SPAN, o))
            own.sort(key=lambda f: f[0])
            fills[l] += own + [(a[1], c[0], a[2], a[3], MULL, None) for a, c in zip(own, own[1:]) if 0.005 < c[0] - a[1] < 0.2]

    def _bay_doors(self, i, levels, fills):
        """Doors that stand in a window strip: metal panels fill the bay round them up to the strip above."""
        for l in levels[:-1]:
            above = [f for f in fills[l + 1] if f[4] == GLASS and f[5] is not None and f[5].group == "strip"]
            for d in [f for f in fills[l] if f[4] == DOOR]:
                w = next((f for f in above if f[0] < d[0] + 0.03 and f[1] > d[1] - 0.03), None)
                if w is None:
                    continue
                top = max(f[3] for f in fills[l] if abs(f[0] - d[0]) < 0.01)
                fills[l] += [(w[0], d[0], d[2], top, PANEL, None), (d[1], w[1], d[2], top, PANEL, None), (w[0], w[1], top, w[2], PANEL, None)]

    def _zones(self, i, levels, fills, base, top):
        """Groups of storeys with the same rhythm: [(levels, y0, y1)]."""
        sig = {l: tuple((round(f[0], 2), round(f[1], 2), f[4]) for f in fills[l] if f[4] in (GLASS, DOOR, LINK)) for l in levels}
        z = []
        for l in levels:
            if z and sig[z[-1][-1]] == sig[l]:
                z[-1].append(l)
            else:
                z.append([l])
        out = []
        for k, ls in enumerate(z):
            y0 = base if k == 0 else self.floor[ls[0]].y
            y1 = top if k == len(z) - 1 else self.floor[z[k + 1][0]].y
            out.append((ls, y0, y1))
        return out

    def _grid(self, fills, y0, y1, ln, heights=()):
        rs = [(f[0], f[1], max(f[2], y0), min(f[3], y1), f[4], f[5]) for f in fills if f[3] > y0 + 0.004 and f[2] < y1 - 0.004]
        xs = clean_breaks([v for r in rs for v in r[:2]], 0.0, ln)
        ys = clean_breaks([v for r in rs for v in r[2:4]] + list(heights), y0, y1)
        kind = np.zeros((len(ys) - 1, len(xs) - 1), np.int8)
        ref = np.full(kind.shape, -1, int)
        for k, r in enumerate(rs):
            c0, c1 = np.searchsorted(xs, [r[0] - 0.002, r[1] - 0.002])
            r0, r1 = np.searchsorted(ys, [r[2] - 0.002, r[3] - 0.002])
            kind[r0:r1, c0:c1] = r[4]
            ref[r0:r1, c0:c1] = k
        return xs, ys, kind, ref, rs

    def facade(self, i, st=None):
        """One wall with everything in it."""
        p, st = self.p, st or self.styled(i)
        info = p.edge_info[i]
        b, ln, cell = p.bands[info.band], info.length, self.cell[i]
        levels = list(range(b.l0, b.l1 + 1))
        fills, runs = self._fills(i, levels)
        tops = self.tops[i]
        top = min([k.y if k else b.y1 for _, _, k in tops])
        base = self.base[i]
        if st.get("basement") and info.band == 0 and info.party < p.ground + 1 and self.floor[1].y - p.ground > 0.85:
            self._basement(i, fills)
        heights = [self.height(h) for h, _ in st["zones"]]
        if st.get("top"):
            heights.append(self.floor[max(1, p.floors[-1].level - st["top"][1] + 1)].y)
        self.holes[i] += [(f[0], f[1], f[2], f[3]) for l in levels for f in fills[l]]
        g, W = st["depth"], p.wall
        full, mid, far = (cell, "full"), (cell, "mid"), (cell, "far")
        sid = self._sid(st)
        for ls, y0, y1 in self._zones(i, levels, fills, base, top):
            up = [f for f in fills.get(ls[-1] + 1, []) if f[4] in (SPAN, MULL)] + [f for l in levels if l < ls[0] for f in fills[l] if f[4] == PANEL and f[3] > y0]
            fs = [f for l in ls for f in fills[l]] + up
            near = [(*f[:4], LINK, f[5]) if st.get("open") and f[4] in (GLASS, MULL) else f for f in fs]         # openings without glass: holes right through the wall
            xs, ys, kind, ref, rs = self._grid(near, y0, y1, ln, [h for h in heights if y0 < h < y1])
            rowmat = [self.skin((a + c) / 2, st) for a, c in zip(ys, ys[1:])]
            wall_grid(self.mesh(cell), self.fr, i, xs, ys, [[m if k == WALL else None for k in kind[r]] for r, m in enumerate(rowmat)], p.ground)
            self._reveals(i, xs, ys, kind, rowmat, full, g, W, st)
            self._solid(i, xs, ys, kind, rowmat, rs, ref)
            # far versions: whole runs of glass, coplanar with the wall
            for key, every in ((mid, 1), (far, 3)):
                self._flat_grid(i, key, ls, y0, y1, runs, fs, ln, heights, st, every)
        for l in levels:
            for f in fills[l]:
                if f[4] == GLASS and st.get("open"):
                    continue
                gs = self.grouped(st, f[5])
                if f[4] == GLASS:
                    self._window(i, l, f, g, sid if gs is st else self._sid(gs), gs, not any(q[4] in (SPAN, PANEL, MULL) and abs(q[3] - f[2]) < 0.02 and q[0] < f[1] - 0.1 and q[1] > f[0] + 0.1 for q in fills[l]))
                elif f[4] == SPAN:
                    u, v, w, h = self._behind_frames(fills, l, f, gs["fw"] - 0.003)
                    self.faces.add(full, self._spandrel(gs, i, l), i, FRONT, u, v, w, h, g - 0.015, occ=205)
                    if gs["frame"] and gs["proud"] > 0.02:                # the edges of the frames that stand in front of it
                        if h > f[3]:
                            self.faces.add(full, gs["frame"], i, DOWN, f[0], f[1], f[3], f[3], g - gs["proud"], g - 0.015, occ=170)
                        if w < f[2]:
                            self.faces.add(full, gs["frame"], i, UP, f[0], f[1], f[2], f[2], g - gs["proud"], g - 0.015, occ=210)
                    if l > 1 and not self.floor[l - 1].enterable:         # closed windows are one sheet: the joint between it and the panel
                        self.faces.add(full, gs["frame"] or self._spandrel(gs, i, l), i, DOWN, f[0], f[1], f[2], f[2], g - 0.015, g, occ=170)
                    if gs is not st and gs["frame"]:
                        self._mullions(full, i, f, gs, g)
                elif f[4] == PANEL:
                    self.faces.add(full, st["infill"], i, FRONT, f[0], f[1], f[2], f[3], g - 0.06, occ=190)
                    if f[1] - f[0] > 1.0:
                        self.faces.box(full, st["infill"], i, f[0], f[1], f[2], f[2] + 0.07, g - 0.12, g - 0.04, sides="fud")
                elif f[4] == MULL and st["frame"]:
                    c = st["cap"]
                    over = any(q[4] == DOOR and abs(q[3] - f[2]) < 0.01 and q[0] < f[1] and q[1] > f[0] for q in fills[l])      # as deep as the frame of the door
                    self.faces.box(full, st["frame"], i, f[0], f[1], f[2], f[3], g - c, max(g + 0.045, W / 2 + 0.04) if over else g + 0.045, sides="flr" if f[3] - f[2] > f[1] - f[0] else "fud")
                    if f[3] - f[2] > f[1] - f[0] and self.floor[l].enterable:
                        k = (("in", l), "in")
                        self.faces.box(k, st["frame"], i, f[0] - 0.008, f[1] + 0.008, f[2], f[3], g + 0.045, W, sides="lr")      # covers the jambs of the windows
                elif f[4] == DOOR:
                    self._door_frame(i, f, W, st, cell)
        self._parapet(i, tops, top, st)

    @staticmethod
    def _behind_frames(fills, l, f, t):
        """Outline of a panel between windows, t larger on the sides where only windows adjoin."""
        x0, x1, y0, y1 = f[:4]
        out = [x0, x1, y0, y1]
        near = [q for k in (l - 1, l, l + 1) for q in fills.get(k, []) if q is not f and q[4] in (GLASS, DOOR, LINK, PANEL)]
        for n, (at, s, a, b) in enumerate(((x0, -t, y0, y1), (x1, t, y0, y1), (y0, -t, x0, x1), (y1, t, x0, x1))):
            j, k = (1, 2) if n == 0 else (0, 2) if n == 1 else (3, 0) if n == 2 else (2, 0)
            side = [q for q in near if abs(q[j] - at) < 0.012 and min(q[k + 1], b) - max(q[k], a) > 0.02]
            if side and all(q[4] == GLASS for q in side):
                out[n] = at + s
        return out

    def _spandrel(self, st, i, l):
        return st["spandrel"]

    def _mullions(self, key, i, f, st, g):
        """The uprights of a glass wall go on over the panel f between two storeys."""
        o, fw, bar = f[5], st["fw"], st["bar"]
        a, b, c = o.x0 + fw, o.x1 - fw, self._panes(o, o.x1 - o.x0, o.head - o.sill, st)[0]
        for u, v, s in [(o.x0, a, 0.0), (b, o.x1, 0.0)] + [(a + (b - a) * k / c - bar / 2, a + (b - a) * k / c + bar / 2, 0.008) for k in range(1, c)]:
            if u > f[0] - 0.01 and v < f[1] + 0.01:
                self.faces.box(key, st["frame"], i, u, v, f[2], f[3], g - st["proud"] + s, g - 0.015, sides="flr", occ=215)

    def _sid(self, st):
        for k, s in enumerate(self.wstyles):
            if s is st:
                return k
        self.wstyles.append(st)
        return len(self.wstyles) - 1

    def _basement(self, i, fills):
        """Low windows of the basement below the strips, at grade. They are closed."""
        l = 1
        ws = [f for f in fills[l] if f[4] == GLASS and f[5].group == "strip"]
        gy = self.p.ground
        y0, y1 = P.up(gy + 0.42), P.down(min(self.floor[1].y - 0.12, gy + 1.15))
        ap = [k for k in self.p.entrances if k["edge"] == i]
        for f in ws:
            if any(k["sx0"] - 0.6 < f[1] and k["sx1"] + 0.6 > f[0] for k in ap) or y1 - y0 < 0.35:
                continue
            m, w = (f[0] + f[1]) / 2, min(1.3, (f[1] - f[0]) * 0.8)
            fills[l].append((m - w / 2, m + w / 2, y0, y1, GLASS, None))

    def _reveals(self, i, xs, ys, kind, rowmat, key, g, W, st):
        """Sides of the holes from the wall face back to the glass, or right through the wall at doors."""
        ny, nx = kind.shape
        depth = np.where((kind == DOOR) | (kind == LINK), W, g)
        w = kind == WALL
        mats = np.array([st["reveal"] or m for m in rowmat], dtype=object)
        # jambs
        for a, b, face in ((w[:, :-1] & ~w[:, 1:], depth[:, 1:], RIGHT), (~w[:, :-1] & w[:, 1:], depth[:, :-1], LEFT)):
            r, c = np.nonzero(a)
            for m in set(mats[r]):
                q = mats[r] == m
                self.faces.add(key, m, i, face, xs[c[q] + 1], xs[c[q] + 1], ys[r[q]], ys[r[q] + 1], 0.0, b[r[q], c[q]], occ=190)
        # sill and head
        r, c = np.nonzero(w[:-1] & ~w[1:])
        if len(r):
            for m in set(mats[r]):
                q = mats[r] == m
                self.faces.add(key, m, i, UP, xs[c[q]], xs[c[q] + 1], ys[r[q] + 1], ys[r[q] + 1], 0.0, depth[r[q] + 1, c[q]], occ=215)
        r, c = np.nonzero(~w[:-1] & w[1:])
        if len(r):
            for m in set(mats[r + 1]):
                q = mats[r + 1] == m
                self.faces.add(key, m, i, DOWN, xs[c[q]], xs[c[q] + 1], ys[r[q] + 1], ys[r[q] + 1], 0.0, depth[r[q], c[q]], occ=150)

    def _flat_grid(self, i, key, ls, y0, y1, runs, fills, ln, heights, st, every):
        rects = []
        for l in ls:
            rn = [r for r in runs[l]]
            if every > 1:
                q = []
                for k in range(0, len(rn), every):
                    g = rn[k:k + every]
                    if len({(round(r[2], 1), round(r[3], 1)) for r in g}) > 1 or g[-1][1] - g[0][0] > 16 or st.get("groups") and any(r[4] == "curtain" for r in g):
                        q += g
                        continue
                    w, m = sum(r[1] - r[0] for r in g), (g[0][0] + g[-1][1]) / 2
                    q.append([m - w / 2, m + w / 2, g[0][2], g[0][3], g[0][4], l])
                rn = q
            rects += [(r[0], r[1], r[2], r[3], GLASS, l) for r in rn]
            for r in rn:                                             # panels between storeys
                for f in fills:
                    if f[4] == SPAN and abs(f[2] - r[3]) < 0.02 and f[0] > r[0] - 0.3 and f[1] < r[1] + 0.3 and self.grouped(st, f[5]) is st:
                        rects.append((r[0], r[1], f[2], f[3], SPAN, l))
                        break
        for f in fills:
            if f[4] == GLASS and f[5] is None and every == 1:
                rects.append((f[0], f[1], f[2], f[3], GLASS, 0))
            elif f[4] == PANEL:
                rects.append((f[0], f[1], f[2], f[3], PANEL, 0))
            elif f[4] == LINK and f[5].group in ("gate", "way"):                         # driveways of the garages
                rects.append((f[0], f[1], f[2], f[3], GLASS, f[5].floor))
            gs = self.grouped(st, f[5])
            if gs is not st and f[4] == SPAN:
                rects.append((*f[:4], SKIN, self._spandrel(gs, i, 1)))
            elif f[4] == GLASS and every == 1 and st.get("groups") is not None and gs["louver"] and f[5] is not None and f[5].kind == "window":
                w = (f[1] - f[0]) * gs["louver"][0]
                a = f[1] - w if gs["louver"][2:] == ("r",) else f[0]
                rects.append((a, a + w, f[2], f[3], SKIN, gs["louver"][1]))
        xs, ys, kind, ref, rs = self._grid(rects, y0, y1, ln, [h for h in heights if y0 < h < y1])
        rowmat = [self.skin((a + c) / 2, st) for a, c in zip(ys, ys[1:])]
        mats = []
        for r in range(len(ys) - 1):
            row = []
            for c in range(len(xs) - 1):
                k = kind[r, c]
                row.append(rowmat[r] if k == WALL else self._spandrel(st, i, 1) if k == SPAN else st["infill"] if k == PANEL else rs[ref[r, c]][5] if k == SKIN else self._pane(i, rs[ref[r, c]][5], xs[c], st))
            mats.append(row)
        wall_grid(self.section(key[0]).group(key[1]), self.fr, i, xs, ys, mats, self.p.ground)

    def _pane(self, i, level, x, st):
        """Opaque stand-in for the glass of a window."""
        f = self.floor.get(level)
        if f is not None and f.enterable:
            return st["shut"]
        c = st["closed"]
        return c[zlib.crc32(f"{i} {level} {round(x * 2)}".encode()) % len(c)]

    def _solid(self, i, xs, ys, kind, rowmat, rs, ref):
        """Collision of a wall: piers and bands as long boxes, thin boxes for glass, nothing in doorways."""
        W, g = self.p.wall, self.st["depth"]
        open_ = (kind == DOOR) | (kind == LINK)
        glass = kind == GLASS
        clear = np.zeros_like(glass)
        for r, c in np.argwhere(glass):
            o = rs[ref[r, c]][5]
            clear[r, c] = o is not None and self.floor[o.floor].enterable
        thin = clear | (kind == MULL)
        if not clear.any():
            thin[:] = False
        solid = ~open_ & ~thin
        ln = xs[-1]

        def past(t):
            """How far this wall goes on into the corner where the next one turns towards the street (t: tangent of half the turn)."""
            k = self.st["past"]
            return 0.0 if t > -0.05 else k if k is not None else W * min(-t, (1 + t * t) / (-2 * t))

        for c0, c1, r0, r1 in cover(solid):
            m = tag_of(rowmat[min(len(rowmat) - 1, (r0 + r1) // 2)])
            x0, x1 = xs[c0], xs[c1]
            x0 -= past(self.turn[i]) if x0 == 0 else 0.0
            x1 += past(self.turn[self.next[i]]) if x1 == ln else 0.0
            self.col.frame_box(self.fr, i, x0, x1, ys[r0], ys[r1], 0.0, W, m)
        for c0, c1, r0, r1 in cover(thin) if thin.any() else []:
            self.col.frame_box(self.fr, i, xs[c0], xs[c1], ys[r0], ys[r1], g - 0.03, g + 0.04, "glass" if clear[r0:r1, c0:c1].any() else "metal")

    # ------------------------------------------------ windows

    @staticmethod
    def _panes(o, w, h, st):
        """Columns and rows of panes. A plan that knows better says so with `cols` on its opening."""
        c = st["cols"] if st["cols"] is not None else max(1, round(w / st["pane"][0]))
        r = st["rows"] if st["rows"] is not None else max(1, round(h / st["pane"][1]))
        r = len(r) + 1 if isinstance(r, tuple) else r
        if o is None:
            c, r = 2, 1
        elif o.group == "transom":
            r = 1
        elif o.group == "strip" and st["cols"] is not None and w < 0.75:
            c = 1
        elif w > 2.2 and st["cols"] in (1, 2):
            c = max(c, round(w / 1.2))
        return getattr(o, "cols", 0) or c, r

    def _window(self, i, l, f, g, sid, st, sill=True):
        x0, x1, y0, y1, _, o = f
        fl = self.floor[l]
        lite = o is None or not fl.enterable
        w, h = x1 - x0, y1 - y0
        c, r = self._panes(o, w, h, st)
        if getattr(o, "joined", ""):
            self.joined[len(self.windows)] = o.joined
        arch = st["arch"] if o is not None and o.group in ("punched", "arch") and w > 0.8 else min(w / 2, h) if st["round_door"] and o is not None and o.group == "transom" else 0.0
        self.windows.append((i, l, x0, x1, y0, y1, g, c, r, lite, arch, sid, zlib.crc32(f"{i} {l} {round(x0 * 3)}".encode()) & 0xffffff, sill))

    def _door_frame(self, i, f, W, st, cell):
        x0, x1, y0, y1 = f[:4]
        k, m = (cell, "full"), st["door"] or st["frame"] or "metal_black"
        a, b = W / 2 + 0.03, W / 2 + 0.09
        self.faces.box(k, m, i, x0, x0 + 0.05, y0, y1, a, b, sides="fbr")
        self.faces.box(k, m, i, x1 - 0.05, x1, y0, y1, a, b, sides="fbl")
        self.faces.box(k, m, i, x0 + 0.05, x1 - 0.05, y1 - 0.05, y1, a, b, sides="fbd")
        self.faces.add((cell, "back"), "bld_glass_dark", i, FRONT, x0, x1, y0, y1, W - 0.02)

    def finish_windows(self):
        """Frames, bars, glass and the inner half of all windows, in batches."""
        if not self.windows:
            return
        A = np.array(self.windows, float)
        cells = [self.cell[int(i)] for i in A[:, 0]]
        order = {}
        for k in range(len(A)):
            order.setdefault((cells[k], int(A[k, 11]), bool(A[k, 9])), []).append(k)
        F = self.faces
        W = self.p.wall
        for (cell, sid, lite), idx in order.items():
            st = self.wstyles[sid]
            e, lv, x0, x1, y0, y1, g, c, r, _, arch, _, h, low = A[idx].T
            key = (cell, "full")
            fw, bar, m = st["fw"], st["bar"], st["frame"]
            f = g - st["proud"]
            X0, X1, Y0, Y1 = x0 + fw, x1 - fw, y0 + fw, y1 - fw

            def ends(d):
                """Where the windows end at a depth: glass that goes on round a slight bend is cut on its half angle, or one looks through the post there."""
                q = np.stack([x0, x1])
                for n, k in enumerate(idx):
                    for s, z in enumerate("ab") if k in self.joined else ():
                        if z in self.joined[k]:
                            q[s, n] = self.ext(int(e[n]), x0[n], x1[n], float(np.broadcast_to(d, len(idx))[n]))[s]
                return q
            if st.get("surround"):
                sm, sw, sp = st["surround"]
                F.box(key, sm, e, x0 - sw, x0, y0 - sw, y1 + sw, -sp, 0.0, sides="fl" if lite else "flr")
                F.box(key, sm, e, x1, x1 + sw, y0 - sw, y1 + sw, -sp, 0.0, sides="fr" if lite else "flr")
                F.box(key, sm, e, x0, x1, y1, y1 + sw, -sp, 0.0, sides="fu" if lite else "fud")
                F.box(key, sm, e, x0, x1, y0 - sw, y0, -sp, 0.0, sides="fud")
            xa, xb = ends(f)
            for a, b, q0, q1 in ((xa, X0, y0, y1), (X1, xb, y0, y1), (X0, X1, y0, Y0), (X0, X1, Y1, y1)):
                F.add(key, m, e, FRONT, a, b, q0, q1, f, occ=215)
            if not lite:
                F.add(key, m, e, RIGHT, X0, X0, Y0, Y1, f, g, occ=190)
                F.add(key, m, e, LEFT, X1, X1, Y0, Y1, f, g, occ=190)
                F.add(key, m, e, UP, X0, X1, Y0, Y0, f, g, occ=210)
                F.add(key, m, e, DOWN, X0, X1, Y1, Y1, f, g, occ=170)
            # an air grille beside the sash
            G0, G1, side = X0, X1, ""                                   # the glass
            if st["louver"]:
                share, lm = st["louver"][:2]
                side = "".join(st["louver"][2:])
                if side == "r":
                    G1 = X1 - (X1 - X0) * share
                else:
                    G0 = X0 + (X1 - X0) * share
                L0, L1 = (G1 + bar, X1) if side == "r" else (X0, G0 - bar if side else G0)      # the grille
                F.add(key, lm, e, FRONT, L0, L1, Y0, Y1, f + 0.012, occ=200)
                n = 1 if lite else 5
                for k in range(n if not lite else 0):
                    yy = Y0 + (Y1 - Y0) * (k + 0.5) / n
                    F.box(key, lm, e, L0, L1, yy - 0.012, yy + 0.012, f - 0.008, f + 0.012, sides="fu")
                if side:                                                # a post between the two; the grille stays when the glass breaks
                    p0, p1 = (G1, L0) if side == "r" else (L1, G0)
                    F.box(key, m, e, p0, p1, Y0, Y1, f, g, sides="f" if lite else "flr", occ=215)
                    for k in range(0 if lite else len(e)):
                        self.col.frame_box(self.fr, int(e[k]), min(L0[k], p0[k]), max(L1[k], p1[k]), y0[k], y1[k], f[k], g[k] + 0.045, "metal")
            inner = [((("in", int(v)), "in"), lv == v) for v in np.unique(lv)] if not lite else []
            YT = Y1                                                     # top of the glass
            if st["hopper"]:
                low_, up_ = st["hopper"]
                YT, mid_ = Y1 - (Y1 - Y0) * up_, (X0 + X1) / 2
                yl = Y0 + (YT - Y0) * low_
                c, r = np.ones_like(c), np.ones_like(r)
                parts = ((X0, X1, YT, Y1, 0.020), (X0, X1, yl - bar / 2, yl + bar / 2, 0.012), (mid_ - bar / 2, mid_ + bar / 2, Y0, yl - bar / 2, 0.012))
                for a, b, q0, q1, s in parts:
                    if lite:
                        F.add(key, m, e, FRONT, a, b, q0, q1, f + 0.01, occ=215)
                    else:
                        F.box(key, m, e, a, b, q0, q1, f + s, g, sides="fud" if s > 0.015 or a is X0 else "flr", occ=215)
                    for ik, im in inner:
                        F.add(ik, m, e[im], BACK, a[im], b[im], q0[im], q1[im], g[im] + 0.03)
                        if a is X0:
                            F.add(ik, m, e[im], DOWN, a[im], b[im], q0[im], q0[im], g[im], g[im] + 0.03, occ=170)
                            if s < 0.015:
                                F.add(ik, m, e[im], UP, a[im], b[im], q1[im], q1[im], g[im], g[im] + 0.03, occ=210)
                        else:
                            F.add(ik, m, e[im], LEFT, a[im], a[im], q0[im], q1[im], g[im], g[im] + 0.03, occ=190)
                            F.add(ik, m, e[im], RIGHT, b[im], b[im], q0[im], q1[im], g[im], g[im] + 0.03, occ=190)
                if not lite:
                    for k in range(len(e)):
                        self.col.frame_box(self.fr, int(e[k]), x0[k], x1[k], YT[k], y1[k], f[k], g[k] + 0.03, "wood")
            # bars
            for k in range(1, int(c.max())):
                q = c > k
                x = G0[q] + (G1 - G0)[q] * k / c[q]
                if lite:
                    F.add(key, m, e[q], FRONT, x - bar / 2, x + bar / 2, Y0[q], Y1[q], f[q] + 0.01)
                else:
                    F.box(key, m, e[q], x - bar / 2, x + bar / 2, Y0[q], Y1[q], f[q] + 0.008, g[q], sides="flr", occ=215)
                for ik, im in inner:
                    s = q & im
                    if s.any():
                        x = G0[s] + (G1 - G0)[s] * k / c[s]
                        F.add(ik, m, e[s], BACK, x - bar / 2, x + bar / 2, Y0[s], Y1[s], g[s] + 0.03)
                        F.add(ik, m, e[s], LEFT, x - bar / 2, x - bar / 2, Y0[s], Y1[s], g[s], g[s] + 0.03, occ=190)
                        F.add(ik, m, e[s], RIGHT, x + bar / 2, x + bar / 2, Y0[s], Y1[s], g[s], g[s] + 0.03, occ=190)
            cut = st["rows"] if isinstance(st["rows"], tuple) else None
            for k in range(1, int(r.max())):
                q = r > k
                y = Y0[q] + (Y1 - Y0)[q] * k / r[q] if cut is None else Y0[q] + (Y1 - Y0)[q] * cut[k - 1]
                t = bar * 1.6 if st["sash"] and k == int(r.max()) // 2 else bar
                if lite:
                    F.add(key, m, e[q], FRONT, G0[q], G1[q], y - t / 2, y + t / 2, f[q] + 0.01)
                else:
                    F.box(key, m, e[q], G0[q], G1[q], y - t / 2, y + t / 2, f[q] + 0.012, g[q], sides="fud", occ=215)
                for ik, im in inner:
                    s = q & im
                    if s.any():
                        y = Y0[s] + (Y1 - Y0)[s] * k / r[s] if cut is None else Y0[s] + (Y1 - Y0)[s] * cut[k - 1]
                        F.add(ik, m, e[s], BACK, G0[s], G1[s], y - t / 2, y + t / 2, g[s] + 0.03)
                        F.add(ik, m, e[s], DOWN, G0[s], G1[s], y - t / 2, y - t / 2, g[s], g[s] + 0.03, occ=170)
                        F.add(ik, m, e[s], UP, G0[s], G1[s], y + t / 2, y + t / 2, g[s], g[s] + 0.03, occ=210)
            # glass
            if lite:
                pick = h.astype(int) % len(st["closed"])
                for k, cm in enumerate(st["closed"]):
                    q = pick == k
                    if q.any():
                        F.add(key, cm, e[q], FRONT, x0[q], x1[q], y0[q], y1[q], g[q])      # behind the frame too: it has no sides here
            else:
                self._glass(cell, st, e, G0, G1, Y0, YT, g, c, r, h, inner)
                deep = W + st["lap"]                                    # so far the linings reach
                (ua, ub), (wa, wb) = ends(g + 0.045), ends(deep)
                for ik, s in inner:
                    ee, a0, a1, b0, b1, gg = e[s], x0[s], x1[s], y0[s], y1[s], g[s]
                    d = gg + 0.045
                    for u, v, q0, q1 in ((ua[s], X0[s], b0, b1), (X1[s], ub[s], b0, b1), (X0[s], X1[s], b0, Y0[s]), (X0[s], X1[s], Y1[s], b1)):
                        F.add(ik, m, ee, BACK, u, v, q0, q1, d)
                    F.add(ik, m, ee, RIGHT, X0[s], X0[s], Y0[s], Y1[s], gg, d, occ=190)             # up to the glass, or one looks past the frame into the wall
                    F.add(ik, m, ee, LEFT, X1[s], X1[s], Y0[s], Y1[s], gg, d, occ=190)
                    F.add(ik, m, ee, UP, X0[s], X1[s], Y0[s], Y0[s], gg, d, occ=210)
                    F.add(ik, m, ee, DOWN, X0[s], X1[s], Y1[s], Y1[s], gg, d, occ=170)
                    if st["louver"]:
                        flap = st["flap"]
                        F.add(ik, flap[0] if flap else "bld_panel_grey", ee, BACK, L0[s], L1[s], Y0[s], Y1[s], d - 0.01)
                        if flap:                                            # a leaf that lets in air through the grille, its handle on the side of the glass
                            u, v, yh = L0[s] + 0.028, L1[s] - 0.028, (Y0[s] + Y1[s]) / 2 - 0.15
                            F.box(ik, flap[0], ee, u, v, Y0[s] + 0.028, Y1[s] - 0.028, d - 0.01, d + 0.014, sides="blrud")
                            u = v - 0.055 if side == "l" else u + 0.03
                            F.box(ik, flap[1], ee, u, u + 0.025, yh, yh + 0.14, d + 0.014, d + 0.042, sides="blrud")
                        if side:
                            F.add(ik, m, ee, BACK, p0[s], p1[s], Y0[s], Y1[s], d)
                            F.add(ik, m, ee, RIGHT, p1[s], p1[s], Y0[s], Y1[s], gg if side == "l" else d - 0.01, d, occ=190)
                            F.add(ik, m, ee, LEFT, p0[s], p0[s], Y0[s], Y1[s], gg if side == "r" else d - 0.01, d, occ=190)
                        else:
                            F.add(ik, "bld_panel_grey", ee, RIGHT, G0[s], G0[s], Y0[s], Y1[s], gg, d - 0.01, occ=190)
                    rv = st.get("inside", "drywall_white")
                    for v, face, end in ((a0, RIGHT, "a"), (a1, LEFT, "b")):                         # no jamb where the glass goes on round a corner
                        q = np.array([end not in self.joined.get(k, "") for k, hit in zip(idx, s) if hit])
                        F.add(ik, rv, ee[q], face, v[q], v[q], b0[q], b1[q], d[q], deep, occ=225)
                    F.add(ik, rv, ee, UP, ua[s], ub[s], b0, b0, d, deep, occ=235, b0=wa[s], b1=wb[s])
                    F.add(ik, rv, ee, DOWN, ua[s], ub[s], b1, b1, d, deep, occ=200, b0=wa[s], b1=wb[s])
            if st["sill"] and low.any():
                sm, sh, sp = st["sill"]
                if st["plinth"] and abs(sp - st["plinth"][2]) < 0.008:      # never in one plane with the plinth
                    sp += 0.012
                q = low > 0
                F.box(key, sm, e[q], x0[q] - 0.05, x1[q] + 0.05, y0[q] - sh, y0[q] + 0.008, -sp, g[q] - 0.045, sides="fulrd" if not lite else "fulr")
            if st["lintel"]:
                sm, sh, sp = st["lintel"]
                F.box(key, sm, e, x0 - 0.10, x1 + 0.10, y1, y1 + sh, -sp, 0.0, sides="flrud" if not lite else "fu")
            if arch.max() > 0:
                self._arches(cell, e, x0, x1, y1, arch, g, st)

    def _glass(self, cell, st, e, x0, x1, y0, y1, g, c, r, h, inner):
        """Clear glass of a batch of windows: panes that one blow breaks, cut where bars are. A drawn blind makes the upper
        part of a pane pale."""
        nx, ny = np.maximum(1, np.ceil((x1 - x0) / PANE_W - 1e-6)), np.maximum(1, np.ceil((y1 - y0) / PANE_H - 1e-6))

        def cuts(k, n, bars):
            """Position of cut k of n as a share of the window, on a bar when there are enough of them."""
            return np.where(bars >= n, np.round(k * bars / n) / np.maximum(bars, 1), k / n)
        for a in range(int(nx.max())):
            for b in range(int(ny.max())):
                q = (nx > a) & (ny > b)
                if not q.any():
                    continue
                w, t = (x1 - x0)[q], (y1 - y0)[q]
                xa, xb = x0[q] + w * cuts(a, nx[q], c[q]), x0[q] + w * cuts(a + 1, nx[q], c[q])
                ya, yb = y0[q] + t * cuts(b, ny[q], r[q]), y0[q] + t * cuts(b + 1, ny[q], r[q])
                u = ((h[q].astype(int) >> 3) * (a * 7 + b * 13 + 5)) % 997 / 997.0
                drawn = np.where((u < st["blinds"]) & (b == ny[q] - 1), np.array([0.25, 0.5, 1.0, 0.75])[(h[q].astype(int) >> 5) % 4], 0.0)
                yc = yb - (yb - ya) * drawn
                for lo, hi, m in ((ya, yc, st["glass"]), (yc, yb, "bld_glass_blind")):
                    s = hi - lo > 0.02
                    if s.any():
                        self.faces.add((cell, "glass"), m, e[q][s], FRONT, xa[s], xb[s], lo[s], hi[s], g[q][s])
                    for ik, im in inner:
                        v = s & im[q]
                        if v.any():
                            self.faces.add(ik, m, e[q][v], BACK, xa[v], xb[v], lo[v], hi[v], g[q][v] + 0.012)

    def _arches(self, cell, e, x0, x1, y1, rise, g, st):
        """Segmental heads: masonry in the upper corners of the opening, an arched soffit and a ring of headers."""
        n = 8
        q = rise > 0
        e, x0, x1, y1, rise, g = e[q].astype(int), x0[q], x1[q], y1[q], rise[q], g[q]
        t = np.linspace(-1, 1, n + 1)
        w = (x1 - x0) / 2
        R = (w * w + rise * rise) / (2 * rise)
        X = (x0 + x1)[:, None] / 2 + w[:, None] * t
        Y = y1[:, None] - rise[:, None] + np.sqrt(np.maximum(R[:, None] ** 2 - (w[:, None] * t) ** 2, 0)) - (R - rise)[:, None]
        O, D = np.array(self.fr.o)[e], np.array(self.fr.d)[e]
        U = np.array(self.fr.u0)[e]

        def pt(x, y, d):
            return np.stack([O[:, :1] + D[:, :1] * x + D[:, 1:] * d, y, O[:, 1:] + D[:, 1:] * x - D[:, :1] * d], -1)
        N = np.stack([-D[:, 1], np.zeros(len(e)), D[:, 0]], -1)
        mesh = self.mesh(cell)
        top = np.repeat(y1[:, None], n + 1, 1)
        a, b = pt(X, Y, 0.0), pt(X, top, 0.0)
        quad = np.stack([a[:, :-1], a[:, 1:], b[:, 1:], b[:, :-1]], 2)
        uv = np.stack([np.stack([X + U[:, None], -Y], -1), np.stack([X + U[:, None], -top], -1)], 2)
        quv = np.stack([uv[:, :-1, 0], uv[:, 1:, 0], uv[:, 1:, 1], uv[:, :-1, 1]], 2)
        nr = np.broadcast_to(N[:, None, None], quad.shape)
        mesh.quads(self.skin(float(np.median(y1)), st), quad.reshape(-1, 4, 3), quv.reshape(-1, 4, 2), nrm=nr.reshape(-1, 4, 3))
        c = pt(X, Y, (g - 0.045)[:, None])
        mesh.quads(st["reveal"] or self.skin(float(np.median(y1)), st), np.stack([a[:, 1:], a[:, :-1], c[:, :-1], c[:, 1:]], 2).reshape(-1, 4, 3))
        # brick arch: a slightly proud band that follows the curve
        lift, th = -0.015, 0.23
        k = np.stack([w[:, None] * t / R[:, None], np.sqrt(np.maximum(1 - (w[:, None] * t / R[:, None]) ** 2, 0))], -1)
        lo, hi = pt(X, Y, lift), pt(X + k[..., 0] * th, Y + k[..., 1] * th, lift)
        nr = np.broadcast_to(N[:, None, None], (len(e), n, 4, 3)).reshape(-1, 4, 3)
        s = np.linspace(0, 1, n + 1)[None] * (2 * w)[:, None]
        z = np.zeros_like(s)
        uv = np.stack([np.stack([z[:, :-1], s[:, :-1]], -1), np.stack([z[:, 1:], s[:, 1:]], -1), np.stack([z[:, 1:] + th, s[:, 1:]], -1), np.stack([z[:, :-1] + th, s[:, :-1]], -1)], 2)
        mesh.quads(self.skin(float(np.median(y1)), st), np.stack([lo[:, :-1], lo[:, 1:], hi[:, 1:], hi[:, :-1]], 2).reshape(-1, 4, 3), uv.reshape(-1, 4, 2), nrm=nr)

    # ------------------------------------------------ horizontal members

    def free(self, i, x0, x1, y0, y1, gap=0.0):
        """Parts of x0..x1 on a wall where nothing is cut out between two heights."""
        cut = sorted((h[0] - gap, h[1] + gap) for h in self.holes[i] if h[2] < y1 - 0.01 and h[3] > y0 + 0.01)
        out, x = [], x0
        for a, b in cut:
            if a > x + 0.05:
                out.append((x, min(a, x1)))
            x = max(x, b)
            if x >= x1:
                break
        if x < x1 - 0.05:
            out.append((x, x1))
        return out

    def course(self, i, x0, x1, y0, y1, proj, mat, groups=("full",), back=0.0, sides="fud", occ=255):
        """A straight member on wall i that stands proj in front of it, mitred where it reaches a corner."""
        a0, a1 = self.ext(i, x0, x1, -proj)
        b0, b1 = self.ext(i, x0, x1, back)
        ln = self.p.edge_info[i].length
        ends = ("l" if x0 > 0.01 else "") + ("r" if x1 < ln - 0.01 else "")
        for g in groups:
            self.faces.course((self.cell[i], g), mat, i, a0, a1, b0, b1, y0, y1, -proj, back, sides + ends, occ=occ)

    def bands(self, st=None, edges=None):
        """Plinth and belt courses."""
        p, given = self.p, st
        for i in range(len(p.edges)) if edges is None else edges:
            if i in self.skip:
                continue
            st = given or self.styled(i)
            info = p.edge_info[i]
            b, ln = p.bands[info.band], info.length
            if info.band == 0 and st["plinth"]:
                m, h, q = st["plinth"]
                for x0, x1 in self.free(i, 0, ln, p.ground - BELOW, p.ground + h):
                    self.course(i, x0, x1, p.ground - BELOW, p.ground + h, q, m, sides="fu")
            hi = max(k.y if k else b.y1 for _, _, k in self.tops[i])
            todo = [(self.height(h), t, q, m) for h, t, q, m in st["bands"]]
            if st.get("bandsall"):
                m, t, q = st["bandsall"]
                todo += [(self.floor[l].y - P.SLAB, t, q, m) for l in range(max(2, b.l0), b.l1 + 1)]
            for y, t, q, m in todo:
                if y < self.base[i] + 0.05 or y + t > hi + 0.05 or info.party > y + t or info.band == 0 and st["plinth"] and y < p.ground + st["plinth"][1] - 0.02:
                    continue
                for x0, x1 in self.free(i, 0, ln, y, y + t):
                    self.course(i, x0, x1, y, y + t, q, m, ("full", "mid") if t > 0.29 else ("full",))

    def _parapet(self, i, tops, S, st):
        b, cell = self.p.bands[self.p.edge_info[i].band], self.cell[i]
        cm, ch, cp = st["coping"]
        pt = st["pt"]
        for e, a, c in self.p.gaps:                                 # open where a stair outside arrives
            if e == i:
                k = next(k for x0, x1, k in tops if x0 <= (a + c) / 2 <= x1)
                tops = [q for x0, x1, m in tops for q in ((x0, min(x1, a), m), (max(x0, c), x1, m))]
                for g in ("full", "mid", "far"):
                    self.faces.add((cell, g), self.skin(k.y - 0.1, st), i, FRONT, a, c, S, k.y, 0.0)
                self.col.frame_box(self.fr, i, a, c, S - 0.02, k.y, 0.0, self.p.wall, tag_of(self.skin(k.y - 0.1, st)))
                for x, side in ((a, RIGHT), (c, LEFT)):
                    self.faces.add((cell, "full"), st.get("parapet") or self.skin(k.y - 0.1, st), i, side, x, x, k.y, k.y + k.parapet - ch, 0.0, pt)
        for x0, x1, k in tops:
            if x1 - x0 < 0.02:
                continue
            if k is None:
                if b.y1 > S + 0.01:
                    for g in ("full", "mid", "far"):
                        self.faces.add((cell, g), self.skin(b.y1 - 0.1, st), i, FRONT, x0, x1, S, b.y1, 0.0)
                    self.col.frame_box(self.fr, i, x0, x1, S, b.y1, 0.0, self.p.wall, tag_of(self.skin(b.y1 - 0.1, st)))
                continue
            yt = k.y + k.parapet
            wall = st.get("parapet") or self.skin(k.y - 0.1, st)
            c0, c1 = self.ext(i, x0, x1, pt)
            for g in ("full", "mid", "far"):
                self.faces.add((cell, g), wall, i, FRONT, x0, x1, S, yt - (ch if g == "full" else 0), 0.0)
            self.faces.add((cell, "full"), st["parapet_in"] or wall, i, BACK, c0, c1, k.y, yt - ch, pt, occ=215)
            self.course(i, x0, x1, yt - ch, yt, cp, cm, back=pt + 0.03, sides="fudb")
            self.faces.course((cell, "mid"), cm, i, x0, x1, c0, c1, yt - ch, yt, 0.0, pt, "u")
            self.faces.add((cell, "mid"), wall, i, BACK, c0, c1, k.y, yt, pt)
            self.faces.course((cell, "far"), cm, i, x0, x1, c0, c1, yt - ch, yt, 0.0, pt, "u")
            self.faces.add((cell, "far"), wall, i, BACK, c0, c1, k.y, yt, pt)
            for down, t, q, m in st["cornice"]:
                if abs(down - t) < 0.01:                        # level with the coping
                    t -= 0.012
                self.course(i, x0, x1, yt - down, yt - down + t, q, m, ("full", "mid") if q > 0.09 else ("full",))
            self.col.frame_box(self.fr, i, x0, x1, S - 0.02, yt, 0.0, pt, tag_of(wall))

    # ------------------------------------------------ roofs

    def roofs(self, decks=None):
        p, st = self.p, self.st
        for n, d in enumerate(p.decks if decks is None else decks):
            holes = [c.polygon() for c in p.cores if c.roof and d.polygon.contains(Point(c.rect[:2])) and c.floors[-1] == d.level]
            g = d.polygon
            for h in holes:
                g = g.difference(h)
            mat = (st["roof2"] if n and st["roof2"] else st["roof"])
            key = ("roof",)
            self.section(key).lods = "roof"
            own = next((b.polygon for b in p.bands if b.l1 + 1 == d.level and b.polygon.buffer(0.01).contains(d.polygon)), None)
            drawn = d.polygon if own is None else P.largest(d.polygon.buffer(0.03, join_style="mitre").intersection(own))      # up to the wall that stands on it
            seen = drawn                                        # the landing inside reaches to the middle of the wall
            for c in p.cores:
                if c.roof and d.polygon.contains(Point(c.rect[:2])) and c.floors[-1] == d.level:
                    seen = seen.difference(c.polygon(0.12))
            for w, level in p.wells:
                if level == d.level and d.polygon.contains(w.representative_point()):
                    g, seen, drawn = g.difference(w), seen.difference(w), drawn.difference(w)
            for m, q in self.marks(d):
                for k, s in (("full", seen), ("far", drawn)):
                    self.mesh(key, k).flat(m, s.intersection(q), d.y)
                seen, drawn = seen.difference(q), drawn.difference(q)
            self.mesh(key).flat(mat, seen, d.y)
            self.mesh(key, "far").flat(mat, drawn, d.y)
            self.col.flat(g, d.y, "concrete")
            self.slots(d, key)
        for c in p.cores:
            if c.roof:
                self.headhouse(c)
        # ledges too narrow for a roof of their own, so that nothing is open towards the sky
        for i, b in enumerate(p.bands) if decks is None else ():
            g = b.polygon
            if i + 1 < len(p.bands):
                g = g.difference(p.bands[i + 1].polygon)
            for k in p.decks:
                if k.level == b.l1 + 1:
                    g = g.difference(k.polygon.buffer(0.012, join_style="mitre"))
            for q in P.polygons(g):
                if q.area > 0.02:
                    for grp in ("full", "far"):
                        self.mesh(("roof",), grp).flat(st["coping"][0], q, b.y1 - 0.002)
                    self.col.flat(q.buffer(0.02, join_style="mitre"), b.y1, "concrete")

    def marks(self, d):
        """Lines of the parking on a roof: [(material, polygon)]."""
        if self.p.id not in garages.SPEC or d.polygon.area < max(k.polygon.area for k in self.p.decks):
            return []
        if garages.SPEC[self.p.id].get("plaza"):
            return [("world_paver_light", d.polygon.buffer(0.1))]
        a, f = garages.layout(self.p, None), garages.frame(self.p)
        return [(m, f.world_geom(q)) for m, q in (("road_marking_white", a.white), ("road_marking_yellow", a.yellow)) if not q.is_empty]

    def ramp_head(self):
        """Parapets round the hole in the roof through which the ramp of a garage comes up, open where it arrives."""
        s = garages.SPEC.get(self.p.id, {})
        if not s.get("ramp"):
            return
        f, y, key, t, h = garages.frame(self.p), self.p.height, ("roof",), garages.RAMP_WALL, 1.05
        x0, z0, x1, z1, way = s["ramp"]
        e = t / 2
        for side, (a0, b0, a1, b1) in dict(w=(x0 - e, z0 - e, x0 + e, z1 + e), e=(x1 - e, z0 - e, x1 + e, z1 + e), n=(x0 + e, z0 - e, x1 - e, z0 + e), s=(x0 + e, z1 - e, x1 - e, z1 + e)).items():
            if side == way:
                continue
            c = f.world(((a0 + a1) / 2, (b0 + b1) / 2))
            for g in ("full", "far"):
                self.box(key, "concrete_smooth", (c[0], y + h / 2 - 0.02, c[1]), ((a1 - a0) / 2, h / 2 + 0.02, (b1 - b0) / 2), f.theta, "tnsew", "concrete" if g == "full" else None, g)

    def slots(self, d, key):
        """Strips between a parapet and a wall that are too narrow to stand in get a cover as high as the parapet."""
        own = next((b for b in self.p.bands if b.l1 + 1 == d.level), None)
        if own is None or d.parapet < 0.3:
            return
        rim = unary_union([LineString([self.fr_point(i, x, 0.0) for x in (0.0, self.p.edge_info[i].length)]) for i in own.edges]).buffer(self.st["pt"] + 0.01, cap_style="flat", join_style="mitre")
        free = d.polygon.difference(rim)
        slim = free.difference(free.buffer(-0.36, join_style="mitre").buffer(0.40, join_style="mitre"))
        y, m = d.y + d.parapet - 0.03, self.st["coping"][0]
        for q in P.polygons(slim) if hasattr(slim, "geoms") or slim.geom_type == "Polygon" else ():
            if q.buffer(-0.12).is_empty:
                continue
            q = P.orient(P.largest(q.buffer(0.02, join_style="mitre").intersection(d.polygon)), -1.0)
            c = list(q.exterior.coords)
            for g in ("full", "far"):
                self.mesh(key, g).flat(m, q, y)
                for a, b in zip(c, c[1:]):
                    ln = math.hypot(b[0] - a[0], b[1] - a[1])
                    if ln > 0.05 and free.buffer(-0.02).distance(Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)) < 0.03:
                        self.faces.add((key, g), m, self.fr.add(a, b), FRONT, 0, ln, d.y - 0.02, y, 0.0)
            self.col.flat(q, y, "metal")
            for a, b in zip(c, c[1:]):
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 0.05:
                    self.col.quad((a[0], d.y, a[1]), (b[0], d.y, b[1]), (b[0], y, b[1]), (a[0], y, a[1]), tag="metal")

    def overhangs(self):
        """Joints between the storeys. Where an upper storey reaches beyond the one below, an underside that goes into the wall
        behind it, and a lip that hangs down from the wall in front; where it stands back, a foot below the edge of the roof.
        So nobody sees into the storey above, not even where two walls are only centimetres apart."""
        bs = self.p.bands
        for a, b in zip(bs, bs[1:]):
            for q in P.polygons(b.polygon.difference(a.polygon.buffer(0.05, join_style="mitre"))):
                if q.buffer(-0.02, join_style="mitre").is_empty:
                    continue
                q = P.largest(q.buffer(0.12, join_style="mitre").intersection(b.polygon))
                c = self.cell_of(q.centroid.x, q.centroid.y)
                for g in ("full", "mid"):
                    self.mesh(c, g).flat("stucco_cream", q, b.y0 - 0.02, up=False)
                if a.l0 == 1 and q.area > 1.0 and not q.buffer(-0.2).is_empty and not self.p.spec.get("keep"):      # paving below it, up to the edge of the hole in the terrain
                    y = self.p.ground + 0.012
                    for g in ("full", "mid"):
                        self.mesh(c, g).flat(self.st.get("paving", "concrete_sidewalk"), q, y)
                    self.col.flat(q.buffer(0.35, join_style="mitre").difference(a.polygon.buffer(-0.1, join_style="mitre")), y, "concrete")
            for i in b.edges:
                if i in self.skip:
                    continue
                ln = self.p.edge_info[i].length
                line = LineString([self.fr_point(i, x, 0.0) for x in (0.0, ln)])
                m, c = self.skin(b.y0 + 0.05, self.styled(i)), self.cell[i]
                for s, lip in ((line.difference(a.polygon.buffer(0.0005)), True), (line.intersection(a.polygon.buffer(-0.0005)), False)):
                    for t in getattr(s, "geoms", [s]):
                        if t.is_empty or t.length < 0.02:
                            continue
                        x = sorted(line.project(Point(v)) for v in (t.coords[0], t.coords[-1]))
                        x = [0.0 if x[0] < 0.02 else x[0], ln if x[1] > ln - 0.02 else x[1]]
                        if lip:
                            x0, x1 = self.ext(i, x[0], x[1], 0.10)
                            for g in ("full", "mid"):
                                self.faces.course((c, g), m, i, x[0], x[1], x0, x1, b.y0 - LIP, b.y0 + 0.002, 0.0, 0.10, "fdb")
                        elif self.base[i] > b.y0 - 0.03:
                            for g in ("full", "mid"):
                                self.faces.add((c, g), m, i, FRONT, x[0], x[1], b.y0 - 0.06, b.y0 + 0.002, 0.0)

    def headhouse(self, c, h=2.75):
        """Small room on the roof over a stair, with a door on its near side."""
        y, W = self.p.deck_y(c), P.SHAFT
        cx, cz, w, d = c.rect
        m = self.st.get("headhouse") or (self.st["wall"] if "brick" in self.st["wall"] else "bld_panel_grey")
        q = list(c.polygon(W).exterior.coords)[:4]             # near left, near right, far right, far left as seen when walking in
        key = ("roof",)
        self.section(key).lods = "roof"
        dw, dh = 1.1, 2.2
        ids = []
        for a, b in zip(q, q[1:] + q[:1]):
            ids.append(self.fr.add(a, b))
        # q runs counter-clockwise seen from above when the first edge is the near side
        F = self.faces
        L = w + 2 * W
        x0, x1 = L / 2 - dw / 2, L / 2 + dw / 2
        for n, f in enumerate(ids):
            ln = self.fr.len[f]
            for g in ("full", "far"):
                if n == 0 and g == "full":
                    F.add((key, g), m, f, FRONT, [0, x1, x0], [x0, ln, x1], [y - 0.1, y - 0.1, y + dh], [y + h, y + h, y + h], 0.0)
                else:
                    F.add((key, g), m, f, FRONT, 0, ln, y - 0.1, y + h, 0.0)
            # inside
            if n == 0:
                F.add((key, "full"), "cmu_painted", f, BACK, [W, x1, x0], [x0, ln - W, x1], [y, y, y + dh], [y + h - 0.15] * 3, W, occ=170)
                F.add((key, "full"), "metal_grey", f, RIGHT, x0, x0, y, y + dh, 0, W)
                F.add((key, "full"), "metal_grey", f, LEFT, x1, x1, y, y + dh, 0, W)
                F.add((key, "full"), "metal_grey", f, DOWN, x0, x1, y + dh, y + dh, 0, W)
                F.add((key, "full"), "concrete_smooth", f, UP, x0, x1, y + 0.012, y + 0.012, -0.3, W)
                self.col.frame_box(self.fr, f, 0, x0, y, y + h, 0, W, tag_of(m))
                self.col.frame_box(self.fr, f, x1, ln, y, y + h, 0, W, tag_of(m))
                self.col.frame_box(self.fr, f, x0, x1, y + dh, y + h, 0, W, tag_of(m))
            else:
                F.add((key, "full"), "cmu_painted", f, BACK, W, ln - W, y, y + h - 0.15, W, occ=170)
                self.col.frame_box(self.fr, f, 0, ln, y, y + h, 0, W, tag_of(m))
            a = self.st["coping"]
            F.course((key, "full"), a[0], f, -0.05, ln + 0.05, 0, ln, y + h, y + h + 0.1, -0.05, 0.3, "fd")
        mesh = self.mesh(key)
        top = c.polygon(W + 0.05)
        mesh.flat(self.st["roof"], top, y + h + 0.1)
        mesh.flat("cmu_painted", c.polygon(), y + h - 0.15, up=False)
        self.mesh(key, "far").flat(self.st["roof"], c.polygon(W), y + h)
        self.col.flat(top, y + h + 0.1)
        f = ids[0]
        pos = self.fr.point(f, L / 2, W / 2)
        self.door(pos, y, c.yaw, dw, dh, "single", "door_metal", key)
        o = self.fr.point(f, L / 2, -0.12)
        n = self.fr.normal(f)
        self.box(key, "metal_grey", (o[0], y + dh + 0.22, o[1]), (0.12, 0.06, 0.08), c.yaw)
        self.light(0, (o[0] + n[0] * 0.15, y + dh + 0.15, o[1] + n[1] * 0.15), 5.0, (1.0, 0.82, 0.6), 1.6, key)
        self.light(0, (cx, y + h - 0.6, cz), 7.0, (1.0, 0.95, 0.85), 2.0, key)

    def zone_for_kit(self, d):
        """Deck area that rooftop equipment may use."""
        g = d.polygon.buffer(-2.2, join_style="mitre")
        for c in self.p.cores:
            if c.roof and c.floors[-1] == d.level:
                g = g.difference(c.polygon(1.2)).difference(c.front(3.2, 0.6))
        for door in self.p.doors:
            if door.entrance == -1 and abs(door.position[1] - d.y) < 0.6:
                g = g.difference(Point(door.position[0], door.position[2]).buffer(3.0))
        return g

    def kit(self, density=None, decks=None):
        """Rooftop equipment: air handlers, fans, vents, ducts, skylights."""
        density = self.st["kit"] if density is None else density
        rnd = self.rnd
        for d in self.p.decks if decks is None else decks:
            g = self.zone_for_kit(d)
            if g.is_empty or g.area < 25 or density <= 0:
                continue
            x0, z0, x1, z1 = g.bounds
            done = []
            n = int(min(26, 2 + g.area / 85 * density))
            tries = 0
            while len(done) < n and tries < 400:
                tries += 1
                k = rnd.choices(("rtu", "chiller", "fan", "vent", "skylight", "duct"), (3, 1, 3, 3, 2, 1))[0]
                w, dp = {"rtu": (rnd.uniform(2.6, 5.0), rnd.uniform(1.6, 2.2)), "chiller": (3.6, 2.2), "fan": (0.9, 0.9), "vent": (0.5, 0.5), "skylight": (1.8, 1.8), "duct": (rnd.uniform(4, 8), 0.7)}[k]
                yaw = self.angle + rnd.choice((0, math.pi / 2))
                x, z = rnd.uniform(x0, x1), rnd.uniform(z0, z1)
                q = self.rect(x, z, w + 1.2, dp + 1.2, yaw)
                if not g.contains(q) or any(q.intersects(o) for o in done):
                    continue
                done.append(q)
                self.unit(k, x, z, d.y, w, dp, yaw)

    @staticmethod
    def rect(x, z, w, d, yaw):
        r, f = (math.cos(yaw), math.sin(yaw)), (math.sin(yaw), -math.cos(yaw))
        return Polygon([(x + r[0] * a + f[0] * b, z + r[1] * a + f[1] * b) for a, b in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))])

    def unit(self, k, x, z, y, w, d, yaw, h=None):
        """One piece of rooftop equipment."""
        key = ("roof",)
        full, far = self.mesh(key), self.mesh(key, "far")
        r, f = (math.cos(yaw), math.sin(yaw)), (math.sin(yaw), -math.cos(yaw))
        at = lambda a, b, c: (x + r[0] * a + f[0] * b, y + c, z + r[1] * a + f[1] * b)
        body = self.rnd.choice(("metal_galvanized", "bld_panel_grey", "bld_curb_cream"))
        if k in ("rtu", "chiller"):
            h = h or self.rnd.uniform(1.3, 2.0)
            full.box("metal_black", at(0, 0, 0.12), (w / 2 - 0.12, 0.12, d / 2 - 0.12), yaw, "nsew")
            full.box(body, at(0, 0, 0.24 + h / 2), (w / 2, h / 2, d / 2), yaw)
            far.box(body, at(0, 0, 0.12 + h / 2), (w / 2, h / 2 + 0.12, d / 2), yaw)
            for a in np.arange(-w / 2 + 0.6, w / 2 - 0.3, 0.95):           # panel seams
                for s in (-1, 1):
                    full.box("bld_louver", at(a, s * (d / 2 + 0.008), 0.24 + h * 0.5), (0.02, h / 2 - 0.05, 0.012), yaw, "nsew")
            full.box("bld_louver", at(-w / 2 - 0.02, 0, 0.24 + h * 0.52), (0.03, h * 0.38, d * 0.4), yaw, "nsewt")
            n = 2 if k == "rtu" else max(2, int(w / 1.1))
            for j in range(n):
                a = (j + 0.5) / n * (w * (0.5 if k == "rtu" else 1.0)) - (0 if k == "rtu" else w / 2)
                p = at(a, 0, 0)
                full.cylinder("metal_black", (p[0], p[2]), min(0.42, d * 0.3), y + 0.24 + h, y + 0.24 + h + 0.14, 10)
            self.col.box(at(0, 0, 0.12 + h / 2), (w / 2, h / 2 + 0.12, d / 2), yaw, "metal")
        elif k == "fan":
            full.box("bld_panel_grey", at(0, 0, 0.18), (0.42, 0.18, 0.42), yaw)
            full.cylinder("metal_galvanized", (x, z), 0.33, y + 0.36, y + 0.72, 12)
            full.cylinder("metal_galvanized", (x, z), 0.46, y + 0.72, y + 0.86, 12, r1=0.2)
            self.col.box(at(0, 0, 0.4), (0.4, 0.4, 0.4), yaw, "metal")
        elif k == "vent":
            full.cylinder("metal_galvanized", (x, z), 0.09, y, y + 0.7, 8, top=False)
            full.cylinder("metal_galvanized", (x, z), 0.16, y + 0.7, y + 0.85, 8, r1=0.05)
        elif k == "skylight":
            full.box("metal_white", at(0, 0, 0.14), (w / 2, 0.14, d / 2), yaw, "nsew")
            c = [at(a * w / 2, b * d / 2, 0.28) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            top = at(0, 0, 0.62)
            full.tris("glass_opaque", [[c[j], c[(j + 1) % 4], top] for j in range(4)], up=(0, 1, 0))
            self.col.box(at(0, 0, 0.2), (w / 2, 0.2, d / 2), yaw, "metal")
        elif k == "duct":
            full.box("metal_galvanized", at(0, 0, 0.65), (w / 2, 0.3, d / 2), yaw, "tbnsew")
            for a in np.arange(-w / 2 + 0.4, w / 2, 1.6):
                full.box("metal_black", at(a, 0, 0.17), (0.04, 0.18, d / 2), yaw, "nsew")
            for a in np.arange(-w / 2 + 0.6, w / 2, 1.2):
                full.box("metal_galvanized", at(a, 0, 0.65), (0.02, 0.33, d / 2 + 0.03), yaw)
            far.box("metal_galvanized", at(0, 0, 0.5), (w / 2, 0.45, d / 2), yaw)
            self.col.box(at(0, 0, 0.48), (w / 2, 0.48, d / 2), yaw, "metal")

    def penthouse(self, spec=None, deck=None, poly=None):
        """Mechanical screen on the main roof: ribbed panels around equipment, or a closed box."""
        spec = spec or self.st["penthouse"]
        if not spec:
            return
        h, mat, share = spec[:3]
        d = deck or max(self.p.decks, key=lambda k: (k.y, k.polygon.area))
        if poly is None and spec and len(spec) > 3:                     # follows the outline of the roof
            poly = d.polygon.buffer(-spec[3], join_style="mitre")
            for c in self.p.cores:
                if c.roof and c.floors[-1] == d.level:
                    poly = poly.difference(c.polygon(1.2)).difference(c.front(3.0, 0.9))
            poly = P.largest(poly)
        if poly is None:
            g = d.polygon.buffer(-2.5, join_style="mitre")
            for c in self.p.cores:
                if c.roof and c.floors[-1] == d.level:
                    g = g.difference(c.polygon(0.9)).difference(c.front(2.6, 0.6))
            g = affinity.rotate(P.largest(g) if not g.is_empty else g, -math.degrees(self.angle), origin=(0, 0))
            r = P._max_rect(g)
            if r is None:
                return
            x0, z0, x1, z1 = r
            k = math.sqrt(min(1.0, share * d.polygon.area / max(1, (x1 - x0) * (z1 - z0))))
            cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
            poly = affinity.rotate(box(cx - (x1 - x0) / 2 * k, cz - (z1 - z0) / 2 * k, cx + (x1 - x0) / 2 * k, cz + (z1 - z0) / 2 * k), math.degrees(self.angle), origin=(0, 0))
        self.volume(poly, d.y - 0.05, d.y + h, mat, ribs=0.6)

    def volume(self, poly, y0, y1, mat, top=None, ribs=0.0, key=("roof",), coping=None, far=True):
        """Closed prism with an optional ribbed skin."""
        poly = P.orient(poly, -1.0)
        full, fm = self.mesh(key), self.mesh(key, "far" if key[0] == "roof" else "mid")
        c = list(poly.exterior.coords)[:-1]
        for a, b in zip(c, c[1:] + c[:1]):
            f = self.fr.add(a, b)
            ln = self.fr.len[f]
            self.faces.add((key, "full"), mat, f, FRONT, 0, ln, y0, y1, 0.0)
            if far:
                self.faces.add((key, "far" if key[0] == "roof" else "mid"), mat, f, FRONT, 0, ln, y0, y1, 0.0)
            if ribs and ln > 1:
                n = int(ln / ribs)
                x = (np.arange(n) + 0.5) * ln / n
                self.faces.box((key, "full"), mat, f, x - 0.03, x + 0.03, y0, y1 - 0.12, -0.05, 0.0, sides="flr")     # up to the coping, whose face lies in the same plane
            self.col.frame_box(self.fr, f, 0, ln, y0, y1, 0, 0.3, tag_of(mat))
            cm = coping or self.st["coping"][0]
            self.faces.course((key, "full"), cm, f, -0.04, ln + 0.04, 0, ln, y1 - 0.12, y1, -0.05, 0.0, "fd")
        full.flat(top or self.st["roof"], poly, y1)
        if far:
            fm.flat(top or self.st["roof"], poly, y1)
        self.col.flat(poly, y1)

    # ------------------------------------------------ entrances

    def box(self, key, mat, centre, half, yaw=0.0, faces="tbnsew", col=None, group="full"):
        self.mesh(key, group).box(mat, centre, half, yaw, faces)
        if col:
            self.col.box(centre, half, yaw, col)

    def light(self, kind, pos, rng, rgb, intensity, key, direction=(0, -1, 0), size=(0, 0)):
        self.part.lights.append((*[float(v) for v in pos], float(kind), *[float(v) for v in direction], float(rng), *rgb, float(intensity), float(size[0]), float(size[1]), key, 0.0))
        self.section(key)

    def door(self, pos, y, yaw, w, h, kind, prefab, key):
        self.part.doors.append(dict(kind=kind, position=[float(pos[0]), float(y), float(pos[1])], yaw=float(yaw), width=float(w), height=float(h), prefab=prefab, exterior=True, section=key))
        self.section(key)

    def doors(self):
        if not self.p.enterable:
            return self.shut_doors()
        for d in self.p.doors:
            self.door((d.position[0], d.position[2]), d.position[1], d.yaw, d.width, d.height, d.kind, d.prefab, self.cell[d.edge][:2])

    def sill(self, floor, edge, mat="concrete_smooth"):
        """Floor in the openings of the doors of a storey that have no wall under them: below lies a wider storey or glass."""
        W = self.p.wall
        for o in self.p.openings:
            if o.kind == "door" and (o.floor, o.edge) == (floor, edge):
                q = Polygon([self.fr.point(edge, x, u) for x, u in ((o.x0, -0.004), (o.x1, -0.004), (o.x1, W + 0.004), (o.x0, W + 0.004))])
                y = self.floor[floor].y + o.sill
                for g in ("full", "mid"):
                    self.mesh(self.cell[edge][:2], g).flat(mat, q, y)
                self.col.flat(q, y, tag_of(mat))

    def shut_doors(self):
        """Doors of buildings that stay closed: leaves that cannot be opened, with glass in the upper part."""
        W, st = self.p.wall, self.st
        for d in self.p.doors:
            i, cell = d.edge, self.cell[d.edge][:2]
            k, y0 = (cell, "full"), d.position[1]
            x0, x1, y1 = d.x - d.width / 2 + 0.05, d.x + d.width / 2 - 0.05, y0 + d.height - 0.05
            leaf, dd = st.get("leaf", "wood_dark"), W / 2 + 0.06
            self.faces.add(k, leaf, i, FRONT, x0, x1, y0, y1, dd)
            n = 2 if d.kind == "double" else 1
            w = (x1 - x0) / n
            for m in range(n):
                a, b = x0 + m * w, x0 + (m + 1) * w
                self.faces.box(k, "metal_grey", i, a + 0.10, b - 0.10, y0 + 0.06, y0 + 0.30, dd - 0.006, dd, sides="fu")
                self.faces.box(k, "bld_glass_dark", i, a + 0.17, b - 0.17, y0 + 0.98, y1 - 0.22, dd - 0.008, dd, sides="f")
                h = b - 0.09 if m == 0 and n == 2 else a + 0.09
                self.faces.box(k, "chrome", i, h - 0.014, h + 0.014, y0 + 0.92, y0 + 1.24, dd - 0.055, dd - 0.028, sides="flrud")
            if n == 2:
                self.faces.box(k, "metal_black", i, x0 + w - 0.007, x0 + w + 0.007, y0, y1, dd - 0.004, dd, sides="f")
            self.col.frame_box(self.fr, i, d.x - d.width / 2, d.x + d.width / 2, y0, y0 + d.height, W / 2, W, "wood" if "wood" in leaf else "metal")

    def posts(self):
        """Columns that carry an upper storey over a recessed ground floor (key "posts" of the building table)."""
        for q in self.p.spec.get("posts", []):
            if len(self.p.bands) < 2:
                continue
            up, mat, g = self.p.bands[1], q.get("mat", "concrete_smooth"), self.p.ground
            for line in P.facing(up.polygon, q["az"]):
                L = line.length
                if L < 3.0:
                    continue
                n = q.get("n") or max(2, round(L / q["pitch"]))
                for t in (np.arange(n) + 0.5) * L / n:
                    for s in ((-q["pair"] / 2, q["pair"] / 2) if q.get("pair") else (0.0,)):
                        a, b = (np.array(line.interpolate(t + s + e).coords[0]) for e in (-0.05, 0.05))
                        v = (b - a) / np.linalg.norm(b - a)
                        c = (a + b) / 2 - np.array([-v[1], v[0]]) * (q["inset"] + q["r"])
                        key = self.cell_of(*c)
                        self.pillars.append((float(c[0]), float(c[1]), q["r"]))
                        self.mesh(key).cylinder(mat, (c[0], c[1]), q["r"], g - 0.4, up.y0 - 0.02, 16, top=False)
                        self.mesh(key).cylinder(mat, (c[0], c[1]), q["r"] + 0.07, g - 0.02, g + 0.10, 16)
                        self.mesh(key, "mid").cylinder(mat, (c[0], c[1]), q["r"], g - 0.4, up.y0 - 0.02, 6, top=False)
                        self.col.box((c[0], (g - 0.4 + up.y0) / 2, c[1]), (q["r"] * 0.86, (up.y0 - g + 0.4) / 2, q["r"] * 0.86), math.atan2(v[1], v[0]), tag_of(mat))

    def piers(self, st=None):
        """Flat pilasters between the windows of the lower storeys (style key "piers": material, width, projection)."""
        given = st
        for i in range(len(self.p.edges)):
            info, st = self.p.edge_info[i], given or self.styled(i)
            if not st.get("piers"):
                continue
            m, w, q = st["piers"]
            if i in self.skip or info.party > 3 or info.length < 5 or not self.holes[i]:
                continue
            y1 = min(k.y if k else self.p.bands[info.band].y1 for _, _, k in self.tops[i]) - 0.05
            y0 = self.p.ground + (st["plinth"][1] if st["plinth"] else 0) if info.band == 0 else self.base[i]
            iv, last, cs = sorted((h[0], h[1]) for h in self.holes[i]), None, []
            for a, b in iv:
                if last is not None and a - last > w + 0.12:
                    cs.append((a + last) / 2)
                last = b if last is None else max(last, b)
            cs += [c for c, free in ((w / 2 + 0.02, iv[0][0]), (info.length - w / 2 - 0.02, info.length - last)) if free > w + 0.15]
            key = self.cell[i]
            for c in cs:
                self.faces.box((key, "full"), m, i, c - w / 2, c + w / 2, y0, y1, -q, 0.0, sides="flru")
                self.faces.box((key, "mid"), m, i, c - w / 2, c + w / 2, y0, y1, -q, 0.0, sides="flr")

    def plate(self, i, poly, mat, d=-0.012, thick=0.0, group="full", key=None):
        """A flat shape on a wall: poly in (x along the wall, y), d in front of the wall face (negative), with edges of some thickness."""
        from meshkit import triangulate
        key = key or self.cell[i][:2]
        n = self.fr.normal(i)
        m = self.mesh(key, group)
        for a in P.polygons(poly):
            if a.area < 0.0004:
                continue
            v, t = triangulate(a)
            pt = np.array([self.fr.point(i, u, d) for u, _ in v])
            m.tris(mat, np.column_stack([pt[:, 0], v[:, 1], pt[:, 1]])[t], up=np.array([n[0], 0.0, n[1]]))
            if thick:
                e = self.fr.d[i]
                for ring in (a.exterior, *a.interiors):
                    c = np.array(orient(Polygon(ring), 1.0).exterior.coords)
                    s = 1.0 if ring is a.exterior else -1.0
                    for (x0, y0), (x1, y1) in zip(c, c[1:]):
                        ln = math.hypot(x1 - x0, y1 - y0)
                        if ln < 1e-4:
                            continue
                        o = (s * (y1 - y0) / ln, -s * (x1 - x0) / ln)                       # away from the shape, in wall axes
                        q = [(*self.fr.point(i, x, dd), y) for x, y, dd in ((x0, y0, d), (x1, y1, d), (x1, y1, d + thick), (x0, y0, d + thick))]
                        q = np.array([(x, y, z) for x, z, y in q])
                        m.tris(mat, np.array([q[[0, 1, 2]], q[[0, 2, 3]]]), up=np.array([e[0] * o[0], o[1], e[1] * o[0]]))

    def quoins(self):
        """Corner stones (style key "quoins": material and the corners of the outline that have them)."""
        if not self.st.get("quoins"):
            return
        mat, places = self.st["quoins"]
        p = self.p
        for i, e in enumerate(p.edges):
            if p.edge_info[i].band:
                continue
            y0, y1 = p.ground + (self.st["plinth"][1] if self.st["plinth"] else 0), min(k.y if k else p.bands[0].y1 for _, _, k in self.tops[i]) - 0.3
            n = int((y1 - y0) / 0.5)
            y = y0 + (np.arange(n)) * (y1 - y0) / n
            for x, z in places:
                for end, a in ((0, e[:2]), (1, e[2:])):
                    if math.hypot(a[0] - x, a[1] - z) > 0.5:
                        continue
                    ln = p.edge_info[i].length
                    w = np.where(np.arange(n) % 2 == end, 0.62, 0.38)
                    u0, u1 = (np.zeros(n) - 0.02, w) if end == 0 else (ln - w, np.full(n, ln + 0.02))
                    for g in ("full", "mid"):
                        for k in range(n):
                            self.faces.box((self.cell[i], g), mat, i, float(u0[k]), float(u1[k]), y[k] + 0.006, y[k] + (y1 - y0) / n - 0.006, -0.035, 0.0, sides="flrud" if g == "full" else "f")

    def mural(self, i, x0, x1, y0, y1, seed=1, colours=("#F2C14E", "#F78154", "#5FAD56", "#4D9078", "#B4436C", "#2B4570", "#EFE6D5"), part=None):
        """An abstract wall painting of our own: overlapping hills and discs in flat colours. It leaves windows and doors free.
        part: (start, width) when this wall shows only a part of a picture that runs round corners."""
        rnd = np.random.default_rng(seed)
        key = self.cell[i][:2]
        s, w = part or (0.0, x1 - x0)
        h = y1 - y0
        free = shapely.box(s, 0, s + x1 - x0, h)
        holes = [shapely.box(q[0] - x0 + s - 0.07, q[2] - y0 - 0.16, q[1] - x0 + s + 0.07, q[3] - y0 + 0.21) for q in self.holes[i]]
        if holes:
            free = free.difference(unary_union(holes))
        names = []
        for n, c in enumerate(colours):
            names.append(f"bld_mural_{c[1:].lower()}")
        frame = shapely.box(0, 0, w, h)
        shapes = [(frame, names[-1])]
        n = max(3, round(w / h * 0.9))
        for k in range(n):                                                                  # suns and moons
            r = h * rnd.uniform(0.12, 0.26)
            cx, cy = w * (k + rnd.uniform(0.25, 0.75)) / n, h * rnd.uniform(0.58, 0.82)
            for m, f in enumerate((1.0, 0.72, 0.46)):
                shapes.append((Point(cx, cy).buffer(r * f, 8), names[(k * 2 + m) % 5]))
        xs = np.linspace(0, w, max(25, int(w / 0.7)))
        for k in range(5):                                                                  # ranges of hills, from the back to the front
            base, amp = h * (0.62 - 0.13 * k), h * rnd.uniform(0.05, 0.11)
            ys = base + amp * np.sin(xs / w * np.pi * rnd.uniform(1.5, 4.0) + rnd.uniform(0, 6.3)) + amp * 0.5 * np.sin(xs / w * np.pi * rnd.uniform(5, 8) + rnd.uniform(0, 6.3))
            shapes.append((Polygon([(0, 0), *zip(xs, np.maximum(ys, 0.02)), (w, 0)][::-1]), names[(k + 3) % 6]))
        for g in ("full", "mid"):
            done = Polygon()
            for poly, mat in reversed(shapes):                                              # from the front to the back: nothing lies under something else
                q = poly.intersection(free).difference(done)
                done = done.union(poly)
                for a in P.polygons(q):
                    if a.area < 0.02 or g == "mid" and a.area < 0.4:
                        continue
                    self.plate(i, affinity.translate(a, x0 - s, y0), mat, group=g)

    def entrances(self, skip=()):
        for n, e in enumerate(self.p.entrances):
            if n in skip:
                continue
            self.stoop(e)
            self.porch(e)

    def stoop(self, e, mat=None, cheek="style", rails=True):
        """Landing, steps, cheek walls and handrails in front of a door."""
        st, p, i = self.st, self.p, e["edge"]
        if e["level"] != 1:
            return
        mat = mat or st["steps"]
        cell = self.cell[i][:2]
        mesh, F = self.mesh(cell), self.faces
        x0, x1, Y, L, n, D = e["sx0"], e["sx1"], e["y"], e["landing"], e["steps"], P.STEP_D
        y = Y - 0.004                                               # what one sees ends just below the floor inside, which reaches into the walls
        ground, k = p.ground, (cell, "full")
        if n == 0:
            F.box(k, "concrete_smooth", i, x0, x1, ground - 0.4, y, -L, 0.0, sides="fulr")
            F.box((cell, "mid"), "concrete_smooth", i, x0, x1, ground - 0.4, y, -L, 0.0, sides="fulr")
            self.col.frame_box(self.fr, i, x0, x1, ground - 0.4, Y, -L, 0.0, "concrete")
            return
        cheek = st["cheek"] if cheek == "style" else cheek
        h = (y - ground) / n
        F.add(k, mat, i, UP, x0, x1, y, y, -L, 0.0)
        j = np.arange(n)
        F.add(k, mat, i, FRONT, x0, x1, y - (j + 1) * h, y - j * h, -(L + j * D), occ=225)
        if n > 1:
            j = np.arange(n - 1)
            F.add(k, mat, i, UP, x0, x1, y - (j + 1) * h, y - (j + 1) * h, -(L + (j + 1) * D), -(L + j * D), occ=235)
            F.box(k, mat, i, x0, x1, y - (j + 1) * h - 0.035, y - (j + 1) * h, -(L + (j + 1) * D) - 0.02, -(L + (j + 1) * D), sides="fud")       # nosing
        run = L + (n - 1) * D
        F.add((cell, "mid"), mat, i, UP, x0, x1, y, y, -L, 0.0)
        a, b = self.fr.point(i, x0, -L), self.fr.point(i, x1, -L)
        c, d = self.fr.point(i, x1, -run - D), self.fr.point(i, x0, -run - D)
        self.mesh(cell, "mid").quads(mat, [[(a[0], y, a[1]), (d[0], ground - 0.02, d[1]), (c[0], ground - 0.02, c[1]), (b[0], y, b[1])]])
        self.climb(i, (x0 + x1) / 2, (x1 - x0) / 2, -run, ground, Y, D, n)
        self.col.frame_box(self.fr, i, x0, x1, ground - 0.4, Y, -L, 0.0, "concrete")
        sides = [(x0, -1), (x1, 1)]
        if cheek:
            w = 0.42 if y - ground > 0.9 else 0.3
            for x, s in sides:
                u0, u1 = (x - w, x) if s < 0 else (x, x + w)
                tiers = [(-L - 0.25, 0.0, y + 0.32), (-run - 0.35, -L - 0.25, ground + 0.62)] if n > 5 else [(-run - 0.2, 0.0, y + 0.12)]
                for d0, d1, t in tiers:
                    if d1 - d0 < 0.1:
                        continue
                    F.box(k, st.get("cheek_body") or self.skin(ground + 0.8), i, u0, u1, ground - 0.5, t - 0.12, d0, d1, sides="flr")
                    F.box(k, cheek, i, u0 - 0.04, u1 + 0.04, t - 0.12, t, d0 - 0.04, d1, sides="flrud")
                    F.box((cell, "mid"), cheek, i, u0, u1, ground - 0.5, t, d0, d1, sides="flru")
                    self.col.frame_box(self.fr, i, u0, u1, ground - 0.5, t, d0, d1, "concrete")
        else:
            for x, s in sides:
                q = [(0.0, y)] + [v for m in range(n) for v in ((-(L + m * D), y - m * h), (-(L + m * D), y - (m + 1) * h))] + [(0.0, ground)]
                pts = np.array([[*self.fr.point(i, x, a)] for a, _ in q])
                P3 = np.column_stack([pts[:, 0], [v for _, v in q], pts[:, 1]])
                dirv = np.array([self.fr.d[i][0] * s, 0, self.fr.d[i][1] * s])
                from meshkit import triangulate
                v, t = triangulate(Polygon(q))
                w = np.array([self.fr.point(i, x, a) for a, _ in v])
                mesh.tris(mat, np.column_stack([w[:, 0], v[:, 1], w[:, 1]])[t], up=dirv)
        if rails:
            xs = [x0 + 0.12, x1 - 0.12] if not cheek or n <= 5 else []
            if x1 - x0 > 5.0:
                m = max(1, round((x1 - x0) / 3.4) - 1)
                xs += [x0 + (x1 - x0) * (q + 1) / (m + 1) for q in range(m)]
            for x in xs:
                self.handrail(cell, i, x, y, L - 0.35, run + 0.12, ground, treads=[(L + (q + 0.5) * D, y - (q + 1) * h) for q in range(n - 1)])

    def climb(self, f, x, half, d, y0, y1, tread, n):
        """What one walks on: n steps towards a wall frame, from the riser at depth d."""
        p, q = np.array(self.fr.point(f, x, d)), np.array(self.fr.point(f, x, d + 1.0))
        self.col.steps((p[0], y0, p[1]), q - p, half, (y1 - y0) / n, tread, n, sunk=0.04)

    def flight(self, a, b, y, n, mat, tread=0.36, rails=(), cheeks=(True, True), key=None, ground=None):
        """Free steps down to the terrain below a line (left to right for somebody who faces them)."""
        g = self.p.ground if ground is None else ground
        f = self.fr.add(a, b)
        ln, h, F = self.fr.len[f], (y - g) / n, self.faces
        key = key or self.cell_of((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        k = (key, "full")
        j = np.arange(n)
        F.add(k, mat, f, FRONT, 0.0, ln, y - (j + 1) * h, y - j * h, -(j * tread), occ=225)
        j = np.arange(n - 1)
        F.add(k, mat, f, UP, 0.0, ln, y - (j + 1) * h, y - (j + 1) * h, -((j + 1) * tread), -(j * tread), occ=240)
        F.box(k, mat, f, 0.0, ln, y - (j + 1) * h - 0.035, y - (j + 1) * h, -((j + 1) * tread) - 0.02, -((j + 1) * tread), sides="fud")
        run = (n - 1) * tread
        p = [self.fr.point(f, x, d) for x, d in ((0, 0), (0, -run - tread), (ln, -run - tread), (ln, 0))]
        q = [(p[0][0], y, p[0][1]), (p[1][0], g - 0.02, p[1][1]), (p[2][0], g - 0.02, p[2][1]), (p[3][0], y, p[3][1])]
        self.mesh(key, "mid").quads(mat, [q])
        self.climb(f, ln / 2, ln / 2, -run, g, y, tread, n)
        for on, x0, x1 in ((cheeks[0], -0.38, 0.0), (cheeks[1], ln, ln + 0.38)):
            if not on:
                continue
            for d0, d1, t in ((-run * 0.5, 0.0, y + 0.16), (-run - 0.35, -run * 0.5, (y + g) / 2 + 0.16)):
                F.box(k, "concrete_smooth", f, x0, x1, g - 0.5, t, d0, d1, sides="flru")
                F.box((key, "mid"), "concrete_smooth", f, x0, x1, g - 0.5, t, d0, d1, sides="flru")
                self.col.frame_box(self.fr, f, x0, x1, g - 0.5, t, d0, d1, "concrete")
        for x in rails:
            self.handrail(key, f, x, y, 0.05, run + 0.12, g, treads=[((q + 0.5) * tread, y - (q + 1) * h) for q in range(n - 1)])
        return f

    def guard(self, a, b, y, h=1.07, mat=None, bars=3, key=None, post=1.6):
        """Railing along a line: posts, a top rail and thin bars."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        ln = float(np.hypot(*(b - a)))
        if ln < 0.3:
            return
        m = mat or self.st["rail"]
        mesh = self.mesh(key or self.cell_of(*((a + b) / 2)))
        P3 = lambda t, yy: (a[0] + (b[0] - a[0]) * t, yy, a[1] + (b[1] - a[1]) * t)
        mesh.beam(m, P3(0, y + h), P3(1, y + h), 0.05)
        for k in range(bars):
            yy = y + 0.14 + (h - 0.25) * k / max(1, bars - 1) * 0.86
            mesh.beam(m, P3(0, yy), P3(1, yy), 0.022, caps=False)
        n = max(1, round(ln / post))
        for k in range(n + 1):
            mesh.beam(m, P3(k / n, y - 0.05), P3(k / n, y + h), 0.045)
        c = (a + b) / 2
        self.col.box((c[0], y + h / 2, c[1]), (ln / 2, h / 2, 0.03), math.atan2(b[1] - a[1], b[0] - a[0]), "metal")

    @staticmethod
    def uncovered(ring, against):
        """The stretches of a ring of points that do not run along `against` or inside it. An edge can be both: a wall may stand back from its end."""
        for a, b in zip(ring, ring[1:]):
            line = LineString([a, b])
            free = line if against is None else line.difference(against.buffer(0.06, join_style="mitre"))
            for part in getattr(free, "geoms", [free]):
                if part.length > 0.1 or against is None and part.length > 0.02:
                    yield sorted((part.coords[0], part.coords[-1]), key=lambda q: line.project(Point(q)))

    def slab(self, poly, y0, y1, mat, top, against=None, key=None):
        """Raised paving: a flat top with its edges; edges along `against` (a building) are left out."""
        key = key or self.cell_of(poly.centroid.x, poly.centroid.y)
        for q in P.polygons(poly):
            q = P.orient(q, -1.0)
            for g in ("full", "mid"):
                self.mesh(key, g).flat(top, q, y1)
            self.col.flat(q, y1, "concrete")
            for ring in (q.exterior, *q.interiors):
                c = list(ring.coords)
                for a, b in self.uncovered(c, against):
                    ln = math.hypot(b[0] - a[0], b[1] - a[1])
                    f = self.fr.add(a, b)
                    self.faces.add((key, "full"), mat, f, FRONT, 0, ln, y0, y1 - 0.14, 0.0)
                    self.faces.box((key, "full"), "concrete_smooth", f, 0, ln, y1 - 0.14, y1, -0.03, 0.0, sides="fud")
                    self.faces.add((key, "mid"), mat, f, FRONT, 0, ln, y0, y1, 0.0)
                    self.col.frame_box(self.fr, f, 0, ln, y0, y1 - 0.02, 0.0, 0.25, "concrete")

    def handrail(self, cell, i, x, y, d0, d1, ground, mat=None, h=0.92, treads=()):
        """Rail down a flight of steps from depth -d0 (at height y) to -d1 (at grade). treads: (depth, height) of the middle of
        each step; the post in the middle stands on one of them."""
        m, mesh = mat or self.st["rail"], self.mesh(cell)
        P3 = lambda d, yy: (self.fr.point(i, x, -d)[0], yy, self.fr.point(i, x, -d)[1])
        top, end = P3(d0, y + h), P3(d1, ground + h + 0.1)
        ext = P3(d0 - 0.3, y + h)
        for hh in (0.0, -0.45):
            mesh.beam(m, (top[0], top[1] + hh, top[2]), (end[0], end[1] + hh, end[2]), 0.04)
        mesh.beam(m, ext, top, 0.04)
        mesh.beam(m, end, P3(d1 + 0.3, ground + h + 0.1), 0.04)
        mesh.beam(m, P3(d0, y - 0.02), top, 0.045)
        mesh.beam(m, P3(d1, ground - 0.05), end, 0.045)
        if d1 - d0 > 2.2:
            mid, foot = min(treads, key=lambda t: abs(t[0] - (d0 + d1) / 2), default=((d0 + d1) / 2, (y + ground) / 2))
            mesh.beam(m, P3(mid, foot - 0.03), P3(mid, y + h + (ground + 0.1 - y) * (mid - d0) / (d1 - d0)), 0.045)
        a, b = self.fr.point(i, x - 0.03, -d1), self.fr.point(i, x + 0.03, -d0)
        self.col.frame_box(self.fr, i, x - 0.03, x + 0.03, ground, (y + ground) / 2 + h, -d1, -(d0 + d1) / 2, "metal")
        self.col.frame_box(self.fr, i, x - 0.03, x + 0.03, (y + ground) / 2, y + h, -(d0 + d1) / 2, -d0, "metal")

    def lintels(self, e):
        """Stone beams over the doors of an entrance: [(x0, x1, y, height, [(x0, x1) of the openings])]. Two doors side by side
        share one; the middle one of three is taller, because it carries the name."""
        i, st = e["edge"], self.styled(e["edge"])
        w = st["portal"][1] if st["portal"] else 0.0
        ds = sorted((d for d in self.p.doors if d.edge == i and d.floor == e["level"] and e["x0"] - 0.01 <= d.x <= e["x1"] + 0.01), key=lambda d: d.x)
        head = e["y"] + max(d.height for d in ds)
        o = [(d.x - d.width / 2, d.x + d.width / 2, max([h[3] for h in self.holes[i] if h[0] < d.x < h[1] and h[2] < head + 0.3], default=head)) for d in ds]
        if len(o) == 2 and o[1][0] - o[0][1] < 3.6 and not any(h[0] < o[1][0] - 0.05 and h[1] > o[0][1] + 0.05 for h in self.holes[i] if h[2] < o[0][2] + w * 1.15 and h[3] > o[0][2]):
            return [(o[0][0] - w, o[1][1] + w, max(t for _, _, t in o), w * 1.15, [q[:2] for q in o])]
        return [(a - w, b + w, t, 0.64 if len(o) == 3 and k == 1 and w > 0.36 else w * 1.15, [(a, b)]) for k, (a, b, t) in enumerate(o)]

    def porch(self, e):
        """Door surround, canopy and lights."""
        i = e["edge"]
        st = self.styled(i)
        cell = self.cell[i][:2]
        k = (cell, "full")
        opt = e["opt"]
        ds = [d for d in self.p.doors if d.edge == i and d.floor == e["level"] and e["x0"] - 0.01 <= d.x <= e["x1"] + 0.01]
        head = e["y"] + max(d.height for d in ds)
        if st["portal"]:
            m, w, q = st["portal"]
            for a, b, top, h, group in self.lintels(e):
                for u, v in group:
                    self.faces.box(k, m, i, u - w, u, e["y"] - 0.02, top, -q, 0.0, sides="flr")
                    self.faces.box(k, m, i, v, v + w, e["y"] - 0.02, top, -q, 0.0, sides="flr")
                self.faces.box(k, m, i, a, b, top, top + h, -q, 0.0, sides="flrud")
                self.faces.box(k, m, i, a - 0.06, b + 0.06, top + h, top + h + 0.12, -q - 0.08, 0.0, sides="flrud")
                self.faces.box((cell, "mid"), m, i, a, b, top, top + h, -q, 0.0, sides="flru")
        cn = opt.get("canopy", st["canopy"])
        x0, x1 = e["x0"] - 0.6, e["x1"] + 0.6
        if cn:
            kind, dp, up, m = cn
            y = head + up
            if kind == "slab":
                self.canopy(i, x0, x1, y, dp, m)
            elif kind == "awning":
                self.awning(i, x0, x1, y, dp, m)
        elif st["lamps"] == "lantern":
            for d in (e["x0"] - 0.75, e["x1"] + 0.75) if len(ds) == 1 else [(a.x + b.x) / 2 for a, b in zip(ds, ds[1:])] + [e["x0"] - 0.8, e["x1"] + 0.8]:
                if 0.2 < d < self.p.edge_info[i].length - 0.2:
                    self.lantern(i, d, e["y"] + 2.35)
        else:
            o = self.fr.point(i, (e["x0"] + e["x1"]) / 2, -0.25)
            self.light(0, (o[0], head + 0.35, o[1]), 6.0, (1.0, 0.86, 0.66), 1.6, cell)

    def clear_of_posts(self, i, x, d, lo, hi, gap=0.30):
        """The place nearest to x, on a line at depth d in front of wall i, where a lamp is not cut by a column."""
        for k in range(24):
            for v in (x + k * 0.1, x - k * 0.1):
                o = self.fr_point(i, v, d)
                if lo <= v <= hi and all(math.dist(o, q[:2]) > q[2] + gap for q in self.pillars):
                    return v
        return x

    def canopy(self, i, x0, x1, y, depth, mat, t=0.22, lights=True, rods=False, soffit=None):
        cell = self.cell[i][:2]
        for g in ("full", "mid"):
            self.faces.box((cell, g), mat, i, x0, x1, y, y + t, -depth, 0.0, sides="flrud")
        if soffit:
            self.faces.add((cell, "full"), soffit, i, DOWN, x0 + 0.08, x1 - 0.08, y - 0.012, y - 0.012, -depth + 0.08, -0.02)
        self.col.frame_box(self.fr, i, x0, x1, y, y + t, -depth, 0.0, "metal")
        if lights:
            n = max(1, round((x1 - x0) / 2.4))
            for j in range(n):
                x = self.clear_of_posts(i, x0 + (j + 0.5) * (x1 - x0) / n, -depth * 0.55, x0 + 0.2, x1 - 0.2)
                self.faces.add((cell, "full"), "light_panel", i, DOWN, x - 0.16, x + 0.16, y - 0.006, y - 0.006, -depth * 0.55 - 0.16, -depth * 0.55 + 0.16)
                o = self.fr.point(i, x, -depth * 0.55)
                self.light(2, (o[0], y - 0.02, o[1]), 8.0, (1.0, 0.93, 0.82), 3.2, cell, size=(0.32, 0.32))
        if rods:
            mesh = self.mesh(cell)
            for x in (x0 + 0.4, x1 - 0.4):
                a, b = self.fr.point(i, x, -depth + 0.2), self.fr.point(i, x, 0.0)
                mesh.beam("metal_black", (a[0], y + t, a[1]), (b[0], y + t + depth * 0.7, b[1]), 0.035)

    def awning(self, i, x0, x1, y, depth, mat, h=0.95):
        """Sloped fabric awning with a valance."""
        cell = self.cell[i][:2]
        T = lambda x, d, yy: (self.fr.point(i, x, d)[0], yy, self.fr.point(i, x, d)[1])
        for g in ("full", "mid"):
            m = self.mesh(cell, g)
            q = [[T(x0, -depth, y), T(x1, -depth, y), T(x1, 0, y + h), T(x0, 0, y + h)], [T(x1, -depth, y), T(x0, -depth, y), T(x0, 0, y + h), T(x1, 0, y + h)]]
            q[1] = [T(x0, 0, y + h - 0.02), T(x1, 0, y + h - 0.02), T(x1, -depth, y - 0.02), T(x0, -depth, y - 0.02)]
            q += [[T(x0, -depth, y - 0.25), T(x1, -depth, y - 0.25), T(x1, -depth, y), T(x0, -depth, y)], [T(x1, -depth + 0.01, y - 0.25), T(x0, -depth + 0.01, y - 0.25), T(x0, -depth + 0.01, y), T(x1, -depth + 0.01, y)]]
            m.quads(mat, q)
            m.tris(mat, [[T(x0, 0, y), T(x0, -depth, y), T(x0, 0, y + h)]], up=(-self.fr.d[i][0], 0, -self.fr.d[i][1]))
            m.tris(mat, [[T(x1, 0, y), T(x1, -depth, y), T(x1, 0, y + h)]], up=(self.fr.d[i][0], 0, self.fr.d[i][1]))
        o = self.fr.point(i, (x0 + x1) / 2, -depth * 0.5)
        self.light(0, (o[0], y - 0.1, o[1]), 6.0, (1.0, 0.86, 0.66), 1.6, cell)

    def lantern(self, i, x, y):
        """Black iron wall lantern."""
        cell = self.cell[i][:2]
        mesh = self.mesh(cell)
        a, b = self.fr.point(i, x, 0.0), self.fr.point(i, x, -0.34)
        mesh.beam("metal_black", (a[0], y - 0.25, a[1]), (b[0], y - 0.12, b[1]), 0.05)
        yaw = self.fr.yaw_in(i)
        mesh.box("metal_black", (a[0] * 0.95 + b[0] * 0.05, y - 0.2, a[1] * 0.95 + b[1] * 0.05), (0.07, 0.3, 0.03), yaw)
        mesh.cylinder("light_warm", (b[0], b[1]), 0.085, y, y + 0.32, 6, r1=0.12, smooth=False)
        mesh.cylinder("metal_black", (b[0], b[1]), 0.11, y - 0.08, y, 6, smooth=False, bottom=True)
        mesh.cylinder("metal_black", (b[0], b[1]), 0.17, y + 0.32, y + 0.5, 6, r1=0.02, smooth=False, bottom=True)
        o = self.fr.point(i, x, -0.42)
        self.light(0, (o[0], y + 0.1, o[1]), 8.0, (1.0, 0.78, 0.5), 2.2, cell)

    # ------------------------------------------------ lettering

    def text_width(self, s, h, space=0.0):
        g = glyphs()
        return sum((g.get(c) or g[" "])["w"] + space for c in s) * h - space * h

    def letters(self, s, f, x, y, h, mat, depth=0.05, space=0.0, anchor="m", key=None, out=0.02, wide=1.0, flat=False, faint=True):
        """Raised letters on wall frame f. x: centre (anchor m), left (l) or right (r). y: base line, h: capital height."""
        key = key or self.cell[f][:2]
        G = glyphs()
        w = self.text_width(s, h, space) * wide
        x = x - w / 2 if anchor == "m" else x - w if anchor == "r" else x
        full, mid = self.mesh(key), self.mesh(key, "mid" if key[0] != "roof" else "far")
        o, d = self.fr.o[f], self.fr.d[f]
        n = self.fr.normal(f)
        N = np.array([n[0], 0, n[1]])

        def pt(v, dd):
            return np.column_stack([o[0] + d[0] * v[:, 0] + d[1] * dd, v[:, 1], o[1] + d[1] * v[:, 0] - d[0] * dd])
        for c in s:
            g = G.get(c) or G[" "]
            if len(g["t"]):
                v = np.column_stack([x + g["v"][:, 0] * h * wide, y + g["v"][:, 1] * h])
                front = pt(v, -(out + depth))
                nr = np.repeat(N[None], len(v), 0)
                uv = np.column_stack([v[:, 0], -v[:, 1]])
                full.add(mat, front, nr, uv, g["t"].reshape(-1))
                if faint:
                    mid.add(mat, pt(v, -0.03), nr, uv, g["t"].reshape(-1))
                if not flat:
                    a, b = v[g["o"][:, 0]], v[g["o"][:, 1]]
                    fa, fb, ba, bb = pt(a, -(out + depth)), pt(b, -(out + depth)), pt(a, -out), pt(b, -out)
                    full.quads(mat, np.stack([ba, bb, fb, fa], 1))
            x += (g["w"] + space) * h * wide

    def run(self, az, band=None, near=None):
        """Neighbouring walls that face between two compass directions, from left to right."""
        p = self.p
        es = [i for i, e in enumerate(p.edge_info) if (e.azimuth - az[0]) % 360 <= (az[1] - az[0]) % 360 and band in (None, e.band)
              and (near is None or math.hypot(*(np.array(P._mid(p.edges[i])) - near[:2])) < near[2])]
        first = next((i for i in es if self.prev[i] not in es), es[0] if es else None) if hasattr(self, "prev") else min(es, default=None)
        out = []
        while first is not None and first in es and first not in out:
            out.append(first)
            first = self.next[first]
        return out

    def follow(self, s, edges, y, h, mat, space=0.10, depth=0.05, out=0.02, shift=0.0):
        """Lettering along a row of short walls: every letter stands on the wall that it falls on."""
        ln = [self.p.edge_info[i].length for i in edges]
        w = [self.text_width(c, h) + space * h for c in s]
        u = (sum(ln) - sum(w) + space * h) / 2 + shift
        for c, k in zip(s, w):
            x, n = u + (k - space * h) / 2, 0
            while n < len(ln) - 1 and x > ln[n]:
                x -= ln[n]
                n += 1
            if c != " ":
                self.letters(c, edges[n], x, y, h, mat, depth=depth, out=out)
            u += k

    def sign(self, i, x, y, w, h, mat, d=0.06, key=None):
        """Plain panel in front of a wall."""
        key = key or self.cell[i][:2]
        self.faces.box((key, "full"), mat, i, x - w / 2, x + w / 2, y, y + h, -d, 0.0, sides="flrud")
        self.faces.add((key, "mid"), mat, i, FRONT, x - w / 2, x + w / 2, y, y + h, -0.02)

    # ------------------------------------------------ the whole building

    def generic(self):
        self.facades()
        self.bands()
        self.piers()
        self.quoins()
        self.posts()
        self.roofs()
        self.ramp_head()
        self.overhangs()
        self.penthouse()
        self.kit()
        self.entrances()
        self.doors()
        self.names()

    def names(self):
        """Lettering of the building names where the real ones are."""
        import signs
        signs.apply(self)

    def finish(self):
        self.finish_windows()
        self.faces.flush(self.meshes)
        part, st = self.part, self.st
        keys = list(self.secs)
        order = {k: n for n, k in enumerate(keys)}
        shut = {"glass_clear": st["shut"], "glass_tinted": st["shut"], "bld_glass_blind": "bld_blind", "bld_glass_bronze": "bld_glass_umber"}
        for k in keys:
            s = self.secs[k]
            if s.lods == "open":
                s.lods = [(CLEAR, ["full", "glass"], {}), (NEAR, ["full", "glass", "back"], shut), (MID, ["mid"], {}), (FAR, ["far"], {})]
            elif s.lods == "deck":                          # open garages: one sees far into them
                s.lods = [(DEEP, ["full"], {}), (MID, ["mid"], {}), (FAR, ["far"], {})]
            elif s.lods == "shut":
                s.lods = [(NEAR, ["full", "glass", "back"], shut), (MID, ["mid"], {}), (FAR, ["far"], {})]
            elif s.lods == "hi":
                s.lods = [(CLEAR, ["full", "glass"], {}), (170.0, ["full", "glass", "back"], shut), (MID + 100, ["mid"], {}), (FAR, ["far"], {})] if "glass" in s.groups else \
                    [(170.0, ["full"], {}), (MID + 100, ["mid"], {}), (FAR, ["far"], {})]
            elif s.lods == "roof":
                s.lods = [(150.0, ["full"], {}), (FAR, ["far"], {})]
            elif s.lods == "in":
                s.lods = [(FAR, ["in"], {})]
        part.sections = [self.secs[k] for k in keys]
        part.lights = [q[:14] + (float(order[q[14]]), q[15]) for q in part.lights]
        for d in part.doors:
            d["section"] = order[d["section"]]
        return part


def build(plan):
    """Shell of one building. A module heroes/<id>.py with build(b) takes over where it exists."""
    b = Builder(plan)
    name = plan.id if not plan.id[0].isdigit() else "b" + plan.id
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heroes", name + ".py")):
        importlib.import_module("heroes." + name).build(b)
    else:
        b.generic()
    return b.finish()
