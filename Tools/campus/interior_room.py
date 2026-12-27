"""Places things in one room: free wall stretches, overlap tests, door clearances, seat rows, light grids, loot spots."""
import copy
import math
import random
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_props as props
from interior_geom import TAG, fwd, orect, polygons, right, yaw_of, shrink

WALL = {"whiteboard_wall", "whiteboard_wall_notes", "screen_projector", "screen_projector_on", "screen_tv", "screen_tv_off", "mirror_wall", "extinguisher", "sign_exit_wall",
        "notice_board", "poster", "banner", "elevator_doors", "water_fountain"}


def is_wall(name):
    return name in WALL or name.startswith("poster_")


def obb(cx, cz, hw, hd, yaw, y0, y1):
    return (cx, cz, hw, hd, math.cos(yaw), math.sin(yaw), y0, y1, math.hypot(hw, hd))


def hit(a, b):
    """Do two upright boxes overlap?"""
    if a[6] >= b[7] - 0.005 or b[6] >= a[7] - 0.005:
        return False
    dx, dz = b[0] - a[0], b[1] - a[1]
    if dx * dx + dz * dz > (a[8] + b[8]) ** 2:
        return False
    c, s = a[4] * b[4] + a[5] * b[5], abs(a[4] * b[5] - a[5] * b[4])
    c = abs(c)
    e = 0.004
    if abs(dx * a[4] + dz * a[5]) > a[2] + b[2] * c + b[3] * s - e or abs(-dx * a[5] + dz * a[4]) > a[3] + b[2] * s + b[3] * c - e:
        return False
    return not (abs(dx * b[4] + dz * b[5]) > b[2] + a[2] * c + a[3] * s - e or abs(-dx * b[5] + dz * b[4]) > b[3] + a[2] * s + a[3] * c - e)


class Edge:
    """One straight stretch of wall seen from inside the room; s runs left to right."""

    def __init__(self, e):
        self.p, self.q, self.L, self.d, self.n, self.holes, self.kind, self.other, self.wall = \
            e["p"], e["q"], e["L"], e["d"], e["n"], e["holes"], e["kind"], e["other"], e["wall"]
        self.yaw = yaw_of(self.n)

    def at(self, s, off=0.0):
        return self.p + self.d * s + self.n * off

    @property
    def windows(self):
        return sum(h[1] - h[0] for h in self.holes if h[4] == "window")

    @property
    def door(self):
        return any(h[4] in ("door", "open", "link") for h in self.holes)

    def free(self, h0, h1, margin=0.0, low=False):
        """Stretches without a hole between the heights h0 and h1. Low things may stand in front of a window."""
        if self.kind not in ("wall", "outer"):
            return []
        x, out = margin, []
        way, side = ("door", "open", "link", "lift"), dict(door=0.2, open=0.2, link=0.2, lift=0.42)
        for a, b in sorted((h[0] - side.get(h[4], 0.03), h[1] + side.get(h[4], 0.03))
                           for h in self.holes if h[2] < h1 and h[3] > h0 and (h[4] in way or not low)) + [(self.L - margin, 1e9)]:
            if a - x > 0.05:
                out.append((x, a))
            x = max(x, b)
        return out


class Room:
    def __init__(self, fl, s):
        self.fl, self.s, self.B = fl, s, fl.b
        self.key = s.section or fl.level
        self.y = fl.y - s.opts.get("drop", 0.0)
        self.h = s.top - self.y
        self.net = s.net
        shapely.prepare(self.net)
        self.area = self.net.area
        self.E = [Edge(e) for ring in fl.edges.get(id(s), ()) for e in ring if e["L"] > 0.02]
        c = self.net.representative_point()
        self.rnd = random.Random(zlib.crc32(f"{self.B.plan.id} {fl.level} {c.x:.1f} {c.y:.1f}".encode()))
        self.occ, self.ids, self.keep, self.doors, self.reach = [], [], [], [], None
        for e in self.E:
            for a, b, y0, y1, kind in e.holes:
                if kind in ("door", "open", "link", "lift") and y0 < 0.3 and y1 > 1.8:
                    p = e.at((a + b) / 2)
                    if kind == "lift":                       # nothing stands in front of a lift
                        self.keep.append(obb(*(p + e.n * 0.95), 0.95, 1.0, e.yaw, 0, 2.3))
                    self.doors.append((p, e.n, b - a, e))
                    self.keep.append(obb(*(p + e.n * 0.62), (b - a) / 2 + 0.12, 0.66, e.yaw, 0, 1.95))
        ax = s.opts.get("axis")
        if ax is None:
            e = max(self.E, key=lambda e: e.L)
            ax = (e.d, e.n)
        self.d, self.n = np.asarray(ax[0], float), np.asarray(ax[1], float)
        self.fit()

    def fit(self):
        c = shapely.get_coordinates(self.net)
        u, v = c @ self.d, c @ self.n
        self.u0, self.u1, self.v0, self.v1 = u.min(), u.max(), v.min(), v.max()
        self.W, self.D = self.u1 - self.u0, self.v1 - self.v0
        self.plain = self.net.area > 0.999 * self.net.convex_hull.area      # no column and no inward corner

    def uv(self, u, v):
        return self.d * u + self.n * v

    def sub(self, g, axis=None):
        """The part of the room inside the polygon g, as a room of its own that shares everything placed so far.
        axis: direction of its long side in degrees (clockwise from +x in plan) or None for the longest side of g."""
        r = copy.copy(self)
        p = polygons(shapely.intersection(self.net, g, grid_size=1e-3))
        if not p:
            return None
        r.net = max(p, key=lambda q: q.area)
        shapely.prepare(r.net)
        r.area, r.E, wide = r.net.area, [], shapely.buffer(r.net, 0.2, join_style="mitre")
        for e in self.E:
            c = shapely.get_coordinates(shapely.intersection(LineString([e.p, e.q]), wide))
            if len(c) < 2:
                continue
            s = (c - e.p) @ e.d
            a, b = max(float(s.min()), 0.0), min(float(s.max()), e.L)
            if b - a > 0.05:
                k = copy.copy(e)
                k.p, k.q, k.L = e.at(a), e.at(b), b - a
                k.holes = [(h[0] - a, h[1] - a, *h[2:]) for h in e.holes if h[1] > a + 0.01 and h[0] < b - 0.01]
                r.E.append(k)
        r.doors = [d for d in self.doors if wide.covers(Point(d[0]))]
        if axis is None:
            c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(r.net))
            i = int(np.argmax(np.hypot(*np.diff(c, axis=0).T)))
            v = (c[i + 1] - c[i]) / np.hypot(*(c[i + 1] - c[i]))
            r.d = v if v[0] > 1e-6 or (abs(v[0]) <= 1e-6 and v[1] > 0) else -v
        else:
            r.d = np.array([math.cos(math.radians(axis)), math.sin(math.radians(axis))])
        r.n = np.array([-r.d[1], r.d[0]])
        r.fit()
        r.rnd = random.Random(self.rnd.random())
        return r

    # -- placing ------------------------------------------------------------------------------------------------------
    def box(self, name, p, yaw, y=0.0, pad=0.0):
        m = props.meta(name)
        if m:
            a, b = m["bounds"]["min"], m["bounds"]["max"]
        else:
            w, d, h = props.size(name)
            a, b = (-w / 2, 0, -d / 2), (w / 2, h, d / 2)
        z0, z1 = a[2], b[2]
        if is_wall(name):
            z0 = min(z0, -0.3)
        r, f = right(yaw), fwd(yaw)
        c = np.asarray(p, float) + r * (a[0] + b[0]) / 2 - f * (z0 + z1) / 2
        return obb(c[0], c[1], (b[0] - a[0]) / 2 + pad, (z1 - z0) / 2 + pad, yaw, y + a[1], y + b[1])

    def free(self, b, doors=True, inside=True):
        if inside:
            cx, cz, hw, hd, c, s = b[:6]
            hw, hd = hw - 0.012, hd - 0.012
            X = np.array([cx + c * i * hw - s * j * hd for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0))])
            Z = np.array([cz + s * i * hw + c * j * hd for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0))])
            if not shapely.contains_xy(self.net, X, Z).all():
                return False
            if not self.plain and not self.net.covers(Polygon(list(zip(X[:4], Z[:4])))):
                return False                                                 # a column or a corner of the wall stands inside
        for o in self.occ:
            if hit(b, o):
                return False
        if doors:
            for o in self.keep:
                if hit(b, o):
                    return False
        return True

    def put(self, name, p, yaw=0.0, y=0.0, pad=0.0, check=True, doors=True, solid=True):
        """Places a prop with its pivot at plan point p. Returns False when it does not fit."""
        name = props.pick(name)
        b = self.box(name, p, yaw, y, pad)
        if check and not self.free(b, doors):
            o = next((o for o in reversed(self.occ) if hit(b, o)), None) if name.startswith("chair") else None
            t = math.remainder(yaw - math.atan2(o[5], o[4]), math.pi / 2) if o is not None else 9.0
            for k in (0.6, 1.0) if abs(t) < 0.65 else ():                    # a chair that was turned too far for its desk is turned back
                b = self.box(name, p, yaw - t * k, y, pad)
                if self.free(b, doors):
                    yaw -= t * k
                    break
            else:
                return False
        if solid:
            self.take(b, len(self.B.inst))
        self.B.prop(name, p[0], p[1], yaw, self.y + y, self.key)
        return True

    def take(self, b, i=None):
        self.occ.append(b)
        self.ids.append(i)

    def stand(self, e, name, s, gap=0.02, turn=0.0, **kw):
        """Puts a prop with its back to the wall e at the distance s along it."""
        name = props.pick(name)
        m = props.meta(name)
        if is_wall(name) and kw.get("check", True):
            w, _, h = props.size(name)
            h0 = m["bounds"]["min"][1] if m else 0.9
            if not any(a - 0.01 <= s - w / 2 and s + w / 2 <= b + 0.01 for a, b in e.free(h0, h0 + h)):
                return False
        back = 0.0 if is_wall(name) else (m["bounds"]["max"][2] if m else props.size(name)[1] / 2) + gap
        p = e.at(s, back + (0.004 if is_wall(name) else 0))
        if self.B.words and kw.get("check", True):
            b = self.box(name, p, e.yaw + turn, self.y + kw.get("y", 0.0))
            if any(hit(b, o) for o in self.B.words):
                return False                                                 # it would hide what is written there
        return self.put(name, p, e.yaw + turn, **kw)

    def put_box(self, p, w, d, yaw, h, pad=0.0):
        """Reserves a block of floor for something built on the spot."""
        b = obb(p[0], p[1], w / 2 + pad, d / 2 + pad, yaw, 0, h)
        if not self.free(b):
            return False
        self.take(b)
        return True

    def take_poly(self, g, h=1.1, step=0.5):
        """Marks a strip or any other shape as occupied, as a row of small blocks."""
        x0, z0, x1, z1 = g.bounds
        for x in np.arange(x0 + step / 2, x1 + step / 2, step):
            for z in np.arange(z0 + step / 2, z1 + step / 2, step):
                q = shapely.intersection(g, Polygon([(x - step / 2, z - step / 2), (x + step / 2, z - step / 2), (x + step / 2, z + step / 2), (x - step / 2, z + step / 2)]))
                if q.area > 0.01:
                    a, b, c, d = q.bounds
                    self.take(obb((a + c) / 2, (b + d) / 2, (c - a) / 2, (d - b) / 2, 0, 0, h))

    def reserve(self, p, w, d, yaw, h=1.95):
        self.take(obb(p[0], p[1], w / 2, d / 2, yaw, 0, h))

    def clear(self, p, w, d, yaw=0.0, h=1.9):
        """Keeps a stretch of floor free."""
        self.keep.append(obb(p[0], p[1], w / 2, d / 2, yaw, 0, h))

    # -- walls --------------------------------------------------------------------------------------------------------
    def walls(self, minL=0.6, kinds=("wall", "outer")):
        return [e for e in self.E if e.kind in kinds and e.L >= minL]

    def spots(self, w, h0=0.0, h1=1.9, margin=0.05, walls=None, low=False):
        """(edge, s0, s1) for all free stretches at least w wide."""
        return [(e, a, b) for e in (self.walls() if walls is None else walls) for a, b in e.free(h0, h1, margin, low) if b - a >= w]

    def on_wall(self, name, walls=None, n=1, near=None, far=None, jitter=True, low=False, tries=14, **kw):
        """Puts n props somewhere along the walls. near / far: plan points to prefer or avoid."""
        name = props.pick(name)
        w, d, h = props.size(name)
        m = props.meta(name)
        h0 = m["bounds"]["min"][1] if m else 0.0
        if is_wall(name) and not m:
            h0 = 0.9
        low = low or (h < 0.95 and not is_wall(name))             # a poster hangs, it does not stand in front of a window
        h += max(h0, 0.0)
        done = 0
        for _ in range(n):
            cand = []
            for e, a, b in self.spots(w + 0.04, h0, h, 0.05, walls, low):
                for s in np.arange(a + w / 2 + 0.02, b - w / 2, max(0.25, (b - a) / 12)):
                    p = e.at(s)
                    k = self.rnd.random() * (1.5 if jitter else 0.01)
                    if near is not None:
                        k += float(np.hypot(*(p - near)))
                    if far is not None:
                        k -= float(np.hypot(*(p - far)))
                    cand.append((k, len(cand), e, s))
            cand.sort(key=lambda c: c[:2])
            for _, _, e, s in cand[:tries]:
                if self.stand(e, name, s, **kw):
                    done += 1
                    break
        return done

    def line(self, e, name, a, b, step=None, gap=0.02, limit=99, center=True, turn=0.0):
        """Row of equal props along a wall between a and b."""
        w = props.size(props.pick(name))[0]
        step = step or w + 0.02
        n = min(int((b - a - w) / step + 1e-6) + 1, limit)
        if n < 1:
            return 0
        x = a + w / 2 + ((b - a - w - (n - 1) * step) / 2 if center else 0)
        return sum(self.stand(e, name, x + i * step, gap, turn) for i in range(n))

    def far_corner(self):
        """Point of the room that is farthest from its doors."""
        if not self.doors:
            return np.array(self.net.centroid.coords[0])
        c = shapely.get_coordinates(self.net)
        return max(c, key=lambda p: min(np.hypot(*(p - d[0])) for d in self.doors))

    def door_point(self):
        return self.doors[0][0] if self.doors else np.array(self.net.centroid.coords[0])

    # -- meshes -------------------------------------------------------------------------------------------------------
    @property
    def mesh(self):
        return self.B.mesh(self.key)

    def solid_box(self, mat, p, y0, y1, w, d, yaw=0.0, tag=None, collide=True, skip="b", mark=True):
        """Custom box; heights above the floor."""
        from interior_geom import tag_of
        self.mesh.box(mat, p[0], p[1], self.y + y0, self.y + y1, w, d, yaw, skip)
        if collide:
            self.B.col.box(p[0], p[1], self.y + y0, self.y + y1, w, d, yaw, tag_of(mat) if tag is None else tag)
        if mark:
            self.take(obb(p[0], p[1], w / 2, d / 2, yaw, y0, y1))

    # -- light --------------------------------------------------------------------------------------------------------
    def panel_at(self, p, yaw):
        """(turn, share of the length) at which a ceiling panel stays clear of all walls, or None."""
        for a, k in ((yaw, 1.0), (yaw + math.pi / 2, 1.0), (yaw, 0.5)):
            if self.net.covers(orect(p[0], p[1], 0.62, 1.2 * k + 0.02, a)):
                return a, k
        return None

    def fixture(self, p, kind="panel", yaw=0.0, k=None, color=None, y=None):
        """One lamp: prop plus light. yaw turns the long side (0 = along x for strips, along z for panels)."""
        B, top = self.B, (self.s.top if y is None else y)
        long = 1.0
        if kind == "panel":
            kind, (yaw, long) = ("panel", self.panel_at(p, yaw)) if self.panel_at(p, yaw) else ("globe", (yaw, 1.0))
        dim = self.s.dim
        c = color or self.s.opts.get("light_color")
        if kind == "panel":
            B.prop("light_panel", p[0], p[1], yaw, top - 0.002, self.key, 1.0, 1.0, long)
            if dim > 0.02:
                B.light(p[0], top - 0.05, p[1], self.key, (k or 5.0) * dim, 10.0, c, (0.58, 1.18 * long), yaw=yaw)
        elif kind == "strip":
            B.prop("light_strip", p[0], p[1], yaw, top, self.key)
            if top < self.s.top - 0.05:
                for t in (-0.6, 0.6):
                    q = np.asarray(p) + right(yaw) * t
                    self.mesh.tube("metal_grey", (q[0], top - 0.01, q[1]), (q[0], self.s.top, q[1]), 0.006, 3)
            if dim > 0.02:
                B.light(p[0], top - 0.1, p[1], self.key, (k or 4.6) * dim, 10.0, c, (1.45, 0.1), yaw=yaw)
        else:
            n = "light_pendant" if kind == "pendant" else "light_globe"
            drop = 0.78 if kind == "pendant" else 0.45
            B.prop(n, p[0], p[1], yaw, top, self.key)
            if dim > 0.02:
                B.light(p[0], top - drop - (0.2 if kind == "pendant" else 0), p[1], self.key, (k or 2.6) * dim, 7.0, c or (1.0, 0.86, 0.68), (0.25, 0.25), kind=0)

    def grid(self, kind, step_u=3.0, step_v=3.0, k=None, turn=False, y=None, color=None, margin=0.0):
        """Regular grid of lamps over the room."""
        nu, nv = max(1, round((self.W - margin) / step_u)), max(1, round((self.D - margin) / step_v))
        a = math.atan2(self.d[1], self.d[0])
        long_u = self.W > self.D
        yaw = a if kind == "strip" else a + (math.pi / 2 if long_u else 0)
        if kind == "strip" and not long_u:
            yaw += math.pi / 2
        if turn:
            yaw += math.pi / 2
        r = 0.75 if kind == "strip" else 0.62 if kind == "panel" else 0.25
        inner = shrink(self.net, 0.12)
        out = 0
        for i in range(nu):
            for j in range(nv):
                p = self.uv(self.u0 + self.W * (i + 0.5) / nu, self.v0 + self.D * (j + 0.5) / nv)
                f = right(yaw) if kind == "strip" else fwd(yaw)
                if inner.covers(LineString([p - f * r, p + f * r])) and (kind != "panel" or self.net.covers(orect(p[0], p[1], 0.62, 1.22, yaw))):
                    self.fixture(p, kind, yaw, k, color, y)
                    out += 1
        if not out:
            c = shapely.maximum_inscribed_circle(self.net, tolerance=0.2).coords[0]
            self.fixture(np.array(c), kind if self.area > 3 or kind != "strip" else "panel", yaw, k, color, y)
        return out

    # -- ways ---------------------------------------------------------------------------------------------------------
    def settle(self):
        """Takes out whatever blocks the way, so that every usable part can be reached from the doors. Leaves the result in `reach`."""
        base = shrink(self.net, 0.36, join_style="mitre")          # a little more than the capsule, like the raster of the check
        seeds = [p + n * 0.42 for p, n, _, _ in self.doors] + [e.at(e.L / 2, 0.4) for e in self.E if e.kind == "open" and e.L > 0.8]
        if base.is_empty or not seeds:
            self.reach = base
            return
        obs = {}
        for i, o in enumerate(self.occ):
            if o[6] < 1.75 and o[7] > 0.42:
                cx, cz, hw, hd, c, s = o[:6]
                hw, hd = hw + 0.36, hd + 0.36
                q = Polygon([(cx + c * a * hw - s * b * hd, cz + s * a * hw + c * b * hd) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                if q.intersects(base):
                    obs[i] = q
        gone, given = set(), set()
        for _ in range(40):
            free = polygons(shapely.difference(base, shapely.union_all(list(obs.values())))) if obs else polygons(base)
            hits = [[k for k, q in enumerate(seeds) if p.distance(Point(q)) < 0.3] for p in free]
            main = max(range(len(free)), key=lambda i: (len(hits[i]) > 0, free[i].area * (1 + len(hits[i]))), default=None)
            self.reach = shapely.union_all([p for p, h in zip(free, hits) if h] or free[:1]) if free else Polygon()
            # what still hangs apart: pieces with a door, large pieces, doors that open straight into furniture
            apart = [("p", i) for i, p in enumerate(free) if i != main and (hits[i] or (p.area > 0.7 and p.area > 0.03 * base.area))]
            apart += [("s", k) for k in range(len(seeds)) if not any(k in h for h in hits)]
            apart = [x for x in apart if (x[0], round(free[x[1]].area, 2) if x[0] == "p" else x[1]) not in given]
            if not apart:
                break
            way = self._way_out(apart[0], main, free, obs, seeds)
            if way is None:
                x = apart[0]
                given.add((x[0], round(free[x[1]].area, 2) if x[0] == "p" else x[1]))
                continue
            for i in way:
                gone.add(i)
                del obs[i]
                k = self.ids[i]
                if isinstance(k, tuple):
                    self.B.loot[k[1]] = None
                else:
                    self.B.inst[k] = None
        for i in sorted(gone, reverse=True):
            del self.occ[i], self.ids[i]

    def _way_out(self, start, main, free, obs, seeds):
        """Cheapest set of props to take away so that the piece or door `start` joins the main part of the room."""
        geo = {("p", i): p for i, p in enumerate(free)}
        geo.update({("o", i): p for i, p in obs.items()})
        if start[0] == "s":
            geo[start] = Point(seeds[start[1]]).buffer(0.3)
        goal = ("p", main) if main is not None else None
        keys = list(geo)
        g = np.array([geo[k] for k in keys])
        cost = [0.0 if k[0] != "o" else (0.15 + self.occ[k[1]][2] * self.occ[k[1]][3] * 4 if self.ids[k[1]] is not None else 1e9) for k in keys]
        s = keys.index(start)
        dist, prev, todo = {s: 0.0}, {}, set(range(len(keys)))
        while todo:
            i = min(todo, key=lambda k: dist.get(k, 1e18))
            if dist.get(i, 1e18) > 1e8:
                return None
            todo.discard(i)
            if keys[i] == goal or (goal is None and keys[i][0] == "p"):
                out = []
                while i != s:
                    if keys[i][0] == "o":
                        out.append(keys[i][1])
                    i = prev[i]
                return out
            near = shapely.distance(g, g[i]) < 0.02
            for j in np.nonzero(near)[0]:
                v = dist[i] + cost[j]
                if j in todo and v < dist.get(j, 1e18) and (keys[i][0] == "o" or keys[j][0] == "o"):   # two pieces that only touch are not joined
                    dist[j], prev[j] = v, i
        return None

    # -- loot ---------------------------------------------------------------------------------------------------------
    def loot(self, n):
        """n item spots on the floor, within reach and clear of furniture and doors."""
        inner = self.reach if self.reach is not None else shrink(self.net, 0.45)
        if inner.is_empty:
            return
        shapely.prepare(inner)
        x0, z0, x1, z1 = inner.bounds
        got = []
        for _ in range(n * 40):
            if len(got) >= n:
                break
            x, z = self.rnd.uniform(x0, x1), self.rnd.uniform(z0, z1)
            if not shapely.contains_xy(inner, x, z) or any((x - a) ** 2 + (z - b) ** 2 < 5.3 for a, b in got):
                continue
            if any(hit(obb(x, z, 0.2, 0.2, 0, 0, 1.0), o) for o in self.keep):
                continue
            got.append((x, z))
            self.B.drop(x, z, self.y, 0, self.rnd.uniform(-3.1, 3.1), self.key)

    def container(self, kind, e, s):
        """Loot container against a wall: bin, locker or vending machine."""
        name = {1: "bin_closed", 2: "locker_closed", 3: "vending"}[kind]
        m = props.meta(name)
        w, d, h = props.size(name)
        back = (m["bounds"]["max"][2] if m else d / 2) + 0.03
        p = e.at(s, back)
        b = self.box(name, p, e.yaw)
        if not self.free(b):
            return False
        self.take(b, ("loot", len(self.B.loot)))
        self.clear(e.at(s, back + d / 2 + 0.35), w, 0.7, e.yaw, 1.0)
        self.B.drop(p[0], p[1], self.y, kind, e.yaw, self.key)
        return True

    def containers(self, kind, n, walls=None, near=None):
        name = {1: "bin_closed", 2: "locker_closed", 3: "vending"}[kind]
        w = props.size(name)[0]
        done = 0
        cand = []
        for e, a, b in self.spots(w + 0.06, 0.0, 0.7 if kind == 1 else 1.85, 0.06, walls, kind == 1):
            for s in np.arange(a + w / 2 + 0.03, b - w / 2, w + 0.02):
                k = self.rnd.random() * 3 if kind != 2 else 0
                if near is not None:
                    k += float(np.hypot(*(e.at(s) - near)))
                cand.append((k, len(cand), e, s))
        cand.sort(key=lambda c: c[:2])
        for _, _, e, s in cand:
            if done >= n:
                break
            done += self.container(kind, e, s)
        return done
