"""Turns corridor lines into complete storeys: links to doors, stairs and lifts, lobbies, and the rooms along the corridors.

A storey is drawn in this order: corridors (`corridor`), open zones (`zone`), `connect_all`, then `rooms` which cuts what is left
over into rooms. Cuts run at right angles to the corridor and meet the facade at a pier or a mullion, never in a window.
"""
import heapq
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_uses as uses
from interior_geom import clean, fwd, multi, polygons, right, shrink
from interior_model import CIRCULATION
from interior_stairs import SHAFT, Shaft, lift_landings, lifts


def stretch(g, o):
    """Longest straight stretch that the borders of two areas share."""
    x = shapely.intersection(g.boundary, o.boundary, grid_size=1e-3)
    x = shapely.line_merge(x) if x.geom_type == "MultiLineString" else x
    return max((float(np.hypot(*(q[1:] - q[:-1]).T).max()) for q in (shapely.get_coordinates(l) for l in shapely.get_parts(x)) if len(q) > 1), default=0.0)


def bar(a, b, w):
    """Rectangle around the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
    n = np.array([-d[1], d[0]]) * w / 2
    return Polygon([a - n, b - n, b + n, a + n])


def turn(a, b, c):
    """Cross product of the steps a-b and b-c."""
    return float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))


class Spec:
    """A wanted room: type, target area, allowed widths, and what is passed on to the space."""

    def __init__(self, type, area=60, lo=3.0, hi=12.0, name="", num="", at=None, w=None, **kw):
        self.type, self.area, self.lo, self.hi, self.name, self.num, self.at, self.w, self.kw = type, area, lo, hi, name, num, at, w, kw

    def width(self, depth):
        return self.w or min(max(self.area / max(depth, 1), self.lo), self.hi)

    def copy(self, **kw):
        s = Spec(self.type, self.area, self.lo, self.hi, self.name, self.num, self.at, self.w, **self.kw)
        for k, v in kw.items():
            if hasattr(s, k):
                setattr(s, k, v)
            else:
                s.kw[k] = v
        return s


class Cell:
    """Part of the leftover area that belongs to one side of one corridor segment."""

    def __init__(self, poly, a, d, n, h):
        self.poly, self.a, self.d, self.n, self.h = poly, a, d, n, h
        c = shapely.get_coordinates(poly) - a
        s, t = c @ d, c @ n
        self.s0, self.s1, self.t0, self.t1 = s.min(), s.max(), t.min(), t.max()
        self.L = self.s1 - self.s0
        self.depth = poly.area / max(self.L, 0.1)

    def mid(self):
        return self.a + self.d * (self.s0 + self.s1) / 2 + self.n * (self.t0 + self.t1) / 2


class Layout:
    def __init__(self, B, fl, depth=13.0):
        self.B, self.fl, self.depth = B, fl, depth
        self.segs, self.circ, self.zones, self.made = [], [], [], []
        lv = fl.level
        self.shafts = [Shaft(B, c) for c in B.cores if lv in c.floors]
        self.core_poly = shapely.union_all([s.gross() for s in self.shafts]) if self.shafts else Polygon()
        self.main = None
        glass = [LineString([a, b]) for a, b, *_ in fl.windows]
        self.glass = shapely.union_all(glass) if glass else None
        self.mullions = self._mullions()

    def _mullions(self):
        w = [(np.asarray(a), np.asarray(b)) for a, b, *_ in self.fl.windows]
        if not w:
            return np.zeros((0, 2))
        P = np.array([p for ab in w for p in ab])
        idx = np.repeat(np.arange(len(w)), 2)
        d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        i, j = np.nonzero((d > 0.03) & (d < 0.17) & (idx[:, None] < idx[None]))
        return (P[i] + P[j]) / 2

    # -- circulation --------------------------------------------------------------------------------------------------
    def corridor(self, *pts, w=2.2, type="corridor", name="Corridor", main=True, depth=None, **kw):
        g = LineString(pts).buffer(w / 2, cap_style="flat", join_style="mitre", mitre_limit=3)
        self.circ.append((g, type, name, kw))
        if main:
            P = [np.array(p, float) for p in pts]
            D = [(b - a) / np.hypot(*(b - a)) for a, b in zip(P, P[1:])]
            for i, (a, b) in enumerate(zip(P, P[1:])):
                lim = []                     # at a gentle bend the rooms of both stretches meet on the bisector
                if i > 0 and D[i] @ D[i - 1] > 0.6:
                    lim.append((a, D[i] + D[i - 1]))
                if i < len(D) - 1 and D[i] @ D[i + 1] > 0.6:
                    lim.append((b, -D[i] - D[i + 1]))
                self.segs.append((a, b, w / 2, depth, lim))
        return g

    def zone(self, poly, type="lobby", name="Lobby", **kw):
        """Open area that counts as circulation."""
        self.zones.append((poly, type, name, kw))
        return poly

    def area(self):
        return shapely.union_all([c[0] for c in self.circ] + [z[0] for z in self.zones], grid_size=1e-3)

    def connect(self, p, d, w, reach=26.0, leg=None):
        """Shortest straight or L-shaped passage from p in direction d to the circulation that is there already. The first stretch is w wide,
        the one after the bend `leg`."""
        U = self.area()
        ok = shapely.buffer(self.fl.outline, 0.06, join_style="mitre")
        r = np.array([-d[1], d[0]])
        leg = leg or min(w, 2.2)

        def hit(a, dd, w):
            t = 0.0
            for e in (-1, 0, 1):
                q = a + np.array([-dd[1], dd[0]]) * e * (w / 2 - 0.06)
                g = shapely.intersection(LineString([q, q + dd * reach]), U)
                if g.is_empty:
                    return None
                t = max(t, float(((shapely.get_coordinates(g) - q) @ dd).min()))
            return t

        def valid(g):
            return shapely.difference(g, ok).area < 0.03 * g.area + 0.02 and shapely.intersection(g, self.core_poly).area < 0.05
        best = None
        t = hit(p, d, w)
        if t is not None:
            if t < 0.01:
                return None
            g = bar(p, p + d * (t + 0.05), w)
            if valid(g):
                best = (t, g)
        for u in np.arange(leg / 2 - 0.01, 14, 0.4):
            if best is not None and u > best[0]:
                break
            c = p + d * u
            for s in (1, -1):
                t = hit(c, r * s, leg)
                if t is None or (best is not None and u + t + 1.5 >= best[0]):
                    continue
                g = shapely.union_all([bar(p, c + d * leg / 2, w), bar(c - r * s * w / 2, c + r * s * (t + 0.05), leg)])
                if valid(g):
                    best = (u + t + 1.5, g)
        return best[1] if best else None

    def route(self, p, d, w, front=None, step=0.4, bend=5.0):
        """Way around corners when neither a straight nor an L-shaped passage fits: cheapest path on a grid along d, few bends.
        `front` is the width of the first stretch (a stair front or a double door)."""
        U = self.area()
        if U.is_empty:
            return None
        d = np.asarray(d, float)
        r = np.array([-d[1], d[0]])
        room = shapely.buffer(shapely.difference(self.fl.outline, self.core_poly), -(w / 2 - 0.04), join_style="mitre")
        x0, z0, x1, z1 = self.fl.outline.bounds
        n = int((x1 - x0 + z1 - z0) / step) + 2
        i, j = np.meshgrid(np.arange(-3, n), np.arange(-n, n + 1), indexing="ij")
        X, Z = p[0] + (i * d[0] + j * r[0]) * step, p[1] + (i * d[1] + j * r[1]) * step
        ok, goal = shapely.contains_xy(room, X, Z), shapely.contains_xy(shapely.buffer(U, 0.02), X, Z)
        # the first stretch leads straight out of the door
        k0 = next((k for k in range(1, 9) if ok[k + 3, n]), None)
        if k0 is None:
            return None
        start = (k0 + 3, n, 0)
        moves = ((1, 0), (0, 1), (-1, 0), (0, -1))
        cost, prev, heap, end = {start: 0.0}, {}, [(0.0, start)], None
        while heap:
            c, s = heapq.heappop(heap)
            if c > cost[s] + 1e-9:
                continue
            a, b, m = s
            if goal[a, b]:
                end = s
                break
            for t, (da, db) in enumerate(moves):
                q = (a + da, b + db, t)
                if (t + 2) % 4 == m or not (0 <= q[0] < ok.shape[0] and 0 <= q[1] < ok.shape[1]) or not (ok[q[0], q[1]] or goal[q[0], q[1]]):
                    continue
                v = c + 1 + (bend if t != m else 0)
                if v < cost.get(q, 1e18):
                    cost[q], prev[q] = v, s
                    heapq.heappush(heap, (v, q))
        if end is None:
            return None
        way = [end]
        while way[-1] in prev:
            way.append(prev[way[-1]])
        P = [np.array([X[a, b], Z[a, b]]) for a, b, _ in way[::-1]]
        Q = [np.asarray(p, float)] + [P[k] for k in range(len(P)) if k == len(P) - 1 or k == 0 or abs(turn(P[k - 1], P[k], P[k + 1])) > 1e-6]
        g = [LineString([a - (b - a) / max(np.hypot(*(b - a)), 1e-9) * (w / 2 if t else 0), b + (b - a) / max(np.hypot(*(b - a)), 1e-9) * (w / 2 if t < len(Q) - 2 else 0.05)]).buffer(w / 2, cap_style="flat")
             for t, (a, b) in enumerate(zip(Q, Q[1:])) if np.hypot(*(b - a)) > 1e-6]
        if front and front > w:
            g.append(bar(p, p + d * w, front))
        g = shapely.intersection(shapely.union_all(g, grid_size=1e-3), shapely.difference(self.fl.outline.buffer(0.05, join_style="mitre"), self.core_poly))
        g = [q for q in polygons(g) if q.area > 0.3]
        return max(g, key=lambda q: q.area) if g else None

    def link(self, p, d, widths, front=None):
        """Best passage for a door or a shaft: straight or L-shaped if possible, otherwise around the corners."""
        for w in widths:
            k = self.connect(p, d, w)
            if k is not None:
                return k
        for w in (2.0, 1.6, 1.3):
            k = self.route(p, d, w, front)
            if k is not None:
                return k
        return None

    def lost(self, p):
        self.fl.problems.append(f"no way from {np.round(p, 1)} to a corridor")

    def connect_all(self, lobby=3.0, lobby_name=None, stub_w=2.2):
        """Links every shaft, entrance and passage to the corridors. Main entrances get a lobby `lobby` metres wider each side."""
        fl, B = self.fl, self.B
        groups = {}
        for e in B.entries:
            if e["level"] == fl.level:
                groups.setdefault((e["group"], round(e["yaw"], 1)), []).append(e)
        for (g, _), es in sorted(groups.items(), key=lambda kv: not kv[1][0]["main"]):
            d = fwd(es[0]["yaw"])
            r = right(es[0]["yaw"])
            P = np.array([e["p"] for e in es])
            s = (P - P[0]) @ r
            hw = max(e["width"] for e in es) / 2 + 0.35
            c = P[0] + r * (s.min() + s.max()) / 2
            w = max(s.max() - s.min() + 2 * hw, stub_w)
            main = es[0]["main"] and g >= 0
            grow = lobby if main and fl.level == 1 else 0
            u = self.area()
            front = bar(c + d * 0.05, c + d * 1.4, w)
            if shapely.intersection(front, u).area > 0.9 * front.area:
                continue
            k = self.link(c - d * 0.02, d, (w, 2.2) if w > 2.3 else (w,), min(w, 3.0))
            if k is None:
                self.lost(c)
                continue
            if grow:
                t = float(((shapely.get_coordinates(k) - c) @ d).max())
                wide = Polygon([c - r * (w / 2 + grow) - d * 0.02, c + r * (w / 2 + grow) - d * 0.02, c + r * (w / 2 + grow) + d * t, c - r * (w / 2 + grow) + d * t])
                z = shapely.difference(shapely.intersection(wide, fl.outline), self.core_poly.buffer(0.02))
                z = [p for p in clean(z) if p.distance(Point(c + d * 0.5)) < 0.05]
                k = shapely.union_all([k] + z)
                self.zone(k, "lobby", lobby_name or "Lobby", opts={"entry": True})
            else:
                self.circ.append((k, "vestibule" if not main else "lobby", "Entrance" if g >= 0 else "Roof Terrace Door", {}))
        for a, b, y0, y1, kind in fl.windows:
            if kind != "link":
                continue
            a, b = np.asarray(a), np.asarray(b)
            c, L = (a + b) / 2, np.hypot(*(b - a))
            n = np.array([-(b - a)[1], (b - a)[0]]) / L
            if not fl.outline.contains(Point(c + n * 0.3)):
                n = -n
            k = self.link(c - n * 0.02, n, (max(L + 0.3, 2.0),))
            if k is not None:
                self.circ.append((k, "corridor", "Link", {}))
            elif shapely.distance(self.area(), Point(c)) > 0.3:
                self.lost(c)
        done = []
        for i, sh in enumerate(self.shafts):
            if i in done:
                continue
            grp = [i]
            if sh.core.kind == "elevator":
                for j, o in enumerate(self.shafts):
                    if j != i and o.core.kind == "elevator" and j not in done and abs(math.sin(o.yaw - sh.yaw)) < 0.1 and np.hypot(*(o.c - sh.c)) < 8 \
                            and abs((o.c - sh.c) @ sh.f) < 0.6:
                        grp.append(j)
            done += grp
            u0 = min(-self.shafts[j].w / 2 + (self.shafts[j].c - sh.c) @ sh.r for j in grp) - SHAFT / 2
            u1 = max(self.shafts[j].w / 2 + (self.shafts[j].c - sh.c) @ sh.r for j in grp) + SHAFT / 2
            p = sh.P((u0 + u1) / 2, -SHAFT / 2)
            u = self.area()
            w = u1 - u0
            front, near = (bar(p, p - sh.f * t, min(w, 1.4) if sh.core.kind == "stair" else w) for t in (1.5, 0.2))
            if shapely.intersection(front, u).area > 0.9 * front.area and shapely.intersection(near, u).area > 0.99 * near.area:
                continue
            k = self.link(p, -sh.f, (max(w, 1.9), 2.0) if w > 2.3 else (max(w, 1.9),), w)
            if k is not None:
                self.circ.append((k, "corridor", "Corridor", {}))
            elif shapely.intersection(near, u).area < 0.5 * near.area:
                self.lost(p)

    def paint(self):
        """Puts corridors and open zones into the storey. Everything open is one group."""
        fl = self.fl
        kinds = {}
        for g, t, n, kw in self.circ:
            kinds.setdefault((t, n), []).append((g, kw))
        for (t, n), gs in kinds.items():
            u = shapely.union_all([g for g, _ in gs], grid_size=1e-3)
            for p in polygons(u):
                fl.add(p, t, n, group="circ", **gs[0][1])
        for g, t, n, kw in self.zones:
            for p in polygons(g):
                fl.add(p, t, n, **{"group": "circ", **kw})

    # -- rooms --------------------------------------------------------------------------------------------------------
    def leftover(self):
        fl = self.fl
        taken = [self.area(), self.core_poly] + [s.poly for s in self.made]
        return clean(shapely.difference(fl.outline, shapely.union_all(taken, grid_size=1e-3), grid_size=1e-3), min_area=0.05)

    def pockets(self, w=2.5):
        """Separates the narrow gaps, such as those behind a stair, so that no room wraps around them."""
        out, U = [], multi(self.leftover())
        core = shapely.buffer(self.core_poly, 0.05, join_style="mitre")
        wide = shapely.buffer(shapely.buffer(U, -w / 2, join_style="mitre"), w / 2 + 0.01, join_style="mitre")
        for p in clean(shapely.difference(U, wide, grid_size=1e-3), min_area=1.2):
            if p.intersects(core) and shapely.intersection(p.boundary, core).length > 1.2:
                out.append(p)
        return out

    def cells(self, order=None):
        U = multi(self.leftover())
        out = []
        segs = order or sorted(self.segs, key=lambda s: -np.hypot(*(s[1] - s[0])))
        for a, b, h, depth, lim in segs:
            L = np.hypot(*(b - a))
            d = (b - a) / L
            n = np.array([-d[1], d[0]])
            for i, nn in enumerate((n, -n)):
                D = depth[i] if isinstance(depth, (tuple, list)) else depth or self.depth
                if not D:
                    continue
                E = D
                st = Polygon([a - d * E + nn * (h - 0.02), b + d * E + nn * (h - 0.02), b + d * E + nn * (h + D), a - d * E + nn * (h + D)])
                for p0, m in lim:
                    m = m / np.hypot(*m)
                    r = np.array([-m[1], m[0]]) * 99
                    st = multi(polygons(shapely.intersection(st, Polygon([p0 - r, p0 + r, p0 + r + m * 99, p0 - r + m * 99]))))
                edge = shapely.buffer(LineString([a + nn * h, b + nn * h]), 0.04, cap_style="flat")
                for p in clean(shapely.intersection(U, st, grid_size=1e-3)):
                    if shapely.intersection(p.boundary, edge).length > 1.0:
                        out.append(Cell(p, a, d, nn, h))
                        U = multi(polygons(shapely.difference(U, p, grid_size=1e-3)))
        return out, clean(U, min_area=0.4)

    def cuts(self, poly, a, d, lo, hi):
        """Allowed positions of a cut across d, with a cost for each."""
        s = np.arange(lo, hi + 1e-6, 0.1)
        extra = [(self.mullions - a) @ d] if len(self.mullions) else []
        vert = shapely.get_coordinates(self.fl.outline)
        extra.append((vert - a) @ d)
        e = np.concatenate(extra)
        s = np.unique(np.round(np.concatenate([s, e[(e > lo) & (e < hi)]]), 4))
        n = np.array([-d[1], d[0]])
        t = (shapely.get_coordinates(poly) - a) @ n
        p = a + s[:, None] * d + n * (t.min() - 0.5)
        q = a + s[:, None] * d + n * (t.max() + 0.5)
        g = shapely.intersection(shapely.linestrings(np.stack([p, q], 1)), poly)
        c, i = shapely.get_coordinates(g, return_index=True)
        cost = np.zeros(len(s))
        if len(c):
            pts = shapely.points(c)
            on = shapely.distance(self.fl.outline.boundary, pts) < 0.02
            if self.glass is not None:
                near = shapely.distance(self.glass, pts)
                m = np.full(len(c), 9.0)
                if len(self.mullions):
                    m = np.hypot(c[:, None, 0] - self.mullions[None, :, 0], c[:, None, 1] - self.mullions[None, :, 1]).min(1)
                bad = on & (near < 0.085) & (m > 0.02)
                np.add.at(cost, i[bad], 200.0)
            dv = np.hypot(c[:, None, 0] - vert[None, :, 0], c[:, None, 1] - vert[None, :, 1]).min(1)
            np.add.at(cost, i[on & (dv > 0.02) & (dv < 0.6)], 1.2)
            core = shapely.distance(self.core_poly.boundary, pts) if not self.core_poly.is_empty else np.full(len(c), 9.0)
            np.add.at(cost, i[(core < 0.02)], 0.3)
        return s, cost

    def slice(self, poly, a, d, specs, depth=None):
        """Cuts poly across d into rooms for the specs, in order. Returns [(polygon, spec)]."""
        c = (shapely.get_coordinates(poly) - a) @ d
        s0, s1 = c.min(), c.max()
        L = s1 - s0
        depth = depth or poly.area / max(L, 0.1)
        specs = list(specs)
        w = np.array([s.width(depth) for s in specs])
        while len(specs) > 1 and w.sum() - w[-1] * 0.55 > L:
            specs.pop()
            w = w[:-1]
        w = w * L / w.sum()
        if len(specs) == 1:
            return [(poly, specs[0])]
        pos, cost = self.cuts(poly, a, d, s0 + 0.6, s1 - 0.6)
        ideal = s0 + np.cumsum(w)[:-1]
        prev_p, prev_c, back = np.array([s0]), np.array([0.0]), []
        for k, x in enumerate(ideal):
            win = 2.6 if w[k] > 5 else 1.7
            m = np.abs(pos - x) < win
            if not m.any():
                m = np.abs(pos - x) <= np.abs(pos - x).min() + 1e-6
            P, C = pos[m], cost[m]
            dw = P[None, :] - prev_p[:, None]
            J = prev_c[:, None] + ((dw - w[k]) / (0.3 * w[k])) ** 2 + np.where(dw < min(specs[k].lo, w[k]) * 0.82, 40 + 50 * np.maximum(0, w[k] - dw), 0)
            j = J.argmin(0)
            back.append((P, j))
            prev_p, prev_c = P, J[j, np.arange(len(P))] + C
        dw = s1 - prev_p
        end = prev_c + ((dw - w[-1]) / (0.3 * w[-1])) ** 2 + np.where(dw < min(specs[-1].lo, w[-1]) * 0.82, 60, 0)
        j = int(end.argmin())
        cutsAt = []
        for P, jj in reversed(back):
            cutsAt.append(P[j])
            j = jj[j]
        cutsAt = [s0 - 1] + cutsAt[::-1] + [s1 + 1]
        n = np.array([-d[1], d[0]])
        t = (shapely.get_coordinates(poly) - a) @ n
        out = []
        for i, sp in enumerate(specs):
            u, v = cutsAt[i], cutsAt[i + 1]
            if v - u < 0.05:
                continue
            q = Polygon([a + d * u + n * (t.min() - 1), a + d * v + n * (t.min() - 1), a + d * v + n * (t.max() + 1), a + d * u + n * (t.max() + 1)])
            g = clean(shapely.intersection(poly, q, grid_size=1e-3))
            if g:
                g.sort(key=lambda p: -p.area)
                out.append((g[0], sp))
                out += [(p, Spec("storage", name="Closet", opts={"closet": True})) for p in g[1:] if p.area > 0.3]
        return out

    def sequence(self, cell, fill, must=()):
        """Rooms for one cell: the wanted ones near their places, the filler pattern around them."""
        D, seq, cur = cell.depth, [], cell.s0
        must = sorted(must, key=lambda m: m._s)

        def pad(until):
            nonlocal cur
            while until - cur > 1.8:
                f = fill(cell, until - cur)
                if f is None:
                    break
                w = f.width(D)
                if w > (until - cur) * 1.45 and seq and until < cell.s1 - 0.1:
                    break
                seq.append(f)
                cur += w
        for m in must:
            w = m.width(D)
            pad(m._s - w / 2)
            seq.append(m)
            cur += w
        pad(cell.s1 - 0.4)
        return seq or [fill(cell, cell.L) or Spec("storage")]

    def rooms(self, fill, must=(), order=None):
        """Fills everything that is left with rooms. `fill(cell, remaining)` returns the next Spec, `must` are wanted rooms with `at`."""
        for p in self.pockets():
            s = self.fl.add(p, "storage", "Closet", opts={"closet": True})
            if s is not None:
                self.made.append(s)
        cells, rest = self.cells(order)
        for m in must:
            m._cell = None
            q = Point(m.at) if m.at is not None else Point(cells[0].mid()) if cells else None
            if q is None:
                continue
            c = min(cells, key=lambda c: c.poly.distance(q) + (0 if c.L > m.width(c.depth) * 0.8 else 6))
            m._cell, m._s = c, float((np.array([q.x, q.y]) - c.a) @ c.d)
        for c in cells:
            mine = [m for m in must if m._cell is c]
            for g, sp in self.reached(self.slice(c.poly, c.a, c.d, self.sequence(c, fill, mine))):
                self.make(g, sp, c)
        for p in rest:
            thin = shrink(p, 1.1, join_style="mitre").is_empty
            if (thin or p.area < 14) and self.absorb(p):
                continue
            if thin or p.area < 32:
                s = self.fl.add(p, "storage", "" if thin else "Storage")
            else:                                                 # nobody keeps the best corner of a storey for boxes
                home = any(m.type in ("dorm", "apartment", "bedroom") for m in self.made)
                s = self.fl.add(p, "lounge", "Common Room" if home else "Lounge", style="glass", opts={"kitchen": home})
            if s is not None:
                self.made.append(s)

    def contact(self, g):
        """Longest stretch of wall between a room and the ways of the storey."""
        return stretch(g, shapely.union_all([s.poly for s in self.fl.spaces if s.type in CIRCULATION and not s.solid and not s.void], grid_size=1e-3))

    def reached(self, rooms):
        """Homes at the end of a corridor that it does not reach are joined to the next one."""
        rooms, i = [list(x) for x in rooms], 0
        home = lambda j: 0 <= j < len(rooms) and rooms[j][1].type in ("apartment", "pair", "dorm")
        while i < len(rooms):
            if home(i) and self.contact(rooms[i][0]) < 1.25:
                j = next((j for j in (i + 1, i - 1) if home(j) and self.contact(rooms[j][0]) >= 1.25), None)
                u = clean(shapely.union_all([rooms[i][0], rooms[j][0]], grid_size=1e-3)) if j is not None else []
                if len(u) == 1:
                    rooms[j][0] = u[0]
                    rooms.pop(i)
                    continue
            i += 1
        return rooms

    def absorb(self, p):
        """Joins a leftover corner to the room with which it shares the longest edge."""
        best, bl = None, 0.8
        for s in self.fl.spaces:
            if s.type in ("storage", "restroom", "bath", "bedroom") or s.group == "circ" or s.solid or not s.poly.intersects(p):
                continue
            ln = shapely.intersection(s.poly.boundary, p.boundary, grid_size=1e-3).length
            if ln > bl:
                best, bl = s, ln
        if best is None:
            return False
        u = clean(shapely.union_all([best.poly, p], grid_size=1e-3))
        if len(u) != 1:
            return False
        best.poly = u[0]
        return True

    def make(self, g, sp, c):
        sp = uses.fit(self.B.plan.id, self.fl.level, sp, g.area, len(self.made))
        f = COMPOSITE.get(sp.type)
        if f:
            f(self, g, sp, c)
            return
        kw = dict(sp.kw)
        if kw.pop("open", False):
            kw["group"] = "circ"
        s = self.fl.add(g, sp.type, sp.name, sp.num, **kw)
        if s is not None:
            s.opts.setdefault("axis", (c.d, c.n))
            self.made.append(s)
        return s

    # -- composite rooms ----------------------------------------------------------------------------------------------
    def frame_of(self, g, c):
        q = shapely.get_coordinates(g) - c.a
        s, t = q @ c.d, q @ c.n
        return s.min(), s.max(), t.min(), t.max()

    def far(self, g, c):
        """How far the facade is from the corridor line at the shallowest place of the room."""
        s0, s1, t0, t1 = self.frame_of(g, c)
        v = []
        for s in np.linspace(s0 + 0.3, s1 - 0.3, 9):
            p = c.a + c.d * s
            x = shapely.intersection(LineString([p + c.n * (t0 - 0.5), p + c.n * (t1 + 0.5)]), g)
            if not x.is_empty:
                v.append(float(((shapely.get_coordinates(x) - c.a) @ c.n).max()))
        return sorted(v)[len(v) // 4] if v else t1

    def front(self, g, c):
        """Where a room meets the ways of the storey: the longest stretch, as a range along the corridor."""
        way = shapely.union_all([s.poly for s in self.fl.spaces if s.type in CIRCULATION and not s.solid and not s.void], grid_size=1e-3)
        best = (0.0, 0.0)
        x = shapely.intersection(g.boundary, way.boundary, grid_size=1e-3)
        for ln in shapely.get_parts(x):
            q = (shapely.get_coordinates(ln) - c.a) @ c.d
            if len(q) and q.max() - q.min() > best[1] - best[0]:
                best = float(q.min()), float(q.max())
        # neighbouring stretches (the border is cut wherever something else begins on its far side)
        for _ in range(3):
            for ln in shapely.get_parts(x):
                q = (shapely.get_coordinates(ln) - c.a) @ c.d
                if len(q) and q.min() < best[1] + 0.02 and q.max() > best[0] - 0.02:
                    best = min(best[0], float(q.min())), max(best[1], float(q.max()))
        return best

    def part(self, g, c, s0=-1e3, s1=1e3, t0=-1e3, t1=1e3):
        """Part of g within a range along the corridor (s) and away from it (t)."""
        q = Polygon([c.a + c.d * s0 + c.n * t0, c.a + c.d * s1 + c.n * t0, c.a + c.d * s1 + c.n * t1, c.a + c.d * s0 + c.n * t1])
        p = clean(shapely.intersection(g, q, grid_size=1e-3))
        return max(p, key=lambda x: x.area) if p else None

    def number(self, base=None):
        """Room numbers along the main corridor: odd on one side, even on the other."""
        fl = self.fl
        base = fl.level * 100 if base is None else base
        need = [s for s in fl.spaces if not s.num and not s.solid and not s.void and s.type in NUMBERED and not s.opts.get("closet") and not s.opts.get("of")]
        if not need:
            return
        used = {s.num for s in fl.spaces if s.num}
        segs = self.segs or [(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.1, None, ())]

        def key(s):
            c = np.array(s.poly.representative_point().coords[0])
            best = None
            run = 0.0
            for a, b, h, _, _ in segs:
                L = np.hypot(*(b - a))
                d = (b - a) / L
                t = float(np.clip((c - a) @ d, 0, L))
                dist = np.hypot(*(a + d * t - c))
                side = float((c - a) @ np.array([-d[1], d[0]])) > 0
                if best is None or dist < best[0] - 0.01:
                    best = (dist, run + t, side)
                run += L
            return best[1], best[2]
        count = {True: 1, False: 2}
        for (t, side), s in sorted(((key(s), s) for s in need), key=lambda x: x[0][0]):
            while str(base + count[side]) in used:
                count[side] += 2
            s.num = str(base + count[side])
            used.add(s.num)
            count[side] += 2
        part = {}
        for s in fl.spaces:
            o = s.opts.get("of")
            if o is not None and o.num:
                part.setdefault(id(o), []).append(s)
        for ss in part.values():
            o = ss[0].opts["of"]
            ax = o.opts.get("axis", ((1, 0), (0, 1)))[0]
            for i, s in enumerate(sorted(ss, key=lambda s: float(np.dot(s.poly.centroid.coords[0], ax)))):
                s.num = o.num + chr(65 + i)


NUMBERED = {"classroom", "seminar", "lecture", "complab", "lab", "studio", "makerspace", "office", "openoffice", "conference", "copy", "server", "study", "music", "dorm",
            "gym", "dance", "fitness", "mech", "reception", "shop", "gallery", "living"}


def suite(self, g, sp, c):
    """Department suite: a common front room on the corridor and offices along the windows."""
    fl = self.fl
    name = sp.name or "Offices"
    far = self.far(g, c)
    s0, s1, t0, t1 = self.frame_of(g, c)
    deep = far - t0
    if deep < 6.3:
        n = max(1, round((s1 - s0) / 3.1))
        for p, q in self.slice(g, c.a, c.d, [Spec("office", 14, 2.6, 4.2) for _ in range(n)]):
            self.made.append(fl.add(p, "office", ""))
        return
    k = 3.7 if deep < 9.5 else 4.2
    front = self.part(g, c, t1=far - k)
    back = self.part(g, c, t0=far - k)
    if front is None or back is None:
        self.made.append(fl.add(g, "openoffice", name))
        return
    grp = "circ" if sp.kw.get("open") else None
    a = fl.add(front, "openoffice" if deep > 8.2 else "reception", name, group=grp, style=sp.kw.get("style"), opts={"axis": (c.d, c.n), "loop": True})
    self.made.append(a)
    w = (shapely.get_coordinates(back) - c.a) @ c.d
    n = max(1, round((w.max() - w.min()) / 3.2))
    rnd = self.B.rnd
    kinds = [Spec("office", 14, 2.6, 4.4) for _ in range(n)]
    if n >= 4:
        kinds[rnd.randrange(n)] = Spec("conference", 24, 5.0, 7.0)
    for p, q in self.slice(back, c.a, c.d, kinds):
        o = fl.add(p, q.type, "" if q.type == "office" else "Conference Room", style="glass" if q.type == "conference" else None, opts={"axis": (c.d, c.n), "of": a})
        if o is not None:
            self.made.append(o)


def restrooms(self, g, sp, c):
    """Two restrooms side by side behind a common wall."""
    halves = self.slice(g, c.a, c.d, [Spec("restroom", 18, 2.4, 6), Spec("restroom", 18, 2.4, 6)])
    names = ["Women's Restroom", "Men's Restroom"]
    if self.fl.level % 2:
        names.reverse()
    if sp.kw.get("all") or len(halves) < 2:
        names = ["All-Gender Restroom"] * 2
    for (p, q), n in zip(halves, names):
        s = self.fl.add(p, "restroom", n, opts={"axis": (c.d, c.n)})
        if s is not None:
            self.made.append(s)


def apartment(self, g, sp, c):
    """Student apartment: living room with kitchen from the corridor to the windows, bedrooms at the facade, bath inside."""
    fl = self.fl
    s0, s1, t0, t1 = self.frame_of(g, c)
    far, W = self.far(g, c), s1 - s0
    deep = far - t0
    name = sp.name or "Apartment"
    if self.contact(g) < 1.2:                                       # behind the end of the corridor: one more room of the flat beside it
        self.made.append(fl.add(g, "bedroom", "Bedroom", opts={"axis": (c.d, c.n)}))
        return
    if W < 5.0 or deep < 5.0:
        s = fl.add(g, "living", name, opts={"axis": (c.d, c.n), "studio": True})
        self.made.append(s)
        return
    two = W > 9.0
    pos, cost = self.cuts(g, c.a, c.d, s0 + 2.4, s1 - 2.4)

    def snap(x, win=1.6):
        m = np.abs(pos - x) < win
        return float(pos[m][(cost[m] + np.abs(pos[m] - x)).argmin()]) if m.any() else x
    side = self.B.rnd.random() < 0.5
    bd = min(3.9, deep - 2.5)
    beds, (f0, f1) = [], self.front(g, c)
    if two:
        u, v = snap(s0 + (W - 4.3) / 2), snap(s1 - (W - 4.3) / 2)
        beds = [(s0, u), (v, s1)]
        if min(v, f1) - max(u, f0) < 1.3 <= f1 - f0:             # a flat at the end of the corridor: the living room lies where the door is
            two, side = False, (f0 + f1) / 2 > (s0 + s1) / 2
    if not two:
        x, y = snap(s0 + W * 0.46), snap(s1 - W * 0.46)
        if (f1 - max(x, f0) if side else min(y, f1) - f0) < 1.3 <= f1 - f0:
            side = not side
            if (f1 - max(x, f0) if side else min(y, f1) - f0) < 1.3:           # the door lies in the middle: the bedroom gets what is left beside it
                side = f0 - s0 > s1 - f1
                x, y = min(x, f0), max(y, f1)
        beds = [(s0, x)] if side else [(y, s1)]
        beds = [b for b in beds if b[1] - b[0] > 2.3]
    live = fl.add(g, "living", name, opts={"axis": (c.d, c.n), "one_door": True, "kitchen": True})
    self.made.append(live)
    for i, (u, v) in enumerate(beds):
        a, z = u - (1 if u <= s0 + 1e-6 else 0), v + (1 if v >= s1 - 1e-6 else 0)
        b = self.part(g, c, s0=a, s1=z, t0=far - bd)
        inner = deep - bd
        k = inner if inner < 4.05 else 2.7                     # deep flats keep an entrance hall in front of the bath
        r = self.part(g, c, s0=a, s1=z, t0=far - bd - k - (0.5 if inner < 4.05 else 0), t1=far - bd)
        if b is not None:
            self.made.append(fl.add(b, "bedroom", "Bedroom", opts={"axis": (c.d, c.n), "one_door": True}))
        if r is not None and r.area > 2.2:
            if i == 0:
                self.made.append(fl.add(r, "bath", "Bathroom", opts={"axis": (c.d, c.n), "one_door": True}))
            else:
                self.made.append(fl.add(r, "storage", "Closet", opts={"closet": True, "one_door": True}))


def pair(self, g, sp, c):
    """Two rooms of a hall of residence that share the bathroom between their doors."""
    fl = self.fl
    halves = self.slice(g, c.a, c.d, [Spec("dorm", 22, 2.9, 4.6), Spec("dorm", 22, 2.9, 4.6)])
    rooms = [fl.add(p, "dorm", sp.name, opts={"axis": (c.d, c.n), **sp.kw.get("opts", {})}) for p, _ in halves]
    self.made += [r for r in rooms if r is not None]
    if len(rooms) < 2 or None in rooms:
        return
    (_, m, t0, _), (_, _, u0, _) = self.frame_of(halves[0][0], c), self.frame_of(halves[1][0], c)
    t0 = max(t0, u0)
    s0, s1 = self.front(halves[0][0], c)[0], self.front(halves[1][0], c)[1]
    w, d = min(1.55, m - s0 - 1.3, s1 - m - 1.3), 2.45
    if min(self.far(p, c) for p, _ in halves) - t0 < 5.0 or w < 1.05:       # too small to take a bathroom out of it
        return
    b = self.part(g, c, s0=m - w, s1=m + w, t1=t0 + d)
    b = fl.add(b, "bath", "Bathroom", opts={"axis": (c.d, c.n)}) if b is not None else None
    if b is None:
        return
    self.made.append(b)
    at = lambda s, t: c.a + c.d * s + c.n * t
    for r, e, x in ((rooms[0], (s0 + m - w) / 2, m - w), (rooms[1], (s1 + m + w) / 2, m + w)):
        fl.door(r, None, at(e, t0))
        fl.door(b, r, at(x, t0 + d - 0.62), w=0.9)


COMPOSITE = {"suite": suite, "restrooms": restrooms, "apartment": apartment, "pair": pair}


def join_blind(fl):
    """A bedroom in a corner that no way reaches becomes part of the room next to it."""
    way = shapely.union_all([s.poly for s in fl.spaces if s.type in CIRCULATION and not s.solid and not s.void], grid_size=1e-3)
    for s in [s for s in fl.spaces if s.type == "dorm" and not s.solid and stretch(s.poly, way) < 1.2]:
        near = [(stretch(s.poly, o.poly), i, o) for i, o in enumerate(fl.spaces) if o is not s and o.type == "dorm" and not o.solid and stretch(o.poly, way) >= 1.2]
        l, _, o = max(near, default=(0.0, 0, None))
        u = clean(shapely.union_all([o.poly, s.poly], grid_size=1e-3)) if l > 1.5 else []
        if len(u) != 1:
            continue
        o.poly = u[0]
        o.opts["beds"] = min(4, (o.opts.get("beds") or 2) + 1)
        fl.spaces.remove(s)
        fl.requests = [(o if q[0] is s else q[0], o if q[1] is s else q[1], *q[2:]) for q in fl.requests if not (q[0] is s and q[1] is None)]
        if o.poly.area > 46:                                                # nobody has that much to themselves
            o.type, o.name, o.style = "lounge", "Common Room", "glass"


def finish_storey(B, fl, stairs):
    """Adds shafts and stairs on top of the plan and builds walls and doors."""
    for st in stairs:
        st.space(fl)
    lifts(B, fl, [c for c in B.cores if c.kind == "elevator"])
    if fl.exact:
        fl.close_gaps()
    else:
        fl.fill_gaps("storage", 0.3)
        fl.merge_slivers()
        fl.trim_spikes()
        fl.widen()
        if fl.widened:
            fl.trim_spikes()                                    # what a cut corner leaves beside it goes with it
    lift_landings(B, fl)
    if not fl.drawn:
        join_blind(fl)
    fl.derive()
    fl.make_doors()
    if any(p.startswith("cannot reach") for p in fl.problems):
        fl.derive()
        fl.make_doors()
    fl.niches()
    fl.finish()
