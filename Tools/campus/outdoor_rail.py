"""The railway: rail cut with walls, track bed, tracks, overhead line, fences and exits, the busway embankment, the light rail
portal and the road underpass."""
import math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point, Polygon

import outdoor_frame as F
from outdoor_mesh import WARM, COOL, dir_yaw, offset_points
from outdoor_osm import resample
from outdoor_parts import column, hbeam, panel_line, rail, railing, slab, stair, stair_run, truss, unit

L0, LD = ("tile", "rail"), ("tile", "rail detail")
FLOOR = F.BALLAST
TIE = 0.045                                                    # sleepers stand out of the ballast that far
WIRE = 2.35
CURTAIN, CEILING = 40.0, 1.9              # tunnels: length of the wide part, height of its roof
DARK = 12.5                               # how far one sees into the narrow tubes behind it


def dive(s):
    """How much lower the tracks are s metres behind the mouth of a tunnel. They go down under the streets and level out again."""
    k = np.maximum(np.asarray(s, float) - CURTAIN + 2, 0)
    u = np.clip(k - 60, 0, 28)
    return np.where(k < 28, 0.0018 * k * k, 0.0018 * 28 * 28 + 0.1008 * (np.minimum(k, 60) - 28)) + 0.1008 * u - 0.0018 * u * u


def cum(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def cut_line(p, spans):
    """Pieces of a polyline outside the given (start, end) intervals of its length."""
    line, out, at = LineString(p), [], 0.0
    for a, b in sorted(spans) + [(line.length, line.length)]:
        if a - at > 0.05:
            out.append(np.array(shapely.ops.substring(line, at, a).coords))
        at = max(at, b)
    return out


def dense(p, step):
    """Adds points so that no segment is longer than step, and keeps the corners."""
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


class Rail:
    def __init__(self, scene, layout):
        self.S, self.l = scene, layout
        scene.section(L0, "terrain")
        scene.section(LD, "exterior", 170)
        self.rng = np.random.default_rng(5)
        self.T = layout.terrain.at
        self.fences = []                 # polylines (x, z) with ground heights for chain link
        self.deck_near = shapely.union_all([LineString(p).buffer(9) for p in __import__("outdoor_sites").BRIDGES])

    def build(self):
        self.walls()
        self.bed()
        self.tracks()
        self.divider()
        self.overhead()
        self.tunnels()
        self.exits()
        self.platform2()
        self.old_platform()
        self.busway()
        self.portal()
        self.underpass()
        import outdoor_trains
        self.trains = outdoor_trains.Trains(self.S, self.l, self)
        self.trains.build()
        self.chain_link()

    # ---- the cut ---------------------------------------------------------------------------------------------------
    def top(self, p):
        """Height of the ground or of the busway behind a wall."""
        l = self.l
        h = np.maximum(self.T(p[:, 0], p[:, 1]), F.ROAD)
        near = shapely.intersects(self.high, shapely.points(p))
        return np.where(near, l.busway.height(p[:, 0], p[:, 1]) + 0.2, h)

    def walls(self):
        S, l = self.S, self.l
        self.high = l.bus_solid.difference(l.cut.buffer(0.3)).buffer(0.9)
        for side, line, sg in (("nw", l.nw, -1), ("se", l.se, 1)):
            gaps = []
            for e in l.exits:
                if e["side"] == side:
                    a, b = e["s"], e["s"] + e["flip"] * 1.5
                    gaps.append((min(a, b), max(a, b)))
            hall = None
            if side == "se":                                        # stair from the concourse down to platform 2
                gaps.append(tuple(LineString(line).project(Point(F.st(92.6, d))) for d in (34.75, 37.6)))
            if side == "nw":
                a, b = (LineString(line).project(Point(F.st(s, -2.6))) for s in (F.HALL[0], F.HALL[1]))
                hall = (a, b)
            else:
                # under the concourse the slab of the station covers the wall
                a, b = (LineString(line).project(Point(F.st(s, 34.4))) for s in (F.HALL[0], F.HALL[1]))
                hall = (a, b)
            base = LineString(line)
            for piece in cut_line(line, gaps + [hall]):
                self.wall_piece(dense(piece, 6.0), side, sg)
            piece = np.array(shapely.ops.substring(base, *hall).coords)
            S.wall(L0, "concrete_board", dense(piece, 6.0), *sorted((-0.35 * sg, 0.25 * sg if side == "nw" else 0.0)), FLOOR - 0.3, 3.0 if side == "nw" else 0.0, tag="concrete")

    def wall_piece(self, p, side, sg):
        S = self.S
        h = self.top(offset_points(p, 0.6 * sg))
        for _ in range(2):
            h = np.maximum(h, np.convolve(np.r_[h[:1], h, h[-1:]], [0.25, 0.5, 0.25], "valid"))
        a, b = sorted((-0.35 * sg, 0.25 * sg))
        mat = "concrete_board" if side == "nw" else "concrete_panel"
        S.wall(L0, mat, p, a, b, FLOOR - 0.3, h + 1.05, top="concrete_smooth", tag="concrete")
        # coping
        a, b = sorted((-0.42 * sg, 0.32 * sg))
        S.wall(LD, "concrete_smooth", p, a, b, h + 1.05, h + 1.17, tag=None, under=True)
        self.fences.append((offset_points(p, 0.5 * sg), h))

    def bed(self):
        """Floor of the cut: a concrete slab under the Orange Line, ballast under the railway."""
        S, l = self.S, self.l
        o1, r3 = LineString(l.tracks["orange1"]), l.tracks["rail3"]
        q, _, _ = resample(r3, 6.0)
        near = np.array([o1.interpolate(o1.project(Point(p))).coords[0] for p in q])
        self.mid = (q + near) / 2
        k = np.r_[True, np.linalg.norm(np.diff(self.mid, axis=0), axis=1) > 1.0]
        self.mid = self.mid[k]
        ext = np.r_[[self.mid[0] - unit(self.mid[1] - self.mid[0]) * 60], self.mid, [self.mid[-1] + unit(self.mid[-1] - self.mid[-2]) * 60]]
        south = Polygon(np.r_[ext, offset_points(ext, 60)[::-1]]).buffer(0)
        pits = shapely.union_all([Polygon([tuple(e["p"] + e["t"] * u + e["n"] * v) for u, v in ((-0.3, -0.5), (1.6, -0.5), (1.6, 2.1), (-0.3, 2.1))]) for e in l.exits if e["low"] < -3])
        cut = l.cut.union(pits)
        ballast = cut.intersection(south)
        for g, mat, tag in ((cut.difference(south), "concrete_smooth", "concrete"), (ballast, "gravel_ballast", "dirt")):
            S.prism(L0, mat, shapely.segmentize(g, 8.0), FLOOR - 0.1, FLOOR, walls=False, angle=F.STATION_YAW, C=(210, 90, 0, 128), tag=tag)

    def lines(self):
        """Tracks extended into the tunnels at both ends."""
        out = {}
        for n, t in self.l.tracks.items():
            out[n] = np.r_[self.tail(n, 0)[1:1 + int(CURTAIN + DARK) // 2][::-1], t, self.tail(n, -1)[1:1 + int(CURTAIN + DARK) // 2]]
        return out

    def heading(self, end):
        """Direction of a tunnel, looking in. end: 0 under Ruggles Street, -1 under Massachusetts Avenue."""
        t = self.l.tracks["rail3"]
        return unit(t[0] - t[8]) if end == 0 else unit(t[-1] - t[-9])

    def tail(self, n, end):
        """The track n behind the mouth of a tunnel, a point every 2 m. It turns into the direction of the tunnel within 34 m."""
        t, d = self.l.tracks[n], self.heading(end)
        p, o = (t[0], unit(t[0] - t[1])) if end == 0 else (t[-1], unit(t[-1] - t[-2]))
        k = np.clip((np.arange(1, 126) * 2.0 - 1) / 34, 0, 1)[:, None]
        v = o * (1 - k) + d * k
        return p + np.r_[[[0, 0]], np.cumsum(v / np.linalg.norm(v, axis=1, keepdims=True) * 2.0, axis=0)]

    def sunk(self, n, p):
        """How far the track n has gone down at the points p."""
        t = self.l.tracks[n]
        return dive(np.maximum((p - t[0]) @ self.heading(0), (p - t[-1]) @ self.heading(-1)))

    def tracks(self):
        S = self.S
        self.rails = self.lines()
        for name, t in self.rails.items():
            p, tan, s = resample(t, 4.0)
            orange = name.startswith("orange")
            y0 = FLOOR + (0.06 if orange else TIE)
            g = FLOOR - self.sunk(name, p)                                    # the floor below it
            for d in (-0.7525, 0.7525):
                rail(S, L0, p, F.RAIL - FLOOR + g, d, F.RAIL - y0)
            r = np.c_[-tan[:, 1], tan[:, 0]]
            if orange:
                # concrete plinths under the rails and the covered third rail beside the track
                for d in (-0.7525, 0.7525):
                    S.wall(L0, "concrete_smooth", p, d - 0.21, d + 0.21, g, g + 0.06, tag=None, ends=False)
                sd = -1.62 if name == "orange2" else 1.62
                S.wall(L0, "metal_grey", p, sd - 0.06, sd + 0.06, g + 0.05, g + 0.3, tag=None, ends=False)
                S.wall(LD, "wood_oak", p, sd - 0.13, sd + 0.13, g + 0.36, g + 0.42, tag=None, under=True, ends=False)
            else:
                q, qt, _ = resample(t, 0.66)
                ang = np.arctan2(qt[:, 0], -qt[:, 1])
                self.ties(q, ang, -self.sunk(name, q))

    def ties(self, q, yaw, base=0.0):
        """Concrete sleepers, five visible sides each, as one mesh. base: height above the floor of the cut."""
        n = len(q)
        base = np.broadcast_to(np.asarray(base, float), n)
        c, s = np.cos(yaw), np.sin(yaw)
        hx, hz, y0, y1 = 1.3, 0.12, FLOOR - 0.02, FLOOR + TIE
        faces = [([(-hx, y1, -hz), (-hx, y1, hz), (hx, y1, hz), (hx, y1, -hz)], (0, 1, 0)),
                 ([(-hx, y0, hz), (hx, y0, hz), (hx, y1, hz), (-hx, y1, hz)], (0, 0, 1)), ([(hx, y0, -hz), (-hx, y0, -hz), (-hx, y1, -hz), (hx, y1, -hz)], (0, 0, -1)),
                 ([(hx, y0, hz), (hx, y0, -hz), (hx, y1, -hz), (hx, y1, hz)], (1, 0, 0)), ([(-hx, y0, -hz), (-hx, y0, hz), (-hx, y1, hz), (-hx, y1, -hz)], (-1, 0, 0))]
        rot = lambda v: np.stack([c * v[0] - s * v[2], np.full(n, v[1]), s * v[0] + c * v[2]], 1)
        var = self.rng.integers(90, 170, n)
        for quad, nrm in faces:
            P = np.stack([rot(v) + np.c_[q[:, 0], base, q[:, 1]] for v in quad], 1).reshape(-1, 3)
            N = np.repeat(rot(nrm), 4, 0)
            uv = np.tile(np.array([[v[0], v[2] if nrm[1] else v[1]] for v in quad]), (n, 1)) + np.repeat(np.c_[np.arange(n) * 0.37, np.arange(n) * 0.21], 4, 0)
            b = np.arange(n)[:, None] * 4
            C = np.repeat(np.c_[np.full(n, 230), np.full(n, 90), np.zeros(n, int), var], 4, 0)
            self.S.mesh(LD, "concrete_smooth", P, N, uv, np.r_[b + (0, 1, 2), b + (0, 2, 3)], C)

    def divider(self):
        """Low wall with a fence between the subway and the railway, open every 45 m."""
        S, l = self.S, self.l
        line = LineString(self.mid)
        spans = []
        for s in np.arange(22, line.length - 10, 44):
            spans.append((s - 1.6, s + 1.6))
        for e in l.exits:
            if e["low"] < -3:
                s = line.project(Point(e["p"]))
                spans = [v for v in spans if abs((v[0] + v[1]) / 2 - s) > 14] + [(s - 1.8, s + 1.8)]
        for p in cut_line(self.mid, spans):
            S.wall(L0, "concrete_smooth", p, -0.13, 0.13, FLOOR - 0.05, FLOOR + 0.85, tag="concrete", box=True)
            self.mesh_fence(p, FLOOR + 0.85, 1.2, step=2.4)
        self.gaps = spans

    def mesh_fence(self, p, y, h, step=2.4, tag="metal"):
        """Chain-link of its own height on a wall: posts, top rail and an alpha-tested sheet."""
        S = self.S
        y = np.broadcast_to(np.asarray(y, float), len(p))
        P = np.c_[p[:, 0], y, p[:, 1]]
        S.strip(LD, "world_chain_link", P + (0, 0.04, 0), P + (0, h, 0))
        S.tube(LD, "metal_galvanized", P + (0, h, 0), 0.024, 6, caps=False)
        s = cum(p)
        for q in np.linspace(0.05, s[-1] - 0.05, max(2, int(round(s[-1] / step)) + 1)):
            c = np.array([np.interp(q, s, P[:, k]) for k in range(3)])
            S.box(LD, "metal_galvanized", c + (0, h / 2, 0), (0.022, h / 2, 0.022), skip="-y")
        for a, b in zip(P[:-1], P[1:]):
            n = np.linalg.norm(b - a)
            if n > 0.05 and tag:
                m, d = (a + b) / 2, b - a
                S.cbox(L0[0], (m[0], (min(a[1], b[1]) + max(a[1], b[1]) + h) / 2, m[2]), (0.03, (abs(a[1] - b[1]) + h) / 2, n / 2), dir_yaw(d[0], d[2]), tag)

    # ---- overhead line ---------------------------------------------------------------------------------------------
    def overhead(self):
        """Portals about every 31 m and the wires of the three railway tracks."""
        S, l = self.S, self.l
        nw, se = LineString(l.nw), LineString(l.se)
        r = self.rails
        spans = []
        ref = LineString(l.tracks["rail3"])
        cover = shapely.union_all([self.deck_near, F.srect(18, 99, -20, 80), l.bus_solid.buffer(4)])
        for s in np.arange(14, ref.length - 8, 31.0):
            c = np.array(ref.interpolate(s).coords[0])
            t = unit(np.array(ref.interpolate(s + 1).coords[0]) - c)
            n = np.array([-t[1], t[0]])
            ray = LineString([c - n * 60, c + n * 60])
            hit = [np.array(shapely.intersection(ray, w).centroid.coords[0]) if ray.intersects(w) else None for w in (nw, se)]
            if hit[0] is None or hit[1] is None:
                continue
            span = LineString(hit)
            if span.intersects(cover.difference(l.bus_solid)) or span.intersects(l.busway.poly().intersection(l.cut).buffer(3)):
                continue
            a, b = hit[0] - n * 0.0, hit[1] + n * 0.0
            ga, gb = (float(self.top(np.array([q]))[0]) for q in (a - n * 0.8, b + n * 0.8))
            if ga > 2 or np.linalg.norm(b - a) > 48:
                a = a + n * 0.9                                  # beside the busway bank the post stands in the cut
                ga = FLOOR - 1.05
            for q, g in ((a, ga), (b, gb)):
                hbeam(S, L0, "metal_black", (q[0], g + 1.0, q[1]), (q[0], 6.3, q[1]), 0.3, 0.3, up=(t[0], 0, t[1]), tag="metal" if g < -3 else None)
            truss(S, LD, "metal_galvanized", (a[0], 5.7, a[1]), (b[0], 5.7, b[1]), 0.62, 0.7, bay=1.5, chord=0.075, web=0.04)
            S.beam(L0, "metal_galvanized", (a[0], 5.4, a[1]), (b[0], 5.4, b[1]), 0.08, 0.1)
            spans.append((s, a, b, t, n))
            for k in ("rail3", "rail1", "rail2"):
                q = LineString(r[k]).intersection(LineString([a - n, b + n]))
                if not q.is_empty:
                    q = np.array(q.centroid.coords[0])
                    S.beam(LD, "metal_grey", (q[0], 5.3, q[1]), (q[0], WIRE + 1.2, q[1]), 0.05, 0.05)
                    S.beam(LD, "metal_grey", (q[0] - n[0] * 0.7, WIRE + 0.32, q[1] - n[1] * 0.7), (q[0] + n[0] * 0.7, WIRE + 0.45, q[1] + n[1] * 0.7), 0.04, 0.04)
        self.portals = spans
        for k in ("rail3", "rail1", "rail2"):
            p, t, s = resample(self.l.tracks[k], 7.75)
            low = shapely.intersects(cover, shapely.points(p)) | shapely.intersects(l.busway.poly().buffer(3), shapely.points(p))
            m = np.where(low, WIRE + 0.32, WIRE + 0.62 + 0.55 * np.abs(((s - 14) / 31.0) % 1 - 0.5) * 2)
            S.tube(LD, "metal_black", np.c_[p[:, 0], np.full(len(p), WIRE), p[:, 1]], 0.014, 4, caps=False)
            S.tube(LD, "metal_black", np.c_[p[:, 0], m, p[:, 1]], 0.012, 4, caps=False)

    # ---- tunnel ends -----------------------------------------------------------------------------------------------
    def tunnels(self):
        """Dark stub tunnels under Ruggles Street and Massachusetts Avenue, so that the tracks have no visible end."""
        S, l = self.S, self.l
        for a, b, end in ((l.nw[0], l.se[0], 0), (l.se[-1], l.nw[-1], -1)):
            d = self.heading(end)
            a, b = np.array(a), np.array(b)                      # b is to the right when looking into the tunnel
            t = unit(b - a)
            a, b = a - t * 0.1, b + t * 0.1
            y1, deep = CEILING, CURTAIN
            A, B = a + d * deep, b + d * deep
            v = lambda p, y: (p[0], y, p[1])
            up = [v(a, FLOOR), v(b, FLOOR), v(B, FLOOR), v(A, FLOOR)]
            C = (120, 120, 0, 110)
            S.flat(L0, "gravel_ballast", up if np.cross(np.subtract(up[1], up[0]), np.subtract(up[2], up[1]))[1] > 0 else up[::-1], C=C)
            for q in ([v(a, y1), v(b, y1), v(B, y1), v(A, y1)],):
                S.flat(L0, "concrete_smooth", q if np.cross(np.subtract(q[1], q[0]), np.subtract(q[2], q[1]))[1] < 0 else q[::-1], C=C)
            S.cquad("tile", *up, "dirt")
            S.cquad("tile", v(a, y1), v(b, y1), v(B, y1), v(A, y1), "concrete")
            for p, q, inward in ((a, A, t), (b, B, -t)):
                f = [v(p, FLOOR), v(q, FLOOR), v(q, y1), v(p, y1)]
                n = np.cross(np.subtract(f[1], f[0]), np.subtract(f[2], f[1]))
                S.flat(L0, "concrete_board", f if n[0] * inward[0] + n[2] * inward[1] > 0 else f[::-1], C=C)
                S.cquad("tile", *f, "concrete")
            # head wall above the mouth
            p = np.array([a, b])
            g = np.maximum(self.T(p[:, 0] + d[0] * 1.2, p[:, 1] + d[1] * 1.2), y1 + 0.3)
            S.wall(L0, "concrete_panel", dense(p, 5.0), -0.35, 0.35, y1 - 0.02, float(g.max()) + 1.15, top="concrete_smooth", under=True)
            c = (a + b) / 2 - d * 0.4
            for k, far in ((-0.44, 6), (0.44, 6), (-0.44, 22), (0.44, 22)):
                q = (a if k < 0 else b) + t * math.copysign(0.07, -k) + d * far
                S.box(LD, "light_panel", (q[0], 0.9, q[1]), (0.05, 0.07, 0.6), yaw=dir_yaw(*d))
                S.light(L0, (q[0], 0.9, q[1]), COOL, 3.0 if far < 10 else 1.6, 13)
            # The wide part ends at a wall with a tube for each track, or for two that lie close together.
            import outdoor_trains as X
            row = []
            for n, mesh in (("orange1", "train_orange_car"), ("orange2", "train_orange_car"), ("rail1", "train_commuter_car"), ("rail2", "train_commuter_car"), ("rail3", "train_commuter_car")):
                p = self.tail(n, end)
                row.append(dict(p=p, half=X.SIZE[mesh][1] + 0.35, top=X.SIZE[mesh][2] + 0.16 + F.RAIL - FLOOR, s=X.hidden_steps(X.CARS[n], mesh)))
            self.tubes(A, B, d, y1, row, lambda s: FLOOR - dive(s))

    def tubes(self, A, B, d, roof, row, floor):
        """The wall between A and B across a tunnel, with dark openings for the tracks. The tubes behind it follow the tracks to where
        the trains set off, so nothing stands in their way. row: p points of the track every 2 m, half width, height, s where its path has points."""
        S, r = self.S, np.array([-d[1], d[0]])
        if (B - A) @ r < 0:
            A, B = B, A
        e = B - A                                                              # to the right, looking in
        v = lambda p, y: (p[0], y, p[1])
        across = lambda q: (q["p"][24] - A) @ r                                # 48 m in all tracks are parallel
        groups = []
        for q in sorted(row, key=across):
            if groups and across(q) - across(groups[-1][-1]) < 3.75:
                groups[-1].append(q)
            else:
                groups.append([q])
        mid = [((across(g[-1]) + across(h[0])) / 2) for g, h in zip(groups[:-1], groups[1:])]
        done, C = 0.0, (100, 120, 0, 110)

        def front(k0, k1, y0, y1):
            if k1 - k0 > 1e-4 and y1 - y0 > 0.01:
                f = self.facing([v(A + e * k0, y0), v(A + e * k1, y0), v(A + e * k1, y1), v(A + e * k0, y1)], -d)
                S.flat(L0, "concrete_board", f, C=C)
                S.cquad("tile", *f, "concrete")
        for i, g in enumerate(groups):
            c = g[0]["p"][24]                                                  # on the centreline, 48 m behind the mouth
            left = -min(g[0]["half"], across(g[0]) - mid[i - 1] - 0.06 if i else 9)
            right = across(g[-1]) - across(g[0]) + min(g[-1]["half"], mid[i] - across(g[-1]) - 0.06 if i < len(mid) else 9)
            ends = [np.linalg.solve(np.c_[d, -e], A - (c + r * o)) for o in (left, right)]      # where the sides of the tube meet the wall
            s0 = [48 + q[0] for q in ends]
            path = np.asarray(g[0]["s"], float)
            y = lambda s: np.interp(s, path, floor(path))                      # straight between the points of the path, like the way of the trains
            m = max(s0)
            grid = np.r_[m + 2.5, m + 5.5, m + 9.0, m + DARK, path[path > m + DARK + 0.5], path[-1] + 2.0]
            sl, sr, high = np.r_[s0[0], grid], np.r_[s0[1], grid], max(q["top"] for q in g)
            at = lambda o, s, h: np.c_[(c + r * o + d * (s - 48)[:, None])[:, 0], y(s) + h, (c + r * o + d * (s - 48)[:, None])[:, 1]]
            a0, a1, b0, b1 = at(left, sl, 0), at(left, sl, high), at(right, sr, 0), at(right, sr, high)
            for k in range(len(sl) - 1):
                K, j = (max(4, (70, 36, 18, 9)[k]) if k < 4 else 4, 120, 0, 110), slice(k, k + 2)
                S.strip(L0, "gravel_ballast", b0[j], a0[j], tag="dirt", C=K)
                S.strip(L0, "concrete_smooth", a1[j], b1[j], tag="concrete", C=K)
                S.strip(L0, "concrete_board", a0[j], a1[j], tag="concrete", C=K)
                S.strip(L0, "concrete_board", b0[j], b1[j], flip=True, tag="concrete", C=K)
            f = self.facing([a0[-1], b0[-1], b1[-1], a1[-1]], -d)
            S.flat(L0, "metal_black", f, C=(0, 0, 0, 100))
            S.cquad("tile", *f, "concrete")
            S.flat(L0, "metal_black", self.facing([a0[4], b0[4], b1[4], a1[4]], -d), C=(0, 0, 0, 100))      # nobody sees where the light ends; trains and players go through
            k0, k1, top = ends[0][1], ends[1][1], float(min(a1[0, 1], b1[0, 1]))
            front(done, k0, min(a0[0, 1], b0[0, 1]) - 0.02, roof)
            front(k0, k1, top, roof)
            done = k1
        front(done, 1.0, float(floor(CURTAIN)) - 0.02, roof)

    @staticmethod
    def facing(q, n):
        c = np.cross(np.subtract(q[1], q[0]), np.subtract(q[2], q[1]))
        return q if c[0] * n[0] + c[2] * n[1] > 0 else q[::-1]

    # ---- exits, platforms ------------------------------------------------------------------------------------------
    def exits(self):
        S = self.S
        for e in self.l.exits:
            p, t, n, L = e["p"], e["t"], e["n"], e["L"]
            at = lambda u, v: p + t * u + n * v
            low, top = e["low"], e["top"]
            foot = at(1.6, 1.08)
            run = stair_run(top - low, 0.28, e["risers"])
            stair(S, L0, "concrete_smooth", (foot[0], low, foot[1]), t, 1.6, top - low, 0.28, e["risers"], sides=None, nosing="tactile_yellow")
            q = [at(u, v) for u, v in ((1.6 + run, 0.2), (1.6 + run + 0.35, 0.2), (1.6 + run + 0.35, 1.96), (1.6 + run, 1.96))]
            y = max(top, *(float(self.T(*c)) for c in q)) + 0.006                          # landing strip: the pavement behind the last riser is not quite level
            S.prism(L0, "concrete_smooth", Polygon([tuple(c) for c in q]), top - 0.08, y, tag="concrete")
            if low > -3:                                        # landing at platform height
                q = Polygon([tuple(at(u, v)) for u, v in ((-0.3, 0.0), (1.62, 0.0), (1.62, 2.1), (-0.3, 2.1))])
                S.prism(L0, "concrete_smooth", q, FLOOR, low, tag="concrete")
            # outer wall and end wall of the pit
            S.wall(L0, "concrete_board", np.array([at(-0.15, 0.2), at(-0.15, 2.0), at(L, 2.0)]), -0.12, 0.12, low - 0.2, top + 1.05, top="concrete_smooth")
            a = np.array([at(1.7, 0.35), at(1.6 + run, 0.35)])
            railing(S, LD, "metal_galvanized", [(a[0][0], low + 0.1, a[0][1]), (a[1][0], top, a[1][1])], 0.95, rails=(0.95,), collide=False)
            c = at(L + 0.5, 2.6)
            S.put(LD, "lamp_campus", c[0], float(self.T(*c)), c[1], dir_yaw(*t))
            c = at(L + 1.3, 1.2)
            S.box(LD, "metal_white", (*at(L - 0.1, 2.0),)[:1] + (top + 1.5,) + (*at(L - 0.1, 2.0),)[1:], (0.3, 0.22, 0.015), yaw=dir_yaw(*t))

    def platform2(self):
        """Side platform of track 2 along the south wall, with two flat canopies, lamps, seats and a railing."""
        S, l = self.S, self.l
        wall = LineString(l.platform2)
        track = LineString(l.tracks["rail2"])
        q, t, s = resample(l.platform2, 5.0)
        edge = np.array([track.interpolate(track.project(Point(p))).coords[0] for p in q])
        n = q - edge
        w = np.linalg.norm(n, axis=1)
        n /= w[:, None]
        edge = edge + n * 1.72
        keep = np.linalg.norm(q - edge, axis=1) > 0.9
        q, edge, n = q[keep], edge[keep], n[keep]
        y = F.HIGH_PLATFORM
        P = lambda a, h: np.c_[a[:, 0], np.full(len(a), h), a[:, 1]]
        S.strip(L0, "tactile_yellow", P(edge, y), P(edge + n * 0.6, y), flip=True, tag="concrete")
        S.strip(L0, "concrete_sidewalk", P(edge + n * 0.6, y), P(q, y), flip=True, tag="concrete")
        S.strip(L0, "concrete_smooth", P(edge, FLOOR), P(edge, y), flip=True, tag="concrete")
        for i in (0, -1):
            S.flat(L0, "concrete_smooth", self.facing([(edge[i][0], FLOOR, edge[i][1]), (q[i][0], FLOOR, q[i][1]), (q[i][0], y, q[i][1]), (edge[i][0], y, edge[i][1])], (t[i] if i else -t[0])))
            S.cquad("tile", (edge[i][0], FLOOR, edge[i][1]), (q[i][0], FLOOR, q[i][1]), (q[i][0], y, q[i][1]), (edge[i][0], y, edge[i][1]), "concrete")
        # both ends of the platform have steps down to the ballast
        for i, sg in ((0, -1), (-1, 1)):
            m = (q[i] + edge[i]) / 2
            d = -sg * t[i if i else 0]
            k = stair_run(y - FLOOR, 0.28)
            f = m - d * k
            if l.cut.buffer(-1.2).contains(Point(f)):
                stair(S, L0, "concrete_smooth", (f[0], FLOOR, f[1]), d, 1.5, y - FLOOR, 0.28, sides="solid")
        for c, length in (((-21, 245), 24), ((114, 95), 30)):
            i = int(np.argmin(np.hypot(*(q - c).T)))
            d, nn, m = t[i], n[i], (q[i] + edge[i]) / 2
            if np.linalg.norm(m - c) > 12:
                m = np.array(c, float)
            self.canopy(m, d, nn, length, y)
        S.section_info[LD]
        for i in range(2, len(q) - 1, 4):
            p = q[i] - n[i] * 0.75
            S.put(LD, "lamp_campus", p[0], y, p[1], dir_yaw(*t[i]))
        for i in range(5, len(q) - 1, 6):
            p = q[i] - n[i] * 0.8
            S.put(LD, "bench_campus", p[0], y, p[1], dir_yaw(*-n[i]))
            S.add_loot("tile", *(p[0] - n[i][0] * 0.8, y, p[1] - n[i][1] * 0.8), dir_yaw(*-n[i]))

    def canopy(self, m, d, n, length, y):
        S = self.S
        h = y + 3.6
        for k in (-1, 0, 1):
            c = m + d * k * (length / 2 - 2.0) + n * 0.9
            hbeam(S, L0, "metal_white", (c[0], y, c[1]), (c[0], h, c[1]), 0.25, 0.25, up=(d[0], 0, d[1]), tag="metal")
            a, b = c - n * 3.0, c + n * 1.6
            S.beam(L0, "metal_white", (a[0], h + 0.1, a[1]), (b[0], h + 0.1, b[1]), 0.18, 0.24)
        g = Polygon([tuple(m + d * u + n * v) for u, v in ((-length / 2, -2.6), (length / 2, -2.6), (length / 2, 2.6), (-length / 2, 2.6))])
        slab(S, L0, g, h + 0.42, 0.18, "roof_membrane", "metal_white", "metal_white", tag="metal")
        for k in np.arange(-length / 2 + 2, length / 2 - 1, 4.0):
            c = m + d * k - n * 0.6
            S.box(L0, "light_panel", (c[0], h + 0.2, c[1]), (0.1, 0.03, 0.9), yaw=dir_yaw(*d), skip="+y")
            S.light(L0, (c[0], h + 0.15, c[1]), COOL, 5.0, 11, kind=2, size=(0.2, 1.8))

    def old_platform(self):
        """The half of the island platform north-east of the station that is being rebuilt: two bare walls with rubble between."""
        S, l = self.S, self.l
        a, b = LineString(l.tracks["rail3"]), LineString(l.tracks["rail1"])
        p, t, s = resample(l.tracks["rail3"], 6.0)
        q = np.array([b.interpolate(b.project(Point(c))).coords[0] for c in p])
        m = (p + q) / 2
        w = np.linalg.norm(q - p, axis=1)
        ss, _ = F.to_st(m[:, 0], m[:, 1])
        k = (ss > 99) & (m[:, 0] < 90) & (w > 8.0)
        m, w, p, q = m[k], w[k], p[k], q[k]
        if len(m) < 3:
            return
        n = unit_rows(q - p)
        for sg in (-1, 1):
            line = m + n * (sg * (w / 2 - 2.05))[:, None]
            for piece in cut_line(line, [(x, x + 2.2) for x in np.arange(26, cum(line)[-1] - 6, 38)]):
                S.wall(L0, "concrete_board", dense(piece, 6.0), -0.2, 0.2, FLOOR - 0.1, FLOOR + 1.15, tag="concrete", box=True)
        L = cum(m)
        for x in np.arange(5, L[-1] - 4, 7.5):
            c = np.array([np.interp(x, L, m[:, 0]), np.interp(x, L, m[:, 1])])
            i = min(int(np.searchsorted(L, x)), len(m) - 1)
            hw = w[i] / 2 - 2.6
            c = c + n[i] * self.rng.uniform(-0.35, 0.35) * hw
            self.heap(c, self.rng.uniform(1.3, 2.3), self.rng.uniform(0.5, 1.1))
            if self.rng.random() < 0.5:
                e = c + unit(m[-1] - m[0]) * 3.4
                S.put(LD, ("barrier", "cone", "cone")[self.rng.integers(3)], e[0], FLOOR, e[1], self.rng.uniform(0, 6.28))
                S.add_loot("tile", e[0] + 0.9, FLOOR, e[1], self.rng.uniform(0, 6.28))

    def heap(self, c, r, h, mat="gravel_ballast", y=FLOOR):
        """Mound of rubble with collision."""
        S, n, rings = self.S, 11, 3
        P, T = [(c[0], y + h, c[1])], []
        for k in range(1, rings + 1):
            f = k / rings
            for j in range(n):
                a = 2 * math.pi * (j + 0.5 * (k % 2)) / n
                rr = r * f * self.rng.uniform(0.86, 1.12)
                P.append((c[0] + math.cos(a) * rr, y - 0.03 + h * max(0.0, (1 - f) ** 1.2) * self.rng.uniform(0.85, 1.15), c[1] + math.sin(a) * rr))
        for j in range(n):
            T.append((0, 1 + (j + 1) % n, 1 + j))
        for k in range(rings - 1):
            for j in range(n):
                a, b = 1 + k * n + j, 1 + k * n + (j + 1) % n
                d, e = a + n, b + n
                T += [(a, b, d), (b, e, d)]
        P, T = np.array(P), np.array(T)
        N = np.zeros_like(P)
        for i, j, k in T:
            g = np.cross(P[j] - P[i], P[k] - P[i])
            N[[i, j, k]] += g if g[1] > 0 else -g
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1] < 0
        T[g] = T[g][:, ::-1]
        S.mesh(L0, mat, P, N, P[:, [0, 2]], T, (235, 140, 0, 128))
        S.ctri("tile", P[T], "dirt")

    # ---- busway ----------------------------------------------------------------------------------------------------
    def busway(self):
        """The upper busway: a bank between retaining walls, a bridge over the tracks and a ramp down to grade."""
        S, l = self.S, self.l
        b = l.busway
        f = lambda xz: b.height(xz[:, 0], xz[:, 1])
        road = b.poly(-4.1, 4.1).difference(l.asphalt)
        over = l.cut.buffer(0.3)
        body = l.bus_solid.buffer(0.12)
        solid, deck = body.difference(over), b.poly().intersection(over)
        dn = lambda g: shapely.segmentize(g, 2.5)
        yaw = F.STATION_YAW
        # carriageway and raised strips beside it
        S.prism(L0, "asphalt", dn(road.intersection(shapely.union_all([solid, deck]))), 0, 0, slope=f, walls=False, tag="asphalt", angle=yaw, C=(255, 60, 0, 128))
        strips = shapely.union_all([solid, deck]).difference(road)
        hall = F.srect(F.HALL[0] - 16, F.HALL[1] + 30, -10.3, -1)        # the covered platform belongs to the station
        strips = strips.difference(hall).buffer(-0.12, join_style="mitre").buffer(0.12, join_style="mitre")
        S.prism(L0, "concrete_sidewalk", dn(strips), 0, 0.2, slope=f, walls=False, tag="concrete", angle=yaw)
        # kerbs only where the strips meet the carriageway
        edge = shapely.line_merge(shapely.union_all([dn(g) for g in shapely.get_parts(strips) if g.geom_type == "Polygon"]).boundary.intersection(road.buffer(0.02)))
        for g in shapely.get_parts(edge):
            if g.geom_type != "LineString" or g.length < 0.1:
                continue
            q = np.array(g.coords)
            k = int(np.argmax(np.linalg.norm(np.diff(q, axis=0), axis=1)))      # a line may begin with a bit across the end of a strip
            m, d = (q[k] + q[k + 1]) / 2, unit(q[k + 1] - q[k])
            h = f(q)
            S.strip(L0, "granite_curb", np.c_[q[:, 0], h, q[:, 1]], np.c_[q[:, 0], h + 0.2, q[:, 1]], flip=not road.buffer(0.02).contains(Point(m + np.array([-d[1], d[0]]) * 0.1)))
        street = l.asphalt.buffer(0.35)                                 # no wall where a street joins
        side = lambda xz: f(xz) + np.where(shapely.contains_xy(street, xz[:, 0], xz[:, 1]), -0.04, 0.2)
        for g in shapely.get_parts(solid):
            if g.geom_type == "Polygon" and g.area > 4:
                S.prism(L0, "concrete_panel", dn(g), 0, 0, slope=side, top=False, walls=False)
                ring = np.array(dn(g).exterior.coords)
                self.curtain(ring[::-1] if g.exterior.is_ccw else ring, -0.9, side(ring[::-1] if g.exterior.is_ccw else ring), "concrete_panel")
        # bridge over the tracks: slab with ribs and end beams
        for g in shapely.get_parts(deck):
            if g.geom_type != "Polygon" or g.area < 8:
                continue
            S.prism(L0, "concrete_smooth", dn(g), -0.75, 0.2, slope=f, top=False, bottom=True, tag="concrete")
        i0 = [i for i, p in enumerate(b.xz) if deck.contains(Point(p))]
        for i in i0[::2]:
            if b.y[i] - 1.3 < WIRE + 0.1:
                continue                                                        # the wires pass there
            a, c = b.edge(-3.9)[i], b.edge(3.9)[i]
            S.beam(L0, "concrete_smooth", (a[0], b.y[i] - 1.0, a[1]), (c[0], b.y[i] - 1.0, c[1]), 0.5, 0.6, tag="concrete")
        # parapets: glass block screen on the campus side, coloured panels on the bridge and on the ramp
        self.rib = b
        c = np.array([b.edge(d) for d in (-b.half, b.half)])
        i = lambda x, z: int(np.argmin(np.hypot(*(b.xz - (x, z)).T)))
        iA, iB, iC = 3, i(-3.0, 160.0), i(28.5, 207.2)          # from here on the ramp is as low as the street that joins it
        outer = {}
        for sg, k in ((-1, 0), (1, 1)):
            outer[sg] = c[k]
        line = outer[-1][iA:iB + 1] if self.is_campus(outer[-1][iA + 5], b.xz[iA + 5]) else outer[1][iA:iB + 1]
        other = outer[1] if line is outer[-1] else outer[-1]
        campus_sg = -1 if np.allclose(line[0], outer[-1][iA]) else 1
        y = b.y[iA:iB + 1] + 0.2
        self.parapet(line, y, campus_sg, screen=True)
        # the same side over the bridge and down the ramp
        self.parapet(outer[campus_sg][iB:iC], b.y[iB:iC] + 0.2, campus_sg)
        i1 = i(8.0, 156.0)
        self.parapet(outer[-campus_sg][i1:iC], b.y[i1:iC] + 0.2, -campus_sg)
        # railing on the edge of the bank towards the tracks is the parapet of the retaining wall
        for k in range(iA + 4, iB, 14):
            p = outer[campus_sg][k] + (b.xz[k] - outer[campus_sg][k]) * 0.13
            S.put(LD, "lamp_street", p[0], b.y[k] + 0.2, p[1], dir_yaw(*(b.xz[k] - p)))

    def is_campus(self, p, c):
        """North-west of the centreline."""
        return (p - c) @ np.array([-0.74, -0.67]) > 0

    def curtain(self, ring, y0, y1, mat):
        """Vertical wall down from a polygon outline (clockwise from above has its front outside)."""
        A = np.c_[ring[:, 0], np.full(len(ring), y0), ring[:, 1]]
        B = np.c_[ring[:, 0], y1, ring[:, 1]]
        self.S.busway_walls = getattr(self.S, "busway_walls", []) + [(np.array(ring), np.broadcast_to(y1, len(ring)))]      # for outdoor_murals
        a = 0.5 * np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1])
        self.S.strip(L0, mat, A, B, flip=a > 0, tag="concrete")

    def parapet(self, p, y, sg, screen=False):
        S = self.S
        a, b = sorted((0.0, -0.28 * sg))
        S.wall(L0, "concrete_smooth" if screen else "concrete_panel", p, a, b, y, y + 1.0, tag="concrete", box=True)
        S.wall(LD, "metal_white" if screen else "metal_galvanized", p, a - 0.03, b + 0.03, y + 1.0, y + 1.06, tag=None, under=True)
        q = offset_points(p, -0.14 * sg)
        P = np.c_[q[:, 0], y + 1.06, q[:, 1]]
        if screen:
            S.strip(L0, "world_glass_block", P, P + (0, 2.35, 0))
            S.strip(L0, "world_glass_block", P, P + (0, 2.35, 0), flip=True)
            S.tube(L0, "metal_white", P + (0, 2.38, 0), 0.05, 6, caps=False)
            S.tube(LD, "metal_white", P + (0, 1.2, 0), 0.03, 6, caps=False)
            for v in P[::1]:
                S.box(LD, "metal_white", v + (0, 1.18, 0), (0.045, 1.2, 0.045), skip="-y+y")
            for u, v in zip(P[:-1], P[1:]):
                d = v - u
                S.cbox("tile", ((u + v) / 2)[[0, 1, 2]] + (0, 1.2, 0), (0.05, 1.25, np.linalg.norm(d[[0, 2]]) / 2 + 0.02), dir_yaw(d[0], d[2]), "glass")
        else:
            S.tube(LD, "metal_galvanized", P + (0, 0.3, 0), 0.03, 6, caps=False)
            for v in P[::2]:
                S.box(LD, "metal_galvanized", v + (0, 0.15, 0), (0.02, 0.15, 0.02), skip="-y+y")

    # ---- light rail portal and road underpass ----------------------------------------------------------------------
    def from_street(self, a, b, lift, reach=10.0):
        """Ramps begin at the height of the street, which is not level: returns f(y, p) that leads the profile y of a ramp
        to the surface `lift` above the terrain on the line a-b. It ends a trace above it, so that no crack can open."""
        k = a + (b - a) * np.linspace(0, 1, 40)[:, None]
        h = self.T(k[:, 0], k[:, 1])
        over = 0.004 + max(0.0, float((h - np.linspace(h[0], h[-1], 40)).max()))
        n = unit(np.array([-(b - a)[1], (b - a)[0]]))

        def f(y, p):
            p = np.asarray(p, float)
            w = np.clip(1 - np.abs((p - a) @ n) / reach, 0, 1)
            w = w * w * (3 - 2 * w)
            return y * (1 - w) + (self.T(p[..., 0], p[..., 1]) + lift + over) * w
        return f

    def apron(self, line, y, n, material, C):
        """Closes the front of a ramp below its first line, seen from the street."""
        (a, b), (p, q) = line, y
        self.S.flat(L0, material, self.facing([(a[0], p - 0.12, a[1]), (b[0], q - 0.12, b[1]), (b[0], q, b[1]), (a[0], p, a[1])], n), C=C)

    def portal(self):
        """The E branch leaves its tunnel in the middle of Huntington Avenue: a ramp between walls."""
        S, l = self.S, self.l
        g = np.array(l.portal.exterior.coords)[:4]                 # west north, east north, east south, west south
        wn, en, es, ws = g
        L = np.linalg.norm(en - wn)
        d = unit((en + es) / 2 - (wn + ws) / 2)
        y0, y1, bed = -0.30, -5.15, -0.30
        begin = self.from_street(wn, ws, bed)
        prof = lambda s, p: begin(np.interp(s, [0, 6, L - 8, L], [y0, y0 - 0.08, y1, y1]), p)
        s = np.linspace(0, L, 16)
        A, B = wn + (en - wn) * (s / L)[:, None], ws + (es - ws) * (s / L)[:, None]
        P = lambda a, y: np.c_[a[:, 0], y, a[:, 1]]
        yA, yB = prof(s, A), prof(s, B)
        S.strip(L0, "gravel_ballast", P(A, yA), P(B, yB), flip=True, tag="dirt", C=(210, 90, 0, 128))
        self.apron(np.array([wn, ws]), np.array([yA[0], yB[0]]), -d, "gravel_ballast", (210, 90, 0, 128))
        for a, y, sg in ((A, yA, 1), (B, yB, -1)):
            h = np.maximum(self.T(a[:, 0], a[:, 1]), F.ROAD)
            S.wall(L0, "concrete_smooth", a, *sorted((0.3 * sg, -0.02 * sg)), y - 0.3, h + 0.95, tag="concrete")
            self.fences.append((offset_points(a, -0.12 * sg), h))
        # tunnel stub
        e0, e1, h = A[-1], B[-1], -0.75
        deep = 14.0
        v = lambda p, k: (p[0], k, p[1])
        a, b = e0 + d * deep, e1 + d * deep
        C = (110, 120, 0, 110)
        S.flat(L0, "gravel_ballast", [v(e0, y1), v(e1, y1), v(b, y1), v(a, y1)], C=C)
        S.cquad("tile", v(e0, y1), v(e1, y1), v(b, y1), v(a, y1), "dirt")
        t = unit(e1 - e0)
        for p, q, n in ((e0, a, t), (e1, b, -t)):
            f = self.facing([v(p, y1), v(q, y1), v(q, h), v(p, h)], n)
            S.flat(L0, "concrete_board", f, C=C)
            S.cquad("tile", *f, "concrete")
        f = [v(e0, h), v(e1, h), v(b, h), v(a, h)]
        S.flat(L0, "concrete_smooth", f if np.cross(np.subtract(f[1], f[0]), np.subtract(f[2], f[1]))[1] < 0 else f[::-1], C=C)
        gy = float(max(self.T(*e0), self.T(*e1), F.ROAD))
        S.wall(L0, "concrete_smooth", np.array([e0, e1]), -0.3, 0.3, h - 0.02, gy + 1.0, under=True)
        S.light(L0, (*(((e0 + e1) / 2 + d * 5)),)[:1] + (h - 0.4,) + (*(((e0 + e1) / 2 + d * 5)),)[1:], WARM, 3.0, 12)
        import outdoor_trains as X
        row = []
        for n in ("west", "east"):                                              # a tube for each track, like at the ends of the railway
            t0 = l.tram_tracks[n][0]
            half, top = X.SIZE["train_green_car"][1:]
            row.append(dict(p=t0 + d * np.arange(0, 120, 2.0)[:, None], half=half + 0.35, top=top + 0.24, s=np.arange(0.0, X.PORTAL + 1, 6.0)))
        self.tubes(a, b, d, h, row, lambda s: np.full(np.shape(s), y1))
        self.portal_y = prof
        self.portal_geo = (wn, en, ws, es, L)

    def underpass(self):
        """Huntington Avenue dips under Massachusetts Avenue: a ramp down to a dark mouth."""
        S, l = self.S, self.l
        g = l.underpass
        d = unit(np.array([271.4 - 204.6, -405.3 + 330.5]))
        o = np.array([207.5, -323.0])
        L = 100.0
        west, *_, east = np.array(g.exterior.coords)[:-1]                       # the line where the ramp leaves the street
        begin = self.from_street(west, east, F.ROAD)
        y = lambda xz: begin(np.interp((np.asarray(xz) - o) @ d, [-9, 2, 74, L], [F.ROAD, F.ROAD - 0.1, -4.6, -4.9]), np.asarray(xz))
        dn = shapely.segmentize(g, 6.0)
        S.prism(L0, "asphalt", dn, 0, 0, slope=y, walls=False, tag="asphalt", C=(225, 60, 0, 128))
        ring = np.array(shapely.geometry.polygon.orient(dn, 1.0).exterior.coords)
        cx = np.array(g.centroid.coords[0])
        for a, b in zip(ring[:-1], ring[1:]):
            m, e = (a + b) / 2, unit(b - a)
            s = (m - o) @ d
            head = abs(e @ d) < 0.75
            if head and s < 20:                                         # the entrance from the street
                self.apron(np.array([a, b]), y(np.array([a, b])), -d, "asphalt", (225, 60, 0, 128))
                continue
            h = max(float(self.T(*m)), F.ROAD) + 0.95
            n = np.array([-e[1], e[0]])
            if n @ (cx - m) < 0:
                n = -n
            low = float(min(y(a), y(b)))
            if head:
                f = self.facing([(a[0], low, a[1]), (b[0], low, b[1]), (b[0], -0.9, b[1]), (a[0], -0.9, a[1])], n)
                S.flat(L0, "metal_black", f, C=(20, 0, 0, 100))
            S.wall(L0, "concrete_panel", np.array([a, b]), *sorted((0.02, 0.3) if np.array([-e[1], e[0]]) @ n < 0 else (-0.3, -0.02)), -0.95 if head else low - 0.2, h, tag="concrete")
            if head:
                S.cquad("tile", (a[0], low, a[1]), (b[0], low, b[1]), (b[0], h, b[1]), (a[0], h, a[1]), "concrete")

    # ---- fences ----------------------------------------------------------------------------------------------------
    def chain_link(self):
        """Fences behind the parapets. They stop at the exits and at buildings."""
        S, l = self.S, self.l
        hole = shapely.union_all([e["pad"].buffer(0.1) for e in l.exits] + [l.solid.buffer(0.3), F.srect(-3, 124, -22, 80), l.busway.poly().buffer(0.4), l.asphalt.buffer(-0.3)])
        for p, h in self.fences:
            line = LineString(p)
            s = cum(p)
            if shapely.intersects(self.high, line) and h.max() > 1.5:
                continue
            for g in shapely.get_parts(line.difference(hole)):
                if g.geom_type != "LineString" or g.length < 1.0:
                    continue
                q = dense(np.array(g.coords), 6.0)
                y = self.T(q[:, 0], q[:, 1])
                self.mesh_fence(q, y, 2.3, step=3.0)


def unit_rows(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
