"""Playground beside SquashBusters: a floor of coloured rubber like a harbour with islands, two towers with a bridge and a slide,
swings, a climbing rock, hills and riders.

Only place, size and "coloured rubber floor" come from the research notes, the design is ours. The solid pieces are cover in a wide open corner.
"""
import math

import numpy as np
import shapely
from shapely.affinity import rotate, scale
from shapely.geometry import LineString, Point

from outdoor_mesh import dir_yaw, frame, yaw_matrix
from outdoor_parts import railing, stair
from outdoor_site import At

G, PLAY = ("tile", "furniture"), ("tile", "play")
SEA, GRASS, BEACH, RED = "world_play_blue", "world_play_green", "world_play_sand", "track_rubber"
STEEL = "metal_galvanized"
ALONG = math.atan2(18.0, 21.0)                                      # local right: along the path at the football field
TOWER, SWING, ROCK = np.array([236.5, 87.6]), np.array([249.8, 91.4]), np.array([231.2, 104.6])
HILLS = [(243.6, 102.4, 3.1, 0.95), (226.4, 83.2, 2.6, 0.75)]       # x, z, radius, height
RIDERS = [(224.4, 95.4, 1.2, "whale"), (227.0, 97.6, 2.0, "boat")]
SEATS = [(221.6, 90.4), (223.3, 101.0), (226.3, 111.4)]


def oval(c, rx, rz):
    return rotate(scale(Point(*c).buffer(1, 14), rx, rz), math.degrees(ALONG))


def regions(add, ground):
    """The floor, topmost colours first; ground is the outline of the playground."""
    on = lambda g: shapely.union_all(g).intersection(ground)
    t = At(None, None, TOWER[0], 0, TOWER[1], ALONG)
    trail = [Point(*np.array([224.0 + 1.25 * k, 76.6 + 0.55 * k + 0.35 * math.sin(k * 1.9)])).buffer(0.42, 6) for k in range(7)]
    trail += [Point(*(ROCK + (TOWER - ROCK) * f + (0.5 * math.sin(f * 11), 0))).buffer(0.42, 6) for f in np.linspace(0.30, 0.62, 5)]
    waves = []
    for x, z, n in ((243.5, 109.6, 4), (232.6, 114.6, 3), (253.0, 100.6, 3), (229.0, 69.4, 4), (238.6, 76.6, 3)):
        s = np.linspace(0, 1, n * 8 + 1)
        w = At(None, None, x, 0, z, ALONG)
        for o in (0.0, 0.75):
            waves.append(LineString([w.xz(1.15 * n * (v - 0.5) + o * 0.5, 0.17 * math.sin(v * n * 2 * math.pi) + o) for v in s]).buffer(0.085, 3))
    beach = [oval(t.xz(0.2, 0.3), 7.0, 4.5), oval(SWING, 4.9, 2.7), oval(ROCK, 3.3, 2.7)]
    grass = [g.buffer(1.25, 10) for g in beach] + [Point(x, z).buffer(r + 0.8, 14) for x, z, r, _ in HILLS]
    add("play", on(beach), BEACH, 0.0)
    add("play", on(grass), GRASS, 0.0)
    add("play", on(trail), RED, 0.0)
    add("play", on(waves), BEACH, 0.0)
    add("play", ground, SEA, 0.0)


class Playground:
    def __init__(self, S):
        self.S, self.P = S, S.furniture.p
        S.section(PLAY, "exterior", 300)

    def build(self):
        self.towers()
        self.swings()
        self.rock()
        for h in HILLS:
            self.hill(*h)
        for r in RIDERS:
            self.rider(*r)
        for q in SEATS:
            self.P.put(G, "bench_campus", *q, dir_yaw(*(TOWER - q)), 0.95, cover=0.5)

    def reserve(self, poly, top, cover=None):
        self.P.block(poly.buffer(0.35), top)
        c = poly.centroid
        self.P.mark(c.x, c.y, math.sqrt(poly.area / math.pi))
        if cover:
            self.P.cover.append((c.x, c.y, cover, ALONG))

    # ---- two towers ---------------------------------------------------------------------------------------------------
    def towers(self):
        S, y = self.S, self.P.y(*TOWER)
        t = At(S, PLAY, TOWER[0], y, TOWER[1], ALONG)
        D, W, A, B = 1.40, 0.92, -2.9, 2.9                          # height of the decks, half their width, places of the towers

        def panel(a, side, gap, mat, h0=D + 0.04, h1=D + 0.95):
            """Plate between two posts, with an opening in its middle."""
            e = W - 0.055
            for c, h in ([(0, e)] if not gap else [(s * (gap / 2 + e) / 2, (e - gap / 2) / 2) for s in (-1, 1)]):
                m, k = (h0 + h1) / 2, (h1 - h0) / 2
                at, half = {"l": ((a - W, m, c), (0.02, k, h)), "r": ((a + W, m, c), (0.02, k, h)), "f": ((a + c, m, -W), (h, k, 0.02)), "b": ((a + c, m, W), (h, k, 0.02))}[side]
                t.box(mat, at, half, tag="plastic")

        for a, roof in ((A, "plastic_red"), (B, "plastic_blue")):
            for i in (-1, 1):
                for k in (-1, 1):
                    t.tube(STEEL, [(a + i * W, -0.3, k * W), (a + i * W, 3.40, k * W)], 0.055, 8)
                    t.hull((a + i * W, 1.7, k * W), (0.05, 1.7, 0.05), "metal")
            t.box("metal_grey", (a, D - 0.05, 0), (W, 0.05, W), tag="metal")
            e, lo, hi = 1.24, 3.28, 4.30
            c = [(-e, e), (e, e), (e, -e), (-e, -e)]
            for q0, q1 in zip(c, c[1:] + c[:1]):
                f = t.pts([(a + q0[0], lo, q0[1]), (a + q1[0], lo, q1[1]), (a, hi, 0)])
                S.flat(PLAY, roof, f, double=True)
                S.ctri("tile", [f], "plastic")
            t.tube(STEEL, [(a, hi - 0.1, 0), (a, hi + 0.35, 0)], 0.02, 6)
        panel(A, "l", 0, "plastic_red")
        panel(A, "b", 0, "plastic_white")
        panel(A, "f", 1.02, "plastic_white")
        panel(A, "r", 1.14, "plastic_white")
        panel(A, "b", 0, "plastic_blue", 0.10, D - 0.18)            # counter below the deck
        panel(B, "l", 1.14, "plastic_white")
        panel(B, "f", 0, "plastic_blue")
        panel(B, "b", 0.68, "plastic_white")
        panel(B, "f", 0, "plastic_red", 0.10, D - 0.18)
        # stair to the first tower
        run = 7 * 0.30
        foot, d = t.p(A, 0, -W - 0.02 - run), t.dir(0, 1)
        stair(S, PLAY, "metal_grey", foot, d, 0.96, D, risers=8, side_mat="plastic_red")
        for s in (-1, 1):
            railing(S, PLAY, STEEL, [t.p(A + s * 0.50, 0.0, -W - 0.02 - run), t.p(A + s * 0.50, D, -W - 0.06)], h=0.92, rails=(0.92, 0.50))
        # bridge
        l = B - A - 2 * W
        n = 12
        for k in range(n):
            t.box("wood_oak", (-l / 2 + (k + 0.5) * l / n, D - 0.025, 0), (l / n / 2 - 0.014, 0.025, 0.56))
        for s in (-1, 1):
            t.box(STEEL, (0, D - 0.09, s * 0.46), (l / 2, 0.04, 0.03))
            railing(S, PLAY, STEEL, [t.p(-l / 2, D, s * 0.55), t.p(l / 2, D, s * 0.55)], h=0.95, rails=(0.95, 0.10), post=2.1, balusters=0.12)
        t.hull((0, D - 0.05, 0), (l / 2, 0.05, 0.58), "wood")
        # slide
        w, prof = 0.29, [(W, D + 0.005), (W + 0.28, D - 0.02), (W + 2.10, 0.44), (W + 2.50, 0.31), (W + 3.05, 0.28)]
        for (b0, h0), (b1, h1) in zip(prof[:-1], prof[1:]):
            q = t.pts([(B - w, h0, b0), (B - w, h1, b1), (B + w, h1, b1), (B + w, h0, b0)])
            S.flat(PLAY, "metal_brushed", q, double=True)
            S.cquad("tile", *q, "metal")
            for s in (-1, 1):
                k = t.pts([(B + s * w, h0 - 0.03, b0), (B + s * w, h1 - 0.03, b1), (B + s * w, h1 + 0.19, b1), (B + s * w, h0 + 0.19, b0)])
                S.flat(PLAY, "plastic_red", k, double=True)
                S.cquad("tile", *k, "plastic")
        for s in (-1, 1):
            t.tube("plastic_red", [(B + s * w, h + 0.19, b) for b, h in prof], 0.032, 6)
            t.tube(STEEL, [(B + s * (w - 0.03), -0.2, W + 2.45), (B + s * (w - 0.03), 0.31, W + 2.45)], 0.025, 6)
        # climbing ramp at the second tower, with holds
        r = At(S, PLAY, TOWER[0], y, TOWER[1], ALONG + math.pi / 2)  # its back is our left
        p, q = -(B + W + 0.03), -(B + W + 2.0)
        r.side(GRASS, [(p, -0.06), (p, D), (q, 0.01), (q, -0.06)], -0.84, 0.84, tag="plastic")
        u = np.array([p - q, D]) / math.hypot(p - q, D)
        rng = np.random.default_rng(4)
        for k in range(9):
            f, o = (k + 0.7) / 9.4, rng.uniform(-0.62, 0.62)
            c = (o, f * D + 0.02 * u[0], q + f * (p - q) - 0.02 * u[1])
            r.S.box(PLAY, ("plastic_red", "plastic_blue", "plastic_white")[k % 3], r.p(*c), (0.075, 0.05, 0.035), rot=r.R @ frame((math.cos(k), u[1] * math.sin(k), u[0] * math.sin(k)), (0, u[0], -u[1])))
        for a0, a1, b0, b1, top in ((A - W, B + W, -W, W, 4.4), (A - 0.6, A + 0.6, -W - 2.4, -W, 2.4), (B - 0.5, B + 0.5, W, W + 3.3, 1.6), (B + W, B + W + 2.1, -0.9, 0.9, 1.5)):
            self.reserve(t.rect(a0, a1, b0, b1), top)
        self.P.cover.append((*TOWER, 2.4, ALONG))
        for a, h, b in ((0.6, 0.0, 0.2), (B, D, -0.35), (A - 1.7, 0.0, 0.4)):
            S.add_loot("tile", *t.p(a, h, b), ALONG + a)

    # ---- swings --------------------------------------------------------------------------------------------------------
    def swings(self):
        S, y = self.S, self.P.y(*SWING)
        t = At(S, PLAY, SWING[0], y, SWING[1], ALONG)
        top, bay = 2.42, 2.65
        t.tube("plastic_blue", [(-bay - 0.12, top, 0), (bay + 0.12, top, 0)], 0.048, 8)
        t.hull((0, top, 0), (bay, 0.045, 0.045), "metal")
        for a in (-bay, 0, bay):
            for s in (-1, 1):
                q = t.pts([(a, top, 0), (a, -0.2, s * 0.98)])
                S.tube(PLAY, STEEL, q, 0.036, 8, caps=False)
                S.cbox("tile", q.mean(0), (np.linalg.norm(q[1] - q[0]) / 2, 0.035, 0.035), frame(q[1] - q[0]), "metal")
        for k, a in enumerate((-1.92, -0.74, 0.74, 1.92)):
            sway = 0.10 * math.sin(k * 2.3)
            for s in (-0.22, 0.22):
                t.tube(STEEL, [(a + s, top - 0.04, 0), (a + s, 0.50, sway)], 0.0075, 4, caps=False)
            t.box("rubber_black", (a, 0.49, sway), (0.235, 0.016, 0.085))
        self.reserve(t.rect(-bay - 0.2, bay + 0.2, -1.1, 1.1), 2.6)

    # ---- climbing rock --------------------------------------------------------------------------------------------------
    def rock(self):
        """Faceted granite boulder with coloured holds."""
        S, y = self.S, self.P.y(*ROCK)
        rng, n = np.random.default_rng(11), 13
        rings = [(-0.15, 1.04), (0.45, 1.02), (1.05, 0.94), (1.60, 0.76), (2.02, 0.46)]
        V = []
        for i, (h, r) in enumerate(rings):
            a = (np.arange(n) + 0.5 * (i % 2)) / n * 2 * math.pi
            k = r * (1 + rng.uniform(-0.075, 0.075, n))
            V.append(np.c_[np.cos(a) * 2.15 * k, h + rng.uniform(-0.09, 0.09, n) * (i > 0), np.sin(a) * 1.45 * k])
        V = [v @ yaw_matrix(ALONG + 0.5).T + (ROCK[0], y, ROCK[1]) for v in V]
        tip = np.array([ROCK[0] + 0.1, y + 2.17, ROCK[1]])
        tri = []
        for i in range(len(V) - 1):
            lo, hi, o = V[i], V[i + 1], i % 2
            for j in range(n):
                k = (j + 1) % n
                tri += [(lo[j], hi[j], lo[k]), (hi[j], hi[k], lo[k])] if not o else [(lo[j], hi[k], lo[k]), (lo[j], hi[j], hi[k])]
        tri += [(V[-1][j], tip, V[-1][(j + 1) % n]) for j in range(n)]
        tri = np.array(tri)
        for f in tri:
            S.flat(PLAY, "granite_grey", f)
        S.ctri("tile", tri, "concrete")
        nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn /= np.linalg.norm(nn, axis=1)[:, None]
        for i, f in enumerate(rng.choice(2 * n * 3, 22, replace=False)):
            m, d = tri[f].mean(0), nn[f]
            if m[1] > y + 0.25:
                S.box(PLAY, ("plastic_red", "plastic_blue", "plastic_white")[i % 3], m + d * 0.02, (0.045, 0.05, 0.075), rot=frame(d, (0.3, 1, 0.2)))
        self.reserve(oval(ROCK, 2.3, 1.7), 2.2, 2.0)
        S.add_loot("tile", ROCK[0] - 2.3, y, ROCK[1] + 1.9, 0.8)

    # ---- hills and riders ------------------------------------------------------------------------------------------------
    def hill(self, x, z, r, h):
        S, y, n = self.S, self.P.y(x, z), 28
        f = np.array([0.0, 0.16, 0.32, 0.46, 0.60, 0.74, 0.88, 1.0])
        k = 0.5 + 0.5 * np.cos(np.pi * f)
        slope = -0.5 * np.pi * np.sin(np.pi * f) * h / r
        a = np.linspace(0, 2 * math.pi, n + 1)
        c, s = np.cos(a)[None], np.sin(a)[None]
        P = np.stack([x + c * r * f[:, None], np.broadcast_to((y + h * k - 0.012 * (f == 1))[:, None], (len(f), n + 1)), z + s * r * f[:, None]], -1)
        N = np.stack([-slope[:, None] * c, np.ones((len(f), n + 1)), -slope[:, None] * s], -1)
        N /= np.linalg.norm(N, axis=2)[..., None]
        for lo, hi, mat in ((0, 3, RED), (3, 7, GRASS)):
            T = []
            for i in range(lo, hi):
                b = (i - lo) * (n + 1) + np.arange(n)
                if i:
                    T.append(np.c_[b, b + 1, b + n + 2])
                T.append(np.c_[b, b + n + 2, b + n + 1])
            T, Q = np.concatenate(T), P[lo:hi + 1].reshape(-1, 3)
            up = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]])[:, 1] < 0
            T[up] = T[up][:, ::-1]
            S.mesh(PLAY, mat, Q, N[lo:hi + 1].reshape(-1, 3), Q[:, [0, 2]], T)
            S.ctri("tile", Q[T], "plastic")
        self.reserve(Point(x, z).buffer(r), h)

    def rider(self, x, z, yaw, kind):
        S, y = self.S, self.P.y(x, z)
        t = At(S, PLAY, x, y, z, yaw)
        a = np.linspace(0, 4.5 * 2 * math.pi, 46)
        t.tube("metal_black", np.c_[0.085 * np.cos(a), 0.02 + 0.38 * a / a[-1], 0.085 * np.sin(a)], 0.013, 5)
        t.tube(STEEL, [(0, -0.05, 0), (0, 0.03, 0)], 0.17, 14)
        body = dict(whale=[(-0.50, 0.56), (-0.36, 0.43), (-0.05, 0.40), (0.30, 0.46), (0.54, 0.57), (0.66, 0.92), (0.50, 0.82), (0.38, 0.68), (0.20, 0.79), (-0.05, 0.88), (-0.30, 0.86), (-0.46, 0.73)],
                    boat=[(-0.66, 0.84), (-0.42, 0.42), (0.38, 0.42), (0.52, 0.80), (0.30, 0.68), (-0.34, 0.68)])[kind]
        t.side(dict(whale="plastic_blue", boat="plastic_red")[kind], body, -0.10, 0.10)
        t.box("plastic_white", (0, body[-1][1] * 0 + (0.86 if kind == "whale" else 0.71), 0.10), (0.15, 0.025, 0.17))
        t.tube(STEEL, [(-0.24, 0.98, -0.22), (0.24, 0.98, -0.22)], 0.016, 6)
        t.tube(STEEL, [(0, 0.62, -0.22), (0, 0.98, -0.22)], 0.016, 6)
        t.hull((0, 0.46, 0), (0.12, 0.44, 0.5), "plastic")
        self.reserve(Point(x, z).buffer(0.7), 1.0)


def build(S, layout, ground):
    Playground(S).build()
