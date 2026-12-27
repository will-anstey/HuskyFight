"""Places with a character of their own: the lot where White Hall stood, artworks, memorial, ponds, light rail stop.

All artworks are original pieces of ours; only position, size and kind come from the research notes.
"""
import math

import numpy as np
import shapely
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon

import outdoor_site as B
from outdoor_mesh import dir_yaw, yaw_matrix
from outdoor_parts import decal, unit
from outdoor_site import At
from outdoor_text import text

WL = "white_lot"
SITE, CABIN = (WL, "site"), (WL, "cabin")
G, ART = ("tile", "furniture"), ("tile", "art")
WARM, COOL = (1.0, 0.84, 0.62), (0.93, 0.97, 1.0)

LOT = [(-213.5, -146.5), (-209, -137), (-206, -126), (-203.5, -119.5), (-199.5, -107), (-196.5, -99.5), (-190.5, -85.5), (-211.5, -74), (-221.5, -79), (-232, -86), (-243, -91.5), (-239, -99.5), (-232, -99), (-237, -108),
       (-226, -133), (-222, -143)]
HUNT = unit(np.array([-21.0, 11.5]))            # along Huntington Avenue to the south-west
PIT = np.array([-221.5, -107.5])
PIT_YAW, DEEP = dir_yaw(0.32, 0.947), 1.15
PONDS = [rotate(scale(Point(107, -22).buffer(1, 16), 5.4, 3.5), 62), rotate(scale(Point(112, -6).buffer(1, 16), 6.8, 2.5), 74)]
MEMORIAL, MEM_YAW = np.array([-86.0, 153.0]), dir_yaw(-0.7071, 0.7071)
PETALS = [rotate(scale(Point(0, -2.7).buffer(1, 10), 0.62, 1.75), k * 45, origin=(0, 0)) for k in range(8)]
PAINT = {n: "world_paint_" + n for n in ("navy", "teal", "gold", "red", "cream")}


def pit():
    t = At(None, None, PIT[0], 0, PIT[1], PIT_YAW)
    return t, t.rect(-6.5, 6.5, -5.5, 5.5)


def regions(l, add):
    """Ground of these places, cut into the plane before lawns and paving."""
    bad = shapely.union_all([l.asphalt.buffer(0.2), l.void.buffer(0.2), *[a.buffer(0.3) for _, a in l.aprons]])
    free = lambda g, r=0.3: g.difference(shapely.union_all([l.solid.buffer(r), bad]))
    t, hole = pit()
    q = np.array([t.xz(6.5, 0), t.xz(11.5, 0), t.xz(6.5, 1)])
    plane = tuple(np.linalg.solve(np.c_[q, np.ones(3)], [-DEEP, 0.0, -DEEP]))
    add("pit", hole, "dirt", -DEEP, riser="dirt")
    add("pit", t.rect(6.5, 11.5, -2.4, 2.4), "dirt", plane=plane, riser="dirt")
    add("white_lot", Polygon(LOT), "world_gravel_path", 0.0, dirt=70)
    for p in PONDS:
        add("water", free(p, 0.8), "water", -0.14, riser="granite_grey")
        add("pond_rim", free(p.buffer(0.42), 0.4), "granite_grey", 0.05, riser="granite_grey")
    m = At(None, None, MEMORIAL[0], 0, MEMORIAL[1], MEM_YAW)
    add("memorial", free(shapely.union_all([m.rect(a, a + 0.35, -4.6, 0.4) for a in (-6.9, -2.4, 2.05, 6.55)])), "brick_paver_red", 0.0, angle=MEM_YAW)
    add("memorial", free(m.rect(-6.9, 6.9, -4.6, 0.4)), "granite_setts", 0.0, angle=MEM_YAW)
    add("petals", [free(translate(p, -12, 94)) for p in PETALS] + [free(Point(-12, 94).buffer(0.55))], "world_paver_light", 0.0)


class Places:
    def __init__(self, S, l):
        self.S, self.l, self.P = S, l, S.furniture.p
        S.section(ART, "exterior", 420)

    def build(self):
        self.white_lot()
        self.memorial()
        self.pond_planting()
        self.art()
        self.bench()
        self.pergolas()
        self.platforms()
        self.pylon()
        self.gap_roof()
        self.walls()

    # ---- the White Hall lot ----------------------------------------------------------------------------------------
    def white_lot(self):
        S, P, y = self.S, self.P, self.P.y
        S.names[WL] = "White Hall lot"
        S.section(SITE, "exterior")
        S.section(CABIN, "exterior", 90, 0)
        S.floors[WL].append(dict(level=0, y=0.64, ceiling=3.05))
        # hoarding along Forsyth Street and Huntington Avenue, wire fence behind
        street, back = LOT[:8], LOT[7:] + LOT[:1]
        run = lambda q: np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(q, float), axis=0).T))]
        L, Lb = run(street), run(back)
        g0 = L[3] + 3.2
        B.hoarding(S, WL, SITE, street, PAINT["navy"], y, gaps=[(g0, g0 + 6.0)], seed=3)
        line = LineString(street)
        a, b = [np.array(line.interpolate(v).coords[0]) for v in (g0, g0 + 6.0)]
        B.gate(S, WL, SITE, a, b, y, 1.15)
        B.mesh_fence(S, WL, SITE, back, y, gaps=[(15.0, 17.6), (Lb[5] + 3.0, Lb[5] + 6.0)], screen="fabric_navy")
        self.panel(line, L)
        # machine in its pit, heaps of what it dug out
        t, _ = pit()
        c = t.p(-1.2, 0, 0.8)
        B.excavator(S, SITE, c[0], y(c[0], c[2]), c[2], PIT_YAW + 1.75, 0.55)
        for x, z, rx, rz, h, m, s in ((-220, -127.5, 5.2, 3.8, 2.3, "world_gravel_path", 4), (-214.5, -84.0, 4.6, 3.2, 1.9, "dirt", 7), (-231.0, -112.5, 3.6, 2.6, 1.6, "dirt", 9), (-215.5, -138.0, 3.0, 2.6, 1.5, "gravel_ballast", 12)):
            P.block(B.mound(S, SITE, m, x, z, y(x, z) - 0.03, rx, rz, h, s, yaw=s * 0.7), h)
        # offices along Huntington Avenue, their doors face the lot
        n = np.array([HUNT[1], -HUNT[0]])
        n = n if n[1] < 0 else -n
        for s, d, op in ((5.6, 2.6, False), (14.2, 2.6, True)):
            x, z = np.array(LOT[6], float) + HUNT * s + n * d
            B.trailer(S, WL, SITE, CABIN, x, y(x, z), z, dir_yaw(*n), op)
            P.block(Point(x, z).buffer(3.4), 3.2)
        # containers, pipes, stacks and barriers to fight behind
        for x, z, a, m, op in ((-227.5, -96.5, 1.95, PAINT["teal"], True), (-206.5, -131.0, -0.37, PAINT["red"], False), (-224.0, -137.0, 0.40, "world_plywood_orange", False)):
            B.container(S, SITE, x, y(x, z), z, a, m, op)
        B.pipes(S, SITE, -211.5, y(-211.5, -96.5), -96.5, 0.65, 3)
        B.pipes(S, SITE, -206.8, y(-206.8, -106.5), -106.5, 1.5, 1)
        for x, z, a, k, h in ((-212.0, -118.5, 0.3, "timber", 1.15), (-203.8, -96.8, 1.2, "blocks", 1.0), (-205.4, -98.6, 1.3, "blocks", 0.85), (-218.0, -91.5, 0.5, "boards", 1.3), (-226.8, -121.0, 0.9, "boards", 0.9), (-233.0, -91.0, 1.1, "timber", 0.9),
                              (-209.6, -124.4, -0.35, "rebar", 0.3)):
            B.stack(S, SITE, x, y(x, z), z, a, k, h, int(-x))
        for x, z, a in ((-204.6, -113.6, 1.2), (-206.9, -112.3, 0.9), (-214.0, -100.6, 0.2), (-225.0, -131.0, 1.9)):
            S.put(SITE, "barrier", x, y(x, z), z, a)
        for x, z in ((-205.9, -115.6), (-206.8, -117.4), (-211.2, -104.0), (-210.4, -109.8), (-228.0, -101.2)):
            S.put(SITE, "cone", x, y(x, z), z)
        S.put(SITE, "dumpster", -199.8, y(-199.8, -93.0), -93.0, dir_yaw(-0.93, 0.38))
        for x, z in ((-237.6, -94.4), (-236.3, -93.7)):
            B.toilet(S, SITE, x, y(x, z), z, 2.1)
        B.light_tower(S, SITE, -208.5, y(-208.5, -120.5), -120.5, dir_yaw(-0.75, 0.66))
        B.light_tower(S, SITE, -229.5, y(-229.5, -89.0), -89.0, dir_yaw(0.55, -0.83))
        for x, z, a in ((-230.6, -99.2, 0.4), (-213.0, -98.9, 2.0), (-214.2, -119.6, 1.0), (-208.6, -128.2, 0.2), (-201.6, -95.4, 1.4), (-225.6, -118.9, 2.4)):
            S.add_loot(WL, x, y(x, z), z, a)
        q = t.p(-5.4, 0, -4.4)
        S.add_loot(WL, q[0], y(q[0], q[2]), q[2], 0.5)

    def panel(self, line, L):
        """Printed panel round the corner of the hoarding: hills under snow and one line of letters. Our own design."""
        S = self.S
        for s0, s1, word in ((L[6] - 13.4, L[6] - 0.25, "MORE SNOW"), (L[6] + 0.25, L[7] - 0.4, "COMING SOON")):
            a, b = [np.array(line.interpolate(v).coords[0]) for v in (s0, s1)]
            d, w = unit(b - a), np.linalg.norm(b - a)
            out = np.array([d[1], -d[0]])                         # the street is on the left of the direction
            r, m = np.array([-d[0], 0, -d[1]]), (a + b) / 2 + out * 0.016
            if np.dot(np.cross(r, (0, 1, 0)), (out[0], 0, out[1])) < 0:
                r = -r
            o = (m[0], self.P.y(*m) + 0.1, m[1])
            field = shapely.box(-w / 2, 0, w / 2, 2.2)
            x = np.linspace(-w / 2, w / 2, 70)
            put = lambda mat, g, k: decal(S, SITE, PAINT[mat], g.intersection(field), o, r, 0.004 + 0.004 * k)
            put("cream", field, 0)
            put("gold", Point(w * 0.36, 1.62).buffer(0.42, 24), 1)
            for k, (h, amp, f, mat) in enumerate(((0.92, 0.22, 0.9, "teal"), (0.62, 0.17, 1.5, "navy"))):
                put(mat, Polygon(np.r_[np.c_[x, h + amp * np.sin(x * f + k) + 0.08 * np.sin(x * f * 2.6)], [(w / 2, 0), (-w / 2, 0)]]), 2 + k)
            g, _ = text(word, 0.62, 0.115)
            put("red", translate(g, -w * 0.08 - g.centroid.x, 1.66 - g.centroid.y), 4)
            for k in range(9):
                c = np.array([-w * 0.46 + k * w * 0.115, 0.34 + 0.13 * math.sin(k * 2.1)])
                flake = shapely.union_all([LineString([c - e * 0.11, c + e * 0.11]) for e in (np.array([math.cos(q), math.sin(q)]) for q in (0.2, 0.2 + math.pi / 3, 0.2 + 2 * math.pi / 3))]).buffer(0.016)
                put("cream", flake, 4)

    # ---- memorial --------------------------------------------------------------------------------------------------
    def memorial(self):
        """Leaning wall of polished granite with a bench along its foot. No loot and no cover objects here."""
        S, P = self.S, self.P
        x, z = MEMORIAL
        t = At(S, ART, x, P.y(x, z), z, MEM_YAW)
        top = lambda a: 2.0 + 0.7 * (a + 6.5) / 13.0
        q = [(-6.5, 0.0), (6.5, 0.0), (6.5, top(6.5)), (-6.5, top(-6.5))]
        F, K = [t.p(a, h if h else -0.2, 0.35 + h * 0.10) for a, h in q], [t.p(a, h if h else -0.2, 0.62 + h * 0.06) for a, h in q]
        for f in ([F[1], F[0], F[3], F[2]], [K[0], K[1], K[2], K[3]], [F[1], F[2], K[2], K[1]], [F[2], F[3], K[3], K[2]], [F[3], F[0], K[0], K[3]]):
            mid, n = np.mean(f, 0), np.cross(f[1] - f[0], f[2] - f[0])
            S.flat(ART, "granite_dark", f if np.dot(n, mid - np.mean(F + K, 0)) > 0 else f[::-1])
        t.hull((0, 1.15, 0.55), (6.5, 1.25, 0.2), "concrete")
        t.box("granite_grey", (0, 0.40, -0.02), (6.3, 0.06, 0.24))
        for a in np.linspace(-5.8, 5.8, 6):
            t.box("granite_grey", (a, 0.16, -0.02), (0.16, 0.20, 0.18))
        t.hull((0, 0.23, -0.02), (6.3, 0.23, 0.24), "concrete")
        for a in (-7.6, 7.6):
            t.tube("metal_white", [(a, -0.1, 0.5), (a, 8.6, 0.5)], 0.05, 8)
            t.tube(PAINT["gold"], [(a, 8.58, 0.5), (a, 8.72, 0.5)], 0.075, 8)
            t.hull((a, 4.3, 0.5), (0.05, 4.3, 0.05), "metal")
        for a in (-4.4, 0, 4.4):
            t.box("light_warm", (a, 0.03, -1.0), (0.12, 0.03, 0.08))
            S.light(ART, t.p(a, 0.22, -0.9), WARM, 7.0, 7)
        P.block(t.rect(-8, 8, -4.8, 1.0), 9.0)
        P.keep = P.keep.union(t.rect(-7.4, 7.4, -5.0, 0.8))
        shapely.prepare(P.keep)

    def pond_planting(self):
        P, rng = self.P, np.random.default_rng(8)
        for p in PONDS:
            ring = p.buffer(1.15).exterior
            for s in np.arange(0, ring.length, 1.7):
                if rng.random() < 0.55:
                    q = ring.interpolate(s + rng.uniform(-.4, .4))
                    P.put(G, "shrub", q.x, q.y, rng.uniform(0, 6), 0.45, scale=rng.uniform(0.5, 0.8))
            ring = p.buffer(0.2).exterior
            for s in np.arange(0, ring.length, 1.15):
                q, e = ring.interpolate(s), rng.uniform(0.16, 0.30)
                if P.name(q.x, q.y) in ("pond_rim", "water"):
                    self.stone((q.x, P.y(q.x, q.y) + 0.06, q.y), (e, e * 0.6, e * 0.8), int(s * 10), "granite_grey", yaw=rng.uniform(0, 3), tag="concrete" if e > 0.27 else None, n=7)

    # ---- shapes for artworks ---------------------------------------------------------------------------------------
    def stone(self, c, r, seed, mat, layer=ART, yaw=0.0, rough=0.10, tag="concrete", n=12, C=None):
        """Rounded boulder or a smooth ellipsoid (rough = 0)."""
        S, rng = self.S, np.random.default_rng(seed)
        a, t = np.linspace(0, 2 * math.pi, n + 1), np.linspace(-math.pi / 2, math.pi / 2, max(5, n // 2 + 1))
        f = rng.uniform(0, 6.28, 6)
        A, H = np.meshgrid(a, t)
        k = 1 + rough * np.cos(H) * (np.sin(A * 2 + f[0]) * np.cos(H * 2 + f[1]) * 1.3 + 0.6 * np.sin(A * 3 + f[2] + H * 2))      # round at the poles
        Q = np.stack([np.cos(A) * np.cos(H) * r[0] * k, np.sin(H) * r[1] * k, np.sin(A) * np.cos(H) * r[2] * k], -1) @ yaw_matrix(yaw).T + np.asarray(c, float)
        P, N, w = Q.reshape(-1, 3), np.zeros((Q.shape[0] * Q.shape[1], 3)), n + 1
        i, j = np.meshgrid(np.arange(len(t) - 1), np.arange(n), indexing="ij")
        b = (i * w + j).ravel()
        T = np.r_[np.c_[b, b + w, b + w + 1], np.c_[b, b + w + 1, b + 1]]
        nn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        if np.einsum("ij,ij->i", nn, P[T].mean(1) - np.asarray(c)).sum() < 0:
            T, nn = T[:, ::-1], -nn
        keep = np.linalg.norm(nn, axis=1) > 1e-7                   # at the poles every second triangle is empty
        T, nn = T[keep], nn[keep]
        for v in range(3):
            np.add.at(N, T[:, v], nn)
        N = N.reshape(len(t), w, 3)
        N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
        N[0], N[-1] = N[0].sum(0), N[-1].sum(0)
        N = N.reshape(-1, 3)
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        S.mesh(layer, mat, P, N, np.c_[A.ravel() * max(r[0], r[2]), H.ravel() * r[1]], T, C)
        if tag:
            S.cbox(layer[0], c, (r[0] * 0.8, r[1] * 0.9, r[2] * 0.8), yaw, tag)

    def sweep(self, mat, C, E1, E2, w, h, sides=10, k=None, closed=False):
        """Flat oval band along a curve: w, h half axes along E1 and E2, k: size factor at every point."""
        a = np.linspace(0, 2 * math.pi, sides + 1)
        k = np.ones(len(C)) if k is None else k
        rows = [C + E1 * (w * math.cos(q) * k)[:, None] + E2 * (h * math.sin(q) * np.maximum(k, 0.4))[:, None] for q in a]
        for A, D in zip(rows[:-1], rows[1:]):
            n = np.cross(D[1] - A[0], D[0] - A[1])
            self.S.strip(ART, mat, A, D, flip=np.dot(n, (A[0] + D[0]) / 2 - C[0]) < 0, smooth=True)
        t = np.gradient(C, axis=0)
        for e, sg in () if closed else ((0, -1), (-1, 1)):
            m = np.r_[[C[e]], [r[e] for r in rows[:-1]]]
            n = t[e] / np.linalg.norm(t[e]) * sg
            T = np.array([(0, 1 + i, 1 + (i + 1) % sides) for i in range(sides)])
            self.S.mesh(ART, mat, m, n, m[:, [0, 1]], T if np.dot(np.cross(m[1] - m[0], m[2] - m[0]), n) > 0 else T[:, ::-1])

    def frames(self, C, up=(0, 1, 0), closed=False):
        """Two directions across a curve that turn as little as possible along it."""
        t = np.gradient(C, axis=0)
        if closed:
            t[0] = t[-1] = C[1] - C[-2]
        t /= np.linalg.norm(t, axis=1)[:, None]
        e = np.cross(t[0], up)
        e = e if np.linalg.norm(e) > 1e-3 else np.cross(t[0], (1, 0, 0.0))
        out = []
        for v in t:
            e = e - v * np.dot(e, v)
            e = e / np.linalg.norm(e)
            out.append(e)
        E1 = np.array(out)
        return E1, np.cross(t, E1)

    def spot(self, x, z, r, reach=7.0, along=None):
        """Nearest free place around a position of the notes. along: direction and half length of something long, which has to stand free all the way."""
        P, bad = self.P, ("road", "crosswalk", "water", "none", "parking", "kerb", "rail_cut")
        for d in np.arange(0, reach, 0.6):
            for a in np.linspace(0, 2 * math.pi, max(1, int(d * 6)), endpoint=False):
                q = (x + d * math.cos(a), z + d * math.sin(a))
                if P.free(*q, r, 0.3) and not np.isin(P.at(q[0] + np.array([0, r, -r, 0, 0]), q[1] + np.array([0, 0, 0, r, -r])), bad).any():
                    if along is not None:
                        e = np.array(q) + np.linspace(-1, 1, 13)[:, None] * (along[1] + 0.3) * np.asarray(along[0])
                        if np.isin(P.at(e[:, 0], e[:, 1]), bad).any() or not all(P.free(*c, 0.35, 0.1) for c in e):
                            continue
                    return q
        print(f"  outdoor: no room for an artwork at {x}, {z}")
        return None

    def base(self, x, z, r, h, mat="concrete_smooth", square=False, yaw=0.0, lamps=1, top=3.0):
        """Plinth, room around it and small floor lamps. Returns the height of its top."""
        S, P = self.S, self.P
        y = P.y(x, z)
        if h:
            c, s = math.cos(yaw), math.sin(yaw)
            g = Polygon([(x + (a * c - b * s) * r, z + (a * s + b * c) * r) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) if square else Point(x, z).buffer(r, 8)
            S.prism(ART, mat, g, y - 0.2, y + h, tag="concrete", smooth=not square)
        P.block(Point(x, z).buffer(max(r, 0.3) + 0.4), top)
        P.mark(x, z, r + 0.5)
        P.cover.append((x, z, r + 0.2, 0.0))
        for k in range(lamps):
            a = 0.7 + k * 2 * math.pi / lamps
            q = (x + math.cos(a) * (r + 0.35), z + math.sin(a) * (r + 0.35))
            S.box(ART, "metal_black", (q[0], y + 0.05, q[1]), (0.09, 0.06, 0.09), yaw=a)
            S.box(ART, "light_warm", (q[0], y + 0.115, q[1]), (0.06, 0.006, 0.06), yaw=a)
            S.light(ART, (q[0], y + 0.35, q[1]), WARM, 7.0, 7)
        return y + h

    # ---- the artworks ----------------------------------------------------------------------------------------------
    def art(self):
        todo = [("ribbon", 103, 174, 0.95), ("reeds", -139, 58, 0.9), ("discs", 116, 11, 2.4), ("squares", 113, 25, 1.0), ("shells", 79, 29, 1.0), ("wave", -221, -12, 3.4), ("knot", -182, -187, 0.9), ("leaf", -190, 196, 0.8),
                ("twist", -291.5, 54.5, 0.6), ("twist", -289.5, 58.0, 0.6), ("pebbles", -356, -13, 0.8), ("stele", -135, 460, 1.1), ("boulder", -12, 98.5, 0.9), ("snowman", -24, -8, 0.7), ("reader", -126, 170, 1.2), ("bow", 97, 33, 0.9), ("fountain", -79, 175, 3.6)]
        done = []
        for name, x, z, r in todo:
            q = self.spot(x, z, r)
            if q is not None:
                getattr(self, name)(*q)
                done.append(f"{name} {q[0]:.0f},{q[1]:.0f}")
        print(f"  outdoor: {len(done)} artworks:", "; ".join(done))

    def ribbon(self, x, z):
        """Closed band of brushed steel with half a turn in it, 4.9 m with its plinth."""
        y = self.base(x, z, 0.85, 0.55, square=True, yaw=0.62, lamps=2, top=5)
        t = np.linspace(0, 2 * math.pi, 73)
        C = np.c_[x + 1.25 * np.sin(t) + 0.25 * np.sin(2 * t), y + 0.12 + 2.1 * (1 - np.cos(t)), z + 0.75 * np.sin(2 * t)]
        E1, E2 = self.frames(C, closed=True)
        v = np.cross(E1[0], E2[0])
        end = math.atan2(np.dot(np.cross(E1[-1], E1[0]), v), np.dot(E1[-1], E1[0]))
        a = t / (2 * math.pi) * (math.pi + end)
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        self.sweep("metal_brushed", C, E1 * c + E2 * s, E2 * c - E1 * s, 0.36, 0.045, 12, closed=True)
        self.S.cbox("tile", (x, y + 1.0, z), (0.5, 1.0, 0.4), 0.0, "metal")

    def reeds(self, x, z):
        """Seven slender blades of weathering steel that lean with the wind."""
        y = self.base(x, z, 0.75, 0.14, "granite_grey", top=5)
        for k in range(7):
            a, r = k * 2 * math.pi / 7, 0.42 if k else 0.0
            h = 4.75 - 0.45 * (k % 3)
            s = np.linspace(0, 1, 14)
            C = np.c_[x + math.cos(a) * r * (1 - 0.35 * s) + 0.62 * s ** 2.2, y + h * s - 0.05, z + math.sin(a) * r * (1 - 0.35 * s) + 0.22 * np.sin(s * 3 + k) * s]
            E1, E2 = self.frames(C, up=(math.sin(a + 0.7), 0, math.cos(a + 0.7)))
            self.sweep("world_weathering_steel", C, E1, E2, 0.115, 0.018, 8, k=(1 - s ** 3 * 0.93) * (0.7 + 0.6 * np.sin(np.pi * s)))
        self.S.cbox("tile", (x, y + 1.4, z), (0.42, 1.4, 0.42), 0.0, "metal")

    def basin(self, x, z, r, h, water, mat="granite_grey"):
        S, y = self.S, self.P.y(x, z)
        ring = Point(x, z).buffer(r, 12).difference(Point(x, z).buffer(r - 0.32, 12))
        S.prism(ART, mat, ring, y - 0.2, y + h, tag="concrete", smooth=True)
        S.prism(ART, water, Point(x, z).buffer(r - 0.3, 12), 0, y + h - 0.12, walls=False, tag="concrete")
        self.P.block(Point(x, z).buffer(r + 0.3), h + 2)
        self.P.mark(x, z, r + 0.4)
        self.P.cover.append((x, z, r, 0.0))
        for a in (0.4, 2.5, 4.6):
            S.light(ART, (x + math.cos(a) * r * 0.6, y + h + 0.15, z + math.sin(a) * r * 0.6), COOL, 5.0, 6)
        return y + h - 0.12

    def discs(self, x, z):
        """Three granite discs over a round basin."""
        S, y = self.S, self.basin(x, z, 2.25, 0.46, "water")
        for k, (r, h, dx, dz) in enumerate(((1.12, 0.34, 0.0, 0.0), (0.92, 0.95, 0.22, -0.12), (0.70, 1.52, -0.05, 0.14))):
            S.prism(ART, "granite_dark" if k == 1 else "granite_grey", Point(x + dx, z + dz).buffer(r, 12), y + h, y + h + 0.20, bottom=True, tag="concrete", smooth=True)
        S.prism(ART, "metal_brushed", Point(x, z).buffer(0.16, 5), y - 0.2, y + 1.6, smooth=True, tag="metal")

    def fountain(self, x, z):
        """Fountain with a bowl on a stem and calm water in bowl and basin: autumn is the season most people play in, so no ice."""
        S, y = self.S, self.basin(x, z, 3.5, 0.52, "water")
        S.prism(ART, "granite_grey", Point(x, z).buffer(0.34, 6), y - 0.1, y + 1.12, smooth=True, tag="concrete")
        ring = lambda r, h: np.array([(x + r * math.cos(a), y + h, z + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)])
        prof = [(0.34, 0.86), (0.95, 1.06), (1.32, 1.24), (1.36, 1.36), (1.24, 1.36), (1.10, 1.27)]
        for i, ((r0, h0), (r1, h1)) in enumerate(zip(prof[:-1], prof[1:])):
            A, D = ring(r0, h0), ring(r1, h1)
            n = np.cross(D[1] - A[0], D[0] - A[1])
            want = np.array([1.0, -1.0, 0]) if i < 2 else np.array([1.0, 0, 0]) if i == 2 else np.array([-0.2, 1.0, 0])
            S.strip(ART, "granite_grey", A, D, flip=np.dot(n, want) < 0, smooth=True, tag="concrete")
        S.prism(ART, "water", Point(x, z).buffer(1.15, 10), 0, y + 1.31, walls=False, tag="concrete")
        S.prism(ART, "metal_fin_bronze", Point(x, z).buffer(0.17, 5), y + 1.2, y + 1.42, smooth=True, tag="metal")
        S.prism(ART, "metal_fin_bronze", Point(x, z).buffer(0.05, 4), y + 1.42, y + 1.74, smooth=True, tag="metal")

    def squares(self, x, z):
        """Three square frames, each turned further than the last."""
        y = self.base(x, z, 0.8, 0.12)
        for r, a in ((1.05, 0.0), (0.80, 0.5), (0.55, 1.0)):
            u, m = np.array([math.cos(a + 0.4), 0, math.sin(a + 0.4)]), np.array([x, y + 1.13, z])
            q = [m + u * r * i + np.array([0, j * r, 0]) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for i in range(4):
                b, c = q[i], q[(i + 1) % 4]
                d = (c - b) / np.linalg.norm(c - b)
                self.S.beam(ART, PAINT["red"], b - d * 0.06, c + d * 0.06, 0.12, 0.12, up=(0, 1, 0) if i % 2 == 0 else tuple(u), tag="metal")

    def shells(self, x, z):
        """Two curved shells that face each other."""
        y = self.base(x, z, 0.85, 0.10)
        for sg, h in ((-1, 1.9), (1, 1.5)):
            a = np.linspace(-1.05, 1.05, 11)
            rows = [np.c_[x + sg * (0.85 * np.cos(a) * math.cos(t) - 0.25), np.full(11, y + h * math.sin(t)), z + 0.85 * np.sin(a) * math.cos(t * 0.8)] for t in np.linspace(0, 1.35, 8)]
            for A, D in zip(rows[:-1], rows[1:]):
                for f in (False, True):
                    self.S.strip(ART, PAINT["teal"] if f == (sg > 0) else PAINT["cream"], A, D, flip=f, smooth=True)
            self.S.cbox("tile", (x + sg * 0.5, y + h * 0.4, z), (0.12, h * 0.4, 0.6), 0.0, "metal")

    def bow(self, x, z):
        """One bent bar of blue steel that touches the ground twice."""
        y = self.base(x, z, 0.7, 0.10)
        t = np.linspace(0, math.pi, 25)
        C = np.c_[x + 0.62 * np.cos(t), y + 1.9 * np.sin(t) ** 0.8, z + 0.45 * np.sin(2 * t)]
        E1, E2 = self.frames(C)
        self.sweep("world_steel_blue", C, E1, E2, 0.13, 0.13, 10)
        self.S.cbox("tile", (x, y + 0.9, z), (0.6, 0.9, 0.2), 0.0, "metal")

    def wave(self, x, z):
        """Seating in five pieces along a wave of ten metres."""
        S, P = self.S, self.P
        ang = math.atan2(-0.48, 0.877)
        c, s = math.cos(ang), math.sin(ang)
        f = lambda a: np.array([x + a * c - 0.85 * math.sin(a * 0.75) * s, z + a * s + 0.85 * math.sin(a * 0.75) * c])
        for k in range(5):
            p = np.array([f(v) for v in np.linspace(-4.9 + k * 2.02, -4.9 + k * 2.02 + 1.72, 8)])
            y = P.y(*p.mean(0))
            S.wall(ART, "concrete_smooth", p, -0.26, 0.26, y - 0.2, y + 0.38, tag="concrete", smooth=True)
            S.wall(ART, ("wood_oak", PAINT["teal"], "wood_oak", PAINT["gold"], "wood_oak")[k], p, -0.29, 0.29, y + 0.38, y + 0.45, tag="wood", smooth=True)
            P.block(LineString(p).buffer(0.7), 1.0)
            P.cover.append((*p.mean(0), 1.0, 0.0))
        P.mark(x, z, 2.5)

    def knot(self, x, z):
        """Trefoil of painted steel tube."""
        y = self.base(x, z, 0.75, 0.40)
        t = np.linspace(0, 2 * math.pi, 97)
        q = np.c_[np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)] * 0.36
        C = q + (x, y + 1.12, z)
        E1, E2 = self.frames(C, closed=True)
        self.sweep(PAINT["gold"], C, E1, E2, 0.105, 0.105, 10, closed=True)
        self.S.cbox("tile", (x, y + 1.1, z), (0.8, 1.05, 0.35), 0.0, "metal")

    def leaf(self, x, z):
        """Upright bronze leaf, folded along its middle."""
        y = self.base(x, z, 0.62, 0.45, "granite_dark")
        s = np.linspace(0, 1, 15)
        w = 0.62 * np.sin(np.pi * s ** 0.8) ** 0.9 + 0.02
        mid = np.c_[x + 0.30 * np.sin(s * 2.6), y + 2.45 * s, z + 0.12 * np.sin(s * 5)]
        for sg in (-1, 1):
            for f in (False, True):
                self.S.strip(ART, "metal_fin_bronze", mid, mid + np.c_[w * 0.55, np.zeros(15), sg * w], flip=f, smooth=True)
        self.S.tube(ART, "metal_fin_bronze", mid, 0.03, 6)
        self.S.cbox("tile", (x + 0.2, y + 1.0, z), (0.25, 1.0, 0.45), 0.0, "metal")

    def twist(self, x, z):
        """Column of granite blocks, each turned a little further."""
        y = self.base(x, z, 0.42, 0.0)
        for k in range(8):
            r = 0.36 - 0.012 * k
            self.S.box(ART, "granite_dark" if k % 2 else "granite_grey", (x, y + 0.13 + k * 0.255, z), (r, 0.124, r), yaw=k * 0.21 + x, tag="concrete")

    def pebbles(self, x, z):
        """Four stones balanced on each other."""
        y = self.base(x, z, 0.75, 0.08)
        for k, (r, h, dx, m) in enumerate(((0.72, 0.36, 0.0, "granite_grey"), (0.52, 0.30, 0.10, "granite_dark"), (0.36, 0.24, -0.04, "granite_grey"), (0.20, 0.17, 0.03, PAINT["red"]))):
            self.stone((x + dx, y + h, z), (r, h, r * 0.86), 20 + k, m, yaw=k * 1.1, rough=0.03, n=16)
            y += h * 1.93

    def stele(self, x, z):
        """Two granite slabs with a gap between them."""
        y = self.base(x, z, 1.05, 0.15, "granite_grey", square=True, yaw=0.6)
        for sg, h in ((-1, 2.6), (1, 2.2)):
            self.S.box(ART, "granite_dark", (x + sg * 0.34 * math.cos(0.6), y + h / 2, z + sg * 0.34 * math.sin(0.6)), (0.26, h / 2, 0.14), yaw=-0.6, tag="concrete", skip="-y")

    def boulder(self, x, z):
        y = self.base(x, z, 0.75, 0.0)
        self.stone((x, y + 0.62, z), (0.72, 0.92, 0.42), 31, "granite_grey", yaw=0.5, rough=0.12, n=14)
        self.S.box(ART, "metal_fin_bronze", (x - 0.19, y + 0.86, z + 0.37), (0.24, 0.16, 0.015), yaw=0.5 + math.pi)

    def snowman(self, x, z, m="metal_fin_bronze"):
        """The Sentinel: a bronze snowman with hat and scarf, as tall as a person."""
        y = self.base(x, z, 0.55, 0.12, "granite_grey")
        for k, (r, h, v) in enumerate(((0.46, 0.40, 0.42), (0.33, 0.98, 0.31), (0.22, 1.42, 0.22))):
            self.stone((x, y + h, z), (r, v, r), k, m, rough=0.015, n=16)
        ring = np.array([(x + 0.225 * math.cos(a), y + 1.23, z + 0.225 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 15)])
        self.S.tube(ART, m, ring, 0.055, 7, caps=False)
        self.S.box(ART, m, (x + 0.12, y + 1.04, z - 0.29), (0.05, 0.2, 0.025), yaw=0.2)
        for r, h0, h1 in ((0.27, 1.58, 1.61), (0.17, 1.61, 1.86)):
            self.S.prism(ART, m, Point(x, z).buffer(r, 5), y + h0, y + h1, bottom=True, smooth=True)
        self.S.tube(ART, m, [(x, y + 1.43, z - 0.2), (x, y + 1.41, z - 0.36)], 0.022, 6)

    def reader(self, x, z):
        """A small bronze snowman with a book on a granite bench."""
        S, y = self.S, self.base(x, z, 0.8, 0.0, top=1.6)
        t = At(S, ART, x, y, z, 0.9)
        t.box("granite_grey", (0, 0.40, 0), (1.0, 0.07, 0.27), tag="concrete")
        for a in (-0.7, 0.7):
            t.box("granite_grey", (a, 0.16, 0), (0.12, 0.18, 0.22), tag="concrete")
        q = t.p(-0.4, 0.47, 0)
        for r, h in ((0.27, 0.23), (0.19, 0.58), (0.13, 0.83)):
            self.stone((q[0], q[1] + h, q[2]), (r, r * 0.92, r), int(h * 100), "metal_fin_bronze", rough=0.015, n=14)
        t.box("metal_fin_bronze", (-0.4, 1.08, -0.30), (0.15, 0.10, 0.012), turn=B.tilt(-0.7))
        for r, h0, h1 in ((0.16, 0.92, 0.95), (0.10, 0.95, 1.09)):
            S.prism(ART, "metal_fin_bronze", Point(q[0], q[2]).buffer(r, 5), q[1] + h0, q[1] + h1, bottom=True, smooth=True)

    # ---- furniture -------------------------------------------------------------------------------------------------
    def bench(self):
        """Long curved bench of oak beside the walk between Ell and Cabot."""
        S, P = self.S, self.P
        a, b = np.array([-27.0, 0.0]), np.array([-55.0, 7.0])
        m, d = (a + b) / 2, b - a
        n, L, sag = unit(np.array([d[1], -d[0]])), np.linalg.norm(d), 3.4
        R = (L * L / 4 + sag * sag) / (2 * sag)
        c = m - n * (R - sag)
        a0, a1 = [math.atan2(*(q - c)[::-1]) for q in (a, b)]
        a1 += 2 * math.pi * round((a0 - a1) / (2 * math.pi))
        pts = np.array([c + R * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(a0, a1, 41)])
        ok = np.array([P.free(*p, 0.5, 0.2) and P.name(*p) not in ("road", "crosswalk", "water") for p in pts])
        built = 0.0
        for g in np.split(np.arange(41), np.flatnonzero(np.diff(ok.astype(int))) + 1):
            if not ok[g[0]] or len(g) < 4:
                continue
            p = pts[g]
            y = np.array([P.y(*q) for q in p])
            built += LineString(p).length
            S.wall(ART, "concrete_smooth", p, -0.17, 0.17, y - 0.2, y + 0.36, tag=None, smooth=True)
            for o in np.arange(-0.24, 0.25, 0.12):
                S.wall(ART, "wood_oak", p, o - 0.052, o + 0.052, y + 0.37, y + 0.43, tag=None, smooth=True)
            for q0, q1, yy in zip(p[:-1], p[1:], y):
                w = (q0 + q1) / 2
                S.cbox("tile", (w[0], yy + 0.215, w[1]), (0.29, 0.215, np.linalg.norm(q1 - q0) / 2), dir_yaw(*(q1 - q0)), "wood")
            P.block(LineString(p).buffer(0.75), 1.0)
            for q in p[::3]:
                P.mark(*q, 0.7)
                P.cover.append((*q, 0.8, 0.0))
        print(f"  outdoor: curved bench {built:.0f} m")

    def pergolas(self):
        S, P = self.S, self.P
        for x, z in ((-202, -217), (-194, -221)):
            q = self.spot(x, z, 2.2, 9)
            if q is None:
                continue
            t = At(S, ART, q[0], P.y(*q), q[1], 0.48)
            for b in (-1.35, 1.35):
                for a in (-2.6, 0, 2.6):
                    t.box("wood_dark", (a, 1.25, b), (0.07, 1.25, 0.07), tag="wood", skip="-y")
                t.box("wood_dark", (0, 2.56, b), (3.1, 0.09, 0.05), tag="wood")
            for a in np.linspace(-2.9, 2.9, 14):
                t.box("wood_dark", (a, 2.70, 0), (0.028, 0.06, 1.75))
            for a in (-1.3, 1.3):
                S.put(ART, "bench_campus_wood", *t.p(a, 0, 0.75), t.yaw)
            t.box("light_warm", (0, 2.46, 0), (0.5, 0.015, 0.04))
            S.light(ART, t.p(0, 2.3, 0), WARM, 5.0, 7)
            P.block(t.rect(-3.1, 3.1, -1.8, 1.8), 2.8)
            P.mark(*q, 2.4)

    def platforms(self):
        """Light rail stop Northeastern University: roofs, name signs, benches and bins on both platforms."""
        S, P, l = self.S, self.P, self.l
        near = [next(g for g in q if hasattr(g, "exterior")) if isinstance(q, (tuple, list)) else q for q in l.platforms]
        near = [q for q in near if q.distance(Point(-98, -117)) < 25]
        for g in near:
            r = np.array(g.minimum_rotated_rectangle.exterior.coords)
            e = [r[1] - r[0], r[2] - r[1]]
            i = int(np.linalg.norm(e[1]) > np.linalg.norm(e[0]))
            u, L, W = unit(e[i]), np.linalg.norm(e[i]), np.linalg.norm(e[1 - i])
            c = np.array(g.centroid.coords[0])
            v = np.array([-u[1], u[0]])
            y = P.y(*c)
            other = next((np.array(q.centroid.coords[0]) for q in near if q is not g), c + v)
            v = v if np.dot(other - c, v) < 0 else -v             # away from the tracks
            back, yaw = c + v * (W / 2 - 0.55), dir_yaw(*-v)      # fronts face the tracks
            word, _ = text("NORTHEASTERN", 0.21, 0.17)
            word = translate(word, -word.centroid.x, -word.centroid.y)
            for k in (-1, 1):
                m = back + u * k * min(11.0, L * 0.24)
                t = At(S, G, m[0], P.y(*m), m[1], yaw)
                for a in (-3.6, 0, 3.6):
                    t.box("metal_black", (a, 1.3, 0.12), (0.06, 1.3, 0.06), tag="metal", skip="-y")
                t.side("metal_black", [(-1.05, 2.72), (0.45, 2.56), (0.45, 2.63), (-1.05, 2.79)], -4.1, 4.1)
                for a0, a1 in ((-3.5, -0.1), (0.1, 3.5)):
                    q = t.pts([(a0, 0.35, 0.14), (a1, 0.35, 0.14)])
                    S.strip(G, "glass_clear", q, q + (0, 1.80, 0), tag="glass")
                for a in (-1.85, 1.85):
                    q = t.p(a, 0, -0.22)
                    S.put(G, "bench_campus", q[0], P.y(q[0], q[2]), q[2], yaw)
                t.box("light_panel", (0, 2.60, -0.35), (2.6, 0.015, 0.05))
                for a in (-2, 0, 2):
                    S.light(G, t.p(a, 2.5, -0.4), COOL, 6.0, 8, kind=2, size=(1.4, 0.1))
                t.box(PAINT["teal"], (0, 2.36, 0.12), (1.75, 0.17, 0.075))
                for f in (0, math.pi):
                    n = At(S, G, *t.p(0, 2.36, 0.12), yaw + f)
                    decal(S, G, "plastic_white", word, n.p(0, 0, -0.075), n.R @ np.array([-1.0, 0, 0]), 0.004)
                P.block(t.rect(-4.1, 4.1, -1.0, 0.4), 2.9)
            for k in (-0.44, 0.44):
                m = back + u * k * L
                if g.buffer(-0.2).contains(Point(m)):
                    P.put(G, "trash_bin", *m, yaw, 0.35)
            P.put(G, "kiosk_info", *(back + u * 1.4), yaw, 0.4, cover=0.6)
            P.put(G, "trash_bin", *(back - u * 1.2), yaw, 0.35)

    def pylon(self):
        """White sign column in the forecourt of West Village H, four metres tall, readable from both sides."""
        S, P, x, z = self.S, self.P, -278.2, 35.2
        t = At(S, G, x, P.y(x, z), z, dir_yaw(0.899, -0.438))
        t.box("granite_dark", (0, 0.05, 0), (0.62, 0.07, 0.24), tag="concrete")
        t.box("bld_panel_white", (0, 2.06, 0), (0.50, 1.94, 0.11), tag="metal", skip="-y")
        name, w = text("KHOURY", 0.46, 0.17)
        name = translate(rotate(name, 90, origin=(0, 0)), 0.23, 2.45)
        below = shapely.union_all([translate(text(q, 0.085, 0.16)[0], 0, 0.74 - 0.145 * k) for k, q in enumerate(("COLLEGE OF", "COMPUTER", "SCIENCES"))])
        for f in (0, math.pi):
            n = At(S, G, x, P.y(x, z), z, t.yaw + f)
            for g, m in ((name, PAINT["red"]), (below, "metal_black")):
                decal(S, G, m, g, n.p(0, 0, -0.11), n.R @ np.array([-1.0, 0, 0]), 0.004)
        P.block(t.rect(-0.9, 0.9, -0.6, 0.6), 4.1)

    def gap_roof(self):
        """Flat white roof with the name of the university over the passage between Ell and Dodge, on four round posts."""
        S, P = self.S, self.P
        c, along = np.array([59.4, -102.6]), np.array([0.457, 0.889])           # along: from the quad through the passage
        t = At(S, G, c[0], P.y(*c), c[1], dir_yaw(*-along))
        t.box("bld_panel_white", (0, 3.72, 0), (3.25, 0.17, 1.35), tag="metal")
        for a in (-2.75, 2.75):
            for b in (-0.95, 0.95):
                t.tube("bld_panel_white", [(a, -0.05, b), (a, 3.56, b)], 0.085, 12)
                t.hull((a, 1.75, b), (0.085, 1.8, 0.085), "metal")
        word, _ = text("NORTHEASTERN UNIVERSITY", 0.25, 0.16)
        for f in (0, math.pi):
            n = At(S, G, *t.p(0, 0, 0), t.yaw + f)
            decal(S, G, "metal_black", translate(word, 0, 3.72 - 0.125), n.p(0, 0, -1.35), n.R @ np.array([-1.0, 0, 0]), 0.004)
        for a in (-1.6, 1.6):
            t.box("light_panel", (a, 3.54, 0), (0.55, 0.012, 0.09))
            S.light(G, t.p(a, 3.48, 0), COOL, 5.0, 8, kind=2, size=(1.1, 0.18))
        P.block(t.rect(-3.4, 3.4, -1.5, 1.5), 3.9)

    def walls(self):
        """Painted walls: West Village Garage south of Behrakis, and a panel at Huntington Avenue. Our own pictures."""
        S, P = self.S, self.P
        pal = [PAINT[n] for n in ("navy", "teal", "gold", "red", "cream")]

        def picture(o, r, w, y0, y1, rng, ground):
            """Overlapping rings like ripples on a pond. o: point on the wall below the middle, r: to the right of the viewer."""
            field = shapely.box(-w / 2, y0, w / 2, y1)
            decal(S, ART, pal[ground], field, o, r, 0.006)
            for k in range(13):
                c, a = (rng.uniform(-w / 2, w / 2), rng.uniform(y0 + 0.15, y1 + 0.1)), rng.uniform(0.3, 0.95)
                ring = Point(c).buffer(a, 20).difference(Point(c).buffer(a * 0.72, 20)).union(Point(c).buffer(a * 0.35, 16))
                decal(S, ART, pal[2 + k % 3], ring.intersection(field), o, r, 0.010 + 0.004 * k)

        p = self.l.plans.get("west_village_garage")
        if p is not None:                                         # between the driveway and the stair up to the court
            gate = next(o for o in p.openings if o.kind == "link")
            a, d, n, L = p.edge_frame(gate.edge)
            s0, s1 = gate.x1 + 0.6, L - 0.45
            m = np.array(a) + np.array(d) * (s0 + s1) / 2
            picture((m[0], P.y(*(m + np.array(n) * 0.5)), m[1]), (n[1], 0, -n[0]), s1 - s0, 0.55, 3.05, np.random.default_rng(5), 1)
            for k in (-1, 1):
                q = m + np.array(n) * 1.0 + np.array(d) * k * (s1 - s0) / 4
                S.light(ART, (q[0], P.y(*q) + 0.5, q[1]), WARM, 6.0, 6)
        for x, z, yaw, w, h, seed in ((-258, -9, dir_yaw(-0.48, -0.877), 5.0, 2.8, 9),):
            q = self.spot(x, z, 1.2, 9, along=(At(S, ART, x, 0, z, yaw).dir(1, 0), w / 2))
            if q is None:
                continue
            y, rng = P.y(*q), np.random.default_rng(seed)
            t = At(S, ART, q[0], y, q[1], yaw)
            t.box("concrete_smooth", (0, h / 2 - 0.1, 0), (w / 2, h / 2 + 0.1, 0.12), tag="concrete", skip="-y")
            t.box("granite_grey", (0, h + 0.03, 0), (w / 2 + 0.04, 0.035, 0.16))
            for f in (0, math.pi):
                e = At(S, ART, q[0], y, q[1], yaw + f)
                picture(e.p(0, 0, -0.12), e.R @ np.array([-1.0, 0, 0]), w - 0.24, 0.15, h - 0.1, rng, (seed + (f > 0)) % 2)
            P.block(t.rect(-w / 2 - 0.2, w / 2 + 0.2, -0.4, 0.4), h)
            for a in (-w / 4, w / 4):
                S.light(ART, t.p(a, 0.5, -1.0), WARM, 6.0, 6)


def build(S, layout, ground):
    p = Places(S, layout)
    p.build()
    return p
