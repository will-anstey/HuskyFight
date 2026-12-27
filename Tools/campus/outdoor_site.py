"""Things of a building site and simple machines, modelled in local axes: a to the right, h up, b to the back (front is -b)."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from outdoor_mesh import dir_yaw, triangulate, yaw_matrix
from outdoor_parts import railing, stair, unit

YELLOW, WHITE_, ROOF_ = "world_machine_yellow", "world_site_white", "metal_black"
COLD, WARM = (0.94, 0.97, 1.0), (1.0, 0.86, 0.66)


class At:
    """Local axes at a place: everything is given as (a, h, b)."""

    def __init__(self, S, layer, x, y, z, yaw=0.0):
        self.S, self.layer, self.o, self.yaw, self.R = S, layer, np.array([x, y, z], float), yaw, yaw_matrix(yaw)

    def p(self, a, h, b):
        return self.o + self.R @ np.array([a, h, b], float)

    def pts(self, q):
        return self.o + np.asarray(q, float) @ self.R.T

    def xz(self, a, b):
        q = self.p(a, 0, b)
        return np.array([q[0], q[2]])

    def dir(self, a, b):
        q = self.R @ np.array([a, 0, b], float)
        return np.array([q[0], q[2]])

    def poly(self, pts):
        return Polygon([self.xz(*q) for q in pts])

    def rect(self, a0, a1, b0, b1):
        return self.poly([(a0, b0), (a1, b0), (a1, b1), (a0, b1)])

    def box(self, mat, c, half, turn=None, **k):
        self.S.box(k.pop("layer", self.layer), mat, self.p(*c), half, rot=self.R if turn is None else self.R @ turn, **k)

    def hull(self, c, half, tag, turn=None):
        self.S.cbox(self.layer[0], self.p(*c), half, self.R if turn is None else self.R @ turn, tag)

    def tube(self, mat, pts, r, sides=8, **k):
        self.S.tube(k.pop("layer", self.layer), mat, self.pts(pts), r, sides, **k)

    def side(self, mat, outline, a0, a1, smooth=False, C=None, tag=None):
        """Extrudes an outline given in (b, h) from a0 to a1."""
        g = shapely.geometry.polygon.orient(Polygon(outline), 1.0)
        q = np.array(g.exterior.coords)
        A, B = self.pts(np.c_[np.full(len(q), a0), q[:, 1], q[:, 0]]), self.pts(np.c_[np.full(len(q), a1), q[:, 1], q[:, 0]])
        # outward normal must leave the outline: test the first edge
        S = self.S
        e = q[1] - q[0]
        out = self.R @ np.array([0, -e[0], e[1]])
        n = np.cross(B[1] - A[0], B[0] - A[1])
        S.strip(self.layer, mat, A, B, flip=np.dot(n, out) < 0, smooth=smooth, C=C, tag=tag)
        t, _ = triangulate([g])
        v = t.reshape(-1, 2)
        for a, sg in ((a0, -1), (a1, 1)):
            P = self.pts(np.c_[np.full(len(v), a), v[:, 1], v[:, 0]])
            nn = self.R @ np.array([sg, 0, 0.0])
            T = np.arange(len(v)).reshape(-1, 3)
            f = np.einsum("ij,j->i", np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), nn) < 0
            T[f] = T[f][:, ::-1]
            S.mesh(self.layer, mat, P, nn, v, T, C)
            if tag:
                S.ctri(self.layer[0], P[T], tag)


def tilt(a):
    """Rotation around the local a axis (positive lifts the front)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def stadium(l, h, n=6):
    """Outline of a crawler track in (b, h): length l, height h, round ends."""
    r = h / 2
    a = np.linspace(-math.pi / 2, math.pi / 2, n)
    e = np.r_[np.c_[l / 2 - r + r * np.cos(a), r + r * np.sin(a)], np.c_[-(l / 2 - r) - r * np.cos(a), r - r * np.sin(a) * -1][::-1]]
    return Polygon(e).convex_hull.exterior.coords[:-1]


def excavator(S, layer, x, y, z, yaw, swing=0.5):
    """Crawler excavator of the 21 t class with its arm lowered, about 9.5 m long."""
    t = At(S, layer, x, y, z, yaw)
    for sg in (-1, 1):
        t.side("rubber_black", stadium(4.3, 0.92), sg * 1.2 - 0.31, sg * 1.2 + 0.31)
        t.box("metal_black", (sg * 1.2, 0.46, 0), (0.335, 0.20, 1.55))
        for b in np.linspace(-1.55, 1.55, 6):
            t.tube("metal_grey", [(sg * 1.2 - 0.34, 0.26, b), (sg * 1.2 + 0.34, 0.26, b)], 0.14, 8)
        t.hull((sg * 1.2, 0.46, 0), (0.31, 0.46, 2.1), "metal")
    t.box("metal_black", (0, 0.62, 0), (0.95, 0.26, 0.9))
    c, s = math.cos(swing), math.sin(swing)
    u = At(S, layer, *t.p(0, 0.90, 0), yaw + swing)
    u.tube("metal_grey", [(0, -0.06, 0), (0, 0.12, 0)], 0.75, 16)
    u.side(YELLOW, [(-1.35, 0.12), (2.0, 0.12), (2.35, 0.30), (2.35, 1.12), (2.15, 1.26), (0.15, 1.26), (0.15, 0.75), (-1.35, 0.75)], -1.28, 1.28)
    u.side("metal_black", [(1.55, 0.05), (2.40, 0.22), (2.40, 0.62), (1.55, 0.62)], -1.30, 1.30)
    u.box("metal_black", (0.55, 1.29, 1.2), (0.35, 0.04, 0.5))
    u.tube("metal_black", [(0.95, 1.2, 1.5), (0.95, 1.62, 1.5)], 0.055, 8)
    u.hull((0, 0.69, 1.05), (1.28, 0.58, 1.3), "metal")
    # cab
    u.box(YELLOW, (-0.83, 0.94, -0.55), (0.45, 0.20, 0.80))
    u.side("glass_opaque", [(-1.33, 1.13), (0.22, 1.13), (0.22, 1.92), (-1.02, 1.92)], -1.26, -0.40)
    u.box(YELLOW, (-0.83, 1.97, -0.40), (0.47, 0.055, 0.66))
    for a in (-1.27, -0.39):
        for q in ([(a, 1.12, -1.34), (a, 1.94, -1.03)], [(a, 1.12, 0.23), (a, 1.94, 0.23)], [(a, 1.12, -0.35), (a, 1.94, -0.35)]):
            u.tube(YELLOW, q, 0.045, 6, caps=False)
    u.hull((-0.83, 1.35, -0.55), (0.47, 0.68, 0.82), "metal")
    # boom, stick, bucket, rams
    boom = [(-0.95, 0.72), (-0.72, 1.22), (-2.7, 3.55), (-3.55, 3.75), (-5.9, 2.92), (-5.98, 2.60), (-3.6, 3.12), (-2.95, 2.90), (-1.35, 0.72)]
    u.side(YELLOW, boom, 0.08, 0.50)
    stick = [(-5.45, 3.42), (-5.05, 3.30), (-6.60, 0.42), (-6.95, 0.42), (-6.32, 2.2)]
    u.side(YELLOW, stick, 0.14, 0.44)
    a = np.linspace(math.radians(250), math.radians(40), 9)
    bk = np.c_[-6.62 + 0.62 * np.cos(a), 0.02 + 0.62 * np.sin(a)]
    u.side("metal_grey", np.r_[bk, bk[::-1] * 0.93 + np.array([-6.62, 0.02]) * 0.07], -0.30, 0.88)
    for k in (-0.27, 0.83):
        u.side("metal_grey", bk, k, k + 0.04)
    u.tube("metal_black", [(0.0, 0.62, -1.15), (0.0, 2.02, -1.95)], 0.085, 8)
    u.tube("metal_brushed", [(0.0, 2.02, -1.95), (0.0, 3.05, -2.6)], 0.05, 8)
    u.tube("metal_black", [(0.29, 3.82, -3.2), (0.29, 3.72, -4.4)], 0.085, 8)
    u.tube("metal_brushed", [(0.29, 3.72, -4.4), (0.29, 3.42, -5.2)], 0.05, 8)
    u.tube("metal_black", [(0.29, 2.9, -5.75), (0.29, 1.9, -6.35)], 0.07, 8)
    u.tube("metal_brushed", [(0.29, 1.9, -6.35), (0.29, 0.72, -6.98)], 0.04, 8)
    u.hull((0.29, 2.3, -1.9), (0.21, 0.30, 1.75), "metal", tilt(math.radians(47)))
    u.hull((0.29, 3.3, -4.4), (0.21, 0.26, 1.5), "metal", tilt(math.radians(-17)))
    u.hull((0.29, 1.8, -6.0), (0.15, 1.6, 0.22), "metal", tilt(math.radians(-28)))
    u.hull((0.29, 0.05, -6.62), (0.59, 0.60, 0.60), "metal")


def container(S, layer, x, y, z, yaw, mat, open_=False, long=6.06):
    """Shipping container with corrugated walls; with open_ its front doors stand open and people can walk in."""
    t, w, h, l = At(S, layer, x, y, z, yaw), 1.219, 2.59, long / 2
    n = int(long / 0.28)
    e = np.linspace(-l + 0.12, l - 0.12, n * 4 + 1)
    off = np.array([0, 0, 1, 1])[np.arange(len(e)) % 4] * 0.036
    for sg in (-1, 1):
        q = np.c_[sg * (w - 0.008 - off), np.zeros(len(e)), e]
        S.strip(layer, mat, t.pts(q + (0, 0.16, 0)), t.pts(q + (0, h - 0.12, 0)), flip=sg > 0)
        if open_:
            S.strip(layer, mat, t.pts(q + (-sg * 0.012, 0.16, 0)), t.pts(q + (-sg * 0.012, h - 0.12, 0)), flip=sg < 0)
        t.box(mat, (sg * (w - 0.06), 0.08, 0), (0.06, 0.08, l))
        t.box(mat, (sg * (w - 0.04), h - 0.06, 0), (0.04, 0.06, l))
        for b in (-1, 1):
            t.box(mat, (sg * (w - 0.06), h / 2, b * (l - 0.06)), (0.06, h / 2, 0.06))
        t.hull((sg * (w - 0.03), h / 2, 0), (0.03, h / 2, l), "metal")
    t.box(mat, (0, h - 0.045, 0), (w - 0.02, 0.025, l - 0.02), tag="metal")
    t.box("wood_ply", (0, 0.13, 0), (w - 0.125, 0.03, l - 0.03), tag="wood")
    t.box(mat, (0, h / 2, l - 0.04), (w - 0.1, h / 2 - 0.02, 0.03), tag="metal")
    for sg in (-1, 1):
        if open_:
            r = At(S, layer, *t.p(sg * (w - 0.03), 0, -l), yaw - sg * math.radians(152))
            r.box(mat, (-sg * 0.60, h / 2, 0), (0.59, h / 2 - 0.1, 0.03), tag="metal")
            for b in (0.3, 0.85):
                r.tube("metal_galvanized", [(-sg * b, 0.14, -0.05), (-sg * b, h - 0.14, -0.05)], 0.018, 6)
        else:
            t.box(mat, (sg * 0.6, h / 2, -l + 0.045), (0.585, h / 2 - 0.1, 0.03), tag="metal")
            for b in (0.3, 0.85):
                t.tube("metal_galvanized", [(sg * b, 0.14, -l - 0.03), (sg * b, h - 0.14, -l - 0.03)], 0.018, 6)
                t.box("metal_galvanized", (sg * (b + 0.12), 1.1, -l - 0.04), (0.15, 0.015, 0.012))
    if open_:
        t.box(mat, (0, h - 0.09, -l + 0.03), (w - 0.1, 0.05, 0.03))
    return t


def trailer(S, key, shell, cabin, x, y, z, yaw, open_=False, long=7.3, deep=2.6, lamp=True):
    """White site office with a black roof. Its door is in the front, at the right end; with open_ it can be entered."""
    t, l, d, f, h = At(S, shell, x, y, z, yaw), long / 2, deep / 2, 0.62, 3.12
    door, wins, th = (l - 1.75, l - 0.65), [(-l + 0.7, -l + 2.1), (-0.75, 0.65)], 0.05
    t.box("metal_black", (0, 0.44, 0), (l - 0.05, 0.10, d - 0.05), tag="metal")
    for b in (-0.6, 0.6):
        for sg in (-1, 1):
            t.tube("rubber_black", [(b + 0.3, 0.36, sg * (d - 0.32) - 0.12), (b + 0.3, 0.36, sg * (d - 0.32) + 0.12)], 0.36, 14)
    for a in (-l + 0.6, l - 0.6):
        for sg in (-1, 1):
            t.box("concrete_smooth", (a, 0.17, sg * (d - 0.3)), (0.2, 0.17, 0.2))
    if not open_:
        t.box(WHITE_, (0, (f + h) / 2 - 0.04, 0), (l, (h - f) / 2 + 0.04, d), tag="metal")
        t.box("metal_grey", ((door[0] + door[1]) / 2, f + 1.03, -d - 0.012), (0.5, 1.03, 0.015))
        for u, v in wins:
            t.box("glass_opaque", ((u + v) / 2, 2.05, -d - 0.008), ((v - u) / 2, 0.5, 0.012))
            t.box("metal_black", ((u + v) / 2, 1.53, -d - 0.02), ((v - u) / 2 + 0.05, 0.03, 0.03))
    else:
        t.box("wood_ply", (0, f - 0.03, 0), (l - 0.02, 0.05, d - 0.02), tag="wood")
        wall = lambda a0, a1, h0, h1, b: t.box(WHITE_, ((a0 + a1) / 2, (h0 + h1) / 2, b), ((a1 - a0) / 2, (h1 - h0) / 2, th / 2), tag="metal")
        wall(-l, l, f, h, d - th / 2)
        for a in (-l + th / 2, l - th / 2):
            t.box(WHITE_, (a, (f + h) / 2, 0), (th / 2, (h - f) / 2, d - th), tag="metal")
        a = -l
        for u, v, lo, hi in [(*wins[0], 1.55, 2.55), (*wins[1], 1.55, 2.55), (*door, f, f + 2.12)]:
            wall(a, u, f, h, -d + th / 2)
            if lo > f:
                wall(u, v, f, lo, -d + th / 2)
                q = t.pts([(u, lo, -d + th / 2), (v, lo, -d + th / 2)])
                S.strip(cabin, "glass_clear", q, q + (0, hi - lo, 0), tag="glass")
            wall(u, v, hi, h, -d + th / 2)
            a = v
        wall(a, l, f, h, -d + th / 2)
        t.box("plastic_white", (0, h - 0.06, 0), (l - th, 0.02, d - th), layer=cabin)
        for a in (-1.7, 1.3):
            t.box("light_panel", (a, h - 0.09, 0), (0.6, 0.012, 0.14), layer=cabin)
            S.light(cabin, t.p(a, h - 0.13, 0), COLD, 6.0, 8.0, kind=2, size=(1.2, 0.28))
        S.put(cabin, "desk_office", *t.p(-l + 1.4, f + 0.02, d - 0.62), yaw + math.pi)
        S.put(cabin, "chair_task", *t.p(-l + 1.5, f + 0.02, 0.12), yaw + 0.3)
        S.put(cabin, "cabinet_file", *t.p(0.3, f + 0.02, d - 0.42), yaw)
        S.put(cabin, "whiteboard_wall_notes", *t.p(1.6, f + 0.12, d - th - 0.02), yaw)
        lo, hi = t.pts([(-l, f, -d), (l, h, d), (-l, f, d), (l, h, -d)]).min(0), t.pts([(-l, f, -d), (l, h, d), (-l, f, d), (l, h, -d)]).max(0)
        S.rooms[key].append(dict(name="Site office", type="office", floor=0, bounds=dict(min=[round(float(v), 2) for v in (lo[0], t.o[1] + f + 0.02, lo[2])], max=[round(float(v), 2) for v in hi])))
        S.add_loot(key, *t.p(-0.7, f + 0.02, 0.3), 1.0)
        S.add_loot(key, *t.p(l - 0.6, f + 0.02, d - 0.6), 2.0)
    t.box(ROOF_, (0, h + 0.05, 0), (l + 0.06, 0.05, d + 0.06), tag="metal")
    t.box("metal_grey", (-l - 0.22, 1.9, 0.2), (0.22, 0.4, 0.45))
    # landing and steps in front of the door
    m = (door[0] + door[1]) / 2
    t.box("wood_ply", (m, f - 0.03, -d - 0.62), (0.62, 0.03, 0.6), tag="wood")
    for a in (-0.55, 0.55):
        for b in (-0.1, -1.1):
            t.box("wood_ply", (m + a, f / 2 - 0.03, -d + b), (0.05, f / 2 - 0.03, 0.05))
    foot = t.p(m - 0.62 - 3 * 0.29, 0, -d - 0.62)
    stair(S, shell, "wood_ply", foot, t.dir(1, 0), 1.1, f, 0.29, 4, tag="wood")
    railing(S, shell, "metal_galvanized", t.pts([(m - 0.6, f, -d - 1.2), (m + 0.6, f, -d - 1.2), (m + 0.6, f, -d - 0.04)]), 1.05, rails=(1.05, 0.55), post=1.2)
    if lamp:
        t.box("light_panel", (m + 0.8, f + 2.3, -d - 0.05), (0.13, 0.07, 0.05))
        S.light(shell, t.p(m + 0.8, f + 2.25, -d - 0.25), COLD, 6.0, 10)
    return t


def mound(S, layer, mat, x, z, y, rx, rz, h, seed=1, tag="dirt", yaw=0.0):
    """Heap of soil or gravel, flat enough to climb."""
    rng = np.random.default_rng(seed)
    n, rings = 22, np.array([0.0, 0.18, 0.38, 0.58, 0.76, 0.90, 1.0])
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    edge = 1 + 0.10 * np.sin(a * 2 + rng.uniform(0, 6)) + 0.06 * np.sin(a * 3 + rng.uniform(0, 6))
    prof = lambda r: (0.5 + 0.5 * np.cos(np.pi * np.clip(r, 0, 1))) ** 0.9
    P = [(0.0, h, 0.0)]
    for r in rings[1:]:
        k = h * prof(r) * (1 + 0.10 * rng.normal(size=n) * (r < 0.95)) - (0.12 if r == 1 else 0.0)
        P += list(zip(np.cos(a) * r * rx * edge, k, np.sin(a) * r * rz * edge))
    P = np.array(P) @ yaw_matrix(yaw).T + (x, y, z)
    T = [(0, 1 + (j + 1) % n, 1 + j) for j in range(n)]
    for i in range(len(rings) - 2):
        b, c = 1 + i * n, 1 + (i + 1) * n
        for j in range(n):
            k = (j + 1) % n
            T += [(b + j, b + k, c + k), (b + j, c + k, c + j)]
    T = np.array(T)
    nn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    T[nn[:, 1] < 0] = T[nn[:, 1] < 0][:, ::-1]
    nn[nn[:, 1] < 0] *= -1
    N = np.zeros_like(P)
    for j in range(3):
        np.add.at(N, T[:, j], nn)
    N /= np.linalg.norm(N, axis=1)[:, None]
    S.mesh(layer, mat, P, N, P[:, [0, 2]], T)
    S.ctri(layer[0], P[T], tag)
    return shapely.affinity.rotate(shapely.affinity.scale(shapely.geometry.Point(x, z).buffer(1, 12), rx, rz), -math.degrees(yaw))


def pipes(S, layer, x, y, z, yaw, n=3, r=0.62, l=2.4):
    """Concrete sewer pipes side by side, one on top."""
    t = At(S, layer, x, y, z, yaw)
    a = np.linspace(0, 2 * math.pi, 19)
    for k in range(n + (1 if n > 1 else 0)):
        ca, ch = ((k - (n - 1) / 2) * 2.04 * r, r) if k < n else (-(n - 1) / 2 * 2.04 * r + 1.02 * r, r * (1 + math.sqrt(3) * 1.01))
        for q, f in ((r, False), (r * 0.80, True)):
            A, B = [t.pts(np.c_[ca + q * np.cos(a), ch + q * np.sin(a), np.full(len(a), b)]) for b in (-l / 2, l / 2)]
            S.strip(layer, "concrete_smooth", A, B, flip=not f, smooth=True, tag="concrete")
        for b, f in ((-l / 2, True), (l / 2, False)):
            A, B = [t.pts(np.c_[ca + q * np.cos(a), ch + q * np.sin(a), np.full(len(a), b)]) for q in (r * 0.80, r)]
            S.strip(layer, "concrete_smooth", A, B, flip=not f)
    for sg in (-1, 1):
        for b in (-0.8, 0.8):
            t.box("wood_dark", (sg * (n * 1.02 * r + 0.02), 0.06, b), (0.06, 0.06, 0.12))


def stack(S, layer, x, y, z, yaw, kind="timber", h=1.0, seed=0):
    """Pallet with timber, boards, blocks or bagged cement."""
    t, rng = At(S, layer, x, y, z, yaw), np.random.default_rng(seed)
    a, b = dict(timber=(0.55, 1.8), boards=(0.6, 1.22), blocks=(0.6, 0.5), rebar=(0.3, 3.0))[kind]
    for q in np.linspace(-b + 0.15, b - 0.15, 3):
        t.box("wood_dark", (0, 0.05, q), (a, 0.05, 0.06))
    if kind == "timber":
        n, m = max(2, int((h - 0.1) / 0.11)), 7
        for i in range(n):
            for j in range(m):
                if i == n - 1 and rng.random() < 0.35:
                    continue
                e = rng.uniform(-0.05, 0.05)
                t.box("wood_ply", ((j - (m - 1) / 2) * 0.156, 0.155 + i * 0.11, e), (0.072, 0.05, b), C=(int(rng.integers(190, 255)), 60, 0, int(rng.integers(60, 200))))
        t.hull((0, h / 2, 0), (a, h / 2, b), "wood")
    elif kind == "rebar":
        for j in range(16):
            t.tube("rail_steel", [(rng.uniform(-a, a), 0.12 + rng.uniform(0, 0.16), -b + rng.uniform(-.2, .2)), (rng.uniform(-a, a), 0.12 + rng.uniform(0, 0.16), b + rng.uniform(-.2, .2))], 0.012, 5)
        t.hull((0, 0.14, 0), (a, 0.14, b), "metal")
    else:
        mat = "wood_ply" if kind == "boards" else "concrete_smooth"
        n = max(1, int((h - 0.1) / 0.2))
        for i in range(n):
            t.box(mat, (rng.uniform(-.02, .02), 0.1 + (i + 0.5) * (h - 0.1) / n, rng.uniform(-.02, .02)), (a, (h - 0.1) / n / 2 - 0.004, b), C=(int(rng.integers(200, 255)), 50, 0, int(rng.integers(70, 190))))
        t.hull((0, h / 2, 0), (a, h / 2, b), "wood" if kind == "boards" else "concrete")


def toilet(S, layer, x, y, z, yaw, mat="plastic_blue"):
    t = At(S, layer, x, y, z, yaw)
    t.box(mat, (0, 1.08, 0), (0.55, 1.08, 0.57), tag="plastic")
    t.side("plastic_white", [(-0.60, 2.16), (0.60, 2.16), (0.45, 2.34), (-0.45, 2.34)], -0.58, 0.58)
    t.box("plastic_grey", (0, 1.02, -0.58), (0.40, 0.94, 0.012))
    t.box("plastic_black", (0.32, 1.05, -0.60), (0.03, 0.07, 0.02))


def light_tower(S, layer, x, y, z, yaw, h=6.4, power=34.0):
    """Generator on wheels with a mast and four lamps that face the front."""
    t = At(S, layer, x, y, z, yaw)
    t.box(YELLOW, (0, 0.82, 0.1), (0.62, 0.45, 0.85), tag="metal")
    t.box("metal_black", (0, 0.36, 0.1), (0.7, 0.05, 1.0))
    for sg in (-1, 1):
        t.tube("rubber_black", [(sg * 0.74, 0.33, 0.1), (sg * 0.9, 0.33, 0.1)], 0.33, 14)
        for b in (-1.1, 1.2):
            t.tube("metal_galvanized", [(sg * 0.6, 0.36, b * 0.8), (sg * 1.25, 0.02, b)], 0.03, 6)
    t.tube("metal_galvanized", [(0, 0.4, -1.0), (0, h, -1.0)], 0.055, 8)
    t.hull((0, h / 2, -1.0), (0.05, h / 2, 0.05), "metal")
    t.box("metal_black", (0, h + 0.05, -1.0), (0.85, 0.04, 0.04))
    for a in (-0.62, -0.21, 0.21, 0.62):
        t.box("metal_black", (a, h + 0.22, -1.04), (0.17, 0.13, 0.05), turn=tilt(-0.5))
        t.box("light_panel", (a, h + 0.195, -1.09), (0.15, 0.11, 0.012), turn=tilt(-0.5))
    S.light(layer, t.p(0, h + 0.1, -1.4), COLD, power, 28)


def hoarding(S, key, layer, pts, mat, y, h=2.4, gaps=(), seed=0, back="wood_ply", inward=1):
    """Plywood wall along a polyline. gaps: (from, to) along its length. inward: side of the posts, 1 = right of the direction."""
    rng = np.random.default_rng(seed)
    line = LineString(pts)
    s0 = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.array(a, float), np.array(b, float)
        l, u = np.linalg.norm(b - a), unit(b - a)
        r, yaw = np.array([-u[1], u[0]]) * inward, dir_yaw(*u)
        cuts = [(max(p - s0, 0), min(q - s0, l)) for p, q in gaps if q > s0 and p < s0 + l]
        runs, e = [], 0.0
        for p, q in sorted(cuts):
            runs.append((e, p))
            e = q
        runs.append((e, l))
        for p, q in runs:
            if q - p < 0.15:
                continue
            n = max(1, int(round((q - p) / 1.22)))
            for k in range(n):
                c = a + u * (p + (k + 0.5) * (q - p) / n)
                g = y(*c)
                S.box(layer, mat, (c[0], g + h / 2 - 0.05, c[1]), (0.012, h / 2 + 0.05, (q - p) / n / 2 - 0.002), yaw=yaw, C=(int(rng.integers(225, 256)), int(rng.integers(20, 70)), 0, int(rng.integers(90, 170))), skip="-y")
                w = a + u * (p + k * (q - p) / n) + r * 0.06
                S.box(layer, back, (w[0], g + h / 2 - 0.05, w[1]), (0.045, h / 2 + 0.02, 0.045), yaw=yaw, skip="-y")
                if k % 2 == 0:
                    f = w + r * 1.25
                    S.beam(layer, back, (w[0], g + h * 0.7, w[1]), (f[0], g + 0.02, f[1]), 0.05, 0.09)
            c = a + u * (p + q) / 2
            g = y(*c)
            for hh in (0.35, 1.25, 2.1):
                d = c + r * 0.03
                S.box(layer, back, (d[0], g + hh, d[1]), (0.02, 0.045, (q - p) / 2), yaw=yaw)
            S.box(layer, "wood_dark", (c[0], g + h + 0.015, c[1]), (0.07, 0.018, (q - p) / 2 + 0.01), yaw=yaw)
            S.cbox(key, (c[0], g + h / 2, c[1]), (0.05, h / 2, (q - p) / 2), yaw, "wood")
        s0 += l
    return line


def gate(S, key, layer, a, b, y, open_=1.2, h=2.2):
    """Two leaves of wire mesh between two points; both stand open by the angle (they swing to the right of a-b)."""
    a, b = np.array(a, float), np.array(b, float)
    w, u = np.linalg.norm(b - a) / 2, unit(b - a)
    for p, d, sg in ((a, u, 1), (b, -u, -1)):
        c, s = math.cos(sg * open_), math.sin(sg * open_)
        v = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c])
        q, g = p + v * (w - 0.06), y(*p)
        P = np.array([(p[0], g, p[1]), (q[0], g, q[1])])
        for k in P:
            S.tube(layer, "metal_galvanized", [k + (0, 0.06, 0), k + (0, h, 0)], 0.026, 6)
        for hh in (0.10, h / 2, h):
            S.tube(layer, "metal_galvanized", P + (0, hh, 0), 0.021, 6, caps=False)
        S.strip(layer, "world_chain_link", P + (0, 0.1, 0), P + (0, h, 0))
        S.cbox(key, P.mean(0) + (0, h / 2, 0), (0.03, h / 2, (w - 0.06) / 2), dir_yaw(*v), "metal")
        S.tube(layer, "metal_galvanized", [(p[0], g - 0.2, p[1]), (p[0], g + h + 0.15, p[1])], 0.05, 8)


def mesh_fence(S, key, layer, pts, y, h=2.0, gaps=(), screen=None, step=3.5):
    """Movable wire fence on concrete feet, optionally with a windscreen in the given material up to 1.75 m."""
    s0 = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.array(a, float), np.array(b, float)
        l, u = np.linalg.norm(b - a), unit(b - a)
        n = max(1, int(round(l / step)))
        for k in range(n):
            p, q = a + u * l * k / n, a + u * l * (k + 1) / n
            m = s0 + l * (k + 0.5) / n
            if any(g0 < m < g1 for g0, g1 in gaps):
                continue
            P = np.array([(p[0] + u[0] * 0.04, y(*p), p[1] + u[1] * 0.04), (q[0] - u[0] * 0.04, y(*q), q[1] - u[1] * 0.04)])
            S.strip(layer, "world_chain_link", P + (0, 0.12, 0), P + (0, h, 0))
            if screen:
                o = np.array([-u[1], 0, u[0]]) * 0.018             # hangs behind the wire
                for f in (False, True):
                    S.strip(layer, screen, P + o + (0, 0.16, 0), P + o + (0, 1.75, 0), flip=f)
            for v in P:
                S.tube(layer, "metal_galvanized", [v + (0, 0.02, 0), v + (0, h, 0)], 0.021, 6)
            for hh in (0.12, h):
                S.tube(layer, "metal_galvanized", P + (0, hh, 0), 0.019, 6, caps=False)
            S.box(layer, "concrete_smooth", (p[0], y(*p) + 0.07, p[1]), (0.33, 0.07, 0.11), yaw=dir_yaw(*u))
            S.cbox(key, P.mean(0) + (0, h / 2, 0), (0.03, h / 2, l / n / 2), dir_yaw(*u), "metal")
        s0 += l
