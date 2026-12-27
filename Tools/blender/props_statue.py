"""Bronze husky for statue_husky, and the abstract piece on sculpture_plinth's big brother.

The dog is our own design: sitting up straight, ears forward, head turned to the side, one forepaw on a snowball and a
knitted scarf blown over its shoulder. It is built from smoothly joined volumes on a grid, turned into a surface, thinned
out by Blender and put back onto the volume, whose slope gives the normals.
"""
import math

import bpy
import numpy as np

import props_lib as L
from props_lib import Prop, raw_prop, unit, vec

H = 0.0065                       # grid spacing, in metres at life size
SCALE = 1.32                     # the bronze is somewhat over life size
LO, HI = np.array([-0.24, -0.02, -0.50]), np.array([0.40, 1.00, 0.52])
TOP = 0.46                       # height of the rock


class Clay:
    def __init__(self):
        self.n = np.ceil((HI - LO) / H).astype(int) + 1
        self.D = np.full(self.n, 0.2, np.float32)
        self.ax = [LO[i] + H * np.arange(self.n[i]) for i in range(3)]

    def _box(self, lo, hi, pad):
        a = np.clip(np.floor((np.asarray(lo) - pad - LO) / H).astype(int), 0, self.n - 1)
        b = np.clip(np.ceil((np.asarray(hi) + pad - LO) / H).astype(int) + 1, 1, self.n)
        s = tuple(slice(i, j) for i, j in zip(a, b))
        g = np.meshgrid(*[self.ax[i][s[i]] for i in range(3)], indexing="ij", sparse=True)
        return s, g

    def join(self, s, d, k, cut=False):
        o = self.D[s]
        if cut:
            h = np.clip(0.5 - 0.5 * (o + d) / k, 0, 1)
            self.D[s] = o * (1 - h) - d * h + k * h * (1 - h)
        else:
            h = np.clip(0.5 + 0.5 * (o - d) / k, 0, 1)
            self.D[s] = o * (1 - h) + d * h - k * h * (1 - h)

    def ball(self, c, r, k=0.03, R=None, cut=False):
        """Ellipsoid with radii r, turned by the rotation matrix R."""
        c, r = np.asarray(c, float), np.asarray(r if hasattr(r, "__len__") else (r, r, r), float)
        m = r.max() if R is not None else r
        s, (x, y, z) = self._box(c - m, c + m, k + 0.02)
        q = [x - c[0], y - c[1], z - c[2]]
        if R is not None:
            q = [R[0, i] * q[0] + R[1, i] * q[1] + R[2, i] * q[2] for i in range(3)]
        a = np.sqrt((q[0] / r[0]) ** 2 + (q[1] / r[1]) ** 2 + (q[2] / r[2]) ** 2)
        b = np.sqrt((q[0] / r[0] ** 2) ** 2 + (q[1] / r[1] ** 2) ** 2 + (q[2] / r[2] ** 2) ** 2)
        self.join(s, (a * (a - 1) / np.maximum(b, 1e-6)).astype(np.float32), k, cut)

    def limb(self, a, b, ra, rb, k=0.03, flat=None, cut=False):
        """Cone with round ends. flat = (axis vector, factor) squeezes it."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = max(ra, rb) * (max(1.0, 1 / flat[1]) if flat else 1)
        s, (x, y, z) = self._box(np.minimum(a, b) - m, np.maximum(a, b) + m, k + 0.02)
        q = [x - a[0], y - a[1], z - a[2]]
        d = b - a
        if flat:
            n, f = unit(flat[0]), flat[1] - 1
            t = q[0] * n[0] + q[1] * n[1] + q[2] * n[2]
            q = [q[i] + n[i] * t * f for i in range(3)]
            d = d + n * float(d @ n) * f
        t = np.clip((q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / float(d @ d), 0, 1)
        r = ra + (rb - ra) * t
        dist = np.sqrt((q[0] - d[0] * t) ** 2 + (q[1] - d[1] * t) ** 2 + (q[2] - d[2] * t) ** 2) - r
        self.join(s, dist.astype(np.float32), k, cut)

    def chain(self, pts, rs, k=0.03, **o):
        for i in range(len(pts) - 1):
            self.limb(pts[i], pts[i + 1], rs[i], rs[i + 1], k, **o)

    def sample(self, P):
        """Distance and slope at points."""
        q = (np.asarray(P) - LO) / H
        i = np.clip(np.floor(q).astype(int), 0, self.n - 2)
        f = q - i
        out = np.zeros(len(q))
        g = np.zeros((len(q), 3))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    v = self.D[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
                    w = [f[:, a] if e else 1 - f[:, a] for a, e in enumerate((dx, dy, dz))]
                    out += v * w[0] * w[1] * w[2]
                    for a, e in enumerate((dx, dy, dz)):
                        o = [w[b] for b in range(3) if b != a]
                        g[:, a] += v * (1 if e else -1) * o[0] * o[1]
        return out, g / H

    def surface(self):
        """Surface nets: one vertex per cell that the surface crosses, one quad per crossed grid edge."""
        S = self.D < 0
        c = S[:-1, :-1, :-1].astype(int)
        total = sum(S[a:self.n[0] - 1 + a, b:self.n[1] - 1 + b, e:self.n[2] - 1 + e].astype(int) for a in (0, 1) for b in (0, 1) for e in (0, 1))
        cells = np.argwhere((total > 0) & (total < 8))
        ids = np.full(c.shape, -1, int)
        ids[tuple(cells.T)] = np.arange(len(cells))
        acc, cnt = np.zeros((len(cells), 3)), np.zeros(len(cells))
        corners = [(a, b, e) for a in (0, 1) for b in (0, 1) for e in (0, 1)]
        for p in corners:
            for ax in range(3):
                if p[ax]:
                    continue
                q = tuple(1 if i == ax else p[i] for i in range(3))
                va, vb = self.D[tuple((cells + p).T)], self.D[tuple((cells + q).T)]
                hit = (va < 0) != (vb < 0)
                t = np.where(hit, va / np.where(hit, va - vb, 1), 0)
                pt = np.tile(np.array(p, float), (len(cells), 1))
                pt[:, ax] += t
                acc[hit] += pt[hit]
                cnt[hit] += 1
        V = LO + H * (cells + acc / cnt[:, None])
        F = []
        for ax in range(3):
            u, v = [(1, 2), (2, 0), (0, 1)][ax]
            a = S[tuple(slice(0, -1) if i == ax else slice(1, -1) for i in range(3))]
            b = S[tuple(slice(1, None) if i == ax else slice(1, -1) for i in range(3))]
            for flip, m in ((False, a & ~b), (True, ~a & b)):
                e = np.argwhere(m)
                e[:, [i for i in range(3) if i != ax]] += 1
                du, dv = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
                q = np.stack([ids[tuple((e - du - dv).T)], ids[tuple((e - dv).T)], ids[tuple(e.T)], ids[tuple((e - du).T)]], 1)
                F.append(q[:, ::-1] if flip else q)
        return V, np.concatenate(F)


def turn(ax, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax])


# The head looks a little to its left and up.
NECK = np.array([0.0, 0.70, -0.175])
HEAD = turn("y", 24) @ turn("x", 5)


def head(q):
    """From the head's own frame (skull at the origin, nose towards -z) to the dog's."""
    return NECK + HEAD @ (np.asarray(q, float) + np.array([0.0, 0.075, -0.045]))


def model():
    c = Clay()
    rng = np.random.default_rng(12)
    # Trunk: rump on the ground, back rising steeply to the withers.
    c.ball((0, 0.150, 0.235), (0.128, 0.140, 0.140), 0.05)
    c.limb((0, 0.200, 0.200), (0, 0.440, -0.030), 0.118, 0.128, 0.05)
    c.ball((0, 0.440, -0.100), (0.118, 0.170, 0.125), 0.05)
    c.ball((0, 0.300, 0.040), (0.112, 0.130, 0.130), 0.05)
    # Neck with its thick ruff.
    c.limb((0, 0.520, -0.080), NECK + (0, 0.045, 0.005), 0.120, 0.090, 0.05)
    c.ball((0, 0.560, -0.150), (0.112, 0.120, 0.095), 0.04)
    # Forelegs. The left one is straight, the right one rests on the ball.
    c.chain([(-0.078, 0.420, -0.120), (-0.082, 0.290, -0.115), (-0.080, 0.110, -0.165), (-0.080, 0.045, -0.172)], [0.066, 0.046, 0.031, 0.031], 0.025)
    c.limb((-0.080, 0.030, -0.170), (-0.080, 0.026, -0.225), 0.034, 0.030, 0.015)
    ball_c, ball_r = np.array([0.105, 0.092, -0.300]), 0.096
    c.chain([(0.078, 0.420, -0.120), (0.092, 0.300, -0.120), (0.103, 0.262, -0.215), (0.105, 0.212, -0.272)], [0.066, 0.047, 0.034, 0.030], 0.025)
    c.limb((0.105, 0.208, -0.275), (0.106, 0.192, -0.338), 0.032, 0.029, 0.012)
    # Haunches, shanks and hind feet.
    for s in (-1, 1):
        c.ball((s * 0.112, 0.155, 0.150), (0.064, 0.140, 0.128), 0.03, turn("x", 24))
        c.limb((s * 0.132, 0.190, 0.055), (s * 0.128, 0.065, 0.185), 0.050, 0.034, 0.025)
        c.limb((s * 0.130, 0.036, 0.190), (s * 0.140, 0.032, -0.010), 0.033, 0.031, 0.02)
        c.limb((s * 0.140, 0.034, -0.012), (s * 0.143, 0.027, -0.052), 0.036, 0.029, 0.012)
    # Toes: grooves cut into the paws.
    for x, y, z, up in ((-0.080, 0.026, -0.225, 0.02), (0.106, 0.192, -0.338, 0.02), (-0.143, 0.027, -0.052, 0.02), (0.143, 0.027, -0.052, 0.02)):
        for d in (-0.014, 0.0, 0.014):
            c.limb((x + d, y + 0.030, z - 0.012), (x + d * 1.3, y - 0.012, z - 0.036), 0.0035, 0.0045, 0.006, cut=True)
    # Brush of the tail, laid round the right haunch.
    c.chain([(0.0, 0.090, 0.330), (0.090, 0.075, 0.400), (0.200, 0.072, 0.360), (0.262, 0.068, 0.240), (0.272, 0.062, 0.110), (0.246, 0.050, 0.010), (0.222, 0.045, -0.045)],
            [0.045, 0.060, 0.068, 0.068, 0.060, 0.042, 0.018], 0.03)
    # Head: skull, cheeks, brow, muzzle, jaw.
    e = HEAD
    c.ball(head((0, 0.012, 0.010)), (0.083, 0.069, 0.088), 0.035, e)
    for s in (-1, 1):
        c.ball(head((s * 0.050, -0.024, -0.010)), (0.047, 0.050, 0.058), 0.028, e)
        c.ball(head((s * 0.030, 0.036, -0.062)), (0.026, 0.013, 0.020), 0.018, e)
    c.limb(head((0, -0.013, -0.060)), head((0, -0.024, -0.139)), 0.047, 0.031, 0.024)
    c.limb(head((0, -0.002, -0.070)), head((0, -0.009, -0.142)), 0.027, 0.020, 0.012)
    c.limb(head((0, -0.050, -0.040)), head((0, -0.054, -0.122)), 0.028, 0.018, 0.012)
    # Mouth line, a faint smile.
    for s in (-1, 1):
        c.chain([head((s * 0.004, -0.050, -0.170)), head((s * 0.029, -0.050, -0.134)), head((s * 0.044, -0.044, -0.088)), head((s * 0.053, -0.030, -0.058))], [0.0025, 0.0035, 0.0035, 0.002], 0.005, cut=True)
        # Eyes: sockets with almond lids.
        c.ball(head((s * 0.0375, 0.012, -0.079)), (0.0165, 0.0115, 0.012), 0.010, e @ turn("z", s * 9), cut=True)
        c.ball(head((s * 0.0360, 0.0115, -0.0715)), (0.0120, 0.0100, 0.0095), 0.003, e)
    c.ball(head((0, -0.012, -0.166)), (0.0190, 0.0140, 0.0130), 0.004, e)
    for s in (-1, 1):
        c.ball(head((s * 0.0085, -0.014, -0.180)), 0.0042, 0.003, cut=True)
    # Ears: upright, hollow in front.
    for s in (-1, 1):
        a, b = head((s * 0.049, 0.058, 0.014)), head((s * 0.062, 0.140, 0.010))
        n = e @ np.array([s * 0.35, 0, 1.0])
        c.limb(a, b, 0.038, 0.0085, 0.016, flat=(n, 2.0))
        c.limb(a + e @ np.array([-s * 0.003, 0.004, -0.021]), b + e @ np.array([-s * 0.003, -0.024, -0.013]), 0.022, 0.003, 0.006, flat=(n, 1.5), cut=True)

    # Fur: tapering locks laid over the big forms.
    def lock(p, d, length, r, k=0.011):
        d = unit(d)
        c.limb(p, np.asarray(p) + d * length, r, 0.003, k, flat=(np.cross(d, vec(0.3, 0.2, 0.9)), 0.85))
    for row, (cy, cz, rx, rz, m, ln) in enumerate(((0.655, -0.160, 0.092, 0.086, 12, 0.075), (0.585, -0.150, 0.112, 0.100, 13, 0.085), (0.505, -0.140, 0.118, 0.112, 13, 0.090), (0.425, -0.140, 0.108, 0.108, 9, 0.085))):
        for i in range(m):
            a = math.radians(-90 + (i - (m - 1) / 2) * (300 if row < 2 else 210) / m + (12 if row % 2 else 0))
            n = vec(math.cos(a), 0, math.sin(a))
            p = vec(rx * n[0], cy + rng.uniform(-0.012, 0.012), cz + rz * n[2])
            lock(p - n * 0.010, vec(n[0] * 0.30, -1, n[2] * 0.30 + 0.10), ln * rng.uniform(0.8, 1.2), 0.026)
    for s in (-1, 1):
        # Cheeks.
        for i in range(4):
            p = head((s * (0.066 + 0.004 * i), 0.012 - 0.022 * i, 0.012 + 0.004 * i))
            lock(p, e @ np.array([s * 0.42, -0.55 - 0.1 * i, 0.72]), 0.052, 0.017, 0.008)
        # Back of the thighs and the flank.
        for i in range(7):
            a = math.radians(-20 + 24 * i)
            p = vec(s * 0.142, 0.155 + 0.105 * math.sin(a), 0.155 + 0.100 * math.cos(a))
            lock(p, vec(s * 0.12, -0.9, 0.55), 0.070 * rng.uniform(0.8, 1.2), 0.021)
        for i in range(5):
            lock(vec(s * 0.112, 0.40 - 0.035 * i, -0.02 + 0.032 * i), vec(s * 0.10, -0.85, 0.55), 0.080, 0.021)
        # Feathers behind the forelegs.
        for i in range(3):
            x = -0.080 if s < 0 else 0.094
            lock(vec(x + s * 0.01, 0.345 - 0.035 * i, -0.085), vec(0, -0.9, 0.35), 0.055, 0.016)
    for i in range(7):
        # Ridge of the back.
        t = i / 6
        lock(vec(0.012 * (-1) ** i, 0.565 - 0.33 * t, 0.030 + 0.26 * t), vec(0.05 * (-1) ** i, -0.80, 0.62), 0.085, 0.026)
    T = np.array([(0.090, 0.075, 0.400), (0.200, 0.072, 0.360), (0.262, 0.068, 0.240), (0.272, 0.062, 0.110), (0.246, 0.050, 0.010)])
    for i in range(24):
        t = (i + 0.5) / 24 * (len(T) - 1)
        j = min(int(t), len(T) - 2)
        q, d = T[j] * (1 - t + j) + T[j + 1] * (t - j), unit(T[j + 1] - T[j])
        o = unit(np.cross(d, vec(0, 1, 0)))
        a = i * 2.4
        n = o * math.cos(a) + vec(0, 1, 0) * abs(math.sin(a))
        lock(q + n * 0.040, d * 0.9 + n * 0.42, 0.075, 0.022)

    # The snowball is only gently uneven.
    c.ball(ball_c, ball_r, 0.004)
    for i in range(16):
        v = rng.normal(size=3)
        v = unit(v)
        c.ball(ball_c + v * ball_r * 0.80, 0.030, 0.02)

    # Scarf: one turn round the neck, both ends blown back over the left shoulder.
    m = 26
    ring = []
    for i in range(m + 1):
        a = 2 * math.pi * i / m
        ring.append(vec(0.112 * math.cos(a), 0.640 + 0.018 * math.sin(a) + 0.012 * math.sin(2 * a), -0.140 + 0.108 * math.sin(a)))
    for i in range(m):
        c.limb(ring[i], ring[i + 1], 0.0245, 0.0245, 0.004)
        c.limb(ring[i] + (0, 0.026, 0), ring[i + 1] + (0, 0.026, 0), 0.020, 0.020, 0.010)
    knot = vec(-0.108, 0.638, -0.090)
    c.ball(knot, (0.026, 0.034, 0.034), 0.006)
    for (d, w), length in zip((((-0.38, -0.30, 0.80), 0.030), ((-0.10, -0.62, 0.72), 0.028)), (7, 6)):
        q, d = knot.copy(), unit(np.array(d))
        for i in range(length):
            wave = vec(0.004 * math.sin(i * 1.7), 0.012 * math.cos(i * 1.4), 0)
            q2 = q + d * 0.036 + wave
            c.limb(q, q2, w, w, 0.005, flat=(np.cross(d, vec(0, 1, 0.2)) + vec(0, 0, 0.0), 2.6))
            q = q2
            d = unit(d + vec(0.03, 0.05, 0.02))
        for j in (-1, 0, 1):
            f = q + unit(np.cross(d, np.cross(d, vec(0, 1, 0.2)))) * 0.021 * j
            c.limb(f, f + d * 0.030, 0.0075, 0.004, 0.003)
    # Cut off below the feet.
    c.D[:, :int(round((0.0 - LO[1]) / H)) + 1, :] = np.maximum(c.D[:, :int(round((0.0 - LO[1]) / H)) + 1, :], 0.004)
    return c


_cache = {}


def _object(name, V, F, weight=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if weight is not None:
        g = ob.vertex_groups.new(name="keep")
        for i in np.nonzero(weight > 0.01)[0]:
            g.add([int(i)], float(weight[i]), "REPLACE")
    return ob


def dog(lod):
    """Vertices, triangles and corner normals at life size, thinned to the level's budget."""
    if "c" not in _cache:
        c = _cache["c"] = model()
        V, F = c.surface()
        # The face keeps more of its triangles than the back, and round things more than flat ones.
        near = lambda q, r, soft: 1 - np.clip((np.linalg.norm(q / np.array(r), axis=1) - 0.9) / soft, 0, 1)  # noqa: E731
        w = near((V - head((0, 0, -0.06))) @ HEAD, (0.085, 0.10, 0.12), 0.5)
        w = np.maximum(w, 0.10 * near(V - np.array([0.105, 0.092, -0.300]), (0.12, 0.12, 0.12), 0.1))
        w = np.maximum(w, 0.06 * near(V - np.array([-0.05, 0.65, -0.05]), (0.18, 0.07, 0.24), 0.2))
        _cache["ob"], _cache["n"] = _object("dog", V, F, w), 2 * len(F)
        # The far levels start from a coarser grid, which has no fur to stumble over.
        far = Clay()
        for k, step in ((1, 3), (2, 4)):
            far.D = c.D[::step, ::step, ::step] - 0.0015 * step
            far.n = np.array(far.D.shape)
            V, F = far.surface()
            V = LO + (V - LO) * step
            _cache[k] = _object(f"dog{k}", V, F), 2 * len(F)
    c = _cache["c"]
    ob, count = (_cache["ob"], _cache["n"]) if lod == 0 else _cache[lod]
    m = ob.modifiers.new("d", "DECIMATE")
    m.ratio = (7000, 1300, 360)[lod] / count
    if lod == 0:
        m.vertex_group, m.invert_vertex_group, m.vertex_group_factor = "keep", True, 0.10
    m.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    P = np.array([v.co[:] for v in me.vertices])
    T = np.array([p.vertices[:] for p in me.polygons])
    ev.to_mesh_clear()
    ob.modifiers.remove(m)
    if lod == 0:
        # Back onto the volume, whose slope is the normal.
        for _ in range(2):
            d, g = c.sample(P)
            P = P - g * (d / np.maximum((g * g).sum(1), 1e-3))[:, None] * (P[:, 1] > 0.012)[:, None]
    f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    fn = f / np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]
    if lod < 2:
        _, g = c.sample(P)
        n = g / np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
    else:
        n = np.zeros_like(P)
        for k in range(3):
            np.add.at(n, T[:, k], f)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    # A normal that points away from its own triangle would shade inside out.
    N = n[T]
    bad = np.einsum("ijk,ik->ij", N, fn) < 0.15
    N[bad] = np.repeat(fn[:, None], 3, 1)[bad]
    return P, T, N


def coat(q):
    """0 on the pale parts of a husky's coat, 1 on the dark ones. q at life size."""
    x, y, z = q.T
    h = (q - NECK) @ HEAD - np.array([0.0, 0.075, -0.045])
    hx, hy, hz = np.abs(h[:, 0]), h[:, 1], h[:, 2]
    step = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)  # noqa: E731
    back = step(z - (0.02 + 0.35 * (0.45 - y)), -0.05, 0.05) * step(y, 0.13, 0.22)
    # The mask: pale face and brows, dark cap that runs down between the eyes.
    cap = np.maximum(step(hy, 0.030, 0.048), step(hy, -0.004, 0.018) * step(0.016 - hx, -0.004, 0.006)) * step(hz, -0.125, -0.085)
    cap = np.maximum(cap, step(hz, 0.010, 0.040) * step(hy, -0.03, 0.01))
    neck = step(z, -0.13, -0.05) * step(y, 0.5, 0.6)
    is_head = (np.linalg.norm(h / np.array([0.11, 0.13, 0.20]), axis=1) < 1.05) | (y > 0.80)
    m = np.where(is_head, cap, np.maximum(back, neck))
    tail = (x > 0.17) & (y < 0.16) & (z > 0.02)
    m = np.where(tail, step(y, 0.075, 0.12), m)
    snow = np.linalg.norm(q - np.array([0.105, 0.092, -0.300]), axis=1) < 0.102
    return np.where(snow, 0.0, m)


def rock(p):
    """Rough granite block with a sawn top, split faces and a bronze plate."""
    rng = np.random.default_rng(5)
    w, d = 0.50, 0.60
    if p.lod == 2:
        p.box((0, TOP / 2, 0), (2 * w, TOP, 2 * d), b=0, mat="granite_grey", skip="-y")
        return
    k = (26, 12)[min(p.lod, 1)]
    ys = (0.0, 0.10, 0.22, 0.34, TOP - 0.035, TOP) if p.lod == 0 else (0.0, TOP - 0.03, TOP)
    P = []
    for j, y in enumerate(ys):
        ringp = []
        for i in range(k):
            a = 2 * math.pi * (i + 0.5) / k
            # Superellipse plan.
            ca, sa = math.cos(a), math.sin(a)
            r = (abs(ca) ** 5 + abs(sa) ** 5) ** (-1 / 5)
            e = 0.030 * (0.0 if j == len(ys) - 1 else 1)
            f = 1 + (rng.uniform(-1, 1) * e if y < TOP - 0.05 else 0) + 0.03 * (1 - y / TOP) - (0.035 if j == len(ys) - 1 else 0)
            front = sa < -0.75
            ringp.append((w * r * ca * (1 if front else f), y, d * r * sa * (1.0 if front else f)))
        P.append(ringp)
    v = [q for r in P for q in r]
    f = [(j * k + i, (j + 1) * k + i, (j + 1) * k + (i + 1) % k, j * k + (i + 1) % k) for j in range(len(ys) - 1) for i in range(k)]
    p.add(v, f, mat="granite_grey", smooth=14)
    p.add(P[-1], [tuple(range(k))[::-1]], mat="granite_dark")
    z = -d - 0.004
    p.box((0, 0.235, z), (0.46, 0.17, 0.022), b=0.005, mat="prop_bronze_dark", skip="+z")
    with p.fine():
        p.text("KEEP YOUR", 0.040, (0, 0.264, z - 0.0118), mat="prop_bronze", res=1, width=0.38)
        p.text("NOSE COLD", 0.040, (0, 0.204, z - 0.0118), mat="prop_bronze", res=1, width=0.38)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.cyl((sx * 0.212, 0.235 + sy * 0.068, z - 0.010), (sx * 0.212, 0.235 + sy * 0.068, z - 0.015), 0.007, seg=6, mat="prop_bronze", caps=(True, True))


def statue(lod):
    p = Prop("statue_husky", lod)
    P, T, N = dog(lod)
    # The nose is rubbed bright by passers-by.
    tip = head((0, -0.012, -0.166))
    cen = P[T].mean(1)
    nose = np.linalg.norm(cen - tip, axis=1) < 0.021
    with p.at((0, TOP - 0.002, 0.03), s=SCALE):
        for mask, mat in ((~nose, "prop_bronze"), (nose, "brass")):
            if mask.any():
                k = int(mask.sum())
                p.add(P[T[mask]].reshape(-1, 3), np.arange(3 * k).reshape(-1, 3), mat=mat, normals=N[mask].reshape(-1, 3))
    rock(p)
    d = L.compile_lod(p, dict(ao=0.35, ground=True, wall=None, ceiling=None, rays=64, ao_power=1.1, ao_min=0.18, dirt=0.25))
    q = (d["position"] - np.array([0, TOP - 0.002, 0.03])) / SCALE
    on = np.zeros(len(q), bool)
    on[np.unique(d["subs"]["prop_bronze"])] = True
    on &= d["position"][:, 1] > TOP - 0.01
    g = d["color"][:, 1].astype(float)
    crease = np.clip(1 - d["color"][:, 0] / 235.0, 0, 1) * 0.7
    g[on] = 255 * np.clip(coat(q[on]) * 0.75 + crease[on], 0, 1)
    d["color"][:, 1] = g.astype(np.uint8)
    d["boxes"] = [dict(center=[0, round(TOP / 2, 3), 0], half=[0.47, round(TOP / 2, 3), 0.57], yaw=0.0, surface=L.SURFACE["concrete"]),
                  dict(center=[0.02, round(TOP + 0.36, 3), 0.12], half=[0.20, 0.36, 0.36], yaw=0.0, surface=L.SURFACE["metal"]),
                  dict(center=[0.0, round(TOP + 0.90, 3), -0.20], half=[0.13, 0.20, 0.17], yaw=0.0, surface=L.SURFACE["metal"])]
    return d


raw_prop("statue_husky", (14, 60, 350), statue, "bronze husky with a paw on a snowball and a scarf, on a granite block")
