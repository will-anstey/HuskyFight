"""Procedural hard-surface kit for the item, container, door and airship models.

Everything is modelled directly in game space: metres, +X right, +Y up, -Z forward. Side profiles are drawn as
(f, y) with f = -z, so the muzzle points to the right of the page. Every primitive returns a Part with analytic
normals; bevels are single chamfers whose ends carry the normals of the flat faces, which shades like a rounded edge.

One builder function describes a model for every LOD. The module variable LOD (0 nearest) scales segment counts,
drops small bevels and skips parts whose `to` is lower than the current LOD.

Runs inside Blender (mathutils fills polygons and casts the occlusion rays).
"""
import math
import os
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import hfa
from items_layout import ATLAS, ATLAS_SIZE, strokes

FWD, BACK = np.array([0, 0, -1.0]), np.array([0, 0, 1.0])
UP, DOWN = np.array([0, 1.0, 0]), np.array([0, -1.0, 0])
RIGHT, LEFT = np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])
LOD = 0
STATS = os.environ.get("HF_STATS")  # LOD whose triangles are listed by source line

# Frames for flat drawings: page right, page up, extrusion direction.
AXES = {"x": (FWD, UP, RIGHT), "y": (RIGHT, FWD, UP), "z": (RIGHT, UP, FWD)}
# Metres per repeat of the tiling prop_ textures. The scale is baked into the UVs instead of using tileSize, because the
# renderer varies the brightness of tileSize materials with the world position, which would shimmer on carried items.
TILES = (("prop_tape", 0.04), ("prop_print", 0.0256), ("prop_knit", 0.064), ("prop_cotton", 0.016), ("prop_nylon", 0.040), ("prop_fur", 0.08), ("prop_envelope", 4.0), ("prop_canopy", 0.3), ("prop_lift_steel", 0.5), ("prop_lift_wood", 1.8))
# Never cast baked occlusion.
CLEAR = {"glass_clear", "glass_tinted", "prop_clear", "prop_items_decal"}


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def vec(*v):
    return np.array(v, float)


def across(d):
    """Any unit vector perpendicular to d."""
    return unit(np.cross(d, UP if abs(d[1]) < 0.9 else RIGHT))


def segs(n):
    """Circular segment count for the current LOD."""
    if LOD == 0:
        return n
    return max(6, 2 * round(n * 0.25)) if LOD == 1 else max(5, round(n * 0.3))


def rounds(r, k):
    """Fillet segments for a radius at the current LOD. 0 keeps a sharp crease."""
    if LOD == 0:
        return k
    return 1 if r > (0.0045 if LOD == 1 else 0.010) else 0


# ---------------------------------------------------------------- 2D outlines

class Outline:
    """A 2D polyline with a normal per point. Points repeat at creases and where wear changes."""

    def __init__(self, P, N, E, M, closed):
        self.P, self.N, self.E = np.array(P, float), np.array(N, float), np.array(E, float)
        self.M, self.closed = M, closed
        self.U = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))])

    def inset(self, b):
        """Points moved inwards by b. Corners tighter than b collapse to their mitre point."""
        return np.array([p - (m(b) if callable(m) else m) * b for p, m in zip(self.P, self.M)])


def _shrink(p, n, corner, miter, rad):
    return lambda b: n if rad > b else (p - (corner - miter * b)) / b


def outline(pts, r=0.0, k=2, closed=True, crease=28.0):
    """Polyline with rounded corners. Points are (u, v) or (u, v, radius).

    Closed outlines come out counter-clockwise with outward normals. Open ones have their normal on the left of the
    direction of travel, so a lathe profile listed from back to front points away from the axis.
    """
    crease *= (1, 1.8, 2.4)[min(LOD, 2)]
    Q = np.array([(p[0], p[1]) for p in pts], float)
    R = np.array([p[2] if len(p) > 2 else r for p in pts], float)
    keep = [i for i in range(len(Q)) if (i == 0 and not closed) or np.linalg.norm(Q[i] - Q[i - 1]) > 1e-7]
    Q, R = Q[keep], R[keep]
    n = len(Q)
    if closed:
        x, y = Q[:, 0], Q[:, 1]
        if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
            Q, R = Q[::-1], R[::-1]
    D = np.roll(Q, -1, 0) - Q
    L = np.linalg.norm(D, axis=1)
    D = D / np.maximum(L, 1e-12)[:, None]
    s = -1 if closed else 1
    nrm = np.stack([-D[:, 1], D[:, 0]], 1) * s
    phi, t, f = np.zeros(n), np.zeros(n), np.ones(n)
    ends = () if closed else (0, n - 1)
    for i in range(n):
        if i in ends:
            continue
        a, b = D[i - 1], D[i]
        phi[i] = math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))
        if R[i] > 0 and rounds(R[i], k) and abs(phi[i]) > 0.05:
            t[i] = R[i] * math.tan(min(abs(phi[i]), 3.0) / 2)
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        if t[i] + t[j] > L[i] * 0.99:
            q = L[i] * 0.99 / (t[i] + t[j])
            f[i], f[j] = min(f[i], q), min(f[j], q)
    t *= f
    P, N, E, M = [], [], [], []

    def put(p, nn, e, m):
        P.append(p), N.append(nn), E.append(e), M.append(m)

    for i in range(n):
        if i in ends:
            q = nrm[i] if i == 0 else nrm[i - 1]
            put(Q[i], q, 0.0, q)
            continue
        a, na, nb = D[i - 1], nrm[i - 1], nrm[i]
        miter = (na + nb) / max(1 + float(na @ nb), 0.15)
        if t[i] > 0:
            sg = math.copysign(1, phi[i])
            rad = t[i] / math.tan(abs(phi[i]) / 2)
            center = Q[i] - a * t[i] + sg * np.array([-a[1], a[0]]) * rad
            convex = sg * s < 0
            kk = rounds(R[i], k)
            arm = Q[i] - a * t[i] - center
            for j in range(kk + 1):
                th = phi[i] * j / kk
                rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                p, nn = center + rot @ arm, rot @ na
                m = _shrink(p, nn, Q[i], miter, rad) if convex else nn
                if j == 0:
                    put(p, nn, 0.0, m)
                put(p, nn, 1.0 if convex else 0.0, m)
                if j == kk:
                    put(p, nn, 0.0, m)
        elif abs(phi[i]) > math.radians(crease):
            put(Q[i], na, 0.0, miter), put(Q[i], nb, 0.0, miter)
        else:
            put(Q[i], unit(na + nb), 0.0, miter)
    if closed:
        put(P[0], N[0], E[0], M[0])
    return Outline(P, N, E, M, closed)


def rect(w, h, cx=0.0, cy=0.0):
    return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]


def arc(cx, cy, r, a0, a1, n):
    """Points on a circular arc, angles in degrees."""
    n = max(1, n if LOD == 0 else round(n * (0.5 if LOD == 1 else 0.34)))
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def slot(cx, cy, length, width, angle=0.0, n=4):
    """Stadium-shaped hole."""
    h = (length - width) / 2
    pts = arc(h, 0, width / 2, -90, 90, n) + arc(-h, 0, width / 2, 90, 270, n)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def circle(cx, cy, r, n=16):
    n = segs(n)
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


# ---------------------------------------------------------------- 3D paths

def bez(p0, p1, p2, p3, n=12):
    n = max(3, n if LOD == 0 else round(n * (0.6 if LOD == 1 else 0.4)))
    t = np.linspace(0, 1, n + 1)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def curve(pts, n=5, closed=False):
    """Catmull-Rom spline through the points, n steps per span."""
    n = max(1, n if LOD == 0 else round(n * (0.6 if LOD == 1 else 0.34)))
    P = np.array(pts, float)
    m = len(P)
    out = []
    for i in range(m if closed else m - 1):
        a, b, c, d = (P[(i + j) % m] if closed else P[min(max(i + j, 0), m - 1)] for j in (-1, 0, 1, 2))
        for j in range(n):
            t = j / n
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def bend(pts, r, k=4):
    """3D polyline with rounded corners, for bent tube and strap."""
    k = max(1, k if LOD == 0 else (2 if LOD == 1 else 1))
    P = [np.asarray(p, float) for p in pts]
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b = unit(P[i - 1] - P[i]), unit(P[i + 1] - P[i])
        ang = math.acos(np.clip(a @ b, -1, 1))
        if math.pi - ang < 0.02:
            out.append(P[i])
            continue
        t = min(r / math.tan(ang / 2), 0.49 * np.linalg.norm(P[i - 1] - P[i]), 0.49 * np.linalg.norm(P[i + 1] - P[i]))
        c = P[i] + unit(a + b) * t / math.cos(ang / 2)
        s, e = P[i] + a * t - c, P[i] + b * t - c
        w = math.acos(np.clip(unit(s) @ unit(e), -1, 1))
        for j in range(k + 1):
            q = j / k
            out.append(c + (math.sin((1 - q) * w) * s + math.sin(q * w) * e) / math.sin(w))
    out.append(P[-1])
    return np.array(out)


def ribbon(line, w):
    """Left and right edge of a line 2 w wide, with mitred corners. A line that ends where it began is closed."""
    q = np.asarray(line, float)
    closed = len(q) > 2 and np.linalg.norm(q[0] - q[-1]) < 1e-6
    d = np.diff(q, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    if not closed:
        q = np.concatenate([[q[0] - d[0] * w], q[1:-1], [q[-1] + d[-1] * w]])
    a, b = np.concatenate([[n[-1] if closed else n[0]], n]), np.concatenate([n, [n[0] if closed else n[-1]]])
    k = (a + b) / np.maximum(1 + (a * b).sum(1), 0.35)[:, None] * w
    return q + k, q - k


def ring3(center, r, axis, n=32, a0=0.0, a1=360.0, start=None):
    """Points on a circle in space. Full circles leave out the repeated last point."""
    n = segs(n)
    axis = unit(axis)
    u = across(axis) if start is None else unit(np.asarray(start, float) - axis * (np.asarray(start, float) @ axis))
    v = np.cross(axis, u)
    full = abs(a1 - a0) >= 360
    a = np.radians(np.linspace(a0, a1, n + 1)[: n if full else n + 1])
    return np.asarray(center, float) + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)


# ---------------------------------------------------------------- parts

class Part:
    """Triangles with a normal, UV and wear value per vertex. S holds 0..1 surface coordinates for atlas mapping."""

    def __init__(self, P=(), N=(), UV=(), T=(), mat="", E=None, S=None):
        self.P, self.N = np.array(P, float).reshape(-1, 3), np.array(N, float).reshape(-1, 3)
        self.UV, self.T = np.array(UV, float).reshape(-1, 2), np.array(T, np.int64).reshape(-1, 3)
        self.mat = mat
        self.E = np.zeros(len(self.P)) if E is None else np.array(E, float).reshape(-1)
        self.S = self.UV.copy() if S is None else np.array(S, float).reshape(-1, 2)
        self.ao = 1.0        # strength of the baked occlusion on this part
        self.occlude = True  # whether it casts occlusion on other parts
        self.var = None      # vertex colour A

    def __add__(self, o):
        cat = np.concatenate
        return Part(cat([self.P, o.P]), cat([self.N, o.N]), cat([self.UV, o.UV]), cat([self.T, o.T + len(self.P)]),
                    self.mat or o.mat, cat([self.E, o.E]), cat([self.S, o.S]))

    def orient(self):
        """Makes the winding agree with the normals."""
        if len(self.T):
            p, n = self.P[self.T], self.N[self.T].sum(1)
            bad = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), n) < 0
            self.T[bad] = self.T[bad][:, ::-1]
        return self

    def move(self, x=0, y=0, z=0):
        self.P += (x, y, z)
        return self

    def rot(self, axis, deg, pivot=(0, 0, 0)):
        a = unit({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis] if isinstance(axis, str) else axis)
        t = math.radians(deg)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
        self.P = (self.P - pivot) @ R.T + pivot
        self.N = self.N @ R.T
        return self

    def scale(self, s, pivot=(0, 0, 0)):
        s = np.broadcast_to(np.asarray(s, float), 3)
        self.P = (self.P - pivot) * s + pivot
        n = self.N / s
        self.N = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        if np.prod(s) < 0:
            self.T = self.T[:, ::-1]
        return self

    def warp(self, fn, eps=1e-4):
        """Moves every point through fn(P) and carries the normals along."""
        if not len(self.P):
            return self
        a = np.where(np.abs(self.N[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])
        t = np.cross(self.N, a)
        t /= np.linalg.norm(t, axis=1)[:, None]
        b = np.cross(self.N, t)
        n = np.cross(fn(self.P + t * eps) - fn(self.P - t * eps), fn(self.P + b * eps) - fn(self.P - b * eps))
        self.P, self.N = fn(self.P), n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        return self

    def copy(self):
        p = Part(self.P, self.N, self.UV, self.T, self.mat, self.E, self.S)
        p.ao, p.occlude, p.var = self.ao, self.occlude, self.var
        return p

    def rect(self, name, turn=0, flip=False):
        """Maps the 0..1 surface coordinates to an atlas cell. turn rotates the picture by quarter turns, flip swaps its
        top and bottom, which lathes listed from bottom to top need."""
        s, t = self.S[:, 0], self.S[:, 1]
        t = 1 - t if flip else t
        for _ in range(turn % 4):
            s, t = t, 1 - s
        x0, y0, x1, y1 = ATLAS[name]
        self.UV = np.stack([(x0 + (x1 - x0) * s) / ATLAS_SIZE, (y0 + (y1 - y0) * t) / ATLAS_SIZE], 1)
        return self

    def uv01(self, su=1.0, sv=1.0, swap=False):
        """Uses the 0..1 surface coordinates as UVs, for materials with an image of their own."""
        self.UV = self.S * (su, sv)
        return self.swap() if swap else self

    def lining(self, t=0.0015):
        """Copy of a thin sheet for its other side, t behind it."""
        q = self.copy()
        q.P, q.N = q.P - q.N * t, -q.N
        return q.orient()

    def swap(self):
        self.UV = self.UV[:, ::-1].copy()
        return self

    def props(self, ao=None, occlude=None, wear=None, var=None):
        self.ao = self.ao if ao is None else ao
        self.occlude = self.occlude if occlude is None else occlude
        self.var = self.var if var is None else var
        if wear is not None:
            self.E = self.E * wear
        return self


def grid(P, N, UV, mat, E=None, S=None):
    """Quad grid from (rows, columns, ...) arrays. Zero-area triangles are dropped when the model is baked."""
    m, n = P.shape[:2]
    i = np.arange((m - 1) * n).reshape(m - 1, n)[:, :-1]
    a, b, c, d = i, i + 1, i + n + 1, i + n
    p = P.reshape(-1, 3)
    short = (np.linalg.norm(p[a] - p[c], axis=2) <= np.linalg.norm(p[b] - p[d], axis=2) + 1e-9)[..., None]
    t1 = np.where(short, np.stack([a, b, c], 2), np.stack([a, b, d], 2))
    t2 = np.where(short, np.stack([a, c, d], 2), np.stack([b, c, d], 2))
    return Part(p, N, UV, np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)]), mat, None if E is None else np.broadcast_to(E, (m, n)), S).orient()


def fill(loops, frame, origin, normal, mat):
    """Flat polygon, further loops are holes. frame is (page right, page up)."""
    U, V = frame
    clean = []
    for q in loops:
        q = np.asarray(q, float)
        keep = np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 1e-7
        clean.append(q[keep] if keep.sum() >= 3 else q)
    flat = np.concatenate(clean)
    tris = tessellate_polygon([[Vector((x, y, 0)) for x, y in q] for q in clean])
    lo, hi = clean[0].min(0), clean[0].max(0)
    st = (flat - lo) / np.maximum(hi - lo, 1e-9)
    st[:, 1] = 1 - st[:, 1]
    if normal @ np.cross(U, V) < 0:
        st[:, 0] = 1 - st[:, 0]
    P = np.asarray(origin, float) + flat[:, :1] * U + flat[:, 1:] * V
    return Part(P, np.tile(normal, (len(P), 1)), np.stack([flat[:, 0], -flat[:, 1]], 1), tris, mat, None, st).orient()


class Group:
    """Applies Part methods to several parts at once."""

    def __init__(self, parts):
        self.parts = parts

    def __getattr__(self, name):
        def call(*a, **k):
            for p in self.parts:
                getattr(p, name)(*a, **k)
            return self
        return call


class Model:
    """Collects the parts of one LOD."""

    def __init__(self, name, trim=False):
        self.name, self.lod, self.parts, self.sockets, self.collision = name, LOD, [], {}, []
        self.trim = trim  # far LODs leave out the end faces of thin rings, which are less than a pixel high there

    # -- bookkeeping
    def add(self, part, to=9):
        if to >= LOD:
            self.parts.append(part)
            if STATS:  # which line of the builder made this part
                f = sys._getframe(1)
                while f and os.path.basename(f.f_code.co_filename) == "items_kit.py":
                    f = f.f_back
                part.line = f.f_lineno if f else 0
        return part

    def mark(self):
        return len(self.parts)

    def group(self, start):
        """Everything added since mark(), for moving sub-assemblies."""
        return Group(self.parts[start:])

    def mirror(self, start, axis=0):
        """Adds mirrored copies of the parts added since start. Not for lettering."""
        s = np.ones(3)
        s[axis] = -1
        for p in self.parts[start:]:
            self.parts.append(p.copy().scale(s))

    def socket(self, name, pos, forward=FWD, up=UP):
        """Attachment frame whose -Z is `forward` and whose +Y is as close to `up` as possible."""
        f = unit(forward)
        x = unit(np.cross(f, up))
        self.sockets[name] = {"position": [round(float(v), 5) + 0.0 for v in pos], "rotation": quat(np.stack([x, np.cross(x, f), -f], 1))}

    def solid(self, center, size, surface, yaw=0.0):
        self.collision.append({"center": [float(v) for v in center], "half": [float(v) / 2 for v in size], "yaw": float(yaw), "surface": surface})

    # -- primitives
    def extrude(self, pts, a0, a1, mat, r=0.0, k=2, b=0.0015, bk=1, holes=(), axis="x", at=(0, 0, 0), to=9, cap=(1, 1), crease=28, edge=None):
        """Extrudes a flat drawing from a0 to a1 along an axis, with rounded corners r and chamfered rims b.

        edge names another material for the chamfers, for bare metal around painted plates."""
        if to < LOD:
            return Part(mat=mat)
        U, V, A = AXES[axis]
        o = outline(pts, r, k, crease=crease)
        if LOD and b < (0.003 if LOD == 1 else 0.02):
            b = 0
        b = min(b, abs(a1 - a0) * 0.45)
        lift = lambda q: q[:, :1] * U + q[:, 1:] * V
        N3 = lift(o.N)
        ins = o.inset(b) if b else o.P

        def wall(o_, N_, lo, hi):
            P = np.stack([lift(o_.P) + lo * A, lift(o_.P) + hi * A])
            uv = np.stack([np.stack([o_.U, np.full(len(o_.U), v)], 1) for v in (lo, hi)])
            st = np.stack([np.stack([o_.U / max(o_.U[-1], 1e-9), np.full(len(o_.U), v)], 1) for v in (0, 1)])
            return grid(P, np.stack([N_, N_]), uv, mat, np.stack([o_.E, o_.E]) * 0.8, st)

        out = wall(o, N3, a0 + b, a1 - b)
        for side, a, s in ((0, a0, -1), (1, a1, 1)):
            if b:
                rows = max(1, bk if LOD == 0 else 1)
                P, NN, uv = [], [], []
                for j in range(rows + 1):
                    c, d = math.cos(math.pi / 2 * j / rows), math.sin(math.pi / 2 * j / rows)
                    P.append(lift(o.P + (ins - o.P) * (1 - c)) + (a - s * b * (1 - d)) * A)
                    q = N3 * c + s * A * d
                    NN.append(q / np.linalg.norm(q, axis=1)[:, None])
                    uv.append(np.stack([o.U, np.full(len(o.U), a - s * b * (1 - d))], 1))
                st = np.stack([np.stack([o.U / max(o.U[-1], 1e-9), np.full(len(o.U), side)], 1)] * (rows + 1))
                g = grid(np.stack(P), np.stack(NN), np.stack(uv), edge or mat, np.ones((rows + 1, len(o.U))), st)
                if edge:
                    self.add(g.move(*at), to)
                else:
                    out = out + g
            if cap[side]:
                out = out + fill([ins[:-1]] + list(holes), (U, V), a * A, s * A, mat)
        for h in holes:
            ho = outline(h, 0, 1)
            w = wall(ho, -lift(ho.N), a0, a1)
            w.E[:] = 0
            out = out + w
        return self.add(out.move(*at), to)

    def box(self, size, at, mat, r=0.003, k=1, b=None, axis=None, to=9, bk=1):
        """Box with every edge rounded by about r. Extruded along its longest side unless axis is given."""
        sx, sy, sz = size
        axis = axis or "xyz"[int(np.argmax(size))]
        w, h, d = {"x": (sz, sy, sx), "y": (sx, sz, sy), "z": (sx, sy, sz)}[axis]
        return self.extrude(rect(w, h), -d / 2, d / 2, mat, r=r, k=k, b=min(r, 0.004) if b is None else b, bk=bk, axis=axis, to=to).move(*at)

    def lathe(self, prof, at, dir, mat, n=20, r=0.0, k=1, closed=False, to=9, a0=0.0, a1=360.0, crease=28, start=None):
        """Revolves (s, radius) points around the line through `at` along `dir`. s runs along dir."""
        if to < LOD:
            return Part(mat=mat)
        if LOD and self.trim and not closed:
            thin = lambda a, b: abs(a[0] - b[0]) < 1e-6 and 0 < a[1] < b[1] < a[1] + 0.0066
            prof = list(prof)
            while len(prof) > 2 and thin(prof[0], prof[1]):
                prof.pop(0)
            while len(prof) > 2 and thin(prof[-1], prof[-2]):
                prof.pop()
        o = outline(prof, r, k, closed=closed, crease=crease)
        d = unit(dir)
        ref = np.asarray(start, float) if start is not None else (DOWN if abs(d[1]) < 0.9 else BACK)
        u = unit(ref - d * (ref @ d))
        v = np.cross(d, u)
        n = segs(n) if abs(a1 - a0) >= 360 else max(1, round(segs(n) * abs(a1 - a0) / 360))
        a = np.radians(np.linspace(a0, a1, n + 1))
        c = np.cos(a)[None, :, None] * u + np.sin(a)[None, :, None] * v
        s, rad = o.P[:, 0][:, None, None], np.maximum(o.P[:, 1], 0)[:, None, None]
        P = np.asarray(at, float) + s * d + rad * c
        N = o.N[:, 0][:, None, None] * d + o.N[:, 1][:, None, None] * c
        rmax = max(o.P[:, 1].max(), 1e-6)
        uv = np.stack(np.broadcast_arrays((a * rmax)[None, :], o.U[:, None]), 2)
        st = np.stack(np.broadcast_arrays(np.linspace(0, 1, n + 1)[None, :], (o.U / max(o.U[-1], 1e-9))[:, None]), 2)
        return self.add(grid(P, N, uv, mat, np.broadcast_to(o.E[:, None], (len(o.E), n + 1)), st), to)

    def cyl(self, r, f0, f1, mat, x=0.0, y=0.0, n=20, b=0.0015, to=9, k=1, r1=None):
        """Capped cylinder along the forward axis from f0 to f1."""
        return self.lathe([(f0, 0), (f0, r, b), (f1, r if r1 is None else r1, b), (f1, 0)], (x, y, 0), FWD, mat, n, k=k, to=to)

    def rod(self, p0, p1, r, mat, n=8, b=0.0, to=9, k=1):
        """Capped cylinder between two points."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        return self.lathe([(0, 0), (0, r, b), (L, r, b), (L, 0)], p0, p1 - p0, mat, n, k=k, to=to)

    def ball(self, r, at, mat, n=16, squash=(1, 1, 1), to=9, dir=UP, half=False):
        """Sphere or ellipsoid. n is the count around the equator."""
        if to < LOD:
            return Part(mat=mat)
        m = max(3, segs(n) // 2)
        a = np.radians(np.linspace(0 if half else -90, 90, (max(2, m // 2) if half else m) + 1))
        p = self.lathe(np.stack([r * np.sin(a), r * np.cos(a)], 1), (0, 0, 0), dir, mat, n, crease=80, to=to)
        p.N = p.P / np.maximum(np.linalg.norm(p.P, axis=1), 1e-12)[:, None]
        return p.scale(squash).move(*at)

    def sweep(self, path, r, mat, n=8, closed=False, cap=True, to=9, prof=None, up=None):
        """Round tube along a path, or a flat outline when prof is given (page up follows `up`)."""
        if to < LOD:
            return Part(mat=mat)
        P = np.asarray(path, float)
        m = len(P)
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
        R = np.ones(m) if r is None else np.array(np.broadcast_to(np.asarray(r, float), m))
        F = np.zeros((m, 3))
        if up is not None:
            ups = np.broadcast_to(np.asarray(up, float), (m, 3))
            F = ups - (ups * T).sum(1)[:, None] * T
            F /= np.maximum(np.linalg.norm(F, axis=1), 1e-9)[:, None]
        else:  # parallel transport
            f = across(T[0])
            for i in range(m):
                f = unit(f - T[i] * (f @ T[i]))
                F[i] = f
            if closed:  # spread the closing twist along the loop
                e, last = F[0], unit(F[-1] - T[0] * (F[-1] @ T[0]))
                tw = math.atan2(np.cross(last, e) @ T[0], last @ e)
                for i in range(m):
                    q = tw * i / m
                    F[i] = F[i] * math.cos(q) + np.cross(T[i], F[i]) * math.sin(q)
        B = np.cross(T, F)
        if prof is None:
            n = segs(n) if n >= 8 else max(3 if LOD else n, n - LOD * 2)
            a = 2 * np.pi * np.arange(n + 1) / n
            pu = pn = np.stack([np.cos(a), np.sin(a)], 1)
            per, e = a * R.mean(), np.zeros(n + 1)
        else:
            pu, pn, per, e = prof.P, prof.N, prof.U, prof.E
        if closed:
            idx = np.r_[np.arange(m), 0]
            P, T, F, B, R = P[idx], T[idx], F[idx], B[idx], R[idx]
        X = P[:, None] + R[:, None, None] * (pu[None, :, :1] * B[:, None] + pu[None, :, 1:] * F[:, None])
        N = pn[None, :, :1] * B[:, None] + pn[None, :, 1:] * F[:, None]
        dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        if prof is None and np.ptp(R) > 1e-9:  # tilt the normals where the radius changes
            N = N - np.gradient(R, dist + np.arange(len(dist)) * 1e-9)[:, None, None] * T[:, None]
            N /= np.linalg.norm(N, axis=2)[..., None]
        uv = np.stack(np.broadcast_arrays(dist[:, None], per[None, :]), 2)
        st = np.stack(np.broadcast_arrays(dist[:, None] / max(dist[-1], 1e-9), (per / max(per[-1], 1e-9))[None, :]), 2)
        out = grid(X, N, uv, mat, np.broadcast_to(e[None, :], X.shape[:2]), st)
        if cap and not closed:
            for i, s in ((0, -1), (-1, 1)):
                if R[i] > 1e-6:
                    out = out + fill([pu[:-1] * R[i]], (B[i], F[i]), P[i], s * T[i], mat)
        return self.add(out, to)

    def loft(self, sections, mat, r=0.0, k=2, b=(0.0, 0.0), cap=(1, 1), to=9, crease=35.0, smooth_ring=False):
        """Skin through cross-sections (points, origin, page right, page up), which need the same point count."""
        if to < LOD:
            return Part(mat=mat)
        outs = [outline(s[0], r, k, crease=170 if smooth_ring else 28) for s in sections]
        if len({len(o.P) for o in outs}) != 1:
            raise ValueError(f"{self.name}: loft sections have different point counts {[len(o.P) for o in outs]}")
        fr = [(np.asarray(s[1], float), unit(s[2]), unit(s[3])) for s in sections]
        turn = lambda q, f: q[:, :1] * f[1] + q[:, 1:] * f[2]
        rows = [(f[0] + turn(o.P, f), turn(o.N, f), o) for o, f in zip(outs, fr)]
        ends = []
        for e, nb in ((0, 1), (-1, -2)):
            f = fr[e]
            w = np.cross(f[1], f[2])
            w = w if w @ (rows[e][0].mean(0) - rows[nb][0].mean(0)) > 0 else -w
            ends.append((outs[e], f, w, 0 if (LOD and b[e] < (0.003 if LOD == 1 else 0.02)) else b[e]))
        for e in (0, -1):
            if ends[e][3]:
                rows[e] = (rows[e][0] - ends[e][2] * ends[e][3], rows[e][1], outs[e])
        X, n2, E = (np.stack([q[0] for q in rows]), np.stack([q[1] for q in rows]), np.stack([q[2].E for q in rows]) * 0.8)
        m = len(X)
        dX = np.diff(X, axis=0)
        ln = np.maximum(np.linalg.norm(dX, axis=2), 1e-12)
        dn = dX / ln[..., None]
        dist = np.concatenate([[0], np.cumsum(ln.mean(1))])
        PP, NN, EE, VV = [], [], [], []

        def put(i, t):
            q = n2[i] - t * ((n2[i] * t).sum(1) / np.maximum((t * t).sum(1), 1e-12))[:, None]
            PP.append(X[i]), NN.append(q / np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None]), EE.append(E[i]), VV.append(dist[i])

        for i in range(m):
            if i in (0, m - 1):
                put(i, dn[0 if i == 0 else -1])
            elif np.degrees(np.arccos(np.clip((dn[i - 1] * dn[i]).sum(1), -1, 1))).max() > crease:
                put(i, dn[i - 1]), put(i, dn[i])
            else:
                wa, wb = 1 / ln[i - 1][:, None], 1 / ln[i][:, None]
                put(i, (dn[i - 1] * wa + dn[i] * wb) / (wa + wb))
        U, VV = np.mean([o.U for o in outs], 0), np.array(VV)
        uv = np.stack(np.broadcast_arrays(U[None, :], VV[:, None]), 2)
        st = np.stack(np.broadcast_arrays((U / U[-1])[None, :], (VV / max(VV[-1], 1e-9))[:, None]), 2)
        out = grid(np.stack(PP), np.stack(NN), uv, mat, np.stack(EE), st)
        for e, (o, f, w, bb) in zip((0, -1), ends):
            if not cap[e]:
                continue
            q = o.P
            if bb:
                q = o.inset(bb)
                uv2 = np.stack([np.stack([U, np.full(len(U), v)], 1) for v in (0, bb)])
                out = out + grid(np.stack([rows[e][0], f[0] + turn(q, f)]), np.stack([rows[e][1], np.tile(w, (len(q), 1))]), uv2, mat, np.ones((2, len(q))))
            out = out + fill([q[:-1]], (f[1], f[2]), f[0], w, mat)
        return self.add(out, to)

    def surface(self, fn, nu, nv, mat, close_u=False, close_v=False, to=9, lod=True, flip=None):
        """Free-form surface. fn(u, v) maps arrays in 0..1 to points; normals come from its derivatives.

        flip None points the normals away from the centre of the surface."""
        if to < LOD:
            return Part(mat=mat)
        if lod and LOD:
            q = 0.55 if LOD == 1 else 0.32
            nu, nv = max(4 if close_u else 1, round(nu * q)), max(4 if close_v else 1, round(nv * q))
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        e = 1e-4
        lim = lambda x, c, d=0.0: x if c else np.clip(x, d, 1 - d)

        def normal(u, v, d=0.0):
            du = fn(lim(u + e, close_u, d), v) - fn(lim(u - e, close_u, d), v)
            dv = fn(u, lim(v + e, close_v, d)) - fn(u, lim(v - e, close_v, d))
            return np.cross(du, dv)

        P, N = fn(u, v), normal(u, v)
        ln = np.linalg.norm(N, axis=2)
        if (ln < 1e-13).any():  # poles borrow the normal from just inside
            N = np.where((ln < 1e-13)[..., None], normal(lim(u, close_u, 0.003), lim(v, close_v, 0.003), 0.001), N)
            ln = np.maximum(np.linalg.norm(N, axis=2), 1e-30)
            for i in np.nonzero(np.linalg.norm(P - P[:, :1], axis=2).max(1) < 1e-7)[0]:
                N[i], ln[i] = unit((N[i] / ln[i][:, None]).mean(0)), 1
        N = N / np.maximum(ln, 1e-30)[..., None]
        if flip is None:
            flip = ((P - P.reshape(-1, 3).mean(0)) * N).sum() < 0
        st = np.stack([u, v], 2)
        return self.add(grid(P, -N if flip else N, st, mat, None, st), to)

    def mesh(self, P, F, mat, smooth=40.0, uv=None, to=9):
        """Triangle mesh with area-weighted normals split at creases, box-mapped unless uv is given."""
        if to < LOD:
            return Part(mat=mat)
        P, F = np.asarray(P, float), np.asarray(F, np.int64)
        g = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        fn = g / np.maximum(np.linalg.norm(g, axis=1), 1e-30)[:, None]
        cs = math.cos(math.radians(smooth))
        at = [[] for _ in P]
        for i, f in enumerate(F):
            for v in f:
                at[v].append(i)
        CP, CN, CU, T = [], [], [], []
        for i, f in enumerate(F):
            ax = int(np.argmax(np.abs(fn[i])))
            T.append([len(CP) + c for c in range(3)])
            for v in f:
                n = sum((g[j] for j in at[v] if fn[j] @ fn[i] > cs), np.zeros(3))
                q = P[v]
                CP.append(q), CN.append(unit(n) if np.linalg.norm(n) > 1e-20 else fn[i])
                CU.append(uv[v] if uv is not None else (q[2], -q[1]) if ax == 0 else (q[0], q[2]) if ax == 1 else (q[0], -q[1]))
        return self.add(Part(CP, CN, CU, T, mat), to)

    # -- soft and flat things
    def pillow(self, w, d, h, mat, at=(0, 0, 0), n=10, p=4.5, corner=0.35, bump=None, low=None, to=9, uv=None):
        """Cushion on the ground plane: domed above and, by default, half as deep below. Returns a height function.

        bump(x, z) adds wrinkles in metres. UVs are metric."""
        at = np.asarray(at, float)
        low = h * 0.5 if low is None else low
        edge = lambda s: np.maximum(1 - np.abs(s) ** p, 0) ** (1 / p)
        dense = lambda q: np.sign(q) * (1 - (1 - np.abs(q)) ** 1.7)

        def half(k, wrinkle):
            def fn(u, v):
                s, t = dense(2 * u - 1), dense(2 * v - 1)
                x, z = w / 2 * s * np.sqrt(1 - corner * t * t / 2), d / 2 * t * np.sqrt(1 - corner * s * s / 2)
                e = edge(s) * edge(t)
                y = k * e + (wrinkle(x, z) * e if wrinkle else 0)
                return np.stack([x, y, z], -1)
            return fn

        for k, wr, m_ in ((h, bump, n), (-low, None, max(3, n // 3))):
            if k:
                q = self.surface(half(k, wr), m_, m_, mat, to=to, flip=False)
                if len(q.P) and q.N[:, 1].sum() * k < 0:
                    q.N = -q.N
                    q.orient()
                q.uv01(w, d)
                q.move(*at)
                if uv and k > 0:
                    q.rect(uv)

        def top(x, z):
            x, z = np.asarray(x, float) - at[0], np.asarray(z, float) - at[2]
            e = edge(np.clip(2 * x / w, -1, 1)) * edge(np.clip(2 * z / d, -1, 1))
            return at[1] + h * e + (bump(x, z) * e if bump else 0)
        return top

    def print_on(self, name, top, x, z, w, h=None, mat="prop_items_decal", lift=0.0012, to=0, n=(8, 2), turn=0.0):
        """Atlas picture lying on a height function, readable from the front (-Z side)."""
        if to < LOD:
            return Part(mat=mat)
        x0, y0, x1, y1 = ATLAS[name]
        h = w * (y1 - y0) / (x1 - x0) if h is None else h
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))

        def fn(u, v):
            a, b = (0.5 - u) * w, (0.5 - v) * h  # seen from -Z, right is -X and up is +Z
            X, Z = x + a * c - b * s, z + a * s + b * c
            return np.stack([X, top(X, Z) + lift, Z], -1)
        q = self.surface(fn, *n, mat, to=to, flip=False)
        if q.N[:, 1].sum() < 0:
            q.N = -q.N
            q.orient()
        return q.rect(name).props(occlude=False)

    def card(self, a, b, c, d, mat="prop_items", name=None, su=1.0, sv=1.0, both=False, to=9):
        """Flat quad with corners top left, top right, bottom right, bottom left as seen from its front."""
        a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))
        nn = unit(np.cross(d - a, b - a))
        q = Part([a, b, c, d], [nn] * 4, np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], mat, None, [(0, 0), (su, 0), (su, sv), (0, sv)]).orient()
        if name:
            q.rect(name)
        else:
            q.uv01(np.linalg.norm(b - a) / su, np.linalg.norm(d - a) / sv)
        if both:
            r = q.copy()
            r.N = -r.N
            q = q + r.orient()
        return self.add(q, to)

    def strap(self, circles, x, w=0.018, t=0.0018, mat="prop_tape_red", lift=0.0006, n=20, to=9):
        """Tight band around round things: the convex hull of circles (z, y, radius) in the plane at x."""
        if to < LOD:
            return Part(mat=mat)
        n = segs(n)
        a = 2 * np.pi * np.arange(n) / n
        q = np.concatenate([np.stack([z + (r + lift) * np.cos(a), y + (r + lift) * np.sin(a)], 1) for z, y, r in circles])
        q = q[np.lexsort((q[:, 1], q[:, 0]))]
        turn = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        hull = []
        for pts in (q, q[::-1]):
            part = []
            for p in pts:
                while len(part) > 1 and turn(part[-2], part[-1], p) <= 1e-12:
                    part.pop()
                part.append(p)
            hull += part[:-1]
        h = np.array(hull)
        d = np.roll(h, -1, 0) - np.roll(h, 1, 0)
        up = np.stack([np.zeros(len(h)), -d[:, 0], d[:, 1]], 1)
        P = np.stack([np.full(len(h), x), h[:, 1], h[:, 0]], 1)
        return self.sweep(P, None, mat, closed=True, prof=outline(rect(w, t)), up=up / np.linalg.norm(up, axis=1)[:, None], to=to)

    def disc(self, at, normal, r, mat="prop_items", name=None, n=16, up=UP, to=9):
        """Flat round face, optionally with an atlas picture."""
        if to < LOD:
            return Part(mat=mat)
        nn = unit(normal)
        up = np.asarray(up, float)
        if abs(up @ nn) > 0.95:
            up = FWD
        v = unit(up - nn * (up @ nn))
        n = segs(n)
        a = 2 * np.pi * np.arange(n) / n
        P = np.asarray(at, float) + r * (np.cos(a)[:, None] * np.cross(v, nn) + np.sin(a)[:, None] * v)
        q = Part(P, np.tile(nn, (n, 1)), np.stack([r * np.cos(a), -r * np.sin(a)], 1), [(0, i, i + 1) for i in range(1, n - 1)], mat, None, np.stack([0.5 + 0.5 * np.cos(a), 0.5 - 0.5 * np.sin(a)], 1)).orient()
        return self.add(q.rect(name) if name else q, to)

    # -- composed parts
    def bolt(self, at, dir, r=0.004, h=0.004, mat="metal_brushed", to=0, socket=True, n=6):
        """Socket head cap screw."""
        prof = [(0, r * 1.04), (h, r * 0.94)] + ([(h, r * 0.52), (h * 0.35, 0)] if socket else [(h, 0)])
        return self.lathe(prof, at, dir, mat, n, to=to, crease=50)

    def nut(self, at, dir, r=0.005, h=0.004, mat="metal_brushed", to=0):
        """Hexagon nut."""
        if to < LOD:
            return Part(mat=mat)
        d = unit(dir)
        u = across(d)
        v = np.cross(d, u)
        a = np.radians(np.arange(6) * 60)
        q = np.stack([np.cos(a), np.sin(a)], 1) * r
        o = outline(q)
        P = np.stack([np.asarray(at, float) + o.P[:, :1] * u + o.P[:, 1:] * v + s * d for s in (0, h)])
        N = np.stack([o.N[:, :1] * u + o.N[:, 1:] * v] * 2)
        uv = np.stack([np.stack([o.U, np.full(len(o.U), s)], 1) for s in (0, h)])
        return self.add(grid(P, N, uv, mat) + fill([q], (u, v), np.asarray(at, float) + d * h, d, mat), to)

    def spring(self, p0, p1, R, r, turns, mat="metal_brushed", n=5, steps=9, to=9):
        """Coil spring between two points."""
        if to < LOD:
            return Part(mat=mat)
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        if LOD > 1:
            return self.rod(p0, p1, R * 0.8, mat, 5)
        if LOD:
            steps, n, turns = 4, 3, max(3, round(turns * 0.55))
        d = unit(p1 - p0)
        u = across(d)
        v = np.cross(d, u)
        a = np.linspace(0, 2 * np.pi * turns, turns * steps + 1)
        radial = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
        path = p0 + (p1 - p0) * (a / a[-1])[:, None] + R * radial
        tang = np.gradient(path, axis=0)
        tang /= np.linalg.norm(tang, axis=1)[:, None]
        radial -= (radial * tang).sum(1)[:, None] * tang
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        side = np.cross(tang, radial)
        q = 2 * np.pi * np.arange(n + 1) / n
        N = np.cos(q)[None, :, None] * radial[:, None] + np.sin(q)[None, :, None] * side[:, None]
        uv = np.stack(np.broadcast_arrays((a * R)[:, None], (q * r)[None, :]), 2)
        return self.add(grid(path[:, None] + r * N, N, uv, mat), to)

    def tslot(self, f0, f1, at, mat="metal_black", w=0.02, h=0.02, to=9, axis="z"):
        """T-slot aluminium extrusion along an axis. at is the centre of the profile."""
        if LOD:
            return self.extrude(rect(w, h), f0, f1, mat, r=0.001, k=1, b=0, axis=axis, to=to).move(*at)
        o, d, l = 0.0031, 0.0045, 0.0052  # half slot width, slot depth, half inner width

        def side(length):
            out = []
            count = max(1, round(length / 0.02))
            for i in range(count):
                c = length * (i + 0.5) / count
                out += [(c - o, 0), (c - o, d * 0.38), (c - l, d * 0.55), (c - l * 0.6, d), (c + l * 0.6, d), (c + l, d * 0.55), (c + o, d * 0.38), (c + o, 0)]
            return out
        pts = [(-w / 2, -h / 2, 0.0012)] + [(-w / 2 + a, -h / 2 + e, 0) for a, e in side(w)]
        pts += [(w / 2, -h / 2, 0.0012)] + [(w / 2 - e, -h / 2 + a, 0) for a, e in side(h)]
        pts += [(w / 2, h / 2, 0.0012)] + [(w / 2 - a, h / 2 - e, 0) for a, e in side(w)]
        pts += [(-w / 2, h / 2, 0.0012)] + [(-w / 2 + e, h / 2 - a, 0) for a, e in side(h)]
        return self.extrude(pts, f0, f1, mat, k=1, b=0, axis=axis, to=to).move(*at)

    def wrap(self, pts, p0, p1, right, up, mat, r=0.006, k=2, band=0.022, step=0.0008, tilt=0.0, to=9, caps=(0, 0), grow=0.0009):
        """Hockey tape around a straight handle with cross-section pts, from p0 to p1.

        Each band starts proud of the one before it, which gives the sawtooth of overlapping tape. tilt shears the
        bands so that they run diagonally."""
        if to < LOD:
            return Part(mat=mat)
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        d = (p1 - p0) / L
        U, V = unit(right), unit(up)
        o = outline(pts, r, k)
        bands = max(1, round(L / band)) if LOD == 0 else 1
        lift = lambda q: q[:, :1] * U + q[:, 1:] * V
        nn = lift(o.N) + d * (step * bands / L)
        nn /= np.linalg.norm(nn, axis=1)[:, None]
        shear = o.P[:, 1] / np.abs(o.P[:, 1]).max() * tilt * L / bands
        out = Part(mat=mat)
        for i in range(bands):
            rows = []
            for t, g in ((i / bands, grow + step), ((i + 1) / bands, grow)):
                s = np.clip(t * L + shear * (t not in (0, 1)) + (0.0015 if g == grow and i < bands - 1 else 0), 0, L)
                rows.append((p0 + s[:, None] * d + lift(o.P + o.N * g), s))
            uv = np.stack([np.stack([o.U, s], 1) for _, s in rows])
            st = np.stack([np.stack([o.U / o.U[-1], s / L], 1) for _, s in rows])
            out = out + grid(np.stack([q for q, _ in rows]), np.stack([nn, nn]), uv, mat, None, st)
        for e, c in enumerate(caps):
            if c:
                out = out + fill([(o.P + o.N * (grow + (0 if e else step)))[:-1]], (U, V), p1 if e else p0, d if e else -d, mat)
        return self.add(out, to)

    def grip(self, mat="prop_tape_black", length=0.112, rake=14.0, cap="plastic_red", depth=0.046, width=0.032, top=0.05):
        """Taped pistol grip around the origin, the shared handle of every gadget."""
        c, s = math.cos(math.radians(rake)), math.sin(math.radians(rake))
        up, fwd = vec(0, c, s * -1.0), vec(0, -s, -c)  # the handle leans back as it goes down
        sec = lambda w, d: rect(w, d)
        a, z = up * top, up * (top - length)
        slant = unit(fwd + up * 0.10)
        if LOD == 0:
            n = 6
            for i in range(n):
                row = []
                for t in (i / n, (i + 1) / n):
                    q = 1 + 0.07 * math.sin(math.pi * min(1, t * 1.15)) - 0.05 * t
                    g = 0.0018 if t == i / n else 0.0  # bands of tape overlap like shingles
                    row.append((sec(width * q + g, depth * q + g), a + (z - a) * t, RIGHT, slant))
                self.loft(row, mat, r=0.0125, k=3, cap=(i == 0, i == n - 1))
        else:
            self.loft([(sec(width, depth), a, RIGHT, slant), (sec(width, depth), z, RIGHT, slant)], mat, r=0.0125, k=2)
        if cap:
            q = sec(width * 1.10, depth * 1.08)
            self.loft([(q, z + up * 0.002, RIGHT, slant), (q, z - up * 0.010, RIGHT, slant)], cap, r=0.013, k=3, b=(0.001, 0.003))

    def trigger(self, f=0.047, y=0.030, mat="plastic_red", guard="metal_black", top=0.056, front=0.082, low=-0.004, w=0.012, back=0.012):
        """Curved trigger inside a flat bar guard."""
        pts = [(f + 0.006, top), (f + 0.004, y + 0.006), (f - 0.001, y - 0.004), (f + 0.004, y - 0.016), (f + 0.010, y - 0.018), (f + 0.007, y - 0.004), (f + 0.013, y + 0.008), (f + 0.018, top)]
        self.extrude(pts, -0.0045, 0.0045, mat, r=0.003, k=2, b=0.0012, to=1)
        path = bend([(0, top - 0.001, -front), (0, low + 0.004, -(front - 0.004)), (0, low, -(front - 0.02)), (0, low + 0.004, -back)], 0.014, 4)
        c = vec(0, (top + low) / 2 + 0.01, -(front + back) / 2)
        self.sweep(path, None, guard, prof=outline(rect(w, 0.0032), 0.0012, 1), up=np.array([unit(p - c) for p in path]), to=1)

    def tank(self, f0, f1, r, y=0.0, x=0.0, mat="prop_frost", n=24, dome=0.35, ribs=0, to=9, at=None, dir=None):
        """Frosted pressure tank with rounded shoulders. Its UVs run once along and a whole number of times around."""
        L = f1 - f0
        sh = min(r * dome, L * 0.3)
        prof = [(0, 0), (0, r * 0.55), (sh * 0.25, r * 0.80), (sh, r, sh * 0.9)]
        if ribs and LOD == 0:
            for i in range(ribs):
                c = sh + (L - 2 * sh) * (i + 0.5) / ribs
                g = min(0.006, (L - 2 * sh) / ribs * 0.3)
                prof += [(c - g, r, 0.002), (c - g * 0.4, r * 0.95, 0.002), (c + g * 0.4, r * 0.95, 0.002), (c + g, r, 0.002)]
        prof += [(L - sh, r, sh * 0.9), (L - sh * 0.25, r * 0.80), (L, r * 0.55), (L, 0)]
        p = self.lathe(prof, (x, y, -f0) if at is None else at, FWD if dir is None else dir, mat, n, k=3, to=to, crease=60)
        return p.uv01(max(1, round(2 * math.pi * r / max(L, 1e-6))), 1.0)

    def write(self, text, at, normal, up, h, mat, stroke=0.17, lift=0.0004, to=0):
        """Flat lettering of height h, centred on a point, for signs that need their own material."""
        if to < LOD:
            return Part(mat=mat)
        n, u = unit(normal), unit(up)
        lines, _, total = strokes(text, stroke)
        P, T = [], []
        for line in lines:
            a, b = ribbon(np.array(line, float) * h, stroke * h / 2)
            k = len(P)
            P += [p for pair in zip(a, b) for p in pair]
            for i in range(k, k + 2 * len(a) - 2, 2):
                T += [(i, i + 1, i + 3), (i, i + 3, i + 2)]
        q = np.array(P) - (total * h / 2, h / 2)
        P = np.asarray(at, float) + n * lift + q[:, :1] * np.cross(u, n) + q[:, 1:] * u
        return self.add(Part(P, [n] * len(P), q, T, mat).orient().props(occlude=False, ao=0), to)

    def decal(self, name, at, normal, up, w, h=None, mat="prop_items_decal", lift=0.0004, to=0):
        """Flat atlas picture. Its height follows from the cell's aspect ratio when h is left out."""
        if to < LOD:
            return Part(mat=mat)
        x0, y0, x1, y1 = ATLAS[name]
        h = w * (y1 - y0) / (x1 - x0) if h is None else h
        n = unit(normal)
        u = unit(np.asarray(up, float) - n * (np.asarray(up, float) @ n))
        c, rgt = np.asarray(at, float) + n * lift, np.cross(u, n)
        P = [c + rgt * (sx * w / 2) + u * (sy * h / 2) for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        p = Part(P, [n] * 4, np.zeros((4, 2)), [(0, 1, 2), (0, 2, 3)], mat, None, [(0, 0), (1, 0), (1, 1), (0, 1)]).orient()
        return self.add(p.rect(name).props(occlude=False), to)

    def decal_round(self, name, at, dir, r, s, out, w, h=None, mat="prop_items_decal", lift=0.0004, to=0, around=False, up=UP, n=6):
        """Atlas picture wrapped on a cylinder from `at` along `dir`, centred at distance s and facing `out`.

        Text runs along the axis; with around=True it runs around the cylinder. `up` picks which way is up."""
        if to < LOD:
            return Part(mat=mat)
        x0, y0, x1, y1 = ATLAS[name]
        h = w * (y1 - y0) / (x1 - x0) if h is None else h
        d = unit(dir)
        c0 = unit(np.asarray(out, float) - d * (np.asarray(out, float) @ d))
        if around:
            v = d if d @ np.asarray(up, float) >= 0 else -d
            u = np.cross(v, c0)
        else:
            u = d if np.cross(c0, d) @ np.asarray(up, float) >= 0 else -d
            v = np.cross(c0, u)
        rr = r + lift
        P, N, st = [], [], []
        n = n if LOD == 0 else max(2, n // 2)
        for i in range(n + 1):
            q = i / n - 0.5
            a = q * (w if around else h) / rr
            c = c0 * math.cos(a) + (u if around else v) * math.sin(a)
            for e in (-0.5, 0.5):
                P.append(np.asarray(at, float) + d * s + c * rr + (v * e * h if around else u * e * w))
                N.append(c)
                st.append((q + 0.5, 0.5 - e) if around else (e + 0.5, 0.5 - q))
        P, N = np.array(P).reshape(n + 1, 2, 3), np.array(N).reshape(n + 1, 2, 3)
        p = grid(P, N, np.zeros((n + 1, 2, 2)), mat, None, np.array(st, float))
        return self.add(p.rect(name).props(occlude=False), to)

    def gauge(self, at, normal, up, r=0.02, depth=0.012, face="gauge", bezel="chrome", n=20, stem=None):
        """Round dial with a bezel and a lit face."""
        nn, at = unit(normal), np.asarray(at, float)
        if LOD > (1 if r > 0.02 else 0):
            return
        self.lathe([(-depth, 0), (-depth, r * 0.9, 0.002), (-depth * 0.35, r * 0.96), (0.0, r, 0.0015), (0.002, r * 0.95, 0.001), (0.0005, r * 0.86), (-0.002, r * 0.84)], at, nn, bezel, n, to=1)
        if LOD < 2:
            m = segs(n)
            u = unit(np.asarray(up, float) - nn * (np.asarray(up, float) @ nn))
            a = 2 * np.pi * np.arange(m) / m
            P = at - nn * 0.0015 + r * 0.85 * (np.cos(a)[:, None] * np.cross(u, nn) + np.sin(a)[:, None] * u)
            st = np.stack([0.5 + 0.5 * np.cos(a), 0.5 - 0.5 * np.sin(a)], 1)
            self.add(Part(P, np.tile(nn, (m, 1)), st, [(0, i, i + 1) for i in range(1, m - 1)], "prop_items_lit", None, st).orient().rect(face), 1)
        if stem is not None:
            self.rod(stem, at - nn * depth, 0.0045, "brass", 8, to=1)

    def hose(self, pts, r=0.0045, mat="rubber_black", n=7, steps=5, ends="brass", to=1):
        """Flexible hose with crimped fittings on both ends."""
        c = curve(pts, steps)
        self.sweep(c, r, mat, n, cap=False, to=to)
        for p, q in ((c[0], c[1]), (c[-1], c[-2])) if ends else ():
            self.lathe([(-0.002, r * 1.55), (0.007, r * 1.55, 0.001), (0.008, r * 1.25), (0.013, r * 1.25, 0.001), (0.013, r)], p, q - p, ends, 8, to=0)

    def ziptie(self, at, axis, r, mat="plastic_black", to=0):
        """Cable tie around a tube of radius r."""
        self.lathe([(-0.0018, r + 0.0002), (-0.0018, r + 0.0012), (0.0018, r + 0.0012), (0.0018, r + 0.0002)], at, axis, mat, 12, to=to)
        self.box((0.005, 0.005, 0.005), np.asarray(at, float) + across(unit(axis)) * (r + 0.002), mat, r=0.0008, to=to)

    def clamp(self, at, axis, r, mat="metal_brushed", w=0.009, to=0, screw=UP):
        """Worm-drive hose clamp."""
        a, screw = unit(axis), np.asarray(screw, float)
        self.lathe([(-w / 2, r), (-w / 2, r + 0.0012), (w / 2, r + 0.0012), (w / 2, r)], at, a, mat, 20, to=to)
        u = unit(screw - a * (screw @ a))
        t, c = np.cross(a, u), np.asarray(at, float) + u * (r + 0.0035)
        self.rod(c - t * 0.007, c + t * 0.007, 0.0038, mat, 8, 0.0008, to=to)
        self.bolt(c + t * 0.007, t, 0.0032, 0.003, mat, to=to)


def quat(m):
    """Rotation matrix to a quaternion x, y, z, w."""
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0, 0, 0, (m[k, j] - m[j, k]) / s]
        q[i], q[j], q[k] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    q = np.array(q) / np.linalg.norm(q)
    return [round(float(x), 6) + 0.0 for x in (q if q[3] >= 0 else -q)]


# ---------------------------------------------------------------- baking and export

def hemisphere(n):
    """Cosine-weighted directions around +Z on a Fibonacci spiral."""
    i = np.arange(n) + 0.5
    r, a = np.sqrt(i / n), i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - i / n)], 1)


def occlusion(P, N, casters, reach, rays=56, floor=None):
    """Openness per vertex, 0 to 1, and whether the vertex is buried inside other parts."""
    if not len(casters):
        return np.ones(len(P)), np.zeros(len(P), bool)
    tree = BVHTree.FromPolygons([tuple(p) for p in P], [tuple(int(v) for v in t) for t in casters], all_triangles=True)
    g = np.cross(P[casters[:, 1]] - P[casters[:, 0]], P[casters[:, 2]] - P[casters[:, 0]])
    H = hemisphere(rays)
    key = np.round(np.concatenate([P * 2e4, N * 60], 1)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    out, inside = np.zeros(len(first)), np.zeros(len(first), bool)
    bias = min(0.0008, reach * 0.01)
    for w, i in enumerate(first):
        p, n = P[i], N[i]
        t = unit(np.cross(n, (0, 1, 0) if abs(n[1]) < 0.9 else (1, 0, 0)))
        D = H[:, :1] * t + H[:, 1:2] * np.cross(n, t) + H[:, 2:] * n
        o = Vector(p + n * bias)
        occ, back = 0.0, 0
        for d in D:
            hit = tree.ray_cast(o, Vector(d), reach)
            if hit[0] is not None:
                back += g[hit[2]] @ d > 0
                occ += (1 - hit[3] / reach) ** 0.7
            elif floor is not None and d[1] < -1e-3:
                q = (o[1] - floor) / -d[1]
                if 0 <= q < reach * 3:
                    occ += 0.6 * (1 - q / (reach * 3))
        out[w], inside[w] = 1 - occ / rays, back > rays * 0.4
    inv = inv.reshape(-1)
    return out[inv], inside[inv]


def noise3(P, f):
    """Smooth value noise in 0..1."""
    q = P * f
    i = np.floor(q).astype(np.int64)
    t = q - i
    t = t * t * (3 - 2 * t)
    h = lambda a: ((a[:, 0] * 73856093 ^ a[:, 1] * 19349663 ^ a[:, 2] * 83492791) % 1000003 * 7919 % 1009) / 1009.0
    r = 0
    for c in range(8):
        o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1])
        r = r + h(i + o) * np.prod(np.where(o, t, 1 - t), 1)
    return r


def bake(m, reach, floor=None, rays=56, wear=1.0, grime=0.35):
    """Merges the parts of a model into welded arrays grouped by material, with occlusion, grime and scuffs."""
    parts = [p for p in m.parts if len(p.T)]
    order = {}
    for p in parts:
        order.setdefault(p.mat, len(order))
    parts.sort(key=lambda p: order[p.mat])
    size = [len(p.P) for p in parts]
    base = np.cumsum([0] + size)
    cat = lambda f: np.concatenate([f(p) for p in parts])
    each = lambda f: np.repeat([f(p) for p in parts], size)
    P, N, UV, E = cat(lambda p: p.P), cat(lambda p: p.N), cat(lambda p: p.UV), cat(lambda p: p.E)
    T = np.concatenate([p.T + base[i] for i, p in enumerate(parts)])
    mat = np.concatenate([np.full(len(p.T), order[p.mat]) for p in parts])
    cast = np.concatenate([np.full(len(p.T), p.occlude and p.mat not in CLEAR) for p in parts])
    N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    ok = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) > 1e-10
    T, mat, cast = T[ok], mat[ok], cast[ok]
    ao, inside = occlusion(P, N, T[cast], reach, rays, floor)
    # Vertices buried in other parts take the value of their visible neighbours, or long faces would fade to black.
    if inside.any():
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        known = ~inside
        for _ in range(4):
            s, c = np.zeros(len(P)), np.zeros(len(P))
            q = e[known[e[:, 1]]]
            np.add.at(s, q[:, 0], ao[q[:, 1]]), np.add.at(c, q[:, 0], 1)
            new = ~known & (c > 0)
            if not new.any():
                break
            ao[new] = s[new] / c[new] * 0.8
            known |= new
        ao[~known] = 0.35
    R = np.clip(1 - (1 - np.clip(ao, 0, 1) ** 1.15) * each(lambda p: p.ao), 0, 1)
    # The renderer darkens and roughens by G, and shifts the brightness by 10 % either way with A. So G is grime, which
    # settles in crevices and in patches, and A lightens scuffed edges.
    f = 0.35 / max(reach, 1e-3)
    nz = 0.6 * noise3(P + 3.1, 9 * f) + 0.4 * noise3(P + 7.7, 31 * f)
    G = np.clip(grime * (0.75 * (1 - R) + 0.45 * np.clip(nz * 1.6 - 0.6, 0, 1)) * (1 - 0.7 * E), 0, 1)
    A = np.clip(each(lambda p: 0.5 if p.var is None else p.var) + 0.5 * wear * E * (0.35 + 0.65 * nz), 0, 1)
    tile = each(lambda p: next((1 / v for k, v in TILES if p.mat.startswith(k)), 1.0))
    UV = UV * tile[:, None]
    C = np.round(np.stack([R, G, np.zeros(len(P)), A], 1) * 255).astype(np.uint8)
    key = np.concatenate([np.round(P * 5e4), np.round(N * 400), np.round(UV * 2e4), C[:, [1, 3]], each(lambda p: order[p.mat])[:, None]], 1).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    T = inv.reshape(-1)[T]
    good = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T, mat = T[good], mat[good]
    subs = [(n, T[mat == i]) for n, i in order.items() if (mat == i).any()]
    # First-use order keeps the vertex cache warm.
    flat = np.concatenate([t for _, t in subs]).reshape(-1)
    used = flat[np.sort(np.unique(flat, return_index=True)[1])]
    remap = np.full(len(first), -1)
    remap[used] = np.arange(len(used))
    first = first[used]
    return P[first], N[first], UV[first], C[first], [(n, remap[t]) for n, t in subs]


def build(name, fn, distances, reach=0.12, floor=None, rays=56, wear=1.0, grime=0.35, trim=False, out=None, quiet=False):
    """Runs a builder once per LOD and writes Assets/props/<name>.hfa. Returns a summary."""
    global LOD
    arrays = {k: [] for k in ("position", "normal", "uv", "color")}
    index, lods, count, vbase, ibase = [], [], [], 0, 0
    sockets, collision = {}, []
    for i, dist in enumerate(distances):
        LOD = i
        m = Model(name, trim)
        fn(m)
        if i == 0:
            sockets, collision = m.sockets, m.collision
        P, N, UV, C, subs = bake(m, reach, floor, rays if i == 0 else rays // 2 + 8, wear, grime)
        if STATS and int(STATS) == i:
            lines = {}
            for p in m.parts:
                ok = np.linalg.norm(np.cross(p.P[p.T[:, 1]] - p.P[p.T[:, 0]], p.P[p.T[:, 2]] - p.P[p.T[:, 0]]), axis=1) > 1e-10 if len(p.T) else np.zeros(0)
                k = (getattr(p, "line", 0), p.mat)
                lines[k] = lines.get(k, 0) + int(ok.sum())
            print("  LOD", i, " ".join(f"{l}:{mat}={n}" for (l, mat), n in sorted(lines.items(), key=lambda q: -q[1])[:28]))
        entry = []
        for mat, t in subs:
            entry.append({"material": mat, "indexOffset": ibase, "indexCount": int(t.size)})
            index.append((t + vbase).astype(np.uint32).reshape(-1))
            ibase += int(t.size)
        for k, a in zip(("position", "normal", "uv"), (P, N, UV)):
            arrays[k].append(a.astype(np.float32))
        arrays["color"].append(C)
        vbase += len(P)
        lods.append({"maxDistance": float(dist), "submeshes": entry})
        count.append(sum(s["indexCount"] for s in entry) // 3)
    LOD = 0
    data = {k: np.concatenate(v) for k, v in arrays.items()}
    data["index"] = np.concatenate(index)
    lo, hi = data["position"].min(0), data["position"].max(0)
    meta = {"name": name, "bounds": {"min": [float(x) for x in lo], "max": [float(x) for x in hi]}, "lods": lods}
    if collision:
        meta["collision"] = collision
    if sockets:
        meta["sockets"] = sockets
    path = out or os.path.join(ROOT, "Assets/props", name + ".hfa")
    hfa.write(path, "mesh", meta, data)
    if not quiet:
        size = hi - lo
        print(f"{name:18s} tris {'/'.join(map(str, count)):>18s}  verts {vbase:6d}  subs {'/'.join(str(len(l['submeshes'])) for l in lods):>8s}  "
              f"size {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f}  {os.path.getsize(path) / 1024:.0f} KB", flush=True)
    return {"name": name, "tris": count, "bounds": meta["bounds"], "sockets": sockets}
