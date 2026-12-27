"""Modelling kit for the environment props: primitives, normals, baked occlusion, LODs and HFA export.

A prop is a function that draws into a Prop. It runs once per LOD. The primitives drop bevels, sides and
fillets by themselves at lower detail, so most props need one description plus a few `p.fine()` blocks.

Everything is in game axes: +X right, +Y up, +Z back, so the front of a prop faces -Z. Metres.
Run through props.py; see the usage text there.
"""
import json
import math
import os
import random
import sys
import zlib
from contextlib import contextmanager

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import hfa  # noqa: E402
import props_materials  # noqa: E402

SURFACE = {n: i for i, n in enumerate(
    "concrete brick metal wood glass grass dirt carpet tile snow fabric foliage water asphalt plastic flesh".split())}

# Materials whose texture has a direction. "v": the grain runs down the image, "u": across it.
GRAIN = {"wood_oak": "v", "wood_dark": "v", "wood_ply": "v", "wood_panel_oak": "v", "wood_panel_walnut": "v",
         "metal_brushed": "u", "wood_floor_maple": "v", "wood_floor_oak": "v", "tie_wood": "v"}


def vec(*a):
    return np.array(a if len(a) > 1 else a[0], dtype=float)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def rotation(rx=0, ry=0, rz=0):
    """Degrees about the game axes, right-handed: z first, then x, then y."""
    a, b, c = map(math.radians, (rx, ry, rz))
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Y @ X @ Z


# ---------------------------------------------------------------- outlines and paths

def rrect(w, d, r, n=3, cx=0.0, cy=0.0):
    """Counter-clockwise rectangle with rounded corners."""
    r = min(r, w / 2 - 1e-4, d / 2 - 1e-4)
    if r <= 0 or n < 1:
        return [(cx + sx * w / 2, cy + sy * d / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    out = []
    for (sx, sy), a0 in zip(((1, 1), (-1, 1), (-1, -1), (1, -1)), (0, 90, 180, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            out.append((cx + sx * (w / 2 - r) + r * math.cos(a), cy + sy * (d / 2 - r) + r * math.sin(a)))
    return out


def circle(r, n, cx=0.0, cy=0.0, ry=None, start=0.0):
    ry = r if ry is None else ry
    return [(cx + r * math.cos(start + 2 * math.pi * i / n), cy + ry * math.sin(start + 2 * math.pi * i / n)) for i in range(n)]


def arc(cx, cy, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
            for i in range(n + 1)]


def poly_area(pts):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, list(pts[1:]) + [pts[0]]))


def inset(pts, d):
    """Moves every edge of a counter-clockwise outline inwards by d."""
    n, out = len(pts), []
    for i in range(n):
        p0, p1, p2 = (np.array(pts[j % n], float) for j in (i - 1, i, i + 1))
        e1, e2 = unit(p1 - p0), unit(p2 - p1)
        n1, n2 = np.array([-e1[1], e1[0]]), np.array([-e2[1], e2[0]])
        m = n1 + n2
        out.append(tuple(p1 + m * d / max(0.25, 1 + float(n1 @ n2))))
    return out


def simplify(pts, tol):
    """Ramer-Douglas-Peucker for open polylines of any dimension."""
    pts = [np.asarray(p, float) for p in pts]
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    L2 = float(ab @ ab)
    best, k = -1.0, 0
    for i in range(1, len(pts) - 1):
        t = 0.0 if L2 < 1e-12 else min(1, max(0, float((pts[i] - a) @ ab) / L2))
        d = float(np.linalg.norm(pts[i] - a - ab * t))
        if d > best:
            best, k = d, i
    if best <= tol:
        return [a, b]
    return simplify(pts[:k + 1], tol)[:-1] + simplify(pts[k:], tol)


def fillet(pts, r, n, closed=False):
    """Rounds the corners of a polyline with arcs of radius r in n segments."""
    pts = [np.asarray(p, float) for p in pts]
    if r <= 0 or n < 1:
        return pts
    m, out = len(pts), []
    for i, p in enumerate(pts):
        if not closed and i in (0, m - 1):
            out.append(p)
            continue
        a, b = pts[i - 1], pts[(i + 1) % m]
        d1, d2 = p - a, b - p
        l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if l1 < 1e-9 or l2 < 1e-9:
            out.append(p)
            continue
        d1, d2 = d1 / l1, d2 / l2
        ang = math.acos(max(-1.0, min(1.0, float(d1 @ d2))))
        if ang < 0.03 or ang > 3.1:
            out.append(p)
            continue
        t = min(r * math.tan(ang / 2), 0.48 * l1, 0.48 * l2)
        rr = t / math.tan(ang / 2)
        c = p + unit(d2 - d1) * rr / math.cos(ang / 2)
        u, w = p - d1 * t - c, p + d2 * t - c
        for k in range(n + 1):
            f = k / n
            out.append(c + (u * math.sin((1 - f) * ang) + w * math.sin(f * ang)) / math.sin(ang))
    return out


def bezier(p0, p1, p2, p3, n):
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    out = []
    for i in range(n + 1):
        t = i / n
        out.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3)
    return out


def spline(pts, n):
    """Catmull-Rom through the points, n segments per span."""
    P = [np.asarray(p, float) for p in pts]
    P = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out.append(P[-2])
    return out


# ---------------------------------------------------------------- normals

def corner_normals(v, faces, angle):
    """Area-weighted corner normals. Faces that meet at more than `angle` degrees stay sharp.

    Returns corner normals, corner-to-face, corner-to-vertex, face normals and face centroids.
    """
    sizes = np.fromiter((len(f) for f in faces), int, len(faces))
    cv = np.concatenate([np.asarray(f, int) for f in faces])
    cf = np.repeat(np.arange(len(faces)), sizes)
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    nxt = np.arange(len(cv)) + 1
    nxt[start + sizes - 1] = start
    o = v[cv[start]][cf]
    fn = np.zeros((len(faces), 3))
    np.add.at(fn, cf, np.cross(v[cv] - o, v[cv[nxt]] - o))
    twice = np.linalg.norm(fn, axis=1)
    fu = fn / np.maximum(twice, 1e-20)[:, None]
    w = np.maximum(twice, 1e-14) ** 1.5
    cen = np.zeros((len(faces), 3))
    np.add.at(cen, cf, v[cv])
    cen /= sizes[:, None]
    order = np.argsort(cv, kind="stable")
    _, first, cnt = np.unique(cv[order], return_index=True, return_counts=True)
    out = np.empty((len(cv), 3))
    c = math.cos(math.radians(angle)) - 1e-6
    for k in np.unique(cnt):
        ci = order[first[cnt == k][:, None] + np.arange(k)]
        F = cf[ci]
        N = fu[F]
        W = (np.einsum("mik,mjk->mij", N, N) >= c) * w[F][:, None, :]
        out[ci] = np.einsum("mij,mjk->mik", W, N)
    ln = np.linalg.norm(out, axis=1)
    bad = ln < 1e-20
    out[bad] = fu[cf[bad]]
    out /= np.where(bad, 1, ln)[:, None]
    return out, cf, cv, start, sizes, fu, cen


_TANGENTS = {0: ((0, 0, -1), (0, -1, 0)), 1: ((1, 0, 0), (0, 0, 1)), 2: ((1, 0, 0), (0, -1, 0))}


def box_uv(v, faces, fu, grain_axis=None, grain_dir="v", offset=(0.0, 0.0)):
    """Metric box projection per face. The grain follows grain_axis (0, 1, 2) wherever that lies in the face."""
    out = []
    for f, n in zip(faces, fu):
        a = int(np.argmax(np.abs(n)))
        s = 1.0 if n[a] >= 0 else -1.0
        U, W = (np.array(t, float) for t in _TANGENTS[a])
        if a == 1:
            W = W * s
        else:
            U = U * s
        if grain_axis is not None and grain_axis != a:
            along_u = abs(U[grain_axis]) > 0.5
            if along_u != (grain_dir == "u"):
                U, W = -W, U
        p = v[list(f)]
        out.append(np.stack([p @ U + offset[0], p @ W + offset[1]], 1))
    return np.concatenate(out)


# ---------------------------------------------------------------- the prop

class Prop:
    def __init__(self, name, lod=0):
        self.name, self.lod = name, lod
        self.rng = random.Random(zlib.crc32(name.encode()))
        self.R, self.T, self.stack = np.eye(3), np.zeros(3), []
        self.material, self.variation, self.skip = "metal_grey", 0.5, False
        self.chunks = []          # finished corner arrays, one per primitive
        self.boxes, self.sockets = [], {}
        self.lamps = []           # strips of light, see lamp()
        self.wind = 0.0

    # -- state

    @contextmanager
    def at(self, pos=(0, 0, 0), rx=0, ry=0, rz=0, s=1.0, mirror=None):
        """Moves, turns and scales everything drawn inside. mirror is "x" or "z"."""
        self.stack.append((self.R, self.T))
        M = rotation(rx, ry, rz) * s
        if mirror:
            M = M @ np.diag([-1.0 if mirror == a else 1.0 for a in "xyz"])
        self.T = self.R @ np.asarray(pos, float) + self.T
        self.R = self.R @ M
        try:
            yield self
        finally:
            self.R, self.T = self.stack.pop()

    @contextmanager
    def use(self, material, variation=None):
        old = self.material, self.variation
        self.material = material
        if variation is not None:
            self.variation = variation
        try:
            yield self
        finally:
            self.material, self.variation = old

    @contextmanager
    def fine(self, below=1):
        """Drawn only at LODs below the given one."""
        old = self.skip
        self.skip = self.skip or self.lod >= below
        try:
            yield self
        finally:
            self.skip = old

    @contextmanager
    def only(self, *lods):
        old = self.skip
        self.skip = self.skip or self.lod not in lods
        try:
            yield self
        finally:
            self.skip = old

    # -- raw geometry

    def add(self, v, faces, uv=None, mat=None, smooth=35, edge=None, closed=False, grain=None, var=None, wind=None, normals=None):
        """uv: per vertex (n,2), or per corner, or None for metric box projection. edge: indices of bevel faces."""
        if self.skip or not len(faces):
            return
        v = np.asarray(v, float).reshape(-1, 3)
        faces = [tuple(f) for f in faces]
        mat = mat or self.material
        if closed:
            # Fan volume decides which way is out.
            vol = 0.0
            for f in faces:
                a = v[f[0]]
                for i in range(1, len(f) - 1):
                    vol += float(np.dot(a, np.cross(v[f[i]], v[f[i + 1]])))
            if vol < 0:
                faces = [f[::-1] for f in faces]
        sizes = np.fromiter((len(f) for f in faces), int, len(faces))
        cv = np.concatenate([np.asarray(f, int) for f in faces])
        if uv is None:
            _, _, _, _, _, fu, _ = corner_normals(v, faces, 1)
            if grain is None and mat in GRAIN:
                grain = int(np.argmax(np.ptp(v, axis=0)))
            off = (self.rng.random() * 1.7, self.rng.random() * 1.7) if mat in GRAIN else (0.0, 0.0)
            scale = abs(np.linalg.det(self.R)) ** (1 / 3)
            cuv = box_uv(v * scale, faces, fu, grain, GRAIN.get(mat, "v"), off)
        else:
            uv = np.asarray(uv, float)
            cuv = uv[cv] if len(uv) == len(v) and len(uv) != len(cv) else uv
        w = v @ self.R.T + self.T
        if np.linalg.det(self.R) < 0:
            # Reverse each face, and its corner data with it.
            start = np.r_[0, np.cumsum(sizes)[:-1]]
            rev = np.concatenate([np.arange(s + k - 1, s - 1, -1) for s, k in zip(start, sizes)])
            cuv = cuv[rev]
            faces = [f[::-1] for f in faces]
        cn, cf, cv, start, sizes, fu, cen = corner_normals(w, faces, smooth)
        if normals is not None:
            cn = (np.asarray(normals, float) @ np.linalg.inv(self.R))[cv]
            cn /= np.maximum(np.linalg.norm(cn, axis=1), 1e-12)[:, None]
        ed = np.zeros(len(faces), bool)
        if edge is not None:
            ed[list(edge)] = True
        tris = []
        for i, f in enumerate(faces):
            s, k = start[i], len(f)
            if k == 3:
                tris.append((s, s + 1, s + 2))
            elif k == 4:
                p = w[list(f)]
                # Split along the shorter diagonal, but never fold a concave quad.
                n = fu[i]
                ok02 = np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) > 0 and np.dot(np.cross(p[2] - p[0], p[3] - p[0]), n) > 0
                ok13 = np.dot(np.cross(p[2] - p[1], p[3] - p[1]), n) > 0 and np.dot(np.cross(p[3] - p[1], p[0] - p[1]), n) > 0
                if ok02 and (not ok13 or np.linalg.norm(p[2] - p[0]) <= np.linalg.norm(p[3] - p[1]) * 1.001):
                    tris += [(s, s + 1, s + 2), (s, s + 2, s + 3)]
                else:
                    tris += [(s + 1, s + 2, s + 3), (s + 1, s + 3, s)]
            else:
                p = w[list(f)]
                n = fu[i]
                a = int(np.argmin(np.abs(n)))
                t1 = unit(np.cross(n, np.eye(3)[a]))
                t2 = np.cross(n, t1)
                flat = [Vector((float(q @ t1), float(q @ t2), 0)) for q in p]
                for t in tessellate_polygon([flat]):
                    (ax, ay), (bx, by), (cx, cy) = (flat[j].xy for j in t)
                    if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
                        t = (t[0], t[2], t[1])
                    tris.append(tuple(s + j for j in t))
        pull = (cen[cf] - w[cv]) * 0.25
        ln = np.linalg.norm(pull, axis=1)
        pull *= np.minimum(1, 0.15 / np.maximum(ln, 1e-9))[:, None]
        wd = np.full(len(cv), self.wind) if wind is None else np.asarray(wind, float)[cv]
        va = self.variation if var is None else var
        va = np.full(len(cv), va) if np.isscalar(va) else np.asarray(va, float)[cv]
        self.chunks.append(dict(p=w[cv], n=cn, uv=cuv, pull=pull, edge=ed[cf], var=va, wind=wd, tri=np.array(tris, int), mat=mat))

    # -- primitives

    def box(self, c, s, b=None, mat=None, rx=0, ry=0, rz=0, skip="", top=None, lean=None, var=None, keep=False, grain=None):
        """Box of full size s centred on c with chamfered edges.

        skip lists faces to leave out, e.g. "-y+z". top=(sx, sz) scales the top face. lean=(dx, dz) shifts it.
        """
        x, y, z = (0.5 * float(k) for k in s)
        m = min(x, y, z) * 2
        if b is None:
            b = min(0.006, max(0.0012, 0.14 * m))
        b = min(b, 0.35 * m)
        drop = {(1 if skip[i] == "+" else -1, "xyz".index(skip[i + 1])) for i in range(0, len(skip), 2)}
        if self.lod >= 1 or b <= 0:
            v = np.array([(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
            F = {(-1, 0): (0, 1, 3, 2), (1, 0): (4, 6, 7, 5), (-1, 1): (0, 4, 5, 1), (1, 1): (2, 3, 7, 6),
                 (-1, 2): (0, 2, 6, 4), (1, 2): (1, 5, 7, 3)}
            faces, edge = [f for k, f in F.items() if k not in drop], None
        else:
            v, idx = [], {}
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        for a in range(3):
                            q = [sx * x, sy * y, sz * z]
                            for k in range(3):
                                if k != a:
                                    q[k] -= b * (sx, sy, sz)[k]
                            idx[(sx, sy, sz), a] = len(v)
                            v.append(q)
            v = np.array(v, float)
            faces = []
            for a in range(3):
                o = [k for k in range(3) if k != a]
                for sg in (-1, 1):
                    if (sg, a) in drop:
                        continue
                    ring = []
                    for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        k = [0, 0, 0]
                        k[a], k[o[0]], k[o[1]] = sg, s1, s2
                        ring.append(idx[tuple(k), a])
                    faces.append(ring)
            big = len(faces)
            for a in range(3):       # edges parallel to axis a
                o = [k for k in range(3) if k != a]
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        if (s1, o[0]) in drop and (s2, o[1]) in drop:
                            continue
                        lo, hi = [0, 0, 0], [0, 0, 0]
                        lo[a], hi[a] = -1, 1
                        lo[o[0]] = hi[o[0]] = s1
                        lo[o[1]] = hi[o[1]] = s2
                        faces.append([idx[tuple(lo), o[0]], idx[tuple(hi), o[0]], idx[tuple(hi), o[1]], idx[tuple(lo), o[1]]])
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        faces.append([idx[(sx, sy, sz), a] for a in range(3)])
            # Orient everything away from the centre.
            for i, f in enumerate(faces):
                q = v[f]
                n = np.cross(q[1] - q[0], q[2] - q[0])
                if n @ q.mean(0) < 0:
                    faces[i] = f[::-1]
            edge = range(big, len(faces))
        t = (v[:, 1] + y) / max(2 * y, 1e-9)
        if top:
            v[:, 0] *= 1 + (top[0] - 1) * t
            v[:, 2] *= 1 + (top[1] - 1) * t
        if lean:
            v[:, 0] += lean[0] * t
            v[:, 2] += lean[1] * t
        with self.at(c, rx, ry, rz):
            self.add(v, faces, mat=mat, smooth=50, edge=edge, var=var, grain=grain)

    def rbox(self, c, s, r, n=1, sub=(0, 0, 0), crown=0.0, mat=None, rx=0, ry=0, rz=0, skip="", var=None, top=None, lean=None):
        """Box with rounded edges, for cushions and mouldings. sub adds inner cuts, crown bulges the top (+y)."""
        if self.lod >= 1:
            return self.box(c, s, mat=mat, rx=rx, ry=ry, rz=rz, skip=skip, var=var, top=top, lean=lean)
        h = np.array(s, float) / 2
        r = min(r, float(h.min()) * 0.999)
        inner = h - r

        def cuts(a):
            t = [math.tan(math.radians(45 * (n - i) / n)) for i in range(n + 1)]
            lo = [(-inner[a] - r * k, -k) for k in t]
            mid = [(-inner[a] + 2 * inner[a] * j / (sub[a] + 1), 0.0) for j in range(1, sub[a] + 1)]
            hi = [(inner[a] + r * k, k) for k in reversed(t)]
            return lo + mid + hi

        verts, index, faces = [], {}, []

        def vid(p):
            k = tuple(np.round(p, 6))
            if k not in index:
                index[k] = len(verts)
                verts.append(p)
            return index[k]

        drop = {(1 if skip[i] == "+" else -1, "xyz".index(skip[i + 1])) for i in range(0, len(skip), 2)}
        for a in range(3):
            o1, o2 = [k for k in range(3) if k != a]
            c1, c2 = cuts(o1), cuts(o2)
            for sg in (-1, 1):
                if (sg, a) in drop:
                    continue
                grid = []
                for q1, k1 in c1:
                    row = []
                    for q2, k2 in c2:
                        d = np.zeros(3)
                        d[a], d[o1], d[o2] = sg, k1, k2
                        base = np.zeros(3)
                        base[a] = sg * inner[a]
                        base[o1] = min(max(q1, -inner[o1]), inner[o1])
                        base[o2] = min(max(q2, -inner[o2]), inner[o2])
                        row.append(vid(base + r * unit(d)))
                    grid.append(row)
                for i in range(len(c1) - 1):
                    for j in range(len(c2) - 1):
                        f = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
                        q = np.array([verts[k] for k in f])
                        nn = np.cross(q[2] - q[0], q[3] - q[1])
                        faces.append(f if nn @ q.mean(0) > 0 else f[::-1])
        v = np.array(verts)
        if crown:
            k = np.clip(1 - (v[:, 0] / h[0]) ** 2, 0, 1) * np.clip(1 - (v[:, 2] / h[2]) ** 2, 0, 1)
            v[:, 1] += np.where(v[:, 1] > 0, crown * k, 0)
        t = (v[:, 1] + h[1]) / (2 * h[1])
        if top:
            v[:, 0] *= 1 + (top[0] - 1) * t
            v[:, 2] *= 1 + (top[1] - 1) * t
        if lean:
            v[:, 0] += lean[0] * t
            v[:, 2] += lean[1] * t
        with self.at(c, rx, ry, rz):
            self.add(v, faces, mat=mat, smooth=62, var=var)

    def sides(self, r, seg):
        """How many sides a round part of radius r gets at this LOD."""
        if self.lod == 0:
            return seg
        k = 3 if r < 0.02 else 4 if r < 0.05 else 6 if r < 0.14 else 8
        return min(seg, k if self.lod == 1 else max(3, k - 2))

    def sweep(self, path, section, mat=None, up=(0, 1, 0), closed=False, caps=True, smooth=35, var=None, scale=None, miter=True, spin=None):
        """Carries a section (side, up) along a path, with its faces outwards. scale gives a factor per path point."""
        P = np.array([np.asarray(p, float) for p in path])
        n, k = len(P), len(section)
        S = np.array(section, float)
        up = unit(up)
        d = np.roll(P, -1, 0) - P
        L = np.linalg.norm(d, axis=1)
        d /= np.maximum(L, 1e-12)[:, None]
        if not closed:
            d[-1] = d[-2]
        rings, dist = [], 0.0
        prev_side = None
        run = []
        for i in range(n):
            din = d[i - 1] if (closed or i > 0) else d[i]
            dout = d[i] if (closed or i < n - 1) else d[i - 1]
            t = unit(din + dout) if np.linalg.norm(din + dout) > 1e-6 else dout
            side = np.cross(t, up)
            if np.linalg.norm(side) < 1e-3 or prev_side is not None and spin == "transport":
                side = prev_side - t * float(prev_side @ t) if prev_side is not None else np.cross(t, unit(vec(0.31, 0.12, 0.95)))
            side = unit(side)
            prev_side = side
            u = np.cross(side, t)
            off = S[:, :1] * side + S[:, 1:] * u
            if scale is not None:
                off = off * scale[i]
            half = math.acos(max(-1, min(1, float(din @ dout)))) / 2
            if miter and half > 0.02:
                b = unit(dout - din)
                off = off + np.outer(off @ b, b) * (1 / max(0.3, math.cos(half)) - 1)
            rings.append(P[i] + off)
            run.append(dist)
            dist += L[i]
        per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(S, -1, 0) - S, axis=1))]
        v = np.concatenate(rings)
        faces, uv = [], []
        spans = n if closed else n - 1
        # Of a counter-clockwise section the faces would look inwards in this order. Without caps nobody would notice: `add` can only turn
        # what is closed, and a bar that is inside out still looks like a bar, but no light reaches it.
        turn = -1 if poly_area([tuple(q) for q in S]) > 0 else 1
        for i in range(spans):
            j = (i + 1) % n
            r1 = dist if j == 0 else run[j]
            for a in range(k):
                b = (a + 1) % k
                faces.append((i * k + a, i * k + b, j * k + b, j * k + a)[::turn])
                uv += [(per[a], run[i]), (per[a + 1], run[i]), (per[a + 1], r1), (per[a], r1)][::turn]
        if GRAIN.get(mat or self.material) == "u":
            uv = [(y, x) for x, y in uv]
        if caps and not closed:
            first, last = tuple(range(k))[::-turn], tuple(range(k))[::turn]
            faces += [first, tuple((n - 1) * k + a for a in last)]
            uv += [tuple(S[q]) for q in first + last]
        self.add(v, faces, uv=uv, mat=mat, smooth=smooth, var=var, closed=not closed and caps or closed)

    def tube(self, path, r, seg=8, bend=0.0, n=3, mat=None, closed=False, caps=True, var=None, taper=None):
        """Round bar along a path. bend rounds its corners. taper is the end radius as a fraction of r."""
        seg = self.sides(r, seg)
        if self.lod >= 1:
            n = 1
            if bend < 0.03:
                bend = 0
        P = fillet(path, bend, n, closed)
        if self.lod >= 1 and not closed and len(P) > 3:
            P = simplify(P, r * 0.7 if self.lod == 1 else r * 2)
        up = vec(0, 1, 0)
        d = unit(np.asarray(P[1]) - np.asarray(P[0]))
        if abs(d @ up) > 0.95:
            up = vec(0, 0, 1)
        sc = None if taper is None else [1 + (taper - 1) * i / (len(P) - 1) for i in range(len(P))]
        sec = circle(r, seg, start=math.pi / seg)
        self.sweep(P, sec, mat=mat, up=up, closed=closed, caps=caps and (self.lod == 0 or r > 0.03), smooth=min(80, 360 / seg + 8), var=var,
                   scale=sc, spin="transport")

    def cyl(self, a, b, r, r2=None, seg=12, bevel=0.0, mat=None, caps=(True, True), var=None):
        """Cylinder or cone from a to b, with chamfered rims."""
        a, b = vec(a), vec(b)
        L = float(np.linalg.norm(b - a))
        r2 = r if r2 is None else r2
        if self.lod >= 1:
            bevel = 0
        bevel = min(bevel, 0.45 * L, 0.6 * max(r, r2))
        prof = []
        if caps[0]:
            prof.append((0, 0))
        prof += [(r - bevel, 0), (r, bevel)] if bevel and caps[0] else [(r, 0)]
        prof += [(r2, L - bevel), (r2 - bevel, L)] if bevel and caps[1] else [(r2, L)]
        if caps[1]:
            prof.append((0, L))
        d = unit(b - a)
        ref = vec(0, 0, 1) if abs(d[1]) > 0.9 else vec(0, 1, 0)
        x = unit(np.cross(d, ref))
        z = np.cross(x, d)
        old = self.R, self.T
        self.T = self.R @ a + self.T
        self.R = self.R @ np.stack([x, d, z], 1)
        try:
            self.lathe(prof, seg=seg, mat=mat, var=var, rm=max(r, r2))
        finally:
            self.R, self.T = old

    def lathe(self, prof, seg=16, mat=None, smooth=None, var=None, c=(0, 0, 0), rm=None, tol=None, a0=0.0, a1=360.0):
        """Turns a profile of (radius, y) from bottom to top about the y axis. Points at radius 0 close it.

        seg can be a tuple with the exact number of sides for each LOD, for parts that have to meet.
        """
        rm = max(p[0] for p in prof) if rm is None else rm
        seg = seg[min(self.lod, len(seg) - 1)] if isinstance(seg, tuple) else self.sides(rm, seg)
        if self.lod >= 1 and len(prof) > 4:
            prof = [tuple(q) for q in simplify(prof, tol or 0.06 * rm)]
        full = abs(a1 - a0) >= 359.9
        m = seg if full else seg + 1
        v, rows, run, s = [], [], [], 0.0
        for i, (r, y) in enumerate(prof):
            if i:
                s += math.hypot(r - prof[i - 1][0], y - prof[i - 1][1])
            run.append(s)
            if r < 1e-6:
                rows.append([len(v)] * m)
                v.append((0, y, 0))
            else:
                rows.append(list(range(len(v), len(v) + m)))
                for k in range(m):
                    a = math.radians(a0 + (a1 - a0) * k / seg)
                    v.append((r * math.cos(a), y, -r * math.sin(a)))
        faces, uv, edge = [], [], []
        step = math.radians(a1 - a0) / seg * rm
        for i in range(len(prof) - 1):
            flat = abs(prof[i + 1][1] - prof[i][1]) < 1e-6
            size = math.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1])
            for k in range(seg):
                a, b = rows[i][k], rows[i][(k + 1) % m]
                e, d = rows[i + 1][k], rows[i + 1][(k + 1) % m]
                if a == b and e == d:
                    continue
                q = [a, b, d, e]
                t = [(k * step, -run[i]), ((k + 1) * step, -run[i]), ((k + 1) * step, -run[i + 1]), (k * step, -run[i + 1])]
                if flat:
                    t = [(v[j][0], v[j][2]) for j in q]
                if a == b:
                    q, t = [a, d, e], [t[0], t[2], t[3]]
                elif e == d:
                    q, t = [a, b, d], [t[0], t[1], t[2]]
                if size < 0.02 and not flat and 0 < i < len(prof) - 2:
                    edge.append(len(faces))
                faces.append(q)
                uv += t
        # Merge flat discs into one polygon each: far fewer triangles than a fan.
        faces, uv, edge = _merge_discs(faces, uv, edge, prof, seg, full)
        with self.at(c):
            self.add(v, faces, uv=uv, mat=mat, smooth=smooth or min(75, max(35, 360 / seg + 6)), edge=edge, var=var)

    def sphere(self, c, r, seg=12, rings=8, mat=None, squash=(1, 1, 1), var=None):
        seg = self.sides(r, seg)
        rings = rings if self.lod == 0 else max(3, min(rings, seg // 2 + 1))
        prof = [(r * math.sin(math.pi * i / rings), -r * math.cos(math.pi * i / rings)) for i in range(rings + 1)]
        prof[0], prof[-1] = (0, -r), (0, r)
        v, faces = [], []
        rows = []
        for i, (q, y) in enumerate(prof):
            if i in (0, rings):
                rows.append([len(v)] * seg)
                v.append((0, y, 0))
            else:
                rows.append(list(range(len(v), len(v) + seg)))
                v += [(q * math.cos(2 * math.pi * k / seg), y, -q * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        uv = [(0, 0)] * len(v)
        for i in range(rings):
            for k in range(seg):
                f = [rows[i][k], rows[i][(k + 1) % seg], rows[i + 1][(k + 1) % seg], rows[i + 1][k]]
                f = [a for j, a in enumerate(f) if a not in f[:j]]
                faces.append(f)
        v = np.array(v) * np.array(squash)
        with self.at(c):
            self.add(v, faces, mat=mat, smooth=85, var=var)

    def extrude(self, outline, a, b, axis="y", bevel=0.0, mat=None, smooth=35, caps=(True, True), var=None, grain=None, tol=0.0):
        """Prism of a 2D outline from a to b along an axis, with chamfered end faces.

        axis "y": outline is (x, z). axis "z": outline is (x, y). axis "x": outline is (z, y).
        """
        pts = [tuple(map(float, q)) for q in outline]
        if self.lod >= 1:
            bevel = 0
            if len(pts) > 6 and tol >= 0:
                size = max(np.ptp([q[0] for q in pts]), np.ptp([q[1] for q in pts]))
                half = len(pts) // 2
                t = tol or 0.02 * size
                pts = [tuple(q) for q in simplify(pts[:half + 1], t)[:-1] + simplify(pts[half:] + pts[:1], t)[:-1]]
        if poly_area(pts) < 0:
            pts = pts[::-1]
        a, b = min(a, b), max(a, b)
        k = len(pts)
        rings = [(a, inset(pts, bevel)), (a + bevel, pts), (b - bevel, pts), (b, inset(pts, bevel))] if bevel else [(a, pts), (b, pts)]
        place = {"y": lambda q, t: (q[0], t, q[1]), "z": lambda q, t: (q[0], q[1], t), "x": lambda q, t: (t, q[1], q[0])}[axis]
        v = np.array([place(q, t) for t, ring in rings for q in ring], float)
        faces, edge = [], []
        for i in range(len(rings) - 1):
            for j in range(k):
                if bevel and i in (0, 2):
                    edge.append(len(faces))
                faces.append((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))
        if caps[0]:
            faces.append(tuple(range(k))[::-1])
        if caps[1]:
            faces.append(tuple((len(rings) - 1) * k + j for j in range(k)))
        if axis != "z":       # (x, z) and (z, y) are left-handed with their axis
            faces = [f[::-1] for f in faces]
        self.add(v, faces, mat=mat, smooth=smooth, edge=edge, var=var, grain=grain)

    def shell(self, fn, nu, nv, thick=0.0, mat=None, smooth=50, var=None, uv=None, flip=False, back=None, vs=None, us=None):
        """Curved sheet: fn(u, v) for u, v in 0..1. With thickness it gets a back face and rims.

        us and vs list the parameters of the rows at LOD0 when they should not be evenly spaced.
        """
        if self.lod >= 1:
            nu, nv, us, vs = max(1, nu // 3), max(1, nv // 3), None, None
        us = us or [i / nu for i in range(nu + 1)]
        vs = vs or [j / nv for j in range(nv + 1)]
        nu, nv = len(us) - 1, len(vs) - 1
        G = np.array([[fn(a, b) for b in vs] for a in us], float)
        du = np.gradient(G, axis=0) if nu > 1 else np.repeat((G[1:] - G[:1]), 2, 0)
        dv = np.gradient(G, axis=1) if nv > 1 else np.repeat((G[:, 1:] - G[:, :1]), 2, 1)
        N = np.cross(du, dv)
        N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
        if flip:
            N = -N
        m = nv + 1
        idx = lambda i, j: i * m + j  # noqa: E731
        front = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for i in range(nu) for j in range(nv)]
        if flip:
            front = [f[::-1] for f in front]
        lu = np.cumsum(np.r_[0, np.linalg.norm(np.diff(G[:, nv // 2], axis=0), axis=1)])
        lv = np.cumsum(np.r_[0, np.linalg.norm(np.diff(G[nu // 2], axis=0), axis=1)])
        tuv = np.array([[(lu[i], lv[j]) for j in range(m)] for i in range(nu + 1)]).reshape(-1, 2) if uv is None else uv
        if thick <= 0:
            self.add(G.reshape(-1, 3), front, uv=tuv, mat=mat, smooth=smooth, var=var)
            return
        A, B = (G + N * thick / 2).reshape(-1, 3), (G - N * thick / 2).reshape(-1, 3)
        self.add(A, front, uv=tuv, mat=mat, smooth=smooth, var=var)
        self.add(B, [f[::-1] for f in front], uv=tuv, mat=back or mat, smooth=smooth, var=var)
        ring = [idx(i, 0) for i in range(nu)] + [idx(nu, j) for j in range(nv)] + [idx(i, nv) for i in range(nu, 0, -1)] + [idx(0, j) for j in range(nv, 0, -1)]
        k = len(ring)
        v = np.concatenate([A[ring], B[ring]])
        rim = [(j, j + k, (j + 1) % k + k, (j + 1) % k) for j in range(k)]
        if flip:
            rim = [f[::-1] for f in rim]
        # Outward means away from the sheet's centre line on average.
        q = v[list(rim[0])]
        nrm = np.cross(q[1] - q[0], q[2] - q[0])
        if nrm @ (q.mean(0) - v.mean(0)) < 0:
            rim = [f[::-1] for f in rim]
        self.add(v, rim, mat=back or mat, smooth=40, var=var, edge=range(k) if self.lod == 0 else None)

    def loft(self, rings, mat=None, caps=(True, True), smooth=40, var=None, closed=True, uv=None):
        """Skin through rings of equal length."""
        R = [np.asarray(r, float) for r in rings]
        k = len(R[0])
        v = np.concatenate(R)
        faces = []
        for i in range(len(R) - 1):
            for j in range(k if closed else k - 1):
                a, b = i * k + j, i * k + (j + 1) % k
                faces.append((a, b, b + k, a + k))
        if caps[0]:
            faces.append(tuple(range(k))[::-1])
        if caps[1]:
            faces.append(tuple((len(R) - 1) * k + j for j in range(k)))
        self.add(v, faces, mat=mat, smooth=smooth, var=var, closed=closed and all(caps), uv=uv)

    def quad(self, tl, bl, br, tr, uv=(0, 0, 1, 1), mat=None, var=None):
        """Flat picture, corners as seen from the front. uv is (left, top, right, bottom)."""
        u0, v0, u1, v1 = uv
        self.add([tl, bl, br, tr], [(0, 1, 2, 3)], uv=[(u0, v0), (u0, v1), (u1, v1), (u1, v0)], mat=mat, var=var)

    def card(self, c, w, h, uv=(0, 0, 1, 1), mat=None, face="-z", var=None):
        """Picture facing -z (default), +z, -x, +x or +y."""
        x, y, z = c
        a, b = w / 2, h / 2
        R = {"-z": (-1, 0), "+z": (1, 0), "-x": (0, 1), "+x": (0, -1)}
        if face == "+y":
            return self.quad((x - a, y, z - b), (x - a, y, z + b), (x + a, y, z + b), (x + a, y, z - b), uv, mat, var)
        rx, rz = R[face]
        P = lambda s, t: (x + s * a * rx, y + t * b, z + s * a * rz)  # noqa: E731
        self.quad(P(-1, 1), P(-1, -1), P(1, -1), P(1, 1), uv, mat, var)

    def ribbon(self, pts, width, normal=(0, 0, -1), mat=None, closed=False, uv=None):
        """Flat strip along a path, facing normal: painted lines, seams, straps."""
        P = [np.asarray(q, float) for q in pts]
        n = len(P)
        N = unit(normal)
        v = []
        for i, q in enumerate(P):
            a = P[i - 1] if i or closed else P[i]
            b = P[(i + 1) % n] if i < n - 1 or closed else P[i]
            t = unit(b - a)
            side = unit(np.cross(N, t))
            half = 1.0
            if (i or closed) and (i < n - 1 or closed):
                half = 1 / max(0.35, float(unit(q - a) @ t))
            w = width[i] if hasattr(width, "__len__") else width
            v += [q + side * w / 2 * half, q - side * w / 2 * half]
        k = n if closed else n - 1
        f = [(2 * i, 2 * i + 1, 2 * ((i + 1) % n) + 1, 2 * ((i + 1) % n)) for i in range(k)]
        q = v[f[0][1]] - v[f[0][0]], v[f[0][2]] - v[f[0][0]]
        if np.cross(*q) @ N < 0:
            f = [c[::-1] for c in f]
        self.add(np.array(v), f, mat=mat, smooth=60, uv=uv)

    def text(self, s, height, c=(0, 0, 0), ry=180, rx=0, rz=0, mat=None, depth=0.0, align="CENTER", res=2, spacing=1.0, width=None):
        """Lettering of the given capital height, centred on c, facing -Z by default."""
        if self.skip:
            return
        v, f = _glyphs(s, height, depth, align, res, spacing)
        if width:
            w = np.ptp(v[:, 0])
            if w > width:
                v = v * np.array([width / w, 1, 1])
        with self.at(c, rx=rx, ry=ry, rz=rz):
            self.add(v, f, mat=mat, smooth=30)

    # -- metadata

    def col(self, c, s, surface="wood", yaw=0.0):
        """Collision box of full size s centred on c."""
        if self.lod == 0:
            c = self.R @ np.asarray(c, float) + self.T
            self.boxes.append(dict(center=[round(float(x), 4) for x in c], half=[round(float(x) / 2, 4) for x in s],
                                   yaw=round(math.radians(yaw), 5), surface=SURFACE[surface]))

    def lamp(self, x0, x1, y, z0, z1, radiance=12.0):
        """A strip of light that looks down. What it does to the materials of props_materials.LAMPLIT is worked out here and
        travels with the prop, so a lit train costs no more than a dark one. Give the strip itself light_panel."""
        if not self.skip:
            q = [self.R @ np.array([x, y, z]) + self.T for x, z in ((x0, z0), (x1, z1))]
            self.lamps.append((min(q[0][0], q[1][0]), max(q[0][0], q[1][0]), q[0][1], min(q[0][2], q[1][2]), max(q[0][2], q[1][2]), radiance))

    def socket(self, name, pos, down=False):
        """Marks a point for other generators. Lamp sockets point down."""
        if self.lod == 0:
            q = (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)) if down else (0.0, 0.0, 0.0, 1.0)
            p = self.R @ np.asarray(pos, float) + self.T
            self.sockets[name] = dict(position=[round(float(x), 4) for x in p], rotation=[round(x, 6) for x in q])


def _merge_discs(faces, uv, edge, prof, seg, full):
    """Replaces the triangle fans that close a lathe by single polygons."""
    if not full or seg < 4:
        return faces, uv, edge
    out, ouv, oedge, c = [], [], [], 0
    start = 0
    spans = []
    for f in faces:
        spans.append((c, len(f)))
        c += len(f)
    i = 0
    row = 0
    counts = []
    for j in range(len(prof) - 1):
        a, b = prof[j][0] < 1e-6, prof[j + 1][0] < 1e-6
        counts.append(0 if a and b else seg)
    for j, n in enumerate(counts):
        block = range(start, start + n)
        start += n
        flat = abs(prof[j + 1][1] - prof[j][1]) < 1e-6
        apex_lo, apex_hi = prof[j][0] < 1e-6, prof[j + 1][0] < 1e-6
        if n and flat and (apex_lo or apex_hi):
            poly, puv = [], []
            for b in block:
                s, _ = spans[b]
                # Fan triangles are (apex, next, this) at the bottom and (this, next, apex) at the top.
                pick = 2 if apex_lo else 0
                poly.append(faces[b][pick])
                puv.append(uv[s + pick])
            if apex_lo:
                poly, puv = poly[::-1], puv[::-1]
            out.append(poly)
            ouv += puv
        else:
            for b in block:
                s, k = spans[b]
                if b in edge:
                    oedge.append(len(out))
                out.append(faces[b])
                ouv += uv[s:s + k]
    return out, ouv, oedge


_font_cache = {}


def _glyphs(s, height, depth, align, res, spacing):
    key = (s, height, depth, align, res, spacing)
    if key in _font_cache:
        return _font_cache[key]
    import bpy
    cu = bpy.data.curves.new("text", "FONT")
    cu.body, cu.size, cu.resolution_u = s, 1.0, res
    cu.align_x = align
    cu.space_character = spacing
    cu.extrude = depth / 2 / max(height, 1e-6) * 0.727 if depth else 0
    cu.fill_mode = "FRONT"
    ob = bpy.data.objects.new("text", cu)
    bpy.context.scene.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = ob.evaluated_get(dg).to_mesh()
    v = np.array([tuple(x.co) for x in me.vertices], float)
    f = [tuple(p.vertices) for p in me.polygons]
    ob.evaluated_get(dg).to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    # Weld, since text comes with loose edges between front and sides.
    cap = 0.727
    y0 = 0.0
    v = v * (height / cap)
    v[:, 1] -= y0 + height / 2
    if depth:
        v[:, 2] += depth / 2
        front = [q for q in f if all(abs(v[i][2] - v[:, 2].max()) < 1e-6 for i in q)]
        side = [q for q in f if q not in front and not all(abs(v[i][2] - v[:, 2].min()) < 1e-6 for i in q)]
        f = front + side
    _font_cache[key] = (v, f)
    return v, f


# ---------------------------------------------------------------- occlusion and assembly

def _hemisphere(n):
    """Cosine-weighted directions about +Z on a spiral."""
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    a = i * math.pi * (1 + 5 ** 0.5)
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(np.maximum(0, 1 - r * r))], 1)


def occlusion(points, normals, bvh, radius, samples=48):
    D = _hemisphere(samples)
    n = normals
    a = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    t = np.cross(a, n)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    b = np.cross(n, t)
    out = np.ones(len(points))
    cast = bvh.ray_cast
    for i in range(len(points)):
        ang = (i * 0.61803) % 1 * 2 * math.pi
        c, s = math.cos(ang), math.sin(ang)
        d = (D[:, :1] * c - D[:, 1:2] * s) * t[i] + (D[:, :1] * s + D[:, 1:2] * c) * b[i] + D[:, 2:3] * n[i]
        o = Vector(points[i])
        occ = 0.0
        for q in d.tolist():
            h = cast(o, q, radius)[3]
            if h is not None:
                occ += 1 - h / radius
        out[i] = 1 - occ / samples
    return out


LAMP_FULL = 2.5            # light (irradiance / pi) that the largest vertex colour stands for


def lamplight(points, normals, bvh, lamps, step=0.4, reach=5.0):
    """Light of the strips at points, as irradiance / pi, with the shadows of what stands in between."""
    out = np.zeros(len(points))
    cast = bvh.ray_cast
    for x0, x1, y, z0, z1, L in lamps:
        n = max(1, int(round((z1 - z0) / step)))
        z = z0 + (z1 - z0) * (np.arange(n) + 0.5) / n
        q = np.stack([np.full(n, (x0 + x1) / 2), np.full(n, y - 0.02), z], 1)
        area = (x1 - x0) * (z1 - z0) / n
        for i in range(len(points)):
            d = q - points[i]
            near = np.nonzero(np.abs(d[:, 2]) < reach)[0]
            if not len(near):
                continue
            d = d[near]
            s = np.maximum((d * d).sum(1), 0.05)
            r = np.sqrt(s)
            e = L * area / math.pi * np.maximum(d @ normals[i], 0) / r * np.maximum(d[:, 1], 0) / r / s
            o = Vector(points[i])
            for k in np.nonzero(e > 1e-4)[0]:
                if cast(o, Vector(d[k] / r[k]), float(r[k]) - 0.01)[3] is None:
                    out[i] += e[k]
        # The strip stands a little proud of the ceiling and brightens it.
        up = (normals[:, 1] < -0.4) & (points[:, 1] > y - 0.4) & (points[:, 2] > z0 - 0.5) & (points[:, 2] < z1 + 0.5)
        dx = np.maximum(np.maximum(x0 - points[:, 0], points[:, 0] - x1), 0)
        out += up * 0.055 * L * np.exp(-(dx / 0.28) ** 2)
    return out


def compile_lod(p, spec):
    """Turns the primitives of one LOD into welded vertex arrays and one index list per material."""
    ch = p.chunks
    pos = np.concatenate([c["p"] for c in ch])
    nrm = np.concatenate([c["n"] for c in ch])
    uv = np.concatenate([c["uv"] for c in ch])
    pull = np.concatenate([c["pull"] for c in ch])
    edge = np.concatenate([c["edge"] for c in ch])
    var = np.concatenate([c["var"] for c in ch])
    wind = np.concatenate([c["wind"] for c in ch])
    base = np.r_[0, np.cumsum([len(c["p"]) for c in ch])[:-1]]
    tri = [c["tri"] + b for c, b in zip(ch, base)]

    # Occlusion once per position and normal.
    key = np.concatenate([np.round(pos * 5000), np.round(nrm * 20)], 1).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv)
    pl = np.stack([np.bincount(inv, pull[:, k]) for k in range(3)], 1) / cnt[:, None]
    # Sample a little way into the face, but never below the surface of a coarse round part.
    pl -= nrm[first] * np.minimum(0, np.einsum("ij,ij->i", pl, nrm[first]))[:, None]
    allv = [tuple(q) for q in pos.tolist()]
    faces = [tuple(t) for t in np.concatenate(tri).tolist()]
    R = spec["ao"]
    lo, hi = pos.min(0) - R - 0.2, pos.max(0) + R + 0.2

    def plane(pts):
        s = len(allv)
        allv.extend(pts)
        faces.append((s, s + 1, s + 2))
        faces.append((s, s + 2, s + 3))

    if spec["ground"]:
        y = -0.002
        plane([(lo[0], y, lo[2]), (lo[0], y, hi[2]), (hi[0], y, hi[2]), (hi[0], y, lo[2])])
    if spec["wall"] is not None:
        z = spec["wall"]
        plane([(lo[0], lo[1], z), (hi[0], lo[1], z), (hi[0], hi[1], z), (lo[0], hi[1], z)])
    if spec["ceiling"] is not None:
        y = spec["ceiling"]
        plane([(lo[0], y, lo[2]), (hi[0], y, lo[2]), (hi[0], y, hi[2]), (lo[0], y, hi[2])])
    bvh = BVHTree.FromPolygons(allv, faces, all_triangles=True, epsilon=0.0)
    rays = spec["rays"] if p.lod == 0 else 32
    P0, N0 = pos[first], nrm[first]
    ao = occlusion(P0 + pl + N0 * 0.0015, N0, bvh, R, rays)
    # A corner hidden under an overlapping panel says nothing about its face, so look further in.
    dark = np.nonzero(ao < 0.55)[0]
    if len(dark):
        far = occlusion(P0[dark] + pl[dark] * 2.4 + N0[dark] * 0.0015, N0[dark], bvh, R, rays)
        ao[dark] = np.maximum(ao[dark], far * 0.88)
    ao = np.clip(ao, 0, 1) ** spec["ao_power"]
    ao = np.maximum(ao, spec["ao_min"] if p.lod == 0 else max(0.42, spec["ao_min"]))[inv]

    # Wear: exposed edges, scuffs near the floor and dirt in the corners.
    h = np.sin(pos[:, 0] * 12.9898 + pos[:, 1] * 78.233 + pos[:, 2] * 37.719) * 43758.5453
    noise = h - np.floor(h)
    d = spec["dirt"]
    wear = d * (0.12 + 0.25 * noise) + 0.45 * d * (1 - ao)
    if spec["ground"]:
        wear += 0.7 * d * np.exp(-np.maximum(pos[:, 1], 0) / 0.12)
    wear = np.where(edge, wear + 0.55 * d + 0.08, wear)

    if p.lamps:
        lit = np.concatenate([np.full(len(c["p"]), c["mat"] in props_materials.LAMPLIT) for c in ch])
        some = np.nonzero(np.bincount(inv, lit) > 0)[0]
        e = np.zeros(len(P0))
        e[some] = lamplight(P0[some] + pl[some] + N0[some] * 0.0015, N0[some], bvh, p.lamps) + 0.12
        wear = np.where(lit, np.sqrt(np.clip(e[inv] / LAMP_FULL, 0, 1)), wear)

    col = np.stack([ao, np.clip(wear, 0, 1), np.clip(wind, 0, 1), np.clip(var, 0, 1)], 1)
    col = np.round(col * 255).astype(np.uint8)

    k = np.concatenate([np.round(pos * 1e5), np.round(nrm * 500), np.round(uv * 1e4), col], 1).astype(np.int64)
    _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(first)            # keep the drawing order, which is kinder to the vertex cache
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    first, inv = first[order], rank[inv]
    subs = {}
    for c, t in zip(ch, tri):
        t = inv[t]
        q = pos[first][t]
        ok = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-10
        subs.setdefault(c["mat"], []).append(t[ok])
    subs = {m: np.concatenate(t) for m, t in subs.items() if sum(map(len, t))}
    # Collapsed faces leave vertices behind that nothing uses.
    used = np.zeros(len(first), bool)
    for t in subs.values():
        used[t] = True
    first, remap = first[used], np.cumsum(used) - 1
    subs = {m: remap[t] for m, t in subs.items()}
    return dict(position=pos[first], normal=nrm[first], uv=uv[first], color=col[first], subs=subs)


def write_mesh(path, name, lods, distances, boxes=None, sockets=None):
    """lods: list of dicts from compile_lod."""
    arrays = {k: [] for k in ("position", "normal", "uv", "color")}
    index, meta_lods, nv, ni = [], [], 0, 0
    for L, dist in zip(lods, distances):
        subs = []
        for m, t in L["subs"].items():
            t = t.reshape(-1).astype(np.uint32) + nv
            subs.append(dict(material=m, indexOffset=ni, indexCount=len(t)))
            index.append(t)
            ni += len(t)
        meta_lods.append(dict(maxDistance=float(dist), submeshes=subs))
        for k in arrays:
            arrays[k].append(L[k])
        nv += len(L["position"])
    out = dict(position=np.concatenate(arrays["position"]).astype(np.float32),
               normal=np.concatenate(arrays["normal"]).astype(np.float32),
               uv=np.concatenate(arrays["uv"]).astype(np.float32),
               color=np.concatenate(arrays["color"]).astype(np.uint8),
               index=np.concatenate(index).astype(np.uint32))
    lo, hi = out["position"].min(0), out["position"].max(0)
    meta = dict(name=name, bounds=dict(min=[round(float(x), 4) for x in lo], max=[round(float(x), 4) for x in hi]), lods=meta_lods)
    if boxes:
        meta["collision"] = boxes
    if sockets:
        meta["sockets"] = sockets
    hfa.write(path, "mesh", meta, out)
    return meta, out


# ---------------------------------------------------------------- registry

PROPS = {}
NOTES = {}


def prop(name, lods=(10, 60), ao=0.45, ground=True, wall=None, ceiling=None, dirt=0.35, rays=48, ao_power=1.0, ao_min=0.22, note=None):
    """Registers a prop. lods are the maxDistance values, the last one being the cull distance."""
    def deco(fn):
        PROPS[name] = dict(fn=fn, lods=lods, ao=ao, ground=ground, wall=wall, ceiling=ceiling, dirt=dirt, rays=rays,
                           ao_power=ao_power, ao_min=ao_min, swap=None, src=os.path.basename(fn.__code__.co_filename))
        if note:
            NOTES[name] = note
        return fn
    return deco


def variant(name, base, swap):
    """The same prop with materials exchanged."""
    PROPS[name] = dict(PROPS[base], swap=swap, base=base)


def raw_prop(name, lods, fn, note=None):
    """A prop that builds its own arrays: fn(lod) returns what compile_lod returns, plus boxes at LOD 0."""
    PROPS[name] = dict(fn=None, raw=fn, lods=lods, swap=None, src=os.path.basename(fn.__code__.co_filename))
    if note:
        NOTES[name] = note


def build(name, out_dir):
    spec = PROPS[name]
    lods, first = [], None
    for i in range(len(spec["lods"])):
        if spec.get("raw"):
            d = spec["raw"](i)
            if not i:
                first = Prop(name)
                first.boxes, first.sockets = d.get("boxes", []), d.get("sockets", {})
            lods.append(d)
            continue
        p = Prop(spec.get("base") or name, i)
        spec["fn"](p)
        if spec["swap"]:
            for c in p.chunks:
                c["mat"] = spec["swap"].get(c["mat"], c["mat"])
        first = first or p
        if not p.chunks:
            raise RuntimeError(f"{name}: LOD {i} is empty")
        lods.append(compile_lod(p, spec))
    meta, arr = write_mesh(os.path.join(out_dir, name + ".hfa"), name, lods, spec["lods"], first.boxes, first.sockets)
    tris = [sum(len(t) for t in L["subs"].values()) for L in lods]
    b = meta["bounds"]
    size = [round(b["max"][k] - b["min"][k], 2) for k in range(3)]
    return dict(name=name, tris=tris, verts=len(arr["position"]), size=size, materials=list(lods[0]["subs"]), boxes=len(first.boxes),
                distances=list(spec["lods"]), bytes=os.path.getsize(os.path.join(out_dir, name + ".hfa")))
