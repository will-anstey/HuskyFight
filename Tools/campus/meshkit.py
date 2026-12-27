"""Mesh building for the campus shells: numpy batches instead of per-triangle loops.

Wall frame coordinates: x along the wall from left to right as seen from outside, y world height, d depth into the
building (negative in front of the wall). A face row is (frame, type, x0, x1, y0, y1, d0, d1, ...); the six types are the
six sides of a box that is aligned with the frame.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon

import steps

FRONT, BACK, RIGHT, LEFT, UP, DOWN = range(6)       # outward, inward, +x, -x, +y, -y

TAGS = {n: i for i, n in enumerate("concrete brick metal wood glass grass dirt carpet tile snow fabric foliage water asphalt plastic flesh ice".split())}


class Mesh:
    """Triangles per material: positions, normals, metric uv, colour (occlusion, dirt, wind, variation)."""

    def __init__(self):
        self.parts = {}

    def add(self, mat, pos, nrm, uv, idx, col=None):
        if len(idx) == 0:
            return
        n = len(pos)
        if col is None:
            col = np.tile(np.array([255, 0, 0, 128], np.uint8), (n, 1))
        self.parts.setdefault(mat, []).append((np.asarray(pos, np.float32), np.asarray(nrm, np.float32), np.asarray(uv, np.float32),
                                               np.asarray(col, np.uint8), np.asarray(idx, np.uint32).reshape(-1)))

    def merge(self, other):
        for m, ps in other.parts.items():
            self.parts.setdefault(m, []).extend(ps)

    def triangles(self):
        return sum(len(p[4]) // 3 for ps in self.parts.values() for p in ps)

    def arrays(self):
        """{material: dict(position, normal, uv, color, index)}"""
        out = {}
        for m, ps in self.parts.items():
            off = np.cumsum([0] + [len(p[0]) for p in ps[:-1]])
            out[m] = dict(position=np.concatenate([p[0] for p in ps]), normal=np.concatenate([p[1] for p in ps]),
                          uv=np.concatenate([p[2] for p in ps]), color=np.concatenate([p[3] for p in ps]),
                          index=np.concatenate([p[4] + o for p, o in zip(ps, off)]).astype(np.uint32))
        return out

    # ------------------------------------------------ simple shapes in world space

    def quads(self, mat, p, uv=None, col=None, nrm=None):
        """p: [Q,4,3] corners counter-clockwise from the front."""
        p = np.asarray(p, np.float64).reshape(-1, 4, 3)
        if not len(p):
            return
        if nrm is None:
            n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
            ln = np.linalg.norm(n, axis=1)
            ok = ln > 1e-9
            p, n = p[ok], n[ok] / ln[ok, None]
            if uv is not None:
                uv = np.asarray(uv).reshape(-1, 4, 2)[ok]
            if col is not None and np.ndim(col) == 3:
                col = np.asarray(col)[ok]
            nrm = np.repeat(n[:, None], 4, 1)
        if uv is None:
            uv = planar_uv(p.reshape(-1, 3), nrm.reshape(-1, 3))
        q = len(p)
        idx = (np.arange(q)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])).reshape(-1)
        if col is not None:
            col = np.broadcast_to(np.asarray(col, np.uint8), (q, 4, 4)).reshape(-1, 4)
        self.add(mat, p.reshape(-1, 3), nrm.reshape(-1, 3), np.asarray(uv).reshape(-1, 2), idx, col)

    def tris(self, mat, p, up=None, col=None):
        """p: [T,3,3]."""
        p = np.array(p, np.float64).reshape(-1, 3, 3)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-9
        p, n = p[ok], n[ok] / ln[ok, None]
        if up is not None:
            flip = (n @ np.asarray(up, float)) < 0
            p[flip] = p[flip][:, ::-1]
            n[flip] *= -1
        nr = np.repeat(n[:, None], 3, 1).reshape(-1, 3)
        v = p.reshape(-1, 3)
        self.add(mat, v, nr, planar_uv(v, nr), np.arange(len(v)), None if col is None else np.broadcast_to(np.asarray(col, np.uint8), (len(v), 4)))

    def flat(self, mat, poly, y, up=True, holes=()):
        """Horizontal polygon with shared vertices."""
        for h in holes:
            poly = poly.difference(h)
        v, t = triangulate(poly)
        if not len(t):
            return
        pos = np.column_stack([v[:, 0], np.full(len(v), y), v[:, 1]])
        if up:
            t = t[:, ::-1]          # counter-clockwise in (x, z) faces down
        nrm = np.tile([0, 1.0 if up else -1.0, 0], (len(v), 1))
        self.add(mat, pos, nrm, np.column_stack([v[:, 0], v[:, 1]]), t.reshape(-1))

    def beam(self, mat, a, b, w, h=None, up=(0, 1, 0), caps=True):
        """Box with a rectangular section from a to b."""
        h = w if h is None else h
        a, b = np.asarray(a, float), np.asarray(b, float)
        f = b - a
        ln = np.linalg.norm(f)
        if ln < 1e-6:
            return
        f /= ln
        up = np.asarray(up, float)
        s = np.cross(f, up)
        if np.linalg.norm(s) < 1e-3:
            s = np.cross(f, [1.0, 0, 0])
        s /= np.linalg.norm(s)
        u = np.cross(s, f)
        c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        A = [a + s * w / 2 * i + u * h / 2 * j for i, j in c]
        B = [b + s * w / 2 * i + u * h / 2 * j for i, j in c]
        q = [[A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k]] for k in range(4)]
        if caps:
            q += [[A[3], A[2], A[1], A[0]], [B[0], B[1], B[2], B[3]]]
        q = np.array(q)
        m = (a + b) / 2             # make every face point away from the axis
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        bad = np.einsum("ij,ij->i", n, q.mean(1) - m) < 0
        q[bad] = q[bad][:, ::-1]
        self.quads(mat, q)

    def box(self, mat, centre, half, yaw=0.0, faces="tnsew", top=None):
        """Upright box. faces: t top, b bottom, n s e w sides in the box's own axes."""
        cx, cy, cz = centre
        hx, hy, hz = half
        r = np.array([math.cos(yaw), 0, math.sin(yaw)])
        f = np.array([math.sin(yaw), 0, -math.cos(yaw)])
        c = np.array([cx, cy, cz])

        def p(i, j, k):
            return c + r * hx * i + np.array([0, hy * j, 0]) + f * hz * k
        table = {"n": [(1, -1, 1), (-1, -1, 1), (-1, 1, 1), (1, 1, 1)], "s": [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)],
                 "e": [(1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1)], "w": [(-1, -1, 1), (-1, -1, -1), (-1, 1, -1), (-1, 1, 1)],
                 "t": [(-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)], "b": [(-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)]}
        sides = [table[k] for k in faces if k != "t" or top is None]
        if sides:
            self.quads(mat, [[p(*v) for v in q] for q in sides])
        if top is not None and "t" in faces:
            self.quads(top, [[p(*v) for v in table["t"]]])

    def cylinder(self, mat, centre, radius, y0, y1, n=12, top=True, r1=None, smooth=True, bottom=False, cap_mat=None):
        a = np.arange(n + 1) * 2 * math.pi / n
        r1 = radius if r1 is None else r1
        c, s = np.cos(a), np.sin(a)
        lo = np.column_stack([centre[0] + radius * c, np.full(n + 1, y0), centre[1] + radius * s])
        hi = np.column_stack([centre[0] + r1 * c, np.full(n + 1, y1), centre[1] + r1 * s])
        nr = np.column_stack([c, np.full(n + 1, (radius - r1) / max(1e-6, y1 - y0)), s])
        nr /= np.linalg.norm(nr, axis=1)[:, None]
        q = np.stack([lo[1:], lo[:-1], hi[:-1], hi[1:]], 1)
        nn = np.stack([nr[1:], nr[:-1], nr[:-1], nr[1:]], 1) if smooth else None
        per = a * radius
        uv = np.stack([np.column_stack([per[1:], np.full(n, -y0)]), np.column_stack([per[:-1], np.full(n, -y0)]),
                       np.column_stack([per[:-1], np.full(n, -y1)]), np.column_stack([per[1:], np.full(n, -y1)])], 1)
        self.quads(mat, q, uv, nrm=nn)
        if top:
            self.flat(cap_mat or mat, Polygon(hi[:-1][:, [0, 2]]), y1)
        if bottom:
            self.flat(cap_mat or mat, Polygon(lo[:-1][:, [0, 2]]), y0, up=False)


def planar_uv(p, n):
    """Metric UVs by the dominant axis of the normal: walls use horizontal distance and -y."""
    a = np.abs(n)
    flat = a[:, 1] > 0.6
    t = np.column_stack([n[:, 2], -n[:, 0]])          # horizontal tangent of the wall
    ln = np.maximum(np.linalg.norm(t, axis=1), 1e-9)
    t = t / ln[:, None]
    u = np.where(flat, p[:, 0], p[:, 0] * t[:, 0] + p[:, 2] * t[:, 1])
    v = np.where(flat, p[:, 2], -p[:, 1])
    return np.column_stack([u, v])


def triangulate(poly):
    """(vertices [V,2], triangles [T,3]) of a polygon with holes; counter-clockwise in its own plane."""
    vs, ts, n = [], [], 0
    polys = [poly] if poly.geom_type == "Polygon" else [p for p in getattr(poly, "geoms", []) if p.geom_type == "Polygon"]
    for p in polys:
        if p.is_empty or p.area < 1e-6:
            continue
        g = shapely.constrained_delaunay_triangles(p)
        c = shapely.get_coordinates(g).reshape(-1, 4, 2)[:, :3]
        key = np.round(c.reshape(-1, 2), 5)
        u, inv = np.unique(key, axis=0, return_inverse=True)
        t = inv.reshape(-1, 3)
        a = u[t]
        cr = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
        t = np.where(cr[:, None] < 0, t[:, ::-1], t)
        t = t[np.abs(cr) > 1e-7]
        vs.append(u)
        ts.append(t + n)
        n += len(u)
    if not vs:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    return np.concatenate(vs), np.concatenate(ts)


class Frames:
    """Wall coordinate systems: building edges first, more can be appended."""

    def __init__(self):
        self.o, self.d, self.len, self.na, self.nb, self.u0 = [], [], [], [], [], []

    def add(self, a, b, u0=0.0, na=None, nb=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ln = float(np.hypot(*(b - a)))
        d = (b - a) / ln
        n = np.array([-d[1], d[0]])
        self.o.append(a)
        self.d.append(d)
        self.len.append(ln)
        self.na.append(n if na is None else na)
        self.nb.append(n if nb is None else nb)
        self.u0.append(u0)
        return len(self.o) - 1

    def point(self, f, x, d=0.0):
        """World XZ of a wall frame position."""
        o, e = self.o[f], self.d[f]
        return np.array([o[0] + e[0] * x + e[1] * d, o[1] + e[1] * x - e[0] * d])

    def normal(self, f):
        e = self.d[f]
        return np.array([-e[1], e[0]])

    def yaw_in(self, f):
        """Yaw of somebody who walks straight into the wall."""
        n = -self.normal(f)
        return math.atan2(n[0], -n[1])

    def arrays(self):
        return (np.array(self.o), np.array(self.d), np.array(self.len), np.array(self.na), np.array(self.nb), np.array(self.u0))


class Faces:
    """Collects frame-aligned rectangles and turns them into meshes in one go."""

    def __init__(self, frames, ground=0.0):
        self.fr = frames
        self.ground = ground
        self.rows = {}                 # (mesh key, material) -> list of [N, 12] arrays

    def add(self, key, mat, frame, kind, x0, x1, y0, y1, d0, d1=None, occ=255, dirt=0, b0=None, b1=None):
        """Arguments broadcast against each other. b0, b1: x range at depth d1 of an UP or DOWN face when it differs."""
        d1 = d0 if d1 is None else d1
        b0, b1 = x0 if b0 is None else b0, x1 if b1 is None else b1
        a = np.broadcast_arrays(*[np.asarray(v, float) for v in (frame, kind, x0, x1, y0, y1, d0, d1, occ, dirt, b0, b1)])
        r = np.stack([v.reshape(-1) for v in a], 1)
        if len(r):
            self.rows.setdefault((key, mat), []).append(r)

    def course(self, key, mat, frame, x0, x1, b0, b1, y0, y1, d0, d1, sides="fud", occ=255, dirt=0):
        """Horizontal member with mitred ends: x0..x1 is its extent at the front (d0), b0..b1 at the back (d1)."""
        if "f" in sides:
            self.add(key, mat, frame, FRONT, x0, x1, y0, y1, d0, None, occ, dirt)
        if "b" in sides:
            self.add(key, mat, frame, BACK, b0, b1, y0, y1, d1, None, occ, dirt)
        if "u" in sides:
            self.add(key, mat, frame, UP, x0, x1, y1, y1, d0, d1, occ, dirt, b0, b1)
        if "d" in sides:
            self.add(key, mat, frame, DOWN, x0, x1, y0, y0, d0, d1, occ, dirt, b0, b1)
        if "r" in sides:
            self.add(key, mat, frame, RIGHT, x1, x1, y0, y1, d0, d1, occ, dirt)
        if "l" in sides:
            self.add(key, mat, frame, LEFT, x0, x0, y0, y1, d0, d1, occ, dirt)

    def box(self, key, mat, frame, x0, x1, y0, y1, d0, d1, sides="fblrud", occ=255, dirt=0):
        for s, k in zip("fbrlud", (FRONT, BACK, RIGHT, LEFT, UP, DOWN)):
            if s not in sides:
                continue
            if k == FRONT:
                self.add(key, mat, frame, k, x0, x1, y0, y1, d0, None, occ, dirt)
            elif k == BACK:
                self.add(key, mat, frame, k, x0, x1, y0, y1, d1, None, occ, dirt)
            elif k == RIGHT:
                self.add(key, mat, frame, k, x1, x1, y0, y1, d0, d1, occ, dirt)
            elif k == LEFT:
                self.add(key, mat, frame, k, x0, x0, y0, y1, d0, d1, occ, dirt)
            elif k == UP:
                self.add(key, mat, frame, k, x0, x1, y1, y1, d0, d1, occ, dirt)
            else:
                self.add(key, mat, frame, k, x0, x1, y0, y0, d0, d1, occ, dirt)

    def flush(self, meshes):
        if not self.rows:
            return
        O, D, L, NA, NB, U0 = self.fr.arrays()
        for (key, mat), rows in self.rows.items():
            r = np.concatenate(rows)
            f, k = r[:, 0].astype(int), r[:, 1].astype(int)
            x0, x1, y0, y1, d0, d1, occ, dirt, b0, b1 = r[:, 2:].T
            n = len(r)
            X, Y, Z, U, V = (np.empty((n, 4)) for _ in range(5))
            for t, (cx, cy, cd) in enumerate((
                    ((x0, x1, x1, x0), (y0, y0, y1, y1), (d0, d0, d0, d0)),        # FRONT
                    ((x1, x0, x0, x1), (y0, y0, y1, y1), (d0, d0, d0, d0)),        # BACK
                    ((x0, x0, x0, x0), (y0, y0, y1, y1), (d0, d1, d1, d0)),        # RIGHT
                    ((x0, x0, x0, x0), (y0, y0, y1, y1), (d1, d0, d0, d1)),        # LEFT
                    ((x0, x1, b1, b0), (y0, y0, y0, y0), (d0, d0, d1, d1)),        # UP
                    ((b0, b1, x1, x0), (y0, y0, y0, y0), (d1, d1, d0, d0)))):      # DOWN
                m = k == t
                if not m.any():
                    continue
                X[m] = np.stack(cx, 1)[m]
                Y[m] = np.stack(cy, 1)[m]
                Z[m] = np.stack(cd, 1)[m]
                if t in (FRONT, BACK):
                    U[m] = (1 if t == FRONT else -1) * (X[m] + U0[f[m]][:, None])
                    V[m] = -Y[m]
                elif t in (RIGHT, LEFT):
                    U[m] = Z[m] * (1 if t == RIGHT else -1)
                    V[m] = -Y[m]
                else:
                    U[m] = X[m] + U0[f[m]][:, None]
                    V[m] = Z[m]
            o, d = O[f], D[f]
            px = o[:, :1] + d[:, :1] * X + d[:, 1:] * Z
            pz = o[:, 1:] + d[:, 1:] * X - d[:, :1] * Z
            pos = np.stack([px, Y, pz], 2)
            nr = np.zeros((n, 4, 3))
            s = np.where(k == FRONT, 1.0, np.where(k == BACK, -1.0, 0.0))[:, None, None]
            t = np.clip(X / np.maximum(L[f], 1e-6)[:, None], 0, 1)[..., None]
            w = NA[f][:, None] * (1 - t) + NB[f][:, None] * t
            w /= np.linalg.norm(w, axis=2, keepdims=True)
            nr[..., 0] = (w * s)[..., 0]
            nr[..., 2] = (w * s)[..., 1]
            e = np.where(k == RIGHT, 1.0, np.where(k == LEFT, -1.0, 0.0))[:, None]
            nr[..., 0] += d[:, :1] * e
            nr[..., 2] += d[:, 1:] * e
            nr[..., 1] = np.where(k == UP, 1.0, np.where(k == DOWN, -1.0, 0.0))[:, None]
            col = np.zeros((n, 4, 4), np.uint8)
            col[..., 0] = np.clip(occ, 0, 255)[:, None]
            col[..., 1] = np.clip(dirt[:, None] + grime(Y - self.ground), 0, 255)
            col[..., 3] = 128
            idx = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])).reshape(-1)
            meshes[key].add(mat, pos.reshape(-1, 3), nr.reshape(-1, 3), np.stack([U, V], 2).reshape(-1, 2), idx, col.reshape(-1, 4))
        self.rows = {}


def grime(h):
    """Dirt near the pavement as a function of height above it."""
    return 90 * np.exp(-np.maximum(h, 0) / 0.8)


def wall_grid(mesh, frames, f, xs, ys, mats, ground=0.0, d=0.0, occ=None):
    """Wall face at depth d with shared vertices. mats[row][col] is a material name or None for a hole."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)
    X, Y = X.ravel(), Y.ravel()
    o, e = frames.o[f], frames.d[f]
    pos = np.column_stack([o[0] + e[0] * X + e[1] * d, Y, o[1] + e[1] * X - e[0] * d])
    t = np.clip(X / frames.len[f], 0, 1)[:, None]
    w = frames.na[f] * (1 - t) + frames.nb[f] * t
    w = w / np.linalg.norm(w, axis=1)[:, None]
    nr = np.column_stack([w[:, 0], np.zeros(len(X)), w[:, 1]])
    uv = np.column_stack([X + frames.u0[f], -Y])
    col = np.zeros((len(X), 4), np.uint8)
    col[:, 0] = 255 if occ is None else occ
    col[:, 1] = np.clip(grime(Y - ground), 0, 255)
    col[:, 3] = 128
    m = np.array(mats, dtype=object)
    r, c = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = r * nx + c
    quad = np.stack([a, a + 1, a + nx + 1, a, a + nx + 1, a + nx], -1)
    for name in {v for v in m.ravel() if v is not None}:
        idx = quad[m == name].reshape(-1)
        used, inv = np.unique(idx, return_inverse=True)
        mesh.add(name, pos[used], nr[used], uv[used], inv, col[used])


def mitres(ring, closed=True):
    """Offset direction per vertex for unit distance, plus unit edge normals (outward)."""
    p = np.asarray(ring, float)
    q = np.roll(p, -1, 0) if closed else np.vstack([p[1:], p[-1:]])
    e = q - p
    ln = np.maximum(np.hypot(*e.T), 1e-9)
    n = np.column_stack([-e[:, 1] / ln, e[:, 0] / ln])
    if not closed:
        n = n[:-1]
        prev = np.vstack([n[:1], n])
        nxt = np.vstack([n, n[-1:]])
    else:
        prev, nxt = np.roll(n, 1, 0), n
    dot = np.einsum("ij,ij->i", prev, nxt)
    m = (prev + nxt) / np.maximum(1 + dot, 0.28)[:, None]
    return m, n


def sweep(mesh, ring, profile, closed=True, u0=0.0, caps=True, ground=0.0, smooth=None):
    """Extrudes a profile along a wall line with mitred corners.

    ring: [K,2] outline points, building on the left. profile: list of (offset outwards, y, material of the segment that
    starts here). Going up on the outside, inwards over the top and down on the inside gives outward faces."""
    p = np.asarray(ring, float)
    m, n = mitres(p, closed)
    k = len(p)
    ed = np.arange(k if closed else k - 1)
    j = (ed + 1) % k
    ln = np.hypot(*(p[j] - p[ed]).T)
    cu = u0 + np.concatenate([[0], np.cumsum(ln)[:-1]])
    run = 0.0
    for s in range(len(profile) - 1):
        (o0, y0, mat), (o1, y1) = profile[s], profile[s + 1][:2]
        dl = math.hypot(o1 - o0, y1 - y0)
        if dl < 1e-6 or mat is None:
            run += dl
            continue
        a0, b0 = p[ed] + m[ed] * o0, p[j] + m[j] * o0
        a1, b1 = p[ed] + m[ed] * o1, p[j] + m[j] * o1
        q = np.empty((len(ed), 4, 3))
        for c, (xz, y) in enumerate(((a0, y0), (b0, y0), (b1, y1), (a1, y1))):
            q[:, c, 0], q[:, c, 1], q[:, c, 2] = xz[:, 0], y, xz[:, 1]
        steep = abs(y1 - y0) > abs(o1 - o0)
        v0, v1 = (-y0, -y1) if steep else (run, run + dl)
        uv = np.empty((len(ed), 4, 2))
        uv[:, 0], uv[:, 1] = np.column_stack([cu, np.full(len(ed), v0)]), np.column_stack([cu + ln, np.full(len(ed), v0)])
        uv[:, 2], uv[:, 3] = np.column_stack([cu + ln, np.full(len(ed), v1)]), np.column_stack([cu, np.full(len(ed), v1)])
        a, b = (y1 - y0) / dl, -(o1 - o0) / dl
        nr = np.zeros((len(ed), 4, 3))
        if smooth is not None:
            nv = m / np.linalg.norm(m, axis=1)[:, None]
            na = np.where(np.asarray(smooth)[ed][:, None], nv[ed], n[ed])
            nb = np.where(np.asarray(smooth)[ed][:, None], nv[j], n[ed])
        else:
            na = nb = n[ed]
        for c, w in enumerate((na, nb, nb, na)):
            nr[:, c, 0], nr[:, c, 1], nr[:, c, 2] = w[:, 0] * a, b, w[:, 1] * a
        col = np.zeros((len(ed), 4, 4), np.uint8)
        col[..., 0], col[..., 3] = 255, 128
        col[..., 1] = grime(np.array([y0, y0, y1, y1]) - ground)
        ok = ln > 0.01
        mesh.quads(mat, q[ok], uv[ok], col[ok], nr[ok])
        run += dl
    if not closed and caps and len(profile) > 2:
        for i, nn, s in ((0, n[0], -1), (k - 1, n[-1], 1)):
            poly = Polygon([(q[0], q[1]) for q in profile])
            if not poly.is_valid or poly.area < 1e-5:
                continue
            v, t = triangulate(poly)
            w = p[i] + v[:, :1] * nn
            pos = np.column_stack([w[:, 0], v[:, 1], w[:, 1]])
            d = np.array([nn[1], 0, -nn[0]]) * s
            mesh.tris(next(q[2] for q in profile if q[2]), pos[t], up=d)


class Collision:
    """Boxes and triangles with surface tags."""

    def __init__(self):
        self.boxes, self.btag, self.tri, self.ttag, self.flights = [], [], [], [], []

    def box(self, centre, half, yaw=0.0, tag="concrete"):
        """yaw is clockwise from above, like everywhere in the game."""
        if min(half) <= 0.002:
            return
        s, c = math.sin(-yaw / 2), math.cos(-yaw / 2)
        self.boxes.append((*[float(v) for v in centre], *[float(v) for v in half], 0.0, s, 0.0, c))
        self.btag.append(TAGS[tag])

    def frame_box(self, frames, f, x0, x1, y0, y1, d0, d1, tag="concrete"):
        """Box aligned with a wall frame."""
        if x1 - x0 < 0.01 or y1 - y0 < 0.01 or d1 - d0 < 0.005:
            return
        c = frames.point(f, (x0 + x1) / 2, (d0 + d1) / 2)
        e = frames.d[f]
        self.box((c[0], (y0 + y1) / 2, c[1]), ((x1 - x0) / 2, (y1 - y0) / 2, (d1 - d0) / 2), math.atan2(e[1], e[0]), tag)

    def tris(self, p, tag="concrete"):
        p = np.asarray(p, np.float32).reshape(-1, 9)
        if len(p):
            self.tri.append(p)
            self.ttag.append(np.full(len(p), TAGS[tag], np.uint8))

    def quad(self, a, b, c, d, tag="concrete"):
        self.tris([[*a, *b, *c], [*a, *c, *d]], tag)

    def flat(self, poly, y, tag="concrete"):
        v, t = triangulate(poly)
        if len(t):
            q = np.column_stack([v[:, 0], np.full(len(v), y), v[:, 1]])[t]
            self.tris(q, tag)

    def steps(self, foot, d, half, h, td, n, tag="concrete", extra=0.0, sunk=0.0):
        """Walking surface of a flight of steps, see steps.py."""
        for q in steps.surface(foot, d, half, h, td, n, extra, sunk):
            self.quad(*q, tag=tag)
        self.flights.append(steps.record(foot, d, half, h, td, n))

    def arrays(self):
        return dict(flight=steps.array(self.flights), col_box=np.array(self.boxes, np.float32).reshape(-1, 10), col_box_tag=np.array(self.btag, np.uint8),
                    col_tri=np.concatenate(self.tri).astype(np.float32) if self.tri else np.zeros((0, 9), np.float32),
                    col_tri_tag=np.concatenate(self.ttag) if self.ttag else np.zeros(0, np.uint8))
