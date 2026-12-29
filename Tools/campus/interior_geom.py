"""Mesh and collision accumulators for interiors.

Everything is built in the building's own frame: x and z are the local plan axes (the building's walls run along them),
y is world height. `Frame` turns the result into world coordinates at the end. Metric UVs, counter-clockwise front faces.
"""
import math
from collections import defaultdict

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon

import steps

TAG = {n: i for i, n in enumerate(
    "concrete brick metal wood glass grass dirt carpet tile snow fabric foliage water asphalt plastic flesh ice".split())}

MATERIAL_TAG = {
    "carpet_grey": "carpet", "carpet_red": "carpet", "carpet_blue": "carpet", "wood_floor_maple": "wood", "wood_floor_oak": "wood",
    "vct_beige": "tile", "vct_grey": "tile", "terrazzo_light": "tile", "terrazzo_dark": "tile", "tile_white": "tile", "tile_subway": "tile",
    "marble_light": "tile", "rubber_floor": "plastic", "concrete_polished": "concrete", "wood_panel_oak": "wood", "wood_panel_walnut": "wood",
    "brick_red": "brick", "brick_tan": "brick", "glass_clear": "glass", "glass_frosted": "glass", "metal_brushed": "metal", "wood_oak": "wood",
    "wood_ply": "wood", "wood_dark": "wood", "metal_grey": "metal", "metal_black": "metal", "metal_white": "metal", "metal_red": "metal",
    "metal_galvanized": "metal", "plastic_white": "plastic", "acoustic_tile": "plastic", "ceiling_exposed": "concrete"}


OWN_TAG = {"carpet": "carpet", "fabric": "fabric", "felt": "fabric", "tile": "tile", "terrazzo": "tile", "stone": "tile", "marble": "tile", "slate": "tile", "granite": "tile",
           "wood": "wood", "metal": "metal", "floor": "plastic", "chequer": "tile"}


def tag_of(material):
    if material and material.startswith("int_"):
        return TAG[OWN_TAG.get(material.split("_")[1], "concrete")]
    return TAG[MATERIAL_TAG.get(material, "fabric" if material and material.startswith("fabric") else "concrete")]


class Frame:
    """Local plan axes (x, z) rotated by `theta` radians about the origin (ox, oz). Rotation is counter-clockwise in the x-z plane,
    which is the same turn as a yaw of `theta`, so world yaw = local yaw + theta."""

    def __init__(self, ox, oz, theta):
        self.o, self.theta = np.array([ox, oz], float), theta
        c, s = math.cos(theta), math.sin(theta)
        self.m = np.array([[c, -s], [s, c]])

    # Element by element rather than with `@`: the first and the last point of a ring must stay equal to the last bit.
    def world(self, p):
        p, m = np.asarray(p, float), self.m
        x, z = p[..., 0], p[..., 1]
        return np.stack([x * m[0, 0] + z * m[0, 1] + self.o[0], x * m[1, 0] + z * m[1, 1] + self.o[1]], -1)

    def local(self, p):
        p, m = np.asarray(p, float), self.m
        x, z = p[..., 0] - self.o[0], p[..., 1] - self.o[1]
        return np.stack([x * m[0, 0] + z * m[1, 0], x * m[0, 1] + z * m[1, 1]], -1)

    def local_geom(self, g):
        return shapely.transform(g, self.local)

    def world_geom(self, g):
        return shapely.transform(g, self.world)

    def world3(self, p):
        p = np.asarray(p, float)
        w = self.world(p[:, [0, 2]])
        return np.stack([w[:, 0], p[:, 1], w[:, 1]], 1)

    def dirs3(self, n):
        n = np.asarray(n, float)
        w = n[:, [0, 2]] @ self.m.T
        return np.stack([w[:, 0], n[:, 1], w[:, 1]], 1)


def fwd(yaw):
    """Forward vector (x, z) for a yaw; yaw 0 looks to -z."""
    return np.array([math.sin(yaw), -math.cos(yaw)])


def right(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def yaw_of(d):
    return math.atan2(d[0], -d[1])


def polygons(g):
    """Every polygon inside a geometry."""
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) for p in polygons(p)]


def clean(g, eps=1e-3, min_area=0.02):
    """Snaps to a millimetre grid, drops slivers, returns a list of polygons with counter-clockwise shells (as shapely sees x-z)."""
    g = shapely.set_precision(g, eps)
    if not g.is_valid:
        g = shapely.make_valid(g)
    return [shapely.orient_polygons(p) for p in polygons(g) if p.area > min_area]


def shrink(g, d, **kw):
    """Buffer by -d. For some shapes at 45 degrees and small distances GEOS returns nothing at all; turned a little, it works."""
    r = shapely.buffer(g, -d, **kw)
    if r.is_empty and g.area > 1.01 * d * g.length:          # area / length is never more than half the narrow side, so something must remain
        r = affinity.rotate(shapely.buffer(affinity.rotate(g, 7.3, origin=(0, 0)), -d, **kw), -7.3, origin=(0, 0))
    return r


def triangulate(g):
    """Corner array [T, 3, 2] of a constrained triangulation, counter-clockwise in x-z."""
    out = []
    for p in polygons(g):
        t = shapely.constrained_delaunay_triangles(p)
        c = shapely.get_coordinates(t)
        if len(c):
            out.append(c.reshape(-1, 4, 2)[:, :3])
    if not out:
        return np.zeros((0, 3, 2))
    t = np.concatenate(out)
    a = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
    keep = abs(a) > 1e-7
    t, a = t[keep], a[keep]
    t[a < 0] = t[a < 0][:, ::-1]
    return t


class Mesh:
    """Geometry of one section, grouped by material."""

    def __init__(self):
        self.q = defaultdict(list)   # material -> rows of 4 corners (12), normal (3), uv (8), variation (1)
        self.t = defaultdict(list)   # material -> (pos [N,3], nrm [N,3], uv [N,2], idx [M,3])
        self.var = 128

    # -- primitives ------------------------------------------------------------------------------------------------
    def quad(self, mat, a, b, c, d, n, uv):
        """Corners counter-clockwise seen from the front."""
        self.q[mat].append((*a, *b, *c, *d, *n, *uv[0], *uv[1], *uv[2], *uv[3], self.var))

    def facing(self, mat, a, b, c, d, n, uv):
        """Quad whose corners go round in either direction: turned so that its front looks along n."""
        g = np.cross(np.subtract(b, a), np.subtract(c, a))
        if g @ np.asarray(n, float) < 0:
            a, b, c, d, uv = d, c, b, a, uv[::-1]
        self.quad(mat, a, b, c, d, n, uv)

    def vrect(self, mat, p, q, y0, y1, vref=None, along=None):
        """Upright rectangle seen with p at the left and q at the right. `along`: direction in which the texture is measured, for a wall in
        several pieces that are not quite in line."""
        dx, dz = q[0] - p[0], q[1] - p[1]
        L = math.hypot(dx, dz)
        if L < 1e-4 or y1 - y0 < 1e-4:
            return
        rx, rz = dx / L, dz / L
        u0 = p[0] * rx + p[1] * rz
        u1 = u0 + L
        if along is not None:
            u0, u1 = p[0] * along[0] + p[1] * along[1], q[0] * along[0] + q[1] * along[1]
        v = y0 if vref is None else vref
        self.quad(mat, (p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1]), (-rz, 0, rx),
                  ((u0, v - y0), (u1, v - y0), (u1, v - y1), (u0, v - y1)))

    def tris(self, mat, pos, nrm, uv, idx):
        self.t[mat].append((np.asarray(pos, float), np.asarray(nrm, float), np.asarray(uv, float), np.asarray(idx, np.int64)))

    def flat(self, mat, g, y, up=True, turn=None):
        """Horizontal polygon. turn: by so much its texture is turned, for a room that does not lie along the axes of its building."""
        t = triangulate(g)
        if not len(t):
            return
        p = t.reshape(-1, 2)
        u, inv = np.unique(np.round(p, 4), axis=0, return_inverse=True)
        idx = inv.reshape(-1, 3)
        if up:
            idx = idx[:, ::-1]
        n = np.tile([0, 1.0 if up else -1.0, 0], (len(u), 1))
        uv = u if not turn else u @ np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        self.tris(mat, np.stack([u[:, 0], np.full(len(u), y), u[:, 1]], 1), n, uv, idx)

    def face(self, mat, p, q, y0, y1, holes=(), vref=None, along=None):
        """Upright wall from p (left) to q (right) with rectangular holes (s0, s1, y0, y1), s in metres from p. No T-junctions."""
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        if L < 4e-4 or y1 - y0 < 1e-3:                           # corners are rounded to a millimetre: an edge as short as that still closes a gap
            return
        vref = y0 if vref is None else vref
        hs = []
        for a, b, c, d in sorted(holes):
            a, b, c, d = max(a, 0), min(b, L), max(c, y0), min(d, y1)
            if b - a > 1e-3 and d - c > 1e-3:
                if hs and a < hs[-1][1] - 1e-3:
                    a = hs[-1][1]
                    if b - a < 1e-3:
                        continue
                hs.append((a, b, c, d))
        if not hs:
            self.vrect(mat, p, q, y0, y1, vref, along)
            return
        rx, rz = (q[0] - p[0]) / L, (q[1] - p[1]) / L
        at = lambda s: (p[0] + rx * s, p[1] + rz * s)
        for a, b, c, d in hs:
            self.vrect(mat, at(a), at(b), y0, c, vref, along)
            self.vrect(mat, at(a), at(b), d, y1, vref, along)
        prev, chain = 0.0, [y0, y1]
        for a, b, c, d in hs + [(L, L, y0, y1)]:
            here = sorted({y0, c, d, y1})
            if a - prev > 1e-3:
                self._strip(mat, at(prev), chain, at(a), here, (rx, rz), vref, along)
            prev, chain = b, here

    def _strip(self, mat, p, ly, q, ry, r, vref, along=None):
        if len(ly) == 2 and len(ry) == 2:
            self.vrect(mat, p, q, ly[0], ly[1], vref, along)
            return
        t = r if along is None else along
        u0, u1 = p[0] * t[0] + p[1] * t[1], q[0] * t[0] + q[1] * t[1]
        pos = [(p[0], y, p[1]) for y in ly] + [(q[0], y, q[1]) for y in ry]
        uv = [(u0, vref - y) for y in ly] + [(u1, vref - y) for y in ry]
        n, i, j, idx = len(ly), 0, 0, []
        while i < len(ly) - 1 or j < len(ry) - 1:
            if j == len(ry) - 1 or (i < len(ly) - 1 and ly[i + 1] <= ry[j + 1]):
                idx.append((i, n + j, i + 1))
                i += 1
            else:
                idx.append((i, n + j, n + j + 1))
                j += 1
        self.tris(mat, pos, np.tile([-r[1], 0, r[0]], (len(pos), 1)), uv, idx)

    def box(self, mat, cx, cz, y0, y1, w, d, yaw=0.0, skip=""):
        """Upright box: w across and d along yaw. `skip` leaves out faces: t top, b bottom, f front (-z), k back, l left, r right."""
        r, f = right(yaw), fwd(yaw)
        hw, hd = w / 2, d / 2
        c = [(cx + r[0] * a * hw + f[0] * b * hd, cz + r[1] * a * hw + f[1] * b * hd) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        # corners: back-left, back-right, front-right, front-left (front = forward)
        for k, i, j in (("k", 0, 1), ("r", 1, 2), ("f", 2, 3), ("l", 3, 0)):
            if k not in skip:
                self.vrect(mat, c[i], c[j], y0, y1)
        uv = ((0, 0), (w, 0), (w, d), (0, d))
        if "t" not in skip:
            self.quad(mat, *[(c[i][0], y1, c[i][1]) for i in (0, 1, 2, 3)], (0, 1, 0), ((0, d), (w, d), (w, 0), (0, 0)))
        if "b" not in skip:
            self.quad(mat, *[(c[i][0], y0, c[i][1]) for i in (3, 2, 1, 0)], (0, -1, 0), uv)

    def beam(self, mat, a, b, w, h, skip=""):
        """Box from a to b (3D points, centre line), w wide (horizontal) and h high (perpendicular). skip: e ends, t top, b bottom."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-4:
            return
        d /= L
        s = np.cross(d, (0, 1, 0))
        n = np.linalg.norm(s)
        s = s / n if n > 1e-6 else np.array([1.0, 0, 0])
        u = np.cross(s, d)
        s, u = s * w / 2, u * h / 2
        A = [a - s - u, a + s - u, a + s + u, a - s + u]
        B = [b - s - u, b + s - u, b + s + u, b - s + u]
        for i, j, nn, wd, k in ((0, 1, -u, w, "b"), (1, 2, s, h, ""), (2, 3, u, w, "t"), (3, 0, -s, h, "")):
            if k and k in skip:
                continue
            nn = nn / np.linalg.norm(nn)
            self.quad(mat, A[j], A[i], B[i], B[j], nn, ((0, wd), (0, 0), (L, 0), (L, wd)))
        if "e" not in skip:
            self.quad(mat, A[0], A[1], A[2], A[3], -d, ((0, 0), (w, 0), (w, h), (0, h)))
            self.quad(mat, B[1], B[0], B[3], B[2], d, ((0, 0), (w, 0), (w, h), (0, h)))

    def tube(self, mat, a, b, r, n=6, caps=False):
        """Round bar from a to b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-4:
            return
        d /= L
        s = np.cross(d, (0, 1, 0) if abs(d[1]) < 0.99 else (1, 0, 0))
        s /= np.linalg.norm(s)
        u = np.cross(s, d)
        t = np.linspace(0, 2 * math.pi, n + 1)
        nr = np.cos(t)[:, None] * s + np.sin(t)[:, None] * u
        pos = np.concatenate([a + nr * r, b + nr * r])
        uv = np.concatenate([np.stack([np.zeros(n + 1), t * r], 1), np.stack([np.full(n + 1, L), t * r], 1)])
        i = np.arange(n)
        idx = np.concatenate([np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)])
        self.tris(mat, pos, np.concatenate([nr, nr]), uv, self._wind(pos, np.concatenate([nr, nr]), idx))
        if caps:
            for c, nn in ((a, -d), (b, d)):
                p = np.concatenate([[c], c + nr[:-1] * r])
                ii = np.stack([np.zeros(n, int), 1 + i, 1 + (i + 1) % n], 1)
                nv = np.tile(nn, (len(p), 1))
                self.tris(mat, p, nv, np.concatenate([[[0, 0]], np.stack([np.cos(t[:-1]), np.sin(t[:-1])], 1) * r]), self._wind(p, nv, ii))

    @staticmethod
    def _wind(pos, nrm, idx):
        pos, nrm, idx = np.asarray(pos, float), np.asarray(nrm, float), np.asarray(idx)
        g = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
        flip = np.einsum("ij,ij->i", g, nrm[idx].sum(1)) < 0
        idx = idx.copy()
        idx[flip] = idx[flip][:, ::-1]
        return idx

    def disc(self, mat, cx, y, cz, r, n=24, up=True, r0=0.0):
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        ring = lambda q: [(cx + q * math.cos(a), cz + q * math.sin(a)) for a in t]
        self.flat(mat, Polygon(ring(r), [ring(r0)] if r0 else None), y, up)

    def cylinder(self, mat, cx, cz, y0, y1, r, n=16, inside=False, arc=None):
        a0, a1 = arc or (0, 2 * math.pi)
        t = np.linspace(a0, a1, n + 1)
        nr = np.stack([np.cos(t), np.zeros(n + 1), np.sin(t)], 1)
        c = np.array([cx, 0, cz])
        pos = np.concatenate([c + nr * r + (0, y0, 0), c + nr * r + (0, y1, 0)])
        uv = np.concatenate([np.stack([t * r, np.full(n + 1, -y0)], 1), np.stack([t * r, np.full(n + 1, -y1)], 1)])
        i = np.arange(n)
        idx = np.concatenate([np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)])
        nv = np.concatenate([nr, nr]) * (-1 if inside else 1)
        self.tris(mat, pos, nv, uv, self._wind(pos, nv, idx))

    def merge(self, other):
        for k, v in other.q.items():
            self.q[k] += v
        for k, v in other.t.items():
            self.t[k] += v

    @property
    def tri_count(self):
        return sum(2 * len(v) for v in self.q.values()) + sum(len(x[3]) for v in self.t.values() for x in v)

    def world(self, frame):
        """{material: dict(position, normal, uv, color, index)} in world coordinates."""
        out = {}
        for mat in sorted(set(self.q) | set(self.t)):
            P, N, U, C, I, base = [], [], [], [], [], 0
            if self.q.get(mat):
                a = np.array(self.q[mat], float)
                n = len(a)
                P.append(a[:, :12].reshape(-1, 3))
                N.append(np.repeat(a[:, 12:15], 4, 0))
                U.append(a[:, 15:23].reshape(-1, 2))
                C.append(np.repeat(a[:, 23], 4))
                b = np.arange(n)[:, None] * 4
                I.append(np.concatenate([b + (0, 1, 2), b + (0, 2, 3)], 1).reshape(-1))
                base = 4 * n
            for p, nn, u, i in self.t.get(mat, ()):
                P.append(p), N.append(nn), U.append(u), C.append(np.full(len(p), 128.0)), I.append(i.reshape(-1) + base)
                base += len(p)
            if not P:
                continue
            P, N, C = np.concatenate(P), np.concatenate(N), np.concatenate(C)
            col = np.zeros((len(P), 4), np.uint8)
            col[:, 0], col[:, 3] = 255, np.clip(C, 0, 255)
            nw = frame.dirs3(N)
            nw /= np.linalg.norm(nw, axis=1, keepdims=True)
            out[mat] = dict(position=frame.world3(P).astype(np.float32), normal=nw.astype(np.float32),
                            uv=np.concatenate(U).astype(np.float32), color=col, index=np.concatenate(I).astype(np.uint32))
        return out


class Collision:
    """Boxes and triangles in the local frame."""

    def __init__(self):
        self.boxes, self.box_tags, self.tris, self.tri_tags, self.flights = [], [], [], [], []

    def box(self, cx, cz, y0, y1, w, d, yaw=0.0, tag=0):
        """w across, d along yaw."""
        if w > 1e-3 and d > 1e-3 and y1 - y0 > 1e-3:
            self.boxes.append((cx, (y0 + y1) / 2, cz, w / 2, (y1 - y0) / 2, d / 2, yaw))
            self.box_tags.append(tag)

    def wall(self, p, q, y0, y1, t, tag=0, ext0=0.0, ext1=0.0):
        """Box along the segment p-q."""
        dx, dz = q[0] - p[0], q[1] - p[1]
        L = math.hypot(dx, dz)
        if L + ext0 + ext1 < 1e-3:
            return
        dx, dz = (dx / L, dz / L) if L > 1e-9 else (1.0, 0.0)
        m = (ext1 - ext0) / 2
        self.box((p[0] + q[0]) / 2 + dx * m, (p[1] + q[1]) / 2 + dz * m, y0, y1, L + ext0 + ext1, t, math.atan2(dz, dx), tag)

    def tri(self, a, b, c, tag=0):
        self.tris.append((*a, *b, *c))
        self.tri_tags.append(tag)

    def quad(self, a, b, c, d, tag=0):
        self.tri(a, b, c, tag)
        self.tri(a, c, d, tag)

    def flat(self, g, y, tag=0):
        for t in triangulate(g):
            self.tris.append((t[0][0], y, t[0][1], t[1][0], y, t[1][1], t[2][0], y, t[2][1]))
            self.tri_tags.append(tag)

    def steps(self, foot, d, half, h, td, n, tag=0, extra=0.0):
        """Walking surface of a flight of steps, see steps.py."""
        for q in steps.surface(foot, d, half, h, td, n, extra):
            self.quad(*q, tag)
        self.flights.append(steps.record(foot, d, half, h, td, n))

    def world_flights(self, frame):
        """The array `flight`, see steps.py."""
        a = np.array(self.flights, float).reshape(-1, 9)
        if len(a):
            a[:, [0, 2]], a[:, [3, 4]] = frame.world(a[:, [0, 2]]), a[:, [3, 4]] @ frame.m.T
        return a.astype(np.float32)

    def world(self, frame):
        """(col_box [N,10], tags, col_tri [T,9], tags)"""
        if self.boxes:
            b = np.array(self.boxes, float)
            xz = frame.world(b[:, [0, 2]])
            half = -(b[:, 6] + frame.theta) / 2          # rotation about +y by -yaw
            z = np.zeros(len(b))
            box = np.stack([xz[:, 0], b[:, 1], xz[:, 1], b[:, 3], b[:, 4], b[:, 5], z, np.sin(half), z, np.cos(half)], 1)
        else:
            box = np.zeros((0, 10))
        t = frame.world3(np.array(self.tris, float).reshape(-1, 3)).reshape(-1, 9) if self.tris else np.zeros((0, 9))
        return (box.astype(np.float32), np.array(self.box_tags, np.uint8), t.astype(np.float32), np.array(self.tri_tags, np.uint8))


def rect(x0, z0, x1, z1):
    return Polygon([(min(x0, x1), min(z0, z1)), (max(x0, x1), min(z0, z1)), (max(x0, x1), max(z0, z1)), (min(x0, x1), max(z0, z1))])


def orect(cx, cz, w, d, yaw=0.0):
    """Oriented rectangle: w across, d along yaw."""
    r, f = right(yaw) * w / 2, fwd(yaw) * d / 2
    c = np.array([cx, cz])
    return Polygon([c - r - f, c + r - f, c + r + f, c - r + f])


def multi(ps):
    ps = [q for p in ps for q in polygons(p)]
    return ps[0] if len(ps) == 1 else MultiPolygon(ps)
