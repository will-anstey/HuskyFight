"""The ground: one height field and one exact planar partition of the whole play area.

`Terrain` is a triangulated 6.4 m grid. Its heights come from the USGS bare-earth elevation model (public domain), are
flattened to y = 0 around campus buildings and limited to believable grades elsewhere.

`Ground` collects regions (roads, kerbs, paving, lawns, ...) in order of priority and cuts the plane into faces that
belong to exactly one region. All faces come from one noded line network, so neighbours share their vertices: there
are no overlaps, no coplanar surfaces and no cracks. Where two faces meet at different heights, a vertical riser is added.
"""
import math
import os
import time
from collections import defaultdict

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from outdoor_mesh import ROOT, triangulate

DEM = os.path.join(ROOT, "Data/gis/usgs_ground_2m.npz")     # heights in cm above NAVD88 on a 2 m grid, see tools note below
DATUM = 3.75                                                # NAVD88 height of y = 0
X0, Z0, X1, Z1 = -640.0, -512.0, 640.0, 640.0               # ground tiles
G = 6.4                                                     # spacing of the terrain grid
VERBOSE = False


def gauss(a, sigma):
    """Separable Gaussian blur with reflected edges."""
    r = max(1, int(3 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge")
        a = sum(w * np.take(p, np.arange(a.shape[ax]) + i, axis=ax) for i, w in enumerate(k))
    return a


def ramp(d, a, b):
    """Smooth step from 0 at a to 1 at b."""
    t = np.clip((np.asarray(d, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def distance_to(geom, x, z):
    """Distance from points to a geometry."""
    return shapely.distance(geom, shapely.points(np.asarray(x, float), np.asarray(z, float)))


class Terrain:
    def __init__(self, campus, others, corridor, raised=(), sunken=(), level=()):
        """campus: footprints that need y = 0 around them. others: closed buildings (their plinth reaches 1 m down).
        corridor: rail cut. raised: polygons where the real embankments are kept (street overpasses). sunken: parks where
        the real hollows are kept. level: (polygon, height) of still water."""
        self.nx, self.nz = int(round((X1 - X0) / G)) + 1, int(round((Z1 - Z0) / G)) + 1
        xs, zs = X0 + G * np.arange(self.nx), Z0 + G * np.arange(self.nz)
        gx, gz = np.meshgrid(xs, zs)
        d = np.load(DEM)
        a, ox, oz, step = d["cm"].astype(float) / 100 - DATUM, float(d["x0"]), float(d["z0"]), float(d["step"])
        u, v = (gx - ox) / step, (gz - oz) / step
        # Blur without the buildings and the rail cut, whose floors are not ground.
        jj, ii = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        px, pz = ox + ii * step, oz + jj * step
        solid = shapely.union_all([campus, others, corridor]).buffer(1.0)
        shapely.prepare(solid)
        w = (~shapely.contains_xy(solid, px, pz)).astype(float)
        num, den = gauss(a * w, 2.2), gauss(w, 2.2)
        far_n, far_d = gauss(a * w, 9), gauss(w, 9)
        s = np.where(den > 0.05, num / np.maximum(den, 1e-6), far_n / np.maximum(far_d, 1e-6))
        i0, j0 = np.clip(u.astype(int), 0, a.shape[1] - 2), np.clip(v.astype(int), 0, a.shape[0] - 2)
        fu, fv = np.clip(u - i0, 0, 1), np.clip(v - j0, 0, 1)
        real = (s[j0, i0] * (1 - fu) + s[j0, i0 + 1] * fu) * (1 - fv) + (s[j0 + 1, i0] * (1 - fu) + s[j0 + 1, i0 + 1] * fu) * fv
        # Weight of the real relief: small grades everywhere, full height on embankments and in the Fens.
        up = np.zeros_like(real)
        for g in raised:
            up = np.maximum(up, 1 - ramp(distance_to(g, gx, gz), 0, 14))
        dn = np.zeros_like(real)
        for g in sunken:
            dn = np.maximum(dn, 1 - ramp(distance_to(g, gx, gz), 0, 18))
        h = np.clip(real, -0.5 - 2.2 * dn, 0.55 + 4.0 * up) * (0.85 + 0.15 * np.maximum(up, dn))
        dc, do = distance_to(campus, gx, gz), distance_to(others, gx, gz)
        near = 1.5 + G * 1.42
        h *= ramp(dc, near, near + 12)
        h *= np.maximum(ramp(do, 2.0, 11.0), up)
        for _ in range(2):
            h = gauss(h, 0.8)
            h *= ramp(dc, near - 0.01, near + 5)
        for g, y in level:
            k = ramp(distance_to(g, gx, gz), G * 1.45, G * 3)
            h = h * k + y * (1 - k)
        h[np.abs(h) < 0.03] = 0
        self.h = np.round(h, 3)
        gzx = np.gradient(gauss(self.h, 0.7), G)
        n = np.stack([-gzx[1], np.ones_like(h), -gzx[0]], -1)
        self.n = n / np.linalg.norm(n, axis=-1, keepdims=True)

    def _cell(self, x, z):
        u, v = (np.asarray(x, float) - X0) / G, (np.asarray(z, float) - Z0) / G
        i, j = np.clip(np.floor(u).astype(int), 0, self.nx - 2), np.clip(np.floor(v).astype(int), 0, self.nz - 2)
        return i, j, np.clip(u - i, 0, 1), np.clip(v - j, 0, 1)

    def at(self, x, z):
        """Height of the triangulated surface."""
        i, j, u, v = self._cell(x, z)
        h = self.h
        a, b, c, d = h[j, i], h[j, i + 1], h[j + 1, i], h[j + 1, i + 1]
        return np.where(u >= v, a + u * (b - a) + v * (d - b), a + v * (c - a) + u * (d - c))

    def normal(self, x, z):
        i, j, u, v = self._cell(x, z)
        n = self.n
        u, v = u[..., None], v[..., None]
        q = (n[j, i] * (1 - u) + n[j, i + 1] * u) * (1 - v) + (n[j + 1, i] * (1 - u) + n[j + 1, i + 1] * u) * v
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    def lines(self):
        """Edges of all terrain triangles that are not level, joined into long lines."""
        h = self.h
        flat = (h[:-1, :-1] == h[:-1, 1:]) & (h[:-1, :-1] == h[1:, :-1]) & (h[:-1, :-1] == h[1:, 1:])
        need = ~flat
        out = []

        def runs(mask):
            k = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
            return k.reshape(-1, 2)
        for j in range(self.nz):
            m = np.zeros(self.nx - 1, bool)
            if j > 0:
                m |= need[j - 1]
            if j < self.nz - 1:
                m |= need[j]
            out += [((X0 + a * G, Z0 + j * G), (X0 + b * G, Z0 + j * G)) for a, b in runs(m)]
        for i in range(self.nx):
            m = np.zeros(self.nz - 1, bool)
            if i > 0:
                m |= need[:, i - 1]
            if i < self.nx - 1:
                m |= need[:, i]
            out += [((X0 + i * G, Z0 + a * G), (X0 + i * G, Z0 + b * G)) for a, b in runs(m)]
        for k in range(-(self.nz - 2), self.nx - 1):
            i0, j0 = max(k, 0), max(-k, 0)
            out += [((X0 + (i0 + a) * G, Z0 + (j0 + a) * G), (X0 + (i0 + b) * G, Z0 + (j0 + b) * G)) for a, b in runs(np.diagonal(need, k))]
        return [LineString(p) for p in out]


def areal(g):
    """Only the polygons of a geometry."""
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    ps = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(ps) if ps else Polygon()


def snapped(op, *a):
    """Overlay on a 1 cm grid. Falls back to floating point and snaps the result when GEOS cannot build the topology."""
    try:
        return areal(op(*a, grid_size=0.01))
    except shapely.errors.GEOSException:
        pass
    fix = lambda g: [shapely.make_valid(shapely.buffer(q, 0)) for q in g] if isinstance(g, (list, np.ndarray)) else shapely.make_valid(g.buffer(0))
    g = areal(op(*[fix(q) for q in a]))
    try:
        return areal(shapely.set_precision(g, 0.01))
    except shapely.errors.GEOSException:
        return g


class Region:
    __slots__ = ("name", "poly", "mat", "lift", "tag", "angle", "riser", "plane", "dirt", "vis", "group")

    def __init__(self, name, poly, mat, lift=0.0, tag="concrete", angle=0.0, riser=None, plane=None, dirt=0, group=None):
        self.name, self.poly, self.mat, self.lift, self.tag, self.angle = name, poly, mat, lift, tag, angle
        self.riser, self.plane, self.dirt, self.vis, self.group = riser or mat, plane, dirt, None, group or name


class Ground:
    """Regions in order of priority. The first region that covers a point owns it."""

    def __init__(self, terrain):
        self.t, self.regions, self.extra_lines = terrain, [], []

    def add(self, name, poly, mat, lift=0.0, **k):
        """mat None makes a hole. Returns the polygon."""
        if isinstance(poly, (list, tuple, np.ndarray)) and len(poly) and not hasattr(poly[0], "geom_type"):
            poly = Polygon(poly)
        if isinstance(poly, (list, tuple)):
            poly = shapely.union_all(poly)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if mat == "concrete_sidewalk":                              # its broom lines run along U, real ones across the walk
            k["angle"] = k.get("angle", 0.0) + math.pi / 2
        if not poly.is_empty:
            self.regions.append(Region(name, poly, mat, lift, **k))
        return poly

    def solve(self, coarse=16.0):
        """Computes visible parts, the noded network, faces and their regions."""
        area = box(X0, Z0, X1, Z1)
        t0 = time.time()

        def mark(what):
            if VERBOSE:
                print(f"    {what:20s} {time.time() - t0:6.2f} s", flush=True)
        R = self.regions
        polys = [areal(shapely.set_precision(areal(shapely.clip_by_rect(r.poly, X0, Z0, X1, Z1)), 0.01)) for r in R]
        single, rid = shapely.get_parts(np.array(polys, dtype=object), return_index=True)
        size = shapely.get_num_coordinates(single)
        tree = STRtree(single)
        vis = [[] for _ in R]
        for i, g in enumerate(single):
            cand = tree.query(g, predicate="intersects")
            cand = cand[rid[cand] < rid[i]]
            if len(cand):
                x0, z0, x1, z1 = g.bounds
                up = single[cand]
                big = size[cand] > 60
                if big.any() and size[i] < 4000:
                    up[big] = [areal(q) for q in shapely.clip_by_rect(up[big], x0 - 1, z0 - 1, x1 + 1, z1 + 1)]
                g = snapped(shapely.difference, g, snapped(shapely.union_all, up))
            if not g.is_empty:
                vis[rid[i]].append(g)
        for r, v in zip(R, vis):
            r.vis = shapely.multipolygons([q for g in v for q in shapely.get_parts(g)]) if v else Polygon()
        mark("visible parts")
        lines = [shapely.boundary(r.vis) for r in R if not r.vis.is_empty]
        lines += self.t.lines() + self.extra_lines
        lines += [LineString([(x, Z0), (x, Z1)]) for x in np.arange(X0, X1 + 1, coarse)] + [LineString([(X0, z), (X1, z)]) for z in np.arange(Z0, Z1 + 1, coarse)]
        net = shapely.union_all(lines, grid_size=0.01)
        mark("noding")
        faces = np.array(shapely.get_parts(shapely.polygonize(shapely.get_parts(net))), dtype=object)
        faces = faces[shapely.area(faces) > 2e-4]
        mark("faces")
        pts = shapely.point_on_surface(faces)
        self._index()
        q, g = self._vt.query(pts, predicate="intersects")
        own = np.full(len(faces), len(R))
        np.minimum.at(own, q, self._vr[g])
        lost = np.flatnonzero(own == len(R))
        if len(lost):
            own[lost] = self._vr[self._vt.nearest(pts[lost])]
        self.faces, self.own = faces, own
        mark("owners")
        return self

    # ---- heights ---------------------------------------------------------------------------------------------------
    def _lift(self, k, x, z):
        """Height above the terrain of region k at points."""
        r = self.regions[k]
        if r.plane is None:
            return np.full(np.shape(x), r.lift)
        a, b, c = r.plane
        return a * np.asarray(x) + b * np.asarray(z) + c

    def _index(self):
        ps, self._vr = shapely.get_parts(np.array([r.vis for r in self.regions], dtype=object), return_index=True)
        self._vt = STRtree(ps)

    def locate(self, x, z):
        """Region index at points (-1 outside)."""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        q, g = self._vt.query(shapely.points(x, z), predicate="intersects")
        own = np.full(len(x), len(self.regions))
        np.minimum.at(own, q, self._vr[g])
        own[own == len(self.regions)] = -1
        return own

    def height(self, x, z):
        """Height of the finished surface at points, holes count as terrain."""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        h = self.t.at(x, z)
        own = self.locate(x, z)
        for k in np.unique(own):
            if k >= 0 and self.regions[k].mat is not None:
                m = own == k
                h[m] += self._lift(k, x[m], z[m])
        return h

    # ---- mesh ------------------------------------------------------------------------------------------------------
    def mesh(self, scene, layer, color=None, collision=True):
        """Adds surfaces, risers and collision triangles. color(x, z, region) returns RGBA vertex colours."""
        R, own = self.regions, self.own
        solid = np.array([r.mat is not None for r in R] + [False])
        keep = solid[own]
        tri, idx = triangulate(self.faces[keep])
        rid = own[keep][idx]
        cr = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
        ok = np.abs(cr) > 1e-6
        tri, rid, cr = tri[ok], rid[ok], cr[ok]
        tri[cr > 0] = tri[cr > 0][:, ::-1]                       # +y normals need a clockwise turn in (x, z)
        srt = np.argsort(rid, kind="stable")
        tri, rid = tri[srt], rid[srt]
        cuts = np.r_[0, np.flatnonzero(np.diff(rid)) + 1, len(rid)]
        self.count = len(tri)
        for a, b in zip(cuts[:-1], cuts[1:]):
            r = R[rid[a]]
            xz, inv = np.unique(np.round(tri[a:b].reshape(-1, 2), 3), axis=0, return_inverse=True)
            x, z = xz[:, 0], xz[:, 1]
            y = self.t.at(x, z) + self._lift(rid[a], x, z)
            n = self.t.normal(x, z)
            if r.plane is not None:
                n = np.broadcast_to(np.array([-r.plane[0], 1.0, -r.plane[1]]) / math.sqrt(1 + r.plane[0] ** 2 + r.plane[1] ** 2), n.shape)
            c, s = math.cos(r.angle), math.sin(r.angle)
            uv = np.c_[x * c + z * s, -x * s + z * c]
            col = None if color is None else color(x, z, r)
            P = np.c_[x, y, z]
            T = inv.reshape(-1, 3)
            scene.mesh(layer, r.mat, P, n, uv, T, col)
            if collision:
                scene.ctri(layer[0], P[T], r.tag)
        self._risers(scene, layer, color, collision)

    def _risers(self, scene, layer, color, collision):
        """Vertical faces between neighbouring regions of different height."""
        R, own = self.regions, self.own
        rings, fidx = shapely.get_parts(shapely.boundary(self.faces), return_index=True)
        # polygon boundaries come as lines or multilines; orientation decides which side the face is on
        c, li = shapely.get_coordinates(rings, return_index=True)
        k = np.round(c * 100).astype(np.int64)
        same = li[1:] == li[:-1]
        a, b, f = k[:-1][same], k[1:][same], fidx[li[1:][same]]
        nz = (a != b).any(1)
        a, b, f = a[nz], b[nz], f[nz]
        code = lambda p: (p[:, 0] + 1000000) * 4000000 + p[:, 1] + 1000000
        ka, kb = code(a), code(b)
        lo, hi = np.minimum(ka, kb), np.maximum(ka, kb)
        srt = np.lexsort((hi, lo))
        lo, hi, a, b, f = lo[srt], hi[srt], a[srt], b[srt], f[srt]
        pair = np.flatnonzero((lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1]))
        f0, f1 = f[pair], f[pair + 1]
        r0, r1 = own[f0], own[f1]
        solid = np.array([r.mat is not None for r in R] + [False])
        m = (r0 != r1) & solid[r0] & solid[r1]
        pair, r0, r1, f0, f1 = pair[m], r0[m], r1[m], f0[m], f1[m]
        p, q = a[pair] / 100.0, b[pair] / 100.0
        groups = defaultdict(list)
        for i, (u, v) in enumerate(zip(r0.tolist(), r1.tolist())):
            groups[(u, v)].append(i)
        cent = shapely.get_coordinates(shapely.point_on_surface(self.faces))
        for (u, v), ii in groups.items():
            ii = np.array(ii)
            P, Q = p[ii], q[ii]
            hu = np.stack([self._lift(u, P[:, 0], P[:, 1]), self._lift(u, Q[:, 0], Q[:, 1])], 1)
            hv = np.stack([self._lift(v, P[:, 0], P[:, 1]), self._lift(v, Q[:, 0], Q[:, 1])], 1)
            d = (hu - hv).mean(1)
            for sel, up, hiL, loL, ff in ((d > 0.004, u, hu, hv, f1), (d < -0.004, v, hv, hu, f0)):
                if not sel.any():
                    continue
                A, B, H, L = P[sel], Q[sel], hiL[sel], loL[sel]
                e = B - A
                l = np.linalg.norm(e, axis=1)
                n = np.c_[e[:, 1], -e[:, 0]] / l[:, None]
                # front towards the lower face
                side = np.einsum("ij,ij->i", self._towards(ff[ii][sel], A, B, cent), n)
                sw = side < 0
                A[sw], B[sw], H[sw], L[sw] = B[sw].copy(), A[sw].copy(), H[sw][:, ::-1].copy(), L[sw][:, ::-1].copy()
                n[sw] *= -1
                ya, yb = self.t.at(A[:, 0], A[:, 1]), self.t.at(B[:, 0], B[:, 1])
                P4 = np.stack([np.c_[A[:, 0], ya + L[:, 0], A[:, 1]], np.c_[B[:, 0], yb + L[:, 1], B[:, 1]],
                               np.c_[B[:, 0], yb + H[:, 1], B[:, 1]], np.c_[A[:, 0], ya + H[:, 0], A[:, 1]]], 1)
                t = np.c_[-n[:, 1], n[:, 0]]
                ua, ub = (A * t).sum(1), (B * t).sum(1)
                UV = np.stack([np.c_[ua, -P4[:, 0, 1]], np.c_[ub, -P4[:, 1, 1]], np.c_[ub, -P4[:, 2, 1]], np.c_[ua, -P4[:, 3, 1]]], 1)
                N = np.repeat(np.c_[n[:, 0], np.zeros(len(n)), n[:, 1]], 4, 0)
                base = np.arange(len(A))[:, None] * 4
                T = np.r_[base + (0, 1, 2), base + (0, 2, 3)]
                V = P4.reshape(-1, 3)
                g = np.cross(V[T[0, 1]] - V[T[0, 0]], V[T[0, 2]] - V[T[0, 0]]) if len(T) else None
                flip = np.einsum("ij,ij->i", np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), N[T[:, 0]]) < 0
                T[flip] = T[flip][:, ::-1]
                r = R[up]
                col = None if color is None else color(V[:, 0], V[:, 2], r)
                scene.mesh(layer, r.riser, V, N, UV.reshape(-1, 2), T, col)
                if collision:
                    scene.ctri(layer[0], V[T], r.tag)

    def _towards(self, f, A, B, cent):
        """Vector from the edge into face f (robust for concave faces: tests a point just beside the edge)."""
        m = (A + B) / 2
        e = B - A
        n = np.c_[e[:, 1], -e[:, 0]] / np.linalg.norm(e, axis=1)[:, None]
        t = m + n * 0.004
        inside = shapely.intersects(self.faces[f], shapely.points(t[:, 0], t[:, 1]))
        return np.where(inside[:, None], n, -n)

    # ---- plan view -------------------------------------------------------------------------------------------------
    def image(self, x0, z0, x1, z1, scale, palette):
        """Flat colour picture of the visible regions. palette maps material names to RGB."""
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (int((x1 - x0) * scale), int((z1 - z0) * scale)), (20, 20, 24))
        d = ImageDraw.Draw(im)
        win = box(x0, z0, x1, z1)
        for r in self.regions:
            if r.mat is None:
                continue
            col = palette.get(r.mat, (255, 0, 255))
            for g in shapely.get_parts(shapely.intersection(r.vis, win)):
                if g.geom_type != "Polygon" or g.is_empty:
                    continue
                if g.interiors:
                    for t in triangulate([g])[0]:
                        d.polygon([((x - x0) * scale, (z - z0) * scale) for x, z in t], fill=col)
                else:
                    d.polygon([((x - x0) * scale, (z - z0) * scale) for x, z in g.exterior.coords], fill=col)
        return im
