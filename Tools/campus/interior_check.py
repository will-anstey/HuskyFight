"""Proves that every room and every stair can be reached on foot.

The test does not look at the plan's doors. It takes the collision that is exported (boxes, triangles, boxes of the props), rasterises
it into columns of 0.1 m, keeps the places where a capsule of 0.32 m radius and 1.8 m height can stand, and floods from the entrances
over steps of up to 0.45 m, storey by storey, up the stairs.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Point

import interior_props as props
import interior_uses as uses
from interior_geom import fwd, right

CELL, DY = 0.1, 0.1
R, HEIGHT, STEP = 0.32, 1.8, 0.45
U = np.uint64


def _bits(k0, k1):
    """Mask with bits k0..k1 (inclusive), clipped to 0..63."""
    k0, k1 = max(k0, 0), min(k1, 63)
    return U(0) if k1 < k0 else U(((1 << (k1 - k0 + 1)) - 1) << k0)


class Grid:
    """Occupancy of one storey: a 64-bit column per cell, bit 0 at y0."""

    def __init__(self, bounds, y0, pad=0.6):
        self.x0, self.z0 = bounds[0] - pad, bounds[1] - pad
        self.nx, self.nz = int((bounds[2] - bounds[0] + 2 * pad) / CELL) + 1, int((bounds[3] - bounds[1] + 2 * pad) / CELL) + 1
        self.y0 = y0
        self.occ = np.zeros((self.nz, self.nx), U)

    def k(self, y):
        return int(math.floor((y - self.y0) / DY + 0.5))

    def window(self, x0, z0, x1, z1):
        i0, i1 = max(int((x0 - self.x0) / CELL - 0.5), 0), min(int((x1 - self.x0) / CELL + 0.5) + 1, self.nx)
        j0, j1 = max(int((z0 - self.z0) / CELL - 0.5), 0), min(int((z1 - self.z0) / CELL + 0.5) + 1, self.nz)
        if i1 <= i0 or j1 <= j0:
            return None
        xs = self.x0 + (np.arange(i0, i1) + 0.5) * CELL
        zs = self.z0 + (np.arange(j0, j1) + 0.5) * CELL
        return (slice(j0, j1), slice(i0, i1)), xs[None, :], zs[:, None]

    def box(self, cx, cy, cz, hx, hy, hz, yaw):
        k0, k1 = self.k(cy - hy + 0.02), self.k(cy + hy - 0.02)
        if k1 < 0 or k0 > 63:
            return
        r, f = right(yaw), fwd(yaw)
        ex, ez = abs(r[0]) * hx + abs(f[0]) * hz, abs(r[1]) * hx + abs(f[1]) * hz
        w = self.window(cx - ex, cz - ez, cx + ex, cz + ez)
        if w is None:
            return
        s, X, Z = w
        a = np.abs((X - cx) * r[0] + (Z - cz) * r[1])
        b = np.abs((X - cx) * f[0] + (Z - cz) * f[1])
        self.occ[s][(a <= max(hx, 0.05)) & (b <= max(hz, 0.05))] |= _bits(k0, k1)

    def tri(self, t):
        a, b, c = np.array(t[0:3]), np.array(t[3:6]), np.array(t[6:9])
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        if self.k(hi[1]) < 0 or self.k(lo[1]) > 63:
            return
        w = self.window(lo[0], lo[2], hi[0], hi[2])
        if w is None:
            return
        s, X, Z = w
        area = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])
        if abs(area) < 1e-4:                       # upright: a line in plan
            v = b - a if np.hypot(*(b - a)[[0, 2]]) > np.hypot(*(c - a)[[0, 2]]) else c - a
            L = np.hypot(v[0], v[2])
            if L < 1e-6:
                return
            t_ = np.clip(((X - a[0]) * v[0] + (Z - a[2]) * v[2]) / L / L, 0, 1)
            d = np.hypot(X - a[0] - v[0] * t_, Z - a[2] - v[2] * t_)
            # the triangle's height range is close enough for rails
            self.occ[s][d < 0.06] |= _bits(self.k(lo[1] + (0.02 if hi[1] - lo[1] > 0.1 else 0)), self.k(hi[1]))
            return
        u = ((X - a[0]) * (c[2] - a[2]) - (Z - a[2]) * (c[0] - a[0])) / area
        v = ((b[0] - a[0]) * (Z - a[2]) - (b[2] - a[2]) * (X - a[0])) / area
        e = 1e-6
        m = (u >= -e) & (v >= -e) & (u + v <= 1 + e)
        if not m.any():
            return
        if hi[1] - lo[1] < 1e-4:
            self.occ[s][m] |= _bits(self.k(lo[1]), self.k(lo[1]))
            return
        y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])
        k = np.floor((y - self.y0) / DY + 0.5).astype(int)
        # a slope covers more than one cell height when it is steep
        n = np.cross(b - a, c - a)
        st = int(math.ceil(np.hypot(n[0], n[2]) / max(abs(n[1]), 1e-6) * CELL / DY))
        for d in range(-(st // 2), st // 2 + 1):
            q = m & (k + d >= 0) & (k + d < 64)
            self.occ[s][q] |= U(1) << (k[q] + d).astype(U)

    def stand(self):
        """Bits where the feet of the capsule can be."""
        o = self.occ
        n = int(math.ceil(R / CELL))
        wide = o.copy()
        for dj in range(-n, n + 1):
            for di in range(-n, n + 1):
                if (di or dj) and math.hypot(di, dj) * CELL <= R:
                    a = o[max(dj, 0):self.nz + min(dj, 0), max(di, 0):self.nx + min(di, 0)]
                    wide[max(-dj, 0):self.nz + min(-dj, 0), max(-di, 0):self.nx + min(-di, 0)] |= a
        lo, hi = int(round(STEP / DY)) + 1, int(round(HEIGHT / DY))
        busy = np.zeros_like(o)
        for q in range(lo, hi):
            busy |= wide >> U(q)
        top = o & ~(o >> U(1))
        return top & ~busy

    def flood(self, S, seed):
        """Everything that can be walked to from the seeds."""
        n = int(STEP / DY)

        def spread(r):
            q = r.copy()
            for i in range(1, n + 1):
                q |= (r << U(i)) | (r >> U(i))
            return q
        reach = seed & S
        last = -1
        for _ in range(200):
            for j in range(1, self.nx):
                reach[:, j] |= spread(reach[:, j - 1]) & S[:, j]
            for j in range(self.nx - 2, -1, -1):
                reach[:, j] |= spread(reach[:, j + 1]) & S[:, j]
            for j in range(1, self.nz):
                reach[j] |= spread(reach[j - 1]) & S[j]
            for j in range(self.nz - 2, -1, -1):
                reach[j] |= spread(reach[j + 1]) & S[j]
            c = int(np.bitwise_count(reach).sum())
            if c == last:
                break
            last = c
        return reach


def prop_boxes(B):
    """Boxes of all props in local coordinates: (cx, cy, cz, hx, hy, hz, yaw, instance index), loot containers with -1 - index."""
    out = []
    for i, (name, x, y, z, yaw, sx, sy, sz, key) in enumerate(B.inst):
        for bx, by, bz, hx, hy, hz, a in props.boxes(name):
            r, f = right(yaw), fwd(yaw)
            out.append((x + r[0] * bx * sx - f[0] * bz * sz, y + by * sy, z + r[1] * bx * sx - f[1] * bz * sz, hx * sx, hy * sy, hz * sz, yaw + a, i))
    for j, (x, y, z, yaw, k) in enumerate(B.loot):
        n = {1: "bin_closed", 2: "locker_closed", 3: "vending"}.get(k)
        if n:
            for bx, by, bz, hx, hy, hz, a in props.boxes(n):
                r, f = right(yaw), fwd(yaw)
                out.append((x + r[0] * bx - f[0] * bz, y + by, z + r[1] * bx - f[1] * bz, hx, hy, hz, yaw + a, -1 - j))
    return out


def run(B, levels=None, detail=False):
    """Returns (problems, maps). Storeys are flooded from the bottom up, starting at the entrances and at stairs reached from below."""
    boxes = np.array([b[:7] for b in B.col.boxes], float).reshape(-1, 7)
    pb = np.array([p[:7] for p in prop_boxes(B)], float).reshape(-1, 7)
    tris = np.array(B.col.tris, float).reshape(-1, 9)
    ty0, ty1 = tris[:, 1::3].min(1), tris[:, 1::3].max(1)
    problems, maps = [], {}
    # storeys that are closed but have stairs running through them take part with their shafts only
    closed = {}
    for l, fl in B.closed.items():
        g = [st.sh.gross() for st in getattr(B, "stairs", []) if any(x[0] == l for x in st.levels)]
        if g:
            closed[l] = (fl, shapely.union_all(g))
    lv = sorted([*B.floors, *closed])
    seeds = {l: [] for l in lv}
    for e in B.entries:
        if e["level"] in seeds and (e["group"] >= 0 or e.get("start")):
            seeds[e["level"]].append(e["p"] + fwd(e["yaw"]) * 0.45)
    for l, p in getattr(B, "starts", []):
        seeds[l].append(np.array(p, float))
    done_stairs = {}
    order = lv + lv[::-1] + lv
    reached = {}
    grids, floor = {}, {}
    for l in lv:
        fl = B.floors.get(l) or closed[l][0]
        outline = fl.outline if l in B.floors else closed[l][1]
        deep = max([s.opts.get("drop", 0.0) for s in fl.spaces] or [0.0])
        g = Grid(outline.bounds, fl.y - max(0.55, deep + 0.25))
        g.deep = deep
        top = fl.y + 5.8
        def boxed(a):
            for b in a[(a[:, 1] + a[:, 4] > g.y0) & (a[:, 1] - a[:, 4] < top)]:
                g.box(*b)
        boxed(boxes)
        for t in tris[(ty1 > g.y0) & (ty0 < top)]:
            g.tri(t)
        base = g.occ & ~(g.occ >> U(1))            # tops of the building itself: nobody has to be able to climb the furniture
        boxed(pb)
        X, Z = g.x0 + (np.arange(g.nx) + 0.5) * CELL, g.z0 + (np.arange(g.nz) + 0.5) * CELL
        xx, zz = np.meshgrid(X, Z)
        out = shapely.contains_xy(shapely.buffer(outline, -0.3), xx, zz)
        S = g.stand()
        S[~out] = 0
        floor[l] = S & base
        grids[l] = (g, S, xx, zz)
        reached[l] = np.zeros_like(S)
    for l in order:
        g, S, xx, zz = grids[l]
        fl = B.floors.get(l) or closed[l][0]
        seed = np.zeros_like(S)
        for p in seeds[l]:
            i, j = int((p[0] - g.x0) / CELL), int((p[1] - g.z0) / CELL)
            k = g.k(fl.y)
            a = (slice(max(j - 4, 0), j + 5), slice(max(i - 4, 0), i + 5))
            seed[a] |= _bits(k - 3, k + 4)
        # places handed over by the storeys above and below
        for o in (l - 1, l + 1):
            if o in reached:
                go, _, _, _ = grids[o]
                sh = int(round((g.y0 - go.y0) / DY))
                r = reached[o]
                r = (r >> U(sh)) if sh >= 0 and sh < 64 else (r << U(-sh)) if -sh < 64 and sh < 0 else np.zeros_like(r)
                di, dj = int(round((g.x0 - go.x0) / CELL)), int(round((g.z0 - go.z0) / CELL))
                big = np.zeros_like(S)
                j0, j1 = max(0, -dj), min(g.nz, go.nz - dj)
                i0, i1 = max(0, -di), min(g.nx, go.nx - di)
                if j1 > j0 and i1 > i0:
                    big[j0:j1, i0:i1] = r[j0 + dj:j1 + dj, i0 + di:i1 + di]
                    big |= (big << U(1)) | (big >> U(1))
                    seed |= big
        new = seed & S & ~reached[l]
        if not new.any():
            continue
        reached[l] |= g.flood(S, reached[l] | (seed & S))
    for l in lv:
        if l in closed:
            continue
        g, S, xx, zz = grids[l]
        fl, r = B.floors[l], reached[l]
        k = g.k(fl.y)
        band = _bits(k - 6 - int(math.ceil(g.deep / DY)), k + 21)
        ok, can = (r & band) != 0, (floor[l] & band) != 0
        maps[l] = (g, can, ok)
        if not ok.any():
            problems.append((l, None, "storey cannot be reached"))
            continue
        for s in fl.spaces:
            if s.solid or s.niche or s.void:
                continue
            if s.net is None:
                if s.poly.area > 1.0:
                    problems.append((l, s, "has no floor of its own"))
                continue
            inside = np.zeros_like(ok)
            b = s.net.bounds
            j0, j1 = int((b[1] - g.z0) / CELL), int((b[3] - g.z0) / CELL) + 2
            i0, i1 = int((b[0] - g.x0) / CELL), int((b[2] - g.x0) / CELL) + 2
            w = (slice(max(j0, 0), j1), slice(max(i0, 0), i1))
            m = shapely.contains_xy(s.net, xx[w], zz[w])
            a, c = int((m & ok[w]).sum()), int((m & can[w]).sum())
            if a == 0:
                problems.append((l, s, "not reached" if c else "no room to stand"))
            elif c - a > 0.35 * c and (c - a) * CELL * CELL > 2.0:
                problems.append((l, s, f"{(c - a) * CELL * CELL:.1f} m2 of {c * CELL * CELL:.1f} m2 cut off"))
        for e in B.entries:
            if e["level"] == l:
                p = e["p"] + fwd(e["yaw"]) * 0.5
                i, j = int((p[0] - g.x0) / CELL), int((p[1] - g.z0) / CELL)
                if not ok[max(j - 4, 0):j + 5, max(i - 4, 0):i + 5].any():
                    problems.append((l, None, f"door at {np.round(e['p'], 1)} blocked"))
    # roof exits: the landing at the top of every stair that leads out
    for st in getattr(B, "stairs", []):
        if not st.core.roof:
            continue
        y = st.levels[-1][1]
        l = max(x for x in lv if (B.floors.get(x) or closed[x][0]).y < y - 1)
        g, S, xx, zz = grids[l]
        p = st.sh.P(0, st.near * 0.5)
        i, j, k = int((p[0] - g.x0) / CELL), int((p[1] - g.z0) / CELL), g.k(y)
        if k < 62 and not (reached[l][j - 3:j + 4, i - 3:i + 4] & _bits(k - 2, k + 2)).any():
            problems.append((l, None, f"roof landing of stair {B.stair_name(st.core)} not reached"))
    problems += [(l, s, "does not belong in this building") for l, s in uses.wrong(B)]
    return problems, maps
