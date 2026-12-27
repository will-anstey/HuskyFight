"""Looks for places where somebody falls out of the world, over the whole play area and by brute force over all collision data.

    Tools/.venv/bin/python Tools/campus/outdoor_holes.py [--dir Assets/world]           about 40 s, needs no GPU

1. under the open sky: cells of 25 cm without any floor at any height
2. outside all houses: no floor near the ground, also below overhanging storeys and bridges
3. inside houses that can be entered: spots without a ground floor that no wall separates from the floor around them
A spot counts when a person fits through it (about 60 cm). Basements and upper storeys are not tested here: hf-tool check-world
--kind hole walks through all of them and is the one to trust for houses.
"""
import argparse
import glob
import os
import sys
from collections import deque

import numpy as np
import shapely

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "Tools"), os.path.join(ROOT, "Tools/campus")]
import hfa  # noqa: E402

C, X0, Z0, X1, Z1 = 0.25, -545.0, -453.0, 545.0, 509.0
NX, NZ = int((X1 - X0) / C), int((Z1 - Z0) / C)
PLAY = (-536.0, -444.0, 536.0, 500.0)
GROUND = 2.6                                # floors below this height belong to the ground floor
NONE = -90.0


def rotations(q):
    x, y, z, w = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def load(folder):
    """(names of the terrain?, triangles), boxes, rotations of the boxes, chunks with rooms."""
    T, B, own, rooms = [], [], [], {}
    for f in sorted(glob.glob(os.path.join(folder, "chunks", "*.hfa"))):
        _, m, a = hfa.read(f)
        name = os.path.basename(f)[:-4]
        t = a["col_tri"].reshape(-1, 3, 3).astype(float) if "col_tri" in a else np.zeros((0, 3, 3))
        b = a["col_box"].reshape(-1, 10).astype(float) if "col_box" in a else np.zeros((0, 10))
        T.append(t)
        B.append(b)
        own.append(np.full(len(t), name.startswith("ground_")))
        if m.get("rooms"):
            rooms[name] = [(r["name"], r["bounds"]) for r in m["rooms"]]
    B = np.concatenate(B)
    return np.concatenate(T), np.concatenate(own), B, rotations(B[:, 6:]), rooms


def tops(B, M):
    """Upper faces of the boxes as triangles."""
    out = []
    for ax in range(3):
        u, v = [i for i in range(3) if i != ax]
        for s in (-1, 1):
            k = s * M[:, 1, ax] > 0.6
            P = []
            for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                l = np.zeros((k.sum(), 3))
                l[:, ax], l[:, u], l[:, v] = s * B[k, 3 + ax], p * B[k, 3 + u], q * B[k, 3 + v]
                P.append(B[k, :3] + np.einsum("nij,nj->ni", M[k], l))
            out += [np.stack([P[0], P[1], P[2]], 1), np.stack([P[0], P[2], P[3]], 1)]
    return np.concatenate(out)


def floors(T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    l = np.linalg.norm(n, axis=1)
    return T[(l > 1e-9) & (np.abs(n[:, 1]) > 0.6 * np.maximum(l, 1e-12))]


def raster(T):
    """Height of the highest of these floors in every cell."""
    top = np.full(NX * NZ, -99.0, np.float32)
    x, z, y = (T[:, :, 0] - X0) / C - 0.5, (T[:, :, 2] - Z0) / C - 0.5, T[:, :, 1]
    d = (x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])
    i0, i1 = np.maximum(np.ceil(x.min(1) - 1e-3), 0).astype(int), np.minimum(np.floor(x.max(1) + 1e-3), NX - 1).astype(int)
    j0, j1 = np.maximum(np.ceil(z.min(1) - 1e-3), 0).astype(int), np.minimum(np.floor(z.max(1) + 1e-3), NZ - 1).astype(int)
    k = (np.abs(d) > 1e-7) & (i1 >= i0) & (j1 >= j0)
    size = np.where(k, (i1 - i0 + 1) * (j1 - j0 + 1), 0)
    o = np.flatnonzero(k)[np.argsort(size[k])]
    x, z, y, d, i0, i1, j0, j1, size = [v[o] for v in (x, z, y, d, i0, i1, j0, j1, size)]
    ends = np.cumsum(size)
    a = 0
    while a < len(size):                    # about four million cells at a time
        b = max(a + 1, int(np.searchsorted(ends, (ends[a - 1] if a else 0) + 4_000_000)))
        s = size[a:b]
        w = np.repeat(np.arange(a, b), s)
        q = np.arange(s.sum()) - np.repeat(np.r_[0, np.cumsum(s)[:-1]], s)
        nj = (j1 - j0 + 1)[w]
        i, j = i0[w] + q // nj, j0[w] + q % nj
        u = ((i - x[w, 0]) * (z[w, 2] - z[w, 0]) - (x[w, 2] - x[w, 0]) * (j - z[w, 0])) / d[w]
        v = ((x[w, 1] - x[w, 0]) * (j - z[w, 0]) - (i - x[w, 0]) * (z[w, 1] - z[w, 0])) / d[w]
        k = (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1.001)
        np.maximum.at(top, (i * NZ + j)[k], (y[w, 0] + u * (y[w, 1] - y[w, 0]) + v * (y[w, 2] - y[w, 0]))[k].astype(np.float32))
        a = b
    return top.reshape(NX, NZ)


def shrink(m):
    r = m.copy()
    r[1:] &= m[:-1]
    r[:-1] &= m[1:]
    r[:, 1:] &= m[:, :-1]
    r[:, :-1] &= m[:, 1:]
    return r


def world(I):
    return np.c_[X0 + (I[:, 0] + 0.5) * C, Z0 + (I[:, 1] + 0.5) * C]


def report(title, I):
    """Prints cells in groups of 4 m."""
    print(f"{title}: {len(I) * C * C:.1f} m2")
    if len(I):
        _, inv, n = np.unique(I // 16, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        for g in np.argsort(-n)[:25]:
            p = world(I[inv == g])
            print("   ({:.1f}, {:.1f})".format(*p[np.argmin(((p - p.mean(0)) ** 2).sum(1))]), f"{n[g] * C * C:.1f} m2")
    return len(I)


def walls(T, B, M, box):
    """Cells of a window in which something stands between 0.6 and 1.4 m."""
    i0, i1, j0, j1 = box
    G = world(np.argwhere(np.ones((i1 - i0, j1 - j0), bool)) + (i0, j0))
    lo, hi = G.min(0), G.max(0)
    W = np.zeros(len(G), bool)
    r = np.linalg.norm(B[:, 3:6], axis=1)
    k = (B[:, 0] > lo[0] - r) & (B[:, 0] < hi[0] + r) & (B[:, 2] > lo[1] - r) & (B[:, 2] < hi[1] + r)
    t = T[(T[:, :, 0].max(1) > lo[0]) & (T[:, :, 0].min(1) < hi[0]) & (T[:, :, 2].max(1) > lo[1]) & (T[:, :, 2].min(1) < hi[1])]
    for y in (0.6, 1.0, 1.4):
        for b, q in zip(B[k], M[k]):
            h = np.abs(q) @ b[3:6]
            if abs(b[1] - y) <= h[1]:
                n = np.flatnonzero((np.abs(G[:, 0] - b[0]) < h[0] + 0.13) & (np.abs(G[:, 1] - b[2]) < h[2] + 0.13))
                d = np.c_[G[n, 0] - b[0], np.full(len(n), y - b[1]), G[n, 1] - b[2]] @ q
                W[n[(np.abs(d) <= b[3:6] + 0.126).all(1)]] = True
        for v in t[(t[:, :, 1].min(1) < y) & (t[:, :, 1].max(1) > y)]:
            p = [(a + (b - a) * (y - a[1]) / (b[1] - a[1]))[[0, 2]] for a, b in zip(v, np.roll(v, -1, 0)) if (a[1] - y) * (b[1] - y) < 0]
            if len(p) == 2:
                q = p[0] + (p[1] - p[0]) * np.linspace(0, 1, int(np.hypot(*(p[1] - p[0])) / 0.1) + 2)[:, None]
                i = ((q - (X0, Z0)) / C).astype(int) - (i0, j0)
                i = i[(i >= 0).all(1) & (i[:, 0] < i1 - i0) & (i[:, 1] < j1 - j0)]
                W[i[:, 0] * (j1 - j0) + i[:, 1]] = True
    return W.reshape(i1 - i0, j1 - j0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=os.path.join(ROOT, "Assets/world"))
    a = ap.parse_args()
    import plan
    from outdoor_osm import Osm
    T, own, B, M, rooms = load(a.dir)
    F = np.concatenate([floors(T), floors(tops(B, M))])
    low, top, mine = raster(F[(F[:, :, 1].min(1) < GROUND) & (F[:, :, 1].max(1) > -14)]), raster(F), raster(floors(T[own]))
    x, z = X0 + (np.arange(NX) + 0.5) * C, Z0 + (np.arange(NZ) + 0.5) * C
    play = ((x > PLAY[0]) & (x < PLAY[2]))[:, None] & ((z > PLAY[1]) & (z < PLAY[3]))[None]
    bad = report("under the open sky, no floor at all", np.argwhere(shrink(top < NONE) & play))
    miss = low < NONE
    plans = plan.plan_all()
    houses = shapely.union_all([p.footprint.buffer(0.02) for p in plans.values()] + [g.buffer(0.02) for _, g in Osm().buildings()])
    shapely.prepare(houses)
    I = np.argwhere(shrink(miss & (mine < NONE)) & play)
    p = world(I)
    bad += report("outside all houses, no floor near the ground", I[~shapely.contains_xy(houses, p[:, 0], p[:, 1])])
    print("inside houses:")
    I = np.argwhere(shrink(miss) & play)
    p = world(I)
    for name, own_rooms in sorted(rooms.items()):
        if name not in plans:
            continue
        f = plans[name].footprint
        k = shapely.contains_xy(f.buffer(-0.3), p[:, 0], p[:, 1])
        if not k.any():
            continue
        (i0, j0), (i1, j1) = np.maximum(I[k].min(0) - 12, 0), np.minimum(I[k].max(0) + 13, (NX, NZ))
        W, L = walls(T, B, M, (i0, i1, j0, j1)), low[i0:i1, j0:j1]
        hole, seen = (L < NONE) & ~W, np.zeros(L.shape, bool)
        for s in map(tuple, I[k] - (i0, j0)):
            if seen[s] or not hole[s]:
                continue
            todo, cells, edge = deque([s]), [], 0
            seen[s] = True
            while todo:
                c = todo.popleft()
                cells.append(c)
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    q = (c[0] + d[0], c[1] + d[1])
                    if not (0 <= q[0] < L.shape[0] and 0 <= q[1] < L.shape[1]) or W[q]:
                        continue
                    if not hole[q]:
                        edge += 1
                    elif not seen[q]:
                        seen[q] = True
                        todo.append(q)
            if edge and len(cells) * C * C > 0.3:
                w = world(np.array(cells) + (i0, j0))
                o = w[np.argmin(((w - w.mean(0)) ** 2).sum(1))]
                near = [n for n, b in own_rooms if b["min"][0] <= o[0] <= b["max"][0] and b["min"][2] <= o[1] <= b["max"][2] and b["min"][1] < GROUND]
                print(f"   {name} ({o[0]:.1f}, {o[1]:.1f}) {len(cells) * C * C:.1f} m2, open to the floor over {edge * C:.1f} m", *near[:2])
                bad += len(cells)
    print("holes: none" if not bad else "holes: see above")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
