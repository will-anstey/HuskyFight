"""Finds props that stand in walls, hang in the air or are sunk into the floor.

    Tools/.venv/bin/python Tools/campus/propcheck.py [chunk ...] [--kind wall|air|sunk] [--jobs 4] [--list 10] [--each]

Every instance is a box around its nearest level of detail. It counts as
  wall   when a tall solid box of the collision (wall, pier, post) reaches at least 6 cm into it,
  air    when nothing at all (floor, wall, ceiling, wire, another prop, a neighbouring chunk) comes within 5 cm of it,
  sunk   when a floor cuts through it more than 5 cm above its lowest point.
Things that are made to sit in a wall or in the ground (lift frames, trees, shrubs) are left out.
The table is ordered by prop; --each prints every place instead of three for each kind of prop.
"""
import argparse
import glob
import os
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hfa  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = os.path.dirname(os.path.dirname(HERE))
CHUNKS, PROPS = os.path.join(ROOT, "Assets/world/chunks"), os.path.join(ROOT, "Assets/props")
NEAR = 0.05
IN_WALL = ("elevator_",)
IN_GROUND = ("tree_", "shrub", "hedge", "bush", "ivy")
_size = {}


def size(name):
    """Lower and upper corner of the nearest level of a prop."""
    if name not in _size:
        f = os.path.join(PROPS, name + ".hfa")
        if not os.path.exists(f):
            _size[name] = None
        else:
            meta, a = hfa.read(f)[-2:]
            P, I = a["position"].reshape(-1, 3), a["index"].reshape(-1)
            lod = (meta.get("lods") or [s["lods"][0] for s in meta.get("sections", [])][:1] or [None])[0]
            if lod and lod.get("submeshes"):
                k = np.unique(np.concatenate([I[q["indexOffset"]:q["indexOffset"] + q["indexCount"]] for q in lod["submeshes"]]))
                P = P[k]
            _size[name] = (P.min(0), P.max(0))
    return _size[name]


def surfaces(a):
    """Footprints and height ranges of the collision: boxes first, then triangles."""
    B = a["col_box"].reshape(-1, 10).astype(float) if "col_box" in a else np.zeros((0, 10))
    w = B[:, 6:10]
    X = np.stack([1 - 2 * (w[:, 1] ** 2 + w[:, 2] ** 2), 2 * (w[:, 0] * w[:, 1] + w[:, 2] * w[:, 3]), 2 * (w[:, 0] * w[:, 2] - w[:, 1] * w[:, 3])], 1)
    Z = np.stack([2 * (w[:, 0] * w[:, 2] + w[:, 1] * w[:, 3]), 2 * (w[:, 1] * w[:, 2] - w[:, 0] * w[:, 3]), 1 - 2 * (w[:, 0] ** 2 + w[:, 1] ** 2)], 1)
    c = np.stack([B[:, :3] + s * X * B[:, 3:4] + t * Z * B[:, 5:6] for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)
    fb = shapely.polygons(c[:, :, [0, 2]]) if len(B) else np.zeros(0, object)
    tilt = np.abs(X[:, 1]) * B[:, 3] + np.abs(Z[:, 1]) * B[:, 5]
    yb = np.stack([B[:, 1] - B[:, 4] - tilt, B[:, 1] + B[:, 4] + tilt], 1) if len(B) else np.zeros((0, 2))
    T = a["col_tri"].reshape(-1, 3, 3).astype(float) if "col_tri" in a else np.zeros((0, 3, 3))
    r = np.concatenate([T, T[:, :1]], 1)[:, :, [0, 2]]
    ft = shapely.buffer(shapely.linestrings(r), 0.004, quad_segs=1)
    area = shapely.polygons(shapely.linearrings(r)) if len(T) else np.zeros(0, object)
    ft = np.where(shapely.area(area) > 1e-3, area, ft) if len(T) else ft
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    return fb, yb, B, ft, np.stack([T[:, :, 1].min(1), T[:, :, 1].max(1)], 1) if len(T) else np.zeros((0, 2)), T, n


def nearby(F, Y, foot, y0, y1):
    """Which of the boxes (footprint, height range) come close to something in F, Y."""
    hit = np.zeros(len(foot), bool)
    if len(F) and len(foot):
        i, k = shapely.STRtree(F).query(shapely.buffer(foot, NEAR, join_style="mitre"), predicate="intersects")
        hit[i[(Y[k, 0] < y1[i] + NEAR) & (Y[k, 1] > y0[i] - NEAR)]] = True
    return hit


def visible(a, foot):
    """Footprints and height ranges of the drawn triangles around some props."""
    P, I = a["position"].reshape(-1, 3).astype(float), a["index"].reshape(-1, 3)
    if not len(I) or not len(foot):
        return np.zeros(0, object), np.zeros((0, 2))
    T = P[I]
    lo, hi = T.min(1), T.max(1)
    k = np.unique(shapely.STRtree(shapely.box(lo[:, 0] - NEAR, lo[:, 2] - NEAR, hi[:, 0] + NEAR, hi[:, 2] + NEAR)).query(foot)[1])
    r = np.concatenate([T[k], T[k, :1]], 1)[:, :, [0, 2]]
    area = shapely.polygons(shapely.linearrings(r))
    return np.where(shapely.area(area) > 1e-4, area, shapely.linestrings(r)), np.stack([lo[k, 1], hi[k, 1]], 1)


def check(name):
    meta, a = hfa.read(os.path.join(CHUNKS, name + ".hfa"))[-2:]
    out = []
    if "inst_prefab" not in a:
        return name, 0, out
    M = a["inst_transform"].reshape(-1, 3, 4).astype(float)
    names = [meta["prefabs"][k] for k in a["inst_prefab"]]
    ok = np.array([size(n) is not None for n in names])
    if not ok.any():
        return name, 0, out
    M, names = M[ok], [n for n, k in zip(names, ok) if k]
    lo, hi = np.array([size(n)[0] for n in names]), np.array([size(n)[1] for n in names])
    q = np.stack([np.stack([np.where(i, hi[:, 0], lo[:, 0]), np.where(j, hi[:, 1], lo[:, 1]), np.where(k, hi[:, 2], lo[:, 2])], 1)
                  for i in (0, 1) for j in (0, 1) for k in (0, 1)], 1)
    w = np.einsum("nij,nkj->nki", M[:, :, :3], q) + M[:, None, :, 3]
    foot = shapely.convex_hull(shapely.multipoints(w[:, :, [0, 2]]))
    y0, y1 = w[:, :, 1].min(1), w[:, :, 1].max(1)
    fb, yb, B, ft, yt, T, n = surfaces(a)
    mid = w.mean(1)
    # in a wall
    inner = shapely.buffer(foot, -0.03, join_style="mitre")
    tall = np.flatnonzero((yb[:, 1] - yb[:, 0] > 1.0)) if len(B) else np.zeros(0, int)
    if len(tall):
        tree = shapely.STRtree(fb[tall])
        i, k = tree.query(inner, predicate="intersects")
        k = tall[k]
        over = np.minimum(y1[i], yb[k, 1]) - np.maximum(y0[i], yb[k, 0])
        keep = over > 0.4 * (y1[i] - y0[i])
        i, k = i[keep], k[keep]
        g = shapely.intersection(foot[i], fb[k])
        # depth: the narrow side of the common part
        r = shapely.minimum_rotated_rectangle(g) if len(g) else g
        for ii, kk, rr, gg in zip(i, k, r, g):
            if shapely.area(gg) < 1e-4:
                continue
            c = shapely.get_coordinates(rr)
            d = min(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))) if len(c) > 3 else 0
            if d > 0.06 and not names[ii].startswith(IN_WALL):
                out.append(("wall", names[ii], mid[ii], y0[ii], d))
    # in the air
    F = np.concatenate([fb, ft, foot])
    Y = np.concatenate([yb, yt, np.stack([y0, y1], 1)])
    tree = shapely.STRtree(F)
    i, k = tree.query(shapely.buffer(foot, NEAR, join_style="mitre"), predicate="intersects")
    self_ = len(fb) + len(ft)
    keep = (k != i + self_) & (Y[k, 0] < y1[i] + NEAR) & (Y[k, 1] > y0[i] - NEAR)
    touched = np.zeros(len(foot), bool)
    touched[i[keep]] = True
    free = np.flatnonzero(~touched)
    if len(free):
        free = free[~nearby(*visible(a, foot[free]), foot[free], y0[free], y1[free])]
    for ii in free:
        out.append(("air", names[ii], mid[ii], y0[ii], 0.0, foot[ii], y1[ii]))
    # sunk: a floor above the lowest point, at the middle of the prop
    fl = np.flatnonzero(np.abs(n[:, 1]) > 0.9) if len(T) else np.zeros(0, int)
    if len(fl):
        tree = shapely.STRtree(ft[fl])
        i, k = tree.query(shapely.points(mid[:, [0, 2]]), predicate="intersects")
        t = T[fl[k]]
        m = n[fl[k]]
        y = t[:, 0, 1] - (m[:, 0] * (mid[i, 0] - t[:, 0, 0]) + m[:, 2] * (mid[i, 2] - t[:, 0, 2])) / m[:, 1]
        for ii, d in zip(i, y - y0[i]):
            if 0.05 < d < 0.6 * (y1[ii] - y0[ii]) and not names[ii].startswith(IN_GROUND):
                out.append(("sunk", names[ii], mid[ii], y0[ii], d))
    return name, len(names), out


def around(job):
    """Lets the props of one chunk that hang in the air rest on another chunk."""
    name, foot, y0, y1 = job
    a = hfa.read(os.path.join(CHUNKS, name + ".hfa"))[-1]
    fb, yb, _, ft, yt, _, _ = surfaces(a)
    return nearby(np.concatenate([fb, ft]), np.concatenate([yb, yt]), foot, y0, y1) | nearby(*visible(a, foot), foot, y0, y1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("chunks", nargs="*")
    ap.add_argument("--kind", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--list", type=int, default=12)
    ap.add_argument("--each", action="store_true")
    o = ap.parse_args()
    names = o.chunks or sorted(os.path.basename(f)[:-4] for f in glob.glob(CHUNKS + "/*.hfa"))
    total, rows, air = 0, defaultdict(list), []
    np.seterr(all="ignore")
    with ProcessPoolExecutor(min(o.jobs, len(names))) as ex:
        for name, count, out in ex.map(check, names):
            total += count
            for kind, prop, p, y, d, *more in out:
                if more:
                    air.append((prop, name, p, y, *more))
                else:
                    rows[kind, prop].append((d, name, p, y))
        if air:
            foot, y0, y1 = np.array([t[4] for t in air], object), np.array([t[3] for t in air]), np.array([t[5] for t in air])
            home, jobs, sel = np.array([t[1] for t in air]), [], []
            for f in sorted(glob.glob(CHUNKS + "/*.hfa")):
                n, b = os.path.basename(f)[:-4], hfa.read(f)[-2]["bounds"]
                b = np.array([b["min"], b["max"]], float)
                k = np.flatnonzero(shapely.intersects(foot, shapely.box(b[0, 0] - NEAR, b[0, 2] - NEAR, b[1, 0] + NEAR, b[1, 2] + NEAR)) & (home != n))
                if len(k):
                    jobs.append((n, foot[k], y0[k], y1[k]))
                    sel.append(k)
            held = np.zeros(len(air), bool)
            for k, h in zip(sel, ex.map(around, jobs)):
                held[k] |= h
            for t, h in zip(air, held):
                if not h:
                    rows["air", t[0]].append((0.0, t[1], t[2], t[3]))
    print(f"{total} props in {len(names)} chunks")
    for kind in ("wall", "air", "sunk"):
        if o.kind and kind != o.kind:
            continue
        sel = sorted(((k[1], v) for k, v in rows.items() if k[0] == kind), key=lambda t: -len(t[1]))
        print(f"{kind}: {sum(len(v) for _, v in sel)}")
        for prop, v in sel[:o.list]:
            v.sort(key=lambda t: -t[0])
            print(f"  {prop:28s} {len(v):5d}  " + "  ".join(f"{c} ({p[0]:.1f}, {y:.2f}, {p[2]:.1f})" + (f" {d:.2f} m" if d else "") for d, c, p, y in (v if o.each else v[:3])))


if __name__ == "__main__":
    main()
